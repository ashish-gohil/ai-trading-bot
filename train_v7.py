"""
train_v3.py — V7 Multi-Task Training Pipeline
==================================================
Trains StockForecastNetV7 with:
  - Triple-barrier classification loss (main, weight 1.0)
  - Volatility regression loss (auxiliary, weight 0.3)
  - Magnitude regression loss (auxiliary, weight 0.2)

Plus modern training tricks:
  - Class-balanced batch sampling (proportional to class frequencies)
  - LR warmup over first 5 epochs (linear from lr/30 to lr)
  - CosineAnnealingWarmRestarts (T_0=20)
  - Label smoothing on barrier CE (epsilon=0.05)
  - Gradient clipping at 1.0
  - SWA (Stochastic Weight Averaging) over last 10 epochs
  - Early stopping on val barrier accuracy with patience=30

WHY THESE COMPONENTS HELP
─────────────────────────
1. Multi-task loss: vol + mag are easier to predict than direction.
   Joint learning forces the encoder to extract robust features that
   help with the harder barrier classification task.

2. Class-balanced sampling: triple-barrier classes are imbalanced
   (~30/30/40). Without balancing, model collapses to majority class.

3. LR warmup: BCE/CE gradients are small at logit≈0 (random init).
   Starting at full LR causes weight noise. Warmup gives gradient time
   to stabilise.

4. Label smoothing: prevents extreme logits, better calibration.

5. SWA: averages the last 10 epoch weights. Smooths out late-stage
   training noise. Empirically gives +0.3-0.7% val accuracy at no cost.

USAGE
─────
    from train_v3 import train_v7

    history = train_v7(
        model       = StockForecastNetV7(...),
        train_sets  = train_datasets,    # list of StockDatasetV3
        val_sets    = val_datasets,      # list of StockDatasetV3
        device      = "cuda",
        epochs      = 100,
        batch_size  = 32,
        lr          = 3e-4,
        patience    = 30,
        loss_weights = {"barrier": 1.0, "vol": 0.3, "mag": 0.2},
    )

    # Best weights are stored in history["best_state"]
    model.load_state_dict(history["best_state"])
"""

import copy
import math
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ═══════════════════════════════════════════════════════════════════════════════
# Class-balanced batch iterator (no DataLoader → avoids Windows multinomial crash)
# ═══════════════════════════════════════════════════════════════════════════════

def _iter_balanced_v3_batches(
    datasets:    List,
    batch_size:  int,
    device:      torch.device,
    shuffle:     bool = True,
    seed:        int  = 42,
):
    """Class-balanced batch iterator for V3 datasets.

    Triple-barrier has 3 classes. Sample 1/3 of each batch from each class.

    Yields dicts of stacked tensors moved to device:
      primary, peers, market, time, barrier, vol, mag
    """
    # Aggregate barrier labels across all datasets
    class_indices = {0: [], 1: [], 2: []}   # cls → list of (ds_idx, sample_idx)
    for di, ds in enumerate(datasets):
        for si in range(len(ds)):
            t  = int(ds.valid_idx[si])
            cl = int(ds.barrier_arr[t])
            if cl in class_indices:
                class_indices[cl].append((di, si))

    if shuffle:
        rng = random.Random(seed)
        for cls in class_indices:
            rng.shuffle(class_indices[cls])

    # Per-batch pull: third from each class
    third = batch_size // 3
    n_min = min(len(class_indices[c]) for c in (0, 1, 2))
    n_batches = n_min // third
    if n_batches == 0:
        return  # not enough samples

    cursors = {0: 0, 1: 0, 2: 0}
    for _ in range(n_batches):
        batch_locs = []
        for cls in (0, 1, 2):
            sl = class_indices[cls][cursors[cls]: cursors[cls] + third]
            batch_locs.extend(sl)
            cursors[cls] += third

        # Optional within-batch shuffle so classes are interleaved
        if shuffle:
            random.shuffle(batch_locs)

        # Materialise
        primaries, peers, markets, times = [], [], [], []
        barriers, vols, mags = [], [], []
        for di, si in batch_locs:
            sample = datasets[di][si]
            primaries.append(sample["primary"])
            peers    .append(sample["peers"])
            markets  .append(sample["market"])
            times    .append(sample["time"])
            barriers .append(sample["barrier"])
            vols     .append(sample["vol"])
            mags     .append(sample["mag"])

        yield {
            "primary": torch.stack(primaries).to(device),
            "peers":   torch.stack(peers)   .to(device),
            "market":  torch.stack(markets) .to(device),
            "time":    torch.stack(times)   .to(device),
            "barrier": torch.stack(barriers).to(device),
            "vol":     torch.stack(vols)    .to(device),
            "mag":     torch.stack(mags)    .to(device),
        }


def _count_balanced_batches(datasets: List, batch_size: int) -> int:
    counts = [0, 0, 0]
    for ds in datasets:
        for si in range(len(ds)):
            t  = int(ds.valid_idx[si])
            cl = int(ds.barrier_arr[t])
            if 0 <= cl < 3:
                counts[cl] += 1
    third = batch_size // 3
    return min(counts) // third if third > 0 else 0


# ═══════════════════════════════════════════════════════════════════════════════
# SWA: Stochastic Weight Averaging
# ═══════════════════════════════════════════════════════════════════════════════

class SWA:
    """Maintains a running average of model weights over multiple snapshots.

    Call `.update(model)` after each epoch you want to include.
    Call `.apply_to(model)` to copy averaged weights into a model.
    Empirically gives +0.3-0.7% val accuracy with no compute overhead at inference.
    """
    def __init__(self):
        self.state: Optional[Dict[str, torch.Tensor]] = None
        self.n     = 0

    def update(self, model: nn.Module):
        sd = {k: v.detach().cpu().clone().float() for k, v in model.state_dict().items()}
        if self.state is None:
            self.state = sd
            self.n     = 1
            return
        self.n += 1
        # Running mean: avg = avg + (new - avg) / n
        for k, v in sd.items():
            self.state[k].add_(v - self.state[k], alpha=1.0 / self.n)

    def apply_to(self, model: nn.Module):
        if self.state is None:
            return
        # Cast back to original dtypes
        target_state = model.state_dict()
        new_state    = {}
        for k, v in self.state.items():
            if k in target_state:
                new_state[k] = v.to(target_state[k].dtype)
            else:
                new_state[k] = v
        model.load_state_dict(new_state, strict=False)


# ═══════════════════════════════════════════════════════════════════════════════
# Multi-task loss
# ═══════════════════════════════════════════════════════════════════════════════

def compute_v7_loss(
    out_dict:        dict,
    batch:           dict,
    loss_weights:    dict   = None,
    label_smoothing: float = 0.05,
):
    """Combined multi-task loss for V7.

    Args:
        out_dict: model output dict with barrier_logits, vol_pred, mag_pred
        batch:    batch dict with barrier, vol, mag labels
        loss_weights: dict {barrier: w1, vol: w2, mag: w3}
        label_smoothing: epsilon for CE label smoothing

    Returns:
        dict with total_loss, barrier_loss, vol_loss, mag_loss, accuracy
    """
    if loss_weights is None:
        loss_weights = {"barrier": 1.0, "vol": 0.3, "mag": 0.2}

    # Triple-barrier classification (main task)
    barrier_logits = out_dict["barrier_logits"]
    barrier_labels = batch["barrier"]
    barrier_loss   = F.cross_entropy(
        barrier_logits, barrier_labels,
        label_smoothing=label_smoothing,
    )
    with torch.no_grad():
        barrier_acc = (barrier_logits.argmax(dim=-1) == barrier_labels).float().mean()

    # Volatility regression (auxiliary)
    vol_loss = F.mse_loss(out_dict["vol_pred"], batch["vol"])

    # Magnitude regression (auxiliary)
    mag_loss = F.mse_loss(out_dict["mag_pred"], batch["mag"])

    total = (loss_weights["barrier"] * barrier_loss
             + loss_weights["vol"]    * vol_loss
             + loss_weights["mag"]    * mag_loss)

    return {
        "total":   total,
        "barrier": barrier_loss,
        "vol":     vol_loss,
        "mag":     mag_loss,
        "acc":     barrier_acc,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Main training function
# ═══════════════════════════════════════════════════════════════════════════════

def train_v7(
    model:          nn.Module,
    train_sets:     List,
    val_sets:       List,
    device:         torch.device,
    epochs:         int   = 100,
    batch_size:     int   = 32,
    lr:             float = 3e-4,
    weight_decay:   float = 1e-3,
    patience:       int   = 30,
    warmup_epochs:  int   = 5,
    label_smoothing: float = 0.05,
    loss_weights:   dict  = None,
    swa_start:      int   = 50,
    seed:           int   = 42,
    verbose:        bool  = True,
):
    """Full V7 training loop with SWA.

    Args:
        model:        StockForecastNetV7 instance (already on device)
        train_sets:   list of StockDatasetV3 (training)
        val_sets:     list of StockDatasetV3 (validation)
        device:       torch.device
        epochs:       maximum epochs (early stopping usually triggers earlier)
        batch_size:   should be divisible by 3 (one third per class)
        lr:           peak learning rate after warmup
        warmup_epochs:linear LR warmup from lr/30 → lr over this many epochs
        swa_start:    epoch from which to start collecting SWA snapshots.
                      Set high (50) so SWA only averages converged weights.
        loss_weights: dict {"barrier": w1, "vol": w2, "mag": w3}

    Returns:
        history: dict with best_state, best_acc, train_losses, val_losses, etc.
                 history["swa_state"] contains SWA-averaged weights (preferred for inference)
    """
    if loss_weights is None:
        loss_weights = {"barrier": 1.0, "vol": 0.3, "mag": 0.2}
    if batch_size % 3 != 0:
        # Round to nearest multiple of 3 for class balancing
        batch_size = (batch_size // 3) * 3
        if verbose: print(f"  [adjusted batch_size to {batch_size} for 3-class balancing]")

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

    # ── Optimizer + Scheduler ────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay,
        betas=(0.9, 0.999),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=20, T_mult=2, eta_min=1e-6,
    )

    swa = SWA()

    n_tr_batches = _count_balanced_batches(train_sets, batch_size)
    n_va_batches = _count_balanced_batches(val_sets,   batch_size)
    if verbose:
        print(f"  Training batches/epoch: {n_tr_batches}  |  Val batches: {n_va_batches}")

    # ── State tracking ───────────────────────────────────────────────────────
    best_acc      = 0.0
    best_state    = None
    no_improve    = 0
    history       = {
        "train_loss":   [], "val_loss":   [],
        "train_acc":    [], "val_acc":    [],
        "best_acc":     0.0,
        "best_epoch":   0,
        "best_state":   None,
        "swa_state":    None,
    }

    # ── Dry-run shape check ──────────────────────────────────────────────────
    if verbose: print("  Dry-run shape check...", end=" ", flush=True)
    model.eval()
    with torch.no_grad():
        sample = train_sets[0][0]
        out = model(
            sample["primary"].unsqueeze(0).to(device),
            sample["peers"]  .unsqueeze(0).to(device),
            sample["market"] .unsqueeze(0).to(device),
        )
    assert out["barrier_logits"].shape == (1, 3), f"Shape error: {out['barrier_logits'].shape}"
    if verbose: print("OK", flush=True)

    # ── Header ───────────────────────────────────────────────────────────────
    if verbose:
        print(f"\n  {'Ep':>4}  {'TrLoss':>8}  {'TrAcc':>6}  "
              f"{'VaLoss':>8}  {'VaAcc':>6}  {'LR':>9}  {'s/ep':>6}  notes")
        print("  " + "-" * 70)

    # ── Training loop ────────────────────────────────────────────────────────
    for epoch in range(1, epochs + 1):
        t0 = time.time()

        # LR warmup
        if epoch <= warmup_epochs:
            warmup_lr = lr * (epoch / warmup_epochs)
            for pg in optimizer.param_groups:
                pg["lr"] = warmup_lr
            warmup_note = "warmup"
        else:
            warmup_note = ""

        # ── Train phase ──────────────────────────────────────────────────────
        model.train()
        tr_total_loss   = 0.0
        tr_barrier_loss = 0.0
        tr_correct      = 0
        tr_total        = 0
        tr_n_batches    = 0

        for batch in _iter_balanced_v3_batches(
            train_sets, batch_size, device, shuffle=True, seed=seed + epoch,
        ):
            out  = model(batch["primary"], batch["peers"], batch["market"])
            losses = compute_v7_loss(
                out, batch, loss_weights=loss_weights,
                label_smoothing=label_smoothing,
            )
            optimizer.zero_grad(set_to_none=True)
            losses["total"].backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            tr_total_loss   += losses["total"]  .item()
            tr_barrier_loss += losses["barrier"].item()
            tr_correct      += int((out["barrier_logits"].argmax(-1)
                                    == batch["barrier"]).sum())
            tr_total        += batch["barrier"].size(0)
            tr_n_batches    += 1

        # Step scheduler only after warmup
        if epoch > warmup_epochs:
            scheduler.step()

        avg_tr_loss = tr_total_loss / max(tr_n_batches, 1)
        tr_acc      = tr_correct / max(tr_total, 1)

        # ── Validation phase ─────────────────────────────────────────────────
        model.eval()
        va_total_loss   = 0.0
        va_correct      = 0
        va_total        = 0
        va_n_batches    = 0

        with torch.no_grad():
            for batch in _iter_balanced_v3_batches(
                val_sets, batch_size, device, shuffle=False, seed=seed + epoch,
            ):
                out    = model(batch["primary"], batch["peers"], batch["market"])
                losses = compute_v7_loss(
                    out, batch, loss_weights=loss_weights, label_smoothing=0.0,
                )
                va_total_loss += losses["total"].item()
                va_correct    += int((out["barrier_logits"].argmax(-1)
                                      == batch["barrier"]).sum())
                va_total      += batch["barrier"].size(0)
                va_n_batches  += 1

        avg_va_loss = va_total_loss / max(va_n_batches, 1)
        va_acc      = va_correct / max(va_total, 1)

        # ── Tracking ─────────────────────────────────────────────────────────
        history["train_loss"].append(avg_tr_loss)
        history["val_loss"]  .append(avg_va_loss)
        history["train_acc"] .append(tr_acc)
        history["val_acc"]   .append(va_acc)

        # SWA: collect snapshots from swa_start onwards
        if epoch >= swa_start:
            swa.update(model)
            warmup_note = (warmup_note + " swa").strip()

        # Best model tracking
        if va_acc > best_acc:
            best_acc   = va_acc
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            history["best_acc"]   = best_acc
            history["best_epoch"] = epoch
            history["best_state"] = best_state
            no_improve = 0
            warmup_note = ("BEST " + warmup_note).strip()
        else:
            no_improve += 1

        cur_lr  = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0
        if verbose:
            print(f"  {epoch:>4}  {avg_tr_loss:>8.4f}  {tr_acc:>6.3f}  "
                  f"{avg_va_loss:>8.4f}  {va_acc:>6.3f}  {cur_lr:>9.2e}  "
                  f"{elapsed:>6.1f}s  {warmup_note}", flush=True)

        if epoch == 1 and verbose:
            print(f"  [ETA: ~{elapsed * epochs / 60:.0f} min for {epochs} epochs "
                  f"— early stop usually at 60-90]", flush=True)

        if no_improve >= patience:
            if verbose:
                print(f"\n  Early stopping at epoch {epoch} (patience={patience})")
                print(f"  Best val barrier acc: {best_acc:.2%} (at epoch {history['best_epoch']})")
            break

    # ── Apply SWA weights and evaluate ───────────────────────────────────────
    if swa.state is not None:
        if verbose: print(f"\n  Evaluating SWA weights (averaged over {swa.n} epochs)...")
        swa_model = copy.deepcopy(model)
        swa.apply_to(swa_model)
        swa_model.eval()
        sw_correct = sw_total = 0
        with torch.no_grad():
            for batch in _iter_balanced_v3_batches(
                val_sets, batch_size, device, shuffle=False, seed=seed,
            ):
                out = swa_model(batch["primary"], batch["peers"], batch["market"])
                sw_correct += int((out["barrier_logits"].argmax(-1)
                                   == batch["barrier"]).sum())
                sw_total   += batch["barrier"].size(0)
        swa_acc = sw_correct / max(sw_total, 1)
        if verbose:
            print(f"  SWA val barrier acc:   {swa_acc:.2%}")
            print(f"  Best val barrier acc:  {best_acc:.2%}")

        history["swa_state"] = {k: v.cpu().clone() for k, v in swa_model.state_dict().items()}
        history["swa_acc"]   = swa_acc

        # Use whichever is better as the final
        if swa_acc > best_acc:
            history["best_state"] = history["swa_state"]
            history["best_acc"]   = swa_acc
            if verbose: print(f"  → using SWA weights as final (better)")

    return history


# ═══════════════════════════════════════════════════════════════════════════════
# ═══════════════════════════════════════════════════════════════════════════════
#                                CLI ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════
# Run modes:
#   --mode pretrain   train on multiple stocks from scratch
#   --mode single     train on one stock from scratch
#   --mode finetune   load pretrained, fine-tune on one stock
#   --mode evaluate   load weights, run validation per-stock + filtered analysis
#
# Examples:
#   python train_v3.py --mode pretrain --symbols TCS,INFY,WIPRO,HCLTECH,TECHM,LTI,MPHASIS,PERSISTENT
#   python train_v3.py --mode single --symbol TCS --epochs 80
#   python train_v3.py --mode finetune --symbol TCS --weights_path pretrained_v7.pth
#   python train_v3.py --mode evaluate --weights_path pretrained_v7.pth
# ═══════════════════════════════════════════════════════════════════════════════

import argparse
import os
import sys

# ─── Default config — single source of truth for every CLI default ────────────
DEFAULT_CFG = {
    # Data
    "symbol":          "TCS",
    "symbols":         "TCS,INFY,WIPRO,HCLTECH,TECHM,LTI,MPHASIS,PERSISTENT",
    "market_symbol":   "^NSEI",     # Yahoo Finance NIFTY 50 ticker
    "yf_suffix":       ".NS",       # appended to NSE symbols when fetching from yfinance
    "start_date":      "2012-01-01",
    "end_date":        "2025-12-31",
    "data_dir":        "data",

    # Architecture
    "seq_len":          90,
    "view_seq_len":     30,
    "n_peers":          4,
    "patch_size":       6,
    "stride":           3,
    "d_model":          96,
    "n_heads":          4,
    "n_layers":         2,
    "d_ff":             192,
    "dropout":          0.1,
    "drop_path":        0.1,

    # Triple-barrier labels
    "barrier_mult":     1.0,
    "time_barrier":     5,

    # Training
    "epochs":           120,
    "batch_size":       48,         # divisible by 3 for class-balanced batches
    "lr":               3e-4,
    "weight_decay":     1e-3,
    "patience":         30,
    "warmup_epochs":    5,
    "swa_start":        60,
    "label_smoothing":  0.05,
    "barrier_weight":   1.0,
    "vol_weight":       0.3,
    "mag_weight":       0.2,

    # Train/val split
    "val_split":        0.2,
    "gap":              10,
    "noise_threshold":  0.0,

    # Output paths
    "weights_path":     "pretrained_v7.pth",
    "config_path":      "pretrained_v7_config.pth",
    "scaler_path":      "scaler_v3.pkl",

    # Misc
    "seed":             42,
    "device":           "auto",     # auto | cpu | cuda | mps
    "force_refresh":    False,      # if True, re-download from yfinance even when cached
}


# ─── Device detection (auto-handles cuda / mps / cpu) ────────────────────────
def get_device(preference: str = "auto") -> torch.device:
    """Resolve --device flag to a torch.device.

    auto:  cuda → mps (Apple Silicon) → cpu
    cuda:  forces cuda (errors if unavailable)
    mps:   forces Apple Metal (errors if unavailable)
    cpu:   forces cpu
    """
    if preference == "cpu":
        return torch.device("cpu")
    if preference == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        return torch.device("cuda")
    if preference == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but not available")
        return torch.device("mps")

    # auto
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ─── Data loading: try local parquet first, fall back to yfinance ────────────
def fetch_or_load_ohlcv(
    symbol:        str,
    start:         str,
    end:           str,
    data_dir:      str = "data",
    yf_suffix:     str = ".NS",
    force_refresh: bool = False,
):
    """Return raw OHLCV DataFrame for one ticker.

    Order of preference:
      1. Cached parquet at data/<SYMBOL>/<SYMBOL>_daily.parquet
      2. Cached parquet at data/<SYMBOL>_daily.parquet
      3. Fetch from yfinance with `<symbol><yf_suffix>` (e.g. TCS.NS, ^NSEI)

    Symbols starting with `^` (NIFTY index) are passed to yfinance as-is.
    """
    import pandas as pd

    sym_clean = symbol.upper().lstrip("^").replace(yf_suffix.upper(), "")

    # 1 — folder layout: data/TCS/TCS_daily.parquet
    folder_path = os.path.join(data_dir, sym_clean, f"{sym_clean}_daily.parquet")
    # 2 — flat layout: data/TCS_daily.parquet
    flat_path   = os.path.join(data_dir,            f"{sym_clean}_daily.parquet")

    if not force_refresh:
        for p in (folder_path, flat_path):
            if os.path.exists(p):
                df = pd.read_parquet(p)
                df.columns = [c.lower() for c in df.columns]
                if "datetime" in df.columns:
                    df["datetime"] = pd.to_datetime(df["datetime"])
                # Filter to requested date range if columns allow
                if "datetime" in df.columns:
                    df = df[(df["datetime"] >= start) & (df["datetime"] <= end)]
                df = df.reset_index(drop=True)
                print(f"  [cache] {symbol:<22} {len(df):,} rows from {p}")
                return df

    # 3 — fall back to yfinance
    try:
        import yfinance as yf
    except ImportError:
        raise RuntimeError(
            f"No cached data for {symbol} and yfinance not installed. "
            "Run: pip install yfinance"
        )

    yf_symbol = symbol if symbol.startswith("^") else f"{sym_clean}{yf_suffix}"
    print(f"  [yf]    {yf_symbol:<22}", end=" ", flush=True)
    df = yf.download(yf_symbol, start=start, end=end, progress=False, auto_adjust=True)
    if df.empty:
        print("EMPTY"); return None

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0].lower() for c in df.columns]
    else:
        df.columns = [c.lower() for c in df.columns]
    df = df.reset_index().rename(columns={"date": "datetime", "Date": "datetime"})
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df[["datetime", "open", "high", "low", "close", "volume"]].dropna()
    df = df.sort_values("datetime").reset_index(drop=True)
    print(f"{len(df):,} rows")

    # Cache to disk for next run
    os.makedirs(os.path.join(data_dir, sym_clean), exist_ok=True)
    df.to_parquet(os.path.join(data_dir, sym_clean,
                               f"{sym_clean}_daily.parquet"), index=False)

    return df


# ─── Featurise primary or peer stock OHLCV ────────────────────────────────────
def featurise_stock(raw_df, ticker: str = "?"):
    """Apply the V6 add_features_v2() and re-attach close/high/low/datetime.

    The dataset wants featured DataFrames to also have close/high/low for
    triple-barrier label computation, plus datetime for alignment.
    """
    from features_v2 import add_features_v2

    fe = add_features_v2(raw_df.copy())
    n  = len(fe)
    nr = len(raw_df)
    fe = fe.copy()
    fe["close"]    = raw_df["close"]   .values[nr - n : nr]
    fe["high"]     = raw_df["high"]    .values[nr - n : nr]
    fe["low"]      = raw_df["low"]     .values[nr - n : nr]
    fe["datetime"] = raw_df["datetime"].values[nr - n : nr]
    return fe


def load_all_data(args):
    """Fetch + featurise all symbols + market.

    Returns:
      featured_data:   {ticker → featured DataFrame}
      market_features: market features DataFrame (or None)
      market_raw:      raw market OHLCV (kept for inference)
    """
    from features_v7 import build_market_features

    # Decide which symbols to load based on mode
    if args.mode == "pretrain":
        tickers = [s.strip() for s in args.symbols.split(",") if s.strip()]
    elif args.mode in ("single", "finetune"):
        tickers = [args.symbol.strip()]
        # fine-tune still benefits from peers — pull from --symbols too
        if args.mode == "finetune":
            extras = [s.strip() for s in args.symbols.split(",") if s.strip()]
            for e in extras:
                if e not in tickers and len(tickers) < args.n_peers + 1:
                    tickers.append(e)
    else:  # evaluate
        tickers = [s.strip() for s in args.symbols.split(",") if s.strip()]

    print(f"\nLoading {len(tickers)} stock(s) + market index '{args.market_symbol}'")
    print("─" * 60)

    raw_data = {}
    for t in tickers:
        df = fetch_or_load_ohlcv(t, args.start_date, args.end_date,
                                  args.data_dir, args.yf_suffix,
                                  args.force_refresh)
        if df is not None and len(df) >= args.seq_len + 100:
            raw_data[t] = df

    # Market data
    market_raw = fetch_or_load_ohlcv(
        args.market_symbol, args.start_date, args.end_date,
        args.data_dir, "", args.force_refresh,
    )

    if not raw_data:
        raise RuntimeError("No usable stock data loaded. Check symbols + dates.")

    print("\nFeaturising stocks (56 features × 19 strategies)...")
    print("─" * 60)
    featured_data = {}
    for t, df_raw in raw_data.items():
        df_f = featurise_stock(df_raw, ticker=t)
        featured_data[t] = df_f
        print(f"  {t:<22} {len(df_f):,} featured rows")

    market_features = None
    if market_raw is not None and len(market_raw) >= 60:
        print("\nBuilding market context features (8 features)...")
        market_features = build_market_features(market_raw.copy())
        print(f"  market_features  {market_features.shape}")

    return featured_data, market_features, market_raw


# ─── Build V7 model from CLI args ─────────────────────────────────────────────
def build_v7_model(args, device: torch.device):
    from model_v7 import StockForecastNetV7
    from features_v2 import FEATURE_COLS

    n_features = len(FEATURE_COLS)
    model = StockForecastNetV7(
        n_features        = n_features,
        seq_len           = args.seq_len,
        view_seq_len      = args.view_seq_len,
        n_peers           = args.n_peers,
        n_market_features = 8,
        d_model           = args.d_model,
        n_heads           = args.n_heads,
        n_layers          = args.n_layers,
        d_ff              = args.d_ff,
        patch_size        = args.patch_size,
        stride            = args.stride,
        dropout           = args.dropout,
        drop_path         = args.drop_path,
    ).to(device)

    c = model.count_parameters()
    print(f"\n{model}")
    print(f"  Params: {c['total']:,} ({c['size_mb']} MB)")
    return model


# ─── Save / load artifacts ────────────────────────────────────────────────────
def save_artifacts(model, scaler, args, best_state=None):
    import joblib
    state = best_state if best_state is not None else model.state_dict()
    torch.save(state,                args.weights_path)
    torch.save(model.get_config(),   args.config_path)
    joblib.dump(scaler,              args.scaler_path)
    print(f"\nSaved:")
    for p in (args.weights_path, args.config_path, args.scaler_path):
        size_kb = os.path.getsize(p) / 1024
        print(f"  {p:<40}  {size_kb:>8.1f} KB")


def load_artifacts(args, device: torch.device):
    """Load pretrained weights + scaler. Returns (model, scaler, cfg)."""
    import joblib
    from model_v7 import StockForecastNetV7

    if not os.path.exists(args.weights_path):
        raise FileNotFoundError(f"Weights not found: {args.weights_path}")
    if not os.path.exists(args.scaler_path):
        raise FileNotFoundError(f"Scaler not found: {args.scaler_path}")

    if os.path.exists(args.config_path):
        cfg = torch.load(args.config_path, map_location="cpu", weights_only=False)
    else:
        # Fall back to CLI args
        cfg = {
            "n_features":        56,
            "seq_len":           args.seq_len,
            "n_horizons":        3,
            "n_classes":         3,
            "n_peers":           args.n_peers,
            "n_market_features": 8,
            "d_model":           args.d_model,
        }

    model  = StockForecastNetV7(**cfg).to(device)
    state  = torch.load(args.weights_path, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"  [warn] {len(missing)} missing keys in state_dict")
    model.eval()

    scaler = joblib.load(args.scaler_path)
    return model, scaler, cfg


# ─── Build datasets from CLI args ─────────────────────────────────────────────
def build_datasets(featured_data, market_features, args, scaler=None):
    from dataset_v7 import build_multi_stock_v3_dataset

    print(f"\nBuilding V7 datasets:")
    print(f"  window={args.seq_len}d  n_peers={args.n_peers}  "
          f"barrier=±{args.barrier_mult}×ATR over {args.time_barrier}d")
    print("─" * 60)
    train_sets, val_sets, fitted_scaler = build_multi_stock_v3_dataset(
        featured_data    = featured_data,
        market_features  = market_features,
        val_split        = args.val_split,
        gap              = args.gap,
        window           = args.seq_len,
        n_peers          = args.n_peers,
        barrier_mult     = args.barrier_mult,
        time_barrier     = args.time_barrier,
        noise_threshold  = args.noise_threshold,
        scaler           = scaler,
    )
    n_tr = sum(len(d) for d in train_sets)
    n_va = sum(len(d) for d in val_sets)
    print(f"\n  Total: {n_tr:,} train + {n_va:,} val "
          f"({len(train_sets)} stocks)")
    return train_sets, val_sets, fitted_scaler


# ─── MODE: pretrain (multi-stock from scratch) ────────────────────────────────
def run_pretrain(args):
    print("=" * 70)
    print("  MODE: PRETRAIN — multi-stock training from scratch")
    print("=" * 70)

    device = get_device(args.device)
    print(f"  Device: {device}")

    featured_data, market_features, _ = load_all_data(args)
    train_sets, val_sets, scaler = build_datasets(featured_data, market_features, args)

    model = build_v7_model(args, device)

    print("\n" + "=" * 70)
    print(f"  TRAINING")
    print("=" * 70)
    history = train_v7(
        model           = model,
        train_sets      = train_sets,
        val_sets        = val_sets,
        device          = device,
        epochs          = args.epochs,
        batch_size      = args.batch_size,
        lr              = args.lr,
        weight_decay    = args.weight_decay,
        patience        = args.patience,
        warmup_epochs   = args.warmup_epochs,
        swa_start       = args.swa_start,
        label_smoothing = args.label_smoothing,
        loss_weights    = {
            "barrier": args.barrier_weight,
            "vol":     args.vol_weight,
            "mag":     args.mag_weight,
        },
        seed            = args.seed,
    )

    print(f"\nBest val barrier acc: {history['best_acc']:.2%}  "
          f"(epoch {history['best_epoch']})")
    if "swa_acc" in history:
        print(f"SWA val barrier acc:  {history['swa_acc']:.2%}")

    model.load_state_dict(history["best_state"])
    save_artifacts(model, scaler, args, best_state=history["best_state"])
    return model, scaler, history


# ─── MODE: single (one-stock training from scratch) ───────────────────────────
def run_single(args):
    print("=" * 70)
    print(f"  MODE: SINGLE — train on {args.symbol} only")
    print("=" * 70)

    # Single-stock mode still needs peers to feed cross-asset attention.
    # Use the same set of peers as in --symbols.
    args.mode = "pretrain"   # temporarily switch to load multi-stock data
    featured_data, market_features, _ = load_all_data(args)
    args.mode = "single"     # restore

    # Filter datasets so only --symbol is the primary, but peers still come
    # from the rest of featured_data.
    filtered = {args.symbol: featured_data[args.symbol]} if args.symbol in featured_data else {}
    if not filtered:
        raise RuntimeError(f"--symbol '{args.symbol}' not in loaded tickers")

    # Add peers (excluding primary) to featured_data so build_multi_stock_v3_dataset
    # can include them as peers for the primary.
    # build_multi_stock_v3_dataset auto-picks peers from other tickers in the dict.
    extended = {args.symbol: featured_data[args.symbol]}
    peer_tickers = [t for t in featured_data.keys() if t != args.symbol]
    for pt in peer_tickers[: args.n_peers]:
        extended[pt] = featured_data[pt]

    device = get_device(args.device)
    print(f"  Device: {device}  Primary: {args.symbol}  Peers: {peer_tickers[:args.n_peers]}")

    train_sets, val_sets, scaler = build_datasets(extended, market_features, args)
    # Keep only the dataset for the primary stock (peers were just for the encoder)
    train_sets = [d for d in train_sets if d.symbol == args.symbol]
    val_sets   = [d for d in val_sets   if d.symbol.startswith(args.symbol)]

    if not train_sets:
        raise RuntimeError(f"No train samples for {args.symbol}")

    n_tr = sum(len(d) for d in train_sets)
    n_va = sum(len(d) for d in val_sets)
    print(f"\n  Single-stock: {n_tr:,} train + {n_va:,} val for {args.symbol}")

    model   = build_v7_model(args, device)
    history = train_v7(
        model, train_sets, val_sets, device,
        epochs          = args.epochs,
        batch_size      = args.batch_size,
        lr              = args.lr,
        weight_decay    = args.weight_decay,
        patience        = args.patience,
        warmup_epochs   = args.warmup_epochs,
        swa_start       = args.swa_start,
        label_smoothing = args.label_smoothing,
        loss_weights    = {
            "barrier": args.barrier_weight,
            "vol":     args.vol_weight,
            "mag":     args.mag_weight,
        },
        seed = args.seed,
    )

    model.load_state_dict(history["best_state"])
    save_artifacts(model, scaler, args, best_state=history["best_state"])
    return model, scaler, history


# ─── MODE: finetune (load pretrained → adapt to one stock) ────────────────────
def run_finetune(args):
    print("=" * 70)
    print(f"  MODE: FINETUNE — adapt pretrained model to {args.symbol}")
    print("=" * 70)

    device = get_device(args.device)
    print(f"  Device: {device}")

    print("\nLoading pretrained weights...")
    model, scaler, cfg = load_artifacts(args, device)
    model.train()
    print(f"  Loaded from: {args.weights_path}")

    # Need full data so peers come from other stocks too
    args.mode = "pretrain"
    featured_data, market_features, _ = load_all_data(args)
    args.mode = "finetune"

    if args.symbol not in featured_data:
        raise RuntimeError(f"--symbol '{args.symbol}' not in loaded tickers")

    extended = {args.symbol: featured_data[args.symbol]}
    for pt in [t for t in featured_data.keys() if t != args.symbol][: args.n_peers]:
        extended[pt] = featured_data[pt]

    train_sets, val_sets, _ = build_datasets(
        extended, market_features, args, scaler=scaler,
    )
    train_sets = [d for d in train_sets if d.symbol == args.symbol]
    val_sets   = [d for d in val_sets   if d.symbol.startswith(args.symbol)]

    n_tr = sum(len(d) for d in train_sets)
    n_va = sum(len(d) for d in val_sets)
    print(f"\n  Fine-tune: {n_tr:,} train + {n_va:,} val for {args.symbol}")

    # Use a smaller LR for fine-tuning + fewer epochs
    finetune_lr     = args.lr / 5
    finetune_epochs = max(40, args.epochs // 3)
    print(f"  Fine-tune LR: {finetune_lr:.2e}  epochs={finetune_epochs}")

    history = train_v7(
        model, train_sets, val_sets, device,
        epochs          = finetune_epochs,
        batch_size      = args.batch_size,
        lr              = finetune_lr,
        weight_decay    = args.weight_decay,
        patience        = max(15, args.patience // 2),
        warmup_epochs   = 2,
        swa_start       = max(20, finetune_epochs // 2),
        label_smoothing = args.label_smoothing,
        loss_weights    = {
            "barrier": args.barrier_weight,
            "vol":     args.vol_weight,
            "mag":     args.mag_weight,
        },
        seed = args.seed,
    )

    model.load_state_dict(history["best_state"])
    # Save under separate filename so we don't overwrite the pretrained
    ft_weights = args.weights_path.replace(".pth", f"_finetune_{args.symbol}.pth")
    args.weights_path = ft_weights
    save_artifacts(model, scaler, args, best_state=history["best_state"])
    print(f"\nFine-tuned weights saved to: {ft_weights}")
    return model, scaler, history


# ─── MODE: evaluate (load weights, run validation per-stock) ──────────────────
def run_evaluate(args):
    print("=" * 70)
    print(f"  MODE: EVALUATE — per-stock + filtered analysis")
    print("=" * 70)

    device = get_device(args.device)
    print(f"  Device: {device}")

    model, scaler, cfg = load_artifacts(args, device)
    print(f"  Loaded from: {args.weights_path}")

    featured_data, market_features, _ = load_all_data(args)
    _, val_sets, _ = build_datasets(featured_data, market_features, args, scaler=scaler)

    print("\n" + "=" * 70)
    print("  PER-STOCK EVALUATION")
    print("=" * 70)
    print(f"  {'Stock':<22} {'Raw Acc':>8} {'Filt Acc':>9} {'Filt Rate':>10}  Class probs (D/U/N)")
    print("  " + "-" * 75)

    raw_threshold    = 0.45
    margin_threshold = 0.10

    for vds in val_sets:
        n = len(vds)
        if n == 0: continue
        raw_correct = filt_correct = filt_total = 0
        cls_counts = {0: 0, 1: 0, 2: 0}

        with torch.no_grad():
            for i in range(n):
                sample = vds[i]
                out = model(
                    sample["primary"].unsqueeze(0).to(device),
                    sample["peers"]  .unsqueeze(0).to(device),
                    sample["market"] .unsqueeze(0).to(device),
                )
                probs = F.softmax(out["barrier_logits"][0], dim=-1)
                sorted_p, sorted_i = torch.sort(probs, descending=True)
                top_class = int(sorted_i[0].item())
                top_prob  = float(sorted_p[0].item())
                margin    = float(sorted_p[0].item() - sorted_p[1].item())
                true_cls  = int(sample["barrier"].item())

                cls_counts[top_class] += 1
                if top_class == true_cls:
                    raw_correct += 1
                if top_prob >= raw_threshold and margin >= margin_threshold:
                    filt_total += 1
                    if top_class == true_cls:
                        filt_correct += 1

        raw_acc  = raw_correct / n
        filt_acc = (filt_correct / filt_total) if filt_total else 0.0
        filt_rt  = filt_total / n
        d_pct = cls_counts[0] / n
        u_pct = cls_counts[1] / n
        n_pct = cls_counts[2] / n
        print(f"  {vds.symbol:<22} {raw_acc:>7.2%}  {filt_acc:>7.2%}  {filt_rt:>9.1%}   "
              f"{d_pct:.0%}/{u_pct:.0%}/{n_pct:.0%}")


# ─── argparse ────────────────────────────────────────────────────────────────
def build_arg_parser():
    p = argparse.ArgumentParser(
        description="StockForecastNet V7 — Multi-task triple-barrier trainer",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="""\
Examples:
  python train_v3.py --mode pretrain
  python train_v3.py --mode pretrain --symbols TCS,INFY,WIPRO,HCLTECH,TECHM --epochs 100
  python train_v3.py --mode single --symbol TCS
  python train_v3.py --mode finetune --symbol TCS --weights_path pretrained_v7.pth
  python train_v3.py --mode evaluate --weights_path pretrained_v7.pth
  python train_v3.py --mode pretrain --device mps          (Apple Silicon Mac)
  python train_v3.py --mode pretrain --force_refresh       (skip cache, re-download)
""",
    )
    # Mode + data
    p.add_argument("--mode",         default="pretrain",
                   choices=["pretrain", "single", "finetune", "evaluate"])
    p.add_argument("--symbol",       default=DEFAULT_CFG["symbol"],
                   help="single-stock symbol for --mode single/finetune")
    p.add_argument("--symbols",      default=DEFAULT_CFG["symbols"],
                   help="comma-separated symbols for --mode pretrain/evaluate")
    p.add_argument("--market_symbol", default=DEFAULT_CFG["market_symbol"],
                   help="ticker for market context (default: ^NSEI = NIFTY 50)")
    p.add_argument("--yf_suffix",    default=DEFAULT_CFG["yf_suffix"],
                   help="Yahoo Finance suffix appended to NSE symbols")
    p.add_argument("--start_date",   default=DEFAULT_CFG["start_date"])
    p.add_argument("--end_date",     default=DEFAULT_CFG["end_date"])
    p.add_argument("--data_dir",     default=DEFAULT_CFG["data_dir"])
    p.add_argument("--force_refresh", action="store_true",
                   help="re-download from yfinance even if local cache exists")

    # Architecture
    p.add_argument("--seq_len",       type=int,   default=DEFAULT_CFG["seq_len"])
    p.add_argument("--view_seq_len",  type=int,   default=DEFAULT_CFG["view_seq_len"])
    p.add_argument("--n_peers",       type=int,   default=DEFAULT_CFG["n_peers"])
    p.add_argument("--patch_size",    type=int,   default=DEFAULT_CFG["patch_size"])
    p.add_argument("--stride",        type=int,   default=DEFAULT_CFG["stride"])
    p.add_argument("--d_model",       type=int,   default=DEFAULT_CFG["d_model"])
    p.add_argument("--n_heads",       type=int,   default=DEFAULT_CFG["n_heads"])
    p.add_argument("--n_layers",      type=int,   default=DEFAULT_CFG["n_layers"])
    p.add_argument("--d_ff",          type=int,   default=DEFAULT_CFG["d_ff"])
    p.add_argument("--dropout",       type=float, default=DEFAULT_CFG["dropout"])
    p.add_argument("--drop_path",     type=float, default=DEFAULT_CFG["drop_path"])

    # Triple-barrier
    p.add_argument("--barrier_mult",  type=float, default=DEFAULT_CFG["barrier_mult"],
                   help="barriers at ±barrier_mult × ATR (smaller=tighter, default 1.0)")
    p.add_argument("--time_barrier",  type=int,   default=DEFAULT_CFG["time_barrier"],
                   help="vertical barrier in days (default 5)")

    # Training
    p.add_argument("--epochs",        type=int,   default=DEFAULT_CFG["epochs"])
    p.add_argument("--batch_size",    type=int,   default=DEFAULT_CFG["batch_size"])
    p.add_argument("--lr",            type=float, default=DEFAULT_CFG["lr"])
    p.add_argument("--weight_decay",  type=float, default=DEFAULT_CFG["weight_decay"])
    p.add_argument("--patience",      type=int,   default=DEFAULT_CFG["patience"])
    p.add_argument("--warmup_epochs", type=int,   default=DEFAULT_CFG["warmup_epochs"])
    p.add_argument("--swa_start",     type=int,   default=DEFAULT_CFG["swa_start"])
    p.add_argument("--label_smoothing", type=float, default=DEFAULT_CFG["label_smoothing"])
    p.add_argument("--barrier_weight", type=float, default=DEFAULT_CFG["barrier_weight"])
    p.add_argument("--vol_weight",    type=float, default=DEFAULT_CFG["vol_weight"])
    p.add_argument("--mag_weight",    type=float, default=DEFAULT_CFG["mag_weight"])

    # Split
    p.add_argument("--val_split",     type=float, default=DEFAULT_CFG["val_split"])
    p.add_argument("--gap",           type=int,   default=DEFAULT_CFG["gap"])
    p.add_argument("--noise_threshold", type=float, default=DEFAULT_CFG["noise_threshold"])

    # I/O
    p.add_argument("--weights_path", default=DEFAULT_CFG["weights_path"])
    p.add_argument("--config_path",  default=DEFAULT_CFG["config_path"])
    p.add_argument("--scaler_path",  default=DEFAULT_CFG["scaler_path"])

    # Misc
    p.add_argument("--seed",         type=int,   default=DEFAULT_CFG["seed"])
    p.add_argument("--device",       default=DEFAULT_CFG["device"],
                   choices=["auto", "cpu", "cuda", "mps"])

    return p


def main():
    args = build_arg_parser().parse_args()

    print("=" * 70)
    print(f"  StockForecastNet V7  |  mode = {args.mode}")
    print("=" * 70)
    print(f"  symbols={args.symbols}")
    print(f"  symbol ={args.symbol}")
    print(f"  dates  = {args.start_date} → {args.end_date}")
    print(f"  arch   = d_model={args.d_model}, n_layers={args.n_layers}, "
          f"n_peers={args.n_peers}")
    print(f"  train  = epochs={args.epochs}, batch={args.batch_size}, "
          f"lr={args.lr:g}, patience={args.patience}")
    print(f"  output = {args.weights_path}")

    if args.mode == "pretrain":
        run_pretrain(args)
    elif args.mode == "single":
        run_single(args)
    elif args.mode == "finetune":
        run_finetune(args)
    elif args.mode == "evaluate":
        run_evaluate(args)
    else:
        raise ValueError(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    main()