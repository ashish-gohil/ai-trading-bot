"""
dataset_v3.py — V7 Multi-Asset Dataset
==========================================
Returns sliding-window samples that include:
  - primary stock (B, 90, 56)
  - K peer stocks (B, 4, 90, 56)
  - market context (B, 90, 8)
  - barrier label (3-class), vol label, mag label

KEY DIFFERENCES vs V6 dataset_v2
─────────────────────────────────
V6 returned: (x, time_features, y_seq) where y_seq = future cumulative returns.
V7 returns: (primary, peers, market, barrier, vol, mag) with much richer labels.

Triple-barrier labels (Class 0/1/2) replace V6's noisy binary direction.
Vol and mag are auxiliary regression targets that regularise training.
"""

import math
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from features_v7 import (
    FEATURE_COLS,
    MARKET_FEATURE_COLS,
    align_peer_data,
)
from labels_v7 import (
    compute_triple_barrier_labels,
    compute_volatility_label,
    compute_magnitude_labels,
)


# ═══════════════════════════════════════════════════════════════════════════════
# Cyclic calendar features (same as V6 — re-implemented for self-containment)
# ═══════════════════════════════════════════════════════════════════════════════

def extract_time_features(
    df:           pd.DataFrame,
    window_start: int,
    window_len:   int,
) -> np.ndarray:
    """Cyclic sin/cos encoding of month / weekday / day-of-month.

    Returns: (window_len, 6) array
      cols: [month_sin, month_cos, dow_sin, dow_cos, dom_sin, dom_cos]
    """
    if "datetime" not in df.columns:
        return np.zeros((window_len, 6), dtype=np.float32)

    dt = pd.to_datetime(df["datetime"]).dt
    months = dt.month.values     [window_start : window_start + window_len]
    dows   = dt.dayofweek.values [window_start : window_start + window_len]
    doms   = dt.day.values       [window_start : window_start + window_len]

    out = np.zeros((window_len, 6), dtype=np.float32)
    out[:, 0] = np.sin(2 * np.pi * months / 12)
    out[:, 1] = np.cos(2 * np.pi * months / 12)
    out[:, 2] = np.sin(2 * np.pi * dows   / 5)
    out[:, 3] = np.cos(2 * np.pi * dows   / 5)
    out[:, 4] = np.sin(2 * np.pi * doms   / 31)
    out[:, 5] = np.cos(2 * np.pi * doms   / 31)
    return out


# ═══════════════════════════════════════════════════════════════════════════════
# StockDatasetV3 — single-stock V7 dataset
# ═══════════════════════════════════════════════════════════════════════════════

class StockDatasetV3(Dataset):
    """V7 Multi-Asset Dataset.

    Each sample is a tuple of dicts:

        sample = {
            "primary":  (90, 56)  scaled primary stock features
            "peers":    (K, 90, 56)  K peer stocks aligned to same dates
            "market":   (90, 8)   market context features
            "time":     (90, 6)   cyclic calendar features (currently unused
                                  but kept for compatibility / future use)
            "barrier":  int       triple-barrier class label {0, 1, 2}
            "vol":      float     5-day realised vol label (auxiliary)
            "mag":      (3,)      cumulative returns at horizons (1d, 3d, 5d)
        }

    Args:
      primary_df:        featured DataFrame (must include FEATURE_COLS,
                         plus 'close', 'high', 'low', 'datetime')
      peer_dfs:          list of K featured DataFrames (peer stocks)
      market_features:   DataFrame with MARKET_FEATURE_COLS aligned to primary's index
      window:            input window size (default 90)
      n_peers:           expected K (default 4)
      barrier_mult:      barrier width = barrier_mult × ATR (default 1.0)
      time_barrier:      forward window for triple-barrier (default 5)
      mag_horizons:      tuple of horizons for magnitude labels
      noise_threshold:   skip samples where |3-day return| < this (anti-noise)
                         set 0 for backtest, ~0.001 for training
      scaler:            sklearn-style scaler for primary features (must already
                         be fit on training data)
      peer_scaler:       optional separate scaler for peer features (defaults to scaler)
      market_scaler:     optional scaler for market features
      symbol:            label for printing
    """

    def __init__(
        self,
        primary_df:       pd.DataFrame,
        peer_dfs:         Optional[List[pd.DataFrame]] = None,
        market_features:  Optional[pd.DataFrame]      = None,
        window:           int   = 90,
        n_peers:          int   = 4,
        barrier_mult:     float = 1.0,
        time_barrier:     int   = 5,
        mag_horizons:     Tuple[int, ...] = (1, 3, 5),
        noise_threshold:  float = 0.0,
        scaler            = None,
        peer_scaler       = None,
        market_scaler     = None,
        symbol:           str   = "STOCK",
    ):
        super().__init__()
        self.symbol         = symbol
        self.window         = window
        self.n_peers        = n_peers
        self.mag_horizons   = mag_horizons

        # ── 1. Validate columns ──────────────────────────────────────────────
        missing = [c for c in FEATURE_COLS if c not in primary_df.columns]
        if missing:
            raise ValueError(f"primary_df missing FEATURE_COLS: {missing[:3]}...")
        for must in ["close", "high", "low"]:
            if must not in primary_df.columns:
                raise ValueError(f"primary_df missing OHLC column: {must}")

        # Reset index so .iloc and integer arithmetic work cleanly
        primary_df = primary_df.reset_index(drop=True)

        # ── 2. Compute labels (triple-barrier + vol + mag) ───────────────────
        barrier_lbl = compute_triple_barrier_labels(
            primary_df, barrier_mult=barrier_mult, time_barrier=time_barrier,
        )
        vol_lbl = compute_volatility_label(primary_df, horizon=time_barrier)
        mag_lbl = compute_magnitude_labels(primary_df, horizons=mag_horizons)

        # ── 3. Determine valid sample indices ────────────────────────────────
        max_horizon = max(time_barrier, max(mag_horizons))
        last_valid  = len(primary_df) - max_horizon - 1
        first_valid = window - 1   # need `window` rows of history before t

        # Apply noise filter on PRIMARY 3-day return if requested
        prim_close   = primary_df["close"].values
        valid_idx    = []
        for t in range(first_valid, last_valid + 1):
            # Need barrier label to be defined at this t
            if pd.isna(barrier_lbl.iloc[t]):
                continue
            # Anti-noise filter: skip days where 3-day move is tiny
            if noise_threshold > 0:
                if t + 3 < len(prim_close):
                    abs_3d = abs(prim_close[t + 3] / prim_close[t] - 1.0)
                    if abs_3d < noise_threshold:
                        continue
            valid_idx.append(t)

        if len(valid_idx) == 0:
            raise ValueError(f"No valid samples for {symbol}: "
                             f"len={len(primary_df)}, window={window}")

        self.valid_idx = np.asarray(valid_idx, dtype=np.int64)

        # ── 4. Pre-scale primary features for fast access ────────────────────
        primary_raw    = primary_df[FEATURE_COLS].values.astype(np.float32)
        if scaler is not None:
            primary_scl = scaler.transform(primary_raw).astype(np.float32)
        else:
            primary_scl = primary_raw
        self.primary_scl = primary_scl

        # ── 5. Pre-scale peer features ───────────────────────────────────────
        if peer_dfs is None:
            peer_dfs = []
        peer_arr = align_peer_data(primary_df, peer_dfs, n_peers=n_peers)
        # peer_arr shape: (T, K, F)
        if peer_scaler is None:
            peer_scaler = scaler
        if peer_scaler is not None:
            T, K, F = peer_arr.shape
            peer_arr = peer_scaler.transform(
                peer_arr.reshape(-1, F)
            ).reshape(T, K, F).astype(np.float32)
        self.peer_arr = peer_arr.astype(np.float32)

        # ── 6. Align market features ─────────────────────────────────────────
        if market_features is None:
            # Fall back to zero market context
            self.market_arr = np.zeros(
                (len(primary_df), len(MARKET_FEATURE_COLS)), dtype=np.float32
            )
        else:
            if "datetime" in primary_df.columns:
                primary_idx = pd.DatetimeIndex(primary_df["datetime"])
            else:
                primary_idx = primary_df.index
            market_aligned = market_features.reindex(primary_idx).ffill().fillna(0.0)
            market_aligned = market_aligned[MARKET_FEATURE_COLS]
            mkt_arr = market_aligned.values.astype(np.float32)
            if market_scaler is not None:
                mkt_arr = market_scaler.transform(mkt_arr).astype(np.float32)
            self.market_arr = mkt_arr

        # ── 7. Cache labels as numpy arrays ──────────────────────────────────
        self.barrier_arr = barrier_lbl.values.astype(np.float32)  # may have NaN at end
        self.vol_arr     = vol_lbl.values.astype(np.float32)
        self.mag_arr     = mag_lbl.values.astype(np.float32)

        # Primary-direction labels for balanced sampling
        # 1 if barrier == 1 (UP_FIRST), 0 otherwise
        primary_labels = np.zeros(len(self.valid_idx), dtype=np.float32)
        for i, t in enumerate(self.valid_idx):
            primary_labels[i] = 1.0 if int(self.barrier_arr[t]) == 1 else 0.0
        self._primary_labels = torch.from_numpy(primary_labels)

        # Date metadata for printing
        if "datetime" in primary_df.columns:
            self._dates = pd.to_datetime(primary_df["datetime"]).dt.date.values
        else:
            self._dates = None

    def __len__(self) -> int:
        return len(self.valid_idx)

    def __getitem__(self, i: int) -> dict:
        t = int(self.valid_idx[i])

        start = t - self.window + 1
        end   = t + 1

        # Primary stock window
        primary = self.primary_scl[start:end]                    # (window, 56)

        # Peer stocks window
        peers = self.peer_arr[start:end]                          # (window, K, 56)
        peers = np.transpose(peers, (1, 0, 2))                    # (K, window, 56)

        # Market context window
        market = self.market_arr[start:end]                       # (window, 8)

        # Time features for the same window
        # NOTE: we don't have direct access to the original DF here for
        # extract_time_features, but we already produced cyclic features
        # if needed. For now return zeros to keep training stream simple.
        time_feats = np.zeros((self.window, 6), dtype=np.float32)

        # Labels at time t
        barrier = int(self.barrier_arr[t])
        vol     = float(self.vol_arr[t])    if not np.isnan(self.vol_arr[t])    else 0.0
        mag     = self.mag_arr[t]                                  # (n_horizons,)
        mag     = np.nan_to_num(mag, nan=0.0).astype(np.float32)

        return {
            "primary": torch.from_numpy(primary),
            "peers":   torch.from_numpy(peers),
            "market":  torch.from_numpy(market),
            "time":    torch.from_numpy(time_feats),
            "barrier": torch.tensor(barrier, dtype=torch.long),
            "vol":     torch.tensor(vol,     dtype=torch.float32),
            "mag":     torch.from_numpy(mag),
        }

    def summary(self):
        n = len(self.valid_idx)
        labels = self._primary_labels.numpy()
        n_up = int((labels == 1).sum())
        n_other = int((labels == 0).sum())
        date_range = ""
        if self._dates is not None and n > 0:
            d_start = self._dates[self.valid_idx[0]]
            d_end   = self._dates[self.valid_idx[-1]]
            date_range = f" [{d_start} → {d_end}]"
        print(f"  {self.symbol:<22} samples={n:,}  UP_FIRST={n_up} other={n_other}{date_range}")


# ═══════════════════════════════════════════════════════════════════════════════
# Multi-stock builder
# ═══════════════════════════════════════════════════════════════════════════════

def build_multi_stock_v3_dataset(
    featured_data:    dict,
    market_features:  Optional[pd.DataFrame] = None,
    val_split:        float = 0.2,
    gap:              int   = 10,
    window:           int   = 90,
    n_peers:          int   = 4,
    barrier_mult:     float = 1.0,
    time_barrier:     int   = 5,
    noise_threshold:  float = 0.0,
    scaler            = None,
):
    """Build train+val multi-stock V3 datasets with chronological split.

    Args:
      featured_data: dict of {ticker → primary featured DataFrame}.
                     Each must include FEATURE_COLS + close + high + low + datetime.
      market_features: optional market DataFrame with MARKET_FEATURE_COLS.
      val_split: fraction held out for validation chronologically.
      gap: days between train end and val start.
      n_peers: peers per primary. The K peers of TCS are chosen from the
               other stocks in featured_data (excluding TCS itself).
      scaler: pre-fit RobustScaler for primary FEATURE_COLS. If None, fits
              one on all training rows automatically.

    Returns:
      train_datasets: list of StockDatasetV3 (one per primary stock)
      val_datasets:   list of StockDatasetV3
      scaler:         the fit (or passed-through) scaler
    """
    from sklearn.preprocessing import RobustScaler

    tickers = list(featured_data.keys())

    # 1. Chronological split per stock
    train_dfs, val_dfs = {}, {}
    for tk, df in featured_data.items():
        n   = len(df)
        nv  = int(n * val_split)
        nt  = n - nv - gap
        if nt < window + 50:
            print(f"  SKIP {tk}: only {nt} train rows (need {window + 50}+)")
            continue
        train_dfs[tk] = df.iloc[:nt].copy().reset_index(drop=True)
        val_dfs[tk]   = df.iloc[nt + gap:].copy().reset_index(drop=True)

    # 2. Fit scaler on combined training data if not provided
    if scaler is None:
        combined = np.vstack([df[FEATURE_COLS].values for df in train_dfs.values()])
        scaler   = RobustScaler().fit(combined)
        print(f"  Fitted RobustScaler on {len(combined):,} training rows")

    # 3. Build datasets
    train_sets, val_sets = [], []
    for primary_tk in tickers:
        if primary_tk not in train_dfs:
            continue
        peers = [df for tk, df in featured_data.items() if tk != primary_tk]
        peers = peers[:n_peers]

        try:
            ds_tr = StockDatasetV3(
                primary_df       = train_dfs[primary_tk],
                peer_dfs         = peers,
                market_features  = market_features,
                window           = window,
                n_peers          = n_peers,
                barrier_mult     = barrier_mult,
                time_barrier     = time_barrier,
                noise_threshold  = noise_threshold,
                scaler           = scaler,
                symbol           = primary_tk,
            )
            ds_tr.summary()
            train_sets.append(ds_tr)
        except ValueError as e:
            print(f"  SKIP train {primary_tk}: {e}")

        try:
            ds_va = StockDatasetV3(
                primary_df       = val_dfs[primary_tk],
                peer_dfs         = peers,
                market_features  = market_features,
                window           = window,
                n_peers          = n_peers,
                barrier_mult     = barrier_mult,
                time_barrier     = time_barrier,
                noise_threshold  = noise_threshold,
                scaler           = scaler,
                symbol           = primary_tk + "(val)",
            )
            val_sets.append(ds_va)
        except ValueError as e:
            print(f"  SKIP val {primary_tk}: {e}")

    return train_sets, val_sets, scaler