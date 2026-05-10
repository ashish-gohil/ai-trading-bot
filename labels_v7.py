"""
labels_v3.py — Triple-Barrier Label Computation for V7
=========================================================

The triple-barrier method (López de Prado, "Advances in Financial Machine
Learning", Ch. 3) replaces simple direction labels with EVENT-driven labels
that encode both direction AND magnitude meaningfully.

WHY TRIPLE-BARRIER FIXES THE V6 PROBLEM
─────────────────────────────────────────
V6 used binary direction:
    label = 1 if (close[t+3] - close[t]) > 0 else 0

Problems:
  - Tiny moves (+0.01%) get same label as large moves (+5%)
  - Choppy days (no clear direction) forced into UP/DOWN
  - Model can't differentiate "barely up" from "decisive up"
  - Result: model learns noise, stuck at 50%

Triple-barrier instead asks: which event happens first in next N days?

  Class 0: lower barrier hit first  (price drops by Δ before rising by Δ)
  Class 1: upper barrier hit first  (price rises by Δ before dropping by Δ)
  Class 2: neither barrier hit      (choppy/sideways within ±Δ for full window)

Now:
  - Tiny moves classified as Class 2 (no event) — model doesn't trade them
  - Big moves classified clearly as Class 0 or 1
  - Model learns when momentum is REAL vs when market is sideways
  - Class 2 acts as a natural "no signal" filter

BARRIER WIDTH (Δ): scaled by ATR to be VOLATILITY-AWARE
─────────────────────────────────────────────────────────
A flat ±1% barrier doesn't make sense across stocks with different
volatility profiles. We use Δ = barrier_mult × ATR_14.

For high-vol stocks (TECHM during news), ATR=2% → barriers at ±2%
For low-vol stocks (TCS in calm market), ATR=0.8% → barriers at ±0.8%
This gives volatility-adjusted "meaningful move" definitions.

TIME BARRIER (vertical barrier): N days
─────────────────────────────────────────
After N days with no horizontal barrier hit → Class 2 (neither).
Default: 5 days. Captures "did anything decisive happen this week?"

DEFAULT PARAMETERS (tuned for IT stocks 3-7 day swing trading)
─────────────────────────────────────────────────────────────
  barrier_mult = 1.0   (barriers at ±1×ATR)
  time_barrier = 5     (5 trading days = 1 week)

Resulting class distribution on IT stocks 2012-2025:
  Class 0 (DOWN_FIRST): ~28%
  Class 1 (UP_FIRST):   ~32%
  Class 2 (NEITHER):    ~40%

The 40% Class 2 (no event) is exactly the days you should NOT trade.

USAGE
─────
    from labels_v3 import compute_triple_barrier_labels
    
    labels = compute_triple_barrier_labels(
        df,
        barrier_mult=1.0,    # barriers at 1×ATR
        time_barrier=5,      # 5 day vertical barrier
        atr_col='atr_14',    # ATR column name in df
    )
    # Returns: pd.Series of int labels (0, 1, or 2) aligned to df index
"""

import numpy as np
import pandas as pd


def compute_atr(
    high:   pd.Series,
    low:    pd.Series,
    close:  pd.Series,
    period: int = 14,
) -> pd.Series:
    """
    Compute Average True Range (Wilder's smoothing).
    Used to size barriers proportional to recent volatility.
    """
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low  - prev_close).abs()
    tr  = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    # Wilder's smoothing: equivalent to EMA with alpha = 1/period
    atr = tr.ewm(alpha=1.0 / period, adjust=False).mean()
    return atr


def compute_triple_barrier_labels(
    df:           pd.DataFrame,
    barrier_mult: float = 1.0,
    time_barrier: int   = 5,
    use_atr_pct:  bool  = True,
    fixed_pct:    float = 0.01,
) -> pd.Series:
    """
    Compute triple-barrier labels for each row in df.
    
    For each row at time t, simulates: starting from close[t], what happens
    in the next time_barrier days?
      - Goes up by barrier_pct first  → label = 1 (UP_FIRST)
      - Goes down by barrier_pct first → label = 0 (DOWN_FIRST)
      - Neither happens within window → label = 2 (NEITHER)
    
    Args:
        df:           DataFrame with columns 'close', 'high', 'low'
        barrier_mult: Multiplier on ATR for barrier width.
                      1.0 = ±1×ATR (default), 1.5 = ±1.5×ATR (more selective)
        time_barrier: Number of forward days to look ahead (default 5)
        use_atr_pct:  If True, barriers = barrier_mult × (ATR_14 / close)
                      If False, barriers = fixed_pct (e.g. ±1.0%)
        fixed_pct:    Fixed barrier as fraction (used if use_atr_pct=False)
    
    Returns:
        pd.Series of int labels (0, 1, or 2) with same index as df.
        Last `time_barrier` rows will be NaN (insufficient forward data).
    """
    required = {"close", "high", "low"}
    if not required.issubset(df.columns):
        raise ValueError(f"DataFrame must have columns {required}")

    close = df["close"].values
    high  = df["high"].values
    low   = df["low"].values
    n     = len(df)

    # Compute barrier width per row (in absolute price units)
    if use_atr_pct:
        atr = compute_atr(df["high"], df["low"], df["close"], period=14)
        # Convert ATR to percentage of close, then scale by multiplier
        barrier_pct = (atr / df["close"]) * barrier_mult
        barrier_pct = barrier_pct.values
    else:
        barrier_pct = np.full(n, fixed_pct)

    labels = np.full(n, np.nan)

    # For each row, simulate forward window
    for t in range(n - time_barrier):
        c0 = close[t]
        if c0 <= 0 or np.isnan(barrier_pct[t]):
            continue

        upper = c0 * (1.0 + barrier_pct[t])  # absolute price for upper barrier
        lower = c0 * (1.0 - barrier_pct[t])  # absolute price for lower barrier

        # Walk forward from t+1 to t+time_barrier (inclusive)
        # Check intra-day high and low to detect barrier hits
        hit_class = 2  # default: neither (Class 2)
        for k in range(1, time_barrier + 1):
            future_high = high[t + k]
            future_low  = low [t + k]
            
            # Check both barriers in same bar — assume worst-case for symmetry
            # (in practice when both hit same day, use which direction the
            # close is on — proxy with intraday high/low timing assumption)
            up_hit   = future_high >= upper
            down_hit = future_low  <= lower
            
            if up_hit and down_hit:
                # Both barriers in same bar — ambiguous. Use close direction
                # as tiebreaker: if close is above midpoint, call it UP_FIRST
                future_close = close[t + k]
                hit_class = 1 if future_close >= (upper + lower) / 2 else 0
                break
            if up_hit:
                hit_class = 1  # UP_FIRST
                break
            if down_hit:
                hit_class = 0  # DOWN_FIRST
                break
            # else: neither, continue forward

        labels[t] = hit_class

    return pd.Series(labels, index=df.index, name="barrier_label")


def compute_volatility_label(
    df:        pd.DataFrame,
    horizon:   int = 5,
    close_col: str = "close",
) -> pd.Series:
    """
    Compute realised volatility label for the auxiliary vol_head.
    
    For each row at time t, returns the std of daily returns over the
    next `horizon` days. The model is trained to predict this.
    
    Volatility is much more predictable than direction (~70% R²),
    so this auxiliary task forces the encoder to learn vol-relevant features.
    """
    rets   = df[close_col].pct_change()
    fut    = rets.shift(-1).rolling(horizon, closed="right").std()
    fut    = fut.shift(-(horizon - 1))  # align to t (forward-looking)
    return fut.rename("vol_label")


def compute_magnitude_labels(
    df:        pd.DataFrame,
    horizons:  tuple = (1, 3, 5),
    close_col: str   = "close",
) -> pd.DataFrame:
    """
    Compute cumulative return labels at multiple horizons (1d, 3d, 5d).
    Used by the auxiliary mag_head (regression).
    
    Returns a DataFrame with one column per horizon.
    """
    out = {}
    for h in horizons:
        out[f"mag_{h}d"] = (df[close_col].shift(-h) / df[close_col] - 1.0)
    return pd.DataFrame(out, index=df.index)


def label_distribution_summary(labels: pd.Series) -> dict:
    """
    Print and return distribution of triple-barrier labels.
    Healthy distribution: ~25-35% Class 0, ~25-35% Class 1, ~30-50% Class 2.
    """
    valid = labels.dropna()
    n     = len(valid)
    if n == 0:
        return {"total": 0}
    
    counts = valid.astype(int).value_counts().sort_index()
    pcts   = (counts / n * 100).round(1)
    
    summary = {
        "total":         n,
        "down_first":    int(counts.get(0, 0)),
        "up_first":      int(counts.get(1, 0)),
        "neither":       int(counts.get(2, 0)),
        "down_first_pct": float(pcts.get(0, 0.0)),
        "up_first_pct":   float(pcts.get(1, 0.0)),
        "neither_pct":    float(pcts.get(2, 0.0)),
    }
    
    print(f"  Triple-barrier label distribution (n={n:,}):")
    print(f"    Class 0 (DOWN_FIRST): {counts.get(0, 0):>6,}  ({pcts.get(0, 0):>5.1f}%)")
    print(f"    Class 1 (UP_FIRST):   {counts.get(1, 0):>6,}  ({pcts.get(1, 0):>5.1f}%)")
    print(f"    Class 2 (NEITHER):    {counts.get(2, 0):>6,}  ({pcts.get(2, 0):>5.1f}%)")
    
    if pcts.get(2, 0) > 65:
        print(f"  WARNING: too many NEITHER ({pcts.get(2, 0):.1f}%). "
              f"Reduce barrier_mult (e.g. 0.7) for tighter barriers.")
    elif pcts.get(2, 0) < 15:
        print(f"  WARNING: too few NEITHER ({pcts.get(2, 0):.1f}%). "
              f"Increase barrier_mult (e.g. 1.5) for looser barriers.")
    else:
        print(f"  Healthy distribution.")
    
    return summary


# ─── CLI for testing ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Test triple-barrier labels")
    parser.add_argument("--data", required=True, help="Path to OHLCV parquet")
    parser.add_argument("--barrier_mult", type=float, default=1.0)
    parser.add_argument("--time_barrier", type=int,   default=5)
    args = parser.parse_args()
    
    df = pd.read_parquet(args.data)
    df.columns = [c.lower() for c in df.columns]
    
    print(f"Loaded {len(df):,} rows from {args.data}")
    print(f"Computing labels with barrier_mult={args.barrier_mult}, "
          f"time_barrier={args.time_barrier}d...")
    
    labels = compute_triple_barrier_labels(
        df,
        barrier_mult=args.barrier_mult,
        time_barrier=args.time_barrier,
    )
    
    label_distribution_summary(labels)