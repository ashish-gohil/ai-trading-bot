"""
features_v3.py — Extended Features for V7
============================================
Builds on V6's `features_v2.add_features_v2()` (56 stationary features)
and adds two new feature groups for V7's cross-asset and market context.

V6 had 56 PRIMARY stock features per row.
V7 adds:
  - PEER STOCKS: same 56 features computed for K=4 peer IT stocks.
                 Returned as separate tensor with shape (T, K, 56).
  - MARKET CTX:  8 market features (NIFTY return, USD/INR, vol proxies, etc.)
                 Returned as (T, 8).

These extra streams feed V7's CrossAssetAttention and MarketEncoder.

USAGE
─────
    from features_v3 import (
        FEATURE_COLS,           # same 56 columns as V6
        MARKET_FEATURE_COLS,    # 8 market context columns
        add_features_v2,        # re-exported from features_v2 unchanged
        build_market_features,  # NEW: market context from a market df
        align_peer_data,        # NEW: aligns K peer stocks to a primary stock
    )

The 56 primary features are unchanged from V6 — V7 ADDS to them.
"""

import numpy as np
import pandas as pd

# Re-export V6 primary features unchanged
from features_v2 import (
    FEATURE_COLS,        # noqa: F401  (canonical 56-feature list)
    add_features_v2,     # noqa: F401  (compute primary features)
)


# ═══════════════════════════════════════════════════════════════════════════════
# Market context features (V7-only)
# ═══════════════════════════════════════════════════════════════════════════════

MARKET_FEATURE_COLS = [
    "nifty_ret_1d",      # NIFTY 50 daily return
    "nifty_ret_5d",      # NIFTY 5-day cumulative return
    "nifty_vol_20d",     # NIFTY 20-day volatility (proxy for VIX)
    "usd_inr_ret_1d",    # USD/INR 1-day return (rupee strength)
    "usd_inr_ret_20d",   # USD/INR 20-day return (currency trend — IT-relevant)
    "nifty_to_ma50",     # NIFTY price relative to 50-day MA (regime)
    "vol_regime",        # ratio of 5d vol to 20d vol (vol acceleration)
    "trend_consensus",   # signed agreement of NIFTY MA crossovers
]


def build_market_features(market_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the 8 market context features from a market OHLCV DataFrame.

    The market_df should be NIFTY (or similar broad index) with columns:
      datetime, open, high, low, close, volume
    plus optionally a column 'usd_inr' for the USD/INR exchange rate.

    Returns DataFrame with index=datetime, 8 stationary feature columns.

    If 'usd_inr' is not in market_df, those columns are filled with 0.
    """
    df = market_df.copy()
    df.columns = [c.lower() for c in df.columns]

    if "datetime" in df.columns:
        df = df.set_index("datetime").sort_index()

    out = pd.DataFrame(index=df.index)

    # NIFTY return-based features (stationary)
    out["nifty_ret_1d"]   = df["close"].pct_change(1)
    out["nifty_ret_5d"]   = df["close"].pct_change(5)
    out["nifty_vol_20d"]  = (df["close"].pct_change(1)
                              .rolling(20).std() * np.sqrt(252))

    # USD/INR (proxy for IT sector currency exposure)
    if "usd_inr" in df.columns:
        out["usd_inr_ret_1d"]  = df["usd_inr"].pct_change(1)
        out["usd_inr_ret_20d"] = df["usd_inr"].pct_change(20)
    else:
        out["usd_inr_ret_1d"]  = 0.0
        out["usd_inr_ret_20d"] = 0.0

    # NIFTY trend regime
    ma50 = df["close"].rolling(50).mean()
    out["nifty_to_ma50"] = (df["close"] - ma50) / ma50

    # Volatility regime: short vol / long vol ratio
    vol5  = df["close"].pct_change(1).rolling(5).std()
    vol20 = df["close"].pct_change(1).rolling(20).std()
    out["vol_regime"] = (vol5 / (vol20 + 1e-8)).clip(0, 5)

    # Trend consensus: agreement between MA10/MA20/MA50 crossovers
    ma10 = df["close"].rolling(10).mean()
    ma20 = df["close"].rolling(20).mean()
    above_ma10 = (df["close"] > ma10).astype(int) * 2 - 1
    above_ma20 = (df["close"] > ma20).astype(int) * 2 - 1
    above_ma50 = (df["close"] > ma50).astype(int) * 2 - 1
    out["trend_consensus"] = (above_ma10 + above_ma20 + above_ma50) / 3.0

    # Drop warmup rows (need 50 days for MA50)
    out = out.dropna()

    # Confirm column order matches MARKET_FEATURE_COLS
    out = out[MARKET_FEATURE_COLS]
    return out


def build_dummy_market_features(primary_df: pd.DataFrame) -> pd.DataFrame:
    """
    If you don't have NIFTY data, derive a "market proxy" by
    averaging the primary stock's own returns over wider windows.

    This is a fallback — real NIFTY data is significantly better.
    Returns DataFrame with same index as primary_df, 8 columns of zeros
    plus a mild proxy from the primary stock itself.
    """
    if "datetime" in primary_df.columns:
        idx = pd.Index(primary_df["datetime"], name="datetime")
    else:
        idx = primary_df.index

    out = pd.DataFrame(0.0, index=idx, columns=MARKET_FEATURE_COLS)

    # Use the primary stock's own ret_1d/ret_5d as crude proxy
    if "ret_1d" in primary_df.columns:
        out["nifty_ret_1d"] = primary_df["ret_1d"].values
    if "ret_5d" in primary_df.columns:
        out["nifty_ret_5d"] = primary_df["ret_5d"].values
    if "vol_20d" in primary_df.columns:
        out["nifty_vol_20d"] = primary_df["vol_20d"].values

    return out


# ═══════════════════════════════════════════════════════════════════════════════
# Peer alignment helper (V7-only)
# ═══════════════════════════════════════════════════════════════════════════════

def align_peer_data(
    primary_df:    pd.DataFrame,
    peer_dfs:      list,
    n_peers:       int = 4,
) -> np.ndarray:
    """
    Given a primary stock featured DataFrame and a list of peer featured DFs,
    align them on the primary's date index and return a 3D array suitable
    for V7's `peers` input: shape (T, K, n_features).

    Args:
      primary_df: featured DataFrame with `datetime` column (or DatetimeIndex)
      peer_dfs:   list of K featured DataFrames (also with datetime)
      n_peers:    expected number of peers (K). If fewer provided, pads with zeros.
                  If more provided, truncates to first n_peers.

    Returns:
      np.ndarray of shape (T, K, n_features)
        - T = len(primary_df)
        - K = n_peers
        - n_features = len(FEATURE_COLS) = 56

    Behaviour:
      - For dates where a peer is missing data, fills with the peer's last
        available row (forward-fill). If unavailable, fills with zeros.
      - If a peer is missing entirely, pads with zeros (so the model
        gracefully handles missing peer data at inference time).
    """
    # Determine the primary's index as DatetimeIndex
    if "datetime" in primary_df.columns:
        primary_idx = pd.DatetimeIndex(primary_df["datetime"])
    else:
        primary_idx = primary_df.index

    T = len(primary_idx)
    F = len(FEATURE_COLS)
    K = n_peers

    output = np.zeros((T, K, F), dtype=np.float32)

    # Fill peers up to K
    peers_to_use = peer_dfs[:K]
    for k, peer_df in enumerate(peers_to_use):
        # Peer must have the same FEATURE_COLS columns
        missing = [c for c in FEATURE_COLS if c not in peer_df.columns]
        if missing:
            print(f"  WARN: peer {k} missing columns {missing[:3]}... — using zeros")
            continue

        # Align peer to primary's date index
        if "datetime" in peer_df.columns:
            peer_indexed = peer_df.set_index("datetime")
        else:
            peer_indexed = peer_df

        peer_aligned = peer_indexed.reindex(primary_idx)[FEATURE_COLS]
        # Forward-fill missing dates (peer didn't trade that day, use last known)
        peer_aligned = peer_aligned.ffill().fillna(0.0)

        output[:, k, :] = peer_aligned.values

    # Remaining peer slots (if fewer than K provided) stay zeros — handled above

    return output


# ═══════════════════════════════════════════════════════════════════════════════
# Self-test
# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("Testing features_v3 module...")
    print(f"Primary FEATURE_COLS: {len(FEATURE_COLS)} columns")
    print(f"Market FEATURE_COLS:  {len(MARKET_FEATURE_COLS)} columns: {MARKET_FEATURE_COLS}")

    # Build a fake primary OHLCV
    np.random.seed(0)
    n = 300
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    fake_close = 100 + np.cumsum(np.random.randn(n) * 0.5)
    fake_df = pd.DataFrame({
        "datetime": dates,
        "open":    fake_close + np.random.randn(n) * 0.1,
        "high":    fake_close + np.abs(np.random.randn(n)) * 0.2,
        "low":     fake_close - np.abs(np.random.randn(n)) * 0.2,
        "close":   fake_close,
        "volume":  np.random.randint(1_000_000, 5_000_000, n),
    })

    # Test market features
    market_df = fake_df.copy()
    market_features = build_market_features(market_df)
    print(f"\nMarket features:  shape={market_features.shape}")
    print(f"  Columns: {list(market_features.columns)}")
    print(f"  Sample:  {market_features.iloc[-1].to_dict()}")

    # Test peer alignment with V6 primary features
    primary_feat   = add_features_v2(fake_df.copy())
    primary_feat["datetime"] = fake_df["datetime"].values[-len(primary_feat):]
    peer_feats     = [primary_feat.copy() for _ in range(3)]   # only 3 of 4 peers
    peer_aligned   = align_peer_data(primary_feat, peer_feats, n_peers=4)
    print(f"\nPeer aligned: shape={peer_aligned.shape}  (expect (T, 4, 56))")
    print(f"  Last peer is zeros (missing 4th):  "
          f"{(peer_aligned[:, 3, :] == 0).all()}")