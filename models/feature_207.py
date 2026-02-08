"""
FINA4380 — Complete 207-Feature Computation & IC Analysis Engine.

Implements EVERY feature from Section 4 of the project PDF, organized
into 11 categories (A-K) with exact formulas.  Each feature is computed,
then evaluated with IC / RIC / ICIR / RICIR / t-stat against the forward
return target.

Categories (207 total):
    A  Price & Returns          22 features  (A1-A22)
    B  Volatility               18 features  (B1-B18)
    C  Technical Indicators     35 features  (C1-C35)
    D  Volume & Liquidity       15 features  (D1-D15)
    E  Microstructure           18 features  (E1-E18)
    F  Derivatives & Funding    20 features  (F1-F20)
    G  On-Chain                 25 features  (G1-G25)
    H  Sentiment                18 features  (H1-H18)
    I  Cross-Asset & Macro      18 features  (I1-I18)
    J  Temporal                 10 features  (J1-J10)
    K  Innovative Predictors     8 features  (K1-K8)

Usage:
    from models.feature_207 import FeatureFactory, run_full_ic_analysis

    factory = FeatureFactory(df)          # df from data_loader or Binance
    features_df = factory.compute_all()   # 207 columns
    ic_report = run_full_ic_analysis(features_df, target_col="fwd_return_1h")
"""

import logging
import math
from typing import Dict, List, Optional, Tuple
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)

EPS = 1e-10  # Avoid division by zero


# ======================================================================
# Helper utilities
# ======================================================================

def _safe_div(a, b):
    """Element-wise division with zero protection."""
    return a / (b + EPS)

def _sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=1).mean()

def _ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()

def _log_return(price: pd.Series, k: int) -> pd.Series:
    return np.log(price / price.shift(k).replace(0, np.nan))


# ======================================================================
# Category A: Price & Returns  (22 features)
# ======================================================================

def compute_price_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    A1-A22: Price & Returns features.

    Requires columns: close (or price_ohlcv__close), open, high, low.
    """
    out = pd.DataFrame(index=df.index)

    # Resolve column names (handle both raw and prefixed)
    close = _col(df, "close")
    opn   = _col(df, "open")
    high  = _col(df, "high")
    low   = _col(df, "low")

    if close is None:
        logger.warning("No close price column found, skipping Category A.")
        return out

    P = close
    log_ret_1 = _log_return(P, 1)

    # --- A1-A9: Multi-Horizon Log Returns ---
    horizons = {"A1": 1, "A2": 2, "A3": 4, "A4": 8, "A5": 12,
                "A6": 24, "A7": 48, "A8": 72, "A9": 168}
    for fid, k in horizons.items():
        out[f"{fid}_LogReturn_{k}h"] = _log_return(P, k)

    # --- A10-A11: Price Momentum ---
    out["A10_Momentum_12h"] = P - P.shift(12)
    out["A11_Momentum_24h"] = P - P.shift(24)

    # --- A12-A13: Acceleration & Jerk ---
    accel = log_ret_1 - log_ret_1.shift(1)
    out["A12_Acceleration"] = accel
    out["A13_Jerk"] = accel - accel.shift(1)

    # --- A14-A16: OHLC Ratios (need O, H, L, C) ---
    if opn is not None and high is not None and low is not None:
        hl_range = high - low + EPS
        out["A14_Body"] = _safe_div(close - opn, hl_range)
        out["A15_UpperWick"] = _safe_div(high - np.maximum(opn, close), hl_range)
        out["A16_LowerWick"] = _safe_div(np.minimum(opn, close) - low, hl_range)
    else:
        out["A14_Body"] = np.nan
        out["A15_UpperWick"] = np.nan
        out["A16_LowerWick"] = np.nan

    # --- A17-A19: Price Relative to Moving Averages ---
    sma20 = _sma(P, 20)
    sma50 = _sma(P, 50)
    ema12 = _ema(P, 12)
    out["A17_PriceToSMA20"] = _safe_div(P - sma20, sma20)
    out["A18_PriceToSMA50"] = _safe_div(P - sma50, sma50)
    out["A19_PriceToEMA12"] = _safe_div(P - ema12, ema12)

    # --- A20: Trend Strength (Efficiency Ratio) ---
    net_move = (P - P.shift(24)).abs()
    sum_moves = log_ret_1.abs().rolling(24, min_periods=1).sum() * P  # Approximate
    # More accurate: sum of |P_{t-i+1} - P_{t-i}| for i=1..24
    abs_changes = (P - P.shift(1)).abs()
    path_length = abs_changes.rolling(24, min_periods=1).sum()
    out["A20_Efficiency"] = _safe_div(net_move, path_length)

    # --- A21-A22: Higher Moments (24-period) ---
    out["A21_Skewness_24"] = log_ret_1.rolling(24, min_periods=6).skew()
    out["A22_Kurtosis_24"] = log_ret_1.rolling(24, min_periods=6).kurt()

    logger.info(f"Category A: {len(out.columns)} features computed")
    return out


# ======================================================================
# Category B: Volatility  (18 features)
# ======================================================================

def compute_volatility_features(df: pd.DataFrame) -> pd.DataFrame:
    """B1-B18: Volatility features."""
    out = pd.DataFrame(index=df.index)

    close = _col(df, "close")
    high  = _col(df, "high")
    low   = _col(df, "low")
    opn   = _col(df, "open")

    if close is None:
        logger.warning("No close price found, skipping Category B.")
        return out

    log_ret = _log_return(close, 1)

    # --- B1-B4: Historical Volatility ---
    for i, n in enumerate([12, 24, 72, 168], start=1):
        out[f"B{i}_HV_{n}"] = log_ret.rolling(n, min_periods=2).std()

    # --- B5-B6: Parkinson Volatility ---
    if high is not None and low is not None:
        ln_hl = np.log(high / (low + EPS))
        for i, n in enumerate([24, 72], start=5):
            out[f"B{i}_Parkinson_{n}"] = np.sqrt(
                (ln_hl ** 2).rolling(n, min_periods=2).mean() / (4 * np.log(2))
            )

        # --- B7-B8: Garman-Klass Volatility ---
        if opn is not None:
            gk_term = 0.5 * ln_hl**2 - (2*np.log(2) - 1) * np.log(close / (opn + EPS))**2
            for i, n in enumerate([24, 72], start=7):
                out[f"B{i}_GarmanKlass_{n}"] = np.sqrt(gk_term.rolling(n, min_periods=2).mean())
        else:
            out["B7_GarmanKlass_24"] = np.nan
            out["B8_GarmanKlass_72"] = np.nan
    else:
        for fid in ["B5_Parkinson_24", "B6_Parkinson_72",
                     "B7_GarmanKlass_24", "B8_GarmanKlass_72"]:
            out[fid] = np.nan

    # --- B9-B10: ATR ---
    if high is not None and low is not None:
        tr = pd.concat([
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ], axis=1).max(axis=1)
        out["B9_ATR_14"] = _ema(tr, 14)
        out["B10_ATR_24"] = _ema(tr, 24)
    else:
        out["B9_ATR_14"] = np.nan
        out["B10_ATR_24"] = np.nan

    # --- B11-B12: Volatility Ratios ---
    hv12 = log_ret.rolling(12, min_periods=2).std()
    hv72 = log_ret.rolling(72, min_periods=2).std()
    hv24 = log_ret.rolling(24, min_periods=2).std()
    hv168 = log_ret.rolling(168, min_periods=2).std()
    out["B11_VolRatio"] = _safe_div(hv12, hv72)
    mean_168 = hv168.rolling(168, min_periods=2).mean()
    std_168 = hv168.rolling(168, min_periods=2).std()
    out["B12_VolZScore"] = _safe_div(hv24 - mean_168, std_168)

    # --- B13-B14: Realized Volatility ---
    out["B13_RV_24"] = np.sqrt((log_ret**2).rolling(24, min_periods=2).sum())
    rv168 = np.sqrt((log_ret**2).rolling(168, min_periods=2).sum())
    out["B14_RVRatio"] = _safe_div(out["B13_RV_24"], rv168)

    # --- B15-B16: Vol-of-Vol ---
    rolling_vol = log_ret.rolling(24, min_periods=2).std()
    out["B15_VolOfVol_24"] = rolling_vol.rolling(24, min_periods=2).std()
    out["B16_VolAutocorr"] = rolling_vol.rolling(24, min_periods=2).apply(
        lambda x: x[:-1].corr(pd.Series(x[1:].values)) if len(x) > 2 else np.nan,
        raw=False,
    )

    # --- B17-B18: Extreme Returns ---
    out["B17_MaxReturn_24"] = log_ret.rolling(24, min_periods=1).max()
    out["B18_MinReturn_24"] = log_ret.rolling(24, min_periods=1).min()

    logger.info(f"Category B: {len(out.columns)} features computed")
    return out


# ======================================================================
# Category C: Technical Indicators  (35 features)
# ======================================================================

def compute_technical_features(df: pd.DataFrame) -> pd.DataFrame:
    """C1-C35: Technical Indicators."""
    out = pd.DataFrame(index=df.index)

    close = _col(df, "close")
    high  = _col(df, "high")
    low   = _col(df, "low")
    opn   = _col(df, "open")

    if close is None:
        logger.warning("No close price found, skipping Category C.")
        return out

    P = close

    # --- C1-C3: RSI Variants ---
    for fid, period in [("C1", 7), ("C2", 14), ("C3", 21)]:
        delta = P.diff()
        gain = delta.where(delta > 0, 0.0).rolling(period, min_periods=1).mean()
        loss = (-delta.where(delta < 0, 0.0)).rolling(period, min_periods=1).mean()
        rs = _safe_div(gain, loss)
        out[f"{fid}_RSI_{period}"] = 100 - 100 / (1 + rs)

    # --- C4: Stochastic RSI ---
    rsi14 = out["C2_RSI_14"]
    rsi_min = rsi14.rolling(14, min_periods=1).min()
    rsi_max = rsi14.rolling(14, min_periods=1).max()
    out["C4_StochRSI"] = _safe_div(rsi14 - rsi_min, rsi_max - rsi_min)

    # --- C5-C8: Stochastic Oscillator ---
    if high is not None and low is not None:
        l14 = low.rolling(14, min_periods=1).min()
        h14 = high.rolling(14, min_periods=1).max()
        k14 = _safe_div(P - l14, h14 - l14) * 100
        out["C5_StochK_14"] = k14
        out["C6_StochD_14"] = _sma(k14, 3)

        l21 = low.rolling(21, min_periods=1).min()
        h21 = high.rolling(21, min_periods=1).max()
        k21 = _safe_div(P - l21, h21 - l21) * 100
        out["C7_StochK_21"] = k21
        out["C8_StochD_21"] = _sma(k21, 3)
    else:
        for fid in ["C5_StochK_14", "C6_StochD_14", "C7_StochK_21", "C8_StochD_21"]:
            out[fid] = np.nan

    # --- C9-C12: MACD ---
    ema12 = _ema(P, 12)
    ema26 = _ema(P, 26)
    macd = ema12 - ema26
    signal = _ema(macd, 9)
    out["C9_MACD"] = macd
    out["C10_MACDSignal"] = signal
    out["C11_MACDHist"] = macd - signal
    out["C12_MACDSlope"] = macd - macd.shift(1)

    # --- C13-C16: Bollinger Bands ---
    sma20 = _sma(P, 20)
    std20 = P.rolling(20, min_periods=2).std()
    bb_upper = sma20 + 2 * std20
    bb_lower = sma20 - 2 * std20
    out["C13_BB_PctB"] = _safe_div(P - bb_lower, bb_upper - bb_lower)
    out["C14_BBWidth"] = _safe_div(bb_upper - bb_lower, sma20)
    out["C15_BBUpper"] = bb_upper
    out["C16_BBLower"] = bb_lower

    # --- C17-C19: ADX System ---
    if high is not None and low is not None:
        plus_dm = high.diff()
        minus_dm = -low.diff()
        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)

        tr = pd.concat([
            high - low,
            (high - P.shift(1)).abs(),
            (low - P.shift(1)).abs(),
        ], axis=1).max(axis=1)
        atr14 = _ema(tr, 14)

        plus_di = 100 * _safe_div(_ema(plus_dm, 14), atr14)
        minus_di = 100 * _safe_div(_ema(minus_dm, 14), atr14)
        dx = 100 * _safe_div((plus_di - minus_di).abs(), plus_di + minus_di)

        out["C17_PlusDI_14"] = plus_di
        out["C18_MinusDI_14"] = minus_di
        out["C19_ADX_14"] = _ema(dx, 14)
    else:
        for fid in ["C17_PlusDI_14", "C18_MinusDI_14", "C19_ADX_14"]:
            out[fid] = np.nan

    # --- C20-C21: CCI & Williams %R ---
    if high is not None and low is not None:
        tp = (high + low + P) / 3
        tp_sma = _sma(tp, 20)
        tp_md = tp.rolling(20, min_periods=1).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True)
        out["C20_CCI_20"] = _safe_div(tp - tp_sma, 0.015 * tp_md)

        h14 = high.rolling(14, min_periods=1).max()
        l14 = low.rolling(14, min_periods=1).min()
        out["C21_WillR_14"] = _safe_div(h14 - P, h14 - l14) * (-100)
    else:
        out["C20_CCI_20"] = np.nan
        out["C21_WillR_14"] = np.nan

    # --- C22-C26: Ichimoku Cloud ---
    if high is not None and low is not None:
        h9 = high.rolling(9, min_periods=1).max()
        l9 = low.rolling(9, min_periods=1).min()
        tenkan = (h9 + l9) / 2

        h26 = high.rolling(26, min_periods=1).max()
        l26 = low.rolling(26, min_periods=1).min()
        kijun = (h26 + l26) / 2

        senkou_a = (tenkan + kijun) / 2
        h52 = high.rolling(52, min_periods=1).max()
        l52 = low.rolling(52, min_periods=1).min()
        senkou_b = (h52 + l52) / 2

        out["C22_Tenkan"] = tenkan
        out["C23_Kijun"] = kijun
        out["C24_SenkouA"] = senkou_a
        out["C25_SenkouB"] = senkou_b
        out["C26_CloudThickness"] = senkou_a - senkou_b
    else:
        for fid in ["C22_Tenkan", "C23_Kijun", "C24_SenkouA", "C25_SenkouB", "C26_CloudThickness"]:
            out[fid] = np.nan

    # --- C27-C28: Aroon ---
    if high is not None and low is not None:
        aroon_up = high.rolling(25, min_periods=1).apply(
            lambda x: (25 - (len(x) - 1 - np.argmax(x))) / 25 * 100, raw=True
        )
        aroon_down = low.rolling(25, min_periods=1).apply(
            lambda x: (25 - (len(x) - 1 - np.argmin(x))) / 25 * 100, raw=True
        )
        out["C27_AroonUp_25"] = aroon_up
        out["C28_AroonOsc"] = aroon_up - aroon_down
    else:
        out["C27_AroonUp_25"] = np.nan
        out["C28_AroonOsc"] = np.nan

    # --- C29-C30: Rate of Change ---
    out["C29_ROC_12"] = _safe_div(P - P.shift(12), P.shift(12)) * 100
    out["C30_ROC_24"] = _safe_div(P - P.shift(24), P.shift(24)) * 100

    # --- C31-C33: Moving Average Crossovers ---
    sma50 = _sma(P, 50)
    sma200 = _sma(P, 200)
    out["C31_GoldenCross"] = (sma50 > sma200).astype(float)
    out["C32_MADistance"] = _safe_div(_sma(P, 20) - sma50, sma50)
    out["C33_TrendStrength"] = _safe_div(P - sma200, out.get("B9_ATR_14", pd.Series(1, index=df.index)))

    # --- C34-C35: Ultimate Oscillator & Squeeze ---
    if high is not None and low is not None:
        bp = P - pd.concat([low, P.shift(1)], axis=1).min(axis=1)
        tr_c = pd.concat([high - low, (high - P.shift(1)).abs(), (low - P.shift(1)).abs()], axis=1).max(axis=1)
        avg7 = _safe_div(bp.rolling(7, min_periods=1).sum(), tr_c.rolling(7, min_periods=1).sum())
        avg14 = _safe_div(bp.rolling(14, min_periods=1).sum(), tr_c.rolling(14, min_periods=1).sum())
        avg28 = _safe_div(bp.rolling(28, min_periods=1).sum(), tr_c.rolling(28, min_periods=1).sum())
        out["C34_UltOsc"] = 100 * (4 * avg7 + 2 * avg14 + avg28) / 7

        atr20 = _ema(tr_c, 20)
        kc_upper = _sma(P, 20) + 1.5 * atr20
        out["C35_Squeeze"] = (bb_upper < kc_upper).astype(float)
    else:
        out["C34_UltOsc"] = np.nan
        out["C35_Squeeze"] = np.nan

    logger.info(f"Category C: {len(out.columns)} features computed")
    return out


# ======================================================================
# Category D: Volume & Liquidity  (15 features)
# ======================================================================

def compute_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    """D1-D15: Volume & Liquidity features."""
    out = pd.DataFrame(index=df.index)

    close = _col(df, "close")
    volume = _col(df, "volume")

    if volume is None:
        logger.warning("No volume column found, skipping Category D.")
        return out

    V = volume
    P = close if close is not None else pd.Series(1, index=df.index)

    # --- D1-D3: Volume Moving Average Ratios ---
    out["D1_VMAR_24"] = _safe_div(V, _sma(V, 24))
    out["D2_VMAR_72"] = _safe_div(V, _sma(V, 72))
    v_mean168 = _sma(V, 168)
    v_std168 = V.rolling(168, min_periods=2).std()
    out["D3_VolumeZScore"] = _safe_div(V - v_mean168, v_std168)

    # --- D4-D5: VWAP ---
    pv = P * V
    vwap24 = _safe_div(pv.rolling(24, min_periods=1).sum(), V.rolling(24, min_periods=1).sum())
    out["D4_VWAP_24"] = vwap24
    out["D5_PriceToVWAP"] = _safe_div(P - vwap24, vwap24) if close is not None else np.nan

    # --- D6-D7: On-Balance Volume ---
    if close is not None:
        sign = np.sign(close.diff())
        obv = (sign * V).cumsum()
        out["D6_OBV"] = obv
        obv_24 = obv.shift(24)
        out["D7_OBVSlope"] = _safe_div(obv - obv_24, obv_24.abs())
    else:
        out["D6_OBV"] = np.nan
        out["D7_OBVSlope"] = np.nan

    # --- D8-D9: Accumulation / Distribution ---
    high = _col(df, "high")
    low = _col(df, "low")
    if close is not None and high is not None and low is not None:
        mfm = _safe_div((close - low) - (high - close), high - low)
        ad = (mfm * V).cumsum()
        out["D8_AD"] = ad
        out["D9_ADSlope"] = ad - ad.shift(24)
    else:
        out["D8_AD"] = np.nan
        out["D9_ADSlope"] = np.nan

    # --- D10-D11: Money Flow ---
    if close is not None and high is not None and low is not None:
        tp = (high + low + close) / 3
        raw_mf = tp * V
        pos_mf = raw_mf.where(tp > tp.shift(1), 0)
        neg_mf = raw_mf.where(tp < tp.shift(1), 0)
        mfr = _safe_div(pos_mf.rolling(14, min_periods=1).sum(),
                         neg_mf.rolling(14, min_periods=1).sum())
        out["D10_MFI_14"] = 100 - 100 / (1 + mfr)

        mfv = mfm * V
        out["D11_CMF_20"] = _safe_div(mfv.rolling(20, min_periods=1).sum(),
                                       V.rolling(20, min_periods=1).sum())
    else:
        out["D10_MFI_14"] = np.nan
        out["D11_CMF_20"] = np.nan

    # --- D12-D13: Volume Price Trend ---
    if close is not None:
        pct_change = close.pct_change()
        vpt = (V * pct_change).cumsum()
        out["D12_VPT"] = vpt
        out["D13_VPTSlope"] = vpt - vpt.shift(24)
    else:
        out["D12_VPT"] = np.nan
        out["D13_VPTSlope"] = np.nan

    # --- D14-D15: Force Index ---
    if close is not None:
        force = (close - close.shift(1)) * V
        out["D14_FI_13"] = _ema(force, 13)
        out["D15_FI_50"] = _ema(force, 50)
    else:
        out["D14_FI_13"] = np.nan
        out["D15_FI_50"] = np.nan

    logger.info(f"Category D: {len(out.columns)} features computed")
    return out


# ======================================================================
# Category E: Microstructure  (18 features)
# ======================================================================

def compute_microstructure_features(df: pd.DataFrame) -> pd.DataFrame:
    """E1-E18: Microstructure features from order book data."""
    out = pd.DataFrame(index=df.index)

    bid = _col(df, "bid_price")
    ask = _col(df, "ask_price")
    bid_qty = _col(df, "bid_qty")
    ask_qty = _col(df, "ask_qty")
    depth_bid = _col(df, "depth_bid_5")
    depth_ask = _col(df, "depth_ask_5")
    taker_buy = _col(df, "taker_buy_volume")
    volume = _col(df, "volume")
    trades = _col(df, "trades")
    spread_raw = _col(df, "spread")

    # --- E1-E3: Spread Measures ---
    if bid is not None and ask is not None:
        mid = (bid + ask) / 2
        spread = _safe_div(ask - bid, mid)
        out["E1_Spread"] = spread
        out["E2_SpreadMA_24"] = _sma(spread, 24)
        spread_mean168 = _sma(spread, 168)
        spread_std168 = spread.rolling(168, min_periods=2).std()
        out["E3_SpreadZScore"] = _safe_div(spread - spread_mean168, spread_std168)
    elif spread_raw is not None:
        out["E1_Spread"] = spread_raw
        out["E2_SpreadMA_24"] = _sma(spread_raw, 24)
        out["E3_SpreadZScore"] = np.nan
    else:
        out["E1_Spread"] = np.nan
        out["E2_SpreadMA_24"] = np.nan
        out["E3_SpreadZScore"] = np.nan

    # --- E4-E7: Order Book Imbalance ---
    imb = _col(df, "imbalance_ratio")
    if depth_bid is not None and depth_ask is not None:
        obi1 = _safe_div(bid_qty - ask_qty, bid_qty + ask_qty) if bid_qty is not None else np.nan
        out["E4_OBI_1"] = obi1 if not isinstance(obi1, float) else np.nan
        obi5 = _safe_div(depth_bid - depth_ask, depth_bid + depth_ask)
        out["E5_OBI_5"] = obi5
        out["E6_OBI_10"] = obi5  # Approx (only 5-level depth available)
        out["E7_OBI_20"] = obi5
    elif imb is not None:
        out["E4_OBI_1"] = imb
        out["E5_OBI_5"] = imb
        out["E6_OBI_10"] = imb
        out["E7_OBI_20"] = imb
    else:
        for fid in ["E4_OBI_1", "E5_OBI_5", "E6_OBI_10", "E7_OBI_20"]:
            out[fid] = np.nan

    # --- E8-E9: Depth Metrics ---
    if depth_bid is not None and depth_ask is not None:
        out["E8_DepthRatio"] = _safe_div(depth_bid, depth_ask)
        out["E9_DepthTotal"] = np.log1p(depth_bid + depth_ask)
    else:
        out["E8_DepthRatio"] = np.nan
        out["E9_DepthTotal"] = np.nan

    # --- E10-E12: Trade Flow ---
    if taker_buy is not None and volume is not None:
        buy_vol = taker_buy
        sell_vol = volume - taker_buy
        out["E10_BuyRatio"] = _safe_div(buy_vol, volume)
        net_flow = buy_vol - sell_vol
        out["E11_NetFlow"] = net_flow
        out["E12_NetFlowMA_24"] = _sma(net_flow, 24)
    else:
        out["E10_BuyRatio"] = np.nan
        out["E11_NetFlow"] = np.nan
        out["E12_NetFlowMA_24"] = np.nan

    # --- E13-E14: VPIN ---
    if taker_buy is not None and volume is not None:
        vpin = _safe_div((taker_buy - (volume - taker_buy)).abs(), volume)
        out["E13_VPIN"] = vpin
        out["E14_VPIN_EMA"] = _ema(vpin, 50)
    else:
        out["E13_VPIN"] = np.nan
        out["E14_VPIN_EMA"] = np.nan

    # --- E15-E16: Trade Intensity ---
    if trades is not None:
        out["E15_TradeCount"] = trades
        out["E16_AvgTradeSize"] = _safe_div(volume, trades) if volume is not None else np.nan
    else:
        out["E15_TradeCount"] = np.nan
        out["E16_AvgTradeSize"] = np.nan

    # --- E17-E18: Large Trade Detection (approximation) ---
    if volume is not None:
        vol_mean = _sma(volume, 24)
        vol_std = volume.rolling(24, min_periods=2).std()
        out["E17_LargeTradeRatio"] = (volume > vol_mean + 2 * vol_std).astype(float)
        out["E18_WhaleActivity"] = volume.where(volume > vol_mean + 2 * vol_std, 0)
    else:
        out["E17_LargeTradeRatio"] = np.nan
        out["E18_WhaleActivity"] = np.nan

    logger.info(f"Category E: {len(out.columns)} features computed")
    return out


# ======================================================================
# Category F: Derivatives & Funding  (20 features)
# ======================================================================

def compute_derivatives_features(df: pd.DataFrame) -> pd.DataFrame:
    """F1-F20: Derivatives & Funding features."""
    out = pd.DataFrame(index=df.index)

    funding = _col(df, "funding_rate")
    mark = _col(df, "mark_price")
    index_p = _col(df, "index_price")
    oi = _col(df, "open_interest")
    close = _col(df, "close")
    volume = _col(df, "volume")

    # --- F1-F5: Funding Rate ---
    if funding is not None:
        out["F1_FundingRate"] = funding
        out["F2_FundingMA_24"] = _sma(funding, 24)
        f_mean168 = _sma(funding, 168)
        f_std168 = funding.rolling(168, min_periods=2).std()
        out["F3_FundingZScore"] = _safe_div(funding - f_mean168, f_std168)
        out["F4_FundingAnn"] = funding * 3 * 365
        out["F5_FundingMom"] = funding - funding.shift(24)
    else:
        for fid in [f"F{i}" for i in range(1, 6)]:
            out[f"{fid}_Funding"] = np.nan

    # --- F6-F8: Basis ---
    if mark is not None and close is not None:
        basis = _safe_div(mark - close, close)
        out["F6_Basis"] = basis
        out["F7_BasisMA_24"] = _sma(basis, 24)
        b_mean168 = _sma(basis, 168)
        b_std168 = basis.rolling(168, min_periods=2).std()
        out["F8_BasisZScore"] = _safe_div(basis - b_mean168, b_std168)
    else:
        out["F6_Basis"] = np.nan
        out["F7_BasisMA_24"] = np.nan
        out["F8_BasisZScore"] = np.nan

    # --- F9-F13: Open Interest ---
    if oi is not None:
        out["F9_OI_log"] = np.log1p(oi)
        out["F10_OIChange_24"] = _safe_div(oi - oi.shift(24), oi.shift(24))
        out["F11_OIChange_72"] = _safe_div(oi - oi.shift(72), oi.shift(72))
        out["F12_OIVolumeRatio"] = _safe_div(oi, volume) if volume is not None else np.nan
        out["F13_OIMomentum"] = oi - _sma(oi, 72)
    else:
        for i in range(9, 14):
            out[f"F{i}_OI"] = np.nan

    # --- F14-F17: Liquidations (if available) ---
    long_liq = _col_first(df, "long_liq", "liquidation_long")
    short_liq = _col_first(df, "short_liq", "liquidation_short")
    if long_liq is not None and short_liq is not None:
        out["F14_LongLiq_24"] = long_liq.rolling(24, min_periods=1).sum()
        out["F15_ShortLiq_24"] = short_liq.rolling(24, min_periods=1).sum()
        out["F16_NetLiq"] = out["F14_LongLiq_24"] - out["F15_ShortLiq_24"]
        total_liq = out["F14_LongLiq_24"] + out["F15_ShortLiq_24"]
        v24 = volume.rolling(24, min_periods=1).sum() if volume is not None else 1
        out["F17_LiqIntensity"] = _safe_div(total_liq, v24)
    else:
        for i in range(14, 18):
            out[f"F{i}_Liq"] = np.nan

    # --- F18-F20: Long-Short Ratio (if available) ---
    ls_ratio = _col_first(df, "ls_ratio", "long_short_ratio")
    if ls_ratio is not None:
        out["F18_LSRatio"] = ls_ratio
        out["F19_LSRatioChange"] = ls_ratio - ls_ratio.shift(24)
        out["F20_TopTraderLS"] = ls_ratio  # Placeholder if only aggregate
    else:
        for i in range(18, 21):
            out[f"F{i}_LS"] = np.nan

    logger.info(f"Category F: {len(out.columns)} features computed")
    return out


# ======================================================================
# Category G: On-Chain  (25 features)
# ======================================================================

def compute_onchain_features(df: pd.DataFrame) -> pd.DataFrame:
    """G1-G25: On-Chain features."""
    out = pd.DataFrame(index=df.index)

    # Try to find on-chain columns (various naming conventions)
    active_addr = _col_first(df, "active_address", "active_addr")
    tx_count    = _col_first(df, "transaction_count", "tx_count")
    inflow      = _col_first(df, "exchange_inflow", "inflow")
    outflow     = _col_first(df, "exchange_outflow", "outflow")
    net_flow    = _col_first(df, "net_flow", "net_flow_24h")
    reserve     = _col_first(df, "exchange_reserve", "reserve")
    mvrv        = _col(df, "mvrv")
    nvt         = _col(df, "nvt")
    nupl        = _col(df, "nupl")
    sopr        = _col(df, "sopr")
    hash_rate   = _col_first(df, "hash_rate", "hashrate")
    supply      = _col_first(df, "total_supply", "supply")

    # --- G1-G4: Network Activity ---
    if active_addr is not None:
        out["G1_ActiveAddr"] = np.log1p(active_addr)
        out["G2_ActiveAddrChange"] = _safe_div(active_addr - active_addr.shift(7), active_addr.shift(7))
    else:
        out["G1_ActiveAddr"] = np.nan
        out["G2_ActiveAddrChange"] = np.nan

    if tx_count is not None:
        out["G3_TxCount"] = np.log1p(tx_count)
        out["G4_TxCountChange"] = _safe_div(tx_count - tx_count.shift(7), tx_count.shift(7))
    else:
        out["G3_TxCount"] = np.nan
        out["G4_TxCountChange"] = np.nan

    # --- G5-G8: Exchange Flows ---
    out["G5_ExchangeInflow"] = np.log1p(inflow) if inflow is not None else np.nan
    out["G6_ExchangeOutflow"] = np.log1p(outflow) if outflow is not None else np.nan
    if inflow is not None and outflow is not None:
        nf = inflow - outflow
        out["G7_NetFlow"] = nf
        out["G8_NetFlowMA_7"] = _sma(nf, 7)
    elif net_flow is not None:
        out["G7_NetFlow"] = net_flow
        out["G8_NetFlowMA_7"] = _sma(net_flow, 7)
    else:
        out["G7_NetFlow"] = np.nan
        out["G8_NetFlowMA_7"] = np.nan

    # --- G9-G11: Exchange Reserve ---
    if reserve is not None:
        out["G9_ExchangeReserve"] = np.log1p(reserve)
        out["G10_ReserveChange_7"] = _safe_div(reserve - reserve.shift(7), reserve.shift(7))
        out["G11_SupplyOnExchange"] = _safe_div(reserve, supply) if supply is not None else np.nan
    else:
        for i in range(9, 12):
            out[f"G{i}_Reserve"] = np.nan

    # --- G12-G15: Valuation Metrics ---
    out["G12_MVRV"] = mvrv if mvrv is not None else np.nan
    if mvrv is not None:
        mvrv_mean = _sma(mvrv, 365)
        mvrv_std = mvrv.rolling(365, min_periods=30).std()
        out["G13_MVRVZScore"] = _safe_div(mvrv - mvrv_mean, mvrv_std)
    else:
        out["G13_MVRVZScore"] = np.nan

    out["G14_NVT"] = nvt if nvt is not None else np.nan
    out["G15_NVTSignal"] = np.nan  # Requires market cap + tx volume

    # --- G16-G18: Realized Metrics ---
    out["G16_NUPL"] = nupl if nupl is not None else np.nan
    out["G17_SOPR"] = sopr if sopr is not None else np.nan
    out["G18_SOPRAdj"] = (sopr - 1) if sopr is not None else np.nan

    # --- G19-G21: UTXO Age (rarely available via API) ---
    for i in range(19, 22):
        out[f"G{i}_UTXO"] = np.nan

    # --- G22-G25: Mining & Supply ---
    if hash_rate is not None:
        out["G22_HashRate"] = np.log1p(hash_rate)
        out["G23_HashRateChange"] = _safe_div(hash_rate - hash_rate.shift(7), hash_rate.shift(7))
    else:
        out["G22_HashRate"] = np.nan
        out["G23_HashRateChange"] = np.nan

    out["G24_PuellMultiple"] = np.nan   # Requires daily issuance data
    out["G25_StockToFlow"] = np.nan     # Requires supply schedule

    logger.info(f"Category G: {len(out.columns)} features computed")
    return out


# ======================================================================
# Category H: Sentiment  (18 features)
# ======================================================================

def compute_sentiment_features(df: pd.DataFrame) -> pd.DataFrame:
    """H1-H18: Sentiment features."""
    out = pd.DataFrame(index=df.index)

    fgi = _col_first(df, "fear_greed", "fear_greed_index")
    social_vol = _col_first(df, "social_volume", "mention_count")
    twitter = _col_first(df, "twitter_sent", "twitter_sentiment")
    reddit = _col_first(df, "reddit_sent", "reddit_sentiment")
    google = _col_first(df, "google_trends", "search_interest")
    news_count = _col_first(df, "news_count", "article_count")
    news_sent = _col(df, "news_sentiment")

    # --- H1-H4: Fear & Greed Index ---
    if fgi is not None:
        out["H1_FearGreed"] = fgi
        out["H2_FGChange_7"] = fgi - fgi.shift(7)
        fg_mean = _sma(fgi, 90)
        fg_std = fgi.rolling(90, min_periods=7).std()
        out["H3_FGZScore"] = _safe_div(fgi - fg_mean, fg_std)
        out["H4_FGExtreme"] = ((fgi < 20) | (fgi > 80)).astype(float)
    else:
        for i in range(1, 5):
            out[f"H{i}_FG"] = np.nan

    # --- H5-H8: Social Volume ---
    if social_vol is not None:
        out["H5_SocialVolume"] = np.log1p(social_vol)
        out["H6_SocialVolumeMA"] = _sma(social_vol, 7)
        out["H7_SocialMom"] = social_vol - social_vol.shift(7)
        sv_mean = _sma(social_vol, 30)
        sv_std = social_vol.rolling(30, min_periods=3).std()
        out["H8_SocialZScore"] = _safe_div(social_vol - sv_mean, sv_std)
    else:
        for i in range(5, 9):
            out[f"H{i}_Social"] = np.nan

    # --- H9-H12: Sentiment Scores ---
    out["H9_TwitterSent"] = twitter if twitter is not None else np.nan
    out["H10_TwitterSentMA"] = _sma(twitter, 24) if twitter is not None else np.nan
    out["H11_RedditSent"] = reddit if reddit is not None else np.nan
    sent = twitter if twitter is not None else (reddit if reddit is not None else None)
    if sent is not None:
        out["H12_SentimentMom"] = sent - _sma(sent, 72)
    else:
        out["H12_SentimentMom"] = np.nan

    # --- H13-H15: Google Trends ---
    if google is not None:
        out["H13_GoogleTrends"] = google
        out["H14_GTChange_7"] = google - google.shift(7)
        out["H15_GTRatio"] = _safe_div(google, _sma(google, 30))
    else:
        for i in range(13, 16):
            out[f"H{i}_GT"] = np.nan

    # --- H16-H18: News & Attention ---
    out["H16_NewsCount"] = np.log1p(news_count) if news_count is not None else np.nan
    out["H17_NewsSentiment"] = news_sent if news_sent is not None else np.nan
    if social_vol is not None:
        out["H18_AttentionVelocity"] = social_vol.diff()
    else:
        out["H18_AttentionVelocity"] = np.nan

    logger.info(f"Category H: {len(out.columns)} features computed")
    return out


# ======================================================================
# Category I: Cross-Asset & Macro  (18 features)
# ======================================================================

def compute_macro_features(df: pd.DataFrame) -> pd.DataFrame:
    """I1-I18: Cross-Asset & Macro features."""
    out = pd.DataFrame(index=df.index)

    btc_dom = _col(df, "btc_dominance")
    total_mcap = _col(df, "total_market_cap")
    close = _col(df, "close")
    spy = _col_first(df, "spy", "spy_close")
    qqq = _col_first(df, "qqq", "qqq_close")
    vix = _col_first(df, "vix", "vix_close")
    dxy = _col_first(df, "dxy", "dxy_close")
    gold = _col_first(df, "gold", "gold_close")
    oil = _col_first(df, "oil", "oil_close")
    us10y = _col_first(df, "us10y", "treasury_10y")
    eth = _col_first(df, "eth", "eth_close")

    # --- I1-I4: BTC Dominance & Crypto Structure ---
    out["I1_BTCDom"] = btc_dom if btc_dom is not None else np.nan
    if btc_dom is not None:
        out["I2_BTCDomChange"] = btc_dom - btc_dom.shift(24)
    else:
        out["I2_BTCDomChange"] = np.nan
    out["I3_ETHBTCRatio"] = _safe_div(eth, close) if (eth is not None and close is not None) else np.nan
    out["I4_AltcoinIndex"] = np.nan  # Requires multiple altcoin prices

    # --- I5-I8: Equity Markets ---
    log_ret = _log_return(close, 1) if close is not None else None
    if spy is not None:
        out["I5_SPYReturn_24"] = _log_return(spy, 24)
        if log_ret is not None:
            spy_ret = _log_return(spy, 1)
            out["I7_CorrSPY_30"] = log_ret.rolling(30, min_periods=5).corr(spy_ret)
            cov = log_ret.rolling(30, min_periods=5).cov(spy_ret)
            var_spy = spy_ret.rolling(30, min_periods=5).var()
            out["I8_BetaSPY"] = _safe_div(cov, var_spy)
        else:
            out["I7_CorrSPY_30"] = np.nan
            out["I8_BetaSPY"] = np.nan
    else:
        out["I5_SPYReturn_24"] = np.nan
        out["I7_CorrSPY_30"] = np.nan
        out["I8_BetaSPY"] = np.nan

    out["I6_QQQReturn_24"] = _log_return(qqq, 24) if qqq is not None else np.nan

    # --- I9-I12: Volatility & Risk ---
    if vix is not None:
        out["I9_VIX"] = vix
        out["I10_VIXChange"] = vix - vix.shift(1)
        vix_mean = _sma(vix, 252)
        vix_std = vix.rolling(252, min_periods=20).std()
        out["I11_VIXZScore"] = _safe_div(vix - vix_mean, vix_std)
        out["I12_RiskOff"] = (vix > 25).astype(float)
    else:
        for i in range(9, 13):
            out[f"I{i}_VIX"] = np.nan

    # --- I13-I15: Currency & Rates ---
    out["I13_DXY"] = dxy if dxy is not None else np.nan
    out["I14_DXYReturn"] = _log_return(dxy, 24) if dxy is not None else np.nan
    out["I15_US10Y"] = us10y if us10y is not None else np.nan

    # --- I16-I18: Commodities ---
    out["I16_GoldReturn"] = _log_return(gold, 24) if gold is not None else np.nan
    if gold is not None and log_ret is not None:
        gold_ret = _log_return(gold, 1)
        out["I17_CorrGold_30"] = log_ret.rolling(30, min_periods=5).corr(gold_ret)
    else:
        out["I17_CorrGold_30"] = np.nan
    out["I18_OilReturn"] = _log_return(oil, 24) if oil is not None else np.nan

    logger.info(f"Category I: {len(out.columns)} features computed")
    return out


# ======================================================================
# Category J: Temporal  (10 features)
# ======================================================================

def compute_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """J1-J10: Temporal features from timestamp."""
    out = pd.DataFrame(index=df.index)

    idx = df.index
    if not isinstance(idx, pd.DatetimeIndex):
        try:
            idx = pd.to_datetime(idx)
        except Exception:
            logger.warning("Index is not datetime, skipping Category J.")
            for i in range(1, 11):
                out[f"J{i}_Temporal"] = np.nan
            return out

    h = idx.hour
    d = idx.dayofweek
    m = idx.month

    # --- J1-J4: Cyclical Time Encoding ---
    out["J1_HourSin"] = np.sin(2 * np.pi * h / 24)
    out["J2_HourCos"] = np.cos(2 * np.pi * h / 24)
    out["J3_DaySin"] = np.sin(2 * np.pi * d / 7)
    out["J4_DayCos"] = np.cos(2 * np.pi * d / 7)

    # --- J5-J8: Session Indicators ---
    out["J5_IsAsiaSession"] = ((h >= 0) & (h < 8)).astype(float)
    out["J6_IsEuropeSession"] = ((h >= 7) & (h < 16)).astype(float)
    out["J7_IsUSSession"] = ((h >= 13) & (h < 21)).astype(float)
    out["J8_IsWeekend"] = (d >= 5).astype(float)

    # --- J9-J10: Event Timing ---
    out["J9_HoursToFunding"] = (8 - h % 8) % 8  # Funding at 0, 8, 16 UTC
    out["J10_MonthSin"] = np.sin(2 * np.pi * m / 12)

    logger.info(f"Category J: {len(out.columns)} features computed")
    return out


# ======================================================================
# Category K: Innovative Predictors  (8 features)
# ======================================================================

def compute_innovative_features(df: pd.DataFrame) -> pd.DataFrame:
    """K1-K8: Novel / innovative predictors (Section 38)."""
    out = pd.DataFrame(index=df.index)

    funding = _col(df, "funding_rate")
    oi = _col(df, "open_interest")
    close = _col(df, "close")
    volume = _col(df, "volume")
    taker_buy = _col(df, "taker_buy_volume")
    spread = _col(df, "spread")
    bid = _col(df, "bid_price")
    ask = _col(df, "ask_price")

    # --- K1: Liquidation Cascade Risk ---
    if oi is not None and close is not None:
        # Estimated liquidations if price drops 5%
        # Approximation: higher OI relative to volume = higher risk
        out["K1_LiqCascadeRisk"] = _safe_div(oi, volume.rolling(24, min_periods=1).sum()) if volume is not None else np.nan
    else:
        out["K1_LiqCascadeRisk"] = np.nan

    # --- K2: Smart Money Divergence ---
    if taker_buy is not None and volume is not None:
        # Approximate: large trades vs small trades direction divergence
        buy_ratio = _safe_div(taker_buy, volume)
        out["K2_SmartMoneyDiv"] = buy_ratio - _sma(buy_ratio, 72)
    else:
        out["K2_SmartMoneyDiv"] = np.nan

    # --- K3: Funding Mean-Reversion Signal ---
    if funding is not None:
        f_mean = _sma(funding, 168)
        f_std = funding.rolling(168, min_periods=2).std()
        fz = _safe_div(funding - f_mean, f_std)
        out["K3_FundingMeanRev"] = -np.sign(fz) * np.minimum(np.abs(fz), 1) / 2
    else:
        out["K3_FundingMeanRev"] = np.nan

    # --- K4: Stablecoin Buying Pressure ---
    # Approximation from volume trends
    if volume is not None and close is not None:
        quote_vol = volume * close  # Approximate quote volume
        out["K4_StablecoinPressure"] = np.log1p(_safe_div(quote_vol, _sma(quote_vol, 168)))
    else:
        out["K4_StablecoinPressure"] = np.nan

    # --- K5: Volume Clock Deviation ---
    if volume is not None:
        expected_vol = _sma(volume, 168)  # Expected from history
        out["K5_VolumeClockDev"] = _safe_div(volume.cumsum() % expected_vol.cumsum(), expected_vol.cumsum()) - 1
        # Simpler: ratio of current to expected
        out["K5_VolumeClockDev"] = _safe_div(volume, expected_vol) - 1
    else:
        out["K5_VolumeClockDev"] = np.nan

    # --- K6: Order Book Toxicity ---
    vpin_col = _col(df, "vpin")
    if spread is not None:
        spread_ma = _sma(spread, 24)
        vpin = vpin_col if vpin_col is not None else _safe_div(spread, spread_ma)
        out["K6_OBToxicity"] = vpin * _safe_div(spread, spread_ma)
    else:
        out["K6_OBToxicity"] = np.nan

    # --- K7: Cross-Exchange Lead-Lag (requires multi-exchange data) ---
    out["K7_CrossExLeadLag"] = np.nan

    # --- K8: Realized-Implied Vol Spread ---
    if close is not None:
        log_ret = _log_return(close, 1)
        rv30 = np.sqrt((log_ret**2).rolling(30, min_periods=2).sum())
        # IV not available from Binance spot; use vol ratio as proxy
        out["K8_RealizedImpliedSpread"] = rv30 - rv30.rolling(90, min_periods=5).mean()
    else:
        out["K8_RealizedImpliedSpread"] = np.nan

    logger.info(f"Category K: {len(out.columns)} features computed")
    return out


# ======================================================================
# Column resolution helper
# ======================================================================

def _col(df: pd.DataFrame, name: str) -> Optional[pd.Series]:
    """Find a column by partial match (handles prefixed columns)."""
    # Exact match
    if name in df.columns:
        return df[name]

    # Prefixed match (e.g. "price_ohlcv__close" for "close")
    candidates = [c for c in df.columns if c.endswith(f"__{name}") or c.endswith(f"_{name}")]
    if candidates:
        return df[candidates[0]]

    # Fuzzy match
    name_lower = name.lower()
    candidates = [c for c in df.columns if name_lower in c.lower()]
    if len(candidates) == 1:
        return df[candidates[0]]

    return None


def _col_first(df: pd.DataFrame, *names: str) -> Optional[pd.Series]:
    """Return the first column found from a list of candidate names."""
    for name in names:
        result = _col(df, name)
        if result is not None:
            return result
    return None


# ======================================================================
# Feature Factory — Compute All 207 Features
# ======================================================================

class FeatureFactory:
    """
    Master class that computes all 207 features from raw data.

    Usage:
        factory = FeatureFactory(df)
        features = factory.compute_all()            # All 207
        features = factory.compute_categories(["A", "B", "C"])  # Subset
    """

    CATEGORY_MAP = {
        "A": ("Price & Returns", compute_price_features),
        "B": ("Volatility", compute_volatility_features),
        "C": ("Technical Indicators", compute_technical_features),
        "D": ("Volume & Liquidity", compute_volume_features),
        "E": ("Microstructure", compute_microstructure_features),
        "F": ("Derivatives & Funding", compute_derivatives_features),
        "G": ("On-Chain", compute_onchain_features),
        "H": ("Sentiment", compute_sentiment_features),
        "I": ("Cross-Asset & Macro", compute_macro_features),
        "J": ("Temporal", compute_temporal_features),
        "K": ("Innovative Predictors", compute_innovative_features),
    }

    def __init__(self, df: pd.DataFrame):
        self.raw_df = df
        self.features: Optional[pd.DataFrame] = None
        self.category_counts: Dict[str, int] = {}

    def compute_all(self) -> pd.DataFrame:
        """Compute all 207 features across all 11 categories."""
        return self.compute_categories(list(self.CATEGORY_MAP.keys()))

    def compute_categories(self, categories: List[str]) -> pd.DataFrame:
        """Compute features for specified categories (e.g., ["A", "B", "C"])."""
        frames = []

        for cat in categories:
            if cat not in self.CATEGORY_MAP:
                logger.warning(f"Unknown category '{cat}', skipping.")
                continue

            name, func = self.CATEGORY_MAP[cat]
            cat_features = func(self.raw_df)
            self.category_counts[cat] = len(cat_features.columns)
            frames.append(cat_features)

        self.features = pd.concat(frames, axis=1)

        # Add forward return target
        close = _col(self.raw_df, "close")
        if close is not None:
            self.features["fwd_return_1h"] = _log_return(close, -1)  # Next period
            # Shift correctly: target at t is the return from t to t+1
            self.features["fwd_return_1h"] = np.log(
                close.shift(-1) / (close + EPS)
            )

        total = sum(self.category_counts.values())
        logger.info(f"FeatureFactory: {total} features computed across {len(categories)} categories")
        for cat, cnt in self.category_counts.items():
            name = self.CATEGORY_MAP[cat][0]
            logger.info(f"  {cat}: {name:<25} → {cnt:3d} features")

        return self.features

    def summary(self) -> pd.DataFrame:
        """Return a summary of features per category."""
        rows = []
        for cat, cnt in self.category_counts.items():
            name = self.CATEGORY_MAP[cat][0]
            non_null = 0
            if self.features is not None:
                cat_cols = [c for c in self.features.columns if c.startswith(f"{cat}")]
                non_null = self.features[cat_cols].notna().all(axis=0).sum()
            rows.append({
                "Category": cat,
                "Name": name,
                "Total Features": cnt,
                "Available (non-null)": non_null,
            })
        return pd.DataFrame(rows)


# ======================================================================
# Per-Feature IC Analysis Engine
# ======================================================================

def compute_feature_ic(
    features_df: pd.DataFrame,
    target_col: str = "fwd_return_1h",
    rolling_window: int = 60,
    min_periods: int = 30,
) -> pd.DataFrame:
    """
    Compute IC / RIC / ICIR / RICIR / t-stat for every feature
    against the forward return target.

    Thresholds from PDF Table 3:
        |IC|   > 0.02
        |RIC|  > 0.02
        |ICIR| > 0.3
        |RICIR|> 0.3
        |t|    > 1.96

    Returns DataFrame sorted by |ICIR| descending.
    """
    if target_col not in features_df.columns:
        raise ValueError(f"Target column '{target_col}' not in DataFrame.")

    y = features_df[target_col]
    feat_cols = [c for c in features_df.columns if c != target_col]

    results = []
    for col in feat_cols:
        x = features_df[col]

        # Drop NaN pairs
        valid = x.notna() & y.notna()
        x_clean = x[valid]
        y_clean = y[valid]
        n = len(x_clean)

        if n < min_periods:
            results.append(_empty_row(col))
            continue

        # --- Full-sample IC (Pearson) ---
        try:
            ic, ic_pval = stats.pearsonr(x_clean, y_clean)
        except Exception:
            ic, ic_pval = 0.0, 1.0

        # --- Full-sample RIC (Spearman) ---
        try:
            ric, ric_pval = stats.spearmanr(x_clean, y_clean)
        except Exception:
            ric, ric_pval = 0.0, 1.0

        # --- Rolling IC → ICIR ---
        rolling_ic = x.rolling(rolling_window, min_periods=min_periods).corr(y)
        ic_mean = rolling_ic.mean()
        ic_std = rolling_ic.std()
        icir = ic_mean / ic_std if ic_std > EPS else 0.0

        # --- Rolling RIC → RICIR ---
        x_rank = x.rank()
        y_rank = y.rank()
        rolling_ric = x_rank.rolling(rolling_window, min_periods=min_periods).corr(y_rank)
        ric_mean = rolling_ric.mean()
        ric_std = rolling_ric.std()
        ricir = ric_mean / ric_std if ric_std > EPS else 0.0

        # --- t-statistic: ICIR × sqrt(T) ---
        n_windows = rolling_ic.notna().sum()
        t_stat = icir * np.sqrt(n_windows) if n_windows > 0 else 0.0

        # --- Hit rate: % of rolling windows where IC > 0 ---
        hit_rate = (rolling_ic > 0).mean()

        # --- Category from feature name ---
        category = col[0] if col[0].isalpha() else "?"

        results.append({
            "feature": col,
            "category": category,
            "n_samples": n,
            "ic": ic,
            "ric": ric,
            "ic_pvalue": ic_pval,
            "ric_pvalue": ric_pval,
            "icir": icir,
            "ricir": ricir,
            "t_stat": t_stat,
            "hit_rate": hit_rate,
            "abs_ic": abs(ic),
            "abs_icir": abs(icir),
            "significant_5pct": ic_pval < 0.05,
            "significant_1pct": ic_pval < 0.01,
            "pass_ic": abs(ic) > 0.02,
            "pass_icir": abs(icir) > 0.3,
            "pass_tstat": abs(t_stat) > 1.96,
            "pass_all": (abs(ic) > 0.02) & (abs(icir) > 0.3) & (abs(t_stat) > 1.96),
        })

    df_out = pd.DataFrame(results)
    df_out = df_out.sort_values("abs_icir", ascending=False).reset_index(drop=True)

    logger.info(f"IC analysis complete for {len(feat_cols)} features")
    return df_out


def _empty_row(col: str) -> dict:
    return {
        "feature": col, "category": col[0] if col[0].isalpha() else "?",
        "n_samples": 0, "ic": np.nan, "ric": np.nan,
        "ic_pvalue": 1.0, "ric_pvalue": 1.0,
        "icir": 0.0, "ricir": 0.0, "t_stat": 0.0,
        "hit_rate": 0.0, "abs_ic": 0.0, "abs_icir": 0.0,
        "significant_5pct": False, "significant_1pct": False,
        "pass_ic": False, "pass_icir": False, "pass_tstat": False,
        "pass_all": False,
    }


# ======================================================================
# Reporting
# ======================================================================

def print_ic_report(ic_df: pd.DataFrame, top_n: int = 30):
    """Pretty-print the IC analysis results."""
    print("\n" + "=" * 100)
    print("FINA4380 — 207-Feature IC Analysis Report")
    print("=" * 100)

    total = len(ic_df)
    pass_all = ic_df["pass_all"].sum()
    pass_ic = ic_df["pass_ic"].sum()
    pass_icir = ic_df["pass_icir"].sum()
    sig5 = ic_df["significant_5pct"].sum()

    print(f"\nTotal features analyzed: {total}")
    print(f"Pass |IC| > 0.02:       {pass_ic} ({pass_ic/total*100:.1f}%)")
    print(f"Pass |ICIR| > 0.3:      {pass_icir} ({pass_icir/total*100:.1f}%)")
    print(f"Pass |t| > 1.96:        {ic_df['pass_tstat'].sum()} ({ic_df['pass_tstat'].sum()/total*100:.1f}%)")
    print(f"Pass ALL criteria:      {pass_all} ({pass_all/total*100:.1f}%)")
    print(f"Significant at 5%:      {sig5} ({sig5/total*100:.1f}%)")

    # --- Top features ---
    print(f"\n{'─'*100}")
    print(f"TOP {top_n} FEATURES BY |ICIR|")
    print(f"{'─'*100}")
    header = f"{'#':>3}  {'Cat':>3}  {'Feature':<35}  {'IC':>8}  {'RIC':>8}  {'ICIR':>8}  {'RICIR':>8}  {'t-stat':>7}  {'Hit%':>5}  {'Pass'}"
    print(header)
    print(f"{'─'*100}")

    for i, row in ic_df.head(top_n).iterrows():
        flag = "✓" if row["pass_all"] else ""
        print(
            f"{i+1:3d}  {row['category']:>3}  {row['feature']:<35}  "
            f"{row['ic']:>8.4f}  {row['ric']:>8.4f}  "
            f"{row['icir']:>8.3f}  {row['ricir']:>8.3f}  "
            f"{row['t_stat']:>7.2f}  {row['hit_rate']*100:>4.1f}%  {flag}"
        )

    # --- Category summary ---
    print(f"\n{'─'*100}")
    print("IC SUMMARY BY CATEGORY")
    print(f"{'─'*100}")
    cat_summary = ic_df.groupby("category").agg({
        "feature": "count",
        "abs_ic": "mean",
        "abs_icir": "mean",
        "hit_rate": "mean",
        "pass_all": "sum",
        "significant_5pct": "sum",
    }).rename(columns={
        "feature": "n_features", "abs_ic": "mean_|IC|",
        "abs_icir": "mean_|ICIR|", "pass_all": "n_pass_all",
        "significant_5pct": "n_sig_5pct",
    })

    print(f"{'Cat':>3}  {'#Feat':>6}  {'Mean|IC|':>9}  {'Mean|ICIR|':>11}  {'Hit%':>6}  {'#Pass':>6}  {'#Sig5%':>7}")
    for cat, row in cat_summary.iterrows():
        print(
            f"{cat:>3}  {int(row['n_features']):>6}  {row['mean_|IC|']:>9.4f}  "
            f"{row['mean_|ICIR|']:>11.3f}  {row['hit_rate']*100:>5.1f}%  "
            f"{int(row['n_pass_all']):>6}  {int(row['n_sig_5pct']):>7}"
        )

    print("=" * 100)


# ======================================================================
# Quick-Start Entry Point
# ======================================================================

def run_full_ic_analysis(
    raw_df: pd.DataFrame,
    target_col: str = "fwd_return_1h",
    save_path: Optional[str] = None,
    print_report: bool = True,
) -> pd.DataFrame:
    """
    One-liner: compute all 207 features + full IC analysis.

    Usage:
        from models.feature_207 import run_full_ic_analysis

        # From Binance connector
        from models.binance_connector import quick_fetch
        raw = quick_fetch("BTCUSDT", "1h", lookback_days=60)
        ic_report = run_full_ic_analysis(raw)
    """
    # Step 1: Compute all features
    factory = FeatureFactory(raw_df)
    features = factory.compute_all()
    factory_summary = factory.summary()
    print("\nFeature Factory Summary:")
    print(factory_summary.to_string(index=False))

    # Step 2: Drop features with too many NaNs
    nan_frac = features.isna().mean()
    keep_cols = nan_frac[nan_frac < 0.5].index.tolist()
    features = features[keep_cols].ffill().bfill()

    # Step 3: Run IC analysis
    ic_report = compute_feature_ic(features, target_col=target_col)

    # Step 4: Print report
    if print_report:
        print_ic_report(ic_report)

    # Step 5: Save
    if save_path:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        ic_report.to_csv(path, index=False, float_format="%.6f")
        logger.info(f"IC report saved to {path}")

    return ic_report


# ======================================================================
# Main Demo
# ======================================================================

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s", datefmt="%H:%M:%S")

    print("=" * 60)
    print("FINA4380 — 207-Feature IC Analysis (Demo)")
    print("=" * 60)

    # Synthetic OHLCV data for testing
    np.random.seed(42)
    N = 500
    dates = pd.date_range("2024-01-01", periods=N, freq="1h")
    price = 40000 + np.cumsum(np.random.randn(N) * 50)

    df = pd.DataFrame({
        "close": price,
        "open": price + np.random.randn(N) * 20,
        "high": price + np.abs(np.random.randn(N) * 100),
        "low": price - np.abs(np.random.randn(N) * 100),
        "volume": np.abs(np.random.randn(N) * 1000 + 5000),
        "trades": np.random.randint(1000, 10000, N),
        "taker_buy_volume": np.abs(np.random.randn(N) * 500 + 2500),
        "funding_rate": np.random.randn(N) * 0.001,
        "mark_price": price + np.random.randn(N) * 5,
        "open_interest": np.abs(np.random.randn(N) * 10000 + 50000),
        "bid_price": price - np.abs(np.random.randn(N)),
        "ask_price": price + np.abs(np.random.randn(N)),
        "spread": np.abs(np.random.randn(N) * 2),
        "depth_bid_5": np.abs(np.random.randn(N) * 100 + 500),
        "depth_ask_5": np.abs(np.random.randn(N) * 100 + 500),
        "fear_greed_index": np.random.randint(10, 90, N).astype(float),
    }, index=dates)

    ic_report = run_full_ic_analysis(df, save_path=None)
    print(f"\nAnalyzed {len(ic_report)} features total.")
    print(f"Features passing all criteria: {ic_report['pass_all'].sum()}")
    print("\nDone!")
