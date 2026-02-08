"""
Advanced Quantitative Features for Crypto Markets.

Reverse-engineered advanced features from hedge fund research, adapted for crypto:
    - Theme 1: CDaR (Conditional Drawdown-at-Risk) features
    - Theme 4: Feedback decomposition (trend vs mean-reversion)
    - Theme 6: Time dynamics features (beta, temporal deviation)
    - Theme 7: Wavelet multi-scale volatility (CVRC)
    - Theme 8: Jump classifier / Fano factor (Quantum framework)
    - Theme 9: Momentum surface smoothness (WAVE)
    - Theme 10: Order book microstructure
    - Custom: Additional market regime features

Usage:
    from models.advanced_features import AdvancedFeatureEngineer

    afe = AdvancedFeatureEngineer()
    features_df = afe.compute_all(df, returns_col='log_return_1')
"""

import pandas as pd
import numpy as np
from typing import List, Tuple, Optional, Dict
import logging
import warnings

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


class AdvancedFeatureEngineer:
    """
    Compute advanced quantitative features for crypto market analysis.

    This class implements hedge-fund-grade features adapted for crypto:
    - Drawdown-at-risk (CDaR) metrics
    - Multi-scale wavelet decomposition
    - Temporal dynamics and time-series structure
    - Quantum-inspired jump classification
    - Feedback loop decomposition
    - Order book microstructure signals

    All methods work with minimal configuration and gracefully handle missing data.
    """

    def __init__(self, random_state: int = 42, verbose: bool = True):
        """
        Initialize the advanced feature engineer.

        Args:
            random_state: For reproducibility
            verbose: Whether to log processing info
        """
        self.random_state = random_state
        self.verbose = verbose
        if not verbose:
            logger.setLevel(logging.WARNING)

    # =====================================================================
    # THEME 1: CONDITIONAL DRAWDOWN-AT-RISK (CDaR) FEATURES
    # =====================================================================

    def compute_cdar_features(
        self, returns: pd.Series, windows: Optional[List[int]] = None
    ) -> pd.DataFrame:
        """
        Compute Conditional Drawdown-at-Risk features.

        CDaR measures tail risk of drawdowns, crucial for hedge fund strategies.

        Args:
            returns: Series of log returns
            windows: Window sizes for rolling computation (default [20, 50, 100])

        Returns:
            DataFrame with ~8 CDaR-related features:
                - rolling_max_dd: Maximum drawdown in window
                - current_dd: Current drawdown from peak
                - dd_duration: Bars since start of drawdown
                - recovery_rate: Speed of recovery from trough
                - cdar_90: CDaR at 90% confidence
                - dd_vol_ratio: Drawdown vs realized volatility
        """
        if windows is None:
            windows = [20, 50, 100]

        features = pd.DataFrame(index=returns.index)

        try:
            # Cumulative returns (drawdown measured from peak)
            cum_ret = (1 + returns).cumprod()

            for w in windows:
                prefix = f"cdar_{w}"

                # Rolling running max
                running_max = cum_ret.rolling(window=w).max()

                # Maximum drawdown: (price - peak) / peak
                max_dd = (cum_ret - running_max) / running_max
                features[f"{prefix}_max_dd"] = max_dd

                # Current drawdown from window peak
                features[f"{prefix}_current_dd"] = (cum_ret - running_max) / running_max

                # Drawdown duration: bars since last peak
                peak_idx = cum_ret.rolling(window=w).apply(
                    lambda x: len(x) - 1 - np.argmax(x[::-1]), raw=False
                )
                dd_duration = np.arange(len(cum_ret)) - peak_idx
                features[f"{prefix}_dd_duration"] = dd_duration.clip(lower=0)

                # Recovery rate: speed of recovery from trough
                trough_idx = cum_ret.rolling(window=w).apply(
                    lambda x: np.argmin(x) if len(x) > 0 else 0, raw=False
                )
                recovery = []
                for i in range(len(cum_ret)):
                    if i < w or trough_idx.iloc[i] == 0:
                        recovery.append(np.nan)
                    else:
                        trough_val = cum_ret.iloc[
                            int(max(0, i - w + trough_idx.iloc[i]))
                        ]
                        recovery.append((cum_ret.iloc[i] - trough_val) / abs(trough_val))
                features[f"{prefix}_recovery_rate"] = recovery

                # CDaR at 90% confidence: mean of worst 10% of drawdowns
                dd_window = max_dd.rolling(window=w)
                cdar_90 = dd_window.apply(
                    lambda x: x.nsmallest(max(1, int(0.1 * len(x)))).mean()
                    if len(x) > 0
                    else np.nan,
                    raw=False,
                )
                features[f"{prefix}_cdar_90"] = cdar_90

                # Drawdown to volatility ratio
                vol = returns.rolling(window=w).std()
                features[f"{prefix}_dd_vol_ratio"] = np.abs(max_dd) / (vol + 1e-8)

            logger.info(f"Computed {len(features.columns)} CDaR features")
            return features

        except Exception as e:
            logger.warning(f"Error computing CDaR features: {e}")
            return pd.DataFrame(index=returns.index)

    # =====================================================================
    # THEME 6: TIME DYNAMICS FEATURES
    # =====================================================================

    def compute_time_dynamics(
        self, returns: pd.Series, windows: Optional[List[int]] = None
    ) -> pd.DataFrame:
        """
        Compute time dynamics features capturing market structure.

        Features describe temporal autocorrelation, volatility of changes, and trends.

        Args:
            returns: Series of log returns
            windows: Window sizes (default [5, 10, 20, 50])

        Returns:
            DataFrame with 3 features per window = ~12 features:
                - beta: Mean / Std (signal-to-noise ratio)
                - temporal_deviation: Normalized cumulative deviation
                - temporal_gradient: Vol of changes / average vol
        """
        if windows is None:
            windows = [5, 10, 20, 50]

        features = pd.DataFrame(index=returns.index)

        try:
            for w in windows:
                prefix = f"td_{w}"

                # Beta: signal-to-noise = mu / sigma
                mu = returns.rolling(w).mean()
                sigma = returns.rolling(w).std()
                features[f"{prefix}_beta"] = mu / (sigma + 1e-8)

                # Proper time deviation: normalized cumulative deviation
                cum_dev = returns.rolling(w).apply(
                    lambda x: np.sum(np.abs(x - x.mean())) / (np.sum(np.abs(x)) + 1e-8)
                    if len(x) > 0
                    else 0,
                    raw=False,
                )
                features[f"{prefix}_temporal_dev"] = cum_dev

                # Temporal gradient: volatility of changes / average volatility
                ret_changes = returns.diff().abs()
                vol_changes = ret_changes.rolling(w).std()
                avg_vol = returns.rolling(w).std()
                features[f"{prefix}_temporal_gradient"] = vol_changes / (avg_vol + 1e-8)

            logger.info(f"Computed {len(features.columns)} time dynamics features")
            return features

        except Exception as e:
            logger.warning(f"Error computing time dynamics features: {e}")
            return pd.DataFrame(index=returns.index)

    # =====================================================================
    # THEME 7: WAVELET MULTI-SCALE VOLATILITY (CVRC)
    # =====================================================================

    def _haar_wavelet_decompose(
        self, signal: np.ndarray, levels: int = 4
    ) -> Dict[int, np.ndarray]:
        """
        Decompose signal using Haar wavelets (numpy-based, no pywt dependency).

        Args:
            signal: 1D array to decompose
            levels: Number of decomposition levels

        Returns:
            Dictionary mapping level -> detail coefficients
        """
        decomp = {}
        current = signal.copy()

        for level in range(levels):
            if len(current) < 2:
                break

            # Haar decomposition: approximate and detail
            n = len(current)
            approx = np.array(
                [(current[i] + current[i + 1]) / 2 for i in range(0, n - 1, 2)]
            )
            detail = np.array(
                [(current[i] - current[i + 1]) / 2 for i in range(0, n - 1, 2)]
            )

            decomp[level] = detail
            current = approx

        return decomp

    def compute_wavelet_features(
        self, returns: pd.Series, levels: int = 4
    ) -> pd.DataFrame:
        """
        Compute multi-scale volatility using wavelet decomposition.

        CVRC (Conditional Volatility Regime Clustering) captures volatility
        structure across time scales.

        Args:
            returns: Series of log returns
            levels: Number of wavelet decomposition levels (default 4)

        Returns:
            DataFrame with ~15 wavelet features:
                - Energy at each scale (4 features)
                - Cross-scale energy ratios (3 features)
                - Persistence metrics (2 features)
                - Coherence and smoothness (remaining)
        """
        features = pd.DataFrame(index=returns.index)

        try:
            # Use rolling windows for time-varying features
            window = 128  # Standard window for wavelet analysis

            energies_by_level = {i: [] for i in range(levels)}
            coherence_list = []
            persistence_list = []

            for t in range(window, len(returns)):
                signal = returns.iloc[t - window : t].values

                # Wavelet decomposition
                decomp = self._haar_wavelet_decompose(signal, levels)

                # Energy at each scale
                for level in range(levels):
                    if level in decomp:
                        energy = np.sum(decomp[level] ** 2) / window
                        energies_by_level[level].append(energy)

                # Cross-scale energy ratios
                if levels >= 2:
                    e1 = (
                        np.sum(decomp[0] ** 2) / window
                        if 0 in decomp
                        else 1e-8
                    )
                    e2 = (
                        np.sum(decomp[1] ** 2) / window
                        if 1 in decomp
                        else 1e-8
                    )
                    coherence_list.append(e1 / (e2 + 1e-8))

                # Persistence: autocorrelation of detail at finest scale
                if 0 in decomp and len(decomp[0]) > 1:
                    detail = decomp[0]
                    acf = np.corrcoef(detail[:-1], detail[1:])[0, 1]
                    persistence_list.append(acf)

            # Pad with NaN for alignment
            nan_pad = [np.nan] * window

            # Energy features at each scale
            for level in range(levels):
                energy_arr = np.array(
                    nan_pad + energies_by_level[level]
                )
                energy_arr = energy_arr[: len(returns)]
                features[f"wavelet_energy_level{level}"] = energy_arr

            # Cross-scale ratios
            if len(coherence_list) > 0:
                coherence_arr = np.array(nan_pad + coherence_list)[: len(returns)]
                features["wavelet_coherence"] = coherence_arr

            # Persistence
            if len(persistence_list) > 0:
                persistence_arr = np.array(nan_pad + persistence_list)[: len(returns)]
                features["wavelet_persistence"] = persistence_arr

            # Energy ratio (total / finest scale)
            if "wavelet_energy_level0" in features.columns:
                total_energy = features[
                    [c for c in features.columns if c.startswith("wavelet_energy")]
                ].sum(axis=1)
                features["wavelet_total_energy"] = total_energy
                features["wavelet_energy_concentration"] = (
                    features["wavelet_energy_level0"] / (total_energy + 1e-8)
                )

            logger.info(f"Computed {len(features.columns)} wavelet features")
            return features

        except Exception as e:
            logger.warning(f"Error computing wavelet features: {e}")
            return pd.DataFrame(index=returns.index)

    # =====================================================================
    # THEME 8: JUMP CLASSIFIER / FANO FACTOR (Quantum Framework)
    # =====================================================================

    def compute_jump_features(
        self, returns: pd.Series, n_levels: int = 20, window: int = 50
    ) -> pd.DataFrame:
        """
        Compute quantum-inspired jump classification features.

        Uses Fano factor (Var/Mean ratio) to identify discontinuous behavior,
        useful for detecting regime changes and market microstructure effects.

        Args:
            returns: Series of log returns
            n_levels: Number of discretization levels (default 20)
            window: Rolling window size (default 50)

        Returns:
            DataFrame with ~6 features:
                - jump_count: Number of discrete level transitions
                - fano_factor: Var / mean of level counts
                - level_entropy: Shannon entropy of level distribution
                - purity: Concentration in dominant level
        """
        features = pd.DataFrame(index=returns.index)

        try:
            # Discretize returns into n_levels
            ret_min, ret_max = returns.min(), returns.max()
            bins = np.linspace(ret_min, ret_max, n_levels + 1)
            levels = np.digitize(returns, bins) - 1
            levels = np.clip(levels, 0, n_levels - 1)

            # Rolling features
            jump_counts = []
            fano_factors = []
            entropies = []
            purities = []

            for t in range(window, len(returns)):
                window_levels = levels[t - window : t]

                # Count transitions between levels
                transitions = np.sum(np.abs(np.diff(window_levels)) > 0)
                jump_counts.append(transitions)

                # Fano factor: Var(count) / E[count]
                level_counts = np.bincount(window_levels, minlength=n_levels)
                mean_count = np.mean(level_counts[level_counts > 0])
                var_count = np.var(level_counts[level_counts > 0])
                fano = var_count / (mean_count + 1e-8)
                fano_factors.append(fano)

                # Shannon entropy
                probs = level_counts / np.sum(level_counts)
                probs = probs[probs > 0]
                entropy = -np.sum(probs * np.log2(probs + 1e-8))
                entropies.append(entropy)

                # Purity: max probability (inverse of entropy)
                purity = np.max(level_counts) / window
                purities.append(purity)

            # Align with original index
            nan_pad = [np.nan] * window

            features["jump_count"] = nan_pad + jump_counts
            features["fano_factor"] = nan_pad + fano_factors
            features["level_entropy"] = nan_pad + entropies
            features["level_purity"] = nan_pad + purities

            # Creation/annihilation events (jumps in excess of mean)
            mean_jumps = np.mean(jump_counts)
            features["jump_creation"] = (
                features["jump_count"] > mean_jumps * 1.5
            ).astype(float)
            features["jump_annihilation"] = (
                features["jump_count"] < mean_jumps * 0.5
            ).astype(float)

            features = features[: len(returns)]

            logger.info(f"Computed {len(features.columns)} jump classification features")
            return features

        except Exception as e:
            logger.warning(f"Error computing jump features: {e}")
            return pd.DataFrame(index=returns.index)

    # =====================================================================
    # THEME 4: FEEDBACK DECOMPOSITION
    # =====================================================================

    def compute_feedback_features(
        self, returns: pd.Series, windows: Optional[List[int]] = None
    ) -> pd.DataFrame:
        """
        Decompose returns into trend-reinforcing vs mean-reverting components.

        Uses autocorrelation to identify positive feedback (momentum) vs
        negative feedback (mean-reversion).

        Args:
            returns: Series of log returns
            windows: Window sizes (default [10, 20, 50])

        Returns:
            DataFrame with ~8 features:
                - trend_ratio: Strength of positive autocorrelation
                - dissipation_proxy: Autocorrelation decay rate
                - crowding_proxy: Kurtosis indicating extreme events
        """
        if windows is None:
            windows = [10, 20, 50]

        features = pd.DataFrame(index=returns.index)

        try:
            for w in windows:
                prefix = f"feedback_{w}"

                # Autocorrelation at lag 1
                acf_1 = returns.rolling(w).apply(
                    lambda x: x.autocorr(lag=1) if len(x) > 1 else np.nan,
                    raw=False,
                )
                features[f"{prefix}_acf_lag1"] = acf_1

                # Autocorrelation at lag 2
                acf_2 = returns.rolling(w).apply(
                    lambda x: x.autocorr(lag=2) if len(x) > 2 else np.nan,
                    raw=False,
                )

                # Trend ratio: positive ACF indicates trend-following
                trend_ratio = acf_1 / (acf_1.abs() + 1e-8)
                features[f"{prefix}_trend_ratio"] = trend_ratio

                # Dissipation proxy: ACF decay rate
                dissipation = (acf_1 - acf_2) / (np.abs(acf_1) + 1e-8)
                features[f"{prefix}_dissipation"] = dissipation

                # Crowding proxy: rolling kurtosis
                kurtosis = returns.rolling(w).apply(
                    lambda x: pd.Series(x).kurtosis() if len(x) > 3 else np.nan,
                    raw=False,
                )
                features[f"{prefix}_crowding_kurtosis"] = kurtosis

            logger.info(f"Computed {len(features.columns)} feedback features")
            return features

        except Exception as e:
            logger.warning(f"Error computing feedback features: {e}")
            return pd.DataFrame(index=returns.index)

    # =====================================================================
    # THEME 9: MOMENTUM SURFACE SMOOTHNESS (WAVE)
    # =====================================================================

    def compute_momentum_surface(
        self, returns: pd.Series, windows: Optional[List[int]] = None
    ) -> pd.DataFrame:
        """
        Compute momentum surface smoothness (WAVE analysis).

        Measures persistence and self-similarity of returns across scales.

        Args:
            returns: Series of log returns
            windows: Window sizes (default [5, 10, 20, 50])

        Returns:
            DataFrame with ~8 features:
                - smooth_score: Autocorrelation consistency
                - hurst_exponent: Long-memory proxy (R/S analysis)
                - variance_ratio: Variance at different scales
        """
        if windows is None:
            windows = [5, 10, 20, 50]

        features = pd.DataFrame(index=returns.index)

        try:
            for w in windows:
                prefix = f"wave_{w}"

                # Smooth score: consistency of autocorrelations
                acf_values = returns.rolling(w).apply(
                    lambda x: x.autocorr(lag=1) if len(x) > 1 else np.nan,
                    raw=False,
                )
                acf_smooth = acf_values.rolling(w).std()
                features[f"{prefix}_smooth_score"] = 1 / (acf_smooth + 1e-1)

                # Hurst exponent approximation via R/S analysis
                def hurst_approx(x):
                    if len(x) < 10:
                        return np.nan
                    mean = np.mean(x)
                    y = np.cumsum(x - mean)
                    r = np.max(y) - np.min(y)
                    s = np.std(x, ddof=1)
                    return np.log(r / (s + 1e-8)) / np.log(len(x))

                hurst = returns.rolling(w).apply(hurst_approx, raw=True)
                features[f"{prefix}_hurst"] = hurst

                # Variance ratio: var(2-period) / 2*var(1-period)
                ret_2 = returns.rolling(2).sum()
                var_1 = returns.rolling(w).var()
                var_2 = ret_2.rolling(w).var()
                vr = var_2 / (2 * var_1 + 1e-8)
                features[f"{prefix}_variance_ratio"] = vr

            logger.info(f"Computed {len(features.columns)} momentum surface features")
            return features

        except Exception as e:
            logger.warning(f"Error computing momentum surface features: {e}")
            return pd.DataFrame(index=returns.index)

    # =====================================================================
    # THEME 10: ORDER BOOK MICROSTRUCTURE
    # =====================================================================

    def compute_microstructure_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute order book microstructure features.

        Requires order book or volume/price data. Gracefully skipped if unavailable.

        Args:
            df: DataFrame with optional columns:
                - bid, ask (bid-ask prices)
                - bid_size, ask_size
                - volume
                - price

        Returns:
            DataFrame with ~10 microstructure features (or empty if data unavailable)
        """
        features = pd.DataFrame(index=df.index)

        try:
            # Bid-ask spread and midpoint
            if "bid" in df.columns and "ask" in df.columns:
                bid = df["bid"]
                ask = df["ask"]
                mid = (bid + ask) / 2

                # Spread
                features["spread"] = ask - bid
                features["spread_pct"] = (ask - bid) / mid

                # Bid-ask symmetry
                if "bid_size" in df.columns and "ask_size" in df.columns:
                    bid_size = df["bid_size"]
                    ask_size = df["ask_size"]

                    features["size_imbalance"] = (bid_size - ask_size) / (
                        bid_size + ask_size + 1e-8
                    )

                    # Multi-level imbalance (approximation from aggregate)
                    features["side_imbalance"] = (bid_size / (ask_size + 1e-8)) - 1

            # Volume-based features
            if "volume" in df.columns:
                volume = df["volume"]
                vol_sma = volume.rolling(20).mean()

                features["volume_intensity"] = volume / (vol_sma + 1e-8)
                features["volume_trend"] = volume.pct_change(5)

                # VPIN approximation: variance in price scaled by volume
                if "price_ohlcv__close" in df.columns or "close" in df.columns:
                    price_col = (
                        "price_ohlcv__close"
                        if "price_ohlcv__close" in df.columns
                        else "close"
                    )
                    if price_col in df.columns:
                        price_changes = df[price_col].pct_change().abs()
                        vpin = (price_changes / price_changes.rolling(20).std()) * (
                            volume / volume.rolling(20).mean()
                        )
                        features["vpin_approx"] = vpin

            if len(features.columns) > 0:
                logger.info(
                    f"Computed {len(features.columns)} microstructure features"
                )
            else:
                logger.warning(
                    "No order book/volume data found. Microstructure features skipped."
                )

            return features

        except Exception as e:
            logger.warning(f"Error computing microstructure features: {e}")
            return pd.DataFrame(index=df.index)

    # =====================================================================
    # MASTER COMPUTE METHOD
    # =====================================================================

    def compute_all(
        self, df: pd.DataFrame, returns_col: str = "log_return_1"
    ) -> pd.DataFrame:
        """
        Compute all advanced features in one call.

        Args:
            df: DataFrame with returns and optional market data
            returns_col: Name of returns column (default 'log_return_1')

        Returns:
            DataFrame with all computed features (same index as input)

        Raises:
            ValueError: If returns_col not in df
        """
        logger.info("Computing all advanced features...")

        if returns_col not in df.columns:
            raise ValueError(f"Returns column '{returns_col}' not found in DataFrame")

        returns = df[returns_col]

        # Initialize output
        all_features = pd.DataFrame(index=df.index)

        # Compute each feature group
        cdar_df = self.compute_cdar_features(returns)
        all_features = pd.concat([all_features, cdar_df], axis=1)

        time_dyn_df = self.compute_time_dynamics(returns)
        all_features = pd.concat([all_features, time_dyn_df], axis=1)

        wavelet_df = self.compute_wavelet_features(returns)
        all_features = pd.concat([all_features, wavelet_df], axis=1)

        jump_df = self.compute_jump_features(returns)
        all_features = pd.concat([all_features, jump_df], axis=1)

        feedback_df = self.compute_feedback_features(returns)
        all_features = pd.concat([all_features, feedback_df], axis=1)

        wave_df = self.compute_momentum_surface(returns)
        all_features = pd.concat([all_features, wave_df], axis=1)

        micro_df = self.compute_microstructure_features(df)
        all_features = pd.concat([all_features, micro_df], axis=1)

        # Clean up infinities and extreme values
        all_features = all_features.replace([np.inf, -np.inf], np.nan)
        all_features = all_features.clip(-100, 100)  # Reasonable bounds

        logger.info(
            f"Computed {len(all_features.columns)} advanced features in total"
        )
        logger.info(f"Feature shape: {all_features.shape}")
        logger.info(f"Missing values: {all_features.isna().sum().sum()}")

        return all_features


if __name__ == "__main__":
    # Example usage
    np.random.seed(42)
    n_periods = 500

    # Generate synthetic returns
    returns = pd.Series(
        np.random.normal(0.0005, 0.02, n_periods), name="log_return_1"
    )
    returns.index = pd.date_range(start="2023-01-01", periods=n_periods, freq="1H")

    # Create DataFrame with optional order book columns
    df = pd.DataFrame(returns)
    df["price_ohlcv__close"] = (1 + returns).cumprod() * 100
    df["volume"] = np.random.exponential(1000, n_periods)
    df["bid"] = df["price_ohlcv__close"] - 0.05
    df["ask"] = df["price_ohlcv__close"] + 0.05

    # Compute features
    afe = AdvancedFeatureEngineer(verbose=True)
    features = afe.compute_all(df, returns_col="log_return_1")

    print(f"\nFeature matrix shape: {features.shape}")
    print(f"\nFirst few features:")
    print(features.iloc[:10, :5])
    print(f"\nMissing values per feature:")
    print(features.isna().sum()[features.isna().sum() > 0].head(10))
