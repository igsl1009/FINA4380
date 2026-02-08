"""
Feature engineering for pairs trading with ML enhancement.

Generates 50+ features from spread data and Kalman filter outputs.
"""

import logging
from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import argrelextrema

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Generates features for pairs trading."""

    def __init__(self):
        """Initialize feature engineer."""
        pass

    def calculate_z_score(
        self,
        spread: pd.Series,
        window: int = 20,
    ) -> pd.Series:
        """
        Calculate z-score of spread.

        Args:
            spread: Spread series
            window: Rolling window size

        Returns:
            Z-score series
        """
        rolling_mean = spread.rolling(window=window).mean()
        rolling_std = spread.rolling(window=window).std()
        z_score = (spread - rolling_mean) / (rolling_std + 1e-10)
        return z_score

    def calculate_half_life(
        self,
        spread: pd.Series,
        window: int = 60,
    ) -> pd.Series:
        """
        Calculate half-life of mean reversion in rolling window.

        Args:
            spread: Spread series
            window: Window size

        Returns:
            Half-life series
        """
        half_life_series = pd.Series(np.nan, index=spread.index)

        for i in range(window, len(spread)):
            spread_window = spread.iloc[i - window : i].values
            spread_window = spread_window[~np.isnan(spread_window)]

            if len(spread_window) < 10:
                continue

            try:
                spread_mean = spread_window - np.mean(spread_window)
                delta_spread = np.diff(spread_mean)
                spread_lag = spread_mean[:-1]

                X = np.column_stack([np.ones(len(spread_lag)), spread_lag])
                coef = np.linalg.lstsq(X, delta_spread, rcond=None)[0]
                beta = coef[1]

                if -1 < beta < 0:
                    hl = np.log(2) / (-beta)
                    half_life_series.iloc[i] = max(1, min(hl, 1000))  # Clip to [1, 1000]

            except Exception:
                continue

        return half_life_series

    def calculate_rolling_stats(
        self,
        spread: pd.Series,
        windows: list = None,
    ) -> pd.DataFrame:
        """
        Calculate rolling statistics.

        Args:
            spread: Spread series
            windows: List of window sizes

        Returns:
            DataFrame with rolling stats
        """
        if windows is None:
            windows = [20, 60, 120]

        features = pd.DataFrame(index=spread.index)

        for w in windows:
            features[f"rolling_mean_{w}"] = spread.rolling(window=w).mean()
            features[f"rolling_std_{w}"] = spread.rolling(window=w).std()
            features[f"rolling_skew_{w}"] = spread.rolling(window=w).skew()
            features[f"rolling_kurt_{w}"] = spread.rolling(window=w).kurt()
            features[f"rolling_min_{w}"] = spread.rolling(window=w).min()
            features[f"rolling_max_{w}"] = spread.rolling(window=w).max()
            features[f"rolling_range_{w}"] = (
                spread.rolling(window=w).max() - spread.rolling(window=w).min()
            )

        return features

    def calculate_kalman_features(
        self,
        spread: pd.Series,
        kalman_states: np.ndarray,
        kalman_covariances: np.ndarray,
        kalman_innovations: np.ndarray,
        kalman_gains: np.ndarray,
    ) -> pd.DataFrame:
        """
        Extract features from Kalman filter outputs.

        Args:
            spread: Original spread series
            kalman_states: Filtered states
            kalman_covariances: State covariances
            kalman_innovations: Innovations
            kalman_gains: Kalman gains

        Returns:
            DataFrame with Kalman features
        """
        features = pd.DataFrame(index=spread.index)

        # State features
        if kalman_states.shape[1] >= 1:
            features["kalman_beta"] = kalman_states[:, 0]
            features["kalman_beta_lag1_diff"] = kalman_states[:, 0] - np.roll(kalman_states[:, 0], 1)
            features["kalman_beta_lag5_diff"] = kalman_states[:, 0] - np.roll(kalman_states[:, 0], 5)
            features["kalman_beta_rolling_std"] = (
                pd.Series(kalman_states[:, 0]).rolling(window=20).std()
            )

        # Covariance features
        if kalman_covariances.shape[1] >= 1:
            features["kalman_cov_trace"] = np.trace(kalman_covariances, axis1=1, axis2=2)
            features["kalman_state_uncertainty"] = np.sqrt(kalman_covariances[:, 0, 0])

        # Innovation features
        features["kalman_innovation"] = kalman_innovations
        features["kalman_innovation_abs"] = np.abs(kalman_innovations)
        features["kalman_innovation_lag1"] = np.roll(kalman_innovations, 1)
        features["kalman_innovation_rolling_mean"] = (
            pd.Series(kalman_innovations).rolling(window=20).mean()
        )
        features["kalman_innovation_rolling_std"] = (
            pd.Series(kalman_innovations).rolling(window=20).std()
        )

        # Kalman gain features
        if kalman_gains.shape[1] >= 1:
            features["kalman_gain_0"] = kalman_gains[:, 0]
            features["kalman_gain_rolling_mean"] = (
                pd.Series(kalman_gains[:, 0]).rolling(window=20).mean()
            )

        return features

    def calculate_technical_indicators(
        self,
        spread: pd.Series,
        windows: list = None,
    ) -> pd.DataFrame:
        """
        Calculate technical indicators on spread.

        Args:
            spread: Spread series
            windows: List of window sizes for indicators

        Returns:
            DataFrame with technical indicators
        """
        if windows is None:
            windows = [14, 20]

        features = pd.DataFrame(index=spread.index)

        # RSI (Relative Strength Index)
        for w in windows:
            delta = spread.diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=w).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=w).mean()
            rs = gain / (loss + 1e-10)
            rsi = 100 - (100 / (1 + rs))
            features[f"rsi_{w}"] = rsi

        # MACD (Moving Average Convergence Divergence)
        ema12 = spread.ewm(span=12).mean()
        ema26 = spread.ewm(span=26).mean()
        macd_line = ema12 - ema26
        signal_line = macd_line.ewm(span=9).mean()
        features["macd_line"] = macd_line
        features["macd_signal"] = signal_line
        features["macd_histogram"] = macd_line - signal_line

        # Bollinger Bands
        for w in windows:
            sma = spread.rolling(window=w).mean()
            std = spread.rolling(window=w).std()
            features[f"bb_upper_{w}"] = sma + 2 * std
            features[f"bb_lower_{w}"] = sma - 2 * std
            features[f"bb_middle_{w}"] = sma
            features[f"bb_width_{w}"] = 4 * std
            features[f"bb_position_{w}"] = (spread - features[f"bb_lower_{w}"]) / (
                features[f"bb_width_{w}"] + 1e-10
            )

        # ATR (Average True Range) - approximation using rolling range
        high = spread.rolling(window=1).max()
        low = spread.rolling(window=1).min()
        tr = high - low
        atr = tr.rolling(window=14).mean()
        features["atr_14"] = atr

        return features

    def calculate_regime_features(
        self,
        spread: pd.Series,
        vol_window: int = 20,
    ) -> pd.DataFrame:
        """
        Calculate regime features (volatility, trend, etc.).

        Args:
            spread: Spread series
            vol_window: Window for volatility calculation

        Returns:
            DataFrame with regime features
        """
        features = pd.DataFrame(index=spread.index)

        # Volatility regime
        rolling_vol = spread.rolling(window=vol_window).std()
        vol_percentile = rolling_vol.rolling(window=60).quantile(0.5)
        features["volatility_regime"] = (rolling_vol > vol_percentile).astype(int)

        # Trend regime
        sma_short = spread.rolling(window=20).mean()
        sma_long = spread.rolling(window=60).mean()
        features["trend_regime"] = (sma_short > sma_long).astype(int)

        # Momentum
        features["momentum_5d"] = spread.diff(5)
        features["momentum_20d"] = spread.diff(20)

        # Relative position in range
        rolling_min = spread.rolling(window=60).min()
        rolling_max = spread.rolling(window=60).max()
        features["position_in_range"] = (spread - rolling_min) / (rolling_max - rolling_min + 1e-10)

        return features

    def calculate_cross_asset_features(
        self,
        spread: pd.Series,
        market_proxy: pd.Series,
        vix_data: Optional[pd.Series] = None,
    ) -> pd.DataFrame:
        """
        Calculate cross-asset features.

        Args:
            spread: Spread series
            market_proxy: Market proxy (e.g., SPY returns)
            vix_data: VIX data

        Returns:
            DataFrame with cross-asset features
        """
        features = pd.DataFrame(index=spread.index)

        # Correlation with market
        spread_returns = spread.pct_change()
        if hasattr(market_proxy, 'pct_change'):
            market_returns = market_proxy.pct_change()
        else:
            market_returns = pd.Series(np.diff(market_proxy) / (market_proxy[:-1] + 1e-10),
                                      index=spread.index[1:])
            market_returns = pd.Series(np.nan, index=spread.index[:1]).append(market_returns)

        corr_20 = spread_returns.rolling(window=20).corr(market_returns)
        features["spread_market_correlation"] = corr_20

        # Beta with market
        cov_20 = spread_returns.rolling(window=20).cov(market_returns)
        var_market = market_returns.rolling(window=20).var()
        features["spread_market_beta"] = cov_20 / (var_market + 1e-10)

        # VIX features if available
        if vix_data is not None:
            features["vix_level"] = vix_data.reindex(spread.index, method='ffill')
            features["vix_change"] = features["vix_level"].diff()
            features["vix_percentile"] = (
                features["vix_level"].rolling(window=60).quantile(0.5)
            )

        return features

    def calculate_temporal_features(
        self,
        index: pd.DatetimeIndex,
    ) -> pd.DataFrame:
        """
        Calculate temporal/calendar features.

        Args:
            index: DatetimeIndex

        Returns:
            DataFrame with temporal features
        """
        features = pd.DataFrame(index=index)

        # Day of week (0=Monday, 6=Sunday)
        features["day_of_week"] = index.dayofweek

        # Month
        features["month"] = index.month

        # Quarter
        features["quarter"] = index.quarter

        # Day of month
        features["day_of_month"] = index.day

        # Week of year
        features["week_of_year"] = index.isocalendar().week

        # Is end of month
        features["is_month_end"] = index.is_month_end.astype(int)

        # Hour (for intraday data)
        features["hour"] = index.hour

        # One-hot encode day of week
        for d in range(5):  # Only weekdays
            features[f"dow_{d}"] = (features["day_of_week"] == d).astype(int)

        return features

    def engineer_all_features(
        self,
        spread: pd.Series,
        kalman_result: Dict,
        market_proxy: Optional[pd.Series] = None,
        vix_data: Optional[pd.Series] = None,
    ) -> pd.DataFrame:
        """
        Engineer all features comprehensively.

        Args:
            spread: Spread series
            kalman_result: Results from Kalman filter
            market_proxy: Market proxy series
            vix_data: VIX data

        Returns:
            Combined DataFrame with all features
        """
        logger.info("Engineering features...")

        features = pd.DataFrame(index=spread.index)

        # Spread features
        features["spread"] = spread
        features["spread_lag1"] = spread.shift(1)
        features["spread_lag5"] = spread.shift(5)
        features["spread_diff"] = spread.diff()
        features["spread_pct_change"] = spread.pct_change()

        # Z-score features
        for w in [10, 20, 60]:
            z = self.calculate_z_score(spread, window=w)
            features[f"z_score_{w}"] = z
            features[f"z_score_abs_{w}"] = np.abs(z)

        # Half-life
        features["half_life_60"] = self.calculate_half_life(spread, window=60)

        # Rolling stats
        rolling_stats = self.calculate_rolling_stats(spread)
        features = features.join(rolling_stats)

        # Kalman features
        if kalman_result and 'states' in kalman_result:
            kalman_features = self.calculate_kalman_features(
                spread,
                kalman_result['states'],
                kalman_result['covariances'],
                kalman_result['innovations'],
                kalman_result['kalman_gains'],
            )
            features = features.join(kalman_features)

        # Technical indicators
        tech_features = self.calculate_technical_indicators(spread)
        features = features.join(tech_features)

        # Regime features
        regime_features = self.calculate_regime_features(spread)
        features = features.join(regime_features)

        # Cross-asset features
        if market_proxy is not None:
            cross_features = self.calculate_cross_asset_features(spread, market_proxy, vix_data)
            features = features.join(cross_features)

        # Temporal features
        temporal_features = self.calculate_temporal_features(spread.index)
        features = features.join(temporal_features)

        # Log feature count
        n_features = features.shape[1] - 1  # Exclude index
        logger.info(f"Engineered {n_features} features")

        return features
