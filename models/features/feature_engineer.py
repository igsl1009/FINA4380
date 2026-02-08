"""
Feature Engineering Pipeline for Crypto Portfolio Optimization.

Transforms raw collector data into ML-ready features:
    - Returns computation (log returns, forward returns)
    - Technical indicators (momentum, volatility, mean-reversion)
    - Cross-asset features (correlations, relative strength)
    - Lag features and rolling statistics
    - Missing data handling and normalization

Usage:
    from models.feature_engineer import FeatureEngineer

    fe = FeatureEngineer(target_horizon=1, lookback_windows=[5, 10, 30])
    X, y = fe.fit_transform(df)
"""

import pandas as pd
import numpy as np
from typing import List, Tuple, Optional
from sklearn.preprocessing import StandardScaler, RobustScaler
import logging
import warnings

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Transform raw crypto data into ML-ready features for portfolio optimization.

    Parameters:
        target_horizon: Number of periods ahead for the prediction target (default 1)
        lookback_windows: Rolling window sizes for feature computation
        target_col: Column to use for return computation (default: price close)
        scaler_type: "standard" or "robust" (robust is better for crypto outliers)
        drop_na: Whether to drop rows with NaN after feature creation
    """

    def __init__(
        self,
        target_horizon: int = 1,
        lookback_windows: Optional[List[int]] = None,
        target_col: str = "price_ohlcv__close",
        scaler_type: str = "robust",
        drop_na: bool = True,
    ):
        self.target_horizon = target_horizon
        self.lookback_windows = lookback_windows or [5, 10, 20, 50]
        self.target_col = target_col
        self.scaler_type = scaler_type
        self.drop_na = drop_na
        self.scaler = None
        self.feature_names: List[str] = []

    # ------------------------------------------------------------------
    # Core transforms
    # ------------------------------------------------------------------

    def compute_returns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute log returns and forward returns from price data."""
        out = df.copy()

        if self.target_col in df.columns:
            price = df[self.target_col]

            # Historical returns
            out["log_return_1"] = np.log(price / price.shift(1))
            out["log_return_5"] = np.log(price / price.shift(5))
            out["log_return_10"] = np.log(price / price.shift(10))

            # Forward returns (TARGET)
            out["fwd_return"] = np.log(
                price.shift(-self.target_horizon) / price
            )

            # Simple returns for portfolio weights
            out["simple_return_1"] = price.pct_change(1)

        return out

    def compute_technical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute momentum, volatility, and mean-reversion indicators."""
        out = df.copy()

        if self.target_col not in df.columns:
            return out

        price = df[self.target_col]

        for w in self.lookback_windows:
            # Momentum: current price vs moving average
            sma = price.rolling(w).mean()
            out[f"momentum_{w}"] = (price - sma) / sma

            # Realized volatility
            log_ret = np.log(price / price.shift(1))
            out[f"realized_vol_{w}"] = log_ret.rolling(w).std() * np.sqrt(252)

            # Rolling Sharpe (annualized)
            roll_mean = log_ret.rolling(w).mean() * 252
            roll_std = log_ret.rolling(w).std() * np.sqrt(252)
            out[f"rolling_sharpe_{w}"] = roll_mean / roll_std.replace(0, np.nan)

            # Mean reversion: z-score of price
            out[f"zscore_{w}"] = (price - sma) / price.rolling(w).std()

            # Rolling skewness and kurtosis
            out[f"skew_{w}"] = log_ret.rolling(w).skew()
            out[f"kurt_{w}"] = log_ret.rolling(w).kurt()

            # Max drawdown over window
            rolling_max = price.rolling(w).max()
            out[f"drawdown_{w}"] = (price - rolling_max) / rolling_max

        # RSI (14-period default)
        delta = price.diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        out["rsi_14"] = 100 - (100 / (1 + rs))

        # MACD
        ema12 = price.ewm(span=12).mean()
        ema26 = price.ewm(span=26).mean()
        out["macd"] = ema12 - ema26
        out["macd_signal"] = out["macd"].ewm(span=9).mean()
        out["macd_hist"] = out["macd"] - out["macd_signal"]

        # Bollinger Band width
        sma20 = price.rolling(20).mean()
        std20 = price.rolling(20).std()
        out["bb_width"] = (2 * std20) / sma20
        out["bb_position"] = (price - (sma20 - 2 * std20)) / (4 * std20)

        # Volume-price features (if volume exists)
        vol_col = "price_ohlcv__volume"
        if vol_col in df.columns:
            volume = df[vol_col]
            out["volume_sma_ratio"] = volume / volume.rolling(20).mean()
            out["vwap_deviation"] = (
                price - (price * volume).rolling(20).sum() / volume.rolling(20).sum()
            ) / price

        return out

    def compute_cross_asset_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute features from macro and alternative data relationships."""
        out = df.copy()

        # BTC vs macro correlations (if macro data exists)
        if self.target_col in df.columns:
            log_ret = np.log(df[self.target_col] / df[self.target_col].shift(1))

            macro_cols = [c for c in df.columns if c.startswith("macro__")]
            for col in macro_cols:
                if df[col].notna().sum() > 20:
                    macro_ret = df[col].pct_change()
                    out[f"corr_20_{col}"] = log_ret.rolling(20).corr(macro_ret)

        # Sentiment divergence features
        if "sentiment__fear_greed_index" in df.columns:
            fgi = df["sentiment__fear_greed_index"]
            out["fgi_momentum"] = fgi - fgi.rolling(10).mean()
            out["fgi_extreme_fear"] = (fgi < 25).astype(int)
            out["fgi_extreme_greed"] = (fgi > 75).astype(int)

        # Order book imbalance signal
        if "orderbook__imbalance_ratio" in df.columns:
            imb = df["orderbook__imbalance_ratio"]
            out["ob_buy_pressure"] = (imb > 1.5).astype(int)
            out["ob_sell_pressure"] = (imb < 0.7).astype(int)

        # Derivatives signals
        if "derivatives__funding_rate" in df.columns:
            fr = df["derivatives__funding_rate"]
            out["funding_extreme_long"] = (fr > 0.01).astype(int)
            out["funding_extreme_short"] = (fr < -0.01).astype(int)

        # Exchange flow signal
        if "exchange_metrics__net_flow_24h" in df.columns:
            nf = df["exchange_metrics__net_flow_24h"]
            out["exchange_outflow_signal"] = (nf < -1000).astype(int)
            out["exchange_inflow_signal"] = (nf > 1000).astype(int)

        return out

    def compute_lag_features(self, df: pd.DataFrame, max_lag: int = 5) -> pd.DataFrame:
        """Add lagged versions of key features."""
        out = df.copy()

        key_features = [
            "log_return_1",
            "rsi_14",
            "macd_hist",
            "bb_position",
        ]
        # Also add any sentiment/derivatives columns
        key_features += [c for c in df.columns if "fear_greed" in c or "funding_rate" in c]

        for col in key_features:
            if col in df.columns:
                for lag in range(1, max_lag + 1):
                    out[f"{col}_lag{lag}"] = df[col].shift(lag)

        return out

    # ------------------------------------------------------------------
    # Preprocessing
    # ------------------------------------------------------------------

    def handle_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values pragmatically."""
        out = df.copy()

        # Drop columns that are more than 50% missing
        threshold = 0.5
        missing_frac = out.isna().mean()
        drop_cols = missing_frac[missing_frac > threshold].index.tolist()
        if drop_cols:
            logger.info(f"Dropping {len(drop_cols)} columns with >{threshold*100}% missing.")
            out = out.drop(columns=drop_cols)

        # Forward-fill then back-fill remaining NaNs
        out = out.ffill().bfill()

        # Drop any remaining rows with NaN
        if self.drop_na:
            before = len(out)
            out = out.dropna()
            if before - len(out) > 0:
                logger.info(f"Dropped {before - len(out)} rows with remaining NaNs.")

        return out

    def normalize(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Normalize features using StandardScaler or RobustScaler."""
        if fit:
            if self.scaler_type == "robust":
                self.scaler = RobustScaler()
            else:
                self.scaler = StandardScaler()
            scaled = self.scaler.fit_transform(df)
        else:
            if self.scaler is None:
                raise ValueError("Scaler not fitted. Call with fit=True first.")
            scaled = self.scaler.transform(df)

        return pd.DataFrame(scaled, index=df.index, columns=df.columns)

    # ------------------------------------------------------------------
    # Main API
    # ------------------------------------------------------------------

    def fit_transform(
        self, df: pd.DataFrame, normalize: bool = True
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Full pipeline: raw data -> (X features, y target).

        Args:
            df: Raw merged DataFrame from CryptoDataLoader
            normalize: Whether to normalize features

        Returns:
            X: Feature matrix (normalized)
            y: Forward return target series
        """
        logger.info(f"Starting feature engineering on {df.shape} DataFrame...")

        # Step 1: Compute all features
        df = self.compute_returns(df)
        df = self.compute_technical_features(df)
        df = self.compute_cross_asset_features(df)
        df = self.compute_lag_features(df)

        # Step 2: Handle missing data
        df = self.handle_missing(df)

        if df.empty:
            raise ValueError("DataFrame is empty after feature engineering. Need more data.")

        # Step 3: Separate target from features
        if "fwd_return" not in df.columns:
            raise ValueError(
                f"Target column 'fwd_return' not found. "
                f"Make sure '{self.target_col}' exists in the data."
            )

        y = df["fwd_return"]

        # Remove target and raw price columns from features
        drop_cols = [
            "fwd_return",
            "simple_return_1",
            self.target_col,
        ]
        # Also drop other raw price columns
        drop_cols += [c for c in df.columns if c.startswith("price_ohlcv__") and "return" not in c.lower()]
        drop_cols = [c for c in drop_cols if c in df.columns]

        X = df.drop(columns=drop_cols)

        # Step 4: Normalize
        if normalize:
            X = self.normalize(X, fit=True)

        # Remove any infinities
        X = X.replace([np.inf, -np.inf], np.nan).dropna()
        y = y.loc[X.index]

        self.feature_names = X.columns.tolist()
        logger.info(f"Feature engineering complete: X={X.shape}, y={y.shape}")

        return X, y

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform new data using the fitted scaler (for inference)."""
        df = self.compute_returns(df)
        df = self.compute_technical_features(df)
        df = self.compute_cross_asset_features(df)
        df = self.compute_lag_features(df)
        df = self.handle_missing(df)

        # Keep only columns that were in the training set
        available = [c for c in self.feature_names if c in df.columns]
        X = df[available]
        X = self.normalize(X, fit=False)
        return X


if __name__ == "__main__":
    from data_loader import CryptoDataLoader

    loader = CryptoDataLoader()
    df = loader.load_all()
    print(f"Loaded data: {df.shape}")

    fe = FeatureEngineer(target_horizon=1)
    X, y = fe.fit_transform(df, normalize=True)
    print(f"Features: {X.shape}")
    print(f"Target: {y.shape}")
    print(f"\nTop features:\n{X.columns[:20].tolist()}")
