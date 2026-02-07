"""
End-to-End Pipeline for Crypto Portfolio Optimization.

Orchestrates the full workflow:
    1. Load data from SQLite
    2. Engineer features
    3. Train return prediction models
    4. Estimate covariance / risk
    5. Optimize portfolio weights
    6. Backtest and evaluate

Usage:
    python -m models.pipeline --db crypto_data/crypto_data.db --method max_sharpe

    # Or in Python:
    from models.pipeline import CryptoPortfolioPipeline

    pipeline = CryptoPortfolioPipeline(db_path="crypto_data/crypto_data.db")
    results = pipeline.run()
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Dict
import logging
import warnings

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Local imports
from models.data_loader import CryptoDataLoader
from models.feature_engineer import FeatureEngineer
from models.return_predictor import (
    RandomForestPredictor,
    XGBoostPredictor,
    EnsemblePredictor,
)
from models.risk_models import (
    ShrinkageCovariance,
    EWMACovariance,
    GARCHVolatility,
    estimate_covariance,
)
from models.portfolio_optimizer import (
    MeanVarianceOptimizer,
    RiskParityOptimizer,
    HierarchicalRiskParity,
    BlackLittermanOptimizer,
    MinimumVarianceOptimizer,
)
from models.backtester import Backtester, BacktestResult


class CryptoPortfolioPipeline:
    """
    End-to-end portfolio optimization pipeline.

    This is the main entry point. Once you've collected enough data
    with the crypto data collector, run this pipeline to:
        1. Load the data
        2. Build features
        3. Predict returns
        4. Estimate risk
        5. Optimize your portfolio
        6. Backtest the strategy

    Args:
        db_path: Path to the SQLite database
        assets: List of asset columns to treat as separate assets.
                If None, single-asset mode with price_ohlcv data.
        target_horizon: Forward return prediction horizon (periods)
        lookback: Backtesting lookback window
        rebalance_freq: Rebalance every N periods
        transaction_cost: One-way transaction cost
    """

    def __init__(
        self,
        db_path: str = "crypto_data/crypto_data.db",
        assets: Optional[list] = None,
        target_horizon: int = 1,
        lookback: int = 60,
        rebalance_freq: int = 5,
        transaction_cost: float = 0.001,
    ):
        self.db_path = db_path
        self.assets = assets
        self.target_horizon = target_horizon
        self.lookback = lookback
        self.rebalance_freq = rebalance_freq
        self.transaction_cost = transaction_cost

        # Pipeline components
        self.loader = None
        self.feature_engineer = None
        self.predictor = None
        self.cov_estimator = None
        self.optimizer = None
        self.backtester = None

        # Results
        self.raw_data = None
        self.features = None
        self.target = None
        self.backtest_result = None

    def run(
        self,
        predictor_type: str = "xgboost",
        cov_method: str = "shrinkage",
        opt_method: str = "max_sharpe",
        run_backtest: bool = True,
        verbose: bool = True,
    ) -> Dict:
        """
        Execute the full pipeline.

        Args:
            predictor_type: "rf", "xgboost", or "ensemble"
            cov_method: "shrinkage", "ewma", "historical"
            opt_method: "max_sharpe", "min_variance", "risk_parity", "hrp"
            run_backtest: Whether to run backtesting
            verbose: Print progress

        Returns:
            Dict with weights, predictions, metrics, and backtest results
        """
        results = {}

        # ---- Step 1: Load Data ----
        if verbose:
            logger.info("Step 1/6: Loading data...")

        self.loader = CryptoDataLoader(self.db_path)
        self.raw_data = self.loader.load_all()

        if self.raw_data.empty:
            raise ValueError(
                "No data loaded. Run the collector first to populate the database.\n"
                "  python collectors/expanded/run_collector_expanded.py --mode continuous --seconds 30"
            )

        if verbose:
            logger.info(f"  Loaded {self.raw_data.shape[0]} rows, {self.raw_data.shape[1]} columns")

        # ---- Step 2: Feature Engineering ----
        if verbose:
            logger.info("Step 2/6: Engineering features...")

        self.feature_engineer = FeatureEngineer(
            target_horizon=self.target_horizon,
            target_col="price_ohlcv__close",
        )

        try:
            self.features, self.target = self.feature_engineer.fit_transform(
                self.raw_data, normalize=True
            )
        except ValueError as e:
            logger.error(f"Feature engineering failed: {e}")
            logger.info(
                "TIP: You likely need more data. Run the collector for at least "
                "a few hours with --seconds 30 to get enough rows."
            )
            return {"error": str(e)}

        if verbose:
            logger.info(f"  Features: {self.features.shape}, Target: {self.target.shape}")

        results["n_features"] = self.features.shape[1]
        results["n_samples"] = self.features.shape[0]

        # ---- Step 3: Train Return Predictor ----
        if verbose:
            logger.info(f"Step 3/6: Training {predictor_type} return predictor...")

        split = int(len(self.features) * 0.8)
        X_train = self.features.iloc[:split]
        y_train = self.target.iloc[:split]
        X_test = self.features.iloc[split:]
        y_test = self.target.iloc[split:]

        predictors = {
            "rf": RandomForestPredictor,
            "xgboost": XGBoostPredictor,
            "ensemble": EnsemblePredictor,
        }

        if predictor_type not in predictors:
            raise ValueError(f"Unknown predictor: {predictor_type}")

        self.predictor = predictors[predictor_type]()
        self.predictor.fit(X_train, y_train)

        # Evaluate
        metrics = self.predictor.evaluate(X_test, y_test)
        results["prediction_metrics"] = metrics

        if verbose:
            logger.info(f"  R2: {metrics['r2']:.4f}, IC: {metrics['ic']:.4f}, "
                        f"Dir. Accuracy: {metrics['directional_accuracy']:.2%}")

        # Feature importance (if available)
        if hasattr(self.predictor, "feature_importance"):
            fi = self.predictor.feature_importance()
            results["top_features"] = fi.head(10).to_dict()
            if verbose:
                logger.info(f"  Top 5 features: {fi.head(5).index.tolist()}")

        # ---- Step 4: Estimate Risk ----
        if verbose:
            logger.info(f"Step 4/6: Estimating risk ({cov_method})...")

        # For single-asset mode, create a pseudo multi-asset framework
        # using different momentum/volatility regimes
        price_col = "price_ohlcv__close"
        if price_col in self.raw_data.columns:
            price = self.raw_data[price_col].dropna()
            returns_1d = np.log(price / price.shift(1)).dropna()

            # Create synthetic "asset views" from different signal regimes
            # This allows portfolio optimization even with single-asset data
            returns_multi = pd.DataFrame({
                "momentum": returns_1d * (returns_1d.rolling(10).mean() > 0).astype(float),
                "mean_revert": returns_1d * (returns_1d.rolling(20).mean() < returns_1d.rolling(5).mean()).astype(float),
                "low_vol": returns_1d * (returns_1d.rolling(20).std() < returns_1d.rolling(20).std().median()).astype(float),
                "cash": pd.Series(0.04 / 252, index=returns_1d.index),  # Risk-free proxy
            }).dropna()

            self.cov_estimator = ShrinkageCovariance() if cov_method == "shrinkage" else EWMACovariance()
            cov_matrix = self.cov_estimator.estimate(returns_multi)
            results["covariance_matrix"] = cov_matrix.to_dict()

            # Expected returns from the predictor
            predictions = self.predictor.predict(X_test)
            avg_pred_return = np.nanmean(predictions) * 252

            expected_returns = pd.Series({
                "momentum": avg_pred_return * 1.2,
                "mean_revert": avg_pred_return * 0.8,
                "low_vol": avg_pred_return * 0.6,
                "cash": 0.04,
            })
        else:
            logger.warning("No price data found. Using dummy data for demonstration.")
            returns_multi = pd.DataFrame()
            expected_returns = pd.Series()
            cov_matrix = pd.DataFrame()

        # ---- Step 5: Optimize Portfolio ----
        if verbose:
            logger.info(f"Step 5/6: Optimizing portfolio ({opt_method})...")

        optimizers = {
            "max_sharpe": MeanVarianceOptimizer(objective="max_sharpe"),
            "min_variance": MinimumVarianceOptimizer(),
            "risk_parity": RiskParityOptimizer(),
            "hrp": HierarchicalRiskParity(),
        }

        if opt_method not in optimizers:
            raise ValueError(f"Unknown optimizer: {opt_method}")

        self.optimizer = optimizers[opt_method]

        if not cov_matrix.empty:
            try:
                if opt_method in ("max_sharpe",):
                    weights = self.optimizer.optimize(expected_returns, cov_matrix)
                else:
                    weights = self.optimizer.optimize(cov_matrix)

                results["optimal_weights"] = weights.to_dict()

                if verbose:
                    logger.info(f"  Weights: {dict(weights.round(4))}")
            except Exception as e:
                logger.warning(f"Optimization failed: {e}")
                results["optimal_weights"] = {}

        # ---- Step 6: Backtest ----
        if run_backtest and not returns_multi.empty:
            if verbose:
                logger.info("Step 6/6: Running backtest...")

            self.backtester = Backtester(
                lookback=self.lookback,
                rebalance_freq=self.rebalance_freq,
                transaction_cost=self.transaction_cost,
            )

            try:
                self.backtest_result = self.backtester.run(
                    returns_multi,
                    self.optimizer,
                    self.cov_estimator,
                    strategy_name=f"{opt_method}_{predictor_type}",
                )
                results["backtest_metrics"] = self.backtest_result.metrics

                # Also run equal-weight benchmark
                benchmark = self.backtester.run_equal_weight_benchmark(returns_multi)
                results["benchmark_metrics"] = benchmark.metrics
            except Exception as e:
                logger.warning(f"Backtest failed: {e}")

        if verbose:
            logger.info("Pipeline complete!")

        return results


# ======================================================================
# CLI
# ======================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Crypto Portfolio Optimization Pipeline"
    )
    parser.add_argument(
        "--db", default="crypto_data/crypto_data.db",
        help="Path to SQLite database",
    )
    parser.add_argument(
        "--predictor", default="rf",
        choices=["rf", "xgboost", "ensemble"],
        help="Return prediction model",
    )
    parser.add_argument(
        "--cov", default="shrinkage",
        choices=["shrinkage", "ewma", "historical"],
        help="Covariance estimation method",
    )
    parser.add_argument(
        "--method", default="max_sharpe",
        choices=["max_sharpe", "min_variance", "risk_parity", "hrp"],
        help="Portfolio optimization method",
    )
    parser.add_argument(
        "--lookback", type=int, default=60,
        help="Backtesting lookback window",
    )
    parser.add_argument(
        "--rebalance", type=int, default=5,
        help="Rebalance frequency (periods)",
    )
    parser.add_argument(
        "--cost", type=float, default=0.001,
        help="Transaction cost (one-way, e.g., 0.001 = 10bps)",
    )
    parser.add_argument(
        "--no-backtest", action="store_true",
        help="Skip backtesting",
    )

    args = parser.parse_args()

    pipeline = CryptoPortfolioPipeline(
        db_path=args.db,
        lookback=args.lookback,
        rebalance_freq=args.rebalance,
        transaction_cost=args.cost,
    )

    results = pipeline.run(
        predictor_type=args.predictor,
        cov_method=args.cov,
        opt_method=args.method,
        run_backtest=not args.no_backtest,
    )

    print("\n" + "=" * 60)
    print("  PIPELINE RESULTS")
    print("=" * 60)
    for key, val in results.items():
        if isinstance(val, dict):
            print(f"\n{key}:")
            for k, v in val.items():
                if isinstance(v, float):
                    print(f"  {k}: {v:.6f}")
                else:
                    print(f"  {k}: {v}")
        else:
            print(f"{key}: {val}")


if __name__ == "__main__":
    main()
