"""
Main orchestrator for Kalman Filter pairs trading system.

Coordinates all components: data collection, cointegration analysis,
Kalman filtering, feature engineering, strategy implementation, and backtesting.
"""

import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# Import custom modules
from backtester import BacktestResult, PerformanceReporter, PairsBacktester
from cointegration_analysis import CointegrationAnalyzer
from data_collector import DataCollector
from feature_engineering import FeatureEngineer
from kalman_filter import ExponentialWeightedOLS, KalmanFilter, RollingOLS
from pairs_trading_strategy import MultiPairStrategy

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class PairsTradingPipeline:
    """End-to-end pairs trading pipeline."""

    def __init__(self, data_dir: str = "data", n_top_pairs: int = 5):
        """
        Initialize pipeline.

        Args:
            data_dir: Directory for data storage
            n_top_pairs: Number of top pairs to trade
        """
        self.data_dir = data_dir
        self.n_top_pairs = n_top_pairs

        self.stock_data = {}
        self.macro_data = None
        self.pair_ranks = None
        self.kalman_results = {}
        self.backtest_results = {}

    def step_1_collect_data(self, force_reload: bool = False) -> None:
        """Step 1: Collect or load data."""
        logger.info("\n" + "=" * 80)
        logger.info("STEP 1: DATA COLLECTION/LOADING")
        logger.info("=" * 80)

        collector = DataCollector(data_dir=self.data_dir)

        # Check if data already exists
        existing_data = collector.load_data(prefix="stock_")
        if existing_data and not force_reload:
            logger.info(f"✓ Using cached data: {len(existing_data)} stocks")
            self.stock_data = existing_data
        else:
            logger.error("No stock data found! Run create_sample_data.py first or use data_collector.py")
            return

        # Load macro data if available
        macro_path = os.path.join(self.data_dir, "macro_data.csv")
        if os.path.exists(macro_path):
            self.macro_data = pd.read_csv(macro_path, index_col=0, parse_dates=True)
            logger.info(f"✓ Loaded macro data with {len(self.macro_data)} rows")
        else:
            logger.warning("No macro data found, proceeding without it")

    def step_2_cointegration_analysis(self) -> None:
        """Step 2: Analyze cointegration relationships."""
        logger.info("\n" + "=" * 80)
        logger.info("STEP 2: COINTEGRATION ANALYSIS")
        logger.info("=" * 80)

        if not self.stock_data:
            logger.error("No stock data available. Run step 1 first.")
            return

        # Extract closing prices
        prices_data = {}
        for symbol, df in self.stock_data.items():
            if "close" in df.columns:
                prices_data[symbol] = df["close"]
            elif "adj close" in df.columns:
                prices_data[symbol] = df["adj close"]

        if not prices_data:
            logger.error("No price data found")
            return

        logger.info(f"Testing cointegration for {len(prices_data)} symbols...")

        # Run cointegration analysis
        analyzer = CointegrationAnalyzer(min_obs=252)
        pair_ranks = analyzer.scan_pairs(prices_data, min_obs=252)

        if len(pair_ranks) == 0:
            logger.error("No cointegrated pairs found!")
            return

        self.pair_ranks = pair_ranks
        logger.info(f"\nFound {len(pair_ranks)} cointegrated pairs")
        logger.info("\nTop 20 pairs:")
        print(
            pair_ranks[["rank", "symbol1", "symbol2", "eg_pvalue", "half_life", "hurst_exponent"]]
            .head(20)
        )

        # Save rankings
        pair_ranks.to_csv(os.path.join(self.data_dir, "pair_rankings.csv"), index=False)
        logger.info(f"Saved pair rankings to {self.data_dir}/pair_rankings.csv")

    def step_3_select_pairs(self) -> list:
        """Step 3: Select top pairs for trading."""
        logger.info("\n" + "=" * 80)
        logger.info("STEP 3: SELECTING TOP PAIRS")
        logger.info("=" * 80)

        if self.pair_ranks is None or len(self.pair_ranks) == 0:
            logger.error("No pair rankings available. Run step 2 first.")
            return []

        # Select top pairs by p-value
        top_pairs = self.pair_ranks.head(self.n_top_pairs)

        selected = []
        for _, row in top_pairs.iterrows():
            pair = (row["symbol1"], row["symbol2"])
            selected.append(pair)
            logger.info(
                f"Selected: {pair[0]}/{pair[1]} (p-value: {row['eg_pvalue']:.4f}, "
                f"half-life: {row['half_life']:.1f})"
            )

        return selected

    def step_4_kalman_filtering(self, selected_pairs: list) -> None:
        """Step 4: Apply Kalman filter to estimate dynamic hedge ratios."""
        logger.info("\n" + "=" * 80)
        logger.info("STEP 4: KALMAN FILTER ESTIMATION")
        logger.info("=" * 80)

        if not selected_pairs:
            logger.error("No pairs selected")
            return

        for sym1, sym2 in selected_pairs:
            logger.info(f"\nProcessing {sym1}/{sym2}...")

            # Get data
            if sym1 not in self.stock_data or sym2 not in self.stock_data:
                logger.warning(f"Missing data for {sym1} or {sym2}")
                continue

            df1 = self.stock_data[sym1]
            df2 = self.stock_data[sym2]

            # Get prices (handle different column names)
            if "close" in df1.columns:
                prices1 = df1["close"]
            else:
                prices1 = df1.iloc[:, 0]

            if "close" in df2.columns:
                prices2 = df2["close"]
            else:
                prices2 = df2.iloc[:, 0]

            # Align data
            common_idx = prices1.index.intersection(prices2.index)
            prices1 = prices1[common_idx].values
            prices2 = prices2[common_idx].values

            if len(prices1) < 100:
                logger.warning(f"Insufficient data for {sym1}/{sym2}")
                continue

            # Initialize Kalman filter with OLS estimate
            X = np.column_stack([np.ones(len(prices2)), prices2])
            try:
                coef = np.linalg.lstsq(X, prices1, rcond=None)[0]
                initial_beta = coef[1]
                residuals = prices1 - (coef[0] + coef[1] * prices2)
                meas_noise = np.var(residuals)
            except np.linalg.LinAlgError:
                initial_beta = 1.0
                meas_noise = 1.0

            logger.info(f"Initial OLS beta: {initial_beta:.4f}")

            # Apply Kalman filter
            kf = KalmanFilter(
                initial_state=np.array([initial_beta]),
                process_noise=1e-4,
                measurement_noise=meas_noise,
                state_dim=1,
            )

            # Create spread with initial beta
            spread = prices1 - initial_beta * prices2

            # Run filter
            result = kf.filter_sequence_online(spread)

            # Also apply smoother
            smoother_result = kf.rts_smoother(spread)

            # Store results
            pair_name = f"{sym1}_{sym2}"
            self.kalman_results[pair_name] = {
                "states": result["states"],
                "covariances": result["covariances"],
                "innovations": result["innovations"],
                "kalman_gains": result["kalman_gains"],
                "states_smoothed": smoother_result["states"],
                "prices1": prices1,
                "prices2": prices2,
                "common_idx": common_idx,
                "initial_beta": initial_beta,
            }

            logger.info(f"✓ Kalman filter complete for {pair_name}")

    def step_5_feature_engineering(self) -> None:
        """Step 5: Engineer features for each pair."""
        logger.info("\n" + "=" * 80)
        logger.info("STEP 5: FEATURE ENGINEERING")
        logger.info("=" * 80)

        engineer = FeatureEngineer()

        for pair_name, kf_result in self.kalman_results.items():
            logger.info(f"\nEngineering features for {pair_name}...")

            prices1 = kf_result["prices1"]
            prices2 = kf_result["prices2"]
            common_idx = kf_result["common_idx"]
            initial_beta = kf_result["initial_beta"]

            # Create spread
            spread = prices1 - initial_beta * prices2
            spread_series = pd.Series(spread, index=common_idx)

            # Engineer all features
            features = engineer.engineer_all_features(
                spread_series,
                kf_result,
                market_proxy=None,
                vix_data=None,
            )

            kf_result["features"] = features
            logger.info(f"✓ Engineered {features.shape[1]} features for {pair_name}")

    def step_6_trading_strategy(self, selected_pairs: list) -> None:
        """Step 6: Define trading strategy signals."""
        logger.info("\n" + "=" * 80)
        logger.info("STEP 6: TRADING STRATEGY DEFINITION")
        logger.info("=" * 80)

        strategy = MultiPairStrategy(
            pairs=selected_pairs,
            entry_threshold=2.0,
            exit_threshold=0.0,
            stop_loss_z_score=3.5,
            position_sizing="fixed",
        )

        # Generate signals for each pair
        z_scores = {}
        for pair_name, kf_result in self.kalman_results.items():
            features = kf_result.get("features")
            if features is None:
                continue

            if "z_score_20" in features.columns:
                z_scores[pair_name] = features["z_score_20"]

        if not z_scores:
            logger.error("No z-scores generated")
            return

        # Generate all signals
        all_signals = strategy.generate_all_signals(z_scores, self.kalman_results)

        # Store signals
        for pair_name, signals in all_signals.items():
            if pair_name in self.kalman_results:
                self.kalman_results[pair_name]["signals"] = signals

        logger.info(f"Generated signals for {len(all_signals)} pairs")

    def step_7_backtesting(self) -> None:
        """Step 7: Backtest strategies."""
        logger.info("\n" + "=" * 80)
        logger.info("STEP 7: BACKTESTING")
        logger.info("=" * 80)

        backtester = PairsBacktester(transaction_cost=0.001, slippage=0.0005)

        for pair_name, kf_result in self.kalman_results.items():
            logger.info(f"\nBacktesting {pair_name}...")

            if "signals" not in kf_result:
                logger.warning(f"No signals for {pair_name}")
                continue

            prices1 = pd.Series(kf_result["prices1"], index=kf_result["common_idx"])
            prices2 = pd.Series(kf_result["prices2"], index=kf_result["common_idx"])
            signals = kf_result["signals"]
            hedge_ratio = kf_result["states"][:, 0]

            # Run backtest
            result = backtester.backtest_pair(
                prices1,
                prices2,
                signals,
                hedge_ratio,
                initial_capital=10000.0,
                stop_loss_pct=0.05,
            )

            self.backtest_results[pair_name] = result

            # Print metrics
            metrics = result.calculate_metrics()
            logger.info(f"\nMetrics for {pair_name}:")
            for key, value in metrics.items():
                if isinstance(value, float):
                    logger.info(f"  {key}: {value:.4f}")
                else:
                    logger.info(f"  {key}: {value}")

    def step_8_performance_report(self) -> None:
        """Step 8: Generate performance report."""
        logger.info("\n" + "=" * 80)
        logger.info("STEP 8: PERFORMANCE REPORT")
        logger.info("=" * 80)

        if not self.backtest_results:
            logger.error("No backtest results available")
            return

        reporter = PerformanceReporter()
        report_df = reporter.create_report(self.backtest_results)

        logger.info("\nFinal Performance Summary:")
        print(report_df)

        # Save report
        report_df.to_csv(os.path.join(self.data_dir, "backtest_summary.csv"), index=False)
        logger.info(f"\nSaved backtest summary to {self.data_dir}/backtest_summary.csv")

        # Print top metrics
        logger.info("\n" + "=" * 80)
        logger.info("SUMMARY BY METRIC")
        logger.info("=" * 80)

        metrics_to_show = ["sharpe_ratio", "annual_return", "max_drawdown", "win_rate"]
        for metric in metrics_to_show:
            if metric in report_df.columns:
                best_idx = report_df[metric].idxmax()
                best_strategy = report_df.loc[best_idx, "strategy"]
                best_value = report_df.loc[best_idx, metric]
                logger.info(f"{metric.upper():25s}: {best_strategy:20s} = {best_value:10.4f}")

    def run_full_pipeline(self) -> None:
        """Execute the complete pipeline."""
        logger.info("\n" + "=" * 80)
        logger.info("KALMAN FILTER PAIRS TRADING SYSTEM")
        logger.info("=" * 80)
        logger.info(f"Start time: {datetime.now()}")

        try:
            # Step 1: Data collection
            self.step_1_collect_data()

            if not self.stock_data:
                logger.error("Failed to load stock data")
                return

            # Step 2: Cointegration analysis
            self.step_2_cointegration_analysis()

            if self.pair_ranks is None or len(self.pair_ranks) == 0:
                logger.error("Failed to identify cointegrated pairs")
                return

            # Step 3: Select pairs
            selected_pairs = self.step_3_select_pairs()

            if not selected_pairs:
                logger.error("Failed to select pairs")
                return

            # Step 4: Kalman filtering
            self.step_4_kalman_filtering(selected_pairs)

            if not self.kalman_results:
                logger.error("Failed to run Kalman filtering")
                return

            # Step 5: Feature engineering
            self.step_5_feature_engineering()

            # Step 6: Trading strategy
            self.step_6_trading_strategy(selected_pairs)

            # Step 7: Backtesting
            self.step_7_backtesting()

            # Step 8: Performance report
            self.step_8_performance_report()

            logger.info("\n" + "=" * 80)
            logger.info("PIPELINE COMPLETE")
            logger.info(f"End time: {datetime.now()}")
            logger.info("=" * 80)

        except Exception as e:
            logger.error(f"Pipeline failed with error: {str(e)}", exc_info=True)


def main() -> None:
    """Main entry point."""

    # Ensure we're in the right directory
    script_dir = Path(__file__).parent
    os.chdir(script_dir)

    # Run pipeline
    pipeline = PairsTradingPipeline(data_dir="data", n_top_pairs=5)
    pipeline.run_full_pipeline()


if __name__ == "__main__":
    main()
