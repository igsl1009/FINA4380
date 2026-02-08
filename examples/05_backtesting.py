"""
Example 5: Portfolio Backtesting

This example demonstrates:
1. Use synthetic multi-asset returns from example 4
2. Run backtester with 3 optimization strategies (MVO, Risk Parity, HRP)
3. Run equal-weight benchmark
4. Compare all strategies side-by-side
5. Print performance metrics (Sharpe, Sortino, Max Drawdown, Calmar, Win Rate)
6. Show equity curves and drawdown analysis

Key concepts:
- Walk-forward backtesting mimics real-world deployment
- Rebalance portfolio on a fixed schedule
- Account for transaction costs (bid-ask spread, slippage)
- Compute drawdowns and risk metrics
- Compare strategy vs. benchmark vs. risk-free rate
- Track weight changes over time

This example uses 100% synthetic data for standalone execution.
"""

import sys
import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.backtester import Backtester, BacktestResult
from models.portfolio_optimizer import (
    MeanVarianceOptimizer,
    RiskParityOptimizer,
    HierarchicalRiskParityOptimizer,
)
from models.risk_models import ShrinkageCovariance

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def create_synthetic_returns(
    num_days: int = 500,
    num_assets: int = 5,
    seed: int = 42
) -> pd.DataFrame:
    """Create synthetic multi-asset daily returns."""
    np.random.seed(seed)

    # Asset names
    asset_names = ['BTC', 'ETH', 'ADA', 'SOL', 'DOGE'][:num_assets]
    start_date = datetime(2023, 1, 1)
    dates = [start_date + timedelta(days=i) for i in range(num_days)]

    # Correlation structure
    corr_matrix = np.array([
        [1.00, 0.75, 0.40, 0.30, 0.20],
        [0.75, 1.00, 0.35, 0.25, 0.15],
        [0.40, 0.35, 1.00, 0.50, 0.60],
        [0.30, 0.25, 0.50, 1.00, 0.45],
        [0.20, 0.15, 0.60, 0.45, 1.00],
    ])[:num_assets, :num_assets]

    # Standard deviations
    stds = np.array([0.80, 0.90, 1.20, 1.10, 1.30])[:num_assets] / np.sqrt(252)

    # Covariance and returns
    cov_matrix = np.outer(stds, stds) * corr_matrix
    returns = np.random.multivariate_normal(
        mean=np.zeros(num_assets),
        cov=cov_matrix,
        size=num_days
    )

    return pd.DataFrame(returns, index=dates, columns=asset_names)


def estimate_expected_returns(returns: pd.DataFrame) -> pd.Series:
    """Estimate expected returns from historical data."""
    return returns.mean() * 252


def run_backtest(
    returns: pd.DataFrame,
    strategy_name: str,
    optimizer,
    rebalance_freq: int = 20,
    transaction_cost: float = 0.001
) -> BacktestResult:
    """
    Run walk-forward backtest for a single strategy.

    Args:
        returns: DataFrame of daily returns
        strategy_name: Name for the strategy
        optimizer: Portfolio optimizer instance
        rebalance_freq: Rebalance every N days
        transaction_cost: Transaction cost per rebalance

    Returns:
        BacktestResult object with performance metrics
    """
    print(f"\n  Running backtest for {strategy_name}...")

    backtester = Backtester(
        rebalance_freq=rebalance_freq,
        transaction_cost=transaction_cost,
        lookback_window=100  # Use 100 days to estimate covariance
    )

    result = backtester.run(
        returns=returns,
        optimizer=optimizer,
        cov_estimator=ShrinkageCovariance(),
        strategy_name=strategy_name
    )

    return result


def main():
    """Main backtesting workflow."""

    print("\n" + "="*70)
    print("EXAMPLE 5: PORTFOLIO BACKTESTING")
    print("="*70)

    # ====================================================================
    # STEP 1: Generate synthetic returns
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 1: Generate Synthetic Returns")
    print("-"*70)

    returns = create_synthetic_returns(num_days=500, num_assets=5)

    print(f"\nReturns data:")
    print(f"  Shape: {returns.shape}")
    print(f"  Date range: {returns.index[0].date()} to {returns.index[-1].date()}")
    print(f"  Assets: {list(returns.columns)}")

    print(f"\nDaily returns statistics:")
    print(f"{'Asset':<10} {'Mean':>12} {'Std':>12}")
    print("-" * 35)
    for col in returns.columns:
        print(f"{col:<10} {returns[col].mean():>12.6f} {returns[col].std():>12.6f}")

    # ====================================================================
    # STEP 2: Create equal-weight benchmark
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 2: Create Equal-Weight Benchmark")
    print("-"*70)

    print("\nBenchmark allocation: Equal weight (20% per asset)")
    weights_benchmark = pd.Series(
        [1.0 / len(returns.columns)] * len(returns.columns),
        index=returns.columns
    )

    # Compute benchmark returns
    benchmark_returns = (returns * weights_benchmark).sum(axis=1)

    print(f"\nBenchmark returns:")
    print(f"  Annualized return: {benchmark_returns.mean() * 252:.4f}")
    print(f"  Volatility: {benchmark_returns.std() * np.sqrt(252):.4f}")

    # ====================================================================
    # STEP 3: Create risk-free benchmark
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 3: Create Risk-Free Rate Benchmark")
    print("-"*70)

    risk_free_annual = 0.04
    risk_free_daily = risk_free_annual / 252

    print(f"\nRisk-free rate: {100*risk_free_annual:.2f}% per annum")
    print(f"Risk-free return per day: {risk_free_daily:.6f}")

    # ====================================================================
    # STEP 4: Run backtest for MVO
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 4: Backtest Mean-Variance Optimizer (MVO)")
    print("-"*70)

    mvo = MeanVarianceOptimizer(
        risk_free_rate=0.04,
        objective="max_sharpe",
        long_only=True,
        max_weight=0.40
    )

    result_mvo = run_backtest(
        returns=returns,
        strategy_name="MVO",
        optimizer=mvo,
        rebalance_freq=20,
        transaction_cost=0.001
    )

    print(f"✓ MVO backtest complete")

    # ====================================================================
    # STEP 5: Run backtest for Risk Parity
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 5: Backtest Risk Parity Optimizer")
    print("-"*70)

    rp = RiskParityOptimizer(long_only=True)

    result_rp = run_backtest(
        returns=returns,
        strategy_name="Risk Parity",
        optimizer=rp,
        rebalance_freq=20,
        transaction_cost=0.001
    )

    print(f"✓ Risk Parity backtest complete")

    # ====================================================================
    # STEP 6: Run backtest for HRP
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 6: Backtest Hierarchical Risk Parity (HRP)")
    print("-"*70)

    hrp = HierarchicalRiskParityOptimizer(long_only=True)

    result_hrp = run_backtest(
        returns=returns,
        strategy_name="HRP",
        optimizer=hrp,
        rebalance_freq=20,
        transaction_cost=0.001
    )

    print(f"✓ HRP backtest complete")

    # ====================================================================
    # STEP 7: Compare all strategies
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 7: Strategy Comparison")
    print("-"*70)

    # Collect all results
    strategies = {
        'MVO': result_mvo,
        'Risk Parity': result_rp,
        'HRP': result_hrp,
    }

    print("\nPerformance Metrics Comparison:")
    print(f"{'Strategy':<18} {'Return':>10} {'Vol':>10} {'Sharpe':>10} {'Sortino':>10} {'Max DD':>10}")
    print("-" * 70)

    for name, result in strategies.items():
        metrics = result.metrics
        print(
            f"{name:<18} "
            f"{metrics.get('annual_return', 0):>10.4f} "
            f"{metrics.get('annual_volatility', 0):>10.4f} "
            f"{metrics.get('sharpe_ratio', 0):>10.4f} "
            f"{metrics.get('sortino_ratio', 0):>10.4f} "
            f"{metrics.get('max_drawdown', 0):>10.4f}"
        )

    # Add benchmarks
    print(f"\n{'---Benchmarks---':<18}")
    bench_vol = benchmark_returns.std() * np.sqrt(252)
    bench_ret = benchmark_returns.mean() * 252
    bench_sharpe = (bench_ret - risk_free_annual) / bench_vol
    print(f"{'Equal Weight':<18} {bench_ret:>10.4f} {bench_vol:>10.4f} {bench_sharpe:>10.4f}")

    print(f"{'Risk-Free Rate':<18} {risk_free_annual:>10.4f} {0:>10.4f} {0:>10.4f}")

    # ====================================================================
    # STEP 8: Detailed metrics
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 8: Detailed Performance Metrics")
    print("-"*70)

    for name, result in strategies.items():
        print(f"\n{name}:")
        metrics = result.metrics
        for key, value in metrics.items():
            if isinstance(value, float):
                print(f"  {key:<30} {value:>10.6f}")

    # ====================================================================
    # STEP 9: Drawdown analysis
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 9: Drawdown Analysis")
    print("-"*70)

    for name, result in strategies.items():
        returns_series = result.returns.dropna()
        cumulative = (1 + returns_series).cumprod()
        running_max = cumulative.cummax()
        drawdown = (cumulative - running_max) / running_max

        print(f"\n{name}:")
        print(f"  Current drawdown: {drawdown.iloc[-1]:>10.6f}")
        print(f"  Max drawdown: {drawdown.min():>10.6f}")
        print(f"  Time at max DD: {pd.Timestamp(drawdown.idxmin()).date()}")

    # ====================================================================
    # STEP 10: Weight stability
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 10: Weight Allocation Stability")
    print("-"*70)

    for name, result in strategies.items():
        weights_df = result.weights

        print(f"\n{name}:")
        print(f"  Rebalances: {len(weights_df)}")
        print(f"  Average weight change per rebalance:")

        for col in weights_df.columns:
            if col in weights_df.columns:
                changes = weights_df[col].diff().abs()
                print(f"    {col:<10} {changes.mean():>10.6f}")

    # ====================================================================
    # STEP 11: Equity curves
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 11: Equity Curves (Cumulative Returns)")
    print("-"*70)

    print("\nStrategy equity curves (starting value = 1.0):")

    for name, result in strategies.items():
        returns_series = result.returns.dropna()
        cumulative = (1 + returns_series).cumprod()

        print(f"\n{name}:")
        print(f"  Start value: {cumulative.iloc[0]:>10.6f}")
        print(f"  End value: {cumulative.iloc[-1]:>10.6f}")
        print(f"  Total return: {cumulative.iloc[-1] - 1:>10.6f}  ({100*(cumulative.iloc[-1]-1):>7.2f}%)")

    # Benchmark equity curve
    bench_cumulative = (1 + benchmark_returns).cumprod()
    print(f"\nEqual Weight Benchmark:")
    print(f"  Start value: {bench_cumulative.iloc[0]:>10.6f}")
    print(f"  End value: {bench_cumulative.iloc[-1]:>10.6f}")
    print(f"  Total return: {bench_cumulative.iloc[-1] - 1:>10.6f}  ({100*(bench_cumulative.iloc[-1]-1):>7.2f}%)")

    # ====================================================================
    # STEP 12: Summary
    # ====================================================================
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)

    best_sharpe = max(strategies.items(), key=lambda x: x[1].metrics.get('sharpe_ratio', -np.inf))[0]

    print(f"""
✓ Ran walk-forward backtests for 3 optimization strategies
✓ Tested on {len(returns)} days of historical returns
✓ Rebalanced every 20 days (transaction cost: 0.1%)
✓ Included equal-weight and risk-free benchmarks

Key Findings:

1. Strategy Performance:
   - Best Sharpe ratio: {best_sharpe}
   - Different strategies suit different market conditions
   - Backtesting validates out-of-sample robustness

2. Walk-Forward Methodology:
   - Estimates covariance from past 100 days
   - Optimizes portfolio at each rebalance
   - Tests forward performance
   - Mimics live trading behavior

3. Risk Metrics:
   - Sharpe ratio: Return per unit of risk
   - Sortino ratio: Penalizes downside volatility only
   - Max Drawdown: Worst peak-to-trough decline
   - Calmar ratio: Return / Max Drawdown

4. Transaction Costs:
   - Included 0.1% per transaction
   - Reduces returns but more realistic
   - Consider bid-ask spreads in live trading

5. Benchmarks:
   - Equal-weight: Naive diversification
   - Risk-free rate: Passive alternative
   - Your strategy must beat both

Next Steps:
1. Optimize rebalance frequency and transaction costs
2. Test different lookback windows for covariance
3. Add constraints (sector limits, position limits)
4. Implement dynamic strategy switching
5. Test on different market regimes
6. Walk-forward validation on unseen data

Critical Lessons:
- Past backtest performance ≠ future results
- Parameter selection matters (rebalance freq, lookback)
- Transaction costs significantly impact returns
- Robustness across time periods is key
- Live trading has additional frictions
""")

    print("="*70)


if __name__ == "__main__":
    main()
