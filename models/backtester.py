"""
Walk-Forward Backtesting Framework for Portfolio Optimization.

Simulates the full portfolio optimization pipeline over historical data
using walk-forward (expanding or rolling window) methodology.

Features:
    - Walk-forward rebalancing with configurable frequency
    - Transaction cost modeling
    - Performance metrics (Sharpe, Sortino, Max Drawdown, Calmar, etc.)
    - Comparison of multiple strategies side by side
    - Equity curve and drawdown visualization

Usage:
    from models.backtester import Backtester

    bt = Backtester(rebalance_freq=5, transaction_cost=0.001)
    results = bt.run(returns, optimizer, cov_estimator)
    bt.summary()
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, List, Callable, Any
import logging
import warnings

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


class BacktestResult:
    """Container for backtest results with performance analytics."""

    def __init__(
        self,
        portfolio_returns: pd.Series,
        weights_history: pd.DataFrame,
        strategy_name: str = "Strategy",
    ):
        self.returns = portfolio_returns
        self.weights = weights_history
        self.name = strategy_name
        self.metrics = self._compute_metrics()

    def _compute_metrics(self) -> Dict[str, float]:
        """Compute comprehensive performance metrics."""
        r = self.returns.dropna()
        if len(r) == 0:
            return {}

        # Basic stats
        ann_return = r.mean() * 252
        ann_vol = r.std() * np.sqrt(252)

        # Sharpe (assuming 4% risk-free)
        rf_daily = 0.04 / 252
        sharpe = (r.mean() - rf_daily) / r.std() * np.sqrt(252) if r.std() > 0 else 0

        # Sortino (downside deviation)
        downside = r[r < 0]
        downside_std = downside.std() * np.sqrt(252) if len(downside) > 0 else 1e-10
        sortino = (ann_return - 0.04) / downside_std

        # Max drawdown
        cum_returns = (1 + r).cumprod()
        rolling_max = cum_returns.cummax()
        drawdown = (cum_returns - rolling_max) / rolling_max
        max_dd = drawdown.min()

        # Calmar ratio
        calmar = ann_return / abs(max_dd) if max_dd != 0 else 0

        # Win rate
        win_rate = (r > 0).mean()

        # Profit factor
        gross_profit = r[r > 0].sum()
        gross_loss = abs(r[r < 0].sum())
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.inf

        # Tail metrics
        var_95 = np.percentile(r, 5)
        cvar_95 = r[r <= var_95].mean() if len(r[r <= var_95]) > 0 else var_95

        # Turnover
        if len(self.weights) > 1:
            turnover = self.weights.diff().abs().sum(axis=1).mean()
        else:
            turnover = 0

        return {
            "annualized_return": ann_return,
            "annualized_volatility": ann_vol,
            "sharpe_ratio": sharpe,
            "sortino_ratio": sortino,
            "max_drawdown": max_dd,
            "calmar_ratio": calmar,
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "var_95": var_95,
            "cvar_95": cvar_95,
            "avg_daily_turnover": turnover,
            "total_return": (1 + r).prod() - 1,
            "num_periods": len(r),
        }

    def summary(self) -> str:
        """Pretty-print performance summary."""
        lines = [f"\n{'='*50}", f"  {self.name} - Performance Summary", f"{'='*50}"]
        for key, val in self.metrics.items():
            if "return" in key or "drawdown" in key or "rate" in key or "var" in key or "cvar" in key:
                lines.append(f"  {key:30s}: {val:>10.2%}")
            else:
                lines.append(f"  {key:30s}: {val:>10.4f}")
        lines.append(f"{'='*50}\n")
        return "\n".join(lines)

    def equity_curve(self) -> pd.Series:
        """Cumulative equity curve (starting at 1.0)."""
        return (1 + self.returns).cumprod()

    def drawdown_series(self) -> pd.Series:
        """Running drawdown series."""
        ec = self.equity_curve()
        return (ec - ec.cummax()) / ec.cummax()


class Backtester:
    """
    Walk-forward backtesting engine for portfolio strategies.

    Args:
        lookback: Minimum lookback window for estimation (in periods)
        rebalance_freq: Rebalance every N periods
        transaction_cost: One-way transaction cost (e.g., 0.001 = 10bps)
        expanding: If True, use expanding window; if False, use rolling
    """

    def __init__(
        self,
        lookback: int = 60,
        rebalance_freq: int = 5,
        transaction_cost: float = 0.001,
        expanding: bool = True,
    ):
        self.lookback = lookback
        self.rebalance_freq = rebalance_freq
        self.transaction_cost = transaction_cost
        self.expanding = expanding

    def run(
        self,
        returns: pd.DataFrame,
        optimizer: Any,
        cov_estimator: Any = None,
        expected_returns_fn: Optional[Callable] = None,
        strategy_name: str = "Strategy",
    ) -> BacktestResult:
        """
        Run a walk-forward backtest.

        Args:
            returns: DataFrame of asset returns (each column = one asset)
            optimizer: Portfolio optimizer with .optimize(cov_matrix) or
                       .optimize(expected_returns, cov_matrix)
            cov_estimator: Covariance estimator with .estimate(returns)
                           If None, uses sample covariance
            expected_returns_fn: Function that takes returns DataFrame and
                                 returns expected returns Series.
                                 If None, uses historical mean.
            strategy_name: Name for labeling results

        Returns:
            BacktestResult with returns, weights, and metrics
        """
        n_periods = len(returns)
        assets = returns.columns
        n_assets = len(assets)

        portfolio_returns = []
        weights_history = []
        dates = []
        current_weights = pd.Series(1.0 / n_assets, index=assets)

        for t in range(self.lookback, n_periods):
            date = returns.index[t]

            # Rebalance check
            periods_since_start = t - self.lookback
            if periods_since_start % self.rebalance_freq == 0:
                # Get estimation window
                if self.expanding:
                    window = returns.iloc[:t]
                else:
                    window = returns.iloc[max(0, t - self.lookback):t]

                try:
                    # Estimate covariance
                    if cov_estimator:
                        cov = cov_estimator.estimate(window)
                    else:
                        cov = window.cov() * 252

                    # Estimate expected returns
                    if expected_returns_fn:
                        exp_ret = expected_returns_fn(window)
                    else:
                        exp_ret = window.mean() * 252

                    # Optimize
                    try:
                        new_weights = optimizer.optimize(exp_ret, cov)
                    except TypeError:
                        # Some optimizers only need covariance
                        new_weights = optimizer.optimize(cov)

                    # Transaction costs
                    turnover = (new_weights - current_weights).abs().sum()
                    tc = turnover * self.transaction_cost

                    current_weights = new_weights

                except Exception as e:
                    logger.warning(f"Optimization failed at {date}: {e}. Keeping weights.")
                    tc = 0
            else:
                tc = 0

            # Compute portfolio return
            period_return = (current_weights * returns.iloc[t]).sum() - tc

            portfolio_returns.append(period_return)
            weights_history.append(current_weights.copy())
            dates.append(date)

            # Drift weights based on returns
            asset_returns = returns.iloc[t]
            current_weights = current_weights * (1 + asset_returns)
            current_weights = current_weights / current_weights.sum()

        port_ret = pd.Series(portfolio_returns, index=dates, name=strategy_name)
        weights_df = pd.DataFrame(weights_history, index=dates)

        result = BacktestResult(port_ret, weights_df, strategy_name)
        print(result.summary())
        return result

    def compare(
        self,
        returns: pd.DataFrame,
        strategies: List[Dict],
    ) -> pd.DataFrame:
        """
        Compare multiple strategies side by side.

        Args:
            returns: Asset returns DataFrame
            strategies: List of dicts with keys:
                - "name": Strategy name
                - "optimizer": Optimizer instance
                - "cov_estimator": Optional covariance estimator
                - "expected_returns_fn": Optional return estimator

        Returns:
            DataFrame comparing metrics across strategies
        """
        results = []

        for strat in strategies:
            result = self.run(
                returns=returns,
                optimizer=strat["optimizer"],
                cov_estimator=strat.get("cov_estimator"),
                expected_returns_fn=strat.get("expected_returns_fn"),
                strategy_name=strat["name"],
            )
            results.append(result)

        # Build comparison table
        comparison = pd.DataFrame(
            {r.name: r.metrics for r in results}
        ).T

        print("\n" + "=" * 70)
        print("  STRATEGY COMPARISON")
        print("=" * 70)
        print(comparison.to_string())
        print("=" * 70)

        return comparison

    def run_equal_weight_benchmark(
        self, returns: pd.DataFrame
    ) -> BacktestResult:
        """Run a 1/N equal-weight benchmark for comparison."""
        n = returns.shape[1]
        weights = pd.Series(1.0 / n, index=returns.columns)

        port_ret = returns.mean(axis=1)
        weights_df = pd.DataFrame(
            [weights] * len(returns), index=returns.index
        )

        result = BacktestResult(port_ret, weights_df, "Equal Weight (1/N)")
        print(result.summary())
        return result


if __name__ == "__main__":
    from portfolio_optimizer import (
        MeanVarianceOptimizer,
        RiskParityOptimizer,
        HierarchicalRiskParity,
    )
    from risk_models import ShrinkageCovariance

    # Synthetic multi-asset returns
    np.random.seed(42)
    n = 500
    assets = ["BTC", "ETH", "SOL", "AVAX"]
    cov_true = np.array([
        [0.04, 0.02, 0.01, 0.01],
        [0.02, 0.06, 0.02, 0.01],
        [0.01, 0.02, 0.09, 0.02],
        [0.01, 0.01, 0.02, 0.05],
    ]) / 252

    returns = pd.DataFrame(
        np.random.multivariate_normal([0.0003] * 4, cov_true, n),
        columns=assets,
        index=pd.date_range("2024-01-01", periods=n, freq="D"),
    )

    bt = Backtester(lookback=60, rebalance_freq=10, transaction_cost=0.001)

    # Benchmark
    bt.run_equal_weight_benchmark(returns)

    # Compare strategies
    bt.compare(
        returns,
        strategies=[
            {"name": "Max Sharpe", "optimizer": MeanVarianceOptimizer()},
            {"name": "Risk Parity", "optimizer": RiskParityOptimizer()},
            {"name": "HRP", "optimizer": HierarchicalRiskParity()},
        ],
    )
