"""
Backtesting engine for pairs trading strategies.

Implements walk-forward backtesting with transaction costs,
slippage, and comprehensive performance metrics.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


class BacktestResult:
    """Container for backtest results."""

    def __init__(self, name: str):
        """Initialize result container."""
        self.name = name
        self.trades = []
        self.equity_curve = pd.Series()
        self.returns = pd.Series()
        self.monthly_returns = pd.DataFrame()
        self.drawdown = pd.Series()

    def calculate_metrics(self) -> Dict:
        """Calculate performance metrics."""
        if len(self.returns) == 0:
            return {}

        returns = self.returns.dropna()
        if len(returns) == 0:
            return {}

        # Basic metrics
        total_return = (np.exp(np.sum(np.log(1 + returns))) - 1) if len(returns) > 0 else 0
        annual_return = (1 + total_return) ** (252 / len(returns)) - 1

        # Risk metrics
        daily_std = returns.std()
        annual_std = daily_std * np.sqrt(252)
        sharpe_ratio = annual_return / (annual_std + 1e-10)

        # Sortino ratio
        negative_returns = returns[returns < 0]
        downside_std = negative_returns.std() * np.sqrt(252)
        sortino_ratio = annual_return / (downside_std + 1e-10)

        # Drawdown metrics
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown_series = (cumulative - running_max) / running_max
        max_drawdown = drawdown_series.min()

        # Max drawdown duration
        dd_duration = 0
        current_dd = 0
        max_dd_duration = 0
        for dd in drawdown_series:
            if dd < 0:
                current_dd += 1
                max_dd_duration = max(max_dd_duration, current_dd)
            else:
                current_dd = 0
        dd_duration = max_dd_duration

        # Win rate
        positive_returns = (returns > 0).sum()
        win_rate = positive_returns / len(returns)

        # Profit factor
        total_gains = returns[returns > 0].sum()
        total_losses = -returns[returns < 0].sum()
        profit_factor = total_gains / (total_losses + 1e-10)

        # Calmar ratio
        calmar_ratio = annual_return / (abs(max_drawdown) + 1e-10)

        # Information ratio (vs buy-and-hold)
        if len(returns) > 1:
            excess_returns = returns - np.mean(returns)
            info_ratio = np.mean(excess_returns) / (np.std(excess_returns) + 1e-10)
        else:
            info_ratio = 0

        # Skewness and Kurtosis
        skewness = stats.skew(returns)
        kurtosis = stats.kurtosis(returns)

        return {
            "total_return": total_return,
            "annual_return": annual_return,
            "annual_std": annual_std,
            "sharpe_ratio": sharpe_ratio,
            "sortino_ratio": sortino_ratio,
            "max_drawdown": max_drawdown,
            "max_drawdown_duration_days": dd_duration,
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "calmar_ratio": calmar_ratio,
            "information_ratio": info_ratio,
            "skewness": skewness,
            "kurtosis": kurtosis,
            "n_trades": len(self.trades),
        }

    def get_monthly_returns_heatmap(self) -> pd.DataFrame:
        """Create monthly returns heatmap."""
        if len(self.returns) == 0:
            return pd.DataFrame()

        returns = self.returns.dropna()
        returns.index = pd.to_datetime(returns.index)

        # Calculate monthly returns
        monthly = (1 + returns).resample('M').prod() - 1

        # Create pivot table (year x month)
        monthly_dates = monthly.index
        years = monthly_dates.year.unique()
        months = range(1, 13)

        heatmap = pd.DataFrame(np.nan, index=years, columns=months)

        for date, ret in monthly.items():
            heatmap.loc[date.year, date.month] = ret

        return heatmap


class PairsBacktester:
    """Backtester for pairs trading strategies."""

    def __init__(
        self,
        transaction_cost: float = 0.001,
        slippage: float = 0.0005,
        min_position_size: float = 0.001,
    ):
        """
        Initialize backtester.

        Args:
            transaction_cost: Transaction cost per side (default 0.1%)
            slippage: Slippage model
            min_position_size: Minimum position size
        """
        self.transaction_cost = transaction_cost
        self.slippage = slippage
        self.min_position_size = min_position_size

    def backtest_pair(
        self,
        prices_1: pd.Series,
        prices_2: pd.Series,
        signals: pd.DataFrame,
        hedge_ratio: np.ndarray,
        initial_capital: float = 10000.0,
        stop_loss_pct: float = 0.05,
    ) -> BacktestResult:
        """
        Backtest a single pairs trading strategy.

        Args:
            prices_1: Price series for symbol 1
            prices_2: Price series for symbol 2
            signals: DataFrame with trading signals
            hedge_ratio: Dynamic hedge ratio (Kalman estimates)
            initial_capital: Initial capital
            stop_loss_pct: Stop-loss percentage

        Returns:
            BacktestResult object
        """
        result = BacktestResult(name="pairs_trade")

        # Align data
        common_idx = prices_1.index.intersection(prices_2.index).intersection(signals.index)
        prices_1 = prices_1[common_idx]
        prices_2 = prices_2[common_idx]
        signals = signals.loc[common_idx]

        n_periods = len(common_idx)
        capital = initial_capital
        equity_values = [capital]
        pnl_values = [0]

        current_position = None
        open_positions = []

        for i in range(1, n_periods):
            date = common_idx[i]
            p1_today = prices_1.iloc[i]
            p2_today = prices_2.iloc[i]

            # Close existing positions and calculate P&L
            for position in open_positions[:]:
                pnl = self._calculate_pnl(
                    position["type"],
                    position["units_1"],
                    position["units_2"],
                    position["entry_price_1"],
                    position["entry_price_2"],
                    p1_today,
                    p2_today,
                )

                # Check stop-loss
                if pnl < -stop_loss_pct * capital:
                    # Close position
                    capital += pnl
                    capital -= abs(position["units_1"]) * p1_today * self.transaction_cost
                    capital -= abs(position["units_2"]) * p2_today * self.transaction_cost

                    result.trades.append({
                        "entry_date": position["entry_date"],
                        "exit_date": date,
                        "pnl": pnl,
                        "reason": "stop_loss",
                    })

                    open_positions.remove(position)

            # Check entry signals
            if "entry_long" in signals.columns and signals["entry_long"].iloc[i]:
                p1_entry = p1_today * (1 + self.slippage)
                p2_entry = p2_today * (1 + self.slippage)

                hr = hedge_ratio[i] if i < len(hedge_ratio) else 1.0
                units_1 = capital * 0.01 / p1_entry  # 1% of capital
                units_2 = units_1 * hr

                # Transaction costs
                capital -= units_1 * p1_entry * self.transaction_cost
                capital -= units_2 * p2_entry * self.transaction_cost

                open_positions.append({
                    "type": "long",
                    "entry_date": date,
                    "entry_price_1": p1_entry,
                    "entry_price_2": p2_entry,
                    "units_1": units_1,
                    "units_2": units_2,
                })

            elif "entry_short" in signals.columns and signals["entry_short"].iloc[i]:
                p1_entry = p1_today * (1 - self.slippage)
                p2_entry = p2_today * (1 - self.slippage)

                hr = hedge_ratio[i] if i < len(hedge_ratio) else 1.0
                units_1 = capital * 0.01 / p1_entry
                units_2 = units_1 * hr

                capital -= units_1 * p1_entry * self.transaction_cost
                capital -= units_2 * p2_entry * self.transaction_cost

                open_positions.append({
                    "type": "short",
                    "entry_date": date,
                    "entry_price_1": p1_entry,
                    "entry_price_2": p2_entry,
                    "units_1": units_1,
                    "units_2": units_2,
                })

            # Check exit signals
            if "z_score" in signals.columns:
                z_score = signals["z_score"].iloc[i]

                if np.abs(z_score) < 0.0:  # Close when approaching zero
                    for position in open_positions[:]:
                        pnl = self._calculate_pnl(
                            position["type"],
                            position["units_1"],
                            position["units_2"],
                            position["entry_price_1"],
                            position["entry_price_2"],
                            p1_today,
                            p2_today,
                        )

                        capital += pnl
                        capital -= abs(position["units_1"]) * p1_today * self.transaction_cost
                        capital -= abs(position["units_2"]) * p2_today * self.transaction_cost

                        result.trades.append({
                            "entry_date": position["entry_date"],
                            "exit_date": date,
                            "pnl": pnl,
                            "reason": "mean_reversion",
                        })

                        open_positions.remove(position)

            equity_values.append(capital)
            pnl_values.append(capital - initial_capital)

        # Close all remaining positions
        for position in open_positions:
            pnl = self._calculate_pnl(
                position["type"],
                position["units_1"],
                position["units_2"],
                position["entry_price_1"],
                position["entry_price_2"],
                prices_1.iloc[-1],
                prices_2.iloc[-1],
            )
            capital += pnl

        # Create equity curve
        result.equity_curve = pd.Series(equity_values, index=common_idx)
        result.returns = result.equity_curve.pct_change()

        return result

    def _calculate_pnl(
        self,
        position_type: str,
        units_1: float,
        units_2: float,
        entry_price_1: float,
        entry_price_2: float,
        exit_price_1: float,
        exit_price_2: float,
    ) -> float:
        """Calculate P&L for a position."""
        if position_type == "long":
            pnl1 = units_1 * (exit_price_1 - entry_price_1)
            pnl2 = -units_2 * (exit_price_2 - entry_price_2)
        else:  # short
            pnl1 = -units_1 * (exit_price_1 - entry_price_1)
            pnl2 = units_2 * (exit_price_2 - entry_price_2)

        return pnl1 + pnl2

    def walk_forward_test(
        self,
        prices_1: pd.Series,
        prices_2: pd.Series,
        signals: pd.DataFrame,
        hedge_ratio: np.ndarray,
        train_period: int = 252,
        test_period: int = 63,
        step_size: int = 63,
    ) -> List[BacktestResult]:
        """
        Perform walk-forward backtesting.

        Args:
            prices_1: Price series for symbol 1
            prices_2: Price series for symbol 2
            signals: DataFrame with trading signals
            hedge_ratio: Dynamic hedge ratio
            train_period: Training period in days
            test_period: Testing period in days
            step_size: Step size in days

        Returns:
            List of BacktestResult objects
        """
        results = []
        common_idx = prices_1.index.intersection(prices_2.index).intersection(signals.index)

        for start_idx in range(0, len(common_idx) - train_period - test_period, step_size):
            test_start_idx = start_idx + train_period
            test_end_idx = test_start_idx + test_period

            if test_end_idx > len(common_idx):
                break

            test_idx = common_idx[test_start_idx:test_end_idx]

            if len(test_idx) < test_period:
                continue

            # Backtest on test period
            result = self.backtest_pair(
                prices_1[test_idx],
                prices_2[test_idx],
                signals.loc[test_idx],
                hedge_ratio[test_start_idx:test_end_idx],
            )

            results.append(result)

        return results


class PerformanceReporter:
    """Generate performance reports."""

    @staticmethod
    def create_report(results: Dict[str, BacktestResult]) -> pd.DataFrame:
        """
        Create summary report for multiple strategies.

        Args:
            results: Dictionary mapping strategy names to results

        Returns:
            DataFrame with metrics
        """
        report_data = []

        for name, result in results.items():
            metrics = result.calculate_metrics()
            metrics["strategy"] = name
            report_data.append(metrics)

        return pd.DataFrame(report_data)

    @staticmethod
    def plot_results(result: BacktestResult, save_path: Optional[str] = None) -> None:
        """
        Plot backtest results.

        Args:
            result: BacktestResult object
            save_path: Optional path to save figure
        """
        try:
            import matplotlib.pyplot as plt
            import matplotlib.dates as mdates

            fig, axes = plt.subplots(3, 1, figsize=(14, 10))

            # Equity curve
            axes[0].plot(result.equity_curve.index, result.equity_curve.values, linewidth=2)
            axes[0].set_title("Equity Curve")
            axes[0].set_ylabel("Capital ($)")
            axes[0].grid(True, alpha=0.3)

            # Returns distribution
            returns = result.returns.dropna()
            axes[1].hist(returns, bins=50, alpha=0.7)
            axes[1].set_title("Return Distribution")
            axes[1].set_xlabel("Daily Return")
            axes[1].set_ylabel("Frequency")
            axes[1].grid(True, alpha=0.3)

            # Drawdown
            cumulative = (1 + returns).cumprod()
            running_max = cumulative.expanding().max()
            drawdown = (cumulative - running_max) / running_max
            axes[2].fill_between(drawdown.index, drawdown.values, 0, alpha=0.5)
            axes[2].set_title("Underwater Plot (Drawdown)")
            axes[2].set_ylabel("Drawdown")
            axes[2].grid(True, alpha=0.3)

            plt.tight_layout()

            if save_path:
                plt.savefig(save_path, dpi=150, bbox_inches="tight")
                logger.info(f"Saved performance chart to {save_path}")

            plt.show()

        except ImportError:
            logger.warning("matplotlib not available for plotting")
