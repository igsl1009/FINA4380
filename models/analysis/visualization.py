"""
Comprehensive visualization module for crypto portfolio optimization ML pipeline.

This module provides a PortfolioVisualizer class with methods to visualize:
- Backtest results (equity curves, drawdowns, weights)
- Efficient frontier and portfolio allocations
- Feature importance and IC analysis
- Rolling metrics and performance analysis
- Model comparison and cross-validation results
- Integrated dashboard for comprehensive overview
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Polygon
import seaborn as sns
from typing import List, Dict, Optional, Union, Tuple
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')

# Use Agg backend for file-based plotting
plt.switch_backend('Agg')

# Set style and palette
try:
    plt.style.use('seaborn-v0_8-whitegrid')
except:
    plt.style.use('seaborn-whitegrid')

PALETTE = sns.color_palette('husl', 10)
COLORS = sns.color_palette('Set2', 12)


class BacktestResult:
    """Simplified BacktestResult for demonstration and integration."""
    def __init__(self, returns: pd.Series, weights: pd.DataFrame, metrics: Dict):
        self.returns = returns
        self.weights = weights
        self.metrics = metrics
        self._equity_curve = None
        self._drawdown = None

    def equity_curve(self) -> pd.Series:
        """Compute cumulative equity curve from returns."""
        if self._equity_curve is None:
            self._equity_curve = (1 + self.returns).cumprod()
        return self._equity_curve

    def drawdown_series(self) -> pd.Series:
        """Compute drawdown series from equity curve."""
        if self._drawdown is None:
            equity = self.equity_curve()
            running_max = equity.expanding().max()
            self._drawdown = (equity - running_max) / running_max
        return self._drawdown


class PortfolioVisualizer:
    """Comprehensive portfolio visualization class for ML-driven portfolio optimization."""

    def __init__(self, dpi: int = 100, figsize: Tuple = (12, 6)):
        """
        Initialize PortfolioVisualizer.

        Parameters
        ----------
        dpi : int
            Resolution for saved figures
        figsize : tuple
            Default figure size
        """
        self.dpi = dpi
        self.figsize = figsize

    def _save_figure(self, fig: plt.Figure, save_path: Optional[str]) -> None:
        """Save figure to file if save_path is provided."""
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=self.dpi, bbox_inches='tight')

    def plot_equity_curves(
        self,
        results: List[BacktestResult],
        benchmark: Optional[pd.Series] = None,
        save_path: Optional[str] = None,
        log_scale: bool = False
    ) -> plt.Figure:
        """
        Plot equity curves for multiple strategies.

        Parameters
        ----------
        results : List[BacktestResult]
            List of backtest results
        benchmark : pd.Series, optional
            Benchmark equity curve (e.g., 1/N portfolio)
        save_path : str, optional
            Path to save figure
        log_scale : bool
            Whether to use log scale on y-axis

        Returns
        -------
        plt.Figure
            The matplotlib figure object
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        for i, result in enumerate(results):
            equity = result.equity_curve()
            ax.plot(equity.index, equity.values, label=f'Strategy {i+1}',
                   linewidth=2, color=PALETTE[i % len(PALETTE)])

        if benchmark is not None:
            ax.plot(benchmark.index, benchmark.values, label='Benchmark (1/N)',
                   linewidth=2, linestyle='--', color='black', alpha=0.7)

        ax.set_xlabel('Date', fontsize=11)
        ax.set_ylabel('Cumulative Return', fontsize=11)
        ax.set_title('Strategy Equity Curves', fontsize=13, fontweight='bold')
        ax.legend(loc='best', framealpha=0.95)
        ax.grid(True, alpha=0.3)
        if log_scale:
            ax.set_yscale('log')

        fig.tight_layout()
        self._save_figure(fig, save_path)
        return fig

    def plot_drawdowns(
        self,
        results: List[BacktestResult],
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot drawdown charts for strategies.

        Parameters
        ----------
        results : List[BacktestResult]
            List of backtest results
        save_path : str, optional
            Path to save figure

        Returns
        -------
        plt.Figure
            The matplotlib figure object
        """
        n_strategies = len(results)
        n_cols = min(2, n_strategies)
        n_rows = (n_strategies + 1) // 2

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(self.figsize[0], 5*n_rows))
        if n_strategies == 1:
            axes = [axes]
        else:
            axes = axes.flatten() if n_rows > 1 else axes

        for idx, result in enumerate(results):
            ax = axes[idx] if n_strategies > 1 else axes[0]
            drawdown = result.drawdown_series()

            ax.fill_between(drawdown.index, 0, drawdown.values,
                           alpha=0.4, color=PALETTE[idx % len(PALETTE)])
            ax.plot(drawdown.index, drawdown.values,
                   color=PALETTE[idx % len(PALETTE)], linewidth=1.5)

            # Mark max drawdown
            max_dd_idx = drawdown.idxmin()
            max_dd_val = drawdown.min()
            ax.scatter([max_dd_idx], [max_dd_val], color='red', s=100, zorder=5, marker='v')
            ax.text(max_dd_idx, max_dd_val, f'  Max DD: {max_dd_val:.2%}',
                   fontsize=9, va='top')

            ax.set_ylabel('Drawdown', fontsize=10)
            ax.set_title(f'Strategy {idx+1} Drawdown', fontsize=11, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))

        # Hide unused subplots
        for idx in range(n_strategies, len(axes)):
            axes[idx].set_visible(False)

        fig.tight_layout()
        self._save_figure(fig, save_path)
        return fig

    def plot_portfolio_weights(
        self,
        weights_history: pd.DataFrame,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot weight evolution over time as stacked area chart.

        Parameters
        ----------
        weights_history : pd.DataFrame
            Weight history with datetime index and assets as columns
        save_path : str, optional
            Path to save figure

        Returns
        -------
        plt.Figure
            The matplotlib figure object
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        colors = sns.color_palette('husl', len(weights_history.columns))
        ax.stackplot(weights_history.index,
                    *[weights_history[col].values for col in weights_history.columns],
                    labels=weights_history.columns,
                    colors=colors,
                    alpha=0.8)

        ax.set_xlabel('Date', fontsize=11)
        ax.set_ylabel('Portfolio Weight', fontsize=11)
        ax.set_title('Portfolio Weight Evolution', fontsize=13, fontweight='bold')
        ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=9)
        ax.set_ylim([0, 1])
        ax.grid(True, alpha=0.3, axis='y')

        fig.tight_layout()
        self._save_figure(fig, save_path)
        return fig

    def plot_efficient_frontier(
        self,
        expected_returns: pd.Series,
        cov_matrix: pd.DataFrame,
        optimal_weights: Optional[pd.Series] = None,
        n_portfolios: int = 5000,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot efficient frontier with random portfolios.

        Parameters
        ----------
        expected_returns : pd.Series
            Expected returns by asset
        cov_matrix : pd.DataFrame
            Covariance matrix
        optimal_weights : pd.Series, optional
            Optimal portfolio weights
        n_portfolios : int
            Number of random portfolios to generate
        save_path : str, optional
            Path to save figure

        Returns
        -------
        plt.Figure
            The matplotlib figure object
        """
        fig, ax = plt.subplots(figsize=(12, 7))

        n_assets = len(expected_returns)
        results = np.zeros((3, n_portfolios))
        np.random.seed(42)

        # Generate random portfolios
        for i in range(n_portfolios):
            weights = np.random.dirichlet(np.ones(n_assets))
            ret = np.sum(weights * expected_returns.values)
            vol = np.sqrt(np.dot(weights, np.dot(cov_matrix.values, weights)))
            sharpe = ret / vol if vol > 0 else 0
            results[0, i] = vol
            results[1, i] = ret
            results[2, i] = sharpe

        # Scatter of random portfolios colored by Sharpe ratio
        scatter = ax.scatter(results[0, :], results[1, :], c=results[2, :],
                           cmap='RdYlGn', s=50, alpha=0.6, edgecolors='black', linewidth=0.5)
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Sharpe Ratio', fontsize=10)

        # Individual assets
        ax.scatter(np.sqrt(np.diag(cov_matrix)), expected_returns.values,
                  s=200, marker='*', color='gold', edgecolors='black', linewidth=1.5,
                  label='Individual Assets', zorder=5)

        # Optimal portfolio
        if optimal_weights is not None:
            opt_ret = np.sum(optimal_weights.values * expected_returns.values)
            opt_vol = np.sqrt(np.dot(optimal_weights.values,
                                    np.dot(cov_matrix.values, optimal_weights.values)))
            ax.scatter([opt_vol], [opt_ret], s=400, marker='X', color='red',
                      edgecolors='black', linewidth=2, label='Optimal Portfolio', zorder=10)

        # Min variance portfolio
        inv_cov = np.linalg.inv(cov_matrix.values)
        min_var_weights = inv_cov @ np.ones(n_assets) / (np.ones(n_assets) @ inv_cov @ np.ones(n_assets))
        min_var_ret = np.sum(min_var_weights * expected_returns.values)
        min_var_vol = np.sqrt(np.dot(min_var_weights, np.dot(cov_matrix.values, min_var_weights)))
        ax.scatter([min_var_vol], [min_var_ret], s=300, marker='s', color='blue',
                  edgecolors='black', linewidth=1.5, label='Min Variance', zorder=5)

        ax.set_xlabel('Volatility', fontsize=11)
        ax.set_ylabel('Expected Return', fontsize=11)
        ax.set_title('Efficient Frontier', fontsize=13, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)

        fig.tight_layout()
        self._save_figure(fig, save_path)
        return fig

    def plot_correlation_heatmap(
        self,
        cov_or_corr_matrix: pd.DataFrame,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot correlation/covariance heatmap.

        Parameters
        ----------
        cov_or_corr_matrix : pd.DataFrame
            Covariance or correlation matrix
        save_path : str, optional
            Path to save figure

        Returns
        -------
        plt.Figure
            The matplotlib figure object
        """
        fig, ax = plt.subplots(figsize=(10, 8))

        sns.heatmap(cov_or_corr_matrix, annot=True, fmt='.2f',
                   cmap='coolwarm', center=0, square=True,
                   cbar_kws={'label': 'Correlation'}, ax=ax)

        ax.set_title('Correlation Matrix', fontsize=13, fontweight='bold')
        fig.tight_layout()
        self._save_figure(fig, save_path)
        return fig

    def plot_feature_importance(
        self,
        importance: pd.Series,
        top_n: int = 20,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot feature importance.

        Parameters
        ----------
        importance : pd.Series
            Feature importance scores
        top_n : int
            Number of top features to display
        save_path : str, optional
            Path to save figure

        Returns
        -------
        plt.Figure
            The matplotlib figure object
        """
        fig, ax = plt.subplots(figsize=(10, 8))

        top_features = importance.nlargest(top_n)
        colors_list = PALETTE[:len(top_features)] if len(top_features) <= len(PALETTE) else [PALETTE[i % len(PALETTE)] for i in range(len(top_features))]

        ax.barh(range(len(top_features)), top_features.values, color=colors_list, edgecolor='black', linewidth=0.7)
        ax.set_yticks(range(len(top_features)))
        ax.set_yticklabels(top_features.index, fontsize=9)
        ax.set_xlabel('Importance Score', fontsize=11)
        ax.set_title(f'Top {top_n} Feature Importance', fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
        ax.invert_yaxis()

        fig.tight_layout()
        self._save_figure(fig, save_path)
        return fig

    def plot_ic_analysis(
        self,
        ic_df: pd.DataFrame,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot IC (Information Coefficient) analysis.

        Parameters
        ----------
        ic_df : pd.DataFrame
            IC analysis results with columns: feature, IC, RIC, ICIR, RICIR, t_stat, p_value
        save_path : str, optional
            Path to save figure

        Returns
        -------
        plt.Figure
            The matplotlib figure object
        """
        fig, ax = plt.subplots(figsize=(12, 6))

        if 'ICIR' in ic_df.columns:
            plot_data = ic_df.sort_values('ICIR', ascending=True).tail(20)
            col = 'ICIR'
        else:
            plot_data = ic_df.sort_values('IC', ascending=True).tail(20)
            col = 'IC'

        colors_list = ['green' if x > 0 else 'red' for x in plot_data[col].values]
        ax.barh(range(len(plot_data)), plot_data[col].values, color=colors_list,
               alpha=0.7, edgecolor='black', linewidth=0.7)

        ax.axvline(x=0.3, color='green', linestyle='--', linewidth=1.5, alpha=0.7, label='Threshold (+0.3)')
        ax.axvline(x=-0.3, color='red', linestyle='--', linewidth=1.5, alpha=0.7, label='Threshold (-0.3)')

        ax.set_yticks(range(len(plot_data)))
        ax.set_yticklabels(plot_data.index, fontsize=9)
        ax.set_xlabel(col, fontsize=11)
        ax.set_title(f'IC Analysis - {col} by Feature', fontsize=13, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, axis='x')

        fig.tight_layout()
        self._save_figure(fig, save_path)
        return fig

    def plot_rolling_metrics(
        self,
        returns: pd.Series,
        window: int = 60,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot rolling Sharpe, volatility, and returns.

        Parameters
        ----------
        returns : pd.Series
            Daily returns
        window : int
            Rolling window in days
        save_path : str, optional
            Path to save figure

        Returns
        -------
        plt.Figure
            The matplotlib figure object
        """
        fig, axes = plt.subplots(3, 1, figsize=(self.figsize[0], 10))

        # Rolling Sharpe
        rolling_sharpe = returns.rolling(window).mean() / returns.rolling(window).std() * np.sqrt(252)
        axes[0].plot(rolling_sharpe.index, rolling_sharpe.values, color=PALETTE[0], linewidth=1.5)
        axes[0].fill_between(rolling_sharpe.index, rolling_sharpe.values, alpha=0.3, color=PALETTE[0])
        axes[0].axhline(y=0, color='black', linestyle='-', linewidth=0.8, alpha=0.5)
        axes[0].set_ylabel('Sharpe Ratio', fontsize=10)
        axes[0].set_title(f'Rolling Sharpe Ratio ({window}D)', fontsize=11, fontweight='bold')
        axes[0].grid(True, alpha=0.3)

        # Rolling Volatility
        rolling_vol = returns.rolling(window).std() * np.sqrt(252)
        axes[1].plot(rolling_vol.index, rolling_vol.values, color=PALETTE[1], linewidth=1.5)
        axes[1].fill_between(rolling_vol.index, rolling_vol.values, alpha=0.3, color=PALETTE[1])
        axes[1].set_ylabel('Annualized Volatility', fontsize=10)
        axes[1].set_title(f'Rolling Volatility ({window}D)', fontsize=11, fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))

        # Rolling Return
        rolling_ret = returns.rolling(window).sum()
        axes[2].plot(rolling_ret.index, rolling_ret.values, color=PALETTE[2], linewidth=1.5)
        axes[2].fill_between(rolling_ret.index, rolling_ret.values, alpha=0.3, color=PALETTE[2])
        axes[2].set_ylabel('Period Return', fontsize=10)
        axes[2].set_xlabel('Date', fontsize=10)
        axes[2].set_title(f'Rolling {window}D Return', fontsize=11, fontweight='bold')
        axes[2].grid(True, alpha=0.3)
        axes[2].yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))

        fig.tight_layout()
        self._save_figure(fig, save_path)
        return fig

    def plot_regime_performance(
        self,
        regime_results: Dict[str, Dict],
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot performance across market regimes.

        Parameters
        ----------
        regime_results : dict
            Regime results with structure: {regime: {metric: value}}
        save_path : str, optional
            Path to save figure

        Returns
        -------
        plt.Figure
            The matplotlib figure object
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        regimes = list(regime_results.keys())
        metrics = list(next(iter(regime_results.values())).keys())

        x = np.arange(len(regimes))
        width = 0.25

        for idx, metric in enumerate(metrics[:3]):  # Plot top 3 metrics
            values = [regime_results[regime].get(metric, 0) for regime in regimes]
            ax.bar(x + idx*width, values, width, label=metric,
                  color=PALETTE[idx % len(PALETTE)], edgecolor='black', linewidth=0.7)

        ax.set_xlabel('Market Regime', fontsize=11)
        ax.set_ylabel('Metric Value', fontsize=11)
        ax.set_title('Performance by Market Regime', fontsize=13, fontweight='bold')
        ax.set_xticks(x + width)
        ax.set_xticklabels(regimes)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')

        fig.tight_layout()
        self._save_figure(fig, save_path)
        return fig

    def plot_hyperparameter_sensitivity(
        self,
        results_df: pd.DataFrame,
        param_name: str,
        metric: str = 'sharpe',
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot metric sensitivity to hyperparameter.

        Parameters
        ----------
        results_df : pd.DataFrame
            Results dataframe with param_name and metric columns
        param_name : str
            Name of parameter column
        metric : str
            Name of metric column
        save_path : str, optional
            Path to save figure

        Returns
        -------
        plt.Figure
            The matplotlib figure object
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        grouped = results_df.groupby(param_name)[metric].agg(['mean', 'std'])

        ax.errorbar(grouped.index, grouped['mean'].values, yerr=grouped['std'].values,
                   fmt='o-', linewidth=2, markersize=8, capsize=5, color=PALETTE[0],
                   ecolor=PALETTE[0], alpha=0.7, label=metric)

        ax.fill_between(grouped.index,
                        grouped['mean'].values - grouped['std'].values,
                        grouped['mean'].values + grouped['std'].values,
                        alpha=0.2, color=PALETTE[0])

        ax.set_xlabel(param_name, fontsize=11)
        ax.set_ylabel(metric, fontsize=11)
        ax.set_title(f'Sensitivity: {metric} vs {param_name}', fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=10)

        fig.tight_layout()
        self._save_figure(fig, save_path)
        return fig

    def plot_model_comparison(
        self,
        comparison_df: pd.DataFrame,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot model comparison across metrics.

        Parameters
        ----------
        comparison_df : pd.DataFrame
            Comparison dataframe with models as index and metrics as columns
        save_path : str, optional
            Path to save figure

        Returns
        -------
        plt.Figure
            The matplotlib figure object
        """
        fig, ax = plt.subplots(figsize=(12, 6))

        x = np.arange(len(comparison_df))
        width = 0.2

        for idx, metric in enumerate(comparison_df.columns[:4]):  # Top 4 metrics
            values = comparison_df[metric].values
            ax.bar(x + idx*width, values, width, label=metric,
                  color=PALETTE[idx % len(PALETTE)], edgecolor='black', linewidth=0.7)

        ax.set_xlabel('Model', fontsize=11)
        ax.set_ylabel('Metric Value', fontsize=11)
        ax.set_title('Model Comparison', fontsize=13, fontweight='bold')
        ax.set_xticks(x + width * 1.5)
        ax.set_xticklabels(comparison_df.index, rotation=15, ha='right')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')

        fig.tight_layout()
        self._save_figure(fig, save_path)
        return fig

    def plot_cv_results(
        self,
        fold_metrics: List[Dict],
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot cross-validation results as box plots.

        Parameters
        ----------
        fold_metrics : list
            List of dicts with metrics for each fold
        save_path : str, optional
            Path to save figure

        Returns
        -------
        plt.Figure
            The matplotlib figure object
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        # Convert to dataframe
        metrics_df = pd.DataFrame(fold_metrics)

        positions = np.arange(len(metrics_df.columns))
        box_data = [metrics_df[col].values for col in metrics_df.columns]

        bp = ax.boxplot(box_data, positions=positions, labels=metrics_df.columns,
                       patch_artist=True, widths=0.6)

        for patch, color in zip(bp['boxes'], PALETTE):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax.set_ylabel('Metric Value', fontsize=11)
        ax.set_title('Cross-Validation Results', fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')

        fig.tight_layout()
        self._save_figure(fig, save_path)
        return fig

    def create_report_dashboard(
        self,
        results: List[BacktestResult],
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Create comprehensive 2x3 dashboard combining key visualizations.

        Parameters
        ----------
        results : List[BacktestResult]
            List of backtest results
        save_path : str, optional
            Path to save figure

        Returns
        -------
        plt.Figure
            The matplotlib figure object
        """
        fig = plt.figure(figsize=(18, 10))

        # 1. Equity Curves (top-left)
        ax1 = plt.subplot(2, 3, 1)
        for i, result in enumerate(results):
            equity = result.equity_curve()
            ax1.plot(equity.index, equity.values, label=f'Strategy {i+1}',
                    linewidth=2, color=PALETTE[i % len(PALETTE)])
        ax1.set_title('Equity Curves', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Cumulative Return', fontsize=10)
        ax1.legend(fontsize=8)
        ax1.grid(True, alpha=0.3)

        # 2. Drawdowns (top-middle)
        ax2 = plt.subplot(2, 3, 2)
        for i, result in enumerate(results):
            drawdown = result.drawdown_series()
            ax2.plot(drawdown.index, drawdown.values,
                    color=PALETTE[i % len(PALETTE)], linewidth=1.5, label=f'Strategy {i+1}')
        ax2.fill_between(drawdown.index, 0, drawdown.values, alpha=0.2, color=PALETTE[0])
        ax2.set_title('Drawdown Series', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Drawdown', fontsize=10)
        ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3)

        # 3. Returns Distribution (top-right)
        ax3 = plt.subplot(2, 3, 3)
        for i, result in enumerate(results):
            ax3.hist(result.returns.values * 100, bins=50, alpha=0.6,
                    label=f'Strategy {i+1}', color=PALETTE[i % len(PALETTE)])
        ax3.set_title('Returns Distribution', fontsize=12, fontweight='bold')
        ax3.set_xlabel('Daily Return (%)', fontsize=10)
        ax3.set_ylabel('Frequency', fontsize=10)
        ax3.legend(fontsize=8)
        ax3.grid(True, alpha=0.3, axis='y')

        # 4. Cumulative Metrics (bottom-left)
        ax4 = plt.subplot(2, 3, 4)
        metric_names = ['Sharpe', 'Max DD', 'Win Rate']
        for i, result in enumerate(results):
            metrics = list(result.metrics.values())[:3]
            ax4.bar(np.array(range(len(metric_names))) + i*0.25, metrics, width=0.25,
                   label=f'Strategy {i+1}', color=PALETTE[i % len(PALETTE)],
                   edgecolor='black', linewidth=0.5)
        ax4.set_title('Key Metrics', fontsize=12, fontweight='bold')
        ax4.set_xticks(np.array(range(len(metric_names))) + 0.25)
        ax4.set_xticklabels(metric_names, fontsize=9)
        ax4.legend(fontsize=8)
        ax4.grid(True, alpha=0.3, axis='y')

        # 5. Rolling Sharpe (bottom-middle)
        ax5 = plt.subplot(2, 3, 5)
        result = results[0]
        rolling_sharpe = result.returns.rolling(60).mean() / result.returns.rolling(60).std() * np.sqrt(252)
        ax5.plot(rolling_sharpe.index, rolling_sharpe.values, color=PALETTE[3], linewidth=1.5)
        ax5.fill_between(rolling_sharpe.index, rolling_sharpe.values, alpha=0.3, color=PALETTE[3])
        ax5.axhline(y=0, color='black', linestyle='-', linewidth=0.8, alpha=0.5)
        ax5.set_title('Rolling Sharpe (60D)', fontsize=12, fontweight='bold')
        ax5.set_ylabel('Sharpe Ratio', fontsize=10)
        ax5.grid(True, alpha=0.3)

        # 6. Metrics Summary Table (bottom-right)
        ax6 = plt.subplot(2, 3, 6)
        ax6.axis('off')

        summary_data = []
        for i, result in enumerate(results):
            row = [f'Strategy {i+1}']
            for key in ['sharpe', 'annual_return', 'max_drawdown']:
                val = result.metrics.get(key, 0)
                if isinstance(val, float):
                    if key == 'max_drawdown':
                        row.append(f'{val:.2%}')
                    elif key == 'annual_return':
                        row.append(f'{val:.2%}')
                    else:
                        row.append(f'{val:.2f}')
                else:
                    row.append(str(val))
            summary_data.append(row)

        table = ax6.table(cellText=summary_data,
                         colLabels=['Strategy', 'Sharpe', 'Annual Ret', 'Max DD'],
                         cellLoc='center', loc='center',
                         bbox=[0, 0, 1, 1])
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 2)

        for i in range(len(summary_data) + 1):
            if i == 0:
                table[(i, 0)].set_facecolor('#40466e')
                table[(i, 0)].set_text_props(weight='bold', color='white')
                for j in range(1, 4):
                    table[(i, j)].set_facecolor('#40466e')
                    table[(i, j)].set_text_props(weight='bold', color='white')
            else:
                for j in range(4):
                    table[(i, j)].set_facecolor('#f0f0f0' if i % 2 == 0 else 'white')

        ax6.set_title('Metrics Summary', fontsize=12, fontweight='bold', pad=20)

        fig.suptitle('Portfolio Optimization Dashboard', fontsize=16, fontweight='bold', y=0.995)
        fig.tight_layout(rect=[0, 0, 1, 0.99])

        self._save_figure(fig, save_path)
        return fig


def create_synthetic_data() -> Tuple[pd.Series, pd.DataFrame, Dict]:
    """Create synthetic backtest data for demonstration."""
    dates = pd.date_range('2020-01-01', periods=500, freq='D')

    # Generate returns
    returns = pd.Series(
        np.random.normal(0.0005, 0.015, len(dates)),
        index=dates,
        name='returns'
    )

    # Generate weights history
    assets = ['BTC', 'ETH', 'ADA', 'SOL', 'XRP']
    weights = pd.DataFrame(
        np.random.dirichlet(np.ones(5), len(dates)),
        index=dates,
        columns=assets
    )

    # Generate metrics
    equity_curve = (1 + returns).cumprod()
    metrics = {
        'sharpe': 1.5,
        'annual_return': 0.45,
        'max_drawdown': -0.25,
        'win_rate': 0.55,
        'cum_return': equity_curve.iloc[-1] - 1
    }

    return returns, weights, metrics


if __name__ == '__main__':
    # Create output directory
    output_dir = Path('/sessions/vigilant-bold-bohr/mnt/FINA4380/visualizations')
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize visualizer
    viz = PortfolioVisualizer()

    # Create synthetic data
    returns1, weights1, metrics1 = create_synthetic_data()
    returns2, weights2, metrics2 = create_synthetic_data()

    # Create backtest results
    result1 = BacktestResult(returns1, weights1, metrics1)
    result2 = BacktestResult(returns2, weights2, metrics2)
    results = [result1, result2]

    print("Generating visualizations...")

    # 1. Equity curves
    viz.plot_equity_curves(results, save_path=str(output_dir / 'equity_curves.png'))
    print("✓ Equity curves")

    # 2. Drawdowns
    viz.plot_drawdowns(results, save_path=str(output_dir / 'drawdowns.png'))
    print("✓ Drawdowns")

    # 3. Portfolio weights
    viz.plot_portfolio_weights(weights1, save_path=str(output_dir / 'weights.png'))
    print("✓ Portfolio weights")

    # 4. Efficient frontier
    expected_ret = pd.Series([0.15, 0.12, 0.10, 0.08, 0.07], index=['BTC', 'ETH', 'ADA', 'SOL', 'XRP'])
    cov = pd.DataFrame(np.random.rand(5, 5), index=['BTC', 'ETH', 'ADA', 'SOL', 'XRP'],
                      columns=['BTC', 'ETH', 'ADA', 'SOL', 'XRP'])
    cov = (cov + cov.T) / 2
    viz.plot_efficient_frontier(expected_ret, cov, save_path=str(output_dir / 'efficient_frontier.png'))
    print("✓ Efficient frontier")

    # 5. Correlation heatmap
    viz.plot_correlation_heatmap(cov, save_path=str(output_dir / 'correlation.png'))
    print("✓ Correlation heatmap")

    # 6. Feature importance
    importance = pd.Series(np.random.exponential(1, 50),
                          index=[f'feature_{i}' for i in range(50)])
    importance = importance.sort_values(ascending=False)
    viz.plot_feature_importance(importance, save_path=str(output_dir / 'feature_importance.png'))
    print("✓ Feature importance")

    # 7. IC analysis
    ic_df = pd.DataFrame({
        'feature': [f'feature_{i}' for i in range(30)],
        'IC': np.random.normal(0.05, 0.15, 30),
        'ICIR': np.random.normal(0.1, 0.3, 30),
        't_stat': np.random.normal(1, 2, 30),
        'p_value': np.random.uniform(0, 0.1, 30)
    })
    viz.plot_ic_analysis(ic_df, save_path=str(output_dir / 'ic_analysis.png'))
    print("✓ IC analysis")

    # 8. Rolling metrics
    viz.plot_rolling_metrics(returns1, save_path=str(output_dir / 'rolling_metrics.png'))
    print("✓ Rolling metrics")

    # 9. Regime performance
    regimes = {
        'Bull': {'sharpe': 2.0, 'return': 0.35, 'drawdown': -0.10},
        'Bear': {'sharpe': -0.5, 'return': -0.15, 'drawdown': -0.40},
        'Sideways': {'sharpe': 0.8, 'return': 0.05, 'drawdown': -0.12}
    }
    viz.plot_regime_performance(regimes, save_path=str(output_dir / 'regime_performance.png'))
    print("✓ Regime performance")

    # 10. Hyperparameter sensitivity
    hp_results = pd.DataFrame({
        'window': [20, 20, 30, 30, 40, 40, 50, 50],
        'sharpe': [0.8, 0.9, 1.1, 1.0, 1.3, 1.2, 1.4, 1.5]
    })
    viz.plot_hyperparameter_sensitivity(hp_results, 'window', save_path=str(output_dir / 'hyperparameter_sensitivity.png'))
    print("✓ Hyperparameter sensitivity")

    # 11. Model comparison
    comparison = pd.DataFrame({
        'Sharpe': [1.5, 1.8, 1.2],
        'Return': [0.35, 0.42, 0.28],
        'Max DD': [-0.20, -0.15, -0.30],
        'Win Rate': [0.55, 0.60, 0.50]
    }, index=['Model A', 'Model B', 'Model C'])
    viz.plot_model_comparison(comparison, save_path=str(output_dir / 'model_comparison.png'))
    print("✓ Model comparison")

    # 12. CV results
    cv_results = [
        {'sharpe': 1.2, 'return': 0.30, 'drawdown': -0.25},
        {'sharpe': 1.4, 'return': 0.35, 'drawdown': -0.20},
        {'sharpe': 1.1, 'return': 0.28, 'drawdown': -0.30},
        {'sharpe': 1.5, 'return': 0.40, 'drawdown': -0.18}
    ]
    viz.plot_cv_results(cv_results, save_path=str(output_dir / 'cv_results.png'))
    print("✓ CV results")

    # 13. Dashboard
    viz.create_report_dashboard(results, save_path=str(output_dir / 'dashboard.png'))
    print("✓ Dashboard")

    print(f"\nAll visualizations saved to: {output_dir}")
