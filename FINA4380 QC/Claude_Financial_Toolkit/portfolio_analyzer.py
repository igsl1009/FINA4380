"""
Comprehensive Portfolio Analysis Tool
This module provides a professional portfolio analysis system including:
- Portfolio metrics (returns, Sharpe ratio, max drawdown, etc.)
- Risk metrics (VaR, CVaR, Beta, Alpha)
- Portfolio optimization (Efficient Frontier, Min Variance, Max Sharpe)
- Visualizations (equity curves, frontier, heatmaps, etc.)
- Monte Carlo simulations
- Rebalancing suggestions
"""

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
from scipy.optimize import minimize
from scipy.stats import norm
import warnings
import os

warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class PortfolioAnalyzer:
    """Professional portfolio analysis tool"""

    def __init__(self, tickers, weights, start_date, end_date, risk_free_rate=0.02):
        """
        Initialize the portfolio analyzer.

        Parameters:
        -----------
        tickers : list
            List of stock tickers
        weights : list or dict
            Portfolio weights (must sum to 1)
        start_date : str
            Start date for analysis (YYYY-MM-DD)
        end_date : str
            End date for analysis (YYYY-MM-DD)
        risk_free_rate : float
            Annual risk-free rate (default 0.02)
        """
        self.tickers = tickers if isinstance(tickers, list) else list(tickers)
        self.start_date = start_date
        self.end_date = end_date
        self.risk_free_rate = risk_free_rate

        # Normalize weights
        if isinstance(weights, dict):
            self.weights = np.array([weights[t] for t in self.tickers])
        else:
            self.weights = np.array(weights)

        assert abs(sum(self.weights) - 1.0) < 0.001, "Weights must sum to 1"

        # Data containers
        self.data = None
        self.returns = None
        self.portfolio_returns = None
        self.benchmark_returns = None
        self.daily_portfolio_returns = None
        self.market_returns = None

        # Metrics containers
        self.metrics = {}

        print(f"Portfolio Analyzer initialized for {len(self.tickers)} assets")
        print(f"Period: {start_date} to {end_date}")
        print(f"Tickers: {', '.join(self.tickers)}")

    def download_data(self):
        """Download historical price data from yfinance"""
        print("\nDownloading historical data...")

        # Download portfolio data
        data_raw = yf.download(
            self.tickers,
            start=self.start_date,
            end=self.end_date,
            progress=False
        )

        # Extract close prices from MultiIndex columns
        if isinstance(data_raw.columns, pd.MultiIndex):
            # yfinance returns (Price type, Ticker) structure
            self.data = data_raw.xs('Close', level=0, axis=1)
        else:
            self.data = pd.DataFrame({self.tickers[0]: data_raw['Close']})

        # Download benchmark (S&P 500)
        benchmark_raw = yf.download(
            '^GSPC',
            start=self.start_date,
            end=self.end_date,
            progress=False
        )
        benchmark_data = benchmark_raw['Close']

        # Calculate returns
        self.returns = self.data.pct_change().dropna()
        benchmark_returns_raw = benchmark_data.pct_change().dropna()

        # Ensure consistent index
        common_dates = self.returns.index.intersection(benchmark_returns_raw.index)
        self.returns = self.returns.loc[common_dates]
        self.benchmark_returns = benchmark_returns_raw.loc[common_dates]

        # Calculate portfolio returns
        self.daily_portfolio_returns = (self.returns * self.weights).sum(axis=1)
        self.market_returns = self.benchmark_returns.values.flatten()

        print(f"Downloaded {len(self.data)} trading days")
        print(f"Assets: {list(self.data.columns)}")

    def calculate_portfolio_metrics(self):
        """Calculate comprehensive portfolio metrics"""
        print("\nCalculating portfolio metrics...")

        # Basic return metrics
        total_return = (1 + self.daily_portfolio_returns).prod() - 1
        years = len(self.daily_portfolio_returns) / 252
        cagr = (1 + total_return) ** (1 / years) - 1

        # Volatility metrics
        annual_volatility = self.daily_portfolio_returns.std() * np.sqrt(252)

        # Sharpe Ratio
        excess_returns = self.daily_portfolio_returns - self.risk_free_rate / 252
        sharpe_ratio = excess_returns.mean() / excess_returns.std() * np.sqrt(252)

        # Sortino Ratio (downside volatility)
        downside_returns = excess_returns[excess_returns < 0]
        downside_volatility = downside_returns.std() * np.sqrt(252)
        sortino_ratio = (excess_returns.mean() * 252) / downside_volatility if downside_volatility > 0 else 0

        # Max Drawdown
        cumulative_returns = (1 + self.daily_portfolio_returns).cumprod()
        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / running_max
        max_drawdown = drawdown.min()

        # Calmar Ratio
        calmar_ratio = cagr / abs(max_drawdown) if max_drawdown != 0 else 0

        # Beta and Alpha
        covariance = np.cov(self.daily_portfolio_returns, self.market_returns)[0, 1]
        market_variance = np.var(self.market_returns)
        beta = covariance / market_variance

        market_annual_return = (1 + self.market_returns).prod() ** (252 / len(self.market_returns)) - 1
        expected_return = self.risk_free_rate + beta * (market_annual_return - self.risk_free_rate)
        alpha = cagr - expected_return

        # Tracking Error (vs S&P 500)
        tracking_error = (self.daily_portfolio_returns - self.market_returns).std() * np.sqrt(252)

        # Information Ratio
        excess_vs_benchmark = self.daily_portfolio_returns - self.market_returns
        information_ratio = excess_vs_benchmark.mean() * 252 / (excess_vs_benchmark.std() * np.sqrt(252))

        # Value at Risk (VaR)
        var_95 = np.percentile(self.daily_portfolio_returns, 5)
        var_99 = np.percentile(self.daily_portfolio_returns, 1)

        # Conditional VaR (Expected Shortfall)
        cvar_95 = self.daily_portfolio_returns[self.daily_portfolio_returns <= var_95].mean()
        cvar_99 = self.daily_portfolio_returns[self.daily_portfolio_returns <= var_99].mean()

        # Store metrics
        self.metrics = {
            'Total Return': total_return,
            'CAGR': cagr,
            'Annual Volatility': annual_volatility,
            'Sharpe Ratio': sharpe_ratio,
            'Sortino Ratio': sortino_ratio,
            'Max Drawdown': max_drawdown,
            'Calmar Ratio': calmar_ratio,
            'Beta': beta,
            'Alpha': alpha,
            'Tracking Error': tracking_error,
            'Information Ratio': information_ratio,
            'VaR 95%': var_95,
            'VaR 99%': var_99,
            'CVaR 95%': cvar_95,
            'CVaR 99%': cvar_99,
            'Years': years,
            'Cumulative Returns': cumulative_returns,
            'Drawdown': drawdown
        }

        return self.metrics

    def optimize_portfolio(self):
        """Perform portfolio optimization"""
        print("\nPerforming portfolio optimization...")

        annual_returns = self.returns.mean() * 252
        cov_matrix = self.returns.cov() * 252

        n_assets = len(self.tickers)

        # Constraints: weights sum to 1
        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})

        # Bounds: weights between 0 and 1 (no shorting)
        bounds = tuple((0, 1) for _ in range(n_assets))

        # 1. Minimum Variance Portfolio
        def portfolio_variance(weights):
            return np.sqrt(weights @ cov_matrix @ weights)

        x0 = np.array([1/n_assets] * n_assets)
        result_minvar = minimize(
            portfolio_variance,
            x0,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints
        )
        min_var_weights = result_minvar.x

        # 2. Maximum Sharpe Ratio Portfolio
        def negative_sharpe(weights):
            ret = weights @ annual_returns
            vol = np.sqrt(weights @ cov_matrix @ weights)
            return -(ret - self.risk_free_rate) / vol

        result_maxsharpe = minimize(
            negative_sharpe,
            x0,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints
        )
        max_sharpe_weights = result_maxsharpe.x

        # 3. Risk Parity Portfolio
        def risk_parity_objective(weights):
            portfolio_vol = np.sqrt(weights @ cov_matrix @ weights)
            marginal_contrib = cov_matrix @ weights / portfolio_vol
            risk_contrib = weights * marginal_contrib
            return np.sum((risk_contrib - portfolio_vol / n_assets) ** 2)

        result_riskparity = minimize(
            risk_parity_objective,
            x0,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints
        )
        risk_parity_weights = result_riskparity.x

        # Calculate metrics for optimized portfolios
        optimized_portfolios = {
            'Minimum Variance': self._calculate_portfolio_stats(min_var_weights, annual_returns, cov_matrix),
            'Maximum Sharpe': self._calculate_portfolio_stats(max_sharpe_weights, annual_returns, cov_matrix),
            'Risk Parity': self._calculate_portfolio_stats(risk_parity_weights, annual_returns, cov_matrix),
            'Current': self._calculate_portfolio_stats(self.weights, annual_returns, cov_matrix)
        }

        # Store weight allocations
        optimized_portfolios['Min Var Weights'] = min_var_weights
        optimized_portfolios['Max Sharpe Weights'] = max_sharpe_weights
        optimized_portfolios['Risk Parity Weights'] = risk_parity_weights
        optimized_portfolios['Current Weights'] = self.weights

        self.optimized_portfolios = optimized_portfolios
        return optimized_portfolios

    def _calculate_portfolio_stats(self, weights, annual_returns, cov_matrix):
        """Calculate portfolio statistics for given weights"""
        portfolio_return = weights @ annual_returns
        portfolio_volatility = np.sqrt(weights @ cov_matrix @ weights)
        sharpe = (portfolio_return - self.risk_free_rate) / portfolio_volatility if portfolio_volatility > 0 else 0
        return {
            'Return': portfolio_return,
            'Volatility': portfolio_volatility,
            'Sharpe': sharpe
        }

    def calculate_efficient_frontier(self, n_portfolios=1000):
        """Calculate efficient frontier"""
        print("\nCalculating efficient frontier...")

        annual_returns = self.returns.mean() * 252
        cov_matrix = self.returns.cov() * 252
        n_assets = len(self.tickers)

        results = []

        for _ in range(n_portfolios):
            # Random weights
            weights = np.random.dirichlet(np.ones(n_assets))

            portfolio_return = weights @ annual_returns
            portfolio_volatility = np.sqrt(weights @ cov_matrix @ weights)
            sharpe = (portfolio_return - self.risk_free_rate) / portfolio_volatility

            results.append({
                'Return': portfolio_return,
                'Volatility': portfolio_volatility,
                'Sharpe': sharpe,
                'Weights': weights
            })

        self.efficient_frontier = pd.DataFrame(results)
        return self.efficient_frontier

    def calculate_rolling_metrics(self, window=252):
        """Calculate rolling metrics (e.g., 12-month rolling Sharpe)"""
        print("\nCalculating rolling metrics...")

        rolling_sharpe = []
        rolling_beta = []
        dates = []

        for i in range(window, len(self.daily_portfolio_returns)):
            window_returns = self.daily_portfolio_returns.iloc[i-window:i]
            window_market = self.market_returns[i-window:i]

            # Rolling Sharpe
            excess = window_returns - self.risk_free_rate / 252
            sharpe = excess.mean() / excess.std() * np.sqrt(252)
            rolling_sharpe.append(sharpe)

            # Rolling Beta
            covariance = np.cov(window_returns, window_market)[0, 1]
            market_var = np.var(window_market)
            beta = covariance / market_var
            rolling_beta.append(beta)

            dates.append(self.daily_portfolio_returns.index[i])

        self.rolling_metrics = pd.DataFrame({
            'Rolling Sharpe': rolling_sharpe,
            'Rolling Beta': rolling_beta
        }, index=dates)

        return self.rolling_metrics

    def calculate_correlation_matrix(self):
        """Calculate correlation matrix between holdings"""
        self.correlation_matrix = self.returns.corr()
        return self.correlation_matrix

    def monte_carlo_simulation(self, n_scenarios=1000, days_forward=252):
        """
        Perform Monte Carlo simulation

        Parameters:
        -----------
        n_scenarios : int
            Number of Monte Carlo scenarios
        days_forward : int
            Days forward to simulate (default 252 = 1 year)
        """
        print(f"\nRunning Monte Carlo simulation ({n_scenarios} scenarios, {days_forward} days)...")

        # Portfolio statistics
        daily_mean = self.daily_portfolio_returns.mean()
        daily_std = self.daily_portfolio_returns.std()

        # Starting portfolio value
        starting_value = 100

        # Simulation
        simulations = np.zeros((days_forward, n_scenarios))

        for scenario in range(n_scenarios):
            value = starting_value
            for day in range(days_forward):
                # Random return
                random_return = np.random.normal(daily_mean, daily_std)
                value *= (1 + random_return)
                simulations[day, scenario] = value

        # Calculate statistics
        final_values = simulations[-1, :]
        percentiles = np.percentile(final_values, [5, 25, 50, 75, 95])

        self.mc_simulations = simulations
        self.mc_final_stats = {
            'Final Values': final_values,
            'Mean': final_values.mean(),
            'Std': final_values.std(),
            'Min': final_values.min(),
            'Max': final_values.max(),
            'P5': percentiles[0],
            'P25': percentiles[1],
            'Median': percentiles[2],
            'P75': percentiles[3],
            'P95': percentiles[4]
        }

        return self.mc_simulations, self.mc_final_stats

    def get_rebalancing_suggestions(self, target_weights=None):
        """
        Get rebalancing suggestions

        Parameters:
        -----------
        target_weights : dict or None
            Target weights. If None, uses max Sharpe ratio portfolio
        """
        if target_weights is None:
            target_weights = dict(zip(
                self.tickers,
                self.optimized_portfolios['Max Sharpe Weights']
            ))
        elif isinstance(target_weights, np.ndarray):
            target_weights = dict(zip(self.tickers, target_weights))

        # Current portfolio value estimation (using last prices)
        last_prices = self.data.iloc[-1]
        current_weights = {}
        total_value = 0

        for ticker in self.tickers:
            value = last_prices[ticker] * 1  # Assuming 1 share for simplicity
            total_value += value
            current_weights[ticker] = value

        # Normalize
        current_weights = {k: v/total_value for k, v in current_weights.items()}

        # Calculate differences
        suggestions = []
        for ticker in self.tickers:
            current = current_weights.get(ticker, 0)
            target = target_weights.get(ticker, 0)
            diff = target - current

            if abs(diff) > 0.001:  # Only suggest if difference > 0.1%
                action = "BUY" if diff > 0 else "SELL"
                suggestions.append({
                    'Ticker': ticker,
                    'Current Weight': current,
                    'Target Weight': target,
                    'Difference': diff,
                    'Action': action,
                    'Magnitude': abs(diff)
                })

        rebalancing_df = pd.DataFrame(suggestions).sort_values('Magnitude', ascending=False)
        self.rebalancing_suggestions = rebalancing_df

        return rebalancing_df

    def print_metrics_summary(self):
        """Print comprehensive metrics summary"""
        print("\n" + "="*70)
        print("PORTFOLIO METRICS SUMMARY")
        print("="*70)

        print(f"\nReturn Metrics:")
        print(f"  Total Return:           {self.metrics['Total Return']:>12.2%}")
        print(f"  CAGR:                   {self.metrics['CAGR']:>12.2%}")
        print(f"  Annual Volatility:      {self.metrics['Annual Volatility']:>12.2%}")

        print(f"\nRisk-Adjusted Metrics:")
        print(f"  Sharpe Ratio:           {self.metrics['Sharpe Ratio']:>12.2f}")
        print(f"  Sortino Ratio:          {self.metrics['Sortino Ratio']:>12.2f}")
        print(f"  Calmar Ratio:           {self.metrics['Calmar Ratio']:>12.2f}")
        print(f"  Max Drawdown:           {self.metrics['Max Drawdown']:>12.2%}")

        print(f"\nMarket Metrics:")
        print(f"  Beta (vs S&P 500):      {self.metrics['Beta']:>12.2f}")
        print(f"  Alpha (Jensen's):       {self.metrics['Alpha']:>12.2%}")
        print(f"  Tracking Error:         {self.metrics['Tracking Error']:>12.2%}")
        print(f"  Information Ratio:      {self.metrics['Information Ratio']:>12.2f}")

        print(f"\nRisk Metrics:")
        print(f"  VaR 95%:                {self.metrics['VaR 95%']:>12.2%}")
        print(f"  VaR 99%:                {self.metrics['VaR 99%']:>12.2%}")
        print(f"  CVaR 95%:               {self.metrics['CVaR 95%']:>12.2%}")
        print(f"  CVaR 99%:               {self.metrics['CVaR 99%']:>12.2%}")

        print("\n" + "="*70)
        print("OPTIMIZED PORTFOLIOS")
        print("="*70)

        for portfolio_name, stats in self.optimized_portfolios.items():
            if isinstance(stats, dict) and 'Return' in stats:
                print(f"\n{portfolio_name}:")
                print(f"  Expected Return:       {stats['Return']:>12.2%}")
                print(f"  Volatility:            {stats['Volatility']:>12.2%}")
                print(f"  Sharpe Ratio:          {stats['Sharpe']:>12.2f}")

        print("\n" + "="*70)
        print("ALLOCATION COMPARISON")
        print("="*70)

        allocation_df = pd.DataFrame({
            'Current': dict(zip(self.tickers, self.optimized_portfolios['Current Weights'])),
            'Min Variance': dict(zip(self.tickers, self.optimized_portfolios['Min Var Weights'])),
            'Max Sharpe': dict(zip(self.tickers, self.optimized_portfolios['Max Sharpe Weights'])),
            'Risk Parity': dict(zip(self.tickers, self.optimized_portfolios['Risk Parity Weights']))
        })

        print("\n" + allocation_df.to_string())

        print("\n" + "="*70)
        print("REBALANCING SUGGESTIONS (vs Max Sharpe Portfolio)")
        print("="*70)

        rebalancing = self.get_rebalancing_suggestions()
        if len(rebalancing) > 0:
            print("\n" + rebalancing[['Ticker', 'Current Weight', 'Target Weight', 'Action']].to_string(index=False))
        else:
            print("\nPortfolio is well-aligned with target allocation")

        print("\n" + "="*70)
        print("MONTE CARLO SIMULATION RESULTS (1-Year Forward)")
        print("="*70)
        print(f"  Mean Final Value:       ${self.mc_final_stats['Mean']:>12.2f}")
        print(f"  Std Dev:                ${self.mc_final_stats['Std']:>12.2f}")
        print(f"  Min:                    ${self.mc_final_stats['Min']:>12.2f}")
        print(f"  Max:                    ${self.mc_final_stats['Max']:>12.2f}")
        print(f"  P5:                     ${self.mc_final_stats['P5']:>12.2f}")
        print(f"  Median:                 ${self.mc_final_stats['Median']:>12.2f}")
        print(f"  P95:                    ${self.mc_final_stats['P95']:>12.2f}")

    def create_visualizations(self, output_dir='portfolio_results'):
        """Create all visualizations"""
        print(f"\nGenerating visualizations...")

        # Create output directory
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # 1. Portfolio vs Benchmark Equity Curve
        self._plot_equity_curve(output_dir)

        # 2. Efficient Frontier
        self._plot_efficient_frontier(output_dir)

        # 3. Correlation Heatmap
        self._plot_correlation_heatmap(output_dir)

        # 4. Sector Exposure Pie Chart
        self._plot_allocation_pie(output_dir)

        # 5. Rolling Sharpe Ratio
        self._plot_rolling_sharpe(output_dir)

        # 6. Drawdown Chart
        self._plot_drawdown(output_dir)

        # 7. Monthly Returns Heatmap
        self._plot_monthly_returns_heatmap(output_dir)

        # 8. Monte Carlo Distribution
        self._plot_monte_carlo(output_dir)

        # 9. Asset Allocation Comparison
        self._plot_allocation_comparison(output_dir)

        print(f"Visualizations saved to {output_dir}/")

    def _plot_equity_curve(self, output_dir):
        """Plot portfolio equity curve vs benchmark"""
        fig, ax = plt.subplots(figsize=(14, 7))

        # Calculate cumulative returns
        portfolio_cumulative = (1 + self.daily_portfolio_returns).cumprod()

        # Create benchmark cumulative return as Series with same index
        benchmark_cumulative = pd.Series(
            np.cumprod(1 + self.market_returns),
            index=self.daily_portfolio_returns.index
        )

        ax.plot(portfolio_cumulative.index, portfolio_cumulative.values,
                label='Portfolio', linewidth=2, color='#1f77b4')
        ax.plot(benchmark_cumulative.index, benchmark_cumulative.values,
                label='S&P 500', linewidth=2, color='#ff7f0e', alpha=0.7)

        ax.set_xlabel('Date', fontsize=11)
        ax.set_ylabel('Cumulative Return', fontsize=11)
        ax.set_title('Portfolio Performance vs S&P 500', fontsize=13, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f'{output_dir}/01_equity_curve.png', dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_efficient_frontier(self, output_dir):
        """Plot efficient frontier with current portfolio marked"""
        fig, ax = plt.subplots(figsize=(12, 8))

        scatter = ax.scatter(
            self.efficient_frontier['Volatility'],
            self.efficient_frontier['Return'],
            c=self.efficient_frontier['Sharpe'],
            cmap='viridis',
            alpha=0.5,
            s=30
        )

        # Mark optimized portfolios
        opt_names = ['Current', 'Minimum Variance', 'Maximum Sharpe', 'Risk Parity']
        opt_colors = ['red', 'green', 'blue', 'purple']

        for name, color in zip(opt_names, opt_colors):
            if name in self.optimized_portfolios:
                stats = self.optimized_portfolios[name]
                ax.scatter(stats['Volatility'], stats['Return'],
                          s=200, marker='*', color=color,
                          edgecolors='black', linewidth=1.5, label=name, zorder=5)

        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Sharpe Ratio', fontsize=10)

        ax.set_xlabel('Annual Volatility', fontsize=11)
        ax.set_ylabel('Annual Return', fontsize=11)
        ax.set_title('Efficient Frontier', fontsize=13, fontweight='bold')
        ax.legend(fontsize=10, loc='best')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f'{output_dir}/02_efficient_frontier.png', dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_correlation_heatmap(self, output_dir):
        """Plot correlation matrix heatmap"""
        fig, ax = plt.subplots(figsize=(10, 8))

        sns.heatmap(self.correlation_matrix, annot=True, fmt='.2f',
                   cmap='coolwarm', center=0, square=True, ax=ax,
                   cbar_kws={'label': 'Correlation'})

        ax.set_title('Asset Correlation Matrix', fontsize=13, fontweight='bold')

        plt.tight_layout()
        plt.savefig(f'{output_dir}/03_correlation_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_allocation_pie(self, output_dir):
        """Plot current portfolio allocation"""
        fig, ax = plt.subplots(figsize=(10, 8))

        allocation = dict(zip(self.tickers, self.weights))
        colors = plt.cm.Set3(np.linspace(0, 1, len(self.tickers)))

        ax.pie(self.weights, labels=self.tickers, autopct='%1.1f%%',
              colors=colors, startangle=90)
        ax.set_title('Current Portfolio Allocation', fontsize=13, fontweight='bold')

        plt.tight_layout()
        plt.savefig(f'{output_dir}/04_portfolio_allocation.png', dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_rolling_sharpe(self, output_dir):
        """Plot rolling Sharpe ratio"""
        fig, ax = plt.subplots(figsize=(14, 6))

        ax.plot(self.rolling_metrics.index, self.rolling_metrics['Rolling Sharpe'],
               linewidth=2, color='#1f77b4')
        ax.axhline(y=0, color='red', linestyle='--', alpha=0.5, label='Zero')
        ax.fill_between(self.rolling_metrics.index,
                        self.rolling_metrics['Rolling Sharpe'], 0,
                        alpha=0.3, color='#1f77b4')

        ax.set_xlabel('Date', fontsize=11)
        ax.set_ylabel('Rolling Sharpe Ratio (12-month)', fontsize=11)
        ax.set_title('Rolling Sharpe Ratio', fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=10)

        plt.tight_layout()
        plt.savefig(f'{output_dir}/05_rolling_sharpe.png', dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_drawdown(self, output_dir):
        """Plot drawdown over time"""
        fig, ax = plt.subplots(figsize=(14, 6))

        ax.fill_between(self.metrics['Drawdown'].index,
                        self.metrics['Drawdown'].values, 0,
                        color='#d62728', alpha=0.5)
        ax.plot(self.metrics['Drawdown'].index, self.metrics['Drawdown'].values,
               color='#d62728', linewidth=1)

        ax.set_xlabel('Date', fontsize=11)
        ax.set_ylabel('Drawdown', fontsize=11)
        ax.set_title('Portfolio Drawdown', fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f'{output_dir}/06_drawdown.png', dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_monthly_returns_heatmap(self, output_dir):
        """Plot monthly returns heatmap"""
        # Calculate monthly returns
        monthly_returns = self.daily_portfolio_returns.resample('M').apply(
            lambda x: (1 + x).prod() - 1
        )

        # Reshape for heatmap
        monthly_df = monthly_returns.to_frame()
        monthly_df['Year'] = monthly_df.index.year
        monthly_df['Month'] = monthly_df.index.month
        monthly_pivot = monthly_df.pivot(
            index='Year', columns='Month', values=0
        )

        fig, ax = plt.subplots(figsize=(14, 8))
        sns.heatmap(monthly_pivot, annot=True, fmt='.2%', cmap='RdYlGn',
                   center=0, ax=ax, cbar_kws={'label': 'Monthly Return'})

        ax.set_title('Monthly Returns Heatmap', fontsize=13, fontweight='bold')
        ax.set_xlabel('Month', fontsize=11)
        ax.set_ylabel('Year', fontsize=11)

        plt.tight_layout()
        plt.savefig(f'{output_dir}/07_monthly_returns.png', dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_monte_carlo(self, output_dir):
        """Plot Monte Carlo simulation results"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

        # Plot scenarios
        days = np.arange(self.mc_simulations.shape[0])

        for i in range(min(100, self.mc_simulations.shape[1])):
            ax1.plot(days, self.mc_simulations[:, i], alpha=0.05, color='blue')

        # Add percentiles
        p5 = np.percentile(self.mc_simulations, 5, axis=1)
        p50 = np.percentile(self.mc_simulations, 50, axis=1)
        p95 = np.percentile(self.mc_simulations, 95, axis=1)

        ax1.plot(days, p5, color='red', linewidth=2, label='P5')
        ax1.plot(days, p50, color='green', linewidth=2, label='Median')
        ax1.plot(days, p95, color='orange', linewidth=2, label='P95')

        ax1.set_xlabel('Days Forward', fontsize=11)
        ax1.set_ylabel('Portfolio Value ($)', fontsize=11)
        ax1.set_title('Monte Carlo Simulation: Portfolio Paths', fontsize=13, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)

        # Plot distribution of final values
        final_values = self.mc_final_stats['Final Values']
        ax2.hist(final_values, bins=50, color='skyblue', edgecolor='black', alpha=0.7)
        ax2.axvline(self.mc_final_stats['Median'], color='green', linestyle='--',
                   linewidth=2, label='Median')
        ax2.axvline(self.mc_final_stats['P5'], color='red', linestyle='--',
                   linewidth=2, label='P5')
        ax2.axvline(self.mc_final_stats['P95'], color='orange', linestyle='--',
                   linewidth=2, label='P95')

        ax2.set_xlabel('Final Portfolio Value ($)', fontsize=11)
        ax2.set_ylabel('Frequency', fontsize=11)
        ax2.set_title('Distribution of Final Portfolio Values', fontsize=13, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.savefig(f'{output_dir}/08_monte_carlo.png', dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_allocation_comparison(self, output_dir):
        """Plot comparison of different portfolio allocations"""
        fig, ax = plt.subplots(figsize=(14, 8))

        allocations = {
            'Current': self.optimized_portfolios['Current Weights'],
            'Min Variance': self.optimized_portfolios['Min Var Weights'],
            'Max Sharpe': self.optimized_portfolios['Max Sharpe Weights'],
            'Risk Parity': self.optimized_portfolios['Risk Parity Weights']
        }

        x = np.arange(len(self.tickers))
        width = 0.2

        for idx, (name, weights) in enumerate(allocations.items()):
            ax.bar(x + idx*width, weights, width, label=name)

        ax.set_xlabel('Assets', fontsize=11)
        ax.set_ylabel('Weight', fontsize=11)
        ax.set_title('Portfolio Allocation Comparison', fontsize=13, fontweight='bold')
        ax.set_xticks(x + width * 1.5)
        ax.set_xticklabels(self.tickers)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.savefig(f'{output_dir}/09_allocation_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()

    def run_full_analysis(self, output_dir='portfolio_results'):
        """Run complete analysis"""
        print("="*70)
        print("STARTING COMPREHENSIVE PORTFOLIO ANALYSIS")
        print("="*70)

        # Download data
        self.download_data()

        # Calculate metrics
        self.calculate_portfolio_metrics()

        # Optimize portfolio
        self.optimize_portfolio()

        # Efficient frontier
        self.calculate_efficient_frontier()

        # Rolling metrics
        self.calculate_rolling_metrics()

        # Correlation matrix
        self.calculate_correlation_matrix()

        # Monte Carlo
        self.monte_carlo_simulation()

        # Print summary
        self.print_metrics_summary()

        # Create visualizations
        self.create_visualizations(output_dir)

        print("\n" + "="*70)
        print("ANALYSIS COMPLETE")
        print("="*70)


def main():
    """Main execution"""
    # Sample portfolio
    tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'JPM', 'JNJ', 'XOM']
    weights = [0.20, 0.20, 0.15, 0.15, 0.10, 0.10, 0.10]

    start_date = '2020-01-01'
    end_date = '2025-12-31'

    # Initialize analyzer
    analyzer = PortfolioAnalyzer(
        tickers=tickers,
        weights=weights,
        start_date=start_date,
        end_date=end_date,
        risk_free_rate=0.02
    )

    # Run full analysis
    analyzer.run_full_analysis(output_dir='portfolio_results')


if __name__ == "__main__":
    main()
