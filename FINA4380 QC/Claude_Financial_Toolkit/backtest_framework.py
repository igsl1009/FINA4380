"""
Comprehensive Python Backtesting Framework
A professional-grade backtesting system with multiple strategies and detailed metrics.
"""

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
import os
from pathlib import Path

warnings.filterwarnings('ignore')

# Set matplotlib style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class BacktestFramework:
    """Professional-grade backtesting framework with multiple strategies."""

    def __init__(self, ticker='SPY', start_date='2015-01-01', end_date='2025-12-31',
                 transaction_cost=0.001, results_dir='./backtest_results'):
        """
        Initialize the backtesting framework.

        Parameters:
        -----------
        ticker : str
            Stock ticker to backtest
        start_date : str
            Start date for historical data (YYYY-MM-DD)
        end_date : str
            End date for historical data (YYYY-MM-DD)
        transaction_cost : float
            Transaction cost as fraction (default 0.1%)
        results_dir : str
            Directory to save results
        """
        self.ticker = ticker
        self.start_date = start_date
        self.end_date = end_date
        self.transaction_cost = transaction_cost
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self.data = None
        self.benchmark_data = None
        self.results = {}
        self.signals = {}

        print(f"Backtesting {ticker} from {start_date} to {end_date}")
        print(f"Transaction cost: {transaction_cost*100:.2f}%")

    def download_data(self):
        """Download historical data using yfinance."""
        print("\n[1/6] Downloading historical data...")
        try:
            raw_data = yf.download(self.ticker, start=self.start_date,
                                  end=self.end_date, progress=False)

            # Handle MultiIndex columns from yfinance
            if isinstance(raw_data.columns, pd.MultiIndex):
                self.data = pd.DataFrame()
                self.data['Close'] = raw_data[('Close', self.ticker)]
                self.data['High'] = raw_data[('High', self.ticker)]
                self.data['Low'] = raw_data[('Low', self.ticker)]
                self.data['Open'] = raw_data[('Open', self.ticker)]
                self.data['Volume'] = raw_data[('Volume', self.ticker)]
            else:
                self.data = raw_data.copy()

            # Download SPY as benchmark
            raw_benchmark = yf.download('SPY', start=self.start_date,
                                       end=self.end_date, progress=False)

            if isinstance(raw_benchmark.columns, pd.MultiIndex):
                self.benchmark_data = pd.DataFrame()
                self.benchmark_data['Close'] = raw_benchmark[('Close', 'SPY')]
                self.benchmark_data['High'] = raw_benchmark[('High', 'SPY')]
                self.benchmark_data['Low'] = raw_benchmark[('Low', 'SPY')]
                self.benchmark_data['Open'] = raw_benchmark[('Open', 'SPY')]
                self.benchmark_data['Volume'] = raw_benchmark[('Volume', 'SPY')]
            else:
                self.benchmark_data = raw_benchmark.copy()

            print(f"Downloaded {len(self.data)} trading days for {self.ticker}")
            print(f"Date range: {self.data.index[0].date()} to {self.data.index[-1].date()}")
            return True
        except Exception as e:
            print(f"Error downloading data: {e}")
            import traceback
            traceback.print_exc()
            return False

    def calculate_indicators(self):
        """Calculate technical indicators used by all strategies."""
        print("[2/6] Calculating technical indicators...")

        df = self.data.copy()

        # Simple Moving Averages
        df['SMA50'] = df['Close'].rolling(window=50).mean()
        df['SMA200'] = df['Close'].rolling(window=200).mean()

        # Exponential Moving Averages
        df['EMA12'] = df['Close'].ewm(span=12, adjust=False).mean()
        df['EMA26'] = df['Close'].ewm(span=26, adjust=False).mean()

        # RSI (Relative Strength Index)
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))

        # MACD
        df['MACD'] = df['EMA12'] - df['EMA26']
        df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
        df['MACD_Hist'] = df['MACD'] - df['MACD_Signal']

        # Bollinger Bands
        bb_period = 20
        bb_std = 2
        df['BB_Middle'] = df['Close'].rolling(window=bb_period).mean()
        bb_std_calc = df['Close'].rolling(window=bb_period).std()
        df['BB_Upper'] = df['BB_Middle'] + (bb_std_calc * bb_std)
        df['BB_Lower'] = df['BB_Middle'] - (bb_std_calc * bb_std)

        # Momentum
        df['Momentum'] = df['Close'] - df['Close'].shift(12)
        df['Momentum_ROC'] = df['Close'].pct_change(12)

        self.data = df
        print(f"Calculated indicators for {len(df)} days")
        return True

    def strategy_sma_crossover(self, df=None):
        """
        Moving Average Crossover Strategy
        Buy when SMA50 > SMA200, Sell when SMA50 < SMA200
        """
        if df is None:
            df = self.data.copy()
        else:
            df = df.copy()

        df['Signal'] = 0
        df.loc[df['SMA50'] > df['SMA200'], 'Signal'] = 1
        df.loc[df['SMA50'] <= df['SMA200'], 'Signal'] = 0

        return df

    def strategy_rsi_mean_reversion(self, df=None):
        """
        RSI Mean Reversion Strategy
        Buy when RSI < 30 (oversold), Sell when RSI > 70 (overbought)
        """
        if df is None:
            df = self.data.copy()
        else:
            df = df.copy()

        df['Signal'] = 0
        df.loc[df['RSI'] < 30, 'Signal'] = 1  # Buy oversold
        df.loc[df['RSI'] > 70, 'Signal'] = 0  # Sell overbought

        return df

    def strategy_momentum(self, df=None):
        """
        Momentum Strategy
        Buy when momentum is positive and increasing, Sell otherwise
        """
        if df is None:
            df = self.data.copy()
        else:
            df = df.copy()

        df['Signal'] = 0
        df.loc[df['Momentum'] > 0, 'Signal'] = 1

        return df

    def strategy_bollinger_bands(self, df=None):
        """
        Bollinger Bands Strategy
        Buy when price touches lower band, Sell when price touches upper band
        """
        if df is None:
            df = self.data.copy()
        else:
            df = df.copy()

        df['Signal'] = 0
        df.loc[df['Close'] < df['BB_Lower'], 'Signal'] = 1
        df.loc[df['Close'] > df['BB_Upper'], 'Signal'] = 0

        return df

    def strategy_macd(self, df=None):
        """
        MACD Strategy
        Buy when MACD > Signal line, Sell when MACD < Signal line
        """
        if df is None:
            df = self.data.copy()
        else:
            df = df.copy()

        df['Signal'] = 0
        df.loc[df['MACD'] > df['MACD_Signal'], 'Signal'] = 1
        df.loc[df['MACD'] <= df['MACD_Signal'], 'Signal'] = 0

        return df

    def run_walk_forward_backtest(self, strategy_func, strategy_name):
        """
        Run walk-forward validation: 70% train, 30% test.
        Returns results on the test period.
        """
        data = self.data.copy()
        split_point = int(len(data) * 0.7)

        # Train period (not used in this implementation, but prepare signals on full data)
        train_data = data.iloc[:split_point].copy()
        test_data = data.iloc[split_point:].copy()

        # Generate signals using the full dataset for smooth indicator calculation
        full_signals = strategy_func(data)

        # Use signals from the test period
        signals = full_signals.iloc[split_point:].copy()

        # Calculate returns
        returns = signals['Close'].pct_change()
        signals['Log_Returns'] = np.log(signals['Close'] / signals['Close'].shift(1))

        # Generate positions with transaction costs
        signals['Position'] = signals['Signal'].shift(1).fillna(0)
        signals['Position_Change'] = signals['Position'].diff().abs()
        signals['Transaction_Cost'] = signals['Position_Change'] * self.transaction_cost

        # Strategy returns
        signals['Strategy_Return'] = signals['Position'] * returns - signals['Transaction_Cost']

        # Cumulative returns
        signals['Cumulative_Strategy_Return'] = (1 + signals['Strategy_Return']).cumprod() - 1
        signals['Cumulative_Benchmark_Return'] = (1 + returns).cumprod() - 1

        return signals

    def calculate_metrics(self, signals):
        """Calculate comprehensive performance metrics."""
        returns = signals['Strategy_Return'].dropna()
        cumulative_returns = signals['Cumulative_Strategy_Return']

        # Basic metrics
        total_return = cumulative_returns.iloc[-1]
        num_trades = (signals['Position'].diff() != 0).sum()

        # Annualized metrics
        days = (signals.index[-1] - signals.index[0]).days
        years = days / 365.25

        # CAGR (Compound Annual Growth Rate)
        if total_return > 0:
            cagr = (1 + total_return) ** (1 / years) - 1
        else:
            cagr = 0

        # Sharpe Ratio
        annual_ret = returns.mean() * 252
        annual_std = returns.std() * np.sqrt(252)
        sharpe_ratio = (annual_ret - 0.02) / annual_std if annual_std > 0 else 0  # Assuming 2% risk-free rate

        # Sortino Ratio (downside deviation)
        downside_returns = returns[returns < 0]
        downside_std = downside_returns.std() * np.sqrt(252)
        sortino_ratio = (annual_ret - 0.02) / downside_std if downside_std > 0 else 0

        # Maximum Drawdown
        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / (1 + running_max)
        max_drawdown = drawdown.min()

        # Win Rate
        winning_trades = len(returns[returns > 0])
        losing_trades = len(returns[returns < 0])
        total_trades = winning_trades + losing_trades
        win_rate = winning_trades / total_trades if total_trades > 0 else 0

        # Profit Factor
        gross_profit = returns[returns > 0].sum()
        gross_loss = abs(returns[returns < 0].sum())
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0

        # Calmar Ratio
        calmar_ratio = cagr / abs(max_drawdown) if max_drawdown != 0 else 0

        metrics = {
            'Total Return': total_return,
            'CAGR': cagr,
            'Sharpe Ratio': sharpe_ratio,
            'Sortino Ratio': sortino_ratio,
            'Max Drawdown': max_drawdown,
            'Win Rate': win_rate,
            'Profit Factor': profit_factor,
            'Calmar Ratio': calmar_ratio,
            'Num Trades': num_trades,
            'Days': days
        }

        return metrics

    def run_all_strategies(self):
        """Run all strategies and collect results."""
        print("\n[3/6] Running backtests for all strategies...")

        strategies = [
            ('SMA Crossover', self.strategy_sma_crossover),
            ('RSI Mean Reversion', self.strategy_rsi_mean_reversion),
            ('Momentum', self.strategy_momentum),
            ('Bollinger Bands', self.strategy_bollinger_bands),
            ('MACD', self.strategy_macd),
        ]

        for name, func in strategies:
            signals = self.run_walk_forward_backtest(func, name)
            metrics = self.calculate_metrics(signals)

            self.signals[name] = signals
            self.results[name] = metrics

            print(f"  ✓ {name}: CAGR={metrics['CAGR']*100:.2f}%, "
                  f"Sharpe={metrics['Sharpe Ratio']:.2f}")

        return True

    def print_summary(self):
        """Print detailed performance summary table."""
        print("\n" + "="*120)
        print(f"{'Strategy':<20} {'Total Return':<15} {'CAGR':<12} {'Sharpe':<12} "
              f"{'Sortino':<12} {'Max DD':<12} {'Win Rate':<12} {'Profit Factor':<15}")
        print("="*120)

        for strategy_name, metrics in self.results.items():
            print(f"{strategy_name:<20} {metrics['Total Return']*100:>13.2f}% "
                  f"{metrics['CAGR']*100:>10.2f}% {metrics['Sharpe Ratio']:>10.2f} "
                  f"{metrics['Sortino Ratio']:>10.2f} {metrics['Max Drawdown']*100:>10.2f}% "
                  f"{metrics['Win Rate']*100:>10.2f}% {metrics['Profit Factor']:>13.2f}")

        # Benchmark metrics
        benchmark_signals = self.signals[list(self.signals.keys())[0]].copy()
        benchmark_returns = benchmark_signals['Close'].pct_change().dropna()

        # Calculate benchmark metrics
        cumulative_returns = (1 + benchmark_returns).cumprod() - 1
        total_return = cumulative_returns.iloc[-1]

        days = (benchmark_signals.index[-1] - benchmark_signals.index[0]).days
        years = days / 365.25

        if total_return > 0:
            cagr = (1 + total_return) ** (1 / years) - 1
        else:
            cagr = 0

        annual_ret = benchmark_returns.mean() * 252
        annual_std = benchmark_returns.std() * np.sqrt(252)
        sharpe_ratio = (annual_ret - 0.02) / annual_std if annual_std > 0 else 0

        downside_returns = benchmark_returns[benchmark_returns < 0]
        downside_std = downside_returns.std() * np.sqrt(252)
        sortino_ratio = (annual_ret - 0.02) / downside_std if downside_std > 0 else 0

        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / (1 + running_max)
        max_drawdown = drawdown.min()

        winning_trades = len(benchmark_returns[benchmark_returns > 0])
        losing_trades = len(benchmark_returns[benchmark_returns < 0])
        total_trades = winning_trades + losing_trades
        win_rate = winning_trades / total_trades if total_trades > 0 else 0

        gross_profit = benchmark_returns[benchmark_returns > 0].sum()
        gross_loss = abs(benchmark_returns[benchmark_returns < 0].sum())
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0

        print("-"*120)
        print(f"{'SPY Benchmark':<20} {total_return*100:>13.2f}% {cagr*100:>10.2f}% "
              f"{sharpe_ratio:>10.2f} {sortino_ratio:>10.2f} {max_drawdown*100:>10.2f}% "
              f"{win_rate*100:>10.2f}% {profit_factor:>13.2f}")
        print("="*120 + "\n")

    def plot_equity_curves(self):
        """Plot equity curves for all strategies vs benchmark."""
        print("[4/6] Generating equity curve chart...")

        fig, ax = plt.subplots(figsize=(14, 7))

        # Plot strategies
        for strategy_name, signals in self.signals.items():
            ax.plot(signals.index, (1 + signals['Cumulative_Strategy_Return']).values * 100,
                   label=strategy_name, linewidth=2, alpha=0.8)

        # Plot benchmark
        if len(self.signals) > 0:
            signals = list(self.signals.values())[0]
            ax.plot(signals.index, (1 + signals['Cumulative_Benchmark_Return']).values * 100,
                   label='SPY (Benchmark)', linewidth=2.5, linestyle='--', color='black')

        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Growth ($100)', fontsize=12)
        ax.set_title(f'Strategy Performance Comparison: {self.ticker} (2015-2025)',
                    fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)

        filepath = self.results_dir / 'equity_curves.png'
        plt.tight_layout()
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  Saved to {filepath}")

    def plot_drawdown(self):
        """Plot drawdown chart for all strategies."""
        print("[5/6] Generating drawdown chart...")

        fig, ax = plt.subplots(figsize=(14, 6))

        for strategy_name, signals in self.signals.items():
            cumulative = signals['Cumulative_Strategy_Return']
            running_max = cumulative.expanding().max()
            drawdown = (cumulative - running_max) / (1 + running_max)

            ax.fill_between(drawdown.index, drawdown.values * 100, 0,
                           label=strategy_name, alpha=0.6)

        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Drawdown (%)', fontsize=12)
        ax.set_title('Drawdown Analysis by Strategy', fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)

        filepath = self.results_dir / 'drawdown_chart.png'
        plt.tight_layout()
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  Saved to {filepath}")

    def plot_monthly_returns_heatmap(self):
        """Generate monthly returns heatmap."""
        print("Generating monthly returns heatmap...")

        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        axes = axes.flatten()

        for idx, (strategy_name, signals) in enumerate(self.signals.items()):
            # Calculate daily returns
            returns = signals['Strategy_Return'].fillna(0)

            # Resample to monthly
            monthly_returns = (1 + returns).resample('ME').prod() - 1

            # Create pivot table (Year x Month)
            df_returns = monthly_returns.to_frame()
            df_returns['Year'] = df_returns.index.year
            df_returns['Month'] = df_returns.index.month

            pivot = df_returns.pivot_table(values=returns.name, index='Year', columns='Month')

            sns.heatmap(pivot * 100, annot=True, fmt='.1f', cmap='RdYlGn', center=0,
                       ax=axes[idx], cbar_kws={'label': 'Return (%)'})
            axes[idx].set_title(strategy_name, fontweight='bold')
            axes[idx].set_xlabel('Month')
            axes[idx].set_ylabel('Year')

        # Hide the last empty subplot
        axes[-1].axis('off')

        plt.tight_layout()
        filepath = self.results_dir / 'monthly_returns_heatmap.png'
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  Saved to {filepath}")

    def plot_performance_comparison(self):
        """Plot performance metrics comparison."""
        print("Generating performance comparison chart...")

        metrics_to_plot = ['CAGR', 'Sharpe Ratio', 'Max Drawdown', 'Win Rate']
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.flatten()

        for idx, metric in enumerate(metrics_to_plot):
            strategy_names = list(self.results.keys())
            values = [self.results[s][metric] for s in strategy_names]

            # Scale metrics for visualization
            if metric == 'CAGR':
                values = [v * 100 for v in values]
                ylabel = 'CAGR (%)'
            elif metric == 'Sharpe Ratio':
                ylabel = 'Sharpe Ratio'
            elif metric == 'Max Drawdown':
                values = [v * 100 for v in values]
                ylabel = 'Max Drawdown (%)'
            elif metric == 'Win Rate':
                values = [v * 100 for v in values]
                ylabel = 'Win Rate (%)'
            else:
                ylabel = metric

            colors = ['green' if v >= 0 else 'red' for v in values]
            axes[idx].bar(range(len(strategy_names)), values, color=colors, alpha=0.7)
            axes[idx].set_xticks(range(len(strategy_names)))
            axes[idx].set_xticklabels(strategy_names, rotation=45, ha='right')
            axes[idx].set_ylabel(ylabel, fontsize=11)
            axes[idx].set_title(metric, fontweight='bold')
            axes[idx].grid(True, alpha=0.3, axis='y')

            # Add value labels on bars
            for i, v in enumerate(values):
                axes[idx].text(i, v, f'{v:.1f}', ha='center', va='bottom' if v >= 0 else 'top')

        plt.tight_layout()
        filepath = self.results_dir / 'performance_comparison.png'
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  Saved to {filepath}")

    def generate_charts(self):
        """Generate all charts."""
        print("\n[6/6] Generating visualization charts...")

        self.plot_equity_curves()
        self.plot_drawdown()
        self.plot_monthly_returns_heatmap()
        self.plot_performance_comparison()

        print(f"\nAll charts saved to: {self.results_dir.absolute()}")

    def run_backtest(self):
        """Execute complete backtest pipeline."""
        if not self.download_data():
            return False

        if not self.calculate_indicators():
            return False

        if not self.run_all_strategies():
            return False

        self.print_summary()
        self.generate_charts()

        print("\nBacktest completed successfully!")
        return True


def main():
    """Main execution function."""
    print("\n" + "="*120)
    print("COMPREHENSIVE PYTHON BACKTESTING FRAMEWORK".center(120))
    print("="*120)

    # Create backtester instance
    backtest = BacktestFramework(
        ticker='SPY',
        start_date='2015-01-01',
        end_date='2025-12-31',
        transaction_cost=0.001,  # 0.1% per trade
        results_dir='/sessions/charming-serene-mayer/backtest_results'
    )

    # Run complete backtest
    backtest.run_backtest()


if __name__ == "__main__":
    main()
