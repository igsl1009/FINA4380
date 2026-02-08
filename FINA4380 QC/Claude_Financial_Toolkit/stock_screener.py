"""
Stock Screener and Strategy Testing Tool

A comprehensive stock screening and backtesting framework that:
1. Screens stocks based on technical and fundamental criteria
2. Ranks stocks by composite score
3. Tests multiple trading strategies
4. Compares performance against benchmark
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, Dict, List
from dataclasses import dataclass

warnings.filterwarnings('ignore')

# Configure plotting style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 10


# Top 100 stocks by market cap (as of 2024)
STOCK_UNIVERSE = [
    'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'TSLA', 'META', 'BRK.B', 'JNJ', 'V',
    'WMT', 'JPM', 'PG', 'MA', 'AVGO', 'HD', 'COST', 'ABBV', 'LLY', 'MRK',
    'NFLX', 'KO', 'PEP', 'CVX', 'XOM', 'MCD', 'IBM', 'NKE', 'CRM', 'BA',
    'INTC', 'MMC', 'CSCO', 'HON', 'CAT', 'TXN', 'PM', 'AMD', 'PYPL', 'GE',
    'ADBE', 'AMGX', 'QCOM', 'ELEC', 'AMT', 'UNP', 'ACN', 'INTU', 'ISRG', 'GS',
    'CTAS', 'SO', 'LMT', 'NOW', 'AMAT', 'VRTX', 'ANET', 'BKNG', 'SNPS', 'LOW',
    'CME', 'ADI', 'CB', 'MSCI', 'SGEN', 'CMG', 'CL', 'LRCX', 'MU', 'CDNS',
    'ODFL', 'KLAC', 'ENPH', 'DXCM', 'EQIX', 'MCHP', 'MAR', 'CRWD', 'MSTR', 'GILD',
    'PCAR', 'APH', 'CPRT', 'RSG', 'FTNT', 'ZBRA', 'NXPI', 'TEAM', 'ROP', 'AZO'
]


@dataclass
class ScreeningCriteria:
    """Parameters for stock screening"""
    min_price_sma_ratio: float = 1.0  # Price above 200-day SMA
    min_rsi: float = 30
    max_rsi: float = 70
    min_market_cap: float = 10e9  # $10 billion
    min_volume: float = 1e6  # 1 million shares
    min_eps_growth: float = 0.0  # Positive earnings growth (if available)


@dataclass
class StrategyMetrics:
    """Performance metrics for a strategy"""
    name: str
    sharpe_ratio: float
    max_drawdown: float
    cagr: float
    win_rate: float
    total_return: float
    annual_volatility: float
    calmar_ratio: float


class StockScreener:
    """Screen and rank stocks based on multiple criteria"""

    def __init__(self, criteria: ScreeningCriteria = None):
        self.criteria = criteria or ScreeningCriteria()
        self.screened_stocks = []
        self.stock_data = {}
        self.rankings = None

    def download_stock_data(self, tickers: List[str], start_date: str, end_date: str) -> None:
        """Download historical data for stocks"""
        print(f"Downloading data for {len(tickers)} stocks from {start_date} to {end_date}...")

        for ticker in tickers:
            try:
                data = yf.download(ticker, start=start_date, end=end_date, progress=False)
                if data is not None and len(data) > 0:
                    self.stock_data[ticker] = data
                else:
                    print(f"  Warning: No data for {ticker}")
            except Exception as e:
                print(f"  Error downloading {ticker}: {e}")

        print(f"Successfully downloaded data for {len(self.stock_data)} stocks\n")

    def calculate_indicators(self, data: pd.DataFrame) -> Dict:
        """Calculate technical and value indicators"""
        indicators = {}

        # Moving averages
        data['SMA_200'] = data['Close'].rolling(window=200).mean()
        data['SMA_50'] = data['Close'].rolling(window=50).mean()

        # RSI
        delta = data['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        data['RSI'] = 100 - (100 / (1 + rs))

        # Volume (average daily volume)
        data['Volume_MA'] = data['Volume'].rolling(window=20).mean()

        # Returns for momentum
        data['Return_6M'] = data['Close'].pct_change(126)  # ~6 months
        data['Return_1Y'] = data['Close'].pct_change(252)  # ~1 year

        latest = data.iloc[-1]
        indicators['price'] = latest['Close']
        indicators['sma_200'] = latest['SMA_200']
        indicators['sma_50'] = latest['SMA_50']
        indicators['rsi'] = latest['RSI']
        indicators['volume_ma'] = latest['Volume_MA']
        indicators['return_6m'] = latest['Return_6M']
        indicators['return_1y'] = latest['Return_1Y']

        return indicators

    def get_stock_info(self, ticker: str) -> Dict:
        """Get fundamental data from yfinance"""
        try:
            info = yf.Ticker(ticker).info
            return {
                'market_cap': info.get('marketCap', 0),
                'pe_ratio': info.get('trailingPE', None),
                'earnings_growth': info.get('earningsGrowth', 0),
                'sector': info.get('sector', 'Unknown'),
                'industry': info.get('industry', 'Unknown'),
            }
        except Exception as e:
            print(f"  Error fetching info for {ticker}: {e}")
            return {
                'market_cap': 0,
                'pe_ratio': None,
                'earnings_growth': 0,
                'sector': 'Unknown',
                'industry': 'Unknown',
            }

    def screen_stocks(self) -> pd.DataFrame:
        """Screen stocks based on criteria"""
        print("Screening stocks...\n")

        results = []

        for ticker, data in self.stock_data.items():
            try:
                indicators = self.calculate_indicators(data)
                info = self.get_stock_info(ticker)

                # Apply screening criteria
                price = indicators['price']
                sma_200 = indicators['sma_200']
                rsi = indicators['rsi']
                volume = indicators['volume_ma']
                market_cap = info['market_cap']

                # Check all criteria
                if pd.isna(sma_200) or pd.isna(rsi):
                    continue

                if price < sma_200 * self.criteria.min_price_sma_ratio:
                    continue

                if not (self.criteria.min_rsi <= rsi <= self.criteria.max_rsi):
                    continue

                if market_cap < self.criteria.min_market_cap:
                    continue

                if volume < self.criteria.min_volume:
                    continue

                # Calculate composite score
                momentum_score = (indicators['return_6m'] or 0) * 100
                rsi_score = (rsi - 30) / 40 * 100  # Normalized to 100
                price_to_sma = (price / sma_200) * 100  # Higher is more bullish
                pe_score = 100 if info['pe_ratio'] is None else min(100, 200 / (info['pe_ratio'] + 1))

                composite_score = (
                    momentum_score * 0.4 +
                    rsi_score * 0.2 +
                    price_to_sma * 0.2 +
                    pe_score * 0.2
                )

                results.append({
                    'Ticker': ticker,
                    'Price': round(price, 2),
                    'SMA_200': round(sma_200, 2),
                    'RSI': round(rsi, 2),
                    'Volume': round(volume / 1e6, 2),
                    'Market_Cap_B': round(market_cap / 1e9, 1),
                    'PE_Ratio': round(info['pe_ratio'], 2) if info['pe_ratio'] else None,
                    'Return_6M': round((indicators['return_6m'] or 0) * 100, 2),
                    'Return_1Y': round((indicators['return_1y'] or 0) * 100, 2),
                    'Sector': info['sector'],
                    'Industry': info['industry'],
                    'Score': round(composite_score, 2),
                })

            except Exception as e:
                print(f"  Error screening {ticker}: {e}")
                continue

        self.rankings = pd.DataFrame(results).sort_values('Score', ascending=False).reset_index(drop=True)

        print(f"Screened {len(self.rankings)} stocks passed all criteria\n")

        return self.rankings

    def get_top_stocks(self, n: int = 10) -> List[str]:
        """Get top N screened stocks"""
        if self.rankings is None:
            raise ValueError("Must run screen_stocks() first")
        return self.rankings.head(n)['Ticker'].tolist()

    def print_rankings(self, n: int = 20):
        """Print top N ranked stocks"""
        if self.rankings is None:
            raise ValueError("Must run screen_stocks() first")

        print("=" * 120)
        print("TOP SCREENED STOCKS (by composite score)")
        print("=" * 120)

        display_cols = ['Ticker', 'Price', 'RSI', 'Return_6M', 'Return_1Y', 'PE_Ratio', 'Market_Cap_B', 'Score']
        print(self.rankings[display_cols].head(n).to_string(index=False))
        print("\n")


class StrategyTester:
    """Test trading strategies on screened stocks"""

    def __init__(self, benchmark_ticker: str = 'SPY'):
        self.benchmark_ticker = benchmark_ticker
        self.results = {}
        self.equity_curves = {}

    def download_benchmark(self, start_date: str, end_date: str) -> pd.DataFrame:
        """Download benchmark data"""
        print(f"Downloading {self.benchmark_ticker} benchmark data...")
        benchmark_data = yf.download(self.benchmark_ticker, start=start_date, end=end_date, progress=False)
        return benchmark_data['Adj Close']

    def download_strategy_data(self, tickers: List[str], start_date: str, end_date: str) -> pd.DataFrame:
        """Download adjusted close prices for strategy tickers"""
        data = yf.download(tickers, start=start_date, end=end_date, progress=False)['Adj Close']
        return data.dropna()

    def test_equal_weight_strategy(self, stocks: List[str], start_date: str, end_date: str) -> Tuple[pd.Series, Dict]:
        """Test equal-weight rebalanced portfolio"""
        print(f"  Testing Equal-Weight Strategy ({len(stocks)} stocks, monthly rebalance)...")

        price_data = self.download_strategy_data(stocks, start_date, end_date)

        # Monthly rebalancing dates
        dates = price_data.index
        weights = pd.DataFrame(0.0, index=dates, columns=price_data.columns)

        # Rebalance monthly (first trading day of month)
        rebalance_dates = dates[dates.month != dates.shift(1).month]

        for rebalance_date in rebalance_dates:
            weights.loc[rebalance_date:] = 1.0 / len(stocks)

        weights = weights.fillna(method='ffill')

        # Calculate returns
        returns = price_data.pct_change()
        weighted_returns = (returns * weights).sum(axis=1)
        equity_curve = (1 + weighted_returns).cumprod()

        return equity_curve, self._calculate_metrics('Equal-Weight', equity_curve)

    def test_momentum_strategy(self, stocks: List[str], start_date: str, end_date: str) -> Tuple[pd.Series, Dict]:
        """Test momentum strategy (top 10 by 6-month return, quarterly rebalance)"""
        print(f"  Testing Momentum Strategy ({len(stocks)} stocks, quarterly rebalance)...")

        price_data = self.download_strategy_data(stocks, start_date, end_date)

        # Quarterly rebalancing
        dates = price_data.index
        rebalance_dates = [dates[0]] + [d for d in dates if d.month in [3, 6, 9, 12] and d.day <= 7]

        equity_curve = pd.Series(1.0, index=dates)

        for i, rebalance_date in enumerate(rebalance_dates[:-1]):
            next_rebalance = rebalance_dates[i + 1]

            # Get 6-month returns at rebalance date
            lookback_start = rebalance_date - timedelta(days=180)
            if lookback_start < dates[0]:
                lookback_start = dates[0]

            try:
                returns_6m = (price_data.loc[rebalance_date] / price_data.loc[lookback_start]) - 1
                top_momentum = returns_6m.nlargest(min(10, len(stocks))).index.tolist()

                # Hold these stocks until next rebalance
                period_returns = price_data.loc[rebalance_date:next_rebalance, top_momentum].pct_change()
                weighted_returns = period_returns.mean(axis=1)

                period_equity = (1 + weighted_returns).cumprod()
                equity_curve.loc[rebalance_date:next_rebalance] = equity_curve.loc[rebalance_date] * period_equity
            except Exception as e:
                continue

        equity_curve = equity_curve.fillna(method='ffill')
        return equity_curve, self._calculate_metrics('Momentum', equity_curve)

    def test_value_strategy(self, rankings_df: pd.DataFrame, start_date: str, end_date: str) -> Tuple[pd.Series, Dict]:
        """Test value strategy (lowest P/E ratio, quarterly rebalance)"""
        print(f"  Testing Value Strategy (lowest P/E, quarterly rebalance)...")

        # Get stocks with valid PE ratios, sorted by lowest PE
        valid_pe = rankings_df[rankings_df['PE_Ratio'].notna()].sort_values('PE_Ratio')
        stocks = valid_pe.head(min(10, len(valid_pe)))['Ticker'].tolist()

        if len(stocks) < 5:
            print(f"    Warning: Only {len(stocks)} stocks with valid PE ratios, using available stocks")

        price_data = self.download_strategy_data(stocks, start_date, end_date)

        # Quarterly rebalancing
        dates = price_data.index
        rebalance_dates = [dates[0]] + [d for d in dates if d.month in [3, 6, 9, 12] and d.day <= 7]

        equity_curve = pd.Series(1.0, index=dates)

        for i, rebalance_date in enumerate(rebalance_dates[:-1]):
            next_rebalance = rebalance_dates[i + 1]

            try:
                period_returns = price_data.loc[rebalance_date:next_rebalance].pct_change()
                weighted_returns = period_returns.mean(axis=1)

                period_equity = (1 + weighted_returns).cumprod()
                equity_curve.loc[rebalance_date:next_rebalance] = equity_curve.loc[rebalance_date] * period_equity
            except Exception as e:
                continue

        equity_curve = equity_curve.fillna(method='ffill')
        return equity_curve, self._calculate_metrics('Value (Low P/E)', equity_curve)

    def _calculate_metrics(self, strategy_name: str, equity_curve: pd.Series) -> StrategyMetrics:
        """Calculate performance metrics"""
        returns = equity_curve.pct_change().dropna()

        # Sharpe Ratio (assuming 252 trading days)
        sharpe = returns.mean() / returns.std() * np.sqrt(252) if returns.std() > 0 else 0

        # Max Drawdown
        cummax = equity_curve.expanding().max()
        drawdown = (equity_curve - cummax) / cummax
        max_dd = drawdown.min()

        # CAGR
        total_return = (equity_curve.iloc[-1] / equity_curve.iloc[0]) - 1
        days = (equity_curve.index[-1] - equity_curve.index[0]).days
        cagr = (1 + total_return) ** (365 / days) - 1 if days > 0 else 0

        # Win Rate
        win_rate = (returns > 0).sum() / len(returns) if len(returns) > 0 else 0

        # Calmar Ratio
        calmar = cagr / abs(max_dd) if max_dd != 0 else 0

        return StrategyMetrics(
            name=strategy_name,
            sharpe_ratio=sharpe,
            max_drawdown=max_dd,
            cagr=cagr,
            win_rate=win_rate,
            total_return=total_return,
            annual_volatility=returns.std() * np.sqrt(252),
            calmar_ratio=calmar,
        )

    def print_results(self):
        """Print strategy comparison"""
        print("=" * 100)
        print("STRATEGY PERFORMANCE COMPARISON (2020-2025)")
        print("=" * 100)

        results_data = []
        for name, metrics in self.results.items():
            results_data.append({
                'Strategy': name,
                'Total Return %': round(metrics.total_return * 100, 2),
                'CAGR %': round(metrics.cagr * 100, 2),
                'Sharpe': round(metrics.sharpe_ratio, 2),
                'Max DD %': round(metrics.max_drawdown * 100, 2),
                'Win Rate %': round(metrics.win_rate * 100, 2),
                'Vol %': round(metrics.annual_volatility * 100, 2),
                'Calmar': round(metrics.calmar_ratio, 2),
            })

        results_df = pd.DataFrame(results_data).sort_values('Sharpe', ascending=False)
        print(results_df.to_string(index=False))
        print("\n")

    def plot_equity_curves(self, output_dir: str):
        """Plot strategy equity curves"""
        print("Generating equity curve chart...")

        plt.figure(figsize=(14, 8))
        for strategy_name, equity_curve in self.equity_curves.items():
            plt.plot(equity_curve.index, equity_curve.values, label=strategy_name, linewidth=2)

        plt.title('Strategy Performance Comparison (Equity Curves)', fontsize=14, fontweight='bold')
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Cumulative Return', fontsize=12)
        plt.legend(fontsize=11, loc='best')
        plt.grid(True, alpha=0.3)

        output_path = os.path.join(output_dir, 'strategy_comparison.png')
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved to {output_path}")
        plt.close()


def plot_top_stocks(screener: StockScreener, output_dir: str):
    """Plot top 10 stocks bar chart"""
    print("Generating top stocks chart...")

    top_stocks = screener.rankings.head(10)

    plt.figure(figsize=(12, 6))
    bars = plt.barh(top_stocks['Ticker'], top_stocks['Score'], color='steelblue')

    # Color code by score
    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(bars)))
    for bar, color in zip(bars, colors):
        bar.set_color(color)

    plt.xlabel('Composite Score', fontsize=12)
    plt.title('Top 10 Screened Stocks', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()

    for i, (ticker, score) in enumerate(zip(top_stocks['Ticker'], top_stocks['Score'])):
        plt.text(score + 1, i, f'{score:.1f}', va='center', fontsize=10)

    plt.tight_layout()
    output_path = os.path.join(output_dir, 'top_stocks.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved to {output_path}")
    plt.close()


def plot_sector_distribution(screener: StockScreener, output_dir: str):
    """Plot sector distribution pie chart"""
    print("Generating sector distribution chart...")

    top_stocks = screener.rankings.head(10)
    sector_counts = top_stocks['Sector'].value_counts()

    plt.figure(figsize=(10, 8))
    colors = plt.cm.Set3(np.linspace(0, 1, len(sector_counts)))
    wedges, texts, autotexts = plt.pie(
        sector_counts.values,
        labels=sector_counts.index,
        autopct='%1.1f%%',
        colors=colors,
        startangle=90
    )

    plt.title('Sector Distribution (Top 10 Screened Stocks)', fontsize=14, fontweight='bold')

    for autotext in autotexts:
        autotext.set_color('black')
        autotext.set_fontsize(10)
        autotext.set_fontweight('bold')

    plt.tight_layout()
    output_path = os.path.join(output_dir, 'sector_distribution.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved to {output_path}")
    plt.close()


def main():
    """Run full stock screening and strategy testing"""

    # Setup
    output_dir = '/sessions/charming-serene-mayer/screener_results'
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    start_date = '2020-01-01'
    end_date = '2025-01-31'

    print("\n" + "=" * 100)
    print("STOCK SCREENER AND STRATEGY TESTER")
    print("=" * 100 + "\n")

    # Phase 1: Screen stocks
    print("PHASE 1: STOCK SCREENING")
    print("-" * 100)
    screener = StockScreener()
    screener.download_stock_data(STOCK_UNIVERSE, start_date, end_date)
    screener.screen_stocks()
    screener.print_rankings(n=20)

    # Phase 2: Test strategies
    print("PHASE 2: STRATEGY TESTING")
    print("-" * 100)

    top_stocks = screener.get_top_stocks(n=50)  # Use top 50 for broader strategy universe

    tester = StrategyTester()

    # Test strategies
    print("Testing strategies on top 50 screened stocks...\n")

    eq1, metrics1 = tester.test_equal_weight_strategy(top_stocks, start_date, end_date)
    tester.equity_curves['Equal-Weight'] = eq1
    tester.results['Equal-Weight'] = metrics1

    eq2, metrics2 = tester.test_momentum_strategy(top_stocks, start_date, end_date)
    tester.equity_curves['Momentum (6M)'] = eq2
    tester.results['Momentum (6M)'] = metrics2

    eq3, metrics3 = tester.test_value_strategy(screener.rankings, start_date, end_date)
    tester.equity_curves['Value (Low P/E)'] = eq3
    tester.results['Value (Low P/E)'] = metrics3

    # Add benchmark
    benchmark = tester.download_benchmark(start_date, end_date)
    tester.equity_curves['SPY (Benchmark)'] = benchmark / benchmark.iloc[0]
    benchmark_metrics = tester._calculate_metrics('SPY (Benchmark)', tester.equity_curves['SPY (Benchmark)'])
    tester.results['SPY (Benchmark)'] = benchmark_metrics

    print()
    tester.print_results()

    # Phase 3: Generate visualizations
    print("PHASE 3: GENERATING VISUALIZATIONS")
    print("-" * 100)
    plot_top_stocks(screener, output_dir)
    plot_sector_distribution(screener, output_dir)
    tester.plot_equity_curves(output_dir)

    print("\n" + "=" * 100)
    print(f"Analysis complete! Results saved to {output_dir}")
    print("=" * 100 + "\n")

    # Save results to CSV
    screener.rankings.to_csv(os.path.join(output_dir, 'screened_stocks.csv'), index=False)
    print(f"Screened stocks saved to {output_dir}/screened_stocks.csv")


if __name__ == "__main__":
    main()
