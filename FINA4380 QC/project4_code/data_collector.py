"""
Data collector module for pulling financial time series data.

Collects OHLCV data from yfinance and macroeconomic data from FRED.
Includes error handling, rate limiting, and caching mechanisms.
"""

import logging
import os
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import pandas as pd
import yfinance as yf
from pandas_datareader import data as pdr

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DataCollector:
    """Collects financial data from multiple sources."""

    def __init__(self, data_dir: str = "data", max_retries: int = 3):
        """
        Initialize the data collector.

        Args:
            data_dir: Directory to store collected data
            max_retries: Maximum number of retries for failed requests
        """
        self.data_dir = data_dir
        self.max_retries = max_retries
        os.makedirs(data_dir, exist_ok=True)

    def _rate_limit(self, delay: float = 0.2) -> None:
        """Apply rate limiting to avoid overwhelming APIs."""
        time.sleep(delay)

    def collect_stock_data(
        self,
        symbols: List[str],
        start_date: str,
        end_date: str,
        interval: str = "1d",
    ) -> Dict[str, pd.DataFrame]:
        """
        Collect OHLCV data for multiple symbols using yfinance.

        Args:
            symbols: List of ticker symbols
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            interval: Data interval ('1d', '1h', etc.)

        Returns:
            Dictionary mapping symbols to DataFrames
        """
        logger.info(f"Collecting data for {len(symbols)} symbols from {start_date} to {end_date}")

        data_dict = {}

        for i, symbol in enumerate(symbols):
            for attempt in range(self.max_retries):
                try:
                    logger.info(f"Collecting {symbol} ({i+1}/{len(symbols)})")
                    df = yf.download(
                        symbol,
                        start=start_date,
                        end=end_date,
                        interval=interval,
                        progress=False
                    )

                    if df.empty:
                        logger.warning(f"No data found for {symbol}")
                        continue

                    # Ensure DatetimeIndex
                    if not isinstance(df.index, pd.DatetimeIndex):
                        df.index = pd.to_datetime(df.index)

                    # Sort by date
                    df = df.sort_index()

                    # Handle MultiIndex columns (from downloading multiple symbols)
                    if isinstance(df.columns, pd.MultiIndex):
                        # If MultiIndex, extract just this symbol's data
                        if symbol in df.columns.get_level_values(0):
                            df = df[symbol]

                    # Rename columns to lowercase
                    if isinstance(df.columns, pd.Index):
                        df.columns = df.columns.str.lower()

                    data_dict[symbol] = df
                    logger.info(f"✓ {symbol}: {len(df)} records")
                    self._rate_limit()
                    break

                except Exception as e:
                    logger.warning(f"Attempt {attempt+1} failed for {symbol}: {str(e)}")
                    if attempt == self.max_retries - 1:
                        logger.error(f"Failed to collect data for {symbol} after {self.max_retries} attempts")
                    else:
                        time.sleep(2 ** attempt)

        logger.info(f"Successfully collected data for {len(data_dict)} symbols")
        return data_dict

    def collect_macro_data(
        self,
        series_ids: Dict[str, str],
        start_date: str,
        end_date: str,
    ) -> Dict[str, pd.Series]:
        """
        Collect macroeconomic data from FRED.

        Args:
            series_ids: Dictionary mapping variable names to FRED series IDs
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)

        Returns:
            Dictionary mapping variable names to Series
        """
        logger.info(f"Collecting macro data from FRED for {len(series_ids)} series")

        macro_data = {}
        start = pd.to_datetime(start_date)
        end = pd.to_datetime(end_date)

        for name, series_id in series_ids.items():
            for attempt in range(self.max_retries):
                try:
                    logger.info(f"Collecting {name} ({series_id})")
                    data = pdr.get_data_fred(series_id, start=start, end=end)
                    if not data.empty:
                        macro_data[name] = data.squeeze()
                        logger.info(f"✓ {name}: {len(data)} records")
                    self._rate_limit()
                    break
                except Exception as e:
                    logger.warning(f"Attempt {attempt+1} failed for {name}: {str(e)}")
                    if attempt == self.max_retries - 1:
                        logger.error(f"Failed to collect {name}")
                    else:
                        time.sleep(2 ** attempt)

        logger.info(f"Successfully collected {len(macro_data)} macro series")
        return macro_data

    def save_data(self, data_dict: Dict[str, pd.DataFrame], prefix: str = "") -> None:
        """
        Save data to CSV files.

        Args:
            data_dict: Dictionary mapping names to DataFrames
            prefix: Prefix for file names
        """
        for name, df in data_dict.items():
            filename = os.path.join(self.data_dir, f"{prefix}{name}.csv")
            df.to_csv(filename)
            logger.info(f"Saved {name} to {filename}")

    def load_data(self, prefix: str = "") -> Dict[str, pd.DataFrame]:
        """
        Load data from CSV files.

        Args:
            prefix: Prefix for file names

        Returns:
            Dictionary mapping names to DataFrames
        """
        data_dict = {}

        if not os.path.exists(self.data_dir):
            logger.warning(f"Data directory {self.data_dir} does not exist")
            return data_dict

        for filename in os.listdir(self.data_dir):
            if filename.startswith(prefix) and filename.endswith(".csv"):
                filepath = os.path.join(self.data_dir, filename)
                name = filename.replace(prefix, "").replace(".csv", "")
                df = pd.read_csv(filepath, index_col=0, parse_dates=True)
                data_dict[name] = df

        logger.info(f"Loaded {len(data_dict)} datasets from {self.data_dir}")
        return data_dict


def get_sector_stocks() -> Dict[str, List[str]]:
    """
    Get representative stocks from each S&P 500 sector ETF.

    Returns:
        Dictionary mapping sector names to lists of stock symbols
    """
    return {
        "financials": ["JPM", "BAC", "WFC", "GS", "MS"],
        "energy": ["XOM", "CVX", "COP", "EOG", "MPC"],
        "technology": ["MSFT", "AAPL", "NVDA", "GOOGL", "META"],
        "healthcare": ["JNJ", "UNH", "PFE", "MRNA", "LLY"],
        "utilities": ["NEE", "DUK", "SO", "D", "EXC"],
        "consumer_staples": ["PG", "KO", "MO", "WMT", "PEP"],
        "industrials": ["BA", "CAT", "GE", "MMM", "ETN"],
        "materials": ["NEM", "FCX", "DD", "ALB", "APD"],
        "real_estate": ["CCI", "PLD", "EQIX", "DLR", "PSA"],
        "consumer_discretionary": ["AMZN", "HD", "MCD", "BKKING", "NKE"],
        "communication": ["VZ", "T", "CMCSA", "DIS", "TMUS"],
    }


def main() -> None:
    """Main function to orchestrate data collection."""

    logger.info("=" * 80)
    logger.info("STARTING DATA COLLECTION")
    logger.info("=" * 80)

    # Setup
    collector = DataCollector(data_dir="data")

    # Define date range (5 years of data)
    end_date = datetime.now().strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=5*365)).strftime("%Y-%m-%d")

    logger.info(f"Data period: {start_date} to {end_date}")

    # 1. Collect stock data
    logger.info("\n" + "=" * 80)
    logger.info("PHASE 1: COLLECTING STOCK DATA")
    logger.info("=" * 80)

    # Get all sector stocks
    sector_stocks = get_sector_stocks()
    all_stocks = []
    for stocks in sector_stocks.values():
        all_stocks.extend(stocks)

    # Add major indices and ETFs
    all_stocks.extend(["SPY", "QQQ", "DIA", "IWM"])  # Index ETFs
    all_stocks.extend(["GLD", "SLV", "DBC", "USO"])  # Commodity ETFs
    all_stocks.extend(["TLT", "IEF", "SHY"])  # Bond ETFs
    all_stocks.extend(["BTC-USD", "ETH-USD"])  # Crypto
    all_stocks.extend(["VXX"])  # VIX proxy

    # Remove duplicates
    all_stocks = list(set(all_stocks))

    logger.info(f"Total symbols to collect: {len(all_stocks)}")

    stock_data = collector.collect_stock_data(all_stocks, start_date, end_date)

    # Save stock data
    logger.info("\nSaving stock data...")
    collector.save_data(stock_data, prefix="stock_")

    # 2. Collect macro data from FRED
    logger.info("\n" + "=" * 80)
    logger.info("PHASE 2: COLLECTING MACRO DATA FROM FRED")
    logger.info("=" * 80)

    macro_series = {
        "fed_funds_rate": "FEDFUNDS",
        "unemployment": "UNRATE",
        "inflation": "CPIAUCSL",
        "us_10y_yield": "GS10",
        "us_2y_yield": "GS2",
        "ted_spread": "TEDRATE",
        "vix": "VIXCLS",  # VIX (note: may have limited history)
    }

    macro_data = collector.collect_macro_data(macro_series, start_date, end_date)

    # Save macro data as DataFrame
    if macro_data:
        macro_df = pd.DataFrame(macro_data)
        macro_df.to_csv("data/macro_data.csv")
        logger.info(f"Saved macro data to data/macro_data.csv with {len(macro_df)} rows")

    # 3. Summary statistics
    logger.info("\n" + "=" * 80)
    logger.info("DATA COLLECTION SUMMARY")
    logger.info("=" * 80)

    logger.info(f"\nSuccessfully collected {len(stock_data)} stock/ETF datasets")
    logger.info(f"Successfully collected {len(macro_data)} macro datasets")

    # Show data coverage
    logger.info("\nData coverage (sample):")
    for symbol in list(stock_data.keys())[:10]:
        df = stock_data[symbol]
        logger.info(f"  {symbol}: {len(df)} records, {df.index[0].date()} to {df.index[-1].date()}")

    logger.info("\n" + "=" * 80)
    logger.info("DATA COLLECTION COMPLETE")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
