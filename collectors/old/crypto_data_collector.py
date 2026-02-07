"""
Crypto ML Trading Data Collector
Based on "Complete Data Source Universe" document

This system collects data from 8 categories:
1. Price & OHLCV
2. Order Book / Microstructure
3. Derivatives
4. On-Chain
5. Sentiment
6. Cross-Asset & Macro
7. Alternative Data
8. Temporal Data
"""

import os
import time
import json
import sqlite3
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class CryptoDataCollector:
    """Main orchestrator for collecting crypto trading data"""

    def __init__(self, data_dir: str = "crypto_data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)

        # Initialize database
        self.db_path = self.data_dir / "crypto_data.db"
        self.init_database()

        # Initialize collectors
        self.collectors = {
            'price': PriceCollector(self),
            'derivatives': DerivativesCollector(self),
            'onchain': OnChainCollector(self),
            'sentiment': SentimentCollector(self),
            'macro': MacroCollector(self),
            'alternative': AlternativeCollector(self),
            'temporal': TemporalCollector(self)
        }

        logger.info(f"Initialized CryptoDataCollector with data directory: {self.data_dir}")

    def init_database(self):
        """Initialize SQLite database with all necessary tables"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Price & OHLCV table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS price_ohlcv (
                timestamp INTEGER PRIMARY KEY,
                symbol TEXT,
                open REAL,
                high REAL,
                low REAL,
                close REAL,
                volume REAL,
                quote_volume REAL,
                num_trades INTEGER,
                taker_buy_volume REAL,
                taker_sell_volume REAL
            )
        """)

        # Derivatives table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS derivatives (
                timestamp INTEGER,
                symbol TEXT,
                funding_rate REAL,
                open_interest REAL,
                long_short_ratio REAL,
                long_liquidations REAL,
                short_liquidations REAL,
                PRIMARY KEY (timestamp, symbol)
            )
        """)

        # Sentiment table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS sentiment (
                timestamp INTEGER PRIMARY KEY,
                fear_greed_index INTEGER,
                fear_greed_classification TEXT,
                google_trends_btc REAL,
                social_volume REAL
            )
        """)

        # Macro data table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS macro (
                timestamp INTEGER PRIMARY KEY,
                spy_close REAL,
                qqq_close REAL,
                vix_close REAL,
                dxy_close REAL,
                gold_close REAL,
                us_10y_yield REAL
            )
        """)

        # Alternative data table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS alternative (
                timestamp INTEGER PRIMARY KEY,
                btc_dominance REAL,
                total_crypto_mcap REAL,
                stablecoin_mcap REAL,
                defi_tvl REAL
            )
        """)

        conn.commit()
        conn.close()
        logger.info("Database initialized successfully")

    def collect_all(self, symbol: str = "BTCUSDT", interval: str = "1h"):
        """Collect data from all sources"""
        logger.info(f"Starting data collection for {symbol} at {interval} interval")

        results = {}
        for name, collector in self.collectors.items():
            try:
                logger.info(f"Collecting {name} data...")
                data = collector.collect(symbol, interval)
                results[name] = data
                logger.info(f"Successfully collected {name} data")
            except Exception as e:
                logger.error(f"Error collecting {name} data: {e}")
                results[name] = None

        return results

    def start_continuous_collection(self, symbol: str = "BTCUSDT",
                                   interval_seconds: int = None,
                                   interval_minutes: int = None):
        """
        Start continuous data collection

        Args:
            symbol: Trading symbol (e.g., 'BTCUSDT')
            interval_seconds: Update interval in seconds (overrides interval_minutes)
            interval_minutes: Update interval in minutes (default: 60)
        """
        # Determine interval in seconds
        if interval_seconds is not None:
            sleep_time = interval_seconds
            time_unit = "seconds"
        elif interval_minutes is not None:
            sleep_time = interval_minutes * 60
            time_unit = f"{interval_minutes} minutes"
        else:
            sleep_time = 60 * 60  # Default: 60 minutes
            time_unit = "60 minutes"

        logger.info(f"Starting continuous collection every {time_unit}")

        # Warn if interval is very short
        if sleep_time < 60:
            logger.warning(f"⚠️  Short interval ({sleep_time}s) may hit rate limits!")

        while True:
            try:
                self.collect_all(symbol)
                logger.info(f"Sleeping for {time_unit}...")
                time.sleep(sleep_time)
            except KeyboardInterrupt:
                logger.info("Stopping continuous collection")
                break
            except Exception as e:
                logger.error(f"Error in continuous collection: {e}")
                time.sleep(60)  # Wait 1 minute before retrying

    def get_latest_data(self) -> pd.DataFrame:
        """Get the latest combined dataset"""
        conn = sqlite3.connect(self.db_path)

        query = """
            SELECT
                p.timestamp,
                p.symbol,
                p.close as price,
                p.volume,
                d.funding_rate,
                d.open_interest,
                d.long_short_ratio,
                s.fear_greed_index,
                s.google_trends_btc,
                m.spy_close,
                m.vix_close,
                m.dxy_close,
                a.btc_dominance,
                a.total_crypto_mcap
            FROM price_ohlcv p
            LEFT JOIN derivatives d ON p.timestamp = d.timestamp AND p.symbol = d.symbol
            LEFT JOIN sentiment s ON p.timestamp = s.timestamp
            LEFT JOIN macro m ON p.timestamp = m.timestamp
            LEFT JOIN alternative a ON p.timestamp = a.timestamp
            ORDER BY p.timestamp DESC
            LIMIT 1000
        """

        df = pd.read_sql_query(query, conn)
        conn.close()

        return df

    def export_to_csv(self, output_path: Optional[str] = None):
        """Export all data to CSV files"""
        if output_path is None:
            output_path = self.data_dir / "exports"

        output_path = Path(output_path)
        output_path.mkdir(exist_ok=True)

        conn = sqlite3.connect(self.db_path)

        tables = ['price_ohlcv', 'derivatives', 'sentiment', 'macro', 'alternative']

        for table in tables:
            df = pd.read_sql_query(f"SELECT * FROM {table}", conn)
            csv_path = output_path / f"{table}.csv"
            df.to_csv(csv_path, index=False)
            logger.info(f"Exported {table} to {csv_path}")

        conn.close()


class BaseCollector:
    """Base class for all data collectors"""

    def __init__(self, parent: CryptoDataCollector):
        self.parent = parent
        self.db_path = parent.db_path

    def save_to_db(self, table: str, data: Dict):
        """Save data to database"""
        if not data:
            return

        conn = sqlite3.connect(self.db_path)
        df = pd.DataFrame([data])
        df.to_sql(table, conn, if_exists='append', index=False)
        conn.close()

    def collect(self, symbol: str, interval: str) -> Dict:
        """Override this method in subclasses"""
        raise NotImplementedError


class PriceCollector(BaseCollector):
    """Collector for Price & OHLCV data (Category 1)"""

    def collect(self, symbol: str, interval: str) -> Dict:
        """
        Collect price data using CCXT (supports 100+ exchanges, no geo-restrictions)
        Free source: Multiple exchanges via CCXT library
        """
        try:
            import ccxt

            # Try multiple exchanges in order of preference
            exchanges_to_try = [
                ('kraken', 'BTC/USDT'),
                ('coinbase', 'BTC/USDT'),
                ('binance', symbol),  # Fallback to binance if available
            ]

            for exchange_name, symbol_format in exchanges_to_try:
                try:
                    # Initialize exchange
                    exchange_class = getattr(ccxt, exchange_name)
                    exchange = exchange_class({'enableRateLimit': True})

                    # Fetch ticker (current price data)
                    ticker = exchange.fetch_ticker(symbol_format)

                    # Get current timestamp
                    timestamp = int(time.time() * 1000)

                    result = {
                        'timestamp': timestamp,
                        'symbol': symbol,
                        'open': float(ticker.get('open', ticker.get('last', 0))),
                        'high': float(ticker.get('high', ticker.get('last', 0))),
                        'low': float(ticker.get('low', ticker.get('last', 0))),
                        'close': float(ticker.get('last', 0)),
                        'volume': float(ticker.get('baseVolume', 0)),
                        'quote_volume': float(ticker.get('quoteVolume', 0)),
                        'num_trades': int(ticker.get('info', {}).get('count', 0)),
                        'taker_buy_volume': float(ticker.get('baseVolume', 0)) * 0.5,  # Estimate
                        'taker_sell_volume': float(ticker.get('baseVolume', 0)) * 0.5   # Estimate
                    }

                    self.save_to_db('price_ohlcv', result)
                    logger.info(f"Successfully collected price from {exchange_name}")
                    return result

                except Exception as e:
                    logger.warning(f"{exchange_name} failed: {e}, trying next exchange...")
                    continue

            # If all exchanges failed
            logger.error("All exchanges failed to provide price data")
            return {}

        except ImportError:
            logger.error("CCXT library not installed. Run: pip install ccxt")
            return {}
        except Exception as e:
            logger.error(f"Error collecting price data: {e}")
            return {}


class DerivativesCollector(BaseCollector):
    """Collector for Derivatives data (Category 3)"""

    def collect(self, symbol: str, interval: str) -> Dict:
        """
        Collect derivatives data from Binance Futures
        Free source: Binance Futures API
        """
        try:
            import requests

            result = {
                'timestamp': int(time.time() * 1000),
                'symbol': symbol
            }

            # Funding rate
            url = "https://fapi.binance.com/fapi/v1/fundingRate"
            params = {'symbol': symbol, 'limit': 1}
            response = requests.get(url, params=params)
            if response.status_code == 200:
                funding_data = response.json()
                if funding_data:
                    result['funding_rate'] = float(funding_data[0]['fundingRate'])

            # Open interest
            url = "https://fapi.binance.com/fapi/v1/openInterest"
            params = {'symbol': symbol}
            response = requests.get(url, params=params)
            if response.status_code == 200:
                oi_data = response.json()
                result['open_interest'] = float(oi_data['openInterest'])

            # Long/Short ratio
            url = "https://fapi.binance.com/futures/data/globalLongShortAccountRatio"
            params = {'symbol': symbol, 'period': '5m', 'limit': 1}
            response = requests.get(url, params=params)
            if response.status_code == 200:
                ls_data = response.json()
                if ls_data:
                    result['long_short_ratio'] = float(ls_data[0]['longShortRatio'])

            # Set defaults for missing fields
            result.setdefault('long_liquidations', 0.0)
            result.setdefault('short_liquidations', 0.0)

            self.save_to_db('derivatives', result)
            return result
        except Exception as e:
            logger.error(f"Error collecting derivatives data: {e}")
            return {}


class OnChainCollector(BaseCollector):
    """Collector for On-Chain data (Category 4)"""

    def collect(self, symbol: str, interval: str) -> Dict:
        """
        Collect on-chain data
        Note: Requires API keys for most providers (Glassnode, CryptoQuant)
        This is a placeholder - implement with your API keys
        """
        logger.info("On-chain data collection requires paid API keys (Glassnode/CryptoQuant)")
        return {}


class SentimentCollector(BaseCollector):
    """Collector for Sentiment data (Category 5)"""

    def collect(self, symbol: str, interval: str) -> Dict:
        """
        Collect sentiment data from free sources
        - Fear & Greed Index (Alternative.me)
        - Google Trends
        """
        try:
            import requests

            result = {
                'timestamp': int(time.time() * 1000)
            }

            # Fear & Greed Index
            url = "https://api.alternative.me/fng/"
            response = requests.get(url)
            if response.status_code == 200:
                fng_data = response.json()
                if fng_data and 'data' in fng_data:
                    result['fear_greed_index'] = int(fng_data['data'][0]['value'])
                    result['fear_greed_classification'] = fng_data['data'][0]['value_classification']

            # Placeholder for Google Trends (requires pytrends library)
            result['google_trends_btc'] = 0.0
            result['social_volume'] = 0.0

            self.save_to_db('sentiment', result)
            return result
        except Exception as e:
            logger.error(f"Error collecting sentiment data: {e}")
            return {}


class MacroCollector(BaseCollector):
    """Collector for Cross-Asset & Macro data (Category 6)"""

    def collect(self, symbol: str, interval: str) -> Dict:
        """
        Collect macro data using yfinance
        Free source: Yahoo Finance
        """
        try:
            import yfinance as yf

            result = {
                'timestamp': int(time.time() * 1000)
            }

            tickers = {
                'spy_close': 'SPY',
                'qqq_close': 'QQQ',
                'vix_close': '^VIX',
                'dxy_close': 'DX-Y.NYB',
                'gold_close': 'GC=F',
            }

            for field, ticker in tickers.items():
                try:
                    data = yf.Ticker(ticker)
                    hist = data.history(period='1d')
                    if not hist.empty:
                        result[field] = float(hist['Close'].iloc[-1])
                    else:
                        result[field] = 0.0
                except:
                    result[field] = 0.0

            result['us_10y_yield'] = 0.0  # Placeholder

            self.save_to_db('macro', result)
            return result
        except Exception as e:
            logger.error(f"Error collecting macro data: {e}")
            return {}


class AlternativeCollector(BaseCollector):
    """Collector for Alternative data (Category 7)"""

    def collect(self, symbol: str, interval: str) -> Dict:
        """
        Collect alternative data
        - BTC Dominance (CoinGecko)
        - Total Crypto Market Cap (CoinGecko)
        - DeFi TVL (DeFi Llama)
        """
        try:
            import requests

            result = {
                'timestamp': int(time.time() * 1000)
            }

            # CoinGecko global data
            url = "https://api.coingecko.com/api/v3/global"
            response = requests.get(url)
            if response.status_code == 200:
                global_data = response.json()
                if 'data' in global_data:
                    result['btc_dominance'] = global_data['data']['market_cap_percentage'].get('btc', 0.0)
                    result['total_crypto_mcap'] = global_data['data']['total_market_cap'].get('usd', 0.0)

            # Stablecoin market cap
            result['stablecoin_mcap'] = 0.0  # Placeholder

            # DeFi TVL
            url = "https://api.llama.fi/tvl"
            response = requests.get(url)
            if response.status_code == 200:
                result['defi_tvl'] = float(response.text)
            else:
                result['defi_tvl'] = 0.0

            self.save_to_db('alternative', result)
            return result
        except Exception as e:
            logger.error(f"Error collecting alternative data: {e}")
            return {}


class TemporalCollector(BaseCollector):
    """Collector for Temporal features (Category 8)"""

    def collect(self, symbol: str, interval: str) -> Dict:
        """
        Calculate temporal features
        All calculated, all free
        """
        now = datetime.utcnow()

        # Hour of day (cyclical encoding)
        hour = now.hour
        hour_sin = np.sin(2 * np.pi * hour / 24)
        hour_cos = np.cos(2 * np.pi * hour / 24)

        # Day of week (cyclical encoding)
        day_of_week = now.weekday()
        dow_sin = np.sin(2 * np.pi * day_of_week / 7)
        dow_cos = np.cos(2 * np.pi * day_of_week / 7)

        # Sessions
        is_weekend = 1 if day_of_week >= 5 else 0
        asia_session = 1 if 0 <= hour < 8 else 0
        europe_session = 1 if 7 <= hour < 16 else 0
        us_session = 1 if 13 <= hour < 21 else 0

        # Funding timing (every 8 hours: 0, 8, 16 UTC)
        hours_to_funding = (8 - (hour % 8)) % 8
        is_funding_hour = 1 if hour in [0, 8, 16] else 0

        return {
            'hour_sin': hour_sin,
            'hour_cos': hour_cos,
            'dow_sin': dow_sin,
            'dow_cos': dow_cos,
            'is_weekend': is_weekend,
            'asia_session': asia_session,
            'europe_session': europe_session,
            'us_session': us_session,
            'hours_to_funding': hours_to_funding,
            'is_funding_hour': is_funding_hour
        }


if __name__ == "__main__":
    # Example usage
    collector = CryptoDataCollector(data_dir="crypto_data")

    # Collect data once
    print("\n" + "="*60)
    print("Collecting data from all sources...")
    print("="*60 + "\n")

    results = collector.collect_all(symbol="BTCUSDT", interval="1h")

    # Display results
    for category, data in results.items():
        print(f"\n{category.upper()} DATA:")
        print("-" * 40)
        if data:
            for key, value in data.items():
                print(f"  {key}: {value}")
        else:
            print("  No data collected")

    # Export to CSV
    print("\n" + "="*60)
    print("Exporting data to CSV...")
    collector.export_to_csv()
    print("Export complete!")
    print("="*60)
