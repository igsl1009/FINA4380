"""
Binance API Data Connector for FINA4380 Crypto Portfolio Optimization.

Fetches live and historical data from the Binance API and stores it in the
project's SQLite database so it can be consumed by data_loader.py and
feature_engineer.py seamlessly.

Data collected:
    - price_ohlcv:       OHLCV candle data (klines)
    - orderbook:         Order book depth snapshots
    - derivatives:       Futures funding rate, open interest
    - exchange_metrics:  24hr ticker stats (volume, trades)

Usage:
    from models.binance_connector import BinanceConnector

    # Option 1: Quick fetch (returns DataFrame, no DB)
    conn = BinanceConnector(api_key="YOUR_KEY", api_secret="YOUR_SECRET")
    df = conn.fetch_ohlcv("BTCUSDT", interval="1h", limit=500)

    # Option 2: Full pipeline (fetch + store to SQLite)
    conn.collect_all("BTCUSDT", interval="1h", lookback_days=30)

    # Option 3: Continuous collection (run on a schedule)
    conn.run_collector("BTCUSDT", interval="1h", collect_every_minutes=60)

NOTE: You need to set your Binance API key and secret. You can do this by:
    1. Passing them directly:  BinanceConnector(api_key="...", api_secret="...")
    2. Environment variables:  export BINANCE_API_KEY=...  /  export BINANCE_API_SECRET=...
    3. A .env file in the project root with BINANCE_API_KEY and BINANCE_API_SECRET
"""

import os
import time
import hmac
import hashlib
import sqlite3
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from pathlib import Path

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)


# ======================================================================
# Configuration
# ======================================================================

BINANCE_SPOT_BASE = "https://api.binance.com"
BINANCE_FUTURES_BASE = "https://fapi.binance.com"

INTERVAL_MAP = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
    "1d": 86_400_000,
}


# ======================================================================
# Binance API Client
# ======================================================================

class BinanceConnector:
    """
    Fetches cryptocurrency data from Binance Spot and Futures APIs.

    Args:
        api_key:    Binance API key (or env var BINANCE_API_KEY)
        api_secret: Binance API secret (or env var BINANCE_API_SECRET)
        db_path:    Path to SQLite database for storage
        testnet:    Use Binance testnet (for paper trading)
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_secret: Optional[str] = None,
        db_path: str = "crypto_data/crypto_data.db",
        testnet: bool = False,
    ):
        # Load API keys from env or .env file if not provided
        self.api_key = api_key or self._load_env("BINANCE_API_KEY")
        self.api_secret = api_secret or self._load_env("BINANCE_API_SECRET")

        if not self.api_key:
            logger.warning(
                "No Binance API key found. Public endpoints will work, "
                "but rate limits may be stricter. Set BINANCE_API_KEY env var."
            )

        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        if testnet:
            self.spot_base = "https://testnet.binance.vision"
            self.futures_base = "https://testnet.binancefuture.com"
        else:
            self.spot_base = BINANCE_SPOT_BASE
            self.futures_base = BINANCE_FUTURES_BASE

        self.session = requests.Session()
        self.session.headers.update({
            "X-MBX-APIKEY": self.api_key or "",
        })

        self._init_db()
        logger.info(f"BinanceConnector initialized | DB: {self.db_path}")

    @staticmethod
    def _load_env(key: str) -> Optional[str]:
        """Load from environment or .env file."""
        val = os.environ.get(key)
        if val:
            return val

        # Try .env file in project root
        for env_path in [".env", "../.env", "../../.env"]:
            p = Path(env_path)
            if p.exists():
                for line in p.read_text().splitlines():
                    line = line.strip()
                    if line.startswith(f"{key}="):
                        return line.split("=", 1)[1].strip().strip('"').strip("'")
        return None

    def _sign_request(self, params: Dict) -> Dict:
        """Add HMAC-SHA256 signature to request parameters."""
        if not self.api_secret:
            return params
        params["timestamp"] = int(time.time() * 1000)
        query_string = "&".join(f"{k}={v}" for k, v in sorted(params.items()))
        signature = hmac.new(
            self.api_secret.encode("utf-8"),
            query_string.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        params["signature"] = signature
        return params

    def _request(
        self,
        method: str,
        url: str,
        params: Optional[Dict] = None,
        signed: bool = False,
    ) -> dict:
        """Make an API request with rate-limit handling."""
        params = params or {}
        if signed:
            params = self._sign_request(params)

        for attempt in range(3):
            try:
                resp = self.session.request(method, url, params=params, timeout=30)

                if resp.status_code == 429:
                    wait = int(resp.headers.get("Retry-After", 60))
                    logger.warning(f"Rate limited. Waiting {wait}s...")
                    time.sleep(wait)
                    continue

                resp.raise_for_status()
                return resp.json()

            except requests.exceptions.RequestException as e:
                logger.warning(f"Request failed (attempt {attempt+1}/3): {e}")
                if attempt < 2:
                    time.sleep(2 ** attempt)
                else:
                    raise

    # ------------------------------------------------------------------
    # Database
    # ------------------------------------------------------------------

    def _init_db(self):
        """Create tables if they don't exist."""
        conn = sqlite3.connect(str(self.db_path))
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS price_ohlcv (
                timestamp TEXT NOT NULL,
                symbol TEXT NOT NULL,
                open REAL, high REAL, low REAL, close REAL, volume REAL,
                quote_volume REAL, trades INTEGER,
                taker_buy_volume REAL, taker_buy_quote_volume REAL,
                PRIMARY KEY (timestamp, symbol)
            );

            CREATE TABLE IF NOT EXISTS orderbook (
                timestamp TEXT NOT NULL,
                symbol TEXT NOT NULL,
                bid_price REAL, bid_qty REAL,
                ask_price REAL, ask_qty REAL,
                spread REAL, spread_pct REAL,
                imbalance_ratio REAL,
                depth_bid_5 REAL, depth_ask_5 REAL,
                PRIMARY KEY (timestamp, symbol)
            );

            CREATE TABLE IF NOT EXISTS derivatives (
                timestamp TEXT NOT NULL,
                symbol TEXT NOT NULL,
                funding_rate REAL,
                mark_price REAL,
                index_price REAL,
                open_interest REAL,
                open_interest_value REAL,
                PRIMARY KEY (timestamp, symbol)
            );

            CREATE TABLE IF NOT EXISTS exchange_metrics (
                timestamp TEXT NOT NULL,
                symbol TEXT NOT NULL,
                price_change REAL,
                price_change_pct REAL,
                weighted_avg_price REAL,
                volume_24h REAL,
                quote_volume_24h REAL,
                trade_count_24h INTEGER,
                high_24h REAL, low_24h REAL,
                PRIMARY KEY (timestamp, symbol)
            );

            CREATE TABLE IF NOT EXISTS sentiment (
                timestamp TEXT NOT NULL,
                fear_greed_index REAL,
                fear_greed_classification TEXT,
                PRIMARY KEY (timestamp)
            );

            CREATE TABLE IF NOT EXISTS macro (
                timestamp TEXT NOT NULL,
                btc_dominance REAL,
                total_market_cap REAL,
                total_volume REAL,
                PRIMARY KEY (timestamp)
            );
        """)
        conn.close()

    def _store_df(self, df: pd.DataFrame, table_name: str):
        """Store a DataFrame to the SQLite database (upsert)."""
        if df.empty:
            return

        conn = sqlite3.connect(str(self.db_path))
        df.to_sql(table_name, conn, if_exists="replace", index=False)
        conn.close()
        logger.info(f"Stored {len(df)} rows to '{table_name}'")

    def _append_df(self, df: pd.DataFrame, table_name: str):
        """Append rows, ignoring duplicates on (timestamp, symbol)."""
        if df.empty:
            return

        conn = sqlite3.connect(str(self.db_path))
        try:
            df.to_sql(table_name, conn, if_exists="append", index=False)
        except sqlite3.IntegrityError:
            # Row-by-row insert, skip duplicates
            for _, row in df.iterrows():
                try:
                    row.to_frame().T.to_sql(
                        table_name, conn, if_exists="append", index=False
                    )
                except sqlite3.IntegrityError:
                    pass  # Skip duplicate
        conn.close()

    # ------------------------------------------------------------------
    # Data Fetchers — Spot / Market Data
    # ------------------------------------------------------------------

    def fetch_ohlcv(
        self,
        symbol: str = "BTCUSDT",
        interval: str = "1h",
        limit: int = 500,
        start_time: Optional[int] = None,
        end_time: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Fetch OHLCV kline/candlestick data.

        Args:
            symbol:     Trading pair (e.g., "BTCUSDT")
            interval:   Candle interval ("1m","5m","15m","1h","4h","1d")
            limit:      Number of candles (max 1000)
            start_time: Start time in ms epoch
            end_time:   End time in ms epoch

        Returns:
            DataFrame with OHLCV data indexed by timestamp.
        """
        params = {"symbol": symbol, "interval": interval, "limit": min(limit, 1000)}
        if start_time:
            params["startTime"] = start_time
        if end_time:
            params["endTime"] = end_time

        data = self._request("GET", f"{self.spot_base}/api/v3/klines", params)

        df = pd.DataFrame(data, columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "trades",
            "taker_buy_volume", "taker_buy_quote_volume", "ignore",
        ])

        df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms")
        df["symbol"] = symbol

        for col in ["open", "high", "low", "close", "volume",
                     "quote_volume", "taker_buy_volume", "taker_buy_quote_volume"]:
            df[col] = df[col].astype(float)
        df["trades"] = df["trades"].astype(int)

        df = df[["timestamp", "symbol", "open", "high", "low", "close",
                  "volume", "quote_volume", "trades",
                  "taker_buy_volume", "taker_buy_quote_volume"]]

        return df

    def fetch_ohlcv_history(
        self,
        symbol: str = "BTCUSDT",
        interval: str = "1h",
        lookback_days: int = 30,
    ) -> pd.DataFrame:
        """
        Fetch extended OHLCV history by paginating through the API.

        Args:
            symbol:        Trading pair
            interval:      Candle interval
            lookback_days: How many days of history to fetch

        Returns:
            Complete historical OHLCV DataFrame.
        """
        interval_ms = INTERVAL_MAP.get(interval, 3_600_000)
        end_time = int(time.time() * 1000)
        start_time = end_time - (lookback_days * 86_400_000)

        all_frames = []
        current_start = start_time

        while current_start < end_time:
            df = self.fetch_ohlcv(
                symbol, interval, limit=1000, start_time=current_start
            )
            if df.empty:
                break

            all_frames.append(df)

            # Move start forward past the last candle
            last_ts = int(df["timestamp"].iloc[-1].timestamp() * 1000)
            current_start = last_ts + interval_ms

            # Rate limit protection
            time.sleep(0.1)

        if not all_frames:
            return pd.DataFrame()

        result = pd.concat(all_frames, ignore_index=True).drop_duplicates(
            subset=["timestamp", "symbol"]
        )
        result = result.sort_values("timestamp").reset_index(drop=True)

        logger.info(f"Fetched {len(result)} OHLCV candles for {symbol} ({lookback_days}d)")
        return result

    def fetch_orderbook(
        self,
        symbol: str = "BTCUSDT",
        limit: int = 20,
    ) -> pd.DataFrame:
        """
        Fetch current order book depth snapshot.

        Returns single-row DataFrame with spread, imbalance, and depth metrics.
        """
        params = {"symbol": symbol, "limit": limit}
        data = self._request("GET", f"{self.spot_base}/api/v3/depth", params)

        bids = [[float(p), float(q)] for p, q in data["bids"]]
        asks = [[float(p), float(q)] for p, q in data["asks"]]

        best_bid = bids[0][0] if bids else 0
        best_ask = asks[0][0] if asks else 0
        spread = best_ask - best_bid
        spread_pct = spread / best_ask if best_ask > 0 else 0

        bid_depth = sum(q for _, q in bids[:5])
        ask_depth = sum(q for _, q in asks[:5])
        imbalance = bid_depth / ask_depth if ask_depth > 0 else 1.0

        row = {
            "timestamp": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
            "symbol": symbol,
            "bid_price": best_bid,
            "bid_qty": bids[0][1] if bids else 0,
            "ask_price": best_ask,
            "ask_qty": asks[0][1] if asks else 0,
            "spread": spread,
            "spread_pct": spread_pct,
            "imbalance_ratio": imbalance,
            "depth_bid_5": bid_depth,
            "depth_ask_5": ask_depth,
        }

        return pd.DataFrame([row])

    def fetch_ticker_24h(self, symbol: str = "BTCUSDT") -> pd.DataFrame:
        """Fetch 24-hour ticker statistics (exchange metrics)."""
        params = {"symbol": symbol}
        data = self._request("GET", f"{self.spot_base}/api/v3/ticker/24hr", params)

        row = {
            "timestamp": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
            "symbol": symbol,
            "price_change": float(data["priceChange"]),
            "price_change_pct": float(data["priceChangePercent"]),
            "weighted_avg_price": float(data["weightedAvgPrice"]),
            "volume_24h": float(data["volume"]),
            "quote_volume_24h": float(data["quoteVolume"]),
            "trade_count_24h": int(data["count"]),
            "high_24h": float(data["highPrice"]),
            "low_24h": float(data["lowPrice"]),
        }

        return pd.DataFrame([row])

    # ------------------------------------------------------------------
    # Data Fetchers — Futures / Derivatives
    # ------------------------------------------------------------------

    def fetch_funding_rate(self, symbol: str = "BTCUSDT", limit: int = 100) -> pd.DataFrame:
        """Fetch historical funding rate data from Binance Futures."""
        params = {"symbol": symbol, "limit": limit}
        data = self._request("GET", f"{self.futures_base}/fapi/v1/fundingRate", params)

        if not data:
            return pd.DataFrame()

        df = pd.DataFrame(data)
        df["timestamp"] = pd.to_datetime(df["fundingTime"], unit="ms")
        df["symbol"] = symbol
        df["funding_rate"] = df["fundingRate"].astype(float)
        df["mark_price"] = df.get("markPrice", pd.Series([0.0] * len(df))).astype(float)

        return df[["timestamp", "symbol", "funding_rate", "mark_price"]]

    def fetch_open_interest(self, symbol: str = "BTCUSDT") -> pd.DataFrame:
        """Fetch current open interest from Binance Futures."""
        params = {"symbol": symbol}
        data = self._request("GET", f"{self.futures_base}/fapi/v1/openInterest", params)

        row = {
            "timestamp": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
            "symbol": symbol,
            "open_interest": float(data.get("openInterest", 0)),
        }

        return pd.DataFrame([row])

    def fetch_mark_price(self, symbol: str = "BTCUSDT") -> pd.DataFrame:
        """Fetch current mark price and funding rate from Futures."""
        params = {"symbol": symbol}
        data = self._request("GET", f"{self.futures_base}/fapi/v1/premiumIndex", params)

        row = {
            "timestamp": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
            "symbol": symbol,
            "mark_price": float(data.get("markPrice", 0)),
            "index_price": float(data.get("indexPrice", 0)),
            "funding_rate": float(data.get("lastFundingRate", 0)),
        }

        return pd.DataFrame([row])

    # ------------------------------------------------------------------
    # Composite Fetcher — All Data at Once
    # ------------------------------------------------------------------

    def fetch_derivatives_snapshot(self, symbol: str = "BTCUSDT") -> pd.DataFrame:
        """Fetch combined derivatives data (funding + OI + mark price)."""
        mark_df = self.fetch_mark_price(symbol)
        oi_df = self.fetch_open_interest(symbol)

        row = {
            "timestamp": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
            "symbol": symbol,
            "funding_rate": mark_df["funding_rate"].iloc[0] if len(mark_df) > 0 else 0,
            "mark_price": mark_df["mark_price"].iloc[0] if len(mark_df) > 0 else 0,
            "index_price": mark_df["index_price"].iloc[0] if len(mark_df) > 0 else 0,
            "open_interest": oi_df["open_interest"].iloc[0] if len(oi_df) > 0 else 0,
            "open_interest_value": 0,  # Computed later
        }

        return pd.DataFrame([row])

    # ------------------------------------------------------------------
    # Collection Pipeline
    # ------------------------------------------------------------------

    def collect_all(
        self,
        symbol: str = "BTCUSDT",
        interval: str = "1h",
        lookback_days: int = 30,
    ):
        """
        Full data collection pipeline: fetch everything and store to DB.

        This is the main method to call when you want to populate the
        database with Binance data before running the LSTM model.

        Args:
            symbol:        Trading pair (e.g., "BTCUSDT")
            interval:      Candle interval
            lookback_days: Days of OHLCV history to fetch
        """
        logger.info(f"Starting full collection for {symbol} ({lookback_days}d)...")

        # 1. OHLCV history (most important)
        logger.info("Fetching OHLCV history...")
        ohlcv_df = self.fetch_ohlcv_history(symbol, interval, lookback_days)
        if not ohlcv_df.empty:
            ohlcv_df["timestamp"] = ohlcv_df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
            self._store_df(ohlcv_df, "price_ohlcv")

        # 2. Order book snapshot
        logger.info("Fetching order book...")
        try:
            ob_df = self.fetch_orderbook(symbol)
            self._append_df(ob_df, "orderbook")
        except Exception as e:
            logger.warning(f"Order book fetch failed: {e}")

        # 3. 24h ticker / exchange metrics
        logger.info("Fetching 24h ticker...")
        try:
            ticker_df = self.fetch_ticker_24h(symbol)
            self._append_df(ticker_df, "exchange_metrics")
        except Exception as e:
            logger.warning(f"Ticker fetch failed: {e}")

        # 4. Derivatives (futures data)
        logger.info("Fetching derivatives data...")
        try:
            deriv_df = self.fetch_derivatives_snapshot(symbol)
            self._append_df(deriv_df, "derivatives")
        except Exception as e:
            logger.warning(f"Derivatives fetch failed: {e}")

        # 5. Historical funding rates
        logger.info("Fetching funding rate history...")
        try:
            funding_df = self.fetch_funding_rate(symbol, limit=500)
            if not funding_df.empty:
                # Merge with derivatives table
                funding_df["timestamp"] = funding_df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
                for _, row in funding_df.iterrows():
                    deriv_row = pd.DataFrame([{
                        "timestamp": row["timestamp"],
                        "symbol": symbol,
                        "funding_rate": row["funding_rate"],
                        "mark_price": row["mark_price"],
                        "index_price": 0,
                        "open_interest": 0,
                        "open_interest_value": 0,
                    }])
                    self._append_df(deriv_row, "derivatives")
        except Exception as e:
            logger.warning(f"Funding rate fetch failed: {e}")

        logger.info(f"Collection complete for {symbol}!")

    def get_latest_dataframe(
        self,
        symbol: str = "BTCUSDT",
    ) -> pd.DataFrame:
        """
        Load the most recently collected data as a merged DataFrame,
        in the same format expected by data_loader.py and feature_engineer.py.

        Returns:
            Merged DataFrame with all available tables, ready for feature engineering.
        """
        from models.data_loader import CryptoDataLoader

        loader = CryptoDataLoader(str(self.db_path))
        df = loader.load_all(symbol=symbol)
        return df

    # ------------------------------------------------------------------
    # Continuous Collector
    # ------------------------------------------------------------------

    def run_collector(
        self,
        symbol: str = "BTCUSDT",
        interval: str = "1h",
        collect_every_minutes: int = 60,
        max_iterations: Optional[int] = None,
    ):
        """
        Run continuous data collection on a schedule.

        Useful for keeping the database updated with live data.

        Args:
            symbol:                Trading pair
            interval:              Candle interval
            collect_every_minutes: How often to collect (in minutes)
            max_iterations:        Stop after N iterations (None = run forever)
        """
        logger.info(
            f"Starting continuous collector for {symbol} "
            f"every {collect_every_minutes} minutes..."
        )

        iteration = 0
        while True:
            try:
                logger.info(f"Collection iteration {iteration + 1}...")

                # Fetch latest candle
                ohlcv_df = self.fetch_ohlcv(symbol, interval, limit=5)
                if not ohlcv_df.empty:
                    ohlcv_df["timestamp"] = ohlcv_df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
                    self._append_df(ohlcv_df, "price_ohlcv")

                # Fetch snapshots
                ob_df = self.fetch_orderbook(symbol)
                self._append_df(ob_df, "orderbook")

                ticker_df = self.fetch_ticker_24h(symbol)
                self._append_df(ticker_df, "exchange_metrics")

                deriv_df = self.fetch_derivatives_snapshot(symbol)
                self._append_df(deriv_df, "derivatives")

                iteration += 1
                if max_iterations and iteration >= max_iterations:
                    logger.info(f"Reached {max_iterations} iterations, stopping.")
                    break

                logger.info(f"Sleeping {collect_every_minutes} minutes...")
                time.sleep(collect_every_minutes * 60)

            except KeyboardInterrupt:
                logger.info("Collection stopped by user.")
                break
            except Exception as e:
                logger.error(f"Collection error: {e}")
                time.sleep(60)  # Wait 1 min on error, then retry


# ======================================================================
# Quick-Start Functions
# ======================================================================

def quick_fetch(
    symbol: str = "BTCUSDT",
    interval: str = "1h",
    lookback_days: int = 30,
    api_key: Optional[str] = None,
    api_secret: Optional[str] = None,
    db_path: str = "crypto_data/crypto_data.db",
) -> pd.DataFrame:
    """
    One-liner: fetch Binance data and return a merged DataFrame.

    Usage:
        from models.binance_connector import quick_fetch
        df = quick_fetch("BTCUSDT", "1h", lookback_days=30)
    """
    conn = BinanceConnector(api_key=api_key, api_secret=api_secret, db_path=db_path)
    conn.collect_all(symbol, interval, lookback_days)
    return conn.get_latest_dataframe(symbol)


# ======================================================================
# Main
# ======================================================================

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    print("=" * 60)
    print("FINA4380 — Binance Data Connector")
    print("=" * 60)

    # Check for API keys
    api_key = os.environ.get("BINANCE_API_KEY")
    api_secret = os.environ.get("BINANCE_API_SECRET")

    if not api_key:
        print("\nNo BINANCE_API_KEY found in environment.")
        print("Set it with:  export BINANCE_API_KEY='your_key_here'")
        print("              export BINANCE_API_SECRET='your_secret_here'")
        print("\nOr create a .env file with:")
        print("  BINANCE_API_KEY=your_key_here")
        print("  BINANCE_API_SECRET=your_secret_here")
        print("\nPublic endpoints will still work (with lower rate limits).")

    conn = BinanceConnector(api_key=api_key, api_secret=api_secret)

    # Fetch a small sample
    print("\nFetching 24 hours of BTC/USDT 1h candles...")
    df = conn.fetch_ohlcv("BTCUSDT", interval="1h", limit=24)
    print(f"Received {len(df)} candles")
    print(df.head())

    print("\nFetching order book snapshot...")
    ob = conn.fetch_orderbook("BTCUSDT")
    print(ob)

    print("\nDone! To run full collection:")
    print('  conn.collect_all("BTCUSDT", "1h", lookback_days=30)')
