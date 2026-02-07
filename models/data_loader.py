"""
Data Loader - Load and merge data from the crypto data collector SQLite database.

Reads from all 11+ tables and produces a unified DataFrame ready for ML models.
Designed to work directly with the expanded crypto data collector output.

Usage:
    loader = CryptoDataLoader("crypto_data/crypto_data.db")
    df = loader.load_all()               # Load and merge all tables
    df = loader.load_tables(["price_ohlcv", "derivatives", "macro"])  # Selective
"""

import sqlite3
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Optional, Dict
import logging

logger = logging.getLogger(__name__)


# All tables produced by the expanded collector
ALL_TABLES = [
    "price_ohlcv",
    "orderbook",
    "derivatives",
    "options",
    "onchain",
    "sentiment",
    "social_sentiment",
    "macro",
    "alternative",
    "network_metrics",
    "exchange_metrics",
    "whale_data",
    "temporal",
]


class CryptoDataLoader:
    """Load crypto data from the SQLite database into pandas DataFrames."""

    def __init__(self, db_path: str = "crypto_data/crypto_data.db"):
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(
                f"Database not found at {self.db_path}. "
                "Run the data collector first to create it."
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def list_tables(self) -> List[str]:
        """List all tables available in the database."""
        conn = self._connect()
        cursor = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        )
        tables = [row[0] for row in cursor.fetchall()]
        conn.close()
        return tables

    def table_info(self, table_name: str) -> pd.DataFrame:
        """Get column info for a specific table."""
        conn = self._connect()
        df = pd.read_sql_query(f"PRAGMA table_info({table_name})", conn)
        conn.close()
        return df

    def load_table(
        self,
        table_name: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Load a single table from the database.

        Args:
            table_name: Name of the table (e.g., "price_ohlcv")
            start_date: Filter rows after this date (ISO format)
            end_date: Filter rows before this date (ISO format)

        Returns:
            DataFrame with the table data, indexed by timestamp
        """
        conn = self._connect()

        query = f"SELECT * FROM {table_name}"
        conditions = []
        params = []

        if start_date:
            conditions.append("timestamp >= ?")
            params.append(start_date)
        if end_date:
            conditions.append("timestamp <= ?")
            params.append(end_date)

        if conditions:
            query += " WHERE " + " AND ".join(conditions)

        query += " ORDER BY timestamp"

        try:
            df = pd.read_sql_query(query, conn, params=params)
        except Exception as e:
            logger.warning(f"Could not load table '{table_name}': {e}")
            conn.close()
            return pd.DataFrame()

        conn.close()

        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            df = df.set_index("timestamp")

        # Prefix columns with table name to avoid collisions (except symbol)
        rename_map = {}
        for col in df.columns:
            if col not in ("symbol",):
                rename_map[col] = f"{table_name}__{col}"
        df = df.rename(columns=rename_map)

        return df

    def load_tables(
        self,
        table_names: List[str],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        symbol: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Load and merge multiple tables on timestamp.

        Args:
            table_names: List of table names to load
            start_date: Filter rows after this date
            end_date: Filter rows before this date
            symbol: Filter by trading pair (e.g., "BTCUSDT")

        Returns:
            Merged DataFrame with all columns from selected tables
        """
        frames = []

        for table in table_names:
            df = self.load_table(table, start_date, end_date)
            if df.empty:
                logger.warning(f"Table '{table}' returned empty DataFrame, skipping.")
                continue

            # Filter by symbol if requested
            symbol_col = f"{table}__symbol"
            if symbol and symbol_col in df.columns:
                df = df[df[symbol_col] == symbol]

            # Drop symbol columns (redundant after filtering)
            symbol_cols = [c for c in df.columns if c.endswith("__symbol")]
            df = df.drop(columns=symbol_cols, errors="ignore")

            frames.append(df)

        if not frames:
            logger.error("No data loaded from any table.")
            return pd.DataFrame()

        # Merge all frames on timestamp index
        merged = frames[0]
        for df in frames[1:]:
            merged = merged.join(df, how="outer")

        merged = merged.sort_index()
        logger.info(
            f"Loaded {len(merged)} rows with {len(merged.columns)} features "
            f"from {len(frames)} tables."
        )
        return merged

    def load_all(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        symbol: Optional[str] = None,
    ) -> pd.DataFrame:
        """Load and merge ALL available tables."""
        available = self.list_tables()
        return self.load_tables(available, start_date, end_date, symbol)

    def get_summary(self) -> Dict:
        """Get a summary of the database contents."""
        conn = self._connect()
        tables = self.list_tables()
        summary = {}
        for table in tables:
            try:
                count = pd.read_sql_query(
                    f"SELECT COUNT(*) as n FROM {table}", conn
                ).iloc[0, 0]
                cols = pd.read_sql_query(
                    f"PRAGMA table_info({table})", conn
                ).shape[0]
                summary[table] = {"rows": count, "columns": cols}
            except Exception:
                summary[table] = {"rows": 0, "columns": 0}
        conn.close()
        return summary


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------

def quick_load(
    db_path: str = "crypto_data/crypto_data.db",
    tables: Optional[List[str]] = None,
) -> pd.DataFrame:
    """One-liner to load data. Returns a merged DataFrame."""
    loader = CryptoDataLoader(db_path)
    if tables:
        return loader.load_tables(tables)
    return loader.load_all()


if __name__ == "__main__":
    loader = CryptoDataLoader()
    print("Available tables:", loader.list_tables())
    print("\nDatabase summary:")
    for table, info in loader.get_summary().items():
        print(f"  {table}: {info['rows']} rows, {info['columns']} columns")

    df = loader.load_all()
    print(f"\nMerged dataset: {df.shape}")
    print(df.head())
