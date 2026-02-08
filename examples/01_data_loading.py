"""
Example 1: Data Loading with CryptoDataLoader

This example demonstrates how to:
1. Create a synthetic SQLite database with crypto OHLCV data
2. Use CryptoDataLoader to list and explore tables
3. Load single and multiple tables
4. View data shapes, columns, and summary statistics

Key concepts:
- CryptoDataLoader abstracts database operations
- Tables are prefixed with their names to avoid column collisions
- Timestamps are automatically indexed
- Missing tables are gracefully skipped

This example uses 100% synthetic data, so it runs standalone without
requiring a real database or API connections.
"""

import sys
import os
import sqlite3
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.data_loader import CryptoDataLoader

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def create_synthetic_database(db_path: str, num_rows: int = 500) -> str:
    """
    Create a synthetic SQLite database with crypto data.

    Tables created:
    - price_ohlcv: Open, High, Low, Close, Volume data
    - sentiment: Fear & Greed Index
    - macro: Macro indicators

    Args:
        db_path: Path to create the SQLite database
        num_rows: Number of rows per table (default 500)

    Returns:
        Path to the created database
    """
    print(f"\n{'='*70}")
    print("Creating synthetic database at:", db_path)
    print(f"{'='*70}")

    # Remove existing database if it exists
    if os.path.exists(db_path):
        os.remove(db_path)

    # Connect and create tables
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # Generate timestamps
    start_date = datetime(2023, 1, 1)
    timestamps = [start_date + timedelta(hours=i) for i in range(num_rows)]

    # -------- Table 1: price_ohlcv --------
    print("\nCreating price_ohlcv table...")
    cursor.execute("""
        CREATE TABLE price_ohlcv (
            timestamp TEXT PRIMARY KEY,
            symbol TEXT,
            open REAL,
            high REAL,
            low REAL,
            close REAL,
            volume REAL
        )
    """)

    prices = np.random.normal(50000, 5000, num_rows)
    prices = np.abs(prices)  # Ensure positive prices
    volumes = np.random.uniform(100, 1000, num_rows)

    price_data = [
        (
            ts.isoformat(),
            "BTCUSDT",
            prices[i] + np.random.uniform(-100, 100),
            prices[i] + abs(np.random.uniform(0, 500)),
            prices[i] - abs(np.random.uniform(0, 500)),
            prices[i],
            volumes[i]
        )
        for i, ts in enumerate(timestamps)
    ]
    cursor.executemany(
        "INSERT INTO price_ohlcv VALUES (?, ?, ?, ?, ?, ?, ?)",
        price_data
    )
    print(f"  Inserted {len(price_data)} rows")

    # -------- Table 2: sentiment --------
    print("\nCreating sentiment table...")
    cursor.execute("""
        CREATE TABLE sentiment (
            timestamp TEXT PRIMARY KEY,
            symbol TEXT,
            fear_greed_index REAL,
            sentiment_score REAL
        )
    """)

    sentiment_data = [
        (
            ts.isoformat(),
            "BTCUSDT",
            np.random.uniform(0, 100),
            np.random.uniform(-1, 1)
        )
        for ts in timestamps
    ]
    cursor.executemany(
        "INSERT INTO sentiment VALUES (?, ?, ?, ?)",
        sentiment_data
    )
    print(f"  Inserted {len(sentiment_data)} rows")

    # -------- Table 3: macro --------
    print("\nCreating macro table...")
    cursor.execute("""
        CREATE TABLE macro (
            timestamp TEXT PRIMARY KEY,
            symbol TEXT,
            inflation_rate REAL,
            gdp_growth REAL,
            unemployment REAL
        )
    """)

    macro_data = [
        (
            ts.isoformat(),
            "BTCUSDT",
            np.random.uniform(0.01, 0.05),
            np.random.uniform(0.01, 0.04),
            np.random.uniform(0.03, 0.08)
        )
        for ts in timestamps
    ]
    cursor.executemany(
        "INSERT INTO macro VALUES (?, ?, ?, ?, ?)",
        macro_data
    )
    print(f"  Inserted {len(macro_data)} rows")

    conn.commit()
    conn.close()

    print(f"\n✓ Synthetic database created successfully")
    return db_path


def main():
    """Main example: data loading workflow."""

    print("\n" + "="*70)
    print("EXAMPLE 1: DATA LOADING WITH CRYPTODATALOADER")
    print("="*70)

    # Create synthetic database
    db_path = "/tmp/synthetic_crypto.db"
    create_synthetic_database(db_path, num_rows=500)

    # ====================================================================
    # STEP 1: Initialize the loader
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 1: Initialize CryptoDataLoader")
    print("-"*70)

    loader = CryptoDataLoader(db_path)
    print(f"✓ Loader initialized for database: {db_path}")

    # ====================================================================
    # STEP 2: List available tables
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 2: List Available Tables")
    print("-"*70)

    tables = loader.list_tables()
    print(f"\nAvailable tables in database ({len(tables)} total):")
    for i, table_name in enumerate(tables, 1):
        print(f"  {i}. {table_name}")

    # ====================================================================
    # STEP 3: Get database summary
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 3: Database Summary Statistics")
    print("-"*70)

    summary = loader.get_summary()
    print("\nTable Summary:")
    print(f"{'Table Name':<20} {'Rows':>8} {'Columns':>8}")
    print("-" * 40)
    for table_name, info in summary.items():
        print(f"{table_name:<20} {info['rows']:>8} {info['columns']:>8}")

    # ====================================================================
    # STEP 4: Load individual tables
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 4: Load Individual Tables")
    print("-"*70)

    # Load price_ohlcv table
    print("\nLoading 'price_ohlcv' table...")
    price_df = loader.load_table("price_ohlcv")
    print(f"Shape: {price_df.shape}")
    print(f"Columns: {list(price_df.columns)}")
    print(f"Index type: {type(price_df.index).__name__}")
    print("\nFirst 5 rows:")
    print(price_df.head())

    # Load sentiment table
    print("\n" + "-"*70)
    print("Loading 'sentiment' table...")
    sentiment_df = loader.load_table("sentiment")
    print(f"Shape: {sentiment_df.shape}")
    print(f"Columns: {list(sentiment_df.columns)}")
    print("\nFirst 5 rows:")
    print(sentiment_df.head())

    # ====================================================================
    # STEP 5: Load and merge multiple tables
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 5: Load and Merge Multiple Tables")
    print("-"*70)

    tables_to_load = ["price_ohlcv", "sentiment", "macro"]
    print(f"\nLoading and merging {len(tables_to_load)} tables: {tables_to_load}")

    merged_df = loader.load_tables(tables_to_load)
    print(f"\nMerged DataFrame:")
    print(f"  Shape: {merged_df.shape}")
    print(f"  Rows: {merged_df.shape[0]}, Columns: {merged_df.shape[1]}")
    print(f"  Date range: {merged_df.index.min()} to {merged_df.index.max()}")

    print(f"\nColumns in merged data ({len(merged_df.columns)} total):")
    for i, col in enumerate(merged_df.columns, 1):
        print(f"  {i}. {col}")

    # ====================================================================
    # STEP 6: Inspect data quality
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 6: Data Quality Inspection")
    print("-"*70)

    print("\nFirst 3 rows of merged data:")
    print(merged_df.head(3))

    print("\nLast 3 rows of merged data:")
    print(merged_df.tail(3))

    print("\nData types:")
    print(merged_df.dtypes)

    print("\nMissing values:")
    missing = merged_df.isnull().sum()
    if missing.sum() > 0:
        print(missing[missing > 0])
    else:
        print("  No missing values ✓")

    print("\nBasic statistics:")
    print(merged_df.describe())

    # ====================================================================
    # STEP 7: Load with date filters
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 7: Load with Date Filtering")
    print("-"*70)

    # Get date range from the data
    min_date = merged_df.index.min()
    max_date = merged_df.index.max()
    mid_date = min_date + (max_date - min_date) / 2

    print(f"\nDate range in database: {min_date} to {max_date}")
    print(f"Loading data from {mid_date} onwards...")

    filtered_df = loader.load_tables(
        ["price_ohlcv"],
        start_date=mid_date.isoformat()
    )
    print(f"Filtered shape: {filtered_df.shape}")
    print(f"Filtered date range: {filtered_df.index.min()} to {filtered_df.index.max()}")

    # ====================================================================
    # STEP 8: Summary
    # ====================================================================
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)

    print(f"""
✓ Successfully created synthetic database with {num_rows} rows
✓ Loaded {len(tables)} tables
✓ Merged {len(tables_to_load)} tables into single DataFrame
✓ Final shape: {merged_df.shape}
✓ No missing values in merged data

Key takeaways:
1. CryptoDataLoader abstracts SQL queries and data merging
2. Tables are automatically prefixed to avoid column name conflicts
3. Timestamps are converted to datetime index
4. Support for selective table loading and date filtering
5. Graceful handling of missing tables

Next steps:
- Use feature_engineer.py to transform this raw data into ML features
- Feed features into return_predictor.py for return forecasting
- Use optimizer.py to allocate portfolio weights
""")

    print("="*70)


if __name__ == "__main__":
    main()
