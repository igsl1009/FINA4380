"""
Simple script to run the crypto data collector

Usage:
    python run_collector.py --mode once          # Collect data once
    python run_collector.py --mode continuous    # Continuous collection
    python run_collector.py --mode dashboard     # View dashboard
"""

import argparse
import sys
from crypto_data_collector import CryptoDataCollector
from pathlib import Path


def collect_once(symbol="BTCUSDT", interval="1h"):
    """Collect data once and display results"""
    print("\n" + "="*70)
    print(" CRYPTO ML TRADING DATA COLLECTOR")
    print(" Based on: Complete Data Source Universe v2.0")
    print("="*70 + "\n")

    collector = CryptoDataCollector(data_dir="crypto_data")

    print(f"Collecting data for {symbol} at {interval} interval...\n")

    results = collector.collect_all(symbol=symbol, interval=interval)

    # Display summary
    print("\n" + "="*70)
    print(" COLLECTION SUMMARY")
    print("="*70)

    categories = {
        'price': 'Category 1: Price & OHLCV',
        'derivatives': 'Category 3: Derivatives',
        'onchain': 'Category 4: On-Chain',
        'sentiment': 'Category 5: Sentiment',
        'macro': 'Category 6: Cross-Asset & Macro',
        'alternative': 'Category 7: Alternative Data',
        'temporal': 'Category 8: Temporal Features'
    }

    for key, title in categories.items():
        data = results.get(key)
        status = "✓ SUCCESS" if data else "✗ NO DATA"
        count = len(data) if data else 0
        print(f"{status:12} | {title:40} | {count:2} fields")

    # Get and display latest combined data
    print("\n" + "="*70)
    print(" LATEST DATA PREVIEW")
    print("="*70 + "\n")

    df = collector.get_latest_data()
    if not df.empty:
        print(df.head().to_string())
    else:
        print("No data available yet.")

    # Export data
    print("\n" + "="*70)
    print(" EXPORTING DATA")
    print("="*70 + "\n")

    collector.export_to_csv()
    print(f"Data exported to: {collector.data_dir / 'exports'}")

    print("\n" + "="*70)
    print(" COLLECTION COMPLETE")
    print("="*70 + "\n")


def collect_continuous(symbol="BTCUSDT", interval_seconds=None, interval_minutes=None):
    """Start continuous data collection"""
    print("\n" + "="*70)
    print(" STARTING CONTINUOUS DATA COLLECTION")
    print(f" Symbol: {symbol}")

    if interval_seconds:
        print(f" Update Interval: {interval_seconds} seconds")
    elif interval_minutes:
        print(f" Update Interval: {interval_minutes} minutes")
    else:
        print(f" Update Interval: 60 minutes (default)")

    print(" Press Ctrl+C to stop")
    print("="*70 + "\n")

    collector = CryptoDataCollector(data_dir="crypto_data")

    try:
        collector.start_continuous_collection(
            symbol=symbol,
            interval_seconds=interval_seconds,
            interval_minutes=interval_minutes
        )
    except KeyboardInterrupt:
        print("\n\nStopping data collection...")
        print("Data has been saved to the database.")


def show_dashboard():
    """Display a simple text-based dashboard"""
    import pandas as pd
    import sqlite3

    collector = CryptoDataCollector(data_dir="crypto_data")

    print("\n" + "="*70)
    print(" CRYPTO DATA DASHBOARD")
    print("="*70 + "\n")

    conn = sqlite3.connect(collector.db_path)

    # Get record counts
    tables = ['price_ohlcv', 'derivatives', 'sentiment', 'macro', 'alternative']

    print("DATABASE STATISTICS:")
    print("-" * 70)
    for table in tables:
        try:
            count = pd.read_sql_query(f"SELECT COUNT(*) as count FROM {table}", conn)
            print(f"  {table:20} : {count['count'][0]:,} records")
        except:
            print(f"  {table:20} : 0 records")

    # Latest price data
    print("\n" + "-" * 70)
    print("LATEST PRICE DATA:")
    print("-" * 70)
    try:
        df = pd.read_sql_query("""
            SELECT timestamp, symbol, close, volume, high, low
            FROM price_ohlcv
            ORDER BY timestamp DESC
            LIMIT 5
        """, conn)

        if not df.empty:
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            print(df.to_string(index=False))
        else:
            print("No price data available")
    except Exception as e:
        print(f"Error: {e}")

    # Latest derivatives data
    print("\n" + "-" * 70)
    print("LATEST DERIVATIVES DATA:")
    print("-" * 70)
    try:
        df = pd.read_sql_query("""
            SELECT timestamp, symbol, funding_rate, open_interest, long_short_ratio
            FROM derivatives
            ORDER BY timestamp DESC
            LIMIT 5
        """, conn)

        if not df.empty:
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            print(df.to_string(index=False))
        else:
            print("No derivatives data available")
    except Exception as e:
        print(f"Error: {e}")

    # Latest sentiment
    print("\n" + "-" * 70)
    print("LATEST SENTIMENT:")
    print("-" * 70)
    try:
        df = pd.read_sql_query("""
            SELECT timestamp, fear_greed_index, fear_greed_classification
            FROM sentiment
            ORDER BY timestamp DESC
            LIMIT 5
        """, conn)

        if not df.empty:
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            print(df.to_string(index=False))
        else:
            print("No sentiment data available")
    except Exception as e:
        print(f"Error: {e}")

    conn.close()

    print("\n" + "="*70)
    print(" END OF DASHBOARD")
    print("="*70 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description='Crypto ML Trading Data Collector',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_collector.py --mode once                      # Collect data once
  python run_collector.py --mode continuous                # Continuous collection (60 min)
  python run_collector.py --mode continuous --interval 15  # Every 15 minutes
  python run_collector.py --mode continuous --seconds 30   # Every 30 seconds
  python run_collector.py --mode dashboard                 # View dashboard
  python run_collector.py --symbol ETHUSDT                 # Collect ETH data
        """
    )

    parser.add_argument(
        '--mode',
        choices=['once', 'continuous', 'dashboard'],
        default='once',
        help='Collection mode (default: once)'
    )

    parser.add_argument(
        '--symbol',
        default='BTCUSDT',
        help='Trading symbol (default: BTCUSDT)'
    )

    parser.add_argument(
        '--interval',
        type=int,
        default=None,
        help='Update interval in minutes for continuous mode (default: 60)'
    )

    parser.add_argument(
        '--seconds',
        type=int,
        default=None,
        help='Update interval in seconds (overrides --interval). Example: --seconds 30'
    )

    args = parser.parse_args()

    if args.mode == 'once':
        collect_once(symbol=args.symbol)
    elif args.mode == 'continuous':
        # Set defaults if neither is specified
        interval_seconds = args.seconds
        interval_minutes = args.interval if args.interval is not None else (60 if args.seconds is None else None)

        collect_continuous(
            symbol=args.symbol,
            interval_seconds=interval_seconds,
            interval_minutes=interval_minutes
        )
    elif args.mode == 'dashboard':
        show_dashboard()


if __name__ == "__main__":
    main()
