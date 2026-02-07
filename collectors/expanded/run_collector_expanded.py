"""
Run the EXPANDED Crypto Data Collector
Collects 130+ metrics from 13 categories

Usage:
    python run_collector_expanded.py --mode once
    python run_collector_expanded.py --mode continuous --seconds 30
    python run_collector_expanded.py --mode continuous --interval 60
"""

import argparse
import sys
from crypto_data_collector_expanded import CryptoDataCollector
import logging

logger = logging.getLogger(__name__)


def collect_once(symbol="BTCUSDT", interval="1h"):
    """Collect data once and exit"""
    print("\n" + "="*80)
    print(" EXPANDED DATA COLLECTION - SINGLE RUN")
    print("="*80 + "\n")

    collector = CryptoDataCollector()
    results = collector.collect_all(symbol=symbol, interval=interval)

    print("\n" + "="*80)
    print(" COLLECTION RESULTS")
    print("="*80 + "\n")

    categories = [
        ('price', 'Category 1: Price & OHLCV'),
        ('orderbook', 'Category 2: Order Book'),
        ('derivatives', 'Category 3: Derivatives'),
        ('options', 'Category 4: Options Data'),
        ('onchain', 'Category 5: On-Chain'),
        ('sentiment', 'Category 6: Sentiment'),
        ('social', 'Category 7: Social Sentiment'),
        ('macro', 'Category 8: Macro'),
        ('alternative', 'Category 9: Alternative Data'),
        ('network', 'Category 10: Network Metrics'),
        ('exchange_metrics', 'Category 11: Exchange Metrics'),
        ('whale_data', 'Category 12: Whale Activity'),
        ('temporal', 'Category 13: Temporal')
    ]

    for key, name in categories:
        if key in results and results[key]:
            print(f"  {name:40} ✓ SUCCESS")
        else:
            print(f"  {name:40} ✗ FAILED")

    print("\n" + "="*80)
    print(" Data saved to: crypto_data/crypto_data.db")
    print(" View data: python view_data_expanded.py")
    print("="*80 + "\n")


def collect_continuous(symbol="BTCUSDT", interval_seconds=None, interval_minutes=None):
    """Collect data continuously"""
    if interval_seconds:
        print(f"\n🔄 Starting continuous collection every {interval_seconds} seconds\n")
    elif interval_minutes:
        print(f"\n🔄 Starting continuous collection every {interval_minutes} minutes\n")
    else:
        print(f"\n🔄 Starting continuous collection every 60 minutes\n")

    print("Press Ctrl+C to stop\n")
    print("="*80)

    collector = CryptoDataCollector()
    collector.start_continuous_collection(
        symbol=symbol,
        interval_seconds=interval_seconds,
        interval_minutes=interval_minutes
    )


def show_dashboard():
    """Show terminal dashboard"""
    from view_data_expanded import show_dashboard
    show_dashboard()


def main():
    parser = argparse.ArgumentParser(
        description="Expanded Crypto ML Data Collector - 130+ Metrics from 13 Categories"
    )

    parser.add_argument(
        '--mode',
        type=str,
        choices=['once', 'continuous', 'dashboard'],
        default='once',
        help='Collection mode (once, continuous, or dashboard)'
    )

    parser.add_argument(
        '--symbol',
        type=str,
        default='BTCUSDT',
        help='Trading symbol (default: BTCUSDT)'
    )

    parser.add_argument(
        '--interval',
        type=int,
        default=None,
        help='Update interval in MINUTES for continuous mode (e.g., 60 for hourly)'
    )

    parser.add_argument(
        '--seconds',
        type=int,
        default=None,
        help='Update interval in SECONDS (overrides --interval). Example: --seconds 30'
    )

    args = parser.parse_args()

    try:
        if args.mode == 'once':
            collect_once(symbol=args.symbol)

        elif args.mode == 'continuous':
            collect_continuous(
                symbol=args.symbol,
                interval_seconds=args.seconds,
                interval_minutes=args.interval
            )

        elif args.mode == 'dashboard':
            show_dashboard()

    except KeyboardInterrupt:
        print("\n\n⏸️  Collection stopped by user\n")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error: {e}\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
