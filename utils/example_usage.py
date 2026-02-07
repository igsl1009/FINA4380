"""
Example Usage Script for Crypto ML Trading Data Collector

This script demonstrates all features of the data collection system
based on the "Complete Data Source Universe v2.0" document.
"""

import pandas as pd
import time
from crypto_data_collector import CryptoDataCollector
from dashboard import CryptoDashboard


def example_1_basic_collection():
    """Example 1: Basic data collection"""
    print("\n" + "="*70)
    print("EXAMPLE 1: Basic Data Collection")
    print("="*70 + "\n")

    # Initialize collector
    collector = CryptoDataCollector(data_dir="crypto_data")

    # Collect data once
    print("Collecting data for BTCUSDT...")
    results = collector.collect_all(symbol="BTCUSDT", interval="1h")

    # Display results
    for category, data in results.items():
        print(f"\n{category.upper()}:")
        if data:
            for key, value in list(data.items())[:5]:  # Show first 5 items
                print(f"  {key}: {value}")
        else:
            print("  No data")

    print("\n✓ Basic collection complete!")


def example_2_multiple_symbols():
    """Example 2: Collect data for multiple cryptocurrencies"""
    print("\n" + "="*70)
    print("EXAMPLE 2: Multiple Symbols Collection")
    print("="*70 + "\n")

    collector = CryptoDataCollector(data_dir="crypto_data")

    symbols = ["BTCUSDT", "ETHUSDT", "BNBUSDT"]

    for symbol in symbols:
        print(f"\nCollecting {symbol}...")
        results = collector.collect_all(symbol=symbol, interval="1h")

        # Show price info
        if results.get('price'):
            price = results['price'].get('close', 'N/A')
            volume = results['price'].get('volume', 'N/A')
            print(f"  Price: ${price}")
            print(f"  Volume: {volume}")

    print("\n✓ Multi-symbol collection complete!")


def example_3_query_database():
    """Example 3: Query and analyze stored data"""
    print("\n" + "="*70)
    print("EXAMPLE 3: Database Queries")
    print("="*70 + "\n")

    collector = CryptoDataCollector(data_dir="crypto_data")

    # Get latest combined data
    print("Fetching latest data from database...")
    df = collector.get_latest_data()

    if not df.empty:
        print(f"\nData shape: {df.shape}")
        print("\nColumns available:")
        for col in df.columns:
            print(f"  - {col}")

        print("\nLatest 5 records:")
        print(df.head().to_string())

        # Calculate some statistics
        if 'price' in df.columns:
            print(f"\nPrice Statistics:")
            print(f"  Current: ${df['price'].iloc[0]:,.2f}")
            print(f"  Min: ${df['price'].min():,.2f}")
            print(f"  Max: ${df['price'].max():,.2f}")
            print(f"  Mean: ${df['price'].mean():,.2f}")
    else:
        print("No data in database yet. Run data collection first.")

    print("\n✓ Database query complete!")


def example_4_temporal_features():
    """Example 4: Calculate temporal features"""
    print("\n" + "="*70)
    print("EXAMPLE 4: Temporal Features (Category 8)")
    print("="*70 + "\n")

    collector = CryptoDataCollector(data_dir="crypto_data")

    # Get temporal features
    temporal_data = collector.collectors['temporal'].collect("BTCUSDT", "1h")

    print("Temporal features calculated:")
    for key, value in temporal_data.items():
        print(f"  {key:20} : {value:.4f}" if isinstance(value, float) else f"  {key:20} : {value}")

    # Interpret sessions
    print("\nCurrent Trading Session:")
    if temporal_data.get('asia_session'):
        print("  🌏 Asia Session (0-8 UTC)")
    elif temporal_data.get('europe_session'):
        print("  🇪🇺 Europe Session (7-16 UTC)")
    elif temporal_data.get('us_session'):
        print("  🇺🇸 US Session (13-21 UTC)")

    if temporal_data.get('is_weekend'):
        print("  📅 Weekend (Lower volume expected)")

    print(f"\n  ⏰ Hours to next funding: {temporal_data.get('hours_to_funding', 'N/A')}")

    print("\n✓ Temporal features complete!")


def example_5_sentiment_analysis():
    """Example 5: Sentiment data analysis"""
    print("\n" + "="*70)
    print("EXAMPLE 5: Sentiment Analysis (Category 5)")
    print("="*70 + "\n")

    collector = CryptoDataCollector(data_dir="crypto_data")

    # Collect sentiment data
    sentiment = collector.collectors['sentiment'].collect("BTCUSDT", "1h")

    if sentiment:
        fng_value = sentiment.get('fear_greed_index', 0)
        fng_class = sentiment.get('fear_greed_classification', 'Unknown')

        print(f"Fear & Greed Index: {fng_value}/100")
        print(f"Classification: {fng_class}")

        # Interpretation
        print("\nInterpretation:")
        if fng_value <= 25:
            print("  🔴 EXTREME FEAR - Potential buying opportunity (contrarian)")
        elif fng_value <= 45:
            print("  🟠 FEAR - Market is cautious")
        elif fng_value <= 55:
            print("  🟡 NEUTRAL - Market is balanced")
        elif fng_value <= 75:
            print("  🟢 GREED - Market is optimistic")
        else:
            print("  🟢 EXTREME GREED - Potential selling opportunity (contrarian)")

    else:
        print("No sentiment data available")

    print("\n✓ Sentiment analysis complete!")


def example_6_derivatives_metrics():
    """Example 6: Derivatives market analysis"""
    print("\n" + "="*70)
    print("EXAMPLE 6: Derivatives Metrics (Category 3)")
    print("="*70 + "\n")

    collector = CryptoDataCollector(data_dir="crypto_data")

    # Collect derivatives data
    deriv = collector.collectors['derivatives'].collect("BTCUSDT", "1h")

    if deriv:
        funding = deriv.get('funding_rate', 0)
        oi = deriv.get('open_interest', 0)
        ls_ratio = deriv.get('long_short_ratio', 0)

        print(f"Funding Rate: {funding*100:.4f}%")
        print(f"Annualized: {funding*3*365*100:.2f}%")
        print(f"Open Interest: {oi:,.0f}")
        print(f"Long/Short Ratio: {ls_ratio:.2f}")

        # Interpretation
        print("\nInterpretation:")

        # Funding rate
        if funding > 0.01:
            print("  📈 High positive funding - Longs paying shorts")
            print("     → Overleveraged longs, potential for squeeze")
        elif funding < -0.01:
            print("  📉 Negative funding - Shorts paying longs")
            print("     → Overleveraged shorts, potential for short squeeze")
        else:
            print("  ➡️  Balanced funding - Neutral positioning")

        # Long/Short ratio
        if ls_ratio > 1.5:
            print(f"  📊 High L/S ratio ({ls_ratio:.2f}) - Crowded long")
        elif ls_ratio < 0.67:
            print(f"  📊 Low L/S ratio ({ls_ratio:.2f}) - Crowded short")

    else:
        print("No derivatives data available")

    print("\n✓ Derivatives analysis complete!")


def example_7_macro_correlation():
    """Example 7: Macro asset correlation"""
    print("\n" + "="*70)
    print("EXAMPLE 7: Macro Correlation (Category 6)")
    print("="*70 + "\n")

    collector = CryptoDataCollector(data_dir="crypto_data")

    # Collect macro data
    macro = collector.collectors['macro'].collect("BTCUSDT", "1h")

    if macro:
        print("Current Macro Prices:")
        print(f"  S&P 500 (SPY): ${macro.get('spy_close', 0):.2f}")
        print(f"  NASDAQ (QQQ): ${macro.get('qqq_close', 0):.2f}")
        print(f"  VIX (Fear): {macro.get('vix_close', 0):.2f}")
        print(f"  Dollar (DXY): {macro.get('dxy_close', 0):.2f}")
        print(f"  Gold: ${macro.get('gold_close', 0):.2f}")

        # Simple interpretation
        vix = macro.get('vix_close', 0)
        print("\nMarket Risk Assessment:")
        if vix > 30:
            print("  ⚠️  HIGH RISK - VIX > 30 (Elevated fear)")
        elif vix > 20:
            print("  ⚡ MEDIUM RISK - VIX 20-30 (Moderate volatility)")
        else:
            print("  ✅ LOW RISK - VIX < 20 (Low volatility)")

    else:
        print("No macro data available")

    print("\n✓ Macro correlation complete!")


def example_8_export_data():
    """Example 8: Export data to CSV"""
    print("\n" + "="*70)
    print("EXAMPLE 8: Data Export")
    print("="*70 + "\n")

    collector = CryptoDataCollector(data_dir="crypto_data")

    print("Exporting all data to CSV files...")
    collector.export_to_csv()

    import os
    export_dir = collector.data_dir / "exports"

    if export_dir.exists():
        print(f"\nExported files in: {export_dir}")
        for file in os.listdir(export_dir):
            if file.endswith('.csv'):
                filepath = export_dir / file
                size = os.path.getsize(filepath)
                print(f"  ✓ {file:20} ({size:,} bytes)")

    print("\n✓ Data export complete!")


def example_9_generate_dashboard():
    """Example 9: Generate HTML dashboard"""
    print("\n" + "="*70)
    print("EXAMPLE 9: Generate Interactive Dashboard")
    print("="*70 + "\n")

    try:
        dashboard = CryptoDashboard()

        output_file = "crypto_dashboard_example.html"
        print(f"Generating dashboard: {output_file}")

        dashboard.generate_html_report(output_file)

        print(f"\n✓ Dashboard generated!")
        print(f"  Open {output_file} in your browser to view")

        dashboard.close()

    except FileNotFoundError:
        print("⚠️  No data available. Run data collection first.")


def example_10_continuous_monitoring():
    """Example 10: Continuous monitoring (demo)"""
    print("\n" + "="*70)
    print("EXAMPLE 10: Continuous Monitoring (Demo)")
    print("="*70 + "\n")

    collector = CryptoDataCollector(data_dir="crypto_data")

    print("Starting continuous collection (will run 3 times as demo)...")
    print("In production, remove the counter to run indefinitely.\n")

    for i in range(3):
        print(f"\n[{i+1}/3] Collecting data...")

        results = collector.collect_all(symbol="BTCUSDT", interval="1h")

        # Show key metrics
        if results.get('price'):
            price = results['price'].get('close')
            print(f"  💰 Price: ${price:,.2f}")

        if results.get('derivatives'):
            funding = results['derivatives'].get('funding_rate', 0)
            print(f"  📊 Funding: {funding*100:.4f}%")

        if results.get('sentiment'):
            fng = results['sentiment'].get('fear_greed_index')
            print(f"  😨 Fear & Greed: {fng}")

        if i < 2:  # Don't wait on last iteration
            wait_time = 5  # 5 seconds for demo (use 3600 for hourly)
            print(f"\n  ⏳ Waiting {wait_time} seconds...")
            time.sleep(wait_time)

    print("\n✓ Continuous monitoring demo complete!")
    print("  In production: collector.start_continuous_collection(interval_minutes=60)")


def run_all_examples():
    """Run all examples"""
    print("\n" + "="*70)
    print(" CRYPTO ML TRADING DATA COLLECTOR - COMPLETE EXAMPLES")
    print(" Based on: Complete Data Source Universe v2.0")
    print("="*70)

    examples = [
        ("Basic Collection", example_1_basic_collection),
        ("Multiple Symbols", example_2_multiple_symbols),
        ("Database Queries", example_3_query_database),
        ("Temporal Features", example_4_temporal_features),
        ("Sentiment Analysis", example_5_sentiment_analysis),
        ("Derivatives Metrics", example_6_derivatives_metrics),
        ("Macro Correlation", example_7_macro_correlation),
        ("Data Export", example_8_export_data),
        ("Generate Dashboard", example_9_generate_dashboard),
        ("Continuous Monitoring", example_10_continuous_monitoring),
    ]

    for i, (name, func) in enumerate(examples, 1):
        print(f"\n\n{'='*70}")
        print(f"Running Example {i}/{len(examples)}: {name}")
        print(f"{'='*70}")

        try:
            func()
            print(f"\n✅ Example {i} completed successfully!")
        except Exception as e:
            print(f"\n❌ Example {i} failed: {e}")

        if i < len(examples):
            input("\nPress Enter to continue to next example...")

    print("\n\n" + "="*70)
    print(" ALL EXAMPLES COMPLETE!")
    print("="*70 + "\n")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        # Run specific example
        example_num = sys.argv[1]
        examples = {
            '1': example_1_basic_collection,
            '2': example_2_multiple_symbols,
            '3': example_3_query_database,
            '4': example_4_temporal_features,
            '5': example_5_sentiment_analysis,
            '6': example_6_derivatives_metrics,
            '7': example_7_macro_correlation,
            '8': example_8_export_data,
            '9': example_9_generate_dashboard,
            '10': example_10_continuous_monitoring,
        }

        if example_num in examples:
            examples[example_num]()
        else:
            print(f"Example {example_num} not found.")
            print(f"Available examples: 1-{len(examples)}")
    else:
        # Run all examples
        run_all_examples()
