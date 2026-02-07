"""
Quick Data Viewer - Simple script to view your crypto data
Usage: python view_data.py
"""

import sqlite3
import pandas as pd
from datetime import datetime

# Connect to database
conn = sqlite3.connect('crypto_data/crypto_data.db')

print("\n" + "="*80)
print(" 📊 CRYPTO DATA VIEWER")
print("="*80 + "\n")

# Count records in each table
tables = ['price_ohlcv', 'derivatives', 'sentiment', 'macro', 'alternative']

print("📁 DATA SUMMARY:")
print("-" * 80)
for table in tables:
    try:
        count = pd.read_sql_query(f"SELECT COUNT(*) as count FROM {table}", conn)
        print(f"  {table:20} : {count['count'][0]:,} records")
    except:
        print(f"  {table:20} : 0 records")

print()

# Latest Price Data
print("-" * 80)
print("💰 LATEST PRICE DATA:")
print("-" * 80)
try:
    df = pd.read_sql_query("""
        SELECT timestamp, symbol, close, volume, high, low
        FROM price_ohlcv
        ORDER BY timestamp DESC
        LIMIT 5
    """, conn)

    if not df.empty:
        df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms')
        print(df[['datetime', 'symbol', 'close', 'volume', 'high', 'low']].to_string(index=False))
    else:
        print("  No data yet")
except Exception as e:
    print(f"  Error: {e}")

print()

# Latest Derivatives Data
print("-" * 80)
print("📈 LATEST DERIVATIVES DATA:")
print("-" * 80)
try:
    df = pd.read_sql_query("""
        SELECT timestamp, symbol, funding_rate, open_interest, long_short_ratio
        FROM derivatives
        ORDER BY timestamp DESC
        LIMIT 5
    """, conn)

    if not df.empty:
        df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms')
        df['funding_pct'] = df['funding_rate'] * 100
        print(df[['datetime', 'symbol', 'funding_pct', 'open_interest', 'long_short_ratio']].to_string(index=False))
    else:
        print("  No data yet")
except Exception as e:
    print(f"  Error: {e}")

print()

# Latest Sentiment Data
print("-" * 80)
print("😨 LATEST SENTIMENT DATA:")
print("-" * 80)
try:
    df = pd.read_sql_query("""
        SELECT timestamp, fear_greed_index, fear_greed_classification
        FROM sentiment
        ORDER BY timestamp DESC
        LIMIT 5
    """, conn)

    if not df.empty:
        df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms')
        print(df[['datetime', 'fear_greed_index', 'fear_greed_classification']].to_string(index=False))

        # Interpretation
        latest = df.iloc[0]
        fng = latest['fear_greed_index']
        print(f"\n  Current Fear & Greed: {fng}/100 ({latest['fear_greed_classification']})")

        if fng < 25:
            print("  💡 Interpretation: EXTREME FEAR - Potential buy opportunity")
        elif fng < 45:
            print("  💡 Interpretation: FEAR - Market cautious")
        elif fng < 55:
            print("  💡 Interpretation: NEUTRAL - Market balanced")
        elif fng < 75:
            print("  💡 Interpretation: GREED - Market optimistic")
        else:
            print("  💡 Interpretation: EXTREME GREED - Potential sell opportunity")
    else:
        print("  No data yet")
except Exception as e:
    print(f"  Error: {e}")

print()

# Latest Alternative Data
print("-" * 80)
print("🔀 LATEST ALTERNATIVE DATA:")
print("-" * 80)
try:
    df = pd.read_sql_query("""
        SELECT timestamp, btc_dominance, total_crypto_mcap, defi_tvl
        FROM alternative
        ORDER BY timestamp DESC
        LIMIT 5
    """, conn)

    if not df.empty:
        df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms')
        df['mcap_B'] = df['total_crypto_mcap'] / 1e9
        df['tvl_B'] = df['defi_tvl'] / 1e9
        print(df[['datetime', 'btc_dominance', 'mcap_B', 'tvl_B']].to_string(index=False))

        # Interpretation
        latest = df.iloc[0]
        btc_dom = latest['btc_dominance']
        print(f"\n  BTC Dominance: {btc_dom:.1f}%")

        if btc_dom > 55:
            print("  💡 Interpretation: High BTC dominance - Money flowing to BTC (risk-off)")
        elif btc_dom < 45:
            print("  💡 Interpretation: Low BTC dominance - Money flowing to alts (risk-on)")
        else:
            print("  💡 Interpretation: Balanced dominance - Market neutral")
    else:
        print("  No data yet")
except Exception as e:
    print(f"  Error: {e}")

print()

# Combined Latest Snapshot
print("-" * 80)
print("📸 LATEST COMBINED SNAPSHOT:")
print("-" * 80)
try:
    df = pd.read_sql_query("""
        SELECT
            p.timestamp,
            p.close as btc_price,
            d.funding_rate,
            s.fear_greed_index,
            a.btc_dominance
        FROM price_ohlcv p
        LEFT JOIN derivatives d ON p.timestamp = d.timestamp
        LEFT JOIN sentiment s ON p.timestamp = s.timestamp
        LEFT JOIN alternative a ON p.timestamp = a.timestamp
        ORDER BY p.timestamp DESC
        LIMIT 1
    """, conn)

    if not df.empty:
        row = df.iloc[0]
        dt = pd.to_datetime(row['timestamp'], unit='ms')

        print(f"\n  Time: {dt}")
        print(f"  BTC Price: ${row['btc_price']:,.2f}")
        print(f"  Funding Rate: {row['funding_rate']*100:.4f}%")
        print(f"  Fear & Greed: {row['fear_greed_index']}/100")
        print(f"  BTC Dominance: {row['btc_dominance']:.1f}%")

        # Quick market interpretation
        print("\n  🎯 QUICK MARKET READ:")

        # Funding analysis
        if row['funding_rate'] > 0.01:
            print("    ⚠️  Very high funding - Overleveraged longs, squeeze risk")
        elif row['funding_rate'] < -0.01:
            print("    ⚠️  Negative funding - Overleveraged shorts, short squeeze risk")
        else:
            print("    ✅ Balanced funding - Neutral positioning")

        # Sentiment analysis
        if row['fear_greed_index'] < 30:
            print("    💡 Extreme fear - Contrarian buy signal")
        elif row['fear_greed_index'] > 70:
            print("    💡 Extreme greed - Contrarian sell signal")

    else:
        print("  No combined data yet")
except Exception as e:
    print(f"  Error: {e}")

print()
print("="*80)
print(" 💡 TIP: Use 'python read_data.py' for interactive menu with more options")
print("="*80 + "\n")

conn.close()
