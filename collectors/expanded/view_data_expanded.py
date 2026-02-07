"""
View EXPANDED Crypto Data - All 11 Categories
Shows 100+ metrics collected from free APIs

Usage: python view_data_expanded.py
"""

import sqlite3
import pandas as pd
from datetime import datetime

# Connect to database
db_path = 'crypto_data/crypto_data.db'
conn = sqlite3.connect(db_path)

print("\n" + "="*100)
print(" 📊 EXPANDED CRYPTO DATA VIEWER - 11 CATEGORIES")
print("="*100 + "\n")

# ====================================================================================
# DATA SUMMARY
# ====================================================================================

print("📁 DATA SUMMARY:")
print("-" * 100)

tables = [
    ('price_ohlcv', 'Price & OHLCV'),
    ('orderbook', 'Order Book'),
    ('derivatives', 'Derivatives'),
    ('onchain', 'On-Chain'),
    ('sentiment', 'Sentiment'),
    ('social_sentiment', 'Social Sentiment'),
    ('macro', 'Macro'),
    ('alternative', 'Alternative Data'),
    ('network_metrics', 'Network Metrics'),
    ('exchange_metrics', 'Exchange Metrics'),
    ('temporal', 'Temporal')
]

for table, name in tables:
    try:
        count = pd.read_sql_query(f"SELECT COUNT(*) as count FROM {table}", conn)
        records = count['count'][0]
        status = "✅" if records > 0 else "⚠️ "
        print(f"  {status} {name:25} : {records:,} records")
    except:
        print(f"  ❌ {name:25} : Table not found")

print()

# ====================================================================================
# CATEGORY 1: PRICE & OHLCV
# ====================================================================================

print("-" * 100)
print("💰 CATEGORY 1: PRICE & OHLCV (Latest 3)")
print("-" * 100)
try:
    df = pd.read_sql_query("""
        SELECT timestamp, symbol, open, high, low, close, volume
        FROM price_ohlcv
        ORDER BY timestamp DESC
        LIMIT 3
    """, conn)

    if not df.empty:
        df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms')
        print(df[['datetime', 'symbol', 'close', 'high', 'low', 'volume']].to_string(index=False))
    else:
        print("  No data yet")
except Exception as e:
    print(f"  Error: {e}")

print()

# ====================================================================================
# CATEGORY 2: ORDER BOOK
# ====================================================================================

print("-" * 100)
print("📚 CATEGORY 2: ORDER BOOK (Latest 3)")
print("-" * 100)
try:
    df = pd.read_sql_query("""
        SELECT timestamp, symbol, bid_price, ask_price, spread_pct,
               bid_volume_10, ask_volume_10, imbalance_ratio
        FROM orderbook
        ORDER BY timestamp DESC
        LIMIT 3
    """, conn)

    if not df.empty:
        df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms')
        print(df[['datetime', 'bid_price', 'ask_price', 'spread_pct', 'imbalance_ratio']].to_string(index=False))

        latest = df.iloc[0]
        imbalance = latest['imbalance_ratio']
        if imbalance > 1.5:
            print(f"\n  💡 Interpretation: Strong buy pressure (imbalance = {imbalance:.2f})")
        elif imbalance < 0.7:
            print(f"\n  💡 Interpretation: Strong sell pressure (imbalance = {imbalance:.2f})")
        else:
            print(f"\n  💡 Interpretation: Balanced order book (imbalance = {imbalance:.2f})")
    else:
        print("  No data yet")
except Exception as e:
    print(f"  Error: {e}")

print()

# ====================================================================================
# CATEGORY 3: DERIVATIVES
# ====================================================================================

print("-" * 100)
print("📈 CATEGORY 3: DERIVATIVES (Latest 3)")
print("-" * 100)
try:
    df = pd.read_sql_query("""
        SELECT timestamp, symbol, funding_rate, open_interest,
               long_short_ratio, total_liquidations
        FROM derivatives
        ORDER BY timestamp DESC
        LIMIT 3
    """, conn)

    if not df.empty:
        df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms')
        df['funding_pct'] = df['funding_rate'] * 100
        print(df[['datetime', 'funding_pct', 'open_interest', 'long_short_ratio', 'total_liquidations']].to_string(index=False))

        latest = df.iloc[0]
        funding = latest['funding_rate']
        if funding > 0.01:
            print(f"\n  💡 Interpretation: Very high funding ({funding*100:.4f}%) - Overleveraged longs")
        elif funding < -0.01:
            print(f"\n  💡 Interpretation: Negative funding ({funding*100:.4f}%) - Overleveraged shorts")
        else:
            print(f"\n  💡 Interpretation: Balanced funding ({funding*100:.4f}%)")
    else:
        print("  No data yet")
except Exception as e:
    print(f"  Error: {e}")

print()

# ====================================================================================
# CATEGORY 4: ON-CHAIN
# ====================================================================================

print("-" * 100)
print("⛓️  CATEGORY 4: ON-CHAIN METRICS (Latest)")
print("-" * 100)
try:
    df = pd.read_sql_query("""
        SELECT timestamp, hash_rate, mining_difficulty, mempool_size,
               transaction_count_24h, active_addresses_24h, avg_transaction_fee
        FROM onchain
        ORDER BY timestamp DESC
        LIMIT 1
    """, conn)

    if not df.empty:
        df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms')
        latest = df.iloc[0]

        print(f"  Time: {latest['datetime']}")
        print(f"  Hash Rate: {latest['hash_rate']:,.0f} TH/s")
        print(f"  Mining Difficulty: {latest['mining_difficulty']:,.0f}")
        print(f"  Mempool Size: {latest['mempool_size']:,} transactions")
        print(f"  Transactions (24h): {latest['transaction_count_24h']:,}")
        print(f"  Active Addresses (24h): {latest['active_addresses_24h']:,}")
        print(f"  Avg Transaction Fee: {latest['avg_transaction_fee']:.8f} BTC")

        if latest['mempool_size'] > 50000:
            print("\n  💡 Interpretation: High mempool congestion - Network busy")
        else:
            print("\n  💡 Interpretation: Normal mempool - Network healthy")
    else:
        print("  No data yet")
except Exception as e:
    print(f"  Error: {e}")

print()

# ====================================================================================
# CATEGORY 5: SENTIMENT
# ====================================================================================

print("-" * 100)
print("😨 CATEGORY 5: SENTIMENT (Latest 3)")
print("-" * 100)
try:
    df = pd.read_sql_query("""
        SELECT timestamp, fear_greed_index, fear_greed_classification
        FROM sentiment
        ORDER BY timestamp DESC
        LIMIT 3
    """, conn)

    if not df.empty:
        df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms')
        print(df[['datetime', 'fear_greed_index', 'fear_greed_classification']].to_string(index=False))

        latest = df.iloc[0]
        fng = latest['fear_greed_index']
        if fng < 25:
            print(f"\n  💡 Interpretation: EXTREME FEAR ({fng}) - Potential buy opportunity")
        elif fng > 75:
            print(f"\n  💡 Interpretation: EXTREME GREED ({fng}) - Potential sell opportunity")
        else:
            print(f"\n  💡 Interpretation: {latest['fear_greed_classification']} ({fng})")
    else:
        print("  No data yet")
except Exception as e:
    print(f"  Error: {e}")

print()

# ====================================================================================
# CATEGORY 6: SOCIAL SENTIMENT
# ====================================================================================

print("-" * 100)
print("🗣️  CATEGORY 6: SOCIAL SENTIMENT (Latest)")
print("-" * 100)
try:
    df = pd.read_sql_query("""
        SELECT timestamp, twitter_mentions_24h, reddit_posts_24h,
               social_volume_24h, sentiment_score, bullish_pct, bearish_pct
        FROM social_sentiment
        ORDER BY timestamp DESC
        LIMIT 1
    """, conn)

    if not df.empty:
        df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms')
        latest = df.iloc[0]

        print(f"  Time: {latest['datetime']}")
        print(f"  Twitter Mentions (24h): {latest['twitter_mentions_24h']:,}")
        print(f"  Reddit Posts (24h): {latest['reddit_posts_24h']:,}")
        print(f"  Total Social Volume: {latest['social_volume_24h']:,}")
        print(f"  Sentiment Score: {latest['sentiment_score']:.1f}/100")
        print(f"  Bullish: {latest['bullish_pct']:.1f}% | Bearish: {latest['bearish_pct']:.1f}%")

        if latest['bullish_pct'] > 60:
            print("\n  💡 Interpretation: Strong bullish social sentiment")
        elif latest['bearish_pct'] > 60:
            print("\n  💡 Interpretation: Strong bearish social sentiment")
        else:
            print("\n  💡 Interpretation: Neutral social sentiment")
    else:
        print("  No data yet")
except Exception as e:
    print(f"  Error: {e}")

print()

# ====================================================================================
# CATEGORY 7: MACRO
# ====================================================================================

print("-" * 100)
print("📊 CATEGORY 7: MACRO MARKETS (Latest 3)")
print("-" * 100)
try:
    df = pd.read_sql_query("""
        SELECT timestamp, spy_close, vix_close, dxy_close, gold_close
        FROM macro
        ORDER BY timestamp DESC
        LIMIT 3
    """, conn)

    if not df.empty:
        df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms')
        print(df[['datetime', 'spy_close', 'vix_close', 'dxy_close', 'gold_close']].to_string(index=False))

        latest = df.iloc[0]
        vix = latest['vix_close']
        if vix > 30:
            print(f"\n  💡 Interpretation: High VIX ({vix:.2f}) - Market fear/volatility")
        elif vix < 15:
            print(f"\n  💡 Interpretation: Low VIX ({vix:.2f}) - Market complacency")
        else:
            print(f"\n  💡 Interpretation: Normal VIX ({vix:.2f})")
    else:
        print("  No data yet")
except Exception as e:
    print(f"  Error: {e}")

print()

# ====================================================================================
# CATEGORY 8: ALTERNATIVE DATA
# ====================================================================================

print("-" * 100)
print("🔀 CATEGORY 8: ALTERNATIVE DATA (Latest)")
print("-" * 100)
try:
    df = pd.read_sql_query("""
        SELECT timestamp, btc_dominance, total_crypto_mcap, defi_tvl,
               stablecoin_mcap
        FROM alternative
        ORDER BY timestamp DESC
        LIMIT 1
    """, conn)

    if not df.empty:
        df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms')
        latest = df.iloc[0]

        print(f"  Time: {latest['datetime']}")
        print(f"  BTC Dominance: {latest['btc_dominance']:.2f}%")
        print(f"  Total Crypto Market Cap: ${latest['total_crypto_mcap']/1e9:.2f}B")
        print(f"  DeFi TVL: ${latest['defi_tvl']/1e9:.2f}B")
        print(f"  Stablecoin Market Cap: ${latest['stablecoin_mcap']/1e9:.2f}B")

        btc_dom = latest['btc_dominance']
        if btc_dom > 55:
            print(f"\n  💡 Interpretation: High BTC dominance ({btc_dom:.1f}%) - Risk-off, flight to BTC")
        elif btc_dom < 45:
            print(f"\n  💡 Interpretation: Low BTC dominance ({btc_dom:.1f}%) - Risk-on, altcoin season")
        else:
            print(f"\n  💡 Interpretation: Balanced dominance ({btc_dom:.1f}%)")
    else:
        print("  No data yet")
except Exception as e:
    print(f"  Error: {e}")

print()

# ====================================================================================
# CATEGORY 9: NETWORK METRICS
# ====================================================================================

print("-" * 100)
print("🌐 CATEGORY 9: NETWORK METRICS (Latest)")
print("-" * 100)
try:
    df = pd.read_sql_query("""
        SELECT timestamp, block_height, avg_block_size, transactions_24h,
               blockchain_size_gb, suggested_transaction_fee
        FROM network_metrics
        ORDER BY timestamp DESC
        LIMIT 1
    """, conn)

    if not df.empty:
        df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms')
        latest = df.iloc[0]

        print(f"  Time: {latest['datetime']}")
        print(f"  Block Height: {latest['block_height']:,}")
        print(f"  Average Block Size: {latest['avg_block_size']:,.0f} bytes")
        print(f"  Transactions (24h): {latest['transactions_24h']:,}")
        print(f"  Blockchain Size: {latest['blockchain_size_gb']:.2f} GB")
        print(f"  Suggested Fee: {latest['suggested_transaction_fee']:.0f} sat/byte")
    else:
        print("  No data yet")
except Exception as e:
    print(f"  Error: {e}")

print()

# ====================================================================================
# CATEGORY 10: EXCHANGE METRICS
# ====================================================================================

print("-" * 100)
print("🏦 CATEGORY 10: EXCHANGE METRICS (Latest)")
print("-" * 100)
try:
    df = pd.read_sql_query("""
        SELECT timestamp, exchange_reserve_btc, net_flow_24h,
               exchange_volume_24h, number_of_exchanges, top_exchange_name
        FROM exchange_metrics
        ORDER BY timestamp DESC
        LIMIT 1
    """, conn)

    if not df.empty:
        df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms')
        latest = df.iloc[0]

        print(f"  Time: {latest['datetime']}")
        print(f"  Exchange Reserves: {latest['exchange_reserve_btc']:,.0f} BTC")
        print(f"  Net Flow (24h): {latest['net_flow_24h']:,.0f} BTC")
        print(f"  Total Exchange Volume: {latest['exchange_volume_24h']:,.2f} BTC")
        print(f"  Number of Exchanges: {latest['number_of_exchanges']}")
        print(f"  Top Exchange: {latest['top_exchange_name']}")

        net_flow = latest['net_flow_24h']
        if net_flow < -1000:
            print(f"\n  💡 Interpretation: Large outflow ({net_flow:,.0f} BTC) - Bullish (hodling)")
        elif net_flow > 1000:
            print(f"\n  💡 Interpretation: Large inflow ({net_flow:,.0f} BTC) - Bearish (selling)")
        else:
            print(f"\n  💡 Interpretation: Balanced flows")
    else:
        print("  No data yet")
except Exception as e:
    print(f"  Error: {e}")

print()

# ====================================================================================
# CATEGORY 11: TEMPORAL
# ====================================================================================

print("-" * 100)
print("🕐 CATEGORY 11: TEMPORAL FEATURES (Latest)")
print("-" * 100)
try:
    df = pd.read_sql_query("""
        SELECT timestamp, hour, day_of_week, market_session,
               is_weekend, trading_day_type
        FROM temporal
        ORDER BY timestamp DESC
        LIMIT 1
    """, conn)

    if not df.empty:
        df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms')
        latest = df.iloc[0]

        days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']

        print(f"  Time: {latest['datetime']}")
        print(f"  Hour: {latest['hour']}")
        print(f"  Day of Week: {days[latest['day_of_week']]}")
        print(f"  Market Session: {latest['market_session']}")
        print(f"  Weekend: {'Yes' if latest['is_weekend'] else 'No'}")
        print(f"  Trading Day Type: {latest['trading_day_type']}")
    else:
        print("  No data yet")
except Exception as e:
    print(f"  Error: {e}")

print()

# ====================================================================================
# COMBINED SNAPSHOT
# ====================================================================================

print("="*100)
print("📸 COMPLETE MARKET SNAPSHOT (Latest)")
print("="*100)
try:
    df = pd.read_sql_query("""
        SELECT
            p.timestamp,
            p.close as btc_price,
            ob.spread_pct as orderbook_spread,
            d.funding_rate,
            d.long_short_ratio,
            s.fear_greed_index,
            a.btc_dominance,
            m.spy_close,
            m.vix_close
        FROM price_ohlcv p
        LEFT JOIN orderbook ob ON p.timestamp = ob.timestamp
        LEFT JOIN derivatives d ON p.timestamp = d.timestamp
        LEFT JOIN sentiment s ON p.timestamp = s.timestamp
        LEFT JOIN alternative a ON p.timestamp = a.timestamp
        LEFT JOIN macro m ON p.timestamp = m.timestamp
        ORDER BY p.timestamp DESC
        LIMIT 1
    """, conn)

    if not df.empty:
        row = df.iloc[0]
        dt = pd.to_datetime(row['timestamp'], unit='ms')

        print(f"\n  📅 Time: {dt}")
        print(f"  💰 BTC Price: ${row['btc_price']:,.2f}")
        print(f"  📚 Order Book Spread: {row['orderbook_spread']:.4f}%")
        print(f"  📈 Funding Rate: {row['funding_rate']*100:.4f}%")
        print(f"  ⚖️  Long/Short Ratio: {row['long_short_ratio']:.2f}")
        print(f"  😨 Fear & Greed: {row['fear_greed_index']}/100")
        print(f"  🔀 BTC Dominance: {row['btc_dominance']:.2f}%")
        print(f"  📊 SPY: ${row['spy_close']:.2f}")
        print(f"  📊 VIX: {row['vix_close']:.2f}")

        print("\n  🎯 QUICK MARKET ANALYSIS:")

        # Funding analysis
        if row['funding_rate'] > 0.01:
            print("    ⚠️  Very high funding - Overleveraged longs, potential squeeze")
        elif row['funding_rate'] < -0.01:
            print("    ⚠️  Negative funding - Overleveraged shorts, potential short squeeze")
        else:
            print("    ✅ Balanced funding - Healthy market")

        # Sentiment analysis
        if row['fear_greed_index'] < 30:
            print("    💡 Extreme Fear - Contrarian buy signal")
        elif row['fear_greed_index'] > 70:
            print("    💡 Extreme Greed - Contrarian sell signal")

        # Dominance analysis
        if row['btc_dominance'] > 55:
            print("    💡 High BTC dominance - Risk-off environment")
        elif row['btc_dominance'] < 45:
            print("    💡 Low BTC dominance - Risk-on, altcoin rotation")

    else:
        print("  No combined data yet")
except Exception as e:
    print(f"  Error: {e}")

print()
print("="*100)
print(" 💡 TIP: Run 'python read_data_expanded.py' for interactive menu")
print(" 💡 TIP: Data exports available for all 11 categories")
print("="*100 + "\n")

conn.close()


def show_dashboard():
    """Function for CLI dashboard mode"""
    import os
    os.system('clear' if os.name == 'posix' else 'cls')

    # Re-run this script
    import subprocess
    subprocess.run(['python', __file__])


if __name__ == "__main__":
    pass
