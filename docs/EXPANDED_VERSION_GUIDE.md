# 🚀 EXPANDED DATA COLLECTOR - Complete Guide

## 📊 What's New?

The expanded version collects **100+ metrics** from **11 categories** using **FREE APIs**.

### New vs Old:

| Feature | Old Version | Expanded Version |
|---------|-------------|------------------|
| **Categories** | 6 categories | **11 categories** |
| **Data Points** | ~30 metrics | **100+ metrics** |
| **Tables** | 6 tables | **11 tables** |
| **Free APIs** | 5 sources | **10+ sources** |

---

## 📋 All 11 Data Categories

### ✅ Category 1: Price & OHLCV
**Source:** Kraken / Coinbase / Binance (via CCXT)
**Metrics:** Open, High, Low, Close, Volume, Quote Volume, Number of Trades

### ✅ Category 2: Order Book (NEW!)
**Source:** Kraken / Coinbase (via CCXT)
**Metrics:**
- Bid/Ask prices
- Bid-Ask spread (absolute & percentage)
- Order book depth (top 10 and 50 levels)
- Bid/Ask volume
- Order book imbalance ratio (buy vs sell pressure)

**Trading Use:**
- Spread > 0.1% = Low liquidity, be careful
- Imbalance > 1.5 = Strong buy pressure
- Imbalance < 0.7 = Strong sell pressure

### ✅ Category 3: Derivatives
**Source:** Binance Futures API
**Metrics:**
- Funding rate (current & 8h annualized)
- Next funding time
- Open Interest (contracts & USD value)
- Long/Short ratio
- Long account % / Short account %
- Liquidations (Long, Short, Total)

**Trading Use:**
- Funding > 0.01% = Overleveraged longs (potential drop)
- Funding < -0.01% = Overleveraged shorts (potential squeeze)
- OI increasing + price up = Strong trend
- OI decreasing = Trend weakening

### ✅ Category 4: On-Chain (MASSIVELY EXPANDED!)
**Sources:** Blockchain.com + Blockchair (both free)
**Metrics:**
- Hash rate & Mining difficulty
- Mempool size & unconfirmed transactions
- Average block time
- Transaction fees (avg, median, total)
- Active addresses (24h)
- New addresses (24h)
- Transaction count (24h)
- Average transaction value
- UTXO count
- Network hashrate

**Trading Use:**
- Mempool > 50,000 = Network congested, high fees
- Hash rate increasing = Network security improving
- Active addresses up = Network usage growing (bullish)
- Transaction fees spiking = FOMO/panic (contrarian signal)

### ✅ Category 5: Sentiment
**Source:** Alternative.me (Fear & Greed Index)
**Metrics:** Fear & Greed Index (0-100), Classification

**Trading Use:**
- < 25 = Extreme Fear (contrarian buy)
- > 75 = Extreme Greed (contrarian sell)

### ✅ Category 6: Social Sentiment (NEW!)
**Source:** CryptoCompare Social Stats (free tier)
**Metrics:**
- Twitter mentions (24h)
- Reddit posts/comments/active users (24h)
- Google Trends score
- Social volume (total)
- Social dominance %
- Sentiment score (0-100)
- Bullish/Bearish/Neutral percentages

**Trading Use:**
- Social volume spiking = FOMO or panic
- Bullish % > 70% = Euphoria (contrarian sell)
- Bearish % > 70% = Capitulation (contrarian buy)

### ✅ Category 7: Cross-Asset & Macro
**Source:** Yahoo Finance (yfinance)
**Metrics:**
- SPY (S&P 500) close & volume
- QQQ (Nasdaq) close
- VIX (Volatility Index)
- DXY (Dollar Index)
- Gold price
- US 10-Year Treasury Yield

**Trading Use:**
- VIX > 30 = High market fear (risk-off)
- SPY correlation with BTC = Risk-on environment
- DXY rising = Dollar strength (crypto pressure)
- Gold rising = Inflation fears (crypto bullish)

### ✅ Category 8: Alternative Data (EXPANDED!)
**Sources:** CoinGecko + DeFi Llama (both free)
**Metrics:**
- BTC dominance %
- ETH dominance %
- Total crypto market cap
- Total crypto volume (24h)
- Stablecoin market cap
- Stablecoin volume (24h)
- DeFi TVL (Total Value Locked)
- DeFi TVL change (24h)
- NFT volume (24h)

**Trading Use:**
- BTC dominance > 55% = Risk-off (money flowing to BTC)
- BTC dominance < 45% = Risk-on (altcoin season)
- Stablecoin supply increasing = Fresh money entering
- DeFi TVL dropping = Capital leaving DeFi

### ✅ Category 9: Network Metrics (NEW!)
**Source:** Blockchair (free)
**Metrics:**
- Block height
- Average block size & weight
- Blockchain size (GB)
- Average difficulty & hashrate
- Total transactions (all-time)
- Transactions (24h)
- Outputs volume
- Median confirmation time
- Suggested transaction fee (sat/byte)

**Trading Use:**
- Transaction count trending up = Adoption growing
- Suggested fee > 100 sat/byte = Network very busy
- Block size near max = Scaling pressure

### ✅ Category 10: Exchange Metrics (NEW!)
**Source:** CoinGecko Exchanges API (free)
**Metrics:**
- Exchange reserves (BTC & USD)
- Exchange inflow (24h)
- Exchange outflow (24h)
- Net flow (24h)
- Total exchange volume (24h)
- Number of tracked exchanges
- Top exchange name & volume

**Trading Use:**
- Net outflow < -1000 BTC = Bullish (people hodling)
- Net inflow > 1000 BTC = Bearish (people selling)
- Exchange reserves decreasing = Long-term bullish

### ✅ Category 11: Temporal Features
**Source:** Calculated from current time
**Metrics:**
- Hour, Day, Month, Quarter
- Weekend/Weekday flags
- Month-end/Quarter-end flags
- Cyclical encodings (sin/cos for hour, day, month)
- Market session (Asia/Europe/US)

**Trading Use:**
- Weekend = Lower volume (thin orderbook)
- Month-end = Institutional rebalancing
- Asia session (0-8 UTC) = Different dynamics

---

## 🚀 Quick Start - Expanded Version

### 1. Install Dependencies

```bash
cd /Users/igsl/FINA4380

# Install all required libraries
pip install ccxt yfinance requests pandas numpy openpyxl
```

### 2. Collect Data Once (Test Run)

```bash
python run_collector_expanded.py --mode once
```

**Expected output:**
```
EXPANDED DATA COLLECTION - SINGLE RUN

  Category 1: Price & OHLCV                ✓ SUCCESS
  Category 2: Order Book                   ✓ SUCCESS
  Category 3: Derivatives                  ✓ SUCCESS
  Category 4: On-Chain                     ✓ SUCCESS
  Category 5: Sentiment                    ✓ SUCCESS
  Category 6: Social Sentiment             ✓ SUCCESS
  Category 7: Macro                        ✓ SUCCESS
  Category 8: Alternative Data             ✓ SUCCESS
  Category 9: Network Metrics              ✓ SUCCESS
  Category 10: Exchange Metrics            ✓ SUCCESS
  Category 11: Temporal                    ✓ SUCCESS

Data saved to: crypto_data/crypto_data.db
```

### 3. View Your Data

```bash
python view_data_expanded.py
```

**You'll see:**
- Data summary for all 11 categories
- Latest records from each category
- Auto-generated market insights
- Complete market snapshot

### 4. Start Continuous Collection

```bash
# Collect every 30 seconds
python run_collector_expanded.py --mode continuous --seconds 30

# Collect every 5 minutes
python run_collector_expanded.py --mode continuous --interval 5

# Collect every hour
python run_collector_expanded.py --mode continuous --interval 60
```

---

## 📊 Database Schema

The expanded version creates **11 tables**:

```
crypto_data/crypto_data.db
├── price_ohlcv (10 columns)
├── orderbook (12 columns) ← NEW!
├── derivatives (13 columns) ← EXPANDED!
├── onchain (16 columns) ← MASSIVELY EXPANDED!
├── sentiment (4 columns)
├── social_sentiment (12 columns) ← NEW!
├── macro (7 columns)
├── alternative (9 columns) ← EXPANDED!
├── network_metrics (12 columns) ← NEW!
├── exchange_metrics (10 columns) ← NEW!
└── temporal (17 columns)
```

**Total:** 100+ data points collected per iteration!

---

## 🎯 Usage Examples

### Example 1: Quick Market Check

```bash
python view_data_expanded.py
```

Shows latest data from all 11 categories with auto-interpretation.

### Example 2: High-Frequency Collection

```bash
# Collect every 30 seconds
python run_collector_expanded.py --mode continuous --seconds 30
```

Perfect for intraday trading or ML model training.

### Example 3: Query Specific Metrics

```python
import sqlite3
import pandas as pd

conn = sqlite3.connect('crypto_data/crypto_data.db')

# Get order book imbalance and price
query = """
    SELECT
        p.timestamp,
        p.close as price,
        ob.imbalance_ratio,
        ob.spread_pct
    FROM price_ohlcv p
    JOIN orderbook ob ON p.timestamp = ob.timestamp
    ORDER BY p.timestamp DESC
    LIMIT 100
"""

df = pd.read_sql_query(query, conn)
print(df)
```

### Example 4: On-Chain Analysis

```python
# Get mempool congestion vs price
query = """
    SELECT
        p.timestamp,
        p.close as price,
        oc.mempool_size,
        oc.avg_transaction_fee
    FROM price_ohlcv p
    JOIN onchain oc ON p.timestamp = oc.timestamp
    WHERE oc.mempool_size > 0
    ORDER BY p.timestamp DESC
"""

df = pd.read_sql_query(query, conn)

# Find correlation
print(df[['price', 'mempool_size']].corr())
```

### Example 5: Multi-Category Analysis

```python
# Complete market snapshot
query = """
    SELECT
        p.close as btc_price,
        ob.imbalance_ratio as orderbook_pressure,
        d.funding_rate,
        d.long_short_ratio,
        oc.active_addresses_24h,
        s.fear_greed_index,
        ss.sentiment_score as social_sentiment,
        a.btc_dominance,
        m.vix_close as market_fear,
        em.net_flow_24h as exchange_flow
    FROM price_ohlcv p
    LEFT JOIN orderbook ob ON p.timestamp = ob.timestamp
    LEFT JOIN derivatives d ON p.timestamp = d.timestamp
    LEFT JOIN onchain oc ON p.timestamp = oc.timestamp
    LEFT JOIN sentiment s ON p.timestamp = s.timestamp
    LEFT JOIN social_sentiment ss ON p.timestamp = ss.timestamp
    LEFT JOIN alternative a ON p.timestamp = a.timestamp
    LEFT JOIN macro m ON p.timestamp = m.timestamp
    LEFT JOIN exchange_metrics em ON p.timestamp = em.timestamp
    ORDER BY p.timestamp DESC
    LIMIT 1000
"""

df = pd.read_sql_query(query, conn)

# Now you have ALL metrics in one dataframe!
print(df.describe())
```

---

## 🔧 Migration from Old Version

### Option 1: Keep Both (Recommended)

```bash
# Old version
python run_collector.py --mode continuous --seconds 30

# Expanded version (different database)
python run_collector_expanded.py --mode continuous --seconds 30
```

### Option 2: Replace Old Version

```bash
# Backup old database
cp crypto_data/crypto_data.db crypto_data/crypto_data_old.db

# Use expanded version
python run_collector_expanded.py --mode once
```

---

## 📈 Data Sources Summary

| Category | Primary Source | Backup Source | Rate Limit | Free? |
|----------|---------------|---------------|------------|-------|
| Price | Kraken | Coinbase | 1200/min | ✅ Yes |
| Order Book | Kraken | Coinbase | 1200/min | ✅ Yes |
| Derivatives | Binance Futures | - | 1200/min | ✅ Yes |
| On-Chain | Blockchain.com | Blockchair | 100/day | ✅ Yes |
| Sentiment | Alternative.me | - | Unlimited | ✅ Yes |
| Social | CryptoCompare | - | 100,000/month | ✅ Yes (free tier) |
| Macro | Yahoo Finance | - | Unlimited | ✅ Yes |
| Alternative | CoinGecko | DeFi Llama | 50/min | ✅ Yes |
| Network | Blockchair | - | 100/day | ✅ Yes |
| Exchange | CoinGecko | - | 50/min | ✅ Yes |
| Temporal | Calculated | - | - | ✅ Yes |

**All sources are 100% FREE!** No API keys required.

---

## ⚠️ Rate Limits & Best Practices

### Rate Limits

- **30-second intervals** = 120 calls/hour ✅ Safe
- **15-second intervals** = 240 calls/hour ✅ Safe
- **10-second intervals** = 360 calls/hour ⚠️ Might hit limits
- **5-second intervals** = 720 calls/hour ❌ Will hit limits

**Recommended:**
- **30 seconds** for high-frequency trading
- **1-5 minutes** for general data collection
- **15-60 minutes** for long-term storage

### Best Practices

1. **Start with 60-second intervals** to test
2. **Monitor API errors** - if you get rate limited, increase interval
3. **Run during off-peak hours** to minimize API issues
4. **Use --mode once** to test new features before continuous collection

---

## 🎓 Advanced Use Cases

### Use Case 1: Order Book Imbalance Trading

```python
# Strategy: Buy when imbalance > 1.5, Sell when imbalance < 0.7
query = """
    SELECT p.close, ob.imbalance_ratio
    FROM price_ohlcv p
    JOIN orderbook ob ON p.timestamp = ob.timestamp
"""
df = pd.read_sql_query(query, conn)

# Find buy signals
buy_signals = df[df['imbalance_ratio'] > 1.5]
print(f"Found {len(buy_signals)} buy signals")
```

### Use Case 2: On-Chain Momentum

```python
# Strategy: Active addresses trending up = network growth
query = """
    SELECT timestamp, active_addresses_24h
    FROM onchain
    ORDER BY timestamp
"""
df = pd.read_sql_query(query, conn)

df['address_ma_7d'] = df['active_addresses_24h'].rolling(7).mean()
df['momentum'] = df['active_addresses_24h'] > df['address_ma_7d']
```

### Use Case 3: Multi-Signal Confluence

```python
# Buy when ALL these are true:
# 1. Fear & Greed < 30 (extreme fear)
# 2. Funding rate < 0 (shorts overleveraged)
# 3. Exchange outflow (people hodling)
# 4. Social sentiment bearish (contrarian)

query = """
    SELECT
        p.timestamp,
        p.close,
        s.fear_greed_index,
        d.funding_rate,
        em.net_flow_24h,
        ss.bearish_pct
    FROM price_ohlcv p
    JOIN sentiment s ON p.timestamp = s.timestamp
    JOIN derivatives d ON p.timestamp = d.timestamp
    JOIN exchange_metrics em ON p.timestamp = em.timestamp
    JOIN social_sentiment ss ON p.timestamp = ss.timestamp
"""

df = pd.read_sql_query(query, conn)

# Find confluence
df['buy_signal'] = (
    (df['fear_greed_index'] < 30) &
    (df['funding_rate'] < 0) &
    (df['net_flow_24h'] < -1000) &
    (df['bearish_pct'] > 50)
)

print(df[df['buy_signal']])
```

---

## 📦 What's in the Expanded Version?

```
FINA4380/
├── crypto_data_collector_expanded.py  ← Main engine (11 collectors)
├── run_collector_expanded.py          ← CLI interface
├── view_data_expanded.py              ← Data viewer (all 11 categories)
├── read_data_expanded.py              ← Interactive reader (coming soon)
├── EXPANDED_VERSION_GUIDE.md          ← This guide
└── crypto_data/
    └── crypto_data.db                 ← SQLite database (11 tables)
```

---

## 🎯 Next Steps

1. ✅ **Test the expanded collector:**
   ```bash
   python run_collector_expanded.py --mode once
   ```

2. ✅ **View your data:**
   ```bash
   python view_data_expanded.py
   ```

3. ✅ **Start continuous collection:**
   ```bash
   python run_collector_expanded.py --mode continuous --seconds 30
   ```

4. ✅ **Build your ML model** with 100+ features!

---

## 💡 Pro Tips

1. **High-frequency trading?** Use 30-second intervals with order book data
2. **Long-term investing?** Use 15-60 minute intervals, focus on on-chain metrics
3. **Sentiment trading?** Combine Fear & Greed + Social Sentiment for contrarian signals
4. **Risk management?** Monitor exchange flows - large outflows = bullish, inflows = bearish

---

## 🚀 Happy Trading!

You now have access to **100+ metrics** from **11 categories** using **free APIs**.

This is the same data that institutional traders pay thousands for!

Use it wisely. 📈
