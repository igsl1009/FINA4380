# 🚀 Crypto ML Trading Data Collector

Comprehensive cryptocurrency data collection system with **100+ metrics** from **11 categories** using **FREE APIs**.

## ✨ Quick Start

```bash
# 1. Install dependencies
pip install ccxt yfinance requests pandas numpy openpyxl

# 2. Test collection (collects 100+ metrics)
python collectors/expanded/run_collector_expanded.py --mode once

# 3. View your data
python collectors/expanded/view_data_expanded.py

# 4. Start continuous collection (every 30 seconds)
python collectors/expanded/run_collector_expanded.py --mode continuous --seconds 30
```

---

## 📊 What Data Is Collected?

### Expanded Version (RECOMMENDED) - 100+ Metrics

| Category | Metrics | Source | Free? |
|----------|---------|--------|-------|
| 💰 **Price & OHLCV** | 10 | Kraken/Coinbase | ✅ |
| 📚 **Order Book** | 12 | Kraken/Coinbase | ✅ |
| 📈 **Derivatives** | 13 | Binance Futures | ✅ |
| ⛓️ **On-Chain** | 16 | Blockchain.com/Blockchair | ✅ |
| 😨 **Sentiment** | 3 | Alternative.me | ✅ |
| 🗣️ **Social Sentiment** | 12 | CryptoCompare | ✅ |
| 📊 **Macro** | 7 | Yahoo Finance | ✅ |
| 🔀 **Alternative** | 9 | CoinGecko/DeFi Llama | ✅ |
| 🌐 **Network Metrics** | 12 | Blockchair | ✅ |
| 🏦 **Exchange Metrics** | 10 | CoinGecko | ✅ |
| 🕐 **Temporal** | 17 | Calculated | ✅ |

**Total: 121 metrics, all 100% FREE!**

---

## 📁 Folder Structure

```
FINA4380/
│
├── 📂 collectors/              ← Data collection scripts
│   ├── old/                   ← Original version (6 categories, 30 metrics)
│   │   ├── crypto_data_collector.py
│   │   ├── run_collector.py
│   │   ├── view_data.py
│   │   └── read_data.py
│   │
│   └── expanded/              ← Expanded version ⭐ RECOMMENDED
│       ├── crypto_data_collector_expanded.py
│       ├── run_collector_expanded.py
│       └── view_data_expanded.py
│
├── 📂 docs/                    ← Documentation
│   ├── START_HERE_EXPANDED.md     ← 👈 READ THIS FIRST
│   ├── EXPANDED_VERSION_GUIDE.md  ← Complete guide
│   ├── WHATS_NEW_EXPANDED.md      ← What's new
│   ├── HOW_TO_READ_DATA.md        ← Data usage guide
│   ├── QUICKSTART.md              ← Old version guide
│   └── UPDATE_NOTES.md            ← Changelog
│
├── 📂 utils/                   ← Utilities
│   ├── dashboard.py           ← Generate HTML dashboards
│   └── example_usage.py       ← 10 usage examples
│
├── 📂 crypto_data/             ← Database (auto-created)
│   └── crypto_data.db         ← SQLite database
│
├── README.md                  ← This file
├── requirements.txt           ← Dependencies
├── setup.sh                   ← Setup script
└── config.env.template        ← Config template
```

---

## 🎯 Which Version to Use?

### Use **EXPANDED Version** (Recommended):
✅ 100+ metrics (vs 30 in old)
✅ 11 categories (vs 6 in old)
✅ Order book data (bid/ask pressure)
✅ On-chain metrics (hash rate, addresses, mempool)
✅ Social sentiment (Twitter, Reddit)
✅ Exchange flows (track money movement)

```bash
python collectors/expanded/run_collector_expanded.py --mode once
```

### Use **OLD Version** if:
- You only need basic price, derivatives, sentiment
- You want minimal API calls

```bash
python collectors/old/run_collector.py --mode once
```

---

## 📚 Documentation

### Getting Started:
1. **[docs/START_HERE_EXPANDED.md](docs/START_HERE_EXPANDED.md)** - Quick start guide (3 steps)
2. **[docs/WHATS_NEW_EXPANDED.md](docs/WHATS_NEW_EXPANDED.md)** - What's new
3. **[docs/EXPANDED_VERSION_GUIDE.md](docs/EXPANDED_VERSION_GUIDE.md)** - Complete guide

### Usage:
4. **[docs/HOW_TO_READ_DATA.md](docs/HOW_TO_READ_DATA.md)** - View & export data

### Updates:
5. **[docs/UPDATE_NOTES.md](docs/UPDATE_NOTES.md)** - Changelog & fixes

---

## 🔧 Installation

### Option 1: Quick Install
```bash
pip install ccxt yfinance requests pandas numpy openpyxl
```

### Option 2: From requirements.txt
```bash
pip install -r requirements.txt
```

### Option 3: Automated Setup
```bash
./setup.sh
```

---

## 💡 Common Use Cases

### High-Frequency Trading (30-second intervals)
```bash
python collectors/expanded/run_collector_expanded.py --mode continuous --seconds 30
```

**Best for:**
- Intraday trading
- Order book analysis
- ML model training

---

### Swing Trading (5-minute intervals)
```bash
python collectors/expanded/run_collector_expanded.py --mode continuous --interval 5
```

**Best for:**
- Daily analysis
- Multi-day trends
- Balanced API usage

---

### Long-Term Analysis (hourly intervals)
```bash
python collectors/expanded/run_collector_expanded.py --mode continuous --interval 60
```

**Best for:**
- Long-term trends
- Weekly/monthly reports
- Minimal API calls

---

## 📊 View Your Data

### Quick View (Terminal)
```bash
python collectors/expanded/view_data_expanded.py
```

Shows:
- Data summary for all 11 categories
- Latest records
- Auto-generated market insights
- Complete market snapshot

### Interactive Dashboard (HTML)
```bash
python utils/dashboard.py --html my_dashboard.html
open my_dashboard.html
```

Shows:
- Interactive candlestick charts
- Derivatives metrics
- Sentiment indicators
- Macro correlations

---

## 🎓 Examples

Run 10 complete examples to learn all features:
```bash
python utils/example_usage.py
```

**Examples include:**
1. Basic collection
2. Multiple symbols
3. Database queries
4. Sentiment analysis
5. Derivatives metrics
6. Macro correlation
7. Data export
8. Dashboard generation
9. Continuous monitoring
10. Custom analysis

---

## 🗄️ Database

All data is stored in SQLite database:
```
crypto_data/crypto_data.db
```

**11 tables:**
- price_ohlcv (10 columns)
- orderbook (12 columns)
- derivatives (13 columns)
- onchain (16 columns)
- sentiment (3 columns)
- social_sentiment (12 columns)
- macro (7 columns)
- alternative (9 columns)
- network_metrics (12 columns)
- exchange_metrics (10 columns)
- temporal (17 columns)

**Query example:**
```python
import sqlite3
import pandas as pd

conn = sqlite3.connect('crypto_data/crypto_data.db')

# Get all data
df = pd.read_sql_query("""
    SELECT p.close, d.funding_rate, s.fear_greed_index
    FROM price_ohlcv p
    JOIN derivatives d ON p.timestamp = d.timestamp
    JOIN sentiment s ON p.timestamp = s.timestamp
""", conn)

print(df)
```

---

## ⚠️ Rate Limits

| Interval | Calls/Hour | Safe? |
|----------|------------|-------|
| 30 seconds | 120 | ✅ Safe |
| 15 seconds | 240 | ✅ Safe |
| 10 seconds | 360 | ⚠️ Might hit limits |
| 5 seconds | 720 | ❌ Will hit limits |

**Recommended:** 30 seconds to 5 minutes

---

## 🔑 API Keys (Optional)

All data sources are **FREE** and work without API keys!

For premium features (not required), add to `config.env`:
```bash
GLASSNODE_API_KEY=your_key    # Premium on-chain
SANTIMENT_API_KEY=your_key    # Premium sentiment
```

---

## 🐛 Troubleshooting

### "No module named 'ccxt'"
```bash
pip install ccxt
```

### "No module named 'yfinance'"
```bash
pip install yfinance
```

### Rate limit errors
```bash
# Increase interval to 60 seconds or more
python collectors/expanded/run_collector_expanded.py --mode continuous --interval 60
```

### Database locked
```bash
# Only run one collector at a time
# Press Ctrl+C to stop running collector
```

---

## 📈 Features

### ✅ Data Collection
- 100+ metrics from 11 categories
- All FREE APIs (no paid subscriptions)
- Automatic fallback between exchanges
- Works globally (no VPN needed)

### ✅ Data Storage
- SQLite database (lightweight, fast)
- Concurrent read support
- Export to Excel/CSV
- SQL query support

### ✅ Data Viewing
- Terminal viewer with auto-interpretation
- Interactive HTML dashboards
- Export capabilities
- Custom queries

### ✅ Collection Modes
- One-time collection (`--mode once`)
- Continuous collection (`--mode continuous`)
- Customizable intervals (seconds or minutes)
- Background execution support

---

## 🎯 Recommended Workflow

### For Beginners:
1. Read [docs/START_HERE_EXPANDED.md](docs/START_HERE_EXPANDED.md)
2. Install dependencies
3. Run test collection: `python collectors/expanded/run_collector_expanded.py --mode once`
4. View data: `python collectors/expanded/view_data_expanded.py`
5. Run examples: `python utils/example_usage.py`

### For Traders:
1. Start 30-second collection
2. Monitor order book imbalance
3. Track funding rates & liquidations
4. Watch exchange flows
5. Combine signals for entries/exits

### For Developers:
1. Collect data with 30-second intervals
2. Export to CSV for analysis
3. Build ML models with 100+ features
4. Backtest strategies
5. Deploy automated trading

---

## 📊 What You Get

Every data collection cycle gives you:

- **Price:** BTC/ETH/etc price, volume, OHLCV
- **Order Book:** Bid/Ask spread, imbalance (buy/sell pressure)
- **Derivatives:** Funding rate, OI, long/short ratio, liquidations
- **On-Chain:** Hash rate, mempool, active addresses, fees
- **Sentiment:** Fear & Greed Index
- **Social:** Twitter mentions, Reddit activity, sentiment score
- **Macro:** SPY, VIX, Gold, Dollar Index
- **Alternative:** BTC dominance, DeFi TVL, stablecoin supply
- **Exchange:** Reserves, inflows, outflows (track money)
- **Network:** Transaction count, fees, blockchain metrics
- **Temporal:** Time features for ML models

**All in one database, ready for analysis!**

---

## 🚀 Ready to Start?

```bash
# Install
pip install ccxt yfinance requests pandas numpy openpyxl

# Test
python collectors/expanded/run_collector_expanded.py --mode once

# View
python collectors/expanded/view_data_expanded.py

# Collect
python collectors/expanded/run_collector_expanded.py --mode continuous --seconds 30
```

**Read the docs:** [docs/START_HERE_EXPANDED.md](docs/START_HERE_EXPANDED.md)

---

## 📞 Support

- **Documentation:** See [docs/](docs/) folder
- **Examples:** Run `python utils/example_usage.py`
- **Issues:** Check [docs/UPDATE_NOTES.md](docs/UPDATE_NOTES.md)

---

## ⭐ Features at a Glance

- ✅ 100+ free metrics
- ✅ 11 data categories
- ✅ Real-time & historical data
- ✅ No API keys required
- ✅ Works globally
- ✅ SQLite database
- ✅ Export to Excel/CSV
- ✅ Interactive dashboards
- ✅ 30-second intervals
- ✅ ML-ready features

**Happy trading!** 📈🚀
