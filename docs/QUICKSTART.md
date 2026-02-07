# 🚀 Quick Start Guide

Get started with the Crypto ML Trading Data Collector in 5 minutes!

## 📦 Installation (One-Time Setup)

### Option 1: Automated Setup (Recommended)

```bash
cd /Users/igsl/FINA4380
./setup.sh
```

### Option 2: Manual Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Create config file (optional)
cp config.env.template config.env

# 3. Create data directory
mkdir -p crypto_data/exports
```

## 🎯 Basic Usage

### Collect Data Once

```bash
python run_collector.py --mode once
```

**Output:**
```
Category 1: Price & OHLCV       ✓ SUCCESS
Category 3: Derivatives         ✓ SUCCESS
Category 5: Sentiment           ✓ SUCCESS
Category 6: Macro               ✓ SUCCESS
Category 7: Alternative         ✓ SUCCESS
Category 8: Temporal            ✓ SUCCESS
```

### Start Continuous Updates

```bash
# Update every hour (default)
python run_collector.py --mode continuous

# Update every 15 minutes
python run_collector.py --mode continuous --interval 15
```

### View Your Data

```bash
# Terminal dashboard
python run_collector.py --mode dashboard

# HTML dashboard (interactive charts)
python dashboard.py --html my_dashboard.html
```

## 📊 Data Categories Collected

| # | Category | Free Sources | Data Items |
|---|----------|--------------|------------|
| 1 | **Price & OHLCV** | Binance API | Open, High, Low, Close, Volume |
| 2 | **Order Book** | Self-record | Bid/Ask, Spreads, Depth |
| 3 | **Derivatives** | Binance Futures | Funding, OI, Liquidations |
| 4 | **On-Chain** | Glassnode (free tier) | MVRV, SOPR, Exchange flows |
| 5 | **Sentiment** | Alternative.me | Fear & Greed Index |
| 6 | **Macro** | Yahoo Finance | SPY, VIX, DXY, Gold |
| 7 | **Alternative** | CoinGecko, DeFi Llama | BTC Dom, TVL, Stablecoins |
| 8 | **Temporal** | Calculated | Time features, Sessions |

## 🔥 Common Use Cases

### 1. Monitor Bitcoin Every Hour

```bash
python run_collector.py --mode continuous --symbol BTCUSDT --interval 60
```

### 2. Track Multiple Coins

```python
from crypto_data_collector import CryptoDataCollector

collector = CryptoDataCollector()

for symbol in ["BTCUSDT", "ETHUSDT", "BNBUSDT"]:
    collector.collect_all(symbol=symbol)
```

### 3. Export Data for Analysis

```python
from crypto_data_collector import CryptoDataCollector

collector = CryptoDataCollector()
df = collector.get_latest_data()

# Save to CSV
df.to_csv("my_crypto_data.csv", index=False)
```

### 4. Query Specific Metrics

```python
import sqlite3
import pandas as pd

conn = sqlite3.connect("crypto_data/crypto_data.db")

# Get price and funding rate
df = pd.read_sql_query("""
    SELECT
        p.timestamp,
        p.close as price,
        d.funding_rate,
        s.fear_greed_index
    FROM price_ohlcv p
    JOIN derivatives d ON p.timestamp = d.timestamp
    JOIN sentiment s ON p.timestamp = s.timestamp
    ORDER BY p.timestamp DESC
    LIMIT 100
""", conn)
```

## 📈 View Your Dashboard

After collecting data:

1. **Generate HTML Dashboard**
   ```bash
   python dashboard.py --html dashboard.html
   ```

2. **Open in Browser**
   - Double-click `dashboard.html`
   - Or: `open dashboard.html` (Mac) / `start dashboard.html` (Windows)

3. **Features:**
   - 📊 Interactive candlestick charts
   - 📈 Derivatives metrics (funding, OI)
   - 😨 Sentiment indicators
   - 🌍 Macro correlations
   - 🔄 Real-time updates

## 🎓 Learning Examples

Run the example scripts to learn all features:

```bash
# Run all examples (guided tour)
python example_usage.py

# Run specific example
python example_usage.py 1   # Basic collection
python example_usage.py 5   # Sentiment analysis
python example_usage.py 9   # Generate dashboard
```

**Available Examples:**
1. Basic Collection
2. Multiple Symbols
3. Database Queries
4. Temporal Features
5. Sentiment Analysis
6. Derivatives Metrics
7. Macro Correlation
8. Data Export
9. Generate Dashboard
10. Continuous Monitoring

## 🗂️ Where Is My Data?

```
crypto_data/
├── crypto_data.db           # SQLite database (all data)
└── exports/                 # CSV exports
    ├── price_ohlcv.csv
    ├── derivatives.csv
    ├── sentiment.csv
    ├── macro.csv
    └── alternative.csv
```

## 🔑 Optional: Add API Keys

For premium data sources, edit `config.env`:

```bash
# On-Chain Data (Premium)
GLASSNODE_API_KEY=your_key_here

# Sentiment Data (Premium)
SANTIMENT_API_KEY=your_key_here

# Order Book Data (Premium)
TARDIS_API_KEY=your_key_here
```

**Free vs Paid:**
- ✅ FREE: Price, Derivatives, Basic Sentiment, Macro
- 💎 PAID: Advanced On-Chain, Social Media, Order Book L2/L3

## ❓ Troubleshooting

### "No module named 'requests'"
```bash
pip install -r requirements.txt
```

### "Database is locked"
```bash
# Make sure no other instance is running
# Or delete the database to start fresh
rm crypto_data/crypto_data.db
```

### "Rate limit exceeded"
```bash
# Increase collection interval
python run_collector.py --mode continuous --interval 120  # Every 2 hours
```

### "No data in database"
```bash
# Run collection first
python run_collector.py --mode once
```

## 📚 Next Steps

1. ✅ **Collect Initial Data**
   ```bash
   python run_collector.py --mode once
   ```

2. ✅ **Generate Dashboard**
   ```bash
   python dashboard.py --html my_dashboard.html
   open my_dashboard.html
   ```

3. ✅ **Start Continuous Collection**
   ```bash
   python run_collector.py --mode continuous --interval 60
   ```

4. ✅ **Explore Examples**
   ```bash
   python example_usage.py
   ```

5. ✅ **Read Full Documentation**
   - See [README.md](README.md) for complete guide
   - See PDF for data source details

## 🎯 Pro Tips

### Tip 1: Run in Background

```bash
# Linux/Mac
nohup python run_collector.py --mode continuous &

# Or use screen/tmux
screen -S crypto
python run_collector.py --mode continuous
# Ctrl+A, D to detach
```

### Tip 2: Schedule with Cron

```bash
# Run every hour
0 * * * * cd /Users/igsl/FINA4380 && python run_collector.py --mode once
```

### Tip 3: Export for Excel

```python
collector = CryptoDataCollector()
df = collector.get_latest_data()
df.to_excel("crypto_data.xlsx", index=False)
```

### Tip 4: Custom Alerts

```python
collector = CryptoDataCollector()
results = collector.collect_all()

# Alert on extreme fear
fng = results['sentiment']['fear_greed_index']
if fng < 25:
    print("🚨 EXTREME FEAR - Potential Buy Signal!")
```

## 🎉 You're Ready!

Your crypto data collection system is now set up and ready to:
- ✅ Collect data from 30+ sources
- ✅ Track 160+ data items
- ✅ Update continuously
- ✅ Generate interactive dashboards
- ✅ Export for analysis

**Happy Trading! 📈**

---

Need help? Check:
- [README.md](README.md) - Full documentation
- [example_usage.py](example_usage.py) - Code examples
- PDF document - Data source details
