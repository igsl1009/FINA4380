# 📖 How to Read Your Collected Data

You now have **3 easy ways** to view your crypto data!

## 🚀 Quick Start

### Method 1: Quick View (Fastest)
```bash
python view_data.py
```

**What you get:**
- 📊 Data summary (record counts)
- 💰 Latest prices
- 📈 Latest derivatives data
- 😨 Latest sentiment
- 🔀 Latest alternative data
- 🎯 Quick market interpretation

**Perfect for:** Quick check before/after collection

---

### Method 2: Interactive Menu (Most Features)
```bash
python read_data.py
```

**Interactive menu with options:**
```
1. Show Data Summary
2. View Price Data
3. View Derivatives Data
4. View Sentiment Data
5. View Macro Data
6. View Alternative Data
7. View Combined Data (All)
8. Export to Excel
9. Export to CSV
0. Exit
```

**Perfect for:** Exploring your data, exports

---

### Method 3: Built-in Dashboard
```bash
python run_collector.py --mode dashboard
```

**What you get:**
- Database statistics
- Latest price data
- Latest derivatives data
- Latest sentiment data

**Perfect for:** Quick terminal dashboard

---

## 📊 Example Outputs

### Quick View Example:

```bash
$ python view_data.py

================================================================================
 📊 CRYPTO DATA VIEWER
================================================================================

📁 DATA SUMMARY:
--------------------------------------------------------------------------------
  price_ohlcv          : 145 records
  derivatives          : 145 records
  sentiment            : 145 records
  macro                : 0 records
  alternative          : 145 records

--------------------------------------------------------------------------------
💰 LATEST PRICE DATA:
--------------------------------------------------------------------------------
           datetime  symbol      close     volume      high       low
2026-02-07 11:18:00 BTCUSDT  96234.50  12345.67  96500.00  96100.00

--------------------------------------------------------------------------------
📈 LATEST DERIVATIVES DATA:
--------------------------------------------------------------------------------
           datetime  symbol  funding_pct  open_interest  long_short_ratio
2026-02-07 11:18:00 BTCUSDT        0.01   1234567890.0              1.25

  💡 Interpretation: Balanced funding - Neutral positioning

--------------------------------------------------------------------------------
😨 LATEST SENTIMENT DATA:
--------------------------------------------------------------------------------
           datetime  fear_greed_index fear_greed_classification
2026-02-07 11:18:00                45                      Fear

  Current Fear & Greed: 45/100 (Fear)
  💡 Interpretation: FEAR - Market cautious

🎯 QUICK MARKET READ:
  ✅ Balanced funding - Neutral positioning
```

---

## 💾 Export Your Data

### Export to Excel (All data in one file)
```bash
python read_data.py
# Choose option 8
# Enter filename: my_crypto_data.xlsx
```

**Result:** One Excel file with multiple sheets:
- Price
- Derivatives
- Sentiment
- Macro
- Alternative
- Combined

### Export to CSV (Multiple files)
```bash
python read_data.py
# Choose option 9
# Enter directory: my_exports
```

**Result:** Folder with CSV files:
```
my_exports/
├── price_data.csv
├── derivatives_data.csv
├── sentiment_data.csv
├── macro_data.csv
├── alternative_data.csv
└── combined_data.csv
```

---

## 🐍 Use in Your Own Python Scripts

### Example 1: Get Latest Price
```python
from read_data import CryptoDataReader

reader = CryptoDataReader()
df = reader.get_price_data(limit=10)
print(df)

latest_price = df.iloc[0]['close']
print(f"Latest BTC price: ${latest_price:,.2f}")
```

### Example 2: Get Combined Data
```python
from read_data import CryptoDataReader

reader = CryptoDataReader()
df = reader.get_combined_data(limit=100)

# Analyze correlation
import matplotlib.pyplot as plt

plt.figure(figsize=(12, 6))
plt.subplot(2, 1, 1)
plt.plot(df['datetime'], df['price'], label='BTC Price')
plt.legend()

plt.subplot(2, 1, 2)
plt.plot(df['datetime'], df['fear_greed_index'], label='Fear & Greed', color='orange')
plt.legend()

plt.tight_layout()
plt.show()
```

### Example 3: Export to Excel
```python
from read_data import CryptoDataReader

reader = CryptoDataReader()
reader.export_to_excel("my_analysis.xlsx")
print("Data exported!")
```

### Example 4: Custom Query
```python
import sqlite3
import pandas as pd

conn = sqlite3.connect('crypto_data/crypto_data.db')

# Custom SQL query
query = """
    SELECT
        p.timestamp,
        p.close as price,
        d.funding_rate,
        s.fear_greed_index
    FROM price_ohlcv p
    JOIN derivatives d ON p.timestamp = d.timestamp
    JOIN sentiment s ON p.timestamp = s.timestamp
    WHERE s.fear_greed_index < 30
    ORDER BY p.timestamp DESC
"""

df = pd.read_sql_query(query, conn)
print("Times when Fear & Greed < 30:")
print(df)
```

---

## 📈 Analyze Your Data

### Calculate Price Change
```python
from read_data import CryptoDataReader

reader = CryptoDataReader()
df = reader.get_price_data(limit=100)

# Calculate returns
df['returns'] = df['close'].pct_change() * 100

print(f"Mean return: {df['returns'].mean():.2f}%")
print(f"Volatility: {df['returns'].std():.2f}%")
```

### Find Extreme Funding Rates
```python
from read_data import CryptoDataReader

reader = CryptoDataReader()
df = reader.get_derivatives_data(limit=1000)

# Find extreme funding
extreme_funding = df[abs(df['funding_rate_pct']) > 0.05]
print("Extreme funding events:")
print(extreme_funding)
```

### Correlation Analysis
```python
from read_data import CryptoDataReader

reader = CryptoDataReader()
df = reader.get_combined_data(limit=1000)

# Calculate correlation
correlation = df[['price', 'fear_greed_index', 'spy_close']].corr()
print("Correlation matrix:")
print(correlation)
```

---

## 🎯 Common Use Cases

### 1. Check Data Collection Status
```bash
python view_data.py
# Look at record counts
```

### 2. View Latest Market Snapshot
```bash
python view_data.py
# See the "QUICK MARKET READ" section
```

### 3. Export for Excel Analysis
```bash
python read_data.py
# Option 8 → Export to Excel
# Open in Excel/Google Sheets
```

### 4. Get Historical Data for ML Model
```python
from read_data import CryptoDataReader

reader = CryptoDataReader()
df = reader.get_combined_data(limit=10000)

# Now df contains all features for ML
# - price, volume
# - funding_rate, open_interest
# - fear_greed_index
# - macro data
# - etc.
```

### 5. Monitor Funding Rate
```python
from read_data import CryptoDataReader
import time

reader = CryptoDataReader()

while True:
    df = reader.get_derivatives_data(limit=1)
    funding = df.iloc[0]['funding_rate_pct']

    if abs(funding) > 0.05:
        print(f"⚠️  ALERT: Extreme funding rate: {funding:.4f}%")

    time.sleep(60)  # Check every minute
```

---

## 📋 Quick Reference

| What you want | Command | Use case |
|---------------|---------|----------|
| Quick overview | `python view_data.py` | Check data status |
| Interactive browsing | `python read_data.py` | Explore all data |
| Terminal dashboard | `python run_collector.py --mode dashboard` | Built-in viewer |
| Export to Excel | `python read_data.py` → Option 8 | Spreadsheet analysis |
| Export to CSV | `python read_data.py` → Option 9 | Import to other tools |
| Custom analysis | Use `CryptoDataReader` class | Python scripting |

---

## 🔧 Troubleshooting

### "Database not found"
```bash
# Collect some data first
python run_collector.py --mode once
```

### "No data yet"
```bash
# You haven't collected enough data
# Run collector for a while
python run_collector.py --mode continuous --seconds 30
```

### "Can't open Excel file"
```bash
# Install openpyxl
pip install openpyxl
```

### "Import error"
```bash
# Install pandas if needed
pip install pandas
```

---

## 💡 Pro Tips

1. **Quick data check:** Use `python view_data.py` before and after running collector

2. **Export regularly:** Export to Excel weekly for backup and analysis

3. **Custom scripts:** Import `CryptoDataReader` in your own Python scripts

4. **SQL queries:** Use the database directly for complex queries

5. **Pandas analysis:** All functions return pandas DataFrames for easy analysis

---

## 📚 Next Steps

1. **Collect more data:**
   ```bash
   python run_collector.py --mode continuous --seconds 30
   ```

2. **View your data:**
   ```bash
   python view_data.py
   ```

3. **Export for analysis:**
   ```bash
   python read_data.py
   # Choose option 8 or 9
   ```

4. **Build your own analysis:**
   - Import `CryptoDataReader`
   - Write custom queries
   - Create visualizations
   - Train ML models

Enjoy analyzing your crypto data! 📊🚀
