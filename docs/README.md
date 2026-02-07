# 📚 Documentation

Complete documentation for the Crypto Data Collector.

## 📖 Getting Started

### For New Users (Expanded Version):
1. **[START_HERE_EXPANDED.md](START_HERE_EXPANDED.md)** 👈 **START HERE**
   - Quick 3-step guide
   - Installation instructions
   - First run tutorial

### For Existing Users:
2. **[WHATS_NEW_EXPANDED.md](WHATS_NEW_EXPANDED.md)**
   - What's new in expanded version
   - Comparison: old vs expanded
   - Migration guide

---

## 📘 Complete Guides

### Expanded Version (100+ metrics):
- **[EXPANDED_VERSION_GUIDE.md](EXPANDED_VERSION_GUIDE.md)**
  - Complete guide to all 11 categories
  - Data source details
  - Trading use cases
  - Advanced examples

### Original Version:
- **[QUICKSTART.md](QUICKSTART.md)**
  - Quick start guide for original version
  - Basic usage examples

---

## 📊 Data Usage

- **[HOW_TO_READ_DATA.md](HOW_TO_READ_DATA.md)**
  - How to view your data
  - Export to Excel/CSV
  - Custom SQL queries
  - Python examples

---

## 🔧 Updates & Fixes

- **[UPDATE_NOTES.md](UPDATE_NOTES.md)**
  - Bug fixes (Binance 451 error)
  - New features (30-second intervals)
  - Changelog

---

## 🎯 Quick Reference

### Expanded Version Commands:
```bash
# Install dependencies
pip install ccxt yfinance requests pandas numpy openpyxl

# Test run
python collectors/expanded/run_collector_expanded.py --mode once

# View data
python collectors/expanded/view_data_expanded.py

# Collect every 30 seconds
python collectors/expanded/run_collector_expanded.py --mode continuous --seconds 30
```

### Old Version Commands:
```bash
# Test run
python collectors/old/run_collector.py --mode once

# View data
python collectors/old/view_data.py

# Collect every 30 seconds
python collectors/old/run_collector.py --mode continuous --seconds 30
```

---

## 📂 Folder Structure

```
FINA4380/
├── collectors/          ← Python scripts
│   ├── old/            ← Original version
│   └── expanded/       ← Expanded version (recommended)
├── docs/               ← Documentation (you are here)
├── utils/              ← Utilities (dashboard, examples)
├── crypto_data/        ← Database
├── README.md           ← Main readme
└── requirements.txt    ← Dependencies
```

---

## 💡 Tips

1. **First time?** Read [START_HERE_EXPANDED.md](START_HERE_EXPANDED.md)
2. **Upgrading?** Read [WHATS_NEW_EXPANDED.md](WHATS_NEW_EXPANDED.md)
3. **Need details?** Read [EXPANDED_VERSION_GUIDE.md](EXPANDED_VERSION_GUIDE.md)
4. **View data?** Read [HOW_TO_READ_DATA.md](HOW_TO_READ_DATA.md)

---

## 🚀 Recommended Path

1. ✅ Read [START_HERE_EXPANDED.md](START_HERE_EXPANDED.md)
2. ✅ Install dependencies: `pip install ccxt yfinance requests pandas numpy openpyxl`
3. ✅ Test: `python collectors/expanded/run_collector_expanded.py --mode once`
4. ✅ View: `python collectors/expanded/view_data_expanded.py`
5. ✅ Collect: `python collectors/expanded/run_collector_expanded.py --mode continuous --seconds 30`
