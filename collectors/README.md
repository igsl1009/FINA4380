# 📁 Collectors Directory

This folder contains all data collector scripts.

## 📂 Subfolders

### `/old/` - Original Version
The original data collector with 6 categories and ~30 metrics.

**Files:**
- `crypto_data_collector.py` - Main collector engine
- `run_collector.py` - CLI to run the collector
- `view_data.py` - Quick data viewer
- `read_data.py` - Interactive data reader

**To use:**
```bash
cd /Users/igsl/FINA4380
python collectors/old/run_collector.py --mode once
python collectors/old/view_data.py
```

---

### `/expanded/` - Expanded Version ⭐ RECOMMENDED
The expanded version with 11 categories and 100+ metrics.

**Files:**
- `crypto_data_collector_expanded.py` - Main collector (11 categories)
- `run_collector_expanded.py` - CLI to run expanded collector
- `view_data_expanded.py` - View all 11 categories

**To use:**
```bash
cd /Users/igsl/FINA4380
python collectors/expanded/run_collector_expanded.py --mode once
python collectors/expanded/view_data_expanded.py
```

---

## 🎯 Which Version to Use?

**Use EXPANDED version** (recommended):
- ✅ 100+ metrics (vs 30 in old version)
- ✅ 11 categories (vs 6 in old version)
- ✅ Order book data, on-chain metrics, social sentiment
- ✅ All FREE APIs

**Use OLD version** if:
- You only need basic price, derivatives, sentiment
- You want minimal API calls

---

## 📊 Quick Comparison

| Feature | Old | Expanded |
|---------|-----|----------|
| Categories | 6 | 11 |
| Metrics | ~30 | 100+ |
| Order Book | ❌ | ✅ |
| On-Chain | ❌ | ✅ |
| Social | ❌ | ✅ |

---

## 📖 Documentation

See [/docs/](../docs/) folder for complete guides:
- `START_HERE_EXPANDED.md` - Quick start guide
- `EXPANDED_VERSION_GUIDE.md` - Complete guide
- `WHATS_NEW_EXPANDED.md` - What's different
