# 🛠️ Utilities

Additional utility scripts and examples.

## 📊 Dashboard

**[dashboard.py](dashboard.py)**
- Generate interactive HTML dashboards with Plotly
- Creates candlestick charts, derivatives charts, sentiment charts

**Usage:**
```bash
# Generate HTML dashboard
python utils/dashboard.py --html my_dashboard.html

# Open in browser
open my_dashboard.html  # Mac
start my_dashboard.html  # Windows
```

**Features:**
- 📈 Interactive candlestick charts
- 📊 Derivatives metrics (funding, OI)
- 😨 Sentiment indicators
- 🌍 Macro correlations

---

## 📚 Examples

**[example_usage.py](example_usage.py)**
- 10 complete usage examples
- Learn all features interactively

**Usage:**
```bash
# Run all examples (guided tour)
python utils/example_usage.py

# Run specific example
python utils/example_usage.py 1   # Basic collection
python utils/example_usage.py 5   # Sentiment analysis
python utils/example_usage.py 9   # Generate dashboard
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

---

## 🎓 Learning Path

1. **Run examples** to learn features:
   ```bash
   python utils/example_usage.py
   ```

2. **Generate a dashboard** to visualize data:
   ```bash
   python utils/dashboard.py --html my_dashboard.html
   open my_dashboard.html
   ```

3. **Study the code** to understand how to build custom scripts

---

## 💡 Tips

- **New to the system?** Run `example_usage.py` first
- **Want pretty charts?** Use `dashboard.py`
- **Building custom tools?** Check example code in these files
