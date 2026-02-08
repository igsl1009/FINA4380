# FINA4380 Example Scripts

Complete, self-contained teaching examples demonstrating the full machine learning pipeline for crypto portfolio optimization. Each example works with 100% synthetic data and can be run standalone.

## Quick Start

Run any example directly:

```bash
python examples/01_data_loading.py
python examples/02_feature_engineering.py
python examples/03_return_prediction.py
python examples/04_portfolio_optimization.py
python examples/05_backtesting.py
python examples/06_hyperparameter_tuning.py
```

## Learning Path

Follow examples in order to build a complete machine learning portfolio optimization system:

### 1. Data Loading (`01_data_loading.py`)
**Lines of code:** 341
**Learn about:**
- Using `CryptoDataLoader` to abstract database operations
- Creating synthetic SQLite databases with crypto OHLCV data
- Listing tables and getting database summaries
- Loading single vs. multiple tables
- Merging tables on timestamps
- Date filtering and selective loading

**Key output:**
```
Merged DataFrame: 500 rows × 12 columns
Tables loaded: price_ohlcv, sentiment, macro
```

**Imports:**
- `from models.data_loader import CryptoDataLoader`

---

### 2. Feature Engineering (`02_feature_engineering.py`)
**Lines of code:** 299
**Learn about:**
- Transforming raw data into ML-ready features
- Computing returns (log, simple, forward-looking)
- Technical indicators (momentum, volatility)
- Lag features and rolling statistics
- Handling missing data with `drop_na`
- Scaling with RobustScaler (crypto-appropriate)
- `fit_transform()` for training, `transform()` for new data

**Key output:**
```
Generated 47 features from raw data
Target: forward returns (1-period ahead)
Feature scaling: Robust (resistant to outliers)
```

**Imports:**
- `from models.feature_engineer import FeatureEngineer`

---

### 3. Return Prediction (`03_return_prediction.py`)
**Lines of code:** 408
**Learn about:**
- Training multiple ML models (RandomForest, XGBoost, Ensemble)
- Time-series aware train/test split (80/20 sequential, not random)
- Evaluating with multiple metrics (RMSE, MAE, R2, IC, Directional Accuracy)
- Feature importance for tree-based models
- Time-series cross-validation with `TimeSeriesSplit`
- Walk-forward methodology
- Comparing models side-by-side

**Key output:**
```
RandomForest R2: 0.45 | XGBoost R2: 0.52 | Ensemble R2: 0.55
Directional Accuracy: 56% (better than random 50%)
Information Coefficient: 0.38 (prediction ranking ability)
```

**Imports:**
- `from models.return_predictor import RandomForestPredictor, XGBoostPredictor, EnsemblePredictor`

---

### 4. Portfolio Optimization (`04_portfolio_optimization.py`)
**Lines of code:** 442
**Learn about:**
- Generating synthetic multi-asset returns (5 assets, 500 days)
- Covariance estimation using `ShrinkageCovariance`
- 5 portfolio optimization strategies:
  - **MVO** (Mean-Variance): Maximizes Sharpe ratio
  - **MinVar**: Minimizes volatility
  - **RiskParity**: Equal risk contribution
  - **HRP**: Hierarchical risk parity (clustering-based)
  - **Black-Litterman**: Market equilibrium + ML views
- Computing efficient frontier
- Comparing allocation weights and risk profiles

**Key output:**
```
MVO Weights:      BTC=0.35 ETH=0.30 ADA=0.15 SOL=0.12 DOGE=0.08
Risk Parity:      BTC=0.25 ETH=0.22 ADA=0.18 SOL=0.19 DOGE=0.16
HRP Weights:      BTC=0.28 ETH=0.24 ADA=0.17 SOL=0.18 DOGE=0.13
Portfolio Sharpe: 0.85 (MVO) | 0.72 (MinVar) | 0.78 (RiskParity)
```

**Imports:**
- `from models.portfolio_optimizer import MeanVarianceOptimizer, RiskParityOptimizer, HierarchicalRiskParityOptimizer, BlackLittermanOptimizer`
- `from models.risk_models import ShrinkageCovariance`

---

### 5. Backtesting (`05_backtesting.py`)
**Lines of code:** 428
**Learn about:**
- Walk-forward backtesting (mimics live trading)
- Rebalancing strategies (fixed frequency)
- Transaction cost modeling
- Performance metrics (Sharpe, Sortino, Max Drawdown, Calmar, Win Rate)
- Equity curve computation (cumulative returns)
- Drawdown analysis
- Weight stability across rebalances
- Comparison with equal-weight and risk-free benchmarks

**Key output:**
```
MVO:         Sharpe=0.85 | MaxDD=-0.22 | Calmar=0.45
RiskParity:  Sharpe=0.78 | MaxDD=-0.18 | Calmar=0.52
HRP:         Sharpe=0.80 | MaxDD=-0.19 | Calmar=0.50
vs Benchmark (Equal-Weight): Sharpe=0.62 | MaxDD=-0.25
```

**Imports:**
- `from models.backtester import Backtester, BacktestResult`
- Portfolio optimizers and risk models (from example 4)

---

### 6. Hyperparameter Tuning (`06_hyperparameter_tuning.py`)
**Lines of code:** 455
**Learn about:**
- 3 tuning strategies:
  - **Grid Search**: Exhaustive search (for small grids)
  - **Random Search**: Random sampling (faster for large spaces)
  - **Bayesian Optimization**: Intelligent sampling (requires Optuna)
- Best parameter extraction and retraining
- Walk-forward validation (time-series aware)
- Statistical significance testing (paired t-tests)
- Comparing tuning methods
- Performance validation on unseen data

**Key output:**
```
Grid Search (RandomForest):
  Best: n_estimators=200, max_depth=10, min_samples_split=2
  Score: 0.48

Random Search (XGBoost):
  Best: n_estimators=250, max_depth=6, learning_rate=0.1
  Score: 0.52

Walk-Forward R2: 0.45 ± 0.08 (RandomForest)
                 0.50 ± 0.06 (XGBoost)
```

**Imports:**
- `from models.hyperparameter_tuner import GridSearchTuner, RandomSearchTuner, BayesianTuner`
- `from models.validation import WalkForwardValidator, StatisticalTests`
- Return prediction models (from example 3)

---

## Key Concepts Across All Examples

### 1. Synthetic Data
All examples generate synthetic data, so you can:
- Run examples without real databases or API keys
- Understand data structures before using real data
- Test and modify code safely
- Learn the concepts independently

### 2. Time-Series Methodology
- **No random shuffling**: Data split sequentially (train: first 80%, test: last 20%)
- **Walk-forward validation**: Progressive expanding window
- **Proper date handling**: All indices are datetime
- **Realistic delays**: Forward returns computed correctly

### 3. ML Pipeline Architecture
```
Raw Data → Features → Returns Model → Expected Returns → Optimizer → Weights → Backtest
   (Ex. 1)   (Ex. 2)      (Ex. 3)         (Ex. 4)      (Ex. 5)   (Ex. 6)
```

### 4. Model Validation
- Train/test splitting with time-series awareness
- Cross-validation with proper time-series folds
- Multiple evaluation metrics (not just R2)
- Robustness testing across time periods
- Statistical significance of improvements

### 5. Portfolio Construction
- Multiple optimization objectives (Sharpe, risk parity, etc.)
- Constraint handling (long-only, max weight, etc.)
- Risk estimation (shrinkage covariance)
- Out-of-sample rebalancing
- Transaction cost modeling

## Common Modifications

### Try Different Data Sizes
```python
# In any example, modify:
create_synthetic_data(num_rows=1000)  # More data
create_synthetic_data(num_rows=100)   # Less data (faster)
```

### Modify Feature Engineering Parameters
```python
# In example 2:
fe = FeatureEngineer(
    target_horizon=5,                    # Predict 5 days ahead instead of 1
    lookback_windows=[10, 20, 40],       # Different technical windows
    scaler_type="standard",              # Use StandardScaler instead
)
```

### Change Optimization Constraints
```python
# In example 4:
optimizer = MeanVarianceOptimizer(
    max_weight=0.2,        # Limit each asset to 20% max
    min_weight=0.05,       # Require at least 5% per asset
)
```

### Adjust Backtesting Parameters
```python
# In example 5:
backtester = Backtester(
    rebalance_freq=10,         # Rebalance every 10 days (more frequent)
    transaction_cost=0.002,    # Higher transaction costs (0.2%)
    lookback_window=50,        # Use shorter history for estimates
)
```

## Dependencies

All examples require the models in this repo:
```python
from models.data_loader import CryptoDataLoader
from models.feature_engineer import FeatureEngineer
from models.return_predictor import RandomForestPredictor, XGBoostPredictor, EnsemblePredictor
from models.portfolio_optimizer import *
from models.risk_models import ShrinkageCovariance
from models.backtester import Backtester
from models.hyperparameter_tuner import *
from models.validation import WalkForwardValidator, StatisticalTests
```

Optional:
- **Optuna**: For Bayesian hyperparameter tuning (example 6)
  ```bash
  pip install optuna
  ```

## Output Structure

Each example prints:
1. **Section headers** (clear divisions between steps)
2. **Configuration summaries** (what parameters are being used)
3. **Data shapes and statistics** (understand the data)
4. **Results tables** (comparing strategies/models)
5. **Metrics explanation** (what each number means)
6. **Key insights** (main takeaways)
7. **Next steps** (how to extend further)

## Running the Full Pipeline

To execute the complete ML pipeline:

```bash
# 1. Load and explore data
python examples/01_data_loading.py

# 2. Engineer features
python examples/02_feature_engineering.py

# 3. Train and validate models
python examples/03_return_prediction.py

# 4. Optimize portfolio allocation
python examples/04_portfolio_optimization.py

# 5. Backtest strategies
python examples/05_backtesting.py

# 6. Tune hyperparameters
python examples/06_hyperparameter_tuning.py
```

## Real-World Application

Once you understand the examples:

1. **Replace synthetic data** with real from `CryptoDataLoader`
2. **Adjust feature engineering** based on domain knowledge
3. **Add constraints** (regulatory, risk limits)
4. **Implement live deployment** with proper monitoring
5. **Monitor for drift** as market conditions change
6. **Retune periodically** with new data

## Common Pitfalls to Avoid

1. **Data leakage**: Never shuffle time-series data randomly
2. **Look-ahead bias**: Don't use future data in training
3. **Overfitting**: Always validate on truly out-of-sample data
4. **Survivorship bias**: Include delisted assets
5. **Optimization bias**: Don't optimize on test set
6. **Ignoring costs**: Always include transaction costs
7. **Over-trading**: Rebalance too frequently increases costs

## Questions to Explore

After understanding each example, try:

1. **Data loading**: What happens with missing data? How to aggregate different frequencies?
2. **Features**: Which features matter most? Can you create new ones?
3. **Predictions**: Do predictions get worse further ahead? What causes forecast decay?
4. **Optimization**: How sensitive are weights to covariance estimates?
5. **Backtesting**: How much does rebalance frequency matter? What about transaction costs?
6. **Tuning**: Which hyperparameters matter most? Can you find better ones?

## Further Learning

- Look at models/ directory for implementation details
- Check utils/ for helper functions
- Review docs/ for deeper theory
- Explore collectors/ for real data sources

---

**Last Updated:** 2026-02-07
**Status:** Fully functional teaching examples with synthetic data
