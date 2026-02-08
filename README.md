# FINA4380 - Crypto Portfolio Optimization

End-to-end cryptocurrency portfolio optimization system: data collection (100+ metrics from free APIs), 207-feature engineering, ML/deep learning return prediction, risk estimation, portfolio optimization, and walk-forward backtesting.

## Quick Start

### 1. Install

```bash
pip install -r requirements.txt        # Data collection dependencies
pip install -r requirements_ml.txt     # ML pipeline dependencies
```

### 2. Collect Data

```bash
python collectors/expanded/run_collector_expanded.py --mode once
python collectors/expanded/view_data_expanded.py
```

### 3. Run ML Pipeline

```python
from models.data import CryptoDataLoader
from models.features import FeatureFactory
from models.ml import XGBoostPredictor
from models.portfolio import MarkowitzOptimizer, Backtester

loader = CryptoDataLoader(db_path="crypto_data/crypto_data.db")
df = loader.load_data(symbols=["BTC", "ETH"], start_date="2023-01-01")
```

---

## Project Structure

```
FINA4380/
├── collectors/
│   ├── expanded/                    Main collector (100+ metrics, 11 categories)
│   └── old/                         Legacy collector (30 metrics)
│
├── models/
│   ├── data/                        Data loading & quality
│   │   ├── data_loader.py           Load & merge from SQLite
│   │   ├── binance_connector.py     Binance REST API client
│   │   └── data_quality.py          Validation, outliers, PSD enforcement
│   │
│   ├── features/                    Feature engineering
│   │   ├── feature_engineer.py      Returns, technicals, cross-asset, lags
│   │   ├── feature_207.py           207 curated features (categories A-K)
│   │   ├── advanced_features.py     CDaR, entropy, microstructure
│   │   ├── gp_feature_discovery.py  Genetic programming feature search
│   │   └── feature_selector.py      Adaptive selection & stability monitoring
│   │
│   ├── ml/                          Prediction models
│   │   ├── return_predictor.py      Random Forest, XGBoost, Ensemble
│   │   ├── lstm_model.py            CNN-BiLSTM-Attention (multi-stage)
│   │   ├── hyperparameter_tuner.py  Grid, Random, Bayesian (Optuna)
│   │   ├── transformer_model.py     Temporal Fusion Transformer
│   │   └── online_learner.py        Incremental/streaming learning
│   │
│   ├── portfolio/                   Optimization & backtesting
│   │   ├── portfolio_optimizer.py   MVO, Risk Parity, HRP, Black-Litterman
│   │   ├── risk_models.py           EWMA, Shrinkage, GARCH, DCC
│   │   ├── backtester.py            Walk-forward backtesting
│   │   └── advanced_optimizer.py    CVaR, Robust, Kelly Criterion
│   │
│   ├── analysis/                    Validation & visualization
│   │   ├── ic_analysis.py           IC, ICIR, rolling IC, feature ranking
│   │   ├── validation.py            Purged K-Fold, CPCV, statistical tests
│   │   ├── visualization.py         13 plot types + dashboard
│   │   ├── backtest_validation.py   Deflated Sharpe, PBO, Monte Carlo
│   │   └── regime_detector.py       HMM, Markov Switching, change-point
│   │
│   ├── strategy/                    Trading strategies
│   │   ├── regime_detector.py       Regime-based position sizing
│   │   └── adaptive_risk.py         CDaR-constrained adaptive risk
│   │
│   ├── config.py                    Central configuration
│   ├── pipeline.py                  End-to-end orchestration
│   └── run_pipeline.py              LSTM pipeline CLI
│
├── examples/                        Step-by-step tutorials (01-06)
├── tests/                           Integration tests
├── docs/                            Detailed documentation
├── utils/                           Dashboard & usage examples
└── crypto_data/                     SQLite database (gitignored)
```

---

## Data Collection

100+ metrics across 11 categories, all from free APIs:

| Category | Metrics | Source |
|----------|---------|--------|
| Price & OHLCV | 10 | Kraken / Coinbase |
| Order Book | 12 | Kraken / Coinbase |
| Derivatives | 13 | Binance Futures |
| On-Chain | 16 | Blockchain.com / Blockchair |
| Sentiment | 3 | Alternative.me |
| Social Sentiment | 12 | CryptoCompare |
| Macro | 7 | Yahoo Finance |
| Alternative | 9 | CoinGecko / DeFi Llama |
| Network Metrics | 12 | Blockchair |
| Exchange Metrics | 10 | CoinGecko |
| Temporal | 17 | Calculated |

```bash
# One-time collection
python collectors/expanded/run_collector_expanded.py --mode once

# Continuous (every 30 seconds)
python collectors/expanded/run_collector_expanded.py --mode continuous --seconds 30
```

---

## ML Pipeline

### Data Loading

```python
from models.data import CryptoDataLoader, DataQualityChecker

loader = CryptoDataLoader(db_path="crypto_data/crypto_data.db")
df = loader.load_data(symbols=["BTC", "ETH", "SOL"])

checker = DataQualityChecker()
report = checker.run_checks(df)
```

### Feature Engineering

```python
from models.features import FeatureFactory, AdaptiveFeatureSelector

factory = FeatureFactory()
features = factory.create_all_features(df)   # 207 features

selector = AdaptiveFeatureSelector()
selected = selector.select_features(features, returns)
```

### Return Prediction

```python
from models.ml import XGBoostPredictor, RandomForestPredictor, EnsemblePredictor

xgb = XGBoostPredictor()
xgb.fit(X_train, y_train)
predictions = xgb.predict(X_test)
```

### Portfolio Optimization

```python
from models.portfolio import MarkowitzOptimizer, CVaROptimizer, Backtester

optimizer = MarkowitzOptimizer(expected_returns, cov_matrix)
weights = optimizer.optimize(target_return=0.10)

backtester = Backtester(returns, weights)
results = backtester.run()
print(f"Sharpe: {results.sharpe_ratio:.2f}")
```

### Validation

```python
from models.analysis import (
    WalkForwardValidator, DeflatedSharpeRatio, ICAnalyzer
)

validator = WalkForwardValidator()
cv_results = validator.validate(model, X, y)

dsr = DeflatedSharpeRatio()
is_significant = dsr.test(sharpe=1.5, n_trials=100)
```

---

## Examples

Step-by-step tutorials in `examples/`:

| Script | Topic |
|--------|-------|
| `01_data_loading.py` | Loading from SQLite |
| `02_feature_engineering.py` | Building features |
| `03_return_prediction.py` | Training RF, XGBoost, Ensemble |
| `04_portfolio_optimization.py` | Running 5 optimizers |
| `05_backtesting.py` | Walk-forward backtesting |
| `06_hyperparameter_tuning.py` | Tuning + validation |
| `regime_detector_example.py` | Regime detection |

Full tutorial: [docs/TUTORIAL_ML_MODELS.md](docs/TUTORIAL_ML_MODELS.md)

---

## Documentation

| Doc | Description |
|-----|-------------|
| [START_HERE_EXPANDED.md](docs/START_HERE_EXPANDED.md) | Quick start guide |
| [TUTORIAL_ML_MODELS.md](docs/TUTORIAL_ML_MODELS.md) | Complete ML pipeline tutorial |
| [ADAPTIVE_RISK_GUIDE.md](docs/ADAPTIVE_RISK_GUIDE.md) | Adaptive risk management |
| [HOW_TO_READ_DATA.md](docs/HOW_TO_READ_DATA.md) | Data usage & SQL queries |
| [EXPANDED_VERSION_GUIDE.md](docs/EXPANDED_VERSION_GUIDE.md) | Collector deep dive |

---

## Installation

```bash
# Clone
git clone https://github.com/igsl1009/FINA4380.git
cd FINA4380

# Install data collection deps
pip install -r requirements.txt

# Install ML pipeline deps
pip install -r requirements_ml.txt

# Optional: PyTorch (for Transformer & online learning)
pip install torch

# Optional: Optuna (for Bayesian tuning)
pip install optuna
```

---

## Database

All collected data is stored in `crypto_data/crypto_data.db` (SQLite). Query directly:

```python
import sqlite3, pandas as pd

conn = sqlite3.connect("crypto_data/crypto_data.db")
df = pd.read_sql_query("""
    SELECT p.close, d.funding_rate, s.fear_greed_index
    FROM price_ohlcv p
    JOIN derivatives d ON p.timestamp = d.timestamp
    JOIN sentiment s ON p.timestamp = s.timestamp
""", conn)
```
