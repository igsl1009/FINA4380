# FINA4380 Tutorial: Quantitative Cryptocurrency Trading with ML

A step-by-step guide to using every component of this project, from data collection through model training and portfolio backtesting.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Installation](#2-installation)
3. [Repository Structure](#3-repository-structure)
4. [Step 1 — Collect Data](#4-step-1--collect-data)
5. [Step 2 — Load Data](#5-step-2--load-data)
6. [Step 3 — Engineer Features](#6-step-3--engineer-features)
7. [Step 4 — IC Analysis (Feature Selection)](#7-step-4--ic-analysis-feature-selection)
8. [Step 5 — GP Feature Discovery](#8-step-5--gp-feature-discovery)
9. [Step 6 — Train the LSTM Model](#9-step-6--train-the-lstm-model)
10. [Step 7 — Portfolio Optimization & Backtesting](#10-step-7--portfolio-optimization--backtesting)
11. [Step 8 — Run the Full Pipeline](#11-step-8--run-the-full-pipeline)
12. [Configuration Reference](#12-configuration-reference)
13. [Troubleshooting](#13-troubleshooting)

---

## 1. Project Overview

This project implements a complete ML-driven crypto trading system following the architecture described in the FINA4380 project paper:

**Data -> 207 Features -> IC Selection -> Multi-Stage LSTM -> Portfolio Optimizer -> Backtest**

The pipeline has six stages, each with its own module. You can use them independently or chain them together with `run_pipeline.py`.

---

## 2. Installation

```bash
# Clone or navigate to the repo
cd FINA4380

# Option A: Quick install (system-wide)
pip install -r requirements.txt
pip install -r models/requirements_ml.txt

# Option B: Virtual environment (recommended)
python -m venv venv
source venv/bin/activate          # macOS/Linux
# venv\Scripts\activate           # Windows
pip install -r requirements.txt
pip install -r models/requirements_ml.txt

# For GP feature discovery (optional)
pip install deap
```

Key dependencies: `pandas`, `numpy`, `torch`, `scikit-learn`, `xgboost`, `scipy`, `ccxt`, `yfinance`.

---

## 3. Repository Structure

```
FINA4380/
├── models/                          # Main ML package
│   ├── data/                        # Data loading & API connectors
│   │   ├── data_loader.py           #   SQLite data loader
│   │   └── binance_connector.py     #   Binance REST API connector
│   ├── features/                    # Feature engineering
│   │   ├── feature_engineer.py      #   Basic feature pipeline
│   │   ├── feature_207.py           #   All 207 curated features (A1-K8)
│   │   ├── advanced_features.py     #   CDaR/entropy/microstructure features
│   │   └── gp_feature_discovery.py  #   Genetic Programming feature search
│   ├── ml/                          # Machine learning models
│   │   ├── lstm_model.py            #   CNN-BiLSTM-Attention-Fusion model
│   │   ├── return_predictor.py      #   RF, XGBoost, Ensemble predictors
│   │   └── hyperparameter_tuner.py  #   Bayesian & grid search tuning
│   ├── analysis/                    # Analysis & validation
│   │   ├── ic_analysis.py           #   IC/ICIR/RIC feature evaluation
│   │   ├── validation.py            #   Statistical tests & robustness checks
│   │   └── visualization.py         #   Charts: equity curves, drawdowns, etc.
│   ├── portfolio/                   # Portfolio construction
│   │   ├── portfolio_optimizer.py   #   MVO, Risk Parity, HRP, Black-Litterman
│   │   ├── risk_models.py           #   GARCH, EWMA, Shrinkage covariance
│   │   └── backtester.py            #   Walk-forward backtesting
│   ├── strategy/                    # Strategy modules
│   │   ├── regime_detector.py       #   HMM regime detection
│   │   └── adaptive_risk.py         #   CDaR-aware adaptive risk
│   ├── config.py                    #   Central configuration
│   ├── pipeline.py                  #   End-to-end orchestration
│   └── run_pipeline.py              #   CLI entry point
├── collectors/                      # Data collection scripts
│   ├── expanded/                    #   Expanded collector (100+ metrics)
│   └── old/                         #   Legacy collector
├── crypto_data/                     # SQLite database (auto-generated)
├── examples/                        # Usage examples
├── docs/                            # Additional documentation
├── config.env.template              # API key template
├── requirements.txt                 # Core dependencies
└── setup.sh                         # Environment setup script
```

**Import patterns** — both work:
```python
# New organized imports (recommended)
from models.data import CryptoDataLoader
from models.features import FeatureFactory
from models.ml.lstm_model import CryptoMultiStageModel

# Legacy flat imports (still work)
from models.data_loader import CryptoDataLoader
from models.feature_207 import FeatureFactory
from models.lstm_model import CryptoMultiStageModel
```

---

## 4. Step 1 — Collect Data

### Option A: Use the built-in collector (free APIs)

```bash
# One-shot collection — grabs 100+ metrics from free APIs
python collectors/expanded/run_collector_expanded.py --mode once

# Continuous collection every 60 seconds
python collectors/expanded/run_collector_expanded.py --mode continuous --seconds 60

# View collected data
python collectors/expanded/view_data_expanded.py
```

### Option B: Use the Binance connector (REST API)

```python
from models.data.binance_connector import BinanceConnector

# No API keys needed for public endpoints
connector = BinanceConnector(symbol="BTCUSDT", interval="1h")

# Fetch 90 days of historical OHLCV data
connector.fetch_ohlcv_history(days=90)

# Fetch orderbook, funding rates, open interest
connector.collect_all()
```

To use private endpoints, create a `.env` file:
```bash
cp config.env.template .env
# Edit .env and add your Binance API key/secret
```

### Option C: Load the existing database

If `crypto_data/crypto_data.db` already has data:
```python
from models.data.data_loader import CryptoDataLoader

loader = CryptoDataLoader(db_path="crypto_data/crypto_data.db")
df = loader.load_all()
print(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns")
print(df.columns.tolist()[:10])  # Columns are prefixed: price_ohlcv__close, etc.
```

---

## 5. Step 2 — Load Data

```python
from models.data.data_loader import CryptoDataLoader

loader = CryptoDataLoader()
df = loader.load_all()  # Merges all 13 SQLite tables on timestamp

# Or load specific tables
price_df = loader.load_table("price_ohlcv")
deriv_df = loader.load_table("derivatives")
```

Column naming convention: `{table_name}__{column_name}` — for example, `price_ohlcv__close`, `derivatives__funding_rate`, `onchain__active_address`.

---

## 6. Step 3 — Engineer Features

### Basic features (feature_engineer.py)

```python
from models.features.feature_engineer import FeatureEngineer

fe = FeatureEngineer()
X, y = fe.fit_transform(df)
# X = scaled feature matrix, y = forward log returns
print(f"Features: {X.shape}, Target: {y.shape}")
```

### Full 207 features (feature_207.py)

This computes all 207 curated features from the project paper (categories A through K):

```python
from models.features.feature_207 import FeatureFactory

factory = FeatureFactory(df)

# Compute all 207 features
features = factory.compute_all()
print(f"Shape: {features.shape}")  # (n_rows, 208) — 207 features + fwd_return_1h

# Or compute only specific categories
price_vol = factory.compute_categories(["A", "B"])  # A=Price, B=Volatility

# See how many features per category
print(factory.category_counts)
# {'A': 22, 'B': 18, 'C': 35, 'D': 15, ...}
```

Feature categories:
- **A (22)**: Price & Returns — log returns (1h–168h), momentum, SMA ratios
- **B (18)**: Volatility — HV, Parkinson, Garman-Klass, vol-of-vol, z-scores
- **C (35)**: Technical — RSI, MACD, Stochastic, Bollinger, Ichimoku, ADX
- **D (15)**: Volume — VWAP, OBV, VPT, Force Index, volume ratios
- **E (18)**: Microstructure — spread, depth imbalance, Kyle's lambda, Amihud
- **F (20)**: Derivatives — funding rate, basis, OI changes, put-call ratio, IV skew
- **G (25)**: On-Chain — active addresses, exchange flows, MVRV, NVT, NUPL, SOPR
- **H (18)**: Sentiment — Fear & Greed, social volume, Twitter/Reddit, Google Trends
- **I (18)**: Macro — SPY/QQQ/VIX/DXY/Gold correlations, BTC dominance
- **J (10)**: Temporal — hour-of-day, day-of-week, month, quarter cyclicals
- **K (8)**: Innovative — fractal dimension, Hurst exponent, entropy, realized-implied spread

---

## 7. Step 4 — IC Analysis (Feature Selection)

Use IC (Information Coefficient) to evaluate which features actually predict returns:

```python
from models.features.feature_207 import FeatureFactory, compute_feature_ic, print_ic_report

factory = FeatureFactory(df)
features = factory.compute_all()

# Compute IC/ICIR/RIC for every feature against forward returns
ic_report = compute_feature_ic(features, target_col="fwd_return_1h")

# Print formatted report with pass/fail criteria
print_ic_report(ic_report)
```

The report applies the paper's thresholds: |IC| > 0.02, |ICIR| > 0.3, |t-stat| > 1.96. Features passing all three are marked with a checkmark.

For more detailed IC analysis (rolling IC, IC decay, feature grouping):

```python
from models.analysis.ic_analysis import ICAnalyzer

analyzer = ICAnalyzer(features_df=features, target=features["fwd_return_1h"])
results = analyzer.compute_all()
rolling_ic = analyzer.rolling_ic(window=60)
decay = analyzer.ic_decay(max_lag=24)
```

---

## 8. Step 5 — GP Feature Discovery

Use Genetic Programming to automatically discover new predictive features:

```python
from models.features.gp_feature_discovery import GPFeatureDiscovery

# Prepare input columns (raw OHLCV + derivatives + on-chain)
input_cols = [c for c in df.columns if any(
    c.startswith(p) for p in ["price_ohlcv__", "derivatives__", "onchain__"]
)]
gp_df = df[input_cols].dropna()

# Compute forward return target
import numpy as np
close = df["price_ohlcv__close"]
target = np.log(close.shift(-1) / close).dropna()

# Align
idx = gp_df.index.intersection(target.index)
gp_df = gp_df.loc[idx]
target = target.loc[idx]

# Run GP evolution
gp = GPFeatureDiscovery(
    df=gp_df,
    target=target,
    population_size=300,
    generations=50,
    max_depth=6,
)
best = gp.run()

# Get top 20 discovered features
top_features = gp.get_top_features(n=20)
for expr, fitness, ic, icir, series in top_features:
    print(f"IC={ic:.4f}  ICIR={icir:.3f}  {expr}")

# Export to a DataFrame for use in the LSTM
gp_features_df = gp.export_features(gp_df)

# Plot fitness over generations
gp.plot_evolution()
```

---

## 9. Step 6 — Train the LSTM Model

### Quick training with defaults

```python
from models.ml.lstm_model import run_pipeline as run_lstm

results = run_lstm(
    features_df=features.drop(columns=["fwd_return_1h"]),
    target=features["fwd_return_1h"],
    seq_length=20,
    epochs=50,
    batch_size=64,
)
print(f"Test Accuracy: {results['test_metrics']['accuracy']:.4f}")
print(f"Test Sharpe:   {results['test_metrics']['sharpe']:.4f}")
```

### Full control over the model

```python
from models.ml.lstm_model import (
    ModelConfig, CryptoMultiStageModel, MultiTaskLoss,
    CryptoSequenceDataset, MultiStageTrainer,
    walk_forward_split, build_dataloaders,
)
import torch

# Configure
config = ModelConfig(
    cnn_channels=64,
    lstm_hidden=128,
    lstm_layers=2,
    num_heads=4,
    fusion_dim=128,
    dropout=0.3,
    seq_length=20,
)

# Build model
n_features = features.shape[1] - 1  # exclude target
model = CryptoMultiStageModel(config, n_features)
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

# Split chronologically (60/20/20)
train_df, val_df, test_df = walk_forward_split(features, train=0.6, val=0.2)

# Create dataloaders
train_loader, val_loader, test_loader = build_dataloaders(
    train_df, val_df, test_df,
    target_col="fwd_return_1h",
    seq_length=20,
    batch_size=64,
)

# Train
trainer = MultiStageTrainer(model, config)
history = trainer.fit(train_loader, val_loader, epochs=50, patience=10)
metrics = trainer.evaluate(test_loader)
```

The model architecture: Multi-Scale CNN (kernels 3/5/7) -> Bidirectional LSTM (2 layers, 128 hidden) -> Multi-Head Self-Attention (4 heads) -> Cross-Modal Gated Fusion -> 4 output heads (direction, return magnitude, volatility, confidence).

---

## 10. Step 7 — Portfolio Optimization & Backtesting

```python
from models.portfolio.portfolio_optimizer import (
    MarkowitzOptimizer, RiskParityOptimizer, HRPOptimizer,
)
from models.portfolio.risk_models import EWMACovariance
from models.portfolio.backtester import Backtester

# Estimate covariance
cov_model = EWMACovariance(halflife=60)
cov_matrix = cov_model.estimate(returns_df)

# Optimize portfolio
optimizer = MarkowitzOptimizer(risk_aversion=2.0)
weights = optimizer.optimize(expected_returns, cov_matrix)

# Backtest
bt = Backtester(
    returns=returns_df,
    optimizer=optimizer,
    risk_model=cov_model,
    rebalance_freq="weekly",
    transaction_cost=0.001,
)
results = bt.run()
print(f"Sharpe: {results['sharpe']:.2f}, Max DD: {results['max_drawdown']:.2%}")
```

---

## 11. Step 8 — Run the Full Pipeline

The fastest way to run everything end-to-end:

```bash
# Basic run (fetches data, engineers features, trains model, evaluates)
python models/run_pipeline.py

# With custom parameters
python models/run_pipeline.py \
    --symbol BTCUSDT \
    --interval 1h \
    --lookback 90 \
    --epochs 50 \
    --batch_size 64 \
    --lr 0.001 \
    --seq_length 20 \
    --patience 10

# Skip data fetch (use existing DB)
python models/run_pipeline.py --skip_fetch
```

This runs 5 steps automatically: fetch data -> engineer features -> train LSTM -> evaluate -> save results to `results/`.

---

## 12. Configuration Reference

Edit `models/config.py` for centralized settings, or pass them as CLI args.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--symbol` | BTCUSDT | Trading pair |
| `--interval` | 1h | Candlestick interval |
| `--lookback` | 90 | Days of historical data |
| `--epochs` | 50 | Training epochs |
| `--batch_size` | 64 | Mini-batch size |
| `--lr` | 0.001 | Learning rate (AdamW) |
| `--seq_length` | 20 | LSTM sequence length |
| `--patience` | 10 | Early stopping patience |

---

## 13. Troubleshooting

**"No module named torch"** — Install PyTorch: `pip install torch`

**"No module named deap"** — Install DEAP for GP: `pip install deap`

**Empty database** — Run the collector first or use the Binance connector to fetch historical data.

**NaN features** — Some features (e.g., on-chain, sentiment) require data columns that may not be present. The code gracefully fills missing features with NaN. Use `features.dropna(axis=1, how='all')` to remove empty ones.

**CUDA out of memory** — Reduce `batch_size` or `lstm_hidden`. The model defaults are designed for CPU training.

**"truth value of a Series is ambiguous"** — This was a bug in early versions of `feature_207.py`. It has been fixed. If you still see it, ensure you have the latest version with `_col_first()`.
