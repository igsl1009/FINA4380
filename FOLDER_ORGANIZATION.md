# Repository Organization

```
FINA4380/
│
├── README.md                    Project overview and quick start
├── TUTORIAL.md                  Step-by-step usage guide for the entire pipeline
├── FOLDER_ORGANIZATION.md       This file
├── requirements.txt             Core Python dependencies
├── config.env.template          API key template (copy to .env)
├── setup.sh                     Virtual environment setup script
│
├── models/                      MAIN ML PACKAGE
│   ├── __init__.py              Package init (v2.0.0) with import guide
│   ├── config.py                Central configuration & hyperparameters
│   ├── pipeline.py              End-to-end pipeline orchestration
│   ├── run_pipeline.py          CLI entry point (python models/run_pipeline.py)
│   │
│   ├── data/                    -- Data Layer --
│   │   ├── data_loader.py       CryptoDataLoader: reads from SQLite DB
│   │   └── binance_connector.py BinanceConnector: fetches from Binance API
│   │
│   ├── features/                -- Feature Engineering --
│   │   ├── feature_engineer.py  Basic features (returns, technicals, lags)
│   │   ├── feature_207.py       All 207 curated features (A1-K8) + IC analysis
│   │   ├── advanced_features.py CDaR, entropy, microstructure features
│   │   └── gp_feature_discovery.py  Genetic Programming automated feature search
│   │
│   ├── ml/                      -- Machine Learning Models --
│   │   ├── lstm_model.py        Multi-stage CNN-BiLSTM-Attention-Fusion model
│   │   ├── return_predictor.py  RandomForest, XGBoost, LSTM, Ensemble
│   │   └── hyperparameter_tuner.py  Bayesian & grid search tuning
│   │
│   ├── analysis/                -- Analysis & Validation --
│   │   ├── ic_analysis.py       IC, ICIR, RIC, rolling IC, IC decay
│   │   ├── validation.py        Statistical tests & robustness checks
│   │   └── visualization.py     Equity curves, drawdowns, feature charts
│   │
│   ├── portfolio/               -- Portfolio Construction --
│   │   ├── portfolio_optimizer.py  MVO, Risk Parity, HRP, Black-Litterman
│   │   ├── risk_models.py       GARCH, EWMA, Shrinkage covariance
│   │   └── backtester.py        Walk-forward backtesting framework
│   │
│   └── strategy/                -- Strategy Modules --
│       ├── regime_detector.py   HMM-based regime detection
│       └── adaptive_risk.py     CDaR-aware adaptive risk management
│
├── collectors/                  Data collection scripts (free APIs)
│   ├── expanded/                Expanded collector (100+ metrics)
│   └── old/                     Legacy collector
│
├── crypto_data/                 SQLite database (auto-generated, git-ignored)
│
├── examples/                    Example scripts and demos
│
├── docs/                        Additional documentation
│
└── utils/                       Utility scripts (dashboard, examples)
```

## Import Guide

```python
# Recommended (new organized imports)
from models.data import CryptoDataLoader, BinanceConnector
from models.features import FeatureFactory, FeatureEngineer
from models.ml.lstm_model import CryptoMultiStageModel, MultiStageTrainer
from models.analysis import ICAnalyzer
from models.portfolio import Backtester, MarkowitzOptimizer

# Legacy (still works -- original files remain at models/ top level)
from models.data_loader import CryptoDataLoader
from models.feature_207 import FeatureFactory
from models.lstm_model import CryptoMultiStageModel
```

## Workflow Summary

1. **Collect data**: `python collectors/expanded/run_collector_expanded.py --mode once` or use `BinanceConnector`
2. **Load data**: `CryptoDataLoader().load_all()` merges all 13 tables from SQLite
3. **Engineer features**: `FeatureFactory(df).compute_all()` builds 207 features
4. **Select features**: `compute_feature_ic()` filters by IC/ICIR/t-stat thresholds
5. **Discover new features**: `GPFeatureDiscovery(df, target).run()` evolves GP features
6. **Train model**: `run_pipeline()` or `MultiStageTrainer` for the LSTM
7. **Optimize portfolio**: `MarkowitzOptimizer` / `RiskParityOptimizer` / `HRPOptimizer`
8. **Backtest**: `Backtester.run()` with walk-forward evaluation

See **TUTORIAL.md** for detailed step-by-step instructions with code examples.
