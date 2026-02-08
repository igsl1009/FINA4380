"""
FINA4380 - Crypto Portfolio Optimization ML Pipeline
====================================================

Architecture:
    models/
    ├── data/              Data loading, API connectors, quality checks
    ├── features/          207+ features, genetic programming discovery, selection
    ├── ml/                Return prediction (RF, XGBoost, LSTM, Transformer)
    ├── portfolio/         Optimization (MVO, HRP, CVaR, Kelly), risk, backtesting
    ├── analysis/          Validation, visualization, IC analysis, regime detection
    ├── strategy/          Adaptive risk management, regime-based position sizing
    │
    ├── config.py          Shared configuration & hyperparameters
    ├── pipeline.py        End-to-end orchestration (non-LSTM)
    └── run_pipeline.py    End-to-end LSTM pipeline CLI

Recommended imports:
    from models.data import CryptoDataLoader
    from models.features import FeatureEngineer, FeatureFactory
    from models.ml import XGBoostPredictor, RandomForestPredictor
    from models.portfolio import MarkowitzOptimizer, Backtester
    from models.analysis import ICAnalyzer, WalkForwardValidator, HMMRegimeDetector
    from models.strategy import AdaptiveRiskManager
"""

__version__ = "5.0.0"
