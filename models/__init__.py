"""
FINA4380 - Crypto Portfolio Optimization ML Pipeline
====================================================

A complete ML pipeline for cryptocurrency portfolio optimization:
data collection, 207+ feature engineering, ML & deep learning models,
risk estimation, portfolio optimization, and walk-forward backtesting.

Modules:
    models/
    ├── config.py                  Central configuration
    ├── data_loader.py             Load & merge data from SQLite
    ├── binance_connector.py       Fetch data from Binance API
    │
    ├── feature_engineer.py        Basic feature engineering pipeline
    ├── feature_207.py             Complete 207-feature factory (A-K categories)
    ├── feature_selector.py        Adaptive feature selection & stability monitoring
    ├── data_quality.py            Data validation, outlier handling, PSD enforcement
    │
    ├── return_predictor.py        ML return predictors (RF, XGBoost, Ensemble)
    ├── lstm_model.py              Multi-stage deep learning (CNN-BiLSTM-Attention)
    ├── transformer_model.py       Temporal Fusion Transformer
    ├── online_learner.py          Incremental/online learning for streaming data
    │
    ├── risk_models.py             Covariance & volatility estimation
    ├── regime_detector.py         HMM, Markov Switching, change point detection
    │
    ├── portfolio_optimizer.py     Portfolio construction (MVO, RP, HRP, BL)
    ├── advanced_optimizer.py      CVaR, robust, transaction-cost aware, Kelly
    │
    ├── backtester.py              Walk-forward backtesting
    ├── backtest_validation.py     Deflated Sharpe, PBO, Monte Carlo, decay analysis
    │
    ├── ic_analysis.py             Feature importance via IC analysis
    ├── hyperparameter_tuner.py    HP tuning (Grid, Random, Bayesian)
    ├── validation.py              Statistical tests & robustness checks
    ├── visualization.py           Plots, charts, dashboards
    │
    ├── pipeline.py                End-to-end orchestration (non-LSTM)
    └── run_pipeline.py            End-to-end LSTM pipeline

Quick start:
    from models.data_loader import CryptoDataLoader
    from models.feature_engineer import FeatureEngineer
    from models.return_predictor import XGBoostPredictor
    from models.risk_models import ShrinkageCovariance
    from models.portfolio_optimizer import MeanVarianceOptimizer
    from models.backtester import Backtester

    # PhD-level additions:
    from models.regime_detector import HMMRegimeDetector
    from models.advanced_optimizer import CVaROptimizer, RobustOptimizer
    from models.data_quality import DataQualityChecker, CovarianceProcessor
    from models.backtest_validation import DeflatedSharpeRatio, ProbabilityOfBacktestOverfitting
    from models.transformer_model import CryptoTransformer
    from models.feature_selector import AdaptiveFeatureSelector, FeatureStabilityMonitor
    from models.online_learner import StreamingPipeline
"""

__version__ = "4.0.0"
