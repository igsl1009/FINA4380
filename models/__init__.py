"""
FINA4380 - Crypto Portfolio Optimization ML Models
===================================================

A collection of machine learning models for cryptocurrency portfolio optimization.
These models are designed to plug directly into the crypto data collector pipeline.

Modules:
    - data_loader: Load and merge data from the SQLite database
    - feature_engineer: Feature engineering and preprocessing pipeline
    - return_predictor: ML models for return prediction (RF, XGBoost, LSTM)
    - risk_models: Volatility and covariance estimation (GARCH, etc.)
    - portfolio_optimizer: Portfolio construction (MVO, Risk Parity, HRP, Black-Litterman)
    - backtester: Walk-forward backtesting framework
    - pipeline: End-to-end orchestration
"""

__version__ = "1.0.0"
