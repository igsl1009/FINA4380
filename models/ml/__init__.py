"""
Machine Learning Models
=======================
- return_predictor: RandomForest, XGBoost, basic LSTM, and Ensemble predictors
- lstm_model: Multi-stage CNN -> BiLSTM -> Attention -> Fusion architecture
- hyperparameter_tuner: Grid, Random, and Bayesian (Optuna) tuning
- transformer_model: Temporal Fusion Transformer for time series
- online_learner: Incremental/online learning for streaming data
"""
from .return_predictor import (
    RandomForestPredictor,
    XGBoostPredictor,
    EnsemblePredictor,
)
from .hyperparameter_tuner import (
    HyperparameterTuner,
    GridSearchTuner,
    RandomSearchTuner,
    BayesianTuner,
    PortfolioTuner,
)

# Optional imports (require PyTorch / TensorFlow)
try:
    from .transformer_model import CryptoTransformer, TransformerTrainer
except ImportError:
    pass

try:
    from .online_learner import StreamingPipeline, ModelAging
except ImportError:
    pass
