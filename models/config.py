"""
Central Configuration for Crypto Portfolio Optimization Pipeline.

All default parameters, search spaces, thresholds, and paths in one place.
Import this module to get consistent settings across all pipeline components.

Usage:
    from models.config import PipelineConfig, ModelDefaults, Paths

    config = PipelineConfig()
    print(config.model.rf_n_estimators)
    print(config.paths.db)
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from pathlib import Path


# ======================================================================
# Path Configuration
# ======================================================================

@dataclass
class PathConfig:
    """File paths used throughout the pipeline."""
    db: str = "crypto_data/crypto_data.db"
    results_dir: str = "results"
    models_dir: str = "results/checkpoints"
    plots_dir: str = "results/plots"
    reports_dir: str = "results/reports"
    logs_dir: str = "results/logs"

    def ensure_dirs(self):
        """Create all directories if they don't exist."""
        for p in [self.results_dir, self.models_dir, self.plots_dir,
                  self.reports_dir, self.logs_dir]:
            Path(p).mkdir(parents=True, exist_ok=True)


# ======================================================================
# Data Configuration
# ======================================================================

@dataclass
class DataConfig:
    """Data loading and preprocessing settings."""
    # Symbol
    symbol: str = "BTCUSDT"
    interval: str = "1h"
    lookback_days: int = 30

    # Tables to load from SQLite
    default_tables: List[str] = field(default_factory=lambda: [
        "price_ohlcv", "orderbook", "derivatives", "exchange_metrics",
        "sentiment", "macro",
    ])

    # Feature engineering
    target_horizon: int = 1
    lookback_windows: List[int] = field(default_factory=lambda: [5, 10, 20, 50])
    target_col: str = "price_ohlcv__close"
    scaler_type: str = "robust"  # "robust" or "standard"
    missing_threshold: float = 0.5  # Drop columns with > 50% NaN
    max_lag: int = 5

    # Train/test split
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15


# ======================================================================
# Model Configuration
# ======================================================================

@dataclass
class RandomForestConfig:
    n_estimators: int = 200
    max_depth: Optional[int] = 10
    min_samples_leaf: int = 20
    random_state: int = 42
    n_jobs: int = -1


@dataclass
class XGBoostConfig:
    n_estimators: int = 300
    max_depth: int = 6
    learning_rate: float = 0.05
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_alpha: float = 0.1
    reg_lambda: float = 1.0
    random_state: int = 42


@dataclass
class LSTMConfig:
    seq_length: int = 20
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.2
    learning_rate: float = 0.001
    epochs: int = 50
    batch_size: int = 32


@dataclass
class MultiStageConfig:
    """Config for CryptoMultiStageModel (lstm_model.py)."""
    seq_length: int = 12
    cnn_channels: int = 64
    lstm_hidden: int = 128
    lstm_layers: int = 2
    fusion_dim: int = 128
    dropout: float = 0.2
    learning_rate: float = 0.001
    batch_size: int = 64
    epochs: int = 100
    patience: int = 15
    grad_clip: float = 1.0


@dataclass
class ModelConfig:
    """All model configurations."""
    rf: RandomForestConfig = field(default_factory=RandomForestConfig)
    xgb: XGBoostConfig = field(default_factory=XGBoostConfig)
    lstm: LSTMConfig = field(default_factory=LSTMConfig)
    multi_stage: MultiStageConfig = field(default_factory=MultiStageConfig)


# ======================================================================
# Risk & Portfolio Configuration
# ======================================================================

@dataclass
class RiskConfig:
    """Risk model settings."""
    cov_method: str = "shrinkage"  # "historical", "ewma", "shrinkage", "dcc"
    ewma_span: int = 60
    garch_p: int = 1
    garch_q: int = 1
    garch_dist: str = "t"
    annualize_factor: int = 252


@dataclass
class PortfolioConfig:
    """Portfolio optimization settings."""
    method: str = "max_sharpe"  # "max_sharpe", "min_variance", "risk_parity", "hrp", "black_litterman"
    risk_free_rate: float = 0.04
    risk_aversion: float = 2.5
    long_only: bool = True
    max_weight: float = 0.40
    min_weight: float = 0.02
    tau: float = 0.05  # Black-Litterman uncertainty
    view_confidence: float = 0.5  # Black-Litterman ML confidence


# ======================================================================
# Backtesting Configuration
# ======================================================================

@dataclass
class BacktestConfig:
    """Backtesting settings."""
    lookback: int = 60
    rebalance_freq: int = 5
    transaction_cost: float = 0.001  # 10 bps one-way
    expanding: bool = True  # True = expanding window, False = rolling


# ======================================================================
# Hyperparameter Tuning Configuration
# ======================================================================

@dataclass
class TuningConfig:
    """Hyperparameter tuning settings."""
    method: str = "bayesian"  # "grid", "random", "bayesian"
    n_trials: int = 50  # For random/bayesian
    cv_splits: int = 5
    scoring: str = "neg_mse"
    verbose: int = 1


# ======================================================================
# Validation Configuration
# ======================================================================

@dataclass
class ValidationConfig:
    """Model validation settings."""
    walk_forward_splits: int = 5
    train_ratio: float = 0.8
    embargo_gap: int = 5
    purge_window: int = 10
    bootstrap_samples: int = 1000
    significance_level: float = 0.05
    noise_levels: List[float] = field(default_factory=lambda: [0.01, 0.05, 0.1])


# ======================================================================
# IC Analysis Thresholds (from PDF Section 4)
# ======================================================================

@dataclass
class ICThresholds:
    """Thresholds for feature selection via IC analysis."""
    min_abs_ic: float = 0.02
    min_abs_icir: float = 0.3
    min_abs_t_stat: float = 1.96
    max_p_value: float = 0.05
    min_hit_rate: float = 0.5


# ======================================================================
# Master Pipeline Configuration
# ======================================================================

@dataclass
class PipelineConfig:
    """Master configuration combining all sub-configs."""
    paths: PathConfig = field(default_factory=PathConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    tuning: TuningConfig = field(default_factory=TuningConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    ic_thresholds: ICThresholds = field(default_factory=ICThresholds)

    def setup(self):
        """Create directories and validate config."""
        self.paths.ensure_dirs()
        return self

    def to_dict(self) -> Dict[str, Any]:
        """Convert full config to a nested dictionary."""
        from dataclasses import asdict
        return asdict(self)

    def summary(self) -> str:
        """Human-readable summary of key settings."""
        lines = [
            "=" * 55,
            "  PIPELINE CONFIGURATION SUMMARY",
            "=" * 55,
            f"  Symbol:             {self.data.symbol}",
            f"  Interval:           {self.data.interval}",
            f"  Target Horizon:     {self.data.target_horizon} period(s)",
            f"  Scaler:             {self.data.scaler_type}",
            "",
            f"  RF:  trees={self.model.rf.n_estimators}, depth={self.model.rf.max_depth}",
            f"  XGB: rounds={self.model.xgb.n_estimators}, lr={self.model.xgb.learning_rate}",
            f"  LSTM: hidden={self.model.lstm.hidden_size}, layers={self.model.lstm.num_layers}",
            "",
            f"  Covariance:         {self.risk.cov_method}",
            f"  Portfolio:          {self.portfolio.method}",
            f"  Max Weight:         {self.portfolio.max_weight:.0%}",
            f"  Transaction Cost:   {self.backtest.transaction_cost:.1%}",
            f"  Rebalance Freq:     every {self.backtest.rebalance_freq} periods",
            "",
            f"  HP Tuning:          {self.tuning.method} ({self.tuning.n_trials} trials)",
            f"  Validation Splits:  {self.validation.walk_forward_splits}",
            f"  IC Threshold:       |IC| > {self.ic_thresholds.min_abs_ic}",
            "=" * 55,
        ]
        return "\n".join(lines)


# ======================================================================
# Quick access
# ======================================================================

# Default global config instance
DEFAULT_CONFIG = PipelineConfig()


if __name__ == "__main__":
    config = PipelineConfig()
    print(config.summary())
    print("\nFull config dict (first level keys):")
    for key in config.to_dict():
        print(f"  {key}")
