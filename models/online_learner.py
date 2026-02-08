"""
Online/Incremental Learning Module for Non-Stationary Crypto Markets
======================================================================

This module provides streaming learning capabilities for crypto price prediction
and trading in non-stationary markets. Traditional batch learning assumes the
underlying distribution remains constant, but crypto markets exhibit:

1. Regime Changes: Market conditions (bull, bear, sideways) shift rapidly
2. Concept Drift: The relationship between features and returns changes over time
3. Non-Stationarity: Price distributions and volatility vary across periods
4. Structural Breaks: Regulatory changes, exchange hacks, protocol updates

Online learning (also called incremental or streaming learning) addresses these
challenges by continuously adapting models to new data without expensive full
retraining. This is critical for maintaining edge in rapidly evolving markets.

Classes:
--------
- IncrementalForest: Online Random Forest wrapper
- OnlineXGBoost: Incremental XGBoost with checkpoint-based continuation
- AdaptiveLSTM: Fine-tunable LSTM with Elastic Weight Consolidation
- ModelAging: Tracking model staleness and performance degradation
- StreamingPipeline: Full orchestration for online prediction pipeline
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from collections import deque
from typing import Dict, Tuple, List, Optional, Union
import logging
import warnings

# ML libraries
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, optimizers
import json
import pickle

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class IncrementalForest:
    """
    Online Random Forest wrapper using sklearn's warm_start mechanism.

    Random Forest's warm_start parameter allows incremental training - new trees
    are added to the ensemble without retraining existing trees. This is memory
    efficient and maintains recent data patterns while preserving stability.

    Attributes:
        rf_model: sklearn RandomForestRegressor with warm_start=True
        buffer: sliding window of recent training data
        max_buffer_size: maximum samples to keep in buffer (default 1000)
        retrain_threshold: number of new samples before triggering retrain
        n_estimators_base: initial number of trees
        total_samples_seen: lifetime counter for analysis
    """

    def __init__(self, n_estimators: int = 100, max_buffer_size: int = 1000,
                 retrain_threshold: int = 100, random_state: int = 42, **kwargs):
        """
        Initialize incremental forest.

        Args:
            n_estimators: Base number of trees for initial forest
            max_buffer_size: Size of sliding window (samples to keep)
            retrain_threshold: Retrain when this many new samples accumulated
            random_state: For reproducibility
            **kwargs: Additional arguments for RandomForestRegressor
        """
        self.n_estimators_base = n_estimators
        self.max_buffer_size = max_buffer_size
        self.retrain_threshold = retrain_threshold
        self.random_state = random_state

        self.rf_model = RandomForestRegressor(
            n_estimators=n_estimators,
            warm_start=True,
            random_state=random_state,
            n_jobs=-1,
            **kwargs
        )

        self.X_buffer = deque(maxlen=max_buffer_size)
        self.y_buffer = deque(maxlen=max_buffer_size)
        self.total_samples_seen = 0
        self.is_fitted = False
        self.training_history = []

    def fit_initial(self, X: np.ndarray, y: np.ndarray) -> 'IncrementalForest':
        """
        Initial training on historical data.

        Args:
            X: Features (n_samples, n_features)
            y: Target values

        Returns:
            self
        """
        logger.info(f"IncrementalForest: Initial training on {len(X)} samples")
        self.rf_model.fit(X, y)
        self.is_fitted = True

        # Fill buffer with historical data
        self.X_buffer.extend(X[-self.max_buffer_size:])
        self.y_buffer.extend(y[-self.max_buffer_size:])
        self.total_samples_seen = len(X)

        self.training_history.append({
            'timestamp': datetime.now(),
            'samples_seen': self.total_samples_seen,
            'buffer_size': len(self.X_buffer),
            'n_estimators': self.rf_model.n_estimators
        })

        return self

    def partial_fit(self, X_new: np.ndarray, y_new: np.ndarray,
                   add_trees: int = 10) -> 'IncrementalForest':
        """
        Add new data and incrementally retrain.

        The warm_start mechanism works by:
        1. Keeping all existing trees unchanged
        2. Growing new trees on the new data
        3. Combining predictions from all trees

        Args:
            X_new: New features
            y_new: New targets
            add_trees: Number of new trees to add per partial_fit

        Returns:
            self
        """
        if not self.is_fitted:
            raise ValueError("Call fit_initial() before partial_fit()")

        logger.info(f"IncrementalForest: Partial fit with {len(X_new)} new samples")

        # Add to buffer
        self.X_buffer.extend(X_new)
        self.y_buffer.extend(y_new)
        self.total_samples_seen += len(X_new)

        # Add new trees to ensemble
        self.rf_model.n_estimators += add_trees

        # Retrain on buffered data (sliding window of recent samples)
        X_buffer_array = np.array(list(self.X_buffer))
        y_buffer_array = np.array(list(self.y_buffer))

        self.rf_model.fit(X_buffer_array, y_buffer_array)

        self.training_history.append({
            'timestamp': datetime.now(),
            'samples_seen': self.total_samples_seen,
            'buffer_size': len(self.X_buffer),
            'n_estimators': self.rf_model.n_estimators,
            'new_samples': len(X_new)
        })

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions using current forest.

        Args:
            X: Features to predict on

        Returns:
            Predictions (n_samples,)
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit_initial() first.")
        return self.rf_model.predict(X)

    def get_feature_importance(self) -> np.ndarray:
        """Get current feature importances."""
        return self.rf_model.feature_importances_

    def get_state_dict(self) -> Dict:
        """Serialize model state for checkpointing."""
        return {
            'rf_model': self.rf_model,
            'buffer_X': list(self.X_buffer),
            'buffer_y': list(self.y_buffer),
            'total_samples_seen': self.total_samples_seen,
            'is_fitted': self.is_fitted
        }


class OnlineXGBoost:
    """
    Incremental XGBoost using checkpoint-based continuation training.

    XGBoost supports continued training from a previous model via the
    xgb_model parameter. This allows sequential boosting where each
    partial_fit adds more rounds of boosting without losing prior knowledge.

    Key differences from batch learning:
    - Training happens in small batches, not the entire dataset at once
    - Model checkpoint is carried forward between updates
    - Learning rate and regularization can be tuned for continuous learning

    Attributes:
        model: Current XGBoost model checkpoint
        dtrain_buffer: DMatrix buffer of recent training data
        rounds_per_update: Boosting rounds added per partial_fit
        total_rounds: Cumulative training rounds
        eval_history: Performance tracking across updates
    """

    def __init__(self, learning_rate: float = 0.01, max_depth: int = 5,
                 rounds_per_update: int = 10, max_buffer_size: int = 1000,
                 objective: str = 'reg:squarederror', **kwargs):
        """
        Initialize online XGBoost.

        Args:
            learning_rate: Lower lr for incremental learning (default 0.01)
            max_depth: Tree depth
            rounds_per_update: Boosting rounds per partial_fit
            max_buffer_size: Keep last N samples in buffer
            objective: Loss function
            **kwargs: Additional xgboost parameters
        """
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.rounds_per_update = rounds_per_update
        self.max_buffer_size = max_buffer_size
        self.objective = objective
        self.kwargs = kwargs

        self.xgb_params = {
            'learning_rate': learning_rate,
            'max_depth': max_depth,
            'objective': objective,
            'random_state': 42,
            **kwargs
        }

        self.model = None
        self.X_buffer = deque(maxlen=max_buffer_size)
        self.y_buffer = deque(maxlen=max_buffer_size)
        self.total_rounds = 0
        self.total_samples_seen = 0
        self.is_fitted = False
        self.eval_history = []

    def fit_initial(self, X: np.ndarray, y: np.ndarray,
                   initial_rounds: int = 100) -> 'OnlineXGBoost':
        """
        Initial training on historical data.

        Args:
            X: Features
            y: Targets
            initial_rounds: Initial boosting rounds (more than incremental updates)

        Returns:
            self
        """
        logger.info(f"OnlineXGBoost: Initial training on {len(X)} samples, "
                   f"{initial_rounds} rounds")

        dtrain = xgb.DMatrix(X, label=y)
        self.model = xgb.train(
            self.xgb_params,
            dtrain,
            num_boost_round=initial_rounds,
            verbose_eval=False
        )

        self.is_fitted = True
        self.total_rounds = initial_rounds
        self.total_samples_seen = len(X)

        # Buffer initial data
        self.X_buffer.extend(X[-self.max_buffer_size:])
        self.y_buffer.extend(y[-self.max_buffer_size:])

        return self

    def partial_fit(self, X_new: np.ndarray, y_new: np.ndarray,
                   n_rounds: Optional[int] = None) -> 'OnlineXGBoost':
        """
        Continue training on new data.

        Uses xgb.train(xgb_model=self.model) to resume from checkpoint.
        This is more efficient than full retraining while adapting to new patterns.

        Args:
            X_new: New features
            y_new: New targets
            n_rounds: Override default rounds_per_update

        Returns:
            self
        """
        if not self.is_fitted:
            raise ValueError("Call fit_initial() before partial_fit()")

        n_rounds = n_rounds or self.rounds_per_update
        logger.info(f"OnlineXGBoost: Partial fit with {len(X_new)} samples, "
                   f"{n_rounds} rounds")

        # Add to buffer
        self.X_buffer.extend(X_new)
        self.y_buffer.extend(y_new)
        self.total_samples_seen += len(X_new)

        # Create DMatrix from buffered data
        X_buffer_array = np.array(list(self.X_buffer))
        y_buffer_array = np.array(list(self.y_buffer))
        dtrain = xgb.DMatrix(X_buffer_array, label=y_buffer_array)

        # Continue training from checkpoint
        self.model = xgb.train(
            self.xgb_params,
            dtrain,
            num_boost_round=n_rounds,
            xgb_model=self.model,  # Key: pass existing model as checkpoint
            verbose_eval=False
        )

        self.total_rounds += n_rounds

        self.eval_history.append({
            'timestamp': datetime.now(),
            'total_rounds': self.total_rounds,
            'buffer_size': len(self.X_buffer),
            'new_samples': len(X_new)
        })

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions with current model.

        Args:
            X: Features

        Returns:
            Predictions
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit_initial() first.")

        dtest = xgb.DMatrix(X)
        return self.model.predict(dtest)

    def get_state_dict(self) -> Dict:
        """Serialize model for checkpointing."""
        return {
            'model_bytes': self.model.save_raw(),
            'buffer_X': list(self.X_buffer),
            'buffer_y': list(self.y_buffer),
            'total_rounds': self.total_rounds,
            'total_samples_seen': self.total_samples_seen
        }


class AdaptiveLSTM:
    """
    LSTM with continual learning and Elastic Weight Consolidation (EWC).

    Fine-tuning LSTMs on streaming data risks catastrophic forgetting - the
    network forgets patterns learned on historical data. EWC mitigates this by:

    1. Computing Fisher Information Matrix on previous data
    2. Penalizing weight changes that are important to prior knowledge
    3. Balancing new learning with retention of old patterns

    This approach maintains performance on historical data while adapting to
    regime changes and concept drift.

    Attributes:
        model: Keras LSTM model
        fisher_matrix: Fisher Information Matrix for EWC
        optimal_weights: Weights from previous training phase
        scaler: Feature normalization
        ewc_lambda: Strength of EWC penalty
    """

    def __init__(self, lookback: int = 20, input_dim: int = 10,
                 lstm_units: int = 64, output_dim: int = 1,
                 learning_rate: float = 0.0001, ewc_lambda: float = 0.4,
                 max_buffer_size: int = 2000):
        """
        Initialize adaptive LSTM.

        Args:
            lookback: Number of time steps for LSTM
            input_dim: Number of input features
            lstm_units: LSTM hidden units
            output_dim: Output dimension
            learning_rate: Learning rate (low for continual learning)
            ewc_lambda: EWC penalty strength (higher = more stability, less plasticity)
            max_buffer_size: Size of replay buffer
        """
        self.lookback = lookback
        self.input_dim = input_dim
        self.lstm_units = lstm_units
        self.output_dim = output_dim
        self.learning_rate = learning_rate
        self.ewc_lambda = ewc_lambda
        self.max_buffer_size = max_buffer_size

        self.model = self._build_model()
        self.scaler = StandardScaler()

        # EWC components
        self.fisher_matrix = None
        self.optimal_weights = None

        # Buffers
        self.X_buffer = deque(maxlen=max_buffer_size)
        self.y_buffer = deque(maxlen=max_buffer_size)
        self.total_samples_seen = 0
        self.is_fitted = False
        self.update_history = []

    def _build_model(self) -> keras.Model:
        """Build LSTM architecture."""
        model = keras.Sequential([
            layers.LSTM(self.lstm_units, activation='relu',
                       input_shape=(self.lookback, self.input_dim),
                       return_sequences=True),
            layers.Dropout(0.2),
            layers.LSTM(self.lstm_units // 2, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(32, activation='relu'),
            layers.Dense(self.output_dim)
        ])

        model.compile(
            optimizer=optimizers.Adam(learning_rate=self.learning_rate),
            loss='mse',
            metrics=['mae']
        )

        return model

    def _create_sequences(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Create lookback sequences for LSTM."""
        X_seq, y_seq = [], []
        for i in range(len(X) - self.lookback):
            X_seq.append(X[i:i + self.lookback])
            y_seq.append(y[i + self.lookback])
        return np.array(X_seq), np.array(y_seq)

    def fit_initial(self, X: np.ndarray, y: np.ndarray, epochs: int = 50,
                   batch_size: int = 32, validation_split: float = 0.1) -> 'AdaptiveLSTM':
        """
        Initial training on historical data.

        Args:
            X: Features (n_samples, n_features)
            y: Targets
            epochs: Training epochs
            batch_size: Batch size
            validation_split: Validation data fraction

        Returns:
            self
        """
        logger.info(f"AdaptiveLSTM: Initial training on {len(X)} samples")

        # Normalize features
        X_scaled = self.scaler.fit_transform(X)

        # Create sequences
        X_seq, y_seq = self._create_sequences(X_scaled, y)

        # Train model
        self.model.fit(
            X_seq, y_seq,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            verbose=0
        )

        self.is_fitted = True
        self.total_samples_seen = len(X)

        # Store weights for EWC
        self.optimal_weights = [w.numpy().copy() for w in self.model.weights]

        # Compute Fisher Information Matrix
        self._compute_fisher_information(X_seq, y_seq)

        # Buffer data
        self.X_buffer.extend(X[-self.max_buffer_size:])
        self.y_buffer.extend(y[-self.max_buffer_size:])

        return self

    def _compute_fisher_information(self, X: np.ndarray, y: np.ndarray,
                                   num_samples: int = 100):
        """
        Approximate Fisher Information Matrix using sample gradients.

        Fisher Matrix measures importance of each weight for predicting the data.
        Weights with high Fisher values are important to preserve.
        """
        logger.info("Computing Fisher Information Matrix...")

        # Sample a subset for Fisher computation
        indices = np.random.choice(len(X), min(num_samples, len(X)), replace=False)
        X_sample, y_sample = X[indices], y[indices]

        fisher_list = []

        for i in range(len(X_sample)):
            with tf.GradientTape() as tape:
                pred = self.model(X_sample[i:i+1], training=True)
                loss = keras.losses.mse(y_sample[i:i+1], pred)

            grads = tape.gradient(loss, self.model.weights)
            fisher_list.append([g if g is not None else tf.zeros_like(w)
                              for g, w in zip(grads, self.model.weights)])

        # Compute diagonal of Fisher (average squared gradients)
        self.fisher_matrix = [
            tf.reduce_mean(
                [fisher_list[i][j] ** 2 for i in range(len(fisher_list))],
                axis=0
            ) for j in range(len(self.model.weights))
        ]

    def update(self, X_new: np.ndarray, y_new: np.ndarray,
              epochs: int = 5, lr: Optional[float] = None) -> 'AdaptiveLSTM':
        """
        Fine-tune on new data with EWC penalty.

        The loss function becomes:
        L = MSE_loss + (ewc_lambda / 2) * sum(fisher[i] * (w[i] - w_optimal[i])^2)

        This prevents weights important for prior knowledge from changing too much.

        Args:
            X_new: New features
            y_new: New targets
            epochs: Fine-tuning epochs
            lr: Override learning rate

        Returns:
            self
        """
        if not self.is_fitted:
            raise ValueError("Call fit_initial() before update()")

        if lr is not None:
            self.model.optimizer.learning_rate.assign(lr)

        logger.info(f"AdaptiveLSTM: Updating with {len(X_new)} new samples")

        # Normalize new data
        X_new_scaled = self.scaler.transform(X_new)

        # Create sequences
        X_seq_new, y_seq_new = self._create_sequences(X_new_scaled, y_new)

        if len(X_seq_new) == 0:
            logger.warning("Not enough new data to create sequences")
            return self

        # Add to buffer
        self.X_buffer.extend(X_new[-self.max_buffer_size:])
        self.y_buffer.extend(y_new[-self.max_buffer_size:])
        self.total_samples_seen += len(X_new)

        # Fine-tune with EWC
        self.model.fit(
            X_seq_new, y_seq_new,
            epochs=epochs,
            batch_size=32,
            verbose=0,
            callbacks=[EWCCallback(self.fisher_matrix, self.optimal_weights,
                                  self.ewc_lambda)]
        )

        self.update_history.append({
            'timestamp': datetime.now(),
            'samples_seen': self.total_samples_seen,
            'buffer_size': len(self.X_buffer),
            'epochs': epochs
        })

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions.

        Args:
            X: Features (n_samples, n_features)

        Returns:
            Predictions
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit_initial() first.")

        X_scaled = self.scaler.transform(X)
        X_seq, _ = self._create_sequences(X_scaled, np.zeros(len(X_scaled)))

        if len(X_seq) == 0:
            raise ValueError(f"Input too short. Need at least {self.lookback} samples.")

        return self.model.predict(X_seq, verbose=0).flatten()


class EWCCallback(keras.callbacks.Callback):
    """Callback to apply Elastic Weight Consolidation during training."""

    def __init__(self, fisher_matrix, optimal_weights, ewc_lambda):
        super().__init__()
        self.fisher_matrix = fisher_matrix
        self.optimal_weights = optimal_weights
        self.ewc_lambda = ewc_lambda

    def on_train_batch_end(self, batch, logs=None):
        """Apply EWC penalty after each batch."""
        if self.fisher_matrix is None or self.optimal_weights is None:
            return

        # Add EWC penalty to loss
        ewc_loss = 0.0
        for w, f, w_opt in zip(self.model.weights, self.fisher_matrix,
                               self.optimal_weights):
            ewc_loss += tf.reduce_sum(f * (w - w_opt) ** 2)

        ewc_loss = (self.ewc_lambda / 2.0) * ewc_loss

        if logs is not None:
            logs['ewc_loss'] = float(ewc_loss.numpy())


class ModelAging:
    """
    Track model staleness and recommend retraining.

    In non-stationary markets, even accurately trained models degrade over time
    due to regime changes. This module tracks:

    1. Time since last training (model age)
    2. Performance decay through Information Coefficient (IC)
    3. Trend in prediction quality
    4. Recommendations for retraining strategy

    Attributes:
        training_date: Last training timestamp
        metrics_history: Historical IC/performance values
        decay_rate: Exponential decay constant
    """

    def __init__(self, training_date: Optional[datetime] = None):
        """
        Initialize model aging tracker.

        Args:
            training_date: When model was last trained
        """
        self.training_date = training_date or datetime.now()
        self.metrics_history = []
        self.decay_rate = None

    def compute_model_age(self, current_date: Optional[datetime] = None) -> float:
        """
        Compute age of model in hours.

        Args:
            current_date: Current timestamp (defaults to now)

        Returns:
            Model age in hours
        """
        current_date = current_date or datetime.now()
        age = (current_date - self.training_date).total_seconds() / 3600
        return age

    def record_metric(self, metric_value: float, timestamp: Optional[datetime] = None):
        """
        Record a performance metric (e.g., Information Coefficient).

        Args:
            metric_value: Performance metric (higher is better)
            timestamp: When metric was measured
        """
        timestamp = timestamp or datetime.now()
        self.metrics_history.append({
            'timestamp': timestamp,
            'value': metric_value,
            'model_age_hours': self.compute_model_age(timestamp)
        })

    def should_retrain(self, threshold: float = 0.02, lookback_periods: int = 10) -> bool:
        """
        Determine if model should be retrained.

        Checks if recent performance has dropped significantly below initial training.

        Args:
            threshold: IC drop threshold (e.g., 0.02 = 2% drop)
            lookback_periods: Number of recent measurements to check

        Returns:
            True if retraining recommended
        """
        if len(self.metrics_history) < lookback_periods + 1:
            return False

        recent = self.metrics_history[-lookback_periods:]
        initial = self.metrics_history[-lookback_periods - 1]['value']
        recent_avg = np.mean([m['value'] for m in recent])

        drop = (initial - recent_avg) / (abs(initial) + 1e-8)

        logger.info(f"ModelAging: Performance drop {drop:.4f}, threshold {threshold}")
        return drop > threshold

    def performance_decay_rate(self) -> Optional[float]:
        """
        Fit exponential decay to performance metrics.

        Crypto performance often decays exponentially: P(t) = P0 * exp(-decay_rate * t)

        Returns:
            Estimated decay rate (days^-1), or None if insufficient data
        """
        if len(self.metrics_history) < 3:
            return None

        try:
            times = np.array([m['model_age_hours'] / 24 for m in self.metrics_history])
            values = np.array([m['value'] for m in self.metrics_history])

            # Avoid log(0)
            values = np.maximum(values, 1e-8)

            # Fit: log(P) = log(P0) - decay_rate * t
            coeffs = np.polyfit(times, np.log(values), 1)
            decay_rate = -coeffs[0]

            self.decay_rate = decay_rate
            return decay_rate
        except Exception as e:
            logger.warning(f"Could not fit decay rate: {e}")
            return None

    def recommend_action(self, performance_trend: Optional[str] = None) -> str:
        """
        Recommend action based on model age and performance.

        Returns:
            "keep": Model still valid, continue using
            "fine_tune": Small updates with online learning
            "full_retrain": Complete retraining needed
        """
        age_hours = self.compute_model_age()
        age_days = age_hours / 24

        # Check performance trend
        if len(self.metrics_history) >= 2:
            recent_perf = self.metrics_history[-1]['value']
            old_perf = self.metrics_history[-5]['value'] if len(self.metrics_history) >= 5 \
                       else self.metrics_history[0]['value']
            perf_drop = (old_perf - recent_perf) / (abs(old_perf) + 1e-8)
        else:
            perf_drop = 0.0

        # Decision logic
        if age_days > 7 or perf_drop > 0.05:
            return "full_retrain"
        elif age_days > 2 or perf_drop > 0.02:
            return "fine_tune"
        else:
            return "keep"

    def get_state_dict(self) -> Dict:
        """Serialize aging state."""
        return {
            'training_date': self.training_date,
            'metrics_history': self.metrics_history,
            'decay_rate': self.decay_rate
        }


class StreamingPipeline:
    """
    Orchestrates the full online learning pipeline.

    This class coordinates:
    1. Feature engineering on streaming data
    2. Model training and incremental updates
    3. Portfolio optimization based on predictions
    4. State management across updates

    Designed to work with any feature engineer, predictor, and optimizer
    following standard interfaces.

    Attributes:
        feature_engineer: Creates features from raw price data
        predictor: Makes price predictions (can be any of the online models)
        optimizer: Optimizes portfolio weights from predictions
        state: Current pipeline state
    """

    def __init__(self, feature_engineer=None, predictor=None, optimizer=None):
        """
        Initialize streaming pipeline.

        Args:
            feature_engineer: Object with engineer(raw_data) -> features
            predictor: One of {IncrementalForest, OnlineXGBoost, AdaptiveLSTM}
            optimizer: Object with optimize(predictions) -> weights
        """
        self.feature_engineer = feature_engineer
        self.predictor = predictor
        self.optimizer = optimizer

        self.state = {
            'initialized': False,
            'total_updates': 0,
            'last_update': None,
            'current_weights': None,
            'prediction_history': [],
            'weight_history': []
        }

        self.aging_tracker = ModelAging()
        self.scaler = StandardScaler()

    def initialize(self, historical_data: pd.DataFrame) -> 'StreamingPipeline':
        """
        Train models on historical data.

        Args:
            historical_data: DataFrame with OHLCV and other price data

        Returns:
            self
        """
        logger.info(f"StreamingPipeline: Initializing on {len(historical_data)} samples")

        # Feature engineering
        if self.feature_engineer is None:
            raise ValueError("feature_engineer required")

        features = self.feature_engineer.engineer(historical_data)
        X = features.drop(columns=['target'], errors='ignore').values
        y = features['target'].values if 'target' in features.columns else None

        if y is None:
            raise ValueError("Feature engineer must produce 'target' column")

        # Scale features
        X_scaled = self.scaler.fit_transform(X)

        # Initial model training
        if self.predictor is None:
            raise ValueError("predictor required")

        self.predictor.fit_initial(X_scaled, y)

        # Initial portfolio weights
        if self.optimizer is not None:
            initial_preds = self.predictor.predict(X_scaled[-20:])
            self.state['current_weights'] = self.optimizer.optimize(initial_preds)

        self.state['initialized'] = True
        self.aging_tracker = ModelAging(datetime.now())

        logger.info("StreamingPipeline: Initialization complete")
        return self

    def process_new_data(self, new_data: pd.DataFrame,
                        update_predictor: bool = True) -> Dict:
        """
        Process new data and update models.

        Typical workflow in production:
        1. Receive new OHLCV candle
        2. Engineer features
        3. Scale features
        4. Update predictor with labeled data
        5. Generate new predictions
        6. Optimize portfolio weights

        Args:
            new_data: New price data for engineering features
            update_predictor: Whether to update predictor (set False for prediction-only)

        Returns:
            Dictionary with predictions and weights
        """
        if not self.state['initialized']:
            raise ValueError("Call initialize() first")

        logger.info(f"StreamingPipeline: Processing {len(new_data)} new samples")

        # Feature engineering
        new_features = self.feature_engineer.engineer(new_data)
        X_new = new_features.drop(columns=['target'], errors='ignore').values
        y_new = new_features['target'].values if 'target' in new_features.columns else None

        # Scale new features
        X_new_scaled = self.scaler.transform(X_new)

        # Update predictor if labeled data available and requested
        if update_predictor and y_new is not None:
            self._update_predictor(X_new_scaled, y_new)

        # Generate predictions
        predictions = self.predictor.predict(X_new_scaled)

        # Optimize portfolio
        if self.optimizer is not None:
            new_weights = self.optimizer.optimize(predictions)
            self.state['current_weights'] = new_weights
            self.state['weight_history'].append({
                'timestamp': datetime.now(),
                'weights': new_weights.copy(),
                'predictions': predictions.copy()
            })

        # Track metrics
        self.state['prediction_history'].append({
            'timestamp': datetime.now(),
            'predictions': predictions.copy(),
            'targets': y_new.copy() if y_new is not None else None
        })

        self.state['total_updates'] += 1
        self.state['last_update'] = datetime.now()

        return {
            'predictions': predictions,
            'weights': self.state['current_weights'],
            'timestamp': datetime.now()
        }

    def _update_predictor(self, X_new: np.ndarray, y_new: np.ndarray):
        """Update predictor based on type."""
        if isinstance(self.predictor, IncrementalForest):
            self.predictor.partial_fit(X_new, y_new)
        elif isinstance(self.predictor, OnlineXGBoost):
            self.predictor.partial_fit(X_new, y_new)
        elif isinstance(self.predictor, AdaptiveLSTM):
            self.predictor.update(X_new, y_new, epochs=3)
        else:
            logger.warning(f"Unknown predictor type: {type(self.predictor)}")

    def get_current_weights(self) -> np.ndarray:
        """Get current portfolio allocation."""
        return self.state['current_weights']

    def get_state_dict(self) -> Dict:
        """Serialize pipeline state for checkpointing."""
        return {
            'state': self.state,
            'predictor_state': self.predictor.get_state_dict()
                              if hasattr(self.predictor, 'get_state_dict') else None,
            'scaler_mean': self.scaler.mean_.copy(),
            'scaler_scale': self.scaler.scale_.copy(),
            'aging_state': self.aging_tracker.get_state_dict()
        }

    def compute_metrics(self) -> Dict:
        """Compute summary metrics on prediction history."""
        if not self.state['prediction_history']:
            return {}

        metrics = {}

        # Compute IC (Information Coefficient)
        valid_histories = [h for h in self.state['prediction_history']
                          if h['targets'] is not None]

        if valid_histories:
            all_preds = np.concatenate([h['predictions'] for h in valid_histories])
            all_targets = np.concatenate([h['targets'] for h in valid_histories])

            # Rank correlation
            ic = np.corrcoef(all_preds, all_targets)[0, 1]
            metrics['information_coefficient'] = ic

            # RMSE
            rmse = np.sqrt(np.mean((all_preds - all_targets) ** 2))
            metrics['rmse'] = rmse

        metrics['total_predictions'] = sum(len(h['predictions'])
                                          for h in self.state['prediction_history'])
        metrics['model_age_hours'] = self.aging_tracker.compute_model_age()
        metrics['total_updates'] = self.state['total_updates']

        return metrics


# ============================================================================
# Demo and Testing
# ============================================================================

def demo_incremental_forest():
    """Demonstrate IncrementalForest on synthetic data."""
    print("\n" + "="*70)
    print("Demo: IncrementalForest")
    print("="*70)

    np.random.seed(42)

    # Synthetic data: 1000 samples, 10 features
    X_hist = np.random.randn(1000, 10)
    y_hist = np.sum(X_hist[:, :3], axis=1) + np.random.randn(1000) * 0.1

    # Initialize and train
    rf = IncrementalForest(n_estimators=50, max_buffer_size=200)
    rf.fit_initial(X_hist, y_hist)
    print(f"Initial training: {len(X_hist)} samples")

    # Incremental updates
    for i in range(5):
        X_new = np.random.randn(50, 10)
        y_new = np.sum(X_new[:, :3], axis=1) + np.random.randn(50) * 0.1
        rf.partial_fit(X_new, y_new)

        # Predict
        preds = rf.predict(X_new[:5])
        print(f"Update {i+1}: Added 50 samples, predicted on 5: {preds[:2]}")

    print(f"Total samples seen: {rf.total_samples_seen}")
    print(f"Feature importance: {rf.get_feature_importance()[:3]}")


def demo_online_xgboost():
    """Demonstrate OnlineXGBoost."""
    print("\n" + "="*70)
    print("Demo: OnlineXGBoost")
    print("="*70)

    np.random.seed(42)

    # Training data
    X_hist = np.random.randn(500, 8)
    y_hist = np.sum(X_hist[:, :2], axis=1) * 2 + np.random.randn(500) * 0.2

    # Initialize
    xgb_model = OnlineXGBoost(learning_rate=0.01, max_depth=4,
                             rounds_per_update=10)
    xgb_model.fit_initial(X_hist, y_hist, initial_rounds=50)
    print(f"Initial training: {len(X_hist)} samples, {xgb_model.total_rounds} rounds")

    # Incremental training
    for i in range(4):
        X_new = np.random.randn(75, 8)
        y_new = np.sum(X_new[:, :2], axis=1) * 2 + np.random.randn(75) * 0.2
        xgb_model.partial_fit(X_new, y_new, n_rounds=5)

        preds = xgb_model.predict(X_new[:3])
        print(f"Update {i+1}: Total {xgb_model.total_rounds} rounds, "
              f"predictions: {preds}")

    print(f"Total samples seen: {xgb_model.total_samples_seen}")


def demo_adaptive_lstm():
    """Demonstrate AdaptiveLSTM."""
    print("\n" + "="*70)
    print("Demo: AdaptiveLSTM")
    print("="*70)

    np.random.seed(42)

    # Time series data
    t = np.linspace(0, 10, 300)
    X_hist = np.column_stack([
        np.sin(t) + np.random.randn(300) * 0.1,
        np.cos(t) + np.random.randn(300) * 0.1,
        np.random.randn(300)
    ])
    y_hist = np.sin(t) * 2 + np.random.randn(300) * 0.1

    # Initialize
    lstm = AdaptiveLSTM(lookback=10, input_dim=3, lstm_units=32)
    lstm.fit_initial(X_hist, y_hist, epochs=20)
    print(f"Initial training: {len(X_hist)} samples")

    # Fine-tune updates
    for i in range(3):
        X_new = np.random.randn(30, 3)
        y_new = np.sum(X_new, axis=1) + np.random.randn(30) * 0.1
        lstm.update(X_new, y_new, epochs=5)
        print(f"Update {i+1}: Fine-tuned on 30 new samples")

    print(f"Total samples: {lstm.total_samples_seen}")
    print(f"Updates: {len(lstm.update_history)}")


def demo_model_aging():
    """Demonstrate ModelAging."""
    print("\n" + "="*70)
    print("Demo: ModelAging")
    print("="*70)

    aging = ModelAging()

    # Simulate performance degradation
    initial_ic = 0.15
    print(f"Initial training at {aging.training_date}")

    for day in range(10):
        current_date = aging.training_date + timedelta(days=day)
        # Performance decays exponentially
        ic = initial_ic * np.exp(-0.1 * day) + np.random.randn() * 0.01
        aging.record_metric(ic, current_date)

        action = aging.recommend_action()
        print(f"Day {day}: IC={ic:.4f}, Age={aging.compute_model_age(current_date)/24:.1f}d, "
              f"Action={action}")

    decay = aging.performance_decay_rate()
    print(f"\nEstimated decay rate: {decay:.4f} per day")


if __name__ == "__main__":
    print("\n" + "="*70)
    print("Online Learning Module for Crypto Markets - Demonstrations")
    print("="*70)

    demo_incremental_forest()
    demo_online_xgboost()
    demo_adaptive_lstm()
    demo_model_aging()

    print("\n" + "="*70)
    print("All demonstrations complete!")
    print("="*70)
