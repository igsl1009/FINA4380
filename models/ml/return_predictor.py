"""
Return Prediction Models for Crypto Portfolio Optimization.

Provides multiple ML models that predict future returns, which then feed
into the portfolio optimizer for asset allocation decisions.

Models included:
    1. RandomForestPredictor  - Ensemble tree model (good baseline)
    2. XGBoostPredictor       - Gradient boosting (best tabular performance)
    3. LSTMPredictor          - Recurrent neural net (captures temporal patterns)
    4. EnsemblePredictor      - Weighted combination of all models

Usage:
    from models.return_predictor import XGBoostPredictor

    model = XGBoostPredictor()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    model.evaluate(X_test, y_test)
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, List, Tuple
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)
import logging
import warnings
import joblib
from pathlib import Path

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


# ======================================================================
# Base class
# ======================================================================

class BasePredictor:
    """Abstract base for all return prediction models."""

    def __init__(self, name: str = "BasePredictor"):
        self.name = name
        self.model = None
        self.is_fitted = False
        self.feature_names: List[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series, **kwargs):
        raise NotImplementedError

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """Evaluate model on test data."""
        preds = self.predict(X)
        metrics = {
            "mse": mean_squared_error(y, preds),
            "rmse": np.sqrt(mean_squared_error(y, preds)),
            "mae": mean_absolute_error(y, preds),
            "r2": r2_score(y, preds),
            "directional_accuracy": np.mean(np.sign(preds) == np.sign(y)),
            "ic": np.corrcoef(preds, y)[0, 1],  # Information Coefficient
        }
        logger.info(f"[{self.name}] Evaluation: {metrics}")
        return metrics

    def cross_validate(
        self, X: pd.DataFrame, y: pd.Series, n_splits: int = 5
    ) -> Dict[str, List[float]]:
        """Time-series cross-validation (walk-forward)."""
        tscv = TimeSeriesSplit(n_splits=n_splits)
        results = {"mse": [], "rmse": [], "mae": [], "r2": [], "directional_accuracy": [], "ic": []}

        for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            self.fit(X_train, y_train)
            metrics = self.evaluate(X_test, y_test)

            for key in results:
                results[key].append(metrics[key])

            logger.info(f"[{self.name}] Fold {fold+1}/{n_splits}: R2={metrics['r2']:.4f}")

        # Summary
        summary = {k: {"mean": np.mean(v), "std": np.std(v)} for k, v in results.items()}
        logger.info(f"[{self.name}] CV Summary: {summary}")
        return results

    def save(self, path: str):
        """Save model to disk."""
        joblib.dump({"model": self.model, "feature_names": self.feature_names}, path)
        logger.info(f"[{self.name}] Saved to {path}")

    def load(self, path: str):
        """Load model from disk."""
        data = joblib.load(path)
        self.model = data["model"]
        self.feature_names = data["feature_names"]
        self.is_fitted = True
        logger.info(f"[{self.name}] Loaded from {path}")


# ======================================================================
# 1. Random Forest
# ======================================================================

class RandomForestPredictor(BasePredictor):
    """
    Random Forest for return prediction.

    Good baseline model. Handles non-linear relationships well,
    provides feature importances, and is robust to outliers.

    Args:
        n_estimators: Number of trees (default 200)
        max_depth: Maximum tree depth (None = unlimited)
        min_samples_leaf: Minimum samples per leaf
        random_state: Reproducibility seed
    """

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: Optional[int] = 10,
        min_samples_leaf: int = 20,
        random_state: int = 42,
    ):
        super().__init__(name="RandomForest")
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            n_jobs=-1,
        )

    def fit(self, X: pd.DataFrame, y: pd.Series, **kwargs):
        self.feature_names = X.columns.tolist()
        self.model.fit(X, y)
        self.is_fitted = True
        logger.info(f"[{self.name}] Fitted on {X.shape[0]} samples, {X.shape[1]} features.")
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X)

    def feature_importance(self) -> pd.Series:
        """Get feature importance rankings."""
        return pd.Series(
            self.model.feature_importances_,
            index=self.feature_names,
        ).sort_values(ascending=False)


# ======================================================================
# 2. XGBoost
# ======================================================================

class XGBoostPredictor(BasePredictor):
    """
    XGBoost gradient boosting for return prediction.

    Typically the best-performing model for tabular financial data.
    Handles missing values natively and provides regularization.

    Args:
        n_estimators: Number of boosting rounds
        max_depth: Tree depth
        learning_rate: Step size shrinkage
        subsample: Row sampling ratio
        colsample_bytree: Feature sampling ratio
        reg_alpha: L1 regularization
        reg_lambda: L2 regularization
    """

    def __init__(
        self,
        n_estimators: int = 300,
        max_depth: int = 6,
        learning_rate: float = 0.05,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_alpha: float = 0.1,
        reg_lambda: float = 1.0,
        random_state: int = 42,
    ):
        super().__init__(name="XGBoost")
        self.params = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "reg_alpha": reg_alpha,
            "reg_lambda": reg_lambda,
            "random_state": random_state,
        }

    def fit(self, X: pd.DataFrame, y: pd.Series, eval_set: Optional[list] = None, **kwargs):
        try:
            import xgboost as xgb
        except ImportError:
            raise ImportError("xgboost not installed. Run: pip install xgboost")

        self.feature_names = X.columns.tolist()
        self.model = xgb.XGBRegressor(
            **self.params,
            objective="reg:squarederror",
            tree_method="hist",
            verbosity=0,
        )

        fit_params = {}
        if eval_set:
            fit_params["eval_set"] = eval_set
            fit_params["verbose"] = False

        self.model.fit(X, y, **fit_params)
        self.is_fitted = True
        logger.info(f"[{self.name}] Fitted on {X.shape[0]} samples, {X.shape[1]} features.")
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X)

    def feature_importance(self) -> pd.Series:
        return pd.Series(
            self.model.feature_importances_,
            index=self.feature_names,
        ).sort_values(ascending=False)


# ======================================================================
# 3. LSTM (PyTorch)
# ======================================================================

class LSTMPredictor(BasePredictor):
    """
    LSTM neural network for sequential return prediction.

    Captures temporal dependencies in the feature sequence.
    Requires reshaping data into sequences.

    Args:
        seq_length: Number of time steps in each input sequence
        hidden_size: LSTM hidden dimension
        num_layers: Number of stacked LSTM layers
        dropout: Dropout rate for regularization
        learning_rate: Optimizer learning rate
        epochs: Training epochs
        batch_size: Mini-batch size
    """

    def __init__(
        self,
        seq_length: int = 20,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        learning_rate: float = 0.001,
        epochs: int = 50,
        batch_size: int = 32,
    ):
        super().__init__(name="LSTM")
        self.seq_length = seq_length
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.lr = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.device = None
        self._scaler_y = None

    def _create_sequences(
        self, X: np.ndarray, y: Optional[np.ndarray] = None
    ) -> Tuple:
        """Convert flat data into sequences of (seq_length, n_features)."""
        sequences = []
        targets = []
        for i in range(len(X) - self.seq_length):
            sequences.append(X[i : i + self.seq_length])
            if y is not None:
                targets.append(y[i + self.seq_length])

        sequences = np.array(sequences)
        if y is not None:
            targets = np.array(targets)
            return sequences, targets
        return sequences, None

    def fit(self, X: pd.DataFrame, y: pd.Series, **kwargs):
        try:
            import torch
            import torch.nn as nn
            from torch.utils.data import DataLoader, TensorDataset
        except ImportError:
            raise ImportError("PyTorch not installed. Run: pip install torch")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.feature_names = X.columns.tolist()
        n_features = X.shape[1]

        # Create sequences
        X_seq, y_seq = self._create_sequences(X.values, y.values)

        # Build model
        class LSTMModel(nn.Module):
            def __init__(self, input_size, hidden_size, num_layers, dropout):
                super().__init__()
                self.lstm = nn.LSTM(
                    input_size, hidden_size, num_layers,
                    batch_first=True, dropout=dropout,
                )
                self.fc = nn.Linear(hidden_size, 1)

            def forward(self, x):
                out, _ = self.lstm(x)
                out = self.fc(out[:, -1, :])  # Last time step
                return out.squeeze()

        self.model = LSTMModel(n_features, self.hidden_size, self.num_layers, self.dropout)
        self.model.to(self.device)

        # Data loaders
        X_tensor = torch.FloatTensor(X_seq).to(self.device)
        y_tensor = torch.FloatTensor(y_seq).to(self.device)
        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)

        # Training
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = nn.MSELoss()

        self.model.train()
        for epoch in range(self.epochs):
            epoch_loss = 0
            for batch_X, batch_y in loader:
                optimizer.zero_grad()
                pred = self.model(batch_X)
                loss = criterion(pred, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

            if (epoch + 1) % 10 == 0:
                logger.info(
                    f"[{self.name}] Epoch {epoch+1}/{self.epochs}, "
                    f"Loss: {epoch_loss/len(loader):.6f}"
                )

        self.is_fitted = True
        logger.info(f"[{self.name}] Training complete.")
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        import torch

        self.model.eval()
        X_seq, _ = self._create_sequences(X.values)
        X_tensor = torch.FloatTensor(X_seq).to(self.device)

        with torch.no_grad():
            preds = self.model(X_tensor).cpu().numpy()

        # Pad beginning with NaN (lost due to sequence creation)
        padding = np.full(self.seq_length, np.nan)
        return np.concatenate([padding, preds])

    def save(self, path: str):
        import torch
        torch.save(
            {
                "model_state": self.model.state_dict(),
                "feature_names": self.feature_names,
                "config": {
                    "seq_length": self.seq_length,
                    "hidden_size": self.hidden_size,
                    "num_layers": self.num_layers,
                    "dropout": self.dropout,
                },
            },
            path,
        )


# ======================================================================
# 4. Ensemble
# ======================================================================

class EnsemblePredictor(BasePredictor):
    """
    Weighted ensemble of multiple predictors.

    Combines predictions from RF, XGBoost, and optionally LSTM
    using inverse-MSE weighting or equal weights.

    Args:
        models: List of (name, model) tuples
        weighting: "equal" or "inverse_mse"
    """

    def __init__(
        self,
        models: Optional[List[Tuple[str, BasePredictor]]] = None,
        weighting: str = "inverse_mse",
    ):
        super().__init__(name="Ensemble")
        if models is None:
            models = [
                ("rf", RandomForestPredictor()),
                ("xgb", XGBoostPredictor()),
            ]
        self.models = models
        self.weighting = weighting
        self.weights: Dict[str, float] = {}

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        val_X: Optional[pd.DataFrame] = None,
        val_y: Optional[pd.Series] = None,
        **kwargs,
    ):
        """Fit all sub-models and compute weights."""
        self.feature_names = X.columns.tolist()

        # If no validation set, use last 20% of training data
        if val_X is None:
            split = int(len(X) * 0.8)
            train_X, val_X = X.iloc[:split], X.iloc[split:]
            train_y, val_y = y.iloc[:split], y.iloc[split:]
        else:
            train_X, train_y = X, y

        mse_scores = {}
        for name, model in self.models:
            logger.info(f"[{self.name}] Fitting {name}...")
            model.fit(train_X, train_y)
            preds = model.predict(val_X)

            # Handle LSTM padding
            valid_mask = ~np.isnan(preds)
            mse = mean_squared_error(val_y.values[valid_mask], preds[valid_mask])
            mse_scores[name] = mse

        # Compute weights
        if self.weighting == "inverse_mse":
            inv_mse = {k: 1.0 / v for k, v in mse_scores.items()}
            total = sum(inv_mse.values())
            self.weights = {k: v / total for k, v in inv_mse.items()}
        else:
            n = len(self.models)
            self.weights = {name: 1.0 / n for name, _ in self.models}

        logger.info(f"[{self.name}] Weights: {self.weights}")

        # Refit on full training data
        for name, model in self.models:
            model.fit(X, y)

        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Weighted average of all model predictions."""
        predictions = {}
        for name, model in self.models:
            preds = model.predict(X)
            predictions[name] = preds

        # Stack and weight
        result = np.zeros(len(X))
        for name, preds in predictions.items():
            valid = ~np.isnan(preds)
            result[valid] += self.weights[name] * preds[valid]

        return result


# ======================================================================
# Convenience
# ======================================================================

def quick_train(
    X: pd.DataFrame,
    y: pd.Series,
    model_type: str = "xgboost",
) -> BasePredictor:
    """One-liner to train a model."""
    models = {
        "rf": RandomForestPredictor,
        "random_forest": RandomForestPredictor,
        "xgboost": XGBoostPredictor,
        "xgb": XGBoostPredictor,
        "lstm": LSTMPredictor,
        "ensemble": EnsemblePredictor,
    }

    if model_type not in models:
        raise ValueError(f"Unknown model: {model_type}. Choose from {list(models.keys())}")

    model = models[model_type]()
    model.fit(X, y)
    return model


if __name__ == "__main__":
    # Quick demo with synthetic data
    np.random.seed(42)
    n, p = 500, 20
    X = pd.DataFrame(np.random.randn(n, p), columns=[f"f{i}" for i in range(p)])
    y = pd.Series(0.01 * X.iloc[:, 0] + 0.005 * np.random.randn(n))

    split = int(n * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    # Test Random Forest
    rf = RandomForestPredictor()
    rf.fit(X_train, y_train)
    print("RF:", rf.evaluate(X_test, y_test))

    # Test XGBoost
    try:
        xgb = XGBoostPredictor()
        xgb.fit(X_train, y_train)
        print("XGB:", xgb.evaluate(X_test, y_test))
    except ImportError:
        print("XGBoost not installed, skipping.")

    print("\nDone!")
