"""
Hyperparameter Tuning Module for Crypto Portfolio Optimization ML Pipeline

This module provides comprehensive hyperparameter tuning utilities for various machine learning
models used in crypto portfolio optimization, including tree-based models, gradient boosting,
and deep learning architectures. It supports multiple tuning strategies: grid search, random
search, and Bayesian optimization.

Classes:
    HyperparameterTuner: Abstract base class for all tuning strategies
    GridSearchTuner: Exhaustive grid search with walk-forward cross-validation
    RandomSearchTuner: Random sampling from parameter distributions
    BayesianTuner: Bayesian optimization using Optuna
    PortfolioTuner: Specialized tuner for portfolio optimizer parameters

Author: ML Pipeline
Date: 2025
"""

import numpy as np
import pandas as pd
import warnings
import matplotlib.pyplot as plt
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Any, Optional, Callable
from datetime import datetime
from itertools import product
from sklearn.model_selection import TimeSeriesSplit
from dataclasses import dataclass, field

# Try to import optional dependencies
try:
    import optuna
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False
    optuna = None

warnings.filterwarnings('ignore')


@dataclass
class TuneResult:
    """Container for hyperparameter tuning results."""
    params: Dict[str, Any]
    metrics: Dict[str, float]
    fold: int
    timestamp: datetime = field(default_factory=datetime.now)


class HyperparameterTuner(ABC):
    """
    Abstract base class for hyperparameter tuning strategies.

    This class defines the interface that all tuning strategies must implement,
    including parameter validation, cross-validation setup, and result tracking.

    Attributes:
        model_type (str): Type of model being tuned (e.g., 'RandomForest', 'XGBoost', 'LSTM')
        search_space (Dict): Parameter search space definition
        scoring_metrics (List[str]): Metrics to compute during tuning
        n_splits (int): Number of cross-validation folds
        random_state (int): Random seed for reproducibility
        results (List[TuneResult]): Results from tuning trials
    """

    def __init__(
        self,
        model_type: str,
        search_space: Dict[str, List[Any]],
        scoring_metrics: Optional[List[str]] = None,
        n_splits: int = 5,
        random_state: int = 42,
        verbose: int = 1
    ):
        """
        Initialize the hyperparameter tuner.

        Args:
            model_type: Type of model being tuned
            search_space: Parameter search space (varies by tuner subclass)
            scoring_metrics: Metrics to track during tuning
            n_splits: Number of time series cross-validation folds
            random_state: Random seed for reproducibility
            verbose: Verbosity level (0=silent, 1=progress, 2=detailed)
        """
        self.model_type = model_type
        self.search_space = search_space
        self.scoring_metrics = scoring_metrics or ['mse', 'ic', 'directional_accuracy']
        self.n_splits = n_splits
        self.random_state = random_state
        self.verbose = verbose
        self.results: List[TuneResult] = []
        self.best_params: Optional[Dict[str, Any]] = None
        self.best_score: float = float('inf')

        np.random.seed(random_state)

    @staticmethod
    def get_default_search_space(model_type: str) -> Dict[str, List[Any]]:
        """
        Get predefined search space for common model types.

        Args:
            model_type: Type of model ('RandomForest', 'XGBoost', 'LSTM', 'CryptoMultiStage', 'Portfolio')

        Returns:
            Dictionary defining parameter search space

        Raises:
            ValueError: If model_type is not recognized
        """
        search_spaces = {
            'RandomForest': {
                'n_estimators': [100, 200, 500],
                'max_depth': [5, 10, 15, None],
                'min_samples_leaf': [10, 20, 50]
            },
            'XGBoost': {
                'n_estimators': [100, 300, 500],
                'max_depth': [3, 6, 9],
                'learning_rate': [0.01, 0.05, 0.1],
                'subsample': [0.7, 0.8, 0.9],
                'colsample_bytree': [0.7, 0.8, 0.9],
                'reg_alpha': [0, 0.1, 1.0],
                'reg_lambda': [0.5, 1.0, 2.0]
            },
            'LSTM': {
                'seq_length': [10, 20, 30],
                'hidden_size': [32, 64, 128],
                'num_layers': [1, 2, 3],
                'dropout': [0.1, 0.2, 0.3],
                'learning_rate': [0.0005, 0.001, 0.005],
                'epochs': [50, 100],
                'batch_size': [16, 32]
            },
            'CryptoMultiStage': {
                'seq_length': [10, 20, 30],
                'cnn_channels': [32, 64],
                'lstm_hidden': [64, 128],
                'lstm_layers': [1, 2],
                'fusion_dim': [64, 128],
                'dropout': [0.1, 0.2],
                'learning_rate': [0.0005, 0.001],
                'batch_size': [16, 32],
                'epochs': [50, 100]
            },
            'Portfolio': {
                'max_weight': [0.05, 0.1, 0.2],
                'risk_aversion': [0.5, 1.0, 2.0],
                'rebalance_freq': [5, 10, 20],
                'lookback': [60, 90, 120]
            }
        }

        if model_type not in search_spaces:
            raise ValueError(f"Unknown model_type: {model_type}. Available: {list(search_spaces.keys())}")

        return search_spaces[model_type]

    @abstractmethod
    def tune(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        model_class: type,
        scoring_fn: Callable,
        **kwargs
    ) -> Tuple[Dict[str, Any], pd.DataFrame]:
        """
        Execute hyperparameter tuning.

        Args:
            X_train: Training feature matrix (time series aware)
            y_train: Training target vector
            model_class: Model class to instantiate and train
            scoring_fn: Function to compute metrics (takes model, X, y)
            **kwargs: Additional arguments passed to model_class

        Returns:
            Tuple of (best_params dict, results DataFrame)
        """
        pass

    def get_best_params(self) -> Dict[str, Any]:
        """
        Get the best hyperparameters found during tuning.

        Returns:
            Dictionary of best parameters

        Raises:
            RuntimeError: If tune() has not been called yet
        """
        if self.best_params is None:
            raise RuntimeError("Must call tune() before get_best_params()")
        return self.best_params

    def get_results_df(self) -> pd.DataFrame:
        """
        Get all tuning results as a DataFrame.

        Returns:
            DataFrame with columns: param_*, metric_*, fold, timestamp

        Raises:
            RuntimeError: If tune() has not been called yet
        """
        if not self.results:
            raise RuntimeError("Must call tune() before get_results_df()")

        rows = []
        for result in self.results:
            row = {f"param_{k}": v for k, v in result.params.items()}
            row.update({f"metric_{k}": v for k, v in result.metrics.items()})
            row['fold'] = result.fold
            row['timestamp'] = result.timestamp
            rows.append(row)

        return pd.DataFrame(rows)

    def plot_results(
        self,
        metric: str = 'mse',
        save_path: Optional[str] = None,
        figsize: Tuple[int, int] = (12, 6)
    ) -> None:
        """
        Plot tuning results for a specific metric.

        Args:
            metric: Metric to plot
            save_path: Path to save figure (if None, displays only)
            figsize: Figure size as (width, height)
        """
        if not self.results:
            raise RuntimeError("Must call tune() before plot_results()")

        df = self.get_results_df()
        metric_col = f'metric_{metric}'

        if metric_col not in df.columns:
            raise ValueError(f"Metric '{metric}' not in results. Available: {self.scoring_metrics}")

        fig, axes = plt.subplots(1, 2, figsize=figsize)

        # Plot 1: Metric distribution across folds
        axes[0].hist(df[metric_col], bins=20, edgecolor='black', alpha=0.7)
        axes[0].set_xlabel(f'{metric} Score')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title(f'Distribution of {metric} Across Trials')
        axes[0].axvline(df[metric_col].min(), color='red', linestyle='--', label='Best')
        axes[0].legend()

        # Plot 2: Metric over trials
        df_sorted = df.sort_values('timestamp').reset_index(drop=True)
        axes[1].plot(df_sorted[metric_col], marker='o', alpha=0.7)
        axes[1].set_xlabel('Trial Number')
        axes[1].set_ylabel(f'{metric} Score')
        axes[1].set_title(f'{metric} Over Tuning Progression')
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            if self.verbose >= 1:
                print(f"Plot saved to {save_path}")
        else:
            plt.show()

        plt.close()

    def _setup_cross_validation(self, X_train: np.ndarray) -> TimeSeriesSplit:
        """
        Setup time series cross-validation splitter.

        Args:
            X_train: Training data to determine split sizes

        Returns:
            TimeSeriesSplit object configured for walk-forward validation
        """
        return TimeSeriesSplit(n_splits=self.n_splits)


class GridSearchTuner(HyperparameterTuner):
    """
    Exhaustive grid search over specified parameter values.

    This tuner evaluates all possible combinations of hyperparameters defined in
    the search space using walk-forward time series cross-validation.

    Attributes:
        model_type: Type of model being tuned
        search_space: Grid of parameters to search
        n_combinations: Total number of parameter combinations
    """

    def __init__(self, *args, **kwargs):
        """Initialize GridSearchTuner."""
        super().__init__(*args, **kwargs)
        # Calculate total combinations
        self.n_combinations = np.prod([len(v) for v in self.search_space.values()])

    def tune(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        model_class: type,
        scoring_fn: Callable,
        **kwargs
    ) -> Tuple[Dict[str, Any], pd.DataFrame]:
        """
        Execute exhaustive grid search with walk-forward validation.

        Args:
            X_train: Training features (n_samples, n_features)
            y_train: Training targets (n_samples,)
            model_class: Model class to instantiate
            scoring_fn: Function computing metrics
            **kwargs: Additional arguments for model_class

        Returns:
            Tuple of (best_params, results_df)
        """
        cv = self._setup_cross_validation(X_train)
        param_names = list(self.search_space.keys())
        param_values = list(self.search_space.values())

        if self.verbose >= 1:
            print(f"[GridSearch] Starting {self.n_combinations} parameter combinations, {self.n_splits} folds")

        trial_count = 0
        best_fold_scores = {}

        for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X_train)):
            X_fold_train, X_fold_test = X_train[train_idx], X_train[test_idx]
            y_fold_train, y_fold_test = y_train[train_idx], y_train[test_idx]

            for param_combo in product(*param_values):
                params = dict(zip(param_names, param_combo))

                try:
                    model = model_class(**params, **kwargs)
                    model.fit(X_fold_train, y_fold_train)
                    metrics = scoring_fn(model, X_fold_test, y_fold_test)

                    # Track primary metric (usually MSE)
                    primary_metric = metrics.get('mse', metrics.get(self.scoring_metrics[0]))

                    # Store result
                    result = TuneResult(params=params, metrics=metrics, fold=fold_idx)
                    self.results.append(result)

                    # Update best params based on primary metric
                    param_key = tuple(sorted(params.items()))
                    if param_key not in best_fold_scores:
                        best_fold_scores[param_key] = []
                    best_fold_scores[param_key].append(primary_metric)

                    trial_count += 1

                except Exception as e:
                    if self.verbose >= 2:
                        print(f"Trial failed with params {params}: {str(e)}")
                    continue

        # Find best parameters by average score
        best_param_key = min(best_fold_scores.keys(), key=lambda k: np.mean(best_fold_scores[k]))
        self.best_params = dict(best_param_key)
        self.best_score = np.mean(best_fold_scores[best_param_key])

        if self.verbose >= 1:
            print(f"[GridSearch] Completed {trial_count} trials. Best score: {self.best_score:.6f}")
            print(f"[GridSearch] Best params: {self.best_params}")

        return self.best_params, self.get_results_df()


class RandomSearchTuner(HyperparameterTuner):
    """
    Random sampling of hyperparameters from distributions.

    This tuner randomly samples parameter combinations from the search space,
    which is more efficient than grid search for high-dimensional spaces.

    Attributes:
        n_iter: Number of parameter combinations to sample
    """

    def __init__(self, *args, n_iter: int = 20, **kwargs):
        """
        Initialize RandomSearchTuner.

        Args:
            n_iter: Number of random parameter combinations to evaluate
        """
        super().__init__(*args, **kwargs)
        self.n_iter = n_iter

    def tune(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        model_class: type,
        scoring_fn: Callable,
        **kwargs
    ) -> Tuple[Dict[str, Any], pd.DataFrame]:
        """
        Execute random search with walk-forward validation.

        Args:
            X_train: Training features (n_samples, n_features)
            y_train: Training targets (n_samples,)
            model_class: Model class to instantiate
            scoring_fn: Function computing metrics
            **kwargs: Additional arguments for model_class

        Returns:
            Tuple of (best_params, results_df)
        """
        cv = self._setup_cross_validation(X_train)
        param_names = list(self.search_space.keys())

        if self.verbose >= 1:
            print(f"[RandomSearch] Starting {self.n_iter} random trials, {self.n_splits} folds")

        trial_count = 0
        best_fold_scores = {}

        for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X_train)):
            X_fold_train, X_fold_test = X_train[train_idx], X_train[test_idx]
            y_fold_train, y_fold_test = y_train[train_idx], y_train[test_idx]

            for iteration in range(self.n_iter):
                # Randomly sample parameters
                params = {}
                for param_name in param_names:
                    param_values = self.search_space[param_name]
                    params[param_name] = np.random.choice(param_values)

                try:
                    model = model_class(**params, **kwargs)
                    model.fit(X_fold_train, y_fold_train)
                    metrics = scoring_fn(model, X_fold_test, y_fold_test)

                    primary_metric = metrics.get('mse', metrics.get(self.scoring_metrics[0]))

                    result = TuneResult(params=params, metrics=metrics, fold=fold_idx)
                    self.results.append(result)

                    param_key = tuple(sorted(params.items()))
                    if param_key not in best_fold_scores:
                        best_fold_scores[param_key] = []
                    best_fold_scores[param_key].append(primary_metric)

                    trial_count += 1

                except Exception as e:
                    if self.verbose >= 2:
                        print(f"Trial failed with params {params}: {str(e)}")
                    continue

        # Find best parameters
        best_param_key = min(best_fold_scores.keys(), key=lambda k: np.mean(best_fold_scores[k]))
        self.best_params = dict(best_param_key)
        self.best_score = np.mean(best_fold_scores[best_param_key])

        if self.verbose >= 1:
            print(f"[RandomSearch] Completed {trial_count} trials. Best score: {self.best_score:.6f}")
            print(f"[RandomSearch] Best params: {self.best_params}")

        return self.best_params, self.get_results_df()


class BayesianTuner(HyperparameterTuner):
    """
    Bayesian optimization using Optuna framework.

    This tuner uses Bayesian optimization to intelligently sample parameter
    combinations, typically requiring fewer trials than grid or random search.

    Requires: pip install optuna

    Attributes:
        n_trials: Number of optimization trials
        sampler: Optuna sampler strategy
    """

    def __init__(self, *args, n_trials: int = 20, sampler: str = 'tpe', **kwargs):
        """
        Initialize BayesianTuner.

        Args:
            n_trials: Number of Bayesian optimization trials
            sampler: Optuna sampler type ('tpe', 'grid', 'random')

        Raises:
            ImportError: If Optuna is not installed
        """
        if not OPTUNA_AVAILABLE:
            raise ImportError("BayesianTuner requires optuna. Install with: pip install optuna")

        super().__init__(*args, **kwargs)
        self.n_trials = n_trials
        self.sampler_type = sampler

    def tune(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        model_class: type,
        scoring_fn: Callable,
        **kwargs
    ) -> Tuple[Dict[str, Any], pd.DataFrame]:
        """
        Execute Bayesian optimization with walk-forward validation.

        Args:
            X_train: Training features (n_samples, n_features)
            y_train: Training targets (n_samples,)
            model_class: Model class to instantiate
            scoring_fn: Function computing metrics
            **kwargs: Additional arguments for model_class

        Returns:
            Tuple of (best_params, results_df)
        """
        cv = self._setup_cross_validation(X_train)

        if self.verbose >= 1:
            print(f"[BayesianSearch] Starting Optuna optimization ({self.n_trials} trials, {self.n_splits} folds)")

        # Define objective function for Optuna
        def objective(trial):
            """Objective function for Optuna optimization."""
            # Create parameter suggestions based on search space
            params = self._suggest_params(trial)

            fold_scores = []

            for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X_train)):
                X_fold_train, X_fold_test = X_train[train_idx], X_train[test_idx]
                y_fold_train, y_fold_test = y_train[train_idx], y_train[test_idx]

                try:
                    model = model_class(**params, **kwargs)
                    model.fit(X_fold_train, y_fold_train)
                    metrics = scoring_fn(model, X_fold_test, y_fold_test)

                    primary_metric = metrics.get('mse', metrics.get(self.scoring_metrics[0]))
                    fold_scores.append(primary_metric)

                    result = TuneResult(params=params, metrics=metrics, fold=fold_idx)
                    self.results.append(result)

                except Exception as e:
                    if self.verbose >= 2:
                        print(f"Trial failed: {str(e)}")
                    return float('inf')

            return np.mean(fold_scores)

        # Create Optuna study
        sampler = self._get_sampler()
        study = optuna.create_study(sampler=sampler, direction='minimize')

        study.optimize(objective, n_trials=self.n_trials, show_progress_bar=self.verbose >= 1)

        # Extract best parameters
        self.best_params = study.best_params
        self.best_score = study.best_value

        if self.verbose >= 1:
            print(f"[BayesianSearch] Best score: {self.best_score:.6f}")
            print(f"[BayesianSearch] Best params: {self.best_params}")

        return self.best_params, self.get_results_df()

    def _suggest_params(self, trial) -> Dict[str, Any]:
        """
        Suggest parameters using Optuna trial object.

        Args:
            trial: Optuna trial object

        Returns:
            Dictionary of suggested parameters
        """
        params = {}

        for param_name, param_values in self.search_space.items():
            if isinstance(param_values[0], (int, np.integer)):
                if len(param_values) == 2:
                    params[param_name] = trial.suggest_int(param_name, param_values[0], param_values[1])
                else:
                    params[param_name] = trial.suggest_categorical(param_name, param_values)
            elif isinstance(param_values[0], (float, np.floating)):
                if len(param_values) == 2:
                    params[param_name] = trial.suggest_float(param_name, param_values[0], param_values[1])
                else:
                    params[param_name] = trial.suggest_categorical(param_name, param_values)
            else:
                params[param_name] = trial.suggest_categorical(param_name, param_values)

        return params

    def _get_sampler(self):
        """
        Get configured Optuna sampler.

        Returns:
            Configured sampler object
        """
        if self.sampler_type == 'tpe':
            return optuna.samplers.TPESampler(seed=self.random_state)
        elif self.sampler_type == 'grid':
            return optuna.samplers.GridSampler()
        elif self.sampler_type == 'random':
            return optuna.samplers.RandomSampler(seed=self.random_state)
        else:
            return optuna.samplers.TPESampler(seed=self.random_state)


class PortfolioTuner(HyperparameterTuner):
    """
    Specialized tuner for portfolio optimization parameters.

    This tuner focuses on parameters specific to portfolio construction:
    max_weight (position sizing constraints), risk_aversion (utility function),
    rebalance_freq (trading frequency), and lookback (covariance estimation window).
    """

    def __init__(self, *args, **kwargs):
        """Initialize PortfolioTuner with portfolio-specific defaults."""
        if 'search_space' not in kwargs or kwargs.get('search_space') is None:
            kwargs['search_space'] = self.get_default_search_space('Portfolio')
        super().__init__(*args, **kwargs)

    def tune(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        model_class: type,
        scoring_fn: Callable,
        **kwargs
    ) -> Tuple[Dict[str, Any], pd.DataFrame]:
        """
        Execute grid search for portfolio optimizer parameters.

        Args:
            X_train: Returns matrix (n_periods, n_assets)
            y_train: Unused for portfolio tuning
            model_class: Portfolio optimizer class
            scoring_fn: Function computing portfolio metrics (sharpe, return, etc.)
            **kwargs: Additional arguments for portfolio optimizer

        Returns:
            Tuple of (best_params, results_df)
        """
        param_names = list(self.search_space.keys())
        param_values = list(self.search_space.values())
        n_combinations = np.prod([len(v) for v in param_values])

        if self.verbose >= 1:
            print(f"[PortfolioTuner] Starting {n_combinations} parameter combinations")

        best_fold_scores = {}
        trial_count = 0

        # For portfolio tuning, use rolling window validation
        for combo_idx, param_combo in enumerate(product(*param_values)):
            params = dict(zip(param_names, param_combo))

            try:
                optimizer = model_class(**params, **kwargs)
                metrics = scoring_fn(optimizer, X_train)

                # Use Sharpe ratio as primary metric for portfolio
                primary_metric = metrics.get('sharpe_ratio', metrics.get('return', float('inf')))

                result = TuneResult(params=params, metrics=metrics, fold=0)
                self.results.append(result)

                param_key = tuple(sorted(params.items()))
                best_fold_scores[param_key] = primary_metric

                trial_count += 1

                if self.verbose >= 2 and (combo_idx + 1) % max(1, n_combinations // 10) == 0:
                    print(f"  Progress: {combo_idx + 1}/{n_combinations}")

            except Exception as e:
                if self.verbose >= 2:
                    print(f"Trial failed with params {params}: {str(e)}")
                continue

        # Find best parameters (maximize Sharpe ratio for portfolio)
        best_param_key = min(best_fold_scores.keys(), key=lambda k: -best_fold_scores[k])
        self.best_params = dict(best_param_key)
        self.best_score = -best_fold_scores[best_param_key]

        if self.verbose >= 1:
            print(f"[PortfolioTuner] Completed {trial_count} trials. Best Sharpe: {self.best_score:.6f}")
            print(f"[PortfolioTuner] Best params: {self.best_params}")

        return self.best_params, self.get_results_df()


# ============================================================================
# Example Usage and Testing
# ============================================================================

def _create_synthetic_data(n_samples: int = 1000, n_features: int = 20) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create synthetic time series data for demonstration.

    Args:
        n_samples: Number of time steps
        n_features: Number of features

    Returns:
        Tuple of (X, y) arrays
    """
    np.random.seed(42)
    X = np.random.randn(n_samples, n_features)
    # Add time series trend
    for i in range(n_features):
        X[:, i] += np.linspace(0, 2, n_samples)
    y = (X.sum(axis=1) + np.random.randn(n_samples) * 0.5) > 0
    return X.astype(np.float32), y.astype(np.float32)


def _dummy_model_class(**kwargs):
    """Minimal model class for demonstration."""
    class DummyModel:
        def __init__(self, **params):
            self.params = params

        def fit(self, X, y):
            return self

        def predict(self, X):
            return np.random.rand(len(X))

    return DummyModel(**kwargs)


def _dummy_scoring_fn(model, X, y) -> Dict[str, float]:
    """Minimal scoring function for demonstration."""
    preds = model.predict(X)
    mse = np.mean((preds - y[:len(preds)]) ** 2)

    return {
        'mse': mse,
        'ic': np.random.rand(),
        'directional_accuracy': np.random.rand()
    }


if __name__ == '__main__':
    """
    Demonstration of hyperparameter tuning module.
    """
    print("=" * 80)
    print("Hyperparameter Tuning Module - Demonstration")
    print("=" * 80)

    # Generate synthetic data
    print("\n[1] Creating synthetic data...")
    X_train, y_train = _create_synthetic_data(n_samples=500, n_features=15)
    print(f"    X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")

    # Get default search space
    print("\n[2] Default search spaces:")
    for model_type in ['RandomForest', 'XGBoost', 'LSTM', 'Portfolio']:
        search_space = HyperparameterTuner.get_default_search_space(model_type)
        n_combinations = np.prod([len(v) for v in search_space.values()])
        print(f"    {model_type}: {n_combinations} combinations")

    # Demonstrate GridSearchTuner
    print("\n[3] Running GridSearchTuner (RandomForest)...")
    search_space_rf = {
        'n_estimators': [100, 200],
        'max_depth': [5, 10],
        'min_samples_leaf': [10, 20]
    }
    grid_tuner = GridSearchTuner(
        model_type='RandomForest',
        search_space=search_space_rf,
        n_splits=3,
        verbose=1
    )
    best_params_grid, results_df_grid = grid_tuner.tune(
        X_train, y_train,
        _dummy_model_class,
        _dummy_scoring_fn
    )
    print(f"    Best params: {best_params_grid}")
    print(f"    Results shape: {results_df_grid.shape}")

    # Demonstrate RandomSearchTuner
    print("\n[4] Running RandomSearchTuner (XGBoost)...")
    search_space_xgb = {
        'n_estimators': [100, 300, 500],
        'max_depth': [3, 6, 9],
        'learning_rate': [0.01, 0.05, 0.1]
    }
    random_tuner = RandomSearchTuner(
        model_type='XGBoost',
        search_space=search_space_xgb,
        n_iter=10,
        n_splits=3,
        verbose=1
    )
    best_params_random, results_df_random = random_tuner.tune(
        X_train, y_train,
        _dummy_model_class,
        _dummy_scoring_fn
    )
    print(f"    Best params: {best_params_random}")
    print(f"    Results shape: {results_df_random.shape}")

    # Demonstrate BayesianTuner (if Optuna available)
    if OPTUNA_AVAILABLE:
        print("\n[5] Running BayesianTuner (LSTM)...")
        search_space_lstm = {
            'seq_length': [10, 20, 30],
            'hidden_size': [32, 64, 128],
            'dropout': [0.1, 0.2, 0.3]
        }
        bayes_tuner = BayesianTuner(
            model_type='LSTM',
            search_space=search_space_lstm,
            n_trials=8,
            n_splits=3,
            verbose=1
        )
        best_params_bayes, results_df_bayes = bayes_tuner.tune(
            X_train, y_train,
            _dummy_model_class,
            _dummy_scoring_fn
        )
        print(f"    Best params: {best_params_bayes}")
        print(f"    Results shape: {results_df_bayes.shape}")
    else:
        print("\n[5] Skipping BayesianTuner (Optuna not installed)")

    # Demonstrate result retrieval
    print("\n[6] Results retrieval:")
    print(f"    Best params (grid): {grid_tuner.get_best_params()}")
    results = grid_tuner.get_results_df()
    print(f"    Results columns: {list(results.columns)}")
    print(f"    Results head:\n{results.head()}")

    print("\n" + "=" * 80)
    print("Demonstration complete!")
    print("=" * 80)
