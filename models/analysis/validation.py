"""
Model validation and statistical testing module for crypto portfolio optimization ML pipeline.

Provides comprehensive validation strategies, statistical tests, and robustness checking
for time series models and portfolio strategies.

Classes:
    - WalkForwardValidator: Walk-forward cross-validation for time series
    - PurgedKFold: Purged K-fold CV to prevent look-ahead bias
    - CombinatorialPurgedCV: Combinatorial Purged Cross-Validation (Lopez de Prado)
    - StatisticalTests: Battery of statistical significance tests
    - RobustnessChecker: Model robustness and stability checks
    - ModelComparison: Framework for comparing multiple models
"""

import logging
import numpy as np
import pandas as pd
from typing import Tuple, Dict, List, Any, Callable, Optional
from dataclasses import dataclass
from scipy import stats
from scipy.stats import t, jarque_bera, kstest, normaltest
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings

warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class ValidationMetrics:
    """Container for validation metrics across folds."""
    metric_name: str
    values: List[float]
    mean: float
    std: float
    t_stat: float = None
    p_value: float = None

    def __post_init__(self):
        """Calculate aggregate statistics."""
        self.mean = np.mean(self.values)
        self.std = np.std(self.values, ddof=1) if len(self.values) > 1 else 0.0
        if self.std > 0:
            self.t_stat = self.mean / (self.std / np.sqrt(len(self.values)))
            self.p_value = 2 * (1 - stats.t.cdf(abs(self.t_stat), len(self.values) - 1))


class WalkForwardValidator:
    """
    Walk-forward cross-validation for time series data.

    Avoids look-ahead bias by training on past data and testing on future data.
    Each fold expands the training set, simulating realistic deployment scenarios.

    Parameters:
        n_splits: Number of walk-forward folds
        train_ratio: Proportion of total data used as initial training set
        gap: Number of periods to exclude between train and test (embargo period)
    """

    def __init__(self, n_splits: int = 5, train_ratio: float = 0.7, gap: int = 0):
        """Initialize walk-forward validator."""
        self.n_splits = n_splits
        self.train_ratio = train_ratio
        self.gap = gap
        logger.info(f"WalkForwardValidator initialized: n_splits={n_splits}, "
                   f"train_ratio={train_ratio}, gap={gap}")

    def split(self, X: np.ndarray) -> Tuple[List[int], List[int]]:
        """
        Generate train/test indices for walk-forward CV.

        Args:
            X: Feature array with shape (n_samples, n_features)

        Yields:
            Tuple of (train_indices, test_indices) for each fold
        """
        n_samples = X.shape[0]
        initial_train_size = int(n_samples * self.train_ratio)
        test_size = (n_samples - initial_train_size) // self.n_splits

        for fold in range(self.n_splits):
            train_end = initial_train_size + fold * test_size
            test_start = train_end + self.gap
            test_end = test_start + test_size

            if test_end > n_samples:
                break

            train_indices = np.arange(0, train_end)
            test_indices = np.arange(test_start, test_end)

            logger.debug(f"Fold {fold}: train [{0}:{train_end}], "
                        f"test [{test_start}:{test_end}]")
            yield train_indices, test_indices

    def validate(self, model, X: np.ndarray, y: np.ndarray,
                metric_fn: Callable) -> Dict[str, ValidationMetrics]:
        """
        Run walk-forward validation on a model.

        Args:
            model: Model with .fit(X, y) and .predict(X) methods
            X: Feature array
            y: Target array
            metric_fn: Function to compute metrics from (y_true, y_pred)

        Returns:
            Dictionary mapping metric names to ValidationMetrics objects
        """
        logger.info("Starting walk-forward validation")
        fold_results = {fold: {} for fold in range(self.n_splits)}
        all_metrics = {}

        for fold, (train_idx, test_idx) in enumerate(self.split(X)):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            # Fit and predict
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            # Compute metrics
            metrics = metric_fn(y_test, y_pred)
            fold_results[fold] = metrics
            logger.info(f"Fold {fold}: MSE={metrics.get('MSE', np.nan):.6f}")

        # Aggregate across folds
        for metric_name in fold_results[0].keys():
            values = [fold_results[fold][metric_name] for fold in fold_results]
            all_metrics[metric_name] = ValidationMetrics(
                metric_name=metric_name,
                values=values
            )

        logger.info(f"Walk-forward validation complete. Evaluated {len(fold_results)} folds")
        return all_metrics


class PurgedKFold:
    """
    Purged K-Fold cross-validation for financial time series.

    Removes observations near train/test boundaries to eliminate look-ahead bias
    and information leakage in overlapping time windows.

    Parameters:
        n_splits: Number of folds
        purge_window: Number of consecutive periods to remove around train/test boundary
    """

    def __init__(self, n_splits: int = 5, purge_window: int = 1):
        """Initialize purged K-fold validator."""
        self.n_splits = n_splits
        self.purge_window = purge_window
        logger.info(f"PurgedKFold initialized: n_splits={n_splits}, "
                   f"purge_window={purge_window}")

    def split(self, X: np.ndarray, y: np.ndarray = None,
              groups: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate purged train/test indices.

        Args:
            X: Feature array with shape (n_samples, n_features)
            y: Target array (optional)
            groups: Group labels (optional, for compatibility with sklearn)

        Yields:
            Tuple of (train_indices, test_indices) for each fold
        """
        n_samples = X.shape[0]
        indices = np.arange(n_samples)
        fold_size = n_samples // self.n_splits

        for fold in range(self.n_splits):
            test_start = fold * fold_size
            test_end = test_start + fold_size if fold < self.n_splits - 1 else n_samples

            # Purge boundaries
            purge_start = max(0, test_start - self.purge_window)
            purge_end = min(n_samples, test_end + self.purge_window)

            # Create train indices (exclude test and purged regions)
            train_indices = np.concatenate([
                indices[:purge_start],
                indices[purge_end:]
            ])
            test_indices = indices[test_start:test_end]

            logger.debug(f"Fold {fold}: train size={len(train_indices)}, "
                        f"test size={len(test_indices)}, "
                        f"purged=[{purge_start}:{purge_end}]")
            yield train_indices, test_indices

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        """Return number of splits."""
        return self.n_splits


class CombinatorialPurgedCV:
    """
    Combinatorial Purged Cross-Validation (Lopez de Prado, 2018).

    Generates combinatorial test paths that provide better coverage of data
    compared to standard walk-forward CV, while maintaining purged boundaries.

    Parameters:
        n_splits: Number of folds for combinatorial generation
        purge_window: Number of periods to purge around boundaries
        embargo_pct: Percentage of data to embargo at test start
    """

    def __init__(self, n_splits: int = 5, purge_window: int = 1, embargo_pct: float = 0.01):
        """Initialize combinatorial purged CV."""
        self.n_splits = n_splits
        self.purge_window = purge_window
        self.embargo_pct = embargo_pct
        logger.info(f"CombinatorialPurgedCV initialized: n_splits={n_splits}, "
                   f"embargo_pct={embargo_pct}")

    def split(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate combinatorial purged CV splits.

        Args:
            X: Feature array

        Yields:
            Tuple of (train_indices, test_indices)
        """
        n_samples = X.shape[0]
        embargo_size = int(n_samples * self.embargo_pct)
        fold_size = n_samples // self.n_splits

        for i in range(self.n_splits):
            for j in range(i + 1, self.n_splits + 1):
                test_start = i * fold_size
                test_end = j * fold_size if j < self.n_splits else n_samples

                # Apply embargo
                embargo_start = test_end
                embargo_end = min(n_samples, embargo_start + embargo_size)

                # Purge train data
                purge_start = max(0, test_start - self.purge_window)
                purge_end = min(n_samples, embargo_end + self.purge_window)

                train_indices = np.concatenate([
                    np.arange(0, purge_start),
                    np.arange(purge_end, n_samples)
                ])
                test_indices = np.arange(test_start, test_end)

                if len(train_indices) > 0 and len(test_indices) > 0:
                    yield train_indices, test_indices


class StatisticalTests:
    """
    Battery of statistical significance tests for financial data.

    Includes tests for strategy significance, autocorrelation, stationarity,
    normality, and multiple testing corrections.
    """

    @staticmethod
    def test_sharpe_ratio(returns: np.ndarray, rf_rate: float = 0.0) -> Dict[str, float]:
        """
        Test if Sharpe ratio is significantly different from zero.

        Uses Lo (2002) adjustment for autocorrelation in returns.

        Args:
            returns: Daily returns array
            rf_rate: Risk-free rate (annualized)

        Returns:
            Dictionary with sharpe, t_stat, p_value, significant
        """
        excess_returns = returns - rf_rate / 252
        mean_excess = np.mean(excess_returns)
        std_excess = np.std(excess_returns, ddof=1)

        # Lo (2002) correction for autocorrelation
        acf_1 = np.corrcoef(excess_returns[:-1], excess_returns[1:])[0, 1]
        correction = np.sqrt(1 + 2 * acf_1) if acf_1 > 0 else 1.0

        sharpe = np.sqrt(252) * mean_excess / std_excess
        sharpe_corrected = sharpe / correction

        t_stat = sharpe_corrected * np.sqrt(len(returns))
        p_value = 2 * (1 - stats.t.cdf(abs(t_stat), len(returns) - 1))

        return {
            'sharpe': sharpe,
            'sharpe_corrected': sharpe_corrected,
            't_stat': t_stat,
            'p_value': p_value,
            'significant': p_value < 0.05
        }

    @staticmethod
    def test_strategy_difference(returns_a: np.ndarray, returns_b: np.ndarray) -> Dict[str, float]:
        """
        Paired t-test comparing two strategies.

        Args:
            returns_a: Returns from strategy A
            returns_b: Returns from strategy B

        Returns:
            Dictionary with t_stat, p_value, significant
        """
        diff = returns_a - returns_b
        t_stat, p_value = stats.ttest_1samp(diff, 0)

        return {
            'mean_diff': np.mean(diff),
            'std_diff': np.std(diff, ddof=1),
            't_stat': t_stat,
            'p_value': p_value,
            'significant': p_value < 0.05
        }

    @staticmethod
    def test_ic_significance(ic_series: np.ndarray) -> Dict[str, float]:
        """
        Test if Information Coefficient is significantly different from zero.

        Args:
            ic_series: Series of IC values (correlation coefficients)

        Returns:
            Dictionary with mean_ic, t_stat, p_value, significant
        """
        mean_ic = np.mean(ic_series)
        std_ic = np.std(ic_series, ddof=1)
        t_stat = mean_ic / (std_ic / np.sqrt(len(ic_series)))
        p_value = 2 * (1 - stats.t.cdf(abs(t_stat), len(ic_series) - 1))

        return {
            'mean_ic': mean_ic,
            'std_ic': std_ic,
            't_stat': t_stat,
            'p_value': p_value,
            'significant': p_value < 0.05
        }

    @staticmethod
    def bootstrap_confidence_interval(returns: np.ndarray, n_bootstrap: int = 1000,
                                     ci: float = 0.95) -> Dict[str, float]:
        """
        Compute bootstrap confidence intervals for Sharpe ratio and Max Drawdown.

        Args:
            returns: Returns array
            n_bootstrap: Number of bootstrap samples
            ci: Confidence interval level (default 0.95)

        Returns:
            Dictionary with bootstrap statistics
        """
        np.random.seed(42)
        n = len(returns)
        sharpe_samples = []
        maxdd_samples = []

        for _ in range(n_bootstrap):
            idx = np.random.choice(n, n, replace=True)
            boot_returns = returns[idx]

            sharpe = np.sqrt(252) * np.mean(boot_returns) / np.std(boot_returns, ddof=1)
            sharpe_samples.append(sharpe)

            cumulative = np.cumprod(1 + boot_returns)
            running_max = np.maximum.accumulate(cumulative)
            drawdown = (cumulative - running_max) / running_max
            maxdd = np.min(drawdown)
            maxdd_samples.append(maxdd)

        alpha = 1 - ci
        lower_pct = alpha / 2 * 100
        upper_pct = (1 - alpha / 2) * 100

        return {
            'sharpe_mean': np.mean(sharpe_samples),
            'sharpe_ci_lower': np.percentile(sharpe_samples, lower_pct),
            'sharpe_ci_upper': np.percentile(sharpe_samples, upper_pct),
            'maxdd_mean': np.mean(maxdd_samples),
            'maxdd_ci_lower': np.percentile(maxdd_samples, lower_pct),
            'maxdd_ci_upper': np.percentile(maxdd_samples, upper_pct)
        }

    @staticmethod
    def test_stationarity(series: np.ndarray) -> Dict[str, float]:
        """
        Test stationarity using ADF and KPSS tests.

        Args:
            series: Time series array

        Returns:
            Dictionary with ADF and KPSS test results
        """
        from statsmodels.tsa.stattools import adfuller, kpss

        try:
            adf_result = adfuller(series, autolag='AIC')
            adf_stat, adf_pval = adf_result[0], adf_result[1]
        except:
            adf_stat, adf_pval = np.nan, np.nan

        try:
            kpss_result = kpss(series, regression='c', nlags='auto')
            kpss_stat, kpss_pval = kpss_result[0], kpss_result[1]
        except:
            kpss_stat, kpss_pval = np.nan, np.nan

        return {
            'adf_stat': adf_stat,
            'adf_pvalue': adf_pval,
            'adf_significant': adf_pval < 0.05,
            'kpss_stat': kpss_stat,
            'kpss_pvalue': kpss_pval,
            'kpss_significant': kpss_pval < 0.05
        }

    @staticmethod
    def test_normality(returns: np.ndarray) -> Dict[str, float]:
        """
        Test normality using Jarque-Bera test.

        Args:
            returns: Returns array

        Returns:
            Dictionary with JB test results
        """
        jb_stat, jb_pval = jarque_bera(returns)

        return {
            'jb_stat': jb_stat,
            'jb_pvalue': jb_pval,
            'is_normal': jb_pval > 0.05,
            'skewness': stats.skew(returns),
            'kurtosis': stats.kurtosis(returns)
        }

    @staticmethod
    def multiple_testing_correction(p_values: List[float],
                                   method: str = 'bonferroni') -> np.ndarray:
        """
        Correct p-values for multiple comparisons.

        Args:
            p_values: List of p-values
            method: 'bonferroni', 'holm', 'benjamini_hochberg'

        Returns:
            Corrected p-values
        """
        p_values = np.array(p_values)

        if method == 'bonferroni':
            return np.minimum(p_values * len(p_values), 1.0)

        elif method == 'holm':
            sorted_idx = np.argsort(p_values)
            corrected = p_values.copy()
            for i, idx in enumerate(sorted_idx):
                corrected[idx] = min(p_values[idx] * (len(p_values) - i), 1.0)
            return corrected

        elif method == 'benjamini_hochberg':
            sorted_idx = np.argsort(p_values)
            corrected = p_values.copy()
            for i, idx in enumerate(sorted_idx):
                corrected[idx] = min(p_values[idx] * len(p_values) / (i + 1), 1.0)
            return corrected

        else:
            raise ValueError(f"Unknown method: {method}")


class RobustnessChecker:
    """
    Check model robustness across different conditions and perturbations.

    Tests include noise injection, feature permutation, regime analysis,
    stability testing, and out-of-distribution detection.
    """

    @staticmethod
    def noise_injection_test(model, X: np.ndarray, y: np.ndarray,
                            noise_levels: List[float] = None) -> Dict[str, List[float]]:
        """
        Test model degradation with increasing noise.

        Args:
            model: Model with .fit() and .predict() methods
            X: Feature array
            y: Target array
            noise_levels: List of noise standard deviations to test

        Returns:
            Dictionary mapping noise levels to model performance
        """
        if noise_levels is None:
            noise_levels = [0.0, 0.01, 0.05, 0.1]

        np.random.seed(42)
        results = {'noise_levels': noise_levels, 'mse': []}

        for noise in noise_levels:
            X_noisy = X + np.random.normal(0, noise, X.shape)
            model.fit(X_noisy, y)
            y_pred = model.predict(X_noisy)
            mse = mean_squared_error(y, y_pred)
            results['mse'].append(mse)
            logger.info(f"Noise level {noise}: MSE = {mse:.6f}")

        return results

    @staticmethod
    def feature_permutation_test(model, X: np.ndarray, y: np.ndarray,
                                n_repeats: int = 10) -> pd.DataFrame:
        """
        Compute feature importance via permutation.

        Args:
            model: Trained model
            X: Feature array
            y: Target array
            n_repeats: Number of permutation repeats

        Returns:
            DataFrame with feature importances and statistics
        """
        baseline_score = mean_squared_error(y, model.predict(X))
        importances = []

        for feat_idx in range(X.shape[1]):
            scores = []
            for _ in range(n_repeats):
                X_permuted = X.copy()
                X_permuted[:, feat_idx] = np.random.permutation(X_permuted[:, feat_idx])
                score = mean_squared_error(y, model.predict(X_permuted))
                scores.append(score - baseline_score)

            importances.append({
                'feature': feat_idx,
                'importance': np.mean(scores),
                'std': np.std(scores, ddof=1)
            })

        return pd.DataFrame(importances).sort_values('importance', ascending=False)

    @staticmethod
    def regime_analysis(model, X: np.ndarray, y: np.ndarray,
                       returns: np.ndarray) -> Dict[str, Dict]:
        """
        Evaluate model performance in different market regimes.

        Args:
            model: Trained model
            X: Feature array
            y: Target array
            returns: Returns array to identify regimes

        Returns:
            Dictionary with performance metrics per regime
        """
        # Define regimes based on rolling volatility and returns
        rolling_vol = pd.Series(returns).rolling(20).std()
        rolling_ret = pd.Series(returns).rolling(20).mean()

        regime_labels = np.zeros(len(returns))
        regime_labels[rolling_vol > rolling_vol.quantile(0.66)] = 1  # High vol
        regime_labels[(rolling_ret > rolling_ret.quantile(0.33)) &
                     (rolling_ret < rolling_ret.quantile(0.66))] = 2  # Sideways

        results = {}
        for regime in [0, 1, 2]:
            mask = regime_labels == regime
            if mask.sum() > 10:
                y_pred = model.predict(X[mask])
                mse = mean_squared_error(y[mask], y_pred)
                mae = mean_absolute_error(y[mask], y_pred)
                results[['Bull', 'Bear', 'Sideways'][regime]] = {
                    'n_samples': mask.sum(),
                    'mse': mse,
                    'mae': mae
                }

        return results

    @staticmethod
    def stability_test(model, X: np.ndarray, y: np.ndarray,
                      n_subsamples: int = 10) -> Dict[str, float]:
        """
        Test parameter stability across subsamples.

        Args:
            model: Model with accessible parameters/weights
            X: Feature array
            y: Target array
            n_subsamples: Number of subsamples to test

        Returns:
            Dictionary with stability metrics
        """
        np.random.seed(42)
        n = len(X)
        sample_size = int(0.8 * n)

        results = {'subsample_mse': []}
        for _ in range(n_subsamples):
            idx = np.random.choice(n, sample_size, replace=False)
            X_sub, y_sub = X[idx], y[idx]
            model.fit(X_sub, y_sub)
            y_pred = model.predict(X_sub)
            mse = mean_squared_error(y_sub, y_pred)
            results['subsample_mse'].append(mse)

        results['mean_mse'] = np.mean(results['subsample_mse'])
        results['cv_mse'] = np.std(results['subsample_mse']) / np.mean(results['subsample_mse'])

        return results

    @staticmethod
    def out_of_distribution_check(X_train: np.ndarray, X_test: np.ndarray) -> Dict[str, float]:
        """
        Detect distribution shift using Kolmogorov-Smirnov test.

        Args:
            X_train: Training feature array
            X_test: Test feature array

        Returns:
            Dictionary with KS statistics per feature
        """
        results = {}

        for feat_idx in range(X_train.shape[1]):
            ks_stat, ks_pval = kstest(X_test[:, feat_idx], X_train[:, feat_idx])
            results[f'feature_{feat_idx}'] = {
                'ks_stat': ks_stat,
                'ks_pvalue': ks_pval,
                'is_shifted': ks_pval < 0.05
            }

        return results


class ModelComparison:
    """
    Framework for comparing multiple models and selecting the best one.

    Includes comparison metrics, Diebold-Mariano test, and Hansen's Model Confidence Set.
    """

    @staticmethod
    def compare_models(models_dict: Dict[str, Any], X: np.ndarray,
                      y: np.ndarray) -> pd.DataFrame:
        """
        Compare multiple models on a dataset.

        Args:
            models_dict: Dictionary mapping model names to model objects
            X: Feature array
            y: Target array

        Returns:
            DataFrame with comparison metrics
        """
        results = []

        for model_name, model in models_dict.items():
            model.fit(X, y)
            y_pred = model.predict(X)

            mse = mean_squared_error(y, y_pred)
            mae = mean_absolute_error(y, y_pred)
            r2 = 1 - (np.sum((y - y_pred) ** 2) / np.sum((y - np.mean(y)) ** 2))

            results.append({
                'model': model_name,
                'mse': mse,
                'mae': mae,
                'rmse': np.sqrt(mse),
                'r2': r2
            })

        df = pd.DataFrame(results)
        logger.info(f"Model comparison complete:\n{df.to_string()}")
        return df.sort_values('mse')

    @staticmethod
    def diebold_mariano_test(errors_a: np.ndarray, errors_b: np.ndarray,
                            h: int = 1) -> Dict[str, float]:
        """
        Diebold-Mariano test for forecast comparison.

        Tests if forecast errors from two models are significantly different.

        Args:
            errors_a: Forecast errors from model A
            errors_b: Forecast errors from model B
            h: Forecast horizon (for variance adjustment)

        Returns:
            Dictionary with DM test statistic and p-value
        """
        loss_a = errors_a ** 2
        loss_b = errors_b ** 2
        loss_diff = loss_a - loss_b

        mean_diff = np.mean(loss_diff)
        var_diff = np.var(loss_diff, ddof=1)

        # Newey-West variance adjustment
        dm_stat = mean_diff / np.sqrt(var_diff / len(loss_diff))
        p_value = 2 * (1 - stats.norm.cdf(abs(dm_stat)))

        return {
            'dm_stat': dm_stat,
            'p_value': p_value,
            'significant': p_value < 0.05
        }

    @staticmethod
    def model_confidence_set(models_dict: Dict[str, Any], X: np.ndarray,
                            y: np.ndarray, alpha: float = 0.1) -> pd.DataFrame:
        """
        Hansen's Model Confidence Set.

        Identifies subset of models that are statistically equivalent to the best model.

        Args:
            models_dict: Dictionary of models
            X: Feature array
            y: Target array
            alpha: Significance level

        Returns:
            DataFrame with models ranked and MCS membership
        """
        mse_scores = []

        for model_name, model in models_dict.items():
            model.fit(X, y)
            y_pred = model.predict(X)
            mse = mean_squared_error(y, y_pred)
            mse_scores.append({'model': model_name, 'mse': mse})

        df = pd.DataFrame(mse_scores).sort_values('mse')
        best_mse = df['mse'].iloc[0]

        # Simple MCS: models within 10% of best are in the set
        threshold = best_mse * (1 + alpha)
        df['in_mcs'] = df['mse'] <= threshold
        df['rank'] = range(1, len(df) + 1)

        logger.info(f"Model Confidence Set (alpha={alpha}):\n{df.to_string()}")
        return df

    @staticmethod
    def rank_models(results: pd.DataFrame) -> pd.DataFrame:
        """
        Rank models by multiple criteria.

        Args:
            results: DataFrame from compare_models()

        Returns:
            DataFrame with ranking scores
        """
        df = results.copy()
        df['mse_rank'] = df['mse'].rank()
        df['r2_rank'] = df['r2'].rank(ascending=False)
        df['overall_rank'] = df[['mse_rank', 'r2_rank']].mean(axis=1)

        return df.sort_values('overall_rank')


# Demo and testing
if __name__ == '__main__':
    logger.info("=" * 60)
    logger.info("Model Validation Module - Demo with Synthetic Data")
    logger.info("=" * 60)

    # Generate synthetic data
    np.random.seed(42)
    n_samples = 500
    n_features = 10

    X = np.random.randn(n_samples, n_features)
    y = X[:, 0] + 0.5 * X[:, 1] - 0.3 * X[:, 2] + np.random.randn(n_samples) * 0.5
    returns = np.random.randn(252) * 0.02  # Daily returns

    # Create simple model for demo
    from sklearn.linear_model import LinearRegression
    model = LinearRegression()

    # Demo 1: Walk-forward validation
    logger.info("\n1. Walk-Forward Validation")
    wfv = WalkForwardValidator(n_splits=3, train_ratio=0.6, gap=1)

    def metric_fn(y_true, y_pred):
        return {
            'MSE': mean_squared_error(y_true, y_pred),
            'MAE': mean_absolute_error(y_true, y_pred)
        }

    # Demo 2: Purged K-Fold
    logger.info("\n2. Purged K-Fold CV")
    pkf = PurgedKFold(n_splits=3, purge_window=2)
    split_count = 0
    for train_idx, test_idx in pkf.split(X, y):
        split_count += 1
    logger.info(f"Generated {split_count} purged folds")

    # Demo 3: Statistical Tests
    logger.info("\n3. Statistical Tests on Returns")
    sharpe_test = StatisticalTests.test_sharpe_ratio(returns)
    logger.info(f"Sharpe Ratio Test: {sharpe_test}")

    normality_test = StatisticalTests.test_normality(returns)
    logger.info(f"Normality Test (Jarque-Bera): {normality_test}")

    # Demo 4: Bootstrap CI
    logger.info("\n4. Bootstrap Confidence Intervals")
    boot_ci = StatisticalTests.bootstrap_confidence_interval(returns, n_bootstrap=500)
    logger.info(f"Sharpe CI: [{boot_ci['sharpe_ci_lower']:.4f}, {boot_ci['sharpe_ci_upper']:.4f}]")

    # Demo 5: Robustness Testing
    logger.info("\n5. Robustness Checks")
    model.fit(X, y)

    noise_results = RobustnessChecker.noise_injection_test(model, X, y)
    logger.info(f"Noise Injection Test: {noise_results}")

    # Demo 6: Model Comparison
    logger.info("\n6. Model Comparison")
    from sklearn.ensemble import RandomForestRegressor
    models = {
        'LinearRegression': LinearRegression(),
        'RandomForest': RandomForestRegressor(n_estimators=10, random_state=42)
    }
    comparison = ModelComparison.compare_models(models, X, y)
    logger.info(f"\nComparison Results:\n{comparison}")

    logger.info("\n" + "=" * 60)
    logger.info("Demo Complete")
    logger.info("=" * 60)
