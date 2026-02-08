"""
Data Quality and Preprocessing Module (FINA4380)

PhD-level financial data quality and preprocessing pipeline. Financial data quality is critical
to robust modeling — "garbage in, garbage out" is not just a cliche, it's a fundamental truth
in quantitative finance. This module provides comprehensive validation, outlier detection,
covariance matrix regularization, and returns processing.

Key components:
1. DataQualityChecker: Comprehensive validation across OHLCV, timestamps, stationarity
2. OutlierHandler: Multiple outlier detection and handling strategies
3. CovarianceProcessor: Ensures covariance matrices are positive semi-definite (PSD)
4. ReturnProcessor: Proper return computation and preprocessing
5. DataPipeline: Full end-to-end preprocessing pipeline

Issues addressed: #37, #87, #88 (covariance matrix conditioning)

Author: Financial Data Science
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.ensemble import IsolationForest
from typing import Dict, Tuple, List, Optional, Union
import warnings

warnings.filterwarnings('ignore')

# Optional statsmodels for advanced stationarity testing
try:
    from statsmodels.tsa.stattools import adfuller, kpss
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False


class DataQualityChecker:
    """
    Comprehensive data validation for OHLCV financial data.

    Financial data integrity requires multi-dimensional validation:
    - OHLCV relationships must be internally consistent
    - Timestamps must be monotonic and gap-free (or gaps documented)
    - Missing data patterns indicate data source issues
    - Outliers often signal data errors or true market anomalies
    - Stationarity assumptions underpin many quantitative strategies
    """

    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self.report = {}

    def check_ohlcv(self, df: pd.DataFrame) -> Tuple[bool, Dict]:
        """
        Validate OHLCV relationships.

        Financial logic:
        - High >= Low (always, by definition)
        - Close must be in [Low, High] (if not, likely data error)
        - Open > 0 (prices cannot be negative)
        - Volume >= 0 (volume is non-negative by definition)
        - No negative prices anywhere

        Args:
            df: DataFrame with columns [Open, High, Low, Close, Volume]

        Returns:
            (pass: bool, details: dict)
        """
        issues = {}

        # Check High >= Low
        if 'High' in df.columns and 'Low' in df.columns:
            bad_high_low = (df['High'] < df['Low']).sum()
            if bad_high_low > 0:
                issues['high_low_violation'] = {
                    'count': int(bad_high_low),
                    'pct': float(100 * bad_high_low / len(df))
                }

        # Check Close in [Low, High]
        if all(col in df.columns for col in ['Close', 'Low', 'High']):
            bad_close = ((df['Close'] < df['Low']) | (df['Close'] > df['High'])).sum()
            if bad_close > 0:
                issues['close_bounds_violation'] = {
                    'count': int(bad_close),
                    'pct': float(100 * bad_close / len(df))
                }

        # Check positive prices
        for col in ['Open', 'High', 'Low', 'Close']:
            if col in df.columns:
                neg = (df[col] <= 0).sum()
                if neg > 0:
                    issues[f'{col}_negative'] = {
                        'count': int(neg),
                        'pct': float(100 * neg / len(df))
                    }

        # Check non-negative volume
        if 'Volume' in df.columns:
            neg_vol = (df['Volume'] < 0).sum()
            if neg_vol > 0:
                issues['negative_volume'] = {
                    'count': int(neg_vol),
                    'pct': float(100 * neg_vol / len(df))
                }

            # Check for zero volume (may indicate missing data)
            zero_vol = (df['Volume'] == 0).sum()
            if zero_vol > 0:
                issues['zero_volume'] = {
                    'count': int(zero_vol),
                    'pct': float(100 * zero_vol / len(df))
                }

        passed = len(issues) == 0
        if self.verbose and not passed:
            print(f"OHLCV Check FAILED: {issues}")

        return passed, {'issues': issues, 'passed': passed}

    def check_timestamps(self, df: pd.DataFrame) -> Tuple[bool, Dict]:
        """
        Validate timestamp consistency and detect gaps.

        Financial significance:
        - Non-monotonic timestamps cause ordering issues in returns/technical analysis
        - Duplicate timestamps are impossible in real markets
        - Gaps indicate missing trading periods (holidays, halts, data collection issues)

        Args:
            df: DataFrame with DatetimeIndex

        Returns:
            (pass: bool, details: dict)
        """
        if not isinstance(df.index, pd.DatetimeIndex):
            return False, {'error': 'Index is not DatetimeIndex'}

        issues = {}

        # Check monotonic increasing
        if not df.index.is_monotonic_increasing:
            issues['not_monotonic'] = True

        # Check duplicates
        if df.index.duplicated().any():
            n_dups = df.index.duplicated().sum()
            issues['duplicate_timestamps'] = {
                'count': int(n_dups),
                'indices': df.index[df.index.duplicated()].tolist()[:10]
            }

        # Detect gaps
        if len(df) > 1:
            deltas = df.index.to_series().diff()[1:]
            most_common_delta = deltas.mode()[0] if len(deltas.mode()) > 0 else deltas.median()
            gaps = deltas[deltas > 1.5 * most_common_delta]

            if len(gaps) > 0:
                issues['gaps_detected'] = {
                    'count': int(len(gaps)),
                    'expected_frequency': str(most_common_delta),
                    'largest_gap': str(gaps.max()),
                    'sample_gap_dates': gaps.index[:5].tolist()
                }

        passed = len(issues) == 0
        if self.verbose and not passed:
            print(f"Timestamp Check FAILED: {issues}")

        return passed, {'issues': issues, 'passed': passed}

    def check_missing(self, df: pd.DataFrame, threshold: float = 0.5) -> Tuple[bool, Dict]:
        """
        Report missing data per column and flag columns above threshold.

        Financial context: Missing data is problematic because:
        - Introduces bias if data is MCAR (Missing Completely At Random)
        - Severe missingness (>50%) suggests data source issues
        - Different columns may have different missingness patterns

        Args:
            df: DataFrame to check
            threshold: Flag columns with missingness > threshold

        Returns:
            (pass: bool, details: dict)
        """
        missing_pct = 100 * df.isnull().sum() / len(df)

        flagged = missing_pct[missing_pct > threshold * 100]
        issues = {}

        if len(flagged) > 0:
            issues['columns_above_threshold'] = flagged.to_dict()

        passed = len(flagged) == 0
        if self.verbose and not passed:
            print(f"Missing Data Check: {flagged.to_dict()}")

        return passed, {
            'missing_pct': missing_pct.to_dict(),
            'flagged': flagged.to_dict(),
            'passed': passed
        }

    def check_outliers(self, df: pd.DataFrame, method: str = 'zscore',
                      threshold: float = 5.0) -> Tuple[bool, Dict]:
        """
        Detect outliers using multiple methods.

        Methods:
        - zscore: Points > threshold standard deviations from mean
        - iqr: Tukey's fences: Q1 - 1.5*IQR, Q3 + 1.5*IQR
        - isolation_forest: Multivariate anomaly detection

        Financial rationale: Outliers can be:
        - Data errors (should be removed/fixed)
        - True market anomalies (e.g., flash crashes)
        - Need careful investigation before removal

        Args:
            df: DataFrame with numeric columns
            method: 'zscore', 'iqr', 'isolation_forest'
            threshold: z-score threshold (std devs) or other metric

        Returns:
            (pass: bool, details: dict)
        """
        numeric_df = df.select_dtypes(include=[np.number])
        issues = {}

        if method == 'zscore':
            z_scores = np.abs(stats.zscore(numeric_df.fillna(numeric_df.mean())))
            outlier_mask = (z_scores > threshold).any(axis=1)
            outlier_count = outlier_mask.sum()

            if outlier_count > 0:
                issues['zscore_outliers'] = {
                    'count': int(outlier_count),
                    'pct': float(100 * outlier_count / len(df))
                }

        elif method == 'iqr':
            outlier_mask = pd.DataFrame(False, index=df.index, columns=numeric_df.columns)
            for col in numeric_df.columns:
                Q1 = numeric_df[col].quantile(0.25)
                Q3 = numeric_df[col].quantile(0.75)
                IQR = Q3 - Q1
                outlier_mask[col] = ((numeric_df[col] < Q1 - 1.5*IQR) |
                                    (numeric_df[col] > Q3 + 1.5*IQR))

            outlier_count = outlier_mask.any(axis=1).sum()
            if outlier_count > 0:
                issues['iqr_outliers'] = {
                    'count': int(outlier_count),
                    'pct': float(100 * outlier_count / len(df))
                }

        elif method == 'isolation_forest':
            iso_forest = IsolationForest(contamination=0.05, random_state=42)
            predictions = iso_forest.fit_predict(numeric_df.fillna(numeric_df.mean()))
            outlier_mask = predictions == -1
            outlier_count = outlier_mask.sum()

            if outlier_count > 0:
                issues['isolation_forest_outliers'] = {
                    'count': int(outlier_count),
                    'pct': float(100 * outlier_count / len(df))
                }

        passed = len(issues) == 0
        if self.verbose and not passed:
            print(f"Outlier Check ({method}): {issues}")

        return passed, {'issues': issues, 'passed': passed}

    def check_stationarity(self, series: pd.Series, alpha: float = 0.05) -> Tuple[bool, Dict]:
        """
        Test stationarity using ADF and KPSS tests.

        Financial importance: Many quantitative models (mean reversion, pairs trading)
        assume stationarity. Non-stationary data leads to spurious regressions.

        ADF test: H0 = unit root (non-stationary)
        KPSS test: H0 = stationarity

        Interpretation:
        - Both reject/fail to reject H0: Clear (stationary/non-stationary)
        - Mixed results: Inconclusive (likely I(1) with drift)

        Args:
            series: Time series to test
            alpha: Significance level

        Returns:
            (pass: bool, details: dict)
        """
        if not HAS_STATSMODELS:
            return True, {'warning': 'statsmodels not installed, skipping stationarity test'}

        series_clean = series.dropna()

        try:
            # ADF test
            adf_result = adfuller(series_clean, autolag='AIC')
            adf_stat, adf_pval = adf_result[0], adf_result[1]
            adf_reject = adf_pval < alpha

            # KPSS test
            kpss_result = kpss(series_clean, regression='c', nlags='auto')
            kpss_stat, kpss_pval = kpss_result[0], kpss_result[1]
            kpss_reject = kpss_pval < alpha

            # Interpretation
            if adf_reject and kpss_reject:
                conclusion = 'INCONCLUSIVE'
                is_stationary = None
            elif not adf_reject and kpss_reject:
                conclusion = 'STATIONARY'
                is_stationary = True
            elif adf_reject and not kpss_reject:
                conclusion = 'NON-STATIONARY'
                is_stationary = False
            else:
                conclusion = 'INCONCLUSIVE (likely I(1) trend)'
                is_stationary = None

            return is_stationary != False, {
                'adf_stat': float(adf_stat),
                'adf_pval': float(adf_pval),
                'adf_reject_h0': bool(adf_reject),
                'kpss_stat': float(kpss_stat),
                'kpss_pval': float(kpss_pval),
                'kpss_reject_h0': bool(kpss_reject),
                'conclusion': conclusion,
                'is_stationary': is_stationary
            }

        except Exception as e:
            return False, {'error': str(e)}

    def full_report(self, df: pd.DataFrame) -> Dict:
        """
        Run all checks and return comprehensive report.

        Returns:
            Dictionary with all check results
        """
        self.report = {
            'ohlcv': self.check_ohlcv(df)[1],
            'timestamps': self.check_timestamps(df)[1],
            'missing': self.check_missing(df)[1],
            'outliers_zscore': self.check_outliers(df, method='zscore')[1],
            'outliers_iqr': self.check_outliers(df, method='iqr')[1],
        }

        # Add stationarity check for Close price if available
        if 'Close' in df.columns:
            self.report['close_stationarity'] = self.check_stationarity(df['Close'])[1]

        # Add stationarity check for returns if available
        if 'Close' in df.columns:
            returns = np.log(df['Close'] / df['Close'].shift(1)).dropna()
            self.report['returns_stationarity'] = self.check_stationarity(
                pd.Series(returns, index=df.index[1:])
            )[1]

        return self.report


class OutlierHandler:
    """
    Multiple strategies for outlier detection and handling.

    Key principle: Don't blindly remove outliers. Understand them first.
    - Are they data errors? Fix the source.
    - Are they market anomalies? Maybe keep them.
    - Are they plausible but extreme? Consider robust methods instead of removal.

    This class provides multiple options for handling different scenarios.
    """

    @staticmethod
    def winsorize(series: pd.Series, limits: Tuple[float, float] = (0.01, 0.01)) -> pd.Series:
        """
        Cap values at percentiles (Winsorization).

        Less aggressive than removal. Keeps observations but caps extreme values.

        Args:
            series: Input series
            limits: (lower_percentile, upper_percentile) to cap at

        Returns:
            Winsorized series
        """
        lower, upper = limits
        lower_val = series.quantile(lower)
        upper_val = series.quantile(1 - upper)

        return series.clip(lower=lower_val, upper=upper_val)

    @staticmethod
    def clip_zscore(series: pd.Series, threshold: float = 5.0) -> pd.Series:
        """
        Clip values beyond threshold standard deviations.

        Args:
            series: Input series
            threshold: Number of standard deviations

        Returns:
            Clipped series
        """
        mean = series.mean()
        std = series.std()

        lower = mean - threshold * std
        upper = mean + threshold * std

        return series.clip(lower=lower, upper=upper)

    @staticmethod
    def replace_with_median(series: pd.Series, outlier_mask: np.ndarray,
                           window: int = 5) -> pd.Series:
        """
        Replace outliers with rolling median.

        Preserves temporal structure better than global statistics.

        Args:
            series: Input series
            outlier_mask: Boolean mask of outliers
            window: Rolling window size

        Returns:
            Series with outliers replaced by rolling median
        """
        result = series.copy()
        rolling_median = series.rolling(window=window, center=True).median()
        result[outlier_mask] = rolling_median[outlier_mask]

        return result

    @staticmethod
    def isolation_forest(df: pd.DataFrame, contamination: float = 0.01) -> np.ndarray:
        """
        Detect multivariate outliers via Isolation Forest.

        Advantages: Works in high dimensions, captures complex patterns
        Disadvantage: Black box, contamination parameter critical

        Args:
            df: Input DataFrame (numeric columns only)
            contamination: Expected proportion of outliers

        Returns:
            Boolean mask of outliers (True = outlier)
        """
        iso_forest = IsolationForest(contamination=contamination, random_state=42)
        df_numeric = df.select_dtypes(include=[np.number])
        df_filled = df_numeric.fillna(df_numeric.mean())

        predictions = iso_forest.fit_predict(df_filled)
        return predictions == -1


class CovarianceProcessor:
    """
    Fix covariance matrices to ensure positive semi-definite (PSD).

    Issue #37, #87, #88: Covariance matrices from sample data often exhibit:
    - Negative eigenvalues due to sampling error
    - High condition numbers causing numerical instability
    - These break portfolio optimization and risk models

    This class provides multiple methods to regularize and fix covariance matrices.
    """

    @staticmethod
    def check_condition(cov_matrix: np.ndarray) -> Tuple[float, str]:
        """
        Return condition number and warnings.

        Condition number = max_eigenvalue / min_eigenvalue
        - < 100: Well-conditioned
        - 100-1000: Moderate conditioning issues
        - > 1000: Severe conditioning issues

        Args:
            cov_matrix: Covariance matrix

        Returns:
            (condition_number, warning_level)
        """
        eigenvalues = np.linalg.eigvalsh(cov_matrix)
        min_eig = np.abs(np.min(eigenvalues))
        max_eig = np.max(eigenvalues)
        condition = max_eig / max(min_eig, 1e-10)

        if condition < 100:
            warning = 'GOOD'
        elif condition < 1000:
            warning = 'MODERATE'
        else:
            warning = 'SEVERE'

        return float(condition), warning

    @staticmethod
    def eigenvalue_clip(cov_matrix: np.ndarray, min_eigenvalue: float = 1e-8) -> np.ndarray:
        """
        Clip negative eigenvalues to minimum threshold.

        Simple but effective: Clip to small positive value to ensure PSD.

        Args:
            cov_matrix: Covariance matrix (must be symmetric)
            min_eigenvalue: Minimum eigenvalue to allow

        Returns:
            PSD covariance matrix
        """
        evals, evecs = np.linalg.eigh(cov_matrix)
        evals = np.maximum(evals, min_eigenvalue)

        return evecs @ np.diag(evals) @ evecs.T

    @staticmethod
    def ensure_psd(cov_matrix: np.ndarray, method: str = 'nearest') -> np.ndarray:
        """
        Ensure covariance matrix is positive semi-definite.

        Methods:
        - 'nearest': Nearest PSD matrix (Higham 2002, most principled)
        - 'eigenvalue_clip': Simple eigenvalue clipping
        - 'add_diagonal': Add to diagonal until PSD

        Args:
            cov_matrix: Input matrix
            method: Method to use

        Returns:
            PSD covariance matrix
        """
        if method == 'nearest':
            return CovarianceProcessor._nearest_psd(cov_matrix)
        elif method == 'eigenvalue_clip':
            return CovarianceProcessor.eigenvalue_clip(cov_matrix)
        elif method == 'add_diagonal':
            return CovarianceProcessor._add_diagonal_psd(cov_matrix)
        else:
            raise ValueError(f"Unknown method: {method}")

    @staticmethod
    def _nearest_psd(cov_matrix: np.ndarray) -> np.ndarray:
        """
        Nearest PSD matrix using Higham's algorithm.

        Finds matrix closest to input (in Frobenius norm) that is PSD.
        Most theoretically justified approach.

        Args:
            cov_matrix: Input matrix

        Returns:
            Nearest PSD matrix
        """
        # Use eigendecomposition
        evals, evecs = np.linalg.eigh(cov_matrix)

        # Zero out negative eigenvalues
        evals = np.maximum(evals, 0)

        # Reconstruct
        return evecs @ np.diag(evals) @ evecs.T

    @staticmethod
    def _add_diagonal_psd(cov_matrix: np.ndarray, increment: float = 1e-6) -> np.ndarray:
        """
        Add to diagonal until matrix becomes PSD.

        Args:
            cov_matrix: Input matrix
            increment: Amount to add per iteration

        Returns:
            PSD matrix (modified)
        """
        matrix = cov_matrix.copy()
        while True:
            evals = np.linalg.eigvalsh(matrix)
            if np.min(evals) > 0:
                break
            matrix += increment * np.eye(len(matrix))

        return matrix

    @staticmethod
    def shrink_to_identity(cov_matrix: np.ndarray,
                          target_condition: float = 1e6) -> Tuple[np.ndarray, float]:
        """
        Shrink toward identity matrix until well-conditioned.

        Linear shrinkage: Cov* = alpha*Cov + (1-alpha)*Identity

        Rationale: Reduces condition number, balances sample and structure.

        Args:
            cov_matrix: Input matrix
            target_condition: Target condition number

        Returns:
            (Shrunk matrix, shrinkage_intensity alpha)
        """
        n = len(cov_matrix)
        identity = np.eye(n)

        # Binary search for shrinkage intensity
        alpha_low, alpha_high = 0.0, 1.0

        for _ in range(20):  # Sufficient iterations for convergence
            alpha = (alpha_low + alpha_high) / 2
            shrunk = alpha * cov_matrix + (1 - alpha) * identity

            evals = np.linalg.eigvalsh(shrunk)
            condition = np.max(evals) / np.max(np.abs(np.min(evals)), 1e-10)

            if condition > target_condition:
                alpha_low = alpha
            else:
                alpha_high = alpha

        final_cov = alpha_high * cov_matrix + (1 - alpha_high) * identity
        return final_cov, float(alpha_high)

    @staticmethod
    def denoise(cov_matrix: np.ndarray, n_samples: int) -> np.ndarray:
        """
        Denoise covariance matrix using Marcenko-Pastur theorem.

        Random Matrix Theory: For random data, eigenvalues follow MP distribution.
        This method removes eigenvalues in the "noise" regime.

        Financial context: Reduces spurious correlations from finite sample effects.

        Args:
            cov_matrix: Sample covariance matrix
            n_samples: Number of samples used to compute cov_matrix

        Returns:
            Denoised covariance matrix
        """
        n = len(cov_matrix)
        # Aspect ratio
        ratio = n_samples / n

        # MP distribution limits
        lambda_plus = (1 + np.sqrt(1/ratio))**2
        lambda_minus = (1 - np.sqrt(1/ratio))**2

        # Eigendecompose
        evals, evecs = np.linalg.eigh(cov_matrix)

        # Filter: Keep eigenvalues outside [lambda_minus, lambda_plus]
        evals_denoised = evals.copy()
        noise_mask = (evals > lambda_minus) & (evals < lambda_plus)

        # Replace noise eigenvalues with average
        if noise_mask.any():
            noise_avg = evals[noise_mask].mean()
            evals_denoised[noise_mask] = noise_avg

        # Reconstruct
        return evecs @ np.diag(evals_denoised) @ evecs.T


class ReturnProcessor:
    """
    Proper processing of returns to avoid common pitfalls.

    Common mistakes:
    - Simple returns instead of log returns (asymmetric, don't aggregate)
    - Lookahead bias in forward returns (using future data)
    - Ignoring autocorrelation (biases risk estimates)
    - Testing stationarity without understanding implications
    """

    @staticmethod
    def compute_log_returns(prices: Union[pd.Series, np.ndarray]) -> Union[pd.Series, np.ndarray]:
        """
        Compute log returns: r_t = log(P_t / P_{t-1})

        Advantages over simple returns:
        - Compounding property: Multi-period return = sum of log returns
        - Symmetric: log(1+x) and log(1-x) have similar magnitudes
        - Closer to normal distribution (important for many models)

        Args:
            prices: Price series

        Returns:
            Log returns (one element shorter than input)
        """
        if isinstance(prices, pd.Series):
            return np.log(prices / prices.shift(1)).dropna()
        else:
            prices = np.asarray(prices)
            return np.log(prices[1:] / prices[:-1])

    @staticmethod
    def compute_forward_returns(prices: Union[pd.Series, np.ndarray],
                               horizon: int = 1) -> Union[pd.Series, np.ndarray]:
        """
        Compute forward returns properly (no lookahead bias).

        Critical: Return at time t must be computed using prices known at time t.

        Wrong (lookahead bias): returns[t] = log(prices[t+horizon] / prices[t])
        Right (no bias): returns[t] = log(prices[t+horizon] / prices[t])
        but use prices[t] as the entry point, prices[t+horizon] only appears in future

        Args:
            prices: Price series
            horizon: Periods ahead for return

        Returns:
            Forward returns with proper alignment
        """
        if isinstance(prices, pd.Series):
            # Forward return at time t is computed from prices at t and t+horizon
            fwd_returns = np.log(prices.shift(-horizon) / prices)
            return fwd_returns.iloc[:-horizon]  # Remove last rows with NaN
        else:
            prices = np.asarray(prices)
            fwd_returns = np.log(prices[horizon:] / prices[:-horizon])
            return fwd_returns

    @staticmethod
    def remove_autocorrelation(returns: Union[pd.Series, np.ndarray],
                              lags: int = 1) -> Union[pd.Series, np.ndarray]:
        """
        Compute AR(p) residuals to remove autocorrelation.

        Many return series exhibit autocorrelation from:
        - Microstructure effects (bid-ask bounce, partial adjustment)
        - Nonsynchronous trading
        - Price discreteness

        AR residuals provide cleaner signal for analysis.

        Args:
            returns: Return series
            lags: Number of lags for AR model

        Returns:
            AR residuals (autocorrelation removed)
        """
        if isinstance(returns, pd.Series):
            returns_array = returns.values
            index = returns.index
        else:
            returns_array = np.asarray(returns)
            index = None

        # Simple AR(1) fitting
        if lags == 1:
            correlation = np.corrcoef(returns_array[:-1], returns_array[1:])[0, 1]
            residuals = returns_array[1:] - correlation * returns_array[:-1]
        else:
            # General AR(p)
            residuals = returns_array.copy()
            for lag in range(1, lags + 1):
                if lag < len(returns_array):
                    correlation = np.corrcoef(
                        returns_array[:-lag],
                        returns_array[lag:]
                    )[0, 1]
                    residuals[lag:] -= correlation * returns_array[:-lag]

        if isinstance(returns, pd.Series):
            return pd.Series(residuals, index=index)
        else:
            return residuals

    @staticmethod
    def test_stationarity(returns: Union[pd.Series, np.ndarray]) -> Dict:
        """
        Test stationarity of returns series.

        Returns from developed markets are typically stationary (I(0)).
        If not, indicates regime shifts or structural breaks.

        Args:
            returns: Return series

        Returns:
            Dictionary with test results
        """
        if not HAS_STATSMODELS:
            return {'warning': 'statsmodels not installed, skipping stationarity test'}

        if isinstance(returns, pd.Series):
            returns_clean = returns.dropna().values
        else:
            returns_clean = np.asarray(returns)

        # ADF test
        try:
            adf_result = adfuller(returns_clean, autolag='AIC')
            adf_stat, adf_pval = adf_result[0], adf_result[1]

            # KPSS test
            kpss_result = kpss(returns_clean, regression='c', nlags='auto')
            kpss_stat, kpss_pval = kpss_result[0], kpss_result[1]

            return {
                'adf_stat': float(adf_stat),
                'adf_pval': float(adf_pval),
                'adf_reject_h0': bool(adf_pval < 0.05),
                'kpss_stat': float(kpss_stat),
                'kpss_pval': float(kpss_pval),
                'kpss_reject_h0': bool(kpss_pval < 0.05),
                'is_stationary': bool(adf_pval < 0.05)
            }
        except Exception as e:
            return {'error': str(e)}

    @staticmethod
    def detect_structural_breaks(returns: Union[pd.Series, np.ndarray]) -> Dict:
        """
        Detect structural breaks using CUSUM test.

        CUSUM: Cumulative Sum of deviations from mean
        Large jumps indicate mean shift or regime change.

        Args:
            returns: Return series

        Returns:
            Dictionary with detected breaks
        """
        if isinstance(returns, pd.Series):
            returns_array = returns.values
        else:
            returns_array = np.asarray(returns)

        # CUSUM calculation
        mean_return = returns_array.mean()
        deviations = returns_array - mean_return
        cusum = np.cumsum(deviations)

        # Detect breaks: Large changes in CUSUM
        cusum_diff = np.abs(np.diff(cusum))
        threshold = cusum_diff.std() * 2

        breaks = np.where(cusum_diff > threshold)[0]

        return {
            'n_breaks': int(len(breaks)),
            'break_indices': breaks.tolist()[:10],  # Top 10
            'threshold': float(threshold),
            'max_cusum_diff': float(cusum_diff.max())
        }


class DataPipeline:
    """
    Full end-to-end preprocessing pipeline.

    Orchestrates:
    1. Data quality checks
    2. Outlier handling
    3. Stationarity verification
    4. Returns processing
    5. Covariance matrix regularization

    Provides configurable strictness levels for different use cases.
    """

    def __init__(self, strictness: str = 'standard', verbose: bool = True):
        """
        Args:
            strictness: 'lenient', 'standard', or 'strict'
                - lenient: Minimal cleaning, keep most data
                - standard: Balanced approach
                - strict: Remove/fix everything suspicious
            verbose: Print progress
        """
        if strictness not in ['lenient', 'standard', 'strict']:
            raise ValueError("strictness must be 'lenient', 'standard', or 'strict'")

        self.strictness = strictness
        self.verbose = verbose
        self.quality_checker = DataQualityChecker(verbose=verbose)
        self.outlier_handler = OutlierHandler()
        self.return_processor = ReturnProcessor()
        self.covariance_processor = CovarianceProcessor()

    def preprocess(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """
        Run full preprocessing pipeline.

        Steps:
        1. Quality checks
        2. Handle missing data
        3. Detect and handle outliers
        4. Verify stationarity (log prices and returns)
        5. Return quality report

        Args:
            df: Raw OHLCV DataFrame

        Returns:
            (cleaned_df, quality_report)
        """
        if self.verbose:
            print("="*60)
            print("DATA PREPROCESSING PIPELINE")
            print(f"Strictness: {self.strictness}")
            print("="*60)

        df_clean = df.copy()
        report = {}

        # Step 1: Run quality checks
        if self.verbose:
            print("\n[1/5] Running quality checks...")
        report['quality_checks'] = self.quality_checker.full_report(df_clean)

        # Step 2: Handle missing data
        if self.verbose:
            print("[2/5] Handling missing data...")
        df_clean = df_clean.dropna()
        report['rows_after_dropna'] = len(df_clean)

        # Step 3: Handle outliers
        if self.verbose:
            print("[3/5] Detecting and handling outliers...")

        if self.strictness == 'lenient':
            # Only clip extreme outliers
            numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                df_clean[col] = self.outlier_handler.winsorize(df_clean[col], limits=(0.001, 0.001))

        elif self.strictness == 'standard':
            # Clip at 5 std devs
            numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                if df_clean[col].std() > 0:
                    df_clean[col] = self.outlier_handler.clip_zscore(df_clean[col], threshold=5.0)

        elif self.strictness == 'strict':
            # Remove outliers detected by multiple methods
            iso_mask = self.outlier_handler.isolation_forest(df_clean, contamination=0.02)
            if iso_mask.sum() > 0:
                df_clean = df_clean[~iso_mask]
                report['rows_after_outlier_removal'] = len(df_clean)

        # Step 4: Process returns and check stationarity
        if self.verbose:
            print("[4/5] Processing returns...")

        if 'Close' in df_clean.columns:
            log_returns = self.return_processor.compute_log_returns(df_clean['Close'])
            report['returns_stationarity'] = self.return_processor.test_stationarity(log_returns)

            # Remove autocorrelation if needed
            if report['returns_stationarity'].get('is_stationary'):
                residuals = self.return_processor.remove_autocorrelation(log_returns, lags=1)
                report['ar_residuals_stationarity'] = self.return_processor.test_stationarity(residuals)

            # Detect breaks
            report['structural_breaks'] = self.return_processor.detect_structural_breaks(log_returns)

        # Step 5: Final validation
        if self.verbose:
            print("[5/5] Final validation...")

        final_checks = self.quality_checker.full_report(df_clean)
        report['final_quality_checks'] = final_checks

        if self.verbose:
            print("\n" + "="*60)
            print("PREPROCESSING COMPLETE")
            print(f"Original rows: {len(df)}")
            print(f"Final rows: {len(df_clean)}")
            print(f"Rows removed: {len(df) - len(df_clean)} ({100*(len(df)-len(df_clean))/len(df):.2f}%)")
            print("="*60)

        return df_clean, report


# ==============================================================================
# EXAMPLE USAGE
# ==============================================================================

if __name__ == "__main__":
    print("\n" + "="*80)
    print("DATA QUALITY MODULE DEMONSTRATION")
    print("="*80)

    # Create synthetic OHLCV data
    np.random.seed(42)
    n_periods = 250

    close_prices = 100 + np.cumsum(np.random.normal(0, 1, n_periods))

    synthetic_data = pd.DataFrame({
        'Open': close_prices + np.random.normal(0, 0.5, n_periods),
        'High': close_prices + np.abs(np.random.normal(0, 1, n_periods)),
        'Low': close_prices - np.abs(np.random.normal(0, 1, n_periods)),
        'Close': close_prices,
        'Volume': np.abs(np.random.normal(1e6, 1e5, n_periods))
    }, index=pd.date_range('2023-01-01', periods=n_periods, freq='D'))

    # Introduce some synthetic issues
    synthetic_data.iloc[10, 1] = 50  # Bad High
    synthetic_data.iloc[50, 4] = -100000  # Negative volume
    synthetic_data.iloc[100:105, 4] = 0  # Zero volume

    print("\n1. DATA QUALITY CHECKER")
    print("-" * 80)
    checker = DataQualityChecker(verbose=True)
    report = checker.full_report(synthetic_data)
    print(f"Quality report keys: {list(report.keys())}")

    print("\n2. OUTLIER HANDLER")
    print("-" * 80)
    handler = OutlierHandler()

    # Test Winsorization
    test_series = synthetic_data['Close'].copy()
    winsorized = handler.winsorize(test_series, limits=(0.05, 0.05))
    print(f"Original Close range: [{test_series.min():.2f}, {test_series.max():.2f}]")
    print(f"Winsorized range: [{winsorized.min():.2f}, {winsorized.max():.2f}]")

    # Test Isolation Forest
    iso_mask = handler.isolation_forest(synthetic_data[['Open', 'High', 'Low', 'Close']],
                                       contamination=0.05)
    print(f"Isolation Forest detected {iso_mask.sum()} outliers ({100*iso_mask.sum()/len(synthetic_data):.2f}%)")

    print("\n3. COVARIANCE PROCESSOR")
    print("-" * 80)

    # Create synthetic covariance matrix with conditioning issues
    bad_cov = np.array([
        [1.0, 0.95, 0.90],
        [0.95, 1.0, 0.95],
        [0.90, 0.95, 1.0]
    ])

    cov_proc = CovarianceProcessor()
    condition, warning = cov_proc.check_condition(bad_cov)
    print(f"Original condition number: {condition:.2f} ({warning})")

    fixed_cov = cov_proc.ensure_psd(bad_cov, method='nearest')
    condition_fixed, _ = cov_proc.check_condition(fixed_cov)
    print(f"Fixed condition number: {condition_fixed:.2f}")

    print("\n4. RETURN PROCESSOR")
    print("-" * 80)

    prices = synthetic_data['Close']
    log_returns = ReturnProcessor.compute_log_returns(prices)

    print(f"Log returns mean: {log_returns.mean():.6f}")
    print(f"Log returns std: {log_returns.std():.6f}")
    print(f"Log returns shape: {log_returns.shape}")

    stationarity = ReturnProcessor.test_stationarity(log_returns)
    if 'adf_pval' in stationarity:
        print(f"ADF p-value: {stationarity['adf_pval']:.6f} (stationary: {stationarity['is_stationary']})")
    else:
        print(f"Stationarity test: {stationarity}")

    breaks = ReturnProcessor.detect_structural_breaks(log_returns)
    print(f"Detected {breaks['n_breaks']} structural breaks")

    print("\n5. FULL PIPELINE")
    print("-" * 80)

    pipeline = DataPipeline(strictness='standard', verbose=True)
    cleaned_data, pipeline_report = pipeline.preprocess(synthetic_data)

    print("\nPipeline report keys:", list(pipeline_report.keys()))
    print("="*80)
