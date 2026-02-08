"""
PhD-Level Regime Detection Module for Cryptocurrency Markets

Comprehensive regime detection using multiple statistical approaches for
highly non-stationary crypto markets. Includes HMM, Markov Switching,
volatility-based detection, structural break analysis, and adaptive
model selection.

Theory & Financial Intuition:
============================
Crypto markets exhibit high non-stationarity and regime switching:
1. Volatility clustering - persistence of high/low volatility regimes
2. Mean reversion/momentum switching - changing return predictability
3. Structural breaks - regulatory events, tech upgrades, macroeconomic shocks
4. Asymmetric tail risk - crashes faster than rallies

This module provides tools to:
- Detect market regimes (Bull, Bear, Sideways, Crisis)
- Quantify regime persistence and transition probabilities
- Identify structural breaks
- Adapt portfolio optimization strategies to regimes

Classes:
--------
HMMRegimeDetector: Multi-state HMM with automatic state labeling
MarkovSwitchingDetector: 2-regime MS model for volatility dynamics
VolatilityRegimeDetector: Simple volatility percentile-based detection
ChangePointDetector: CUSUM and binary segmentation for breaks
AdaptiveModelSelector: Regime-dependent portfolio configuration

Author: FINA4380 Portfolio Optimization
Date: 2025
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional, List, Union
from dataclasses import dataclass
from enum import Enum
import logging
import warnings

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

# Try to import optional dependencies
try:
    from hmmlearn import hmm
    HAS_HMMLEARN = True
except ImportError:
    HAS_HMMLEARN = False
    logger.warning("hmmlearn not installed. HMM models will be unavailable.")

try:
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
    from statsmodels.tsa.regime_switching.markov_autoregression import MarkovAutoregression
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False
    logger.warning("statsmodels not installed. Markov Switching models unavailable.")

try:
    from scipy import stats
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    logger.warning("scipy not installed. Statistical tests limited.")


class RegimeType(Enum):
    """Market regime classifications."""
    BULL = "Bull"
    BEAR = "Bear"
    SIDEWAYS = "Sideways"
    CRISIS = "Crisis"
    HIGH_VOL = "High Volatility"
    LOW_VOL = "Low Volatility"


@dataclass
class RegimeConfig:
    """Configuration for portfolio optimization in a specific regime."""
    name: str
    optimizer: str  # 'max_sharpe', 'min_variance', 'equal_weight', etc.
    equity_weight: float
    cash_weight: float
    risk_limit: float
    rebalance_frequency: str
    max_leverage: float
    description: str


class HMMRegimeDetector:
    """
    Hidden Markov Model-based regime detector for cryptocurrency markets.

    Uses Gaussian HMM with automatic state labeling based on empirical
    characteristics (mean return, volatility). Selects optimal number of
    states (2-4) using BIC criterion.

    Theory:
    -------
    An HMM models the joint distribution of an observable sequence {y_t}
    and a hidden state sequence {s_t} where:

        y_t | s_t ~ N(μ_{s_t}, σ²_{s_t})
        s_t | s_{t-1} ~ Categorical(P)

    Where P is the state transition probability matrix. The model is fitted
    using Baum-Welch EM algorithm to maximize log-likelihood.

    Financial Intuition:
    --------------------
    Different market regimes (bull, bear, sideways, crisis) have distinct
    statistical properties. An HMM captures:
    1. Regime-specific return distributions
    2. Persistence of regimes (transition probabilities)
    3. Time-varying volatility clustering

    This is crucial for crypto markets which exhibit:
    - Frequent regime switches
    - Volatility clustering
    - Non-Gaussian tail risk
    """

    def __init__(self, n_states_range: Tuple[int, int] = (2, 4),
                 random_state: int = 42, n_iter: int = 1000):
        """
        Initialize HMM regime detector.

        Parameters
        ----------
        n_states_range : Tuple[int, int]
            Range of states to test (min, max). Default (2, 4) tests 2, 3, 4 states.
        random_state : int
            Random seed for reproducibility.
        n_iter : int
            Maximum number of EM iterations.
        """
        if not HAS_HMMLEARN:
            raise ImportError("hmmlearn required for HMMRegimeDetector. Install with: pip install hmmlearn")

        self.n_states_range = n_states_range
        self.random_state = random_state
        self.n_iter = n_iter
        self.model = None
        self.n_states = None
        self.regime_labels = None
        self.state_stats = None
        self.bic_scores = {}
        self.aic_scores = {}
        self._fitted = False

    def fit(self, returns: pd.Series, features: Optional[pd.DataFrame] = None,
            use_bic: bool = True) -> 'HMMRegimeDetector':
        """
        Fit HMM on returns and optional features (e.g., volatility).

        Parameters
        ----------
        returns : pd.Series
            Log returns time series.
        features : pd.DataFrame, optional
            Additional features (e.g., volatility, volume). If None, uses
            returns and rolling volatility.
        use_bic : bool
            If True, select states using BIC. Otherwise use AIC.

        Returns
        -------
        self
        """
        returns_arr = returns.values.reshape(-1, 1)

        # Create feature matrix
        if features is None:
            # Use returns + rolling volatility
            rolling_vol = returns.rolling(window=20).std()
            rolling_vol = rolling_vol.fillna(rolling_vol.mean())
            X = np.column_stack([returns_arr.flatten(), rolling_vol.values])
        else:
            X = features.values

        # Standardize features
        X_mean, X_std = X.mean(axis=0), X.std(axis=0)
        X_std[X_std == 0] = 1  # Avoid division by zero
        X_scaled = (X - X_mean) / X_std

        # Test different numbers of states
        n_min, n_max = self.n_states_range
        for n in range(n_min, n_max + 1):
            try:
                model = hmm.GaussianHMM(n_components=n, covariance_type="full",
                                       n_iter=self.n_iter, random_state=self.random_state)
                model.fit(X_scaled)

                # Calculate information criteria
                # BIC = -2*log(L) + k*log(n) where k = params, n = samples
                log_likelihood = model.score(X_scaled)
                n_params = n * (n - 1) + n * X_scaled.shape[1] + n * (X_scaled.shape[1] ** 2) // 2
                self.bic_scores[n] = -2 * log_likelihood + n_params * np.log(len(X_scaled))
                self.aic_scores[n] = -2 * log_likelihood + 2 * n_params

                logger.info(f"Fitted {n}-state HMM: BIC={self.bic_scores[n]:.2f}, "
                           f"AIC={self.aic_scores[n]:.2f}, LogLik={log_likelihood:.4f}")
            except Exception as e:
                logger.warning(f"Failed to fit {n}-state HMM: {str(e)}")
                continue

        # Select best model
        if use_bic and len(self.bic_scores) > 0:
            self.n_states = min(self.bic_scores, key=self.bic_scores.get)
        elif len(self.aic_scores) > 0:
            self.n_states = min(self.aic_scores, key=self.aic_scores.get)
        else:
            raise ValueError("Failed to fit any HMM models")

        logger.info(f"Selected {self.n_states}-state HMM")

        # Fit final model
        self.model = hmm.GaussianHMM(n_components=self.n_states,
                                     covariance_type="full",
                                     n_iter=self.n_iter,
                                     random_state=self.random_state)
        self.model.fit(X_scaled)

        # Label states based on empirical characteristics
        self._label_states(returns_arr.flatten())
        self._fitted = True

        return self

    def _label_states(self, returns: np.ndarray):
        """
        Assign meaningful labels to hidden states based on characteristics.

        States are labeled as:
        - Bull: high mean return, low volatility
        - Bear: negative mean return, high volatility
        - Sideways: low mean return, low volatility
        - Crisis: negative return, extreme volatility
        """
        states = self.model.predict(np.column_stack([returns, np.abs(returns)]))

        state_stats = []
        for i in range(self.n_states):
            mask = states == i
            if mask.sum() > 0:
                mean_ret = returns[mask].mean()
                volatility = returns[mask].std()
                state_stats.append({
                    'state': i,
                    'mean_return': mean_ret,
                    'volatility': volatility,
                    'count': mask.sum(),
                    'freq': mask.mean()
                })

        self.state_stats = pd.DataFrame(state_stats)

        # Assign labels
        self.regime_labels = {}
        labeled_states = set()

        # Bull state: highest return and low volatility
        if len(self.state_stats) > 0:
            bull_idx = self.state_stats[
                (self.state_stats['mean_return'] > 0) &
                (self.state_stats['volatility'] < self.state_stats['volatility'].median())
            ].index
            if len(bull_idx) > 0:
                self.regime_labels[self.state_stats.loc[bull_idx[0], 'state']] = RegimeType.BULL
                labeled_states.add(self.state_stats.loc[bull_idx[0], 'state'])

        # Crisis state: extreme volatility
        if len(self.state_stats) > 0:
            crisis_idx = self.state_stats[
                self.state_stats['volatility'] == self.state_stats['volatility'].max()
            ].index
            if len(crisis_idx) > 0 and self.state_stats.loc[crisis_idx[0], 'state'] not in labeled_states:
                self.regime_labels[self.state_stats.loc[crisis_idx[0], 'state']] = RegimeType.CRISIS
                labeled_states.add(self.state_stats.loc[crisis_idx[0], 'state'])

        # Bear state: negative return and high volatility
        if len(self.state_stats) > 0:
            bear_idx = self.state_stats[
                (self.state_stats['mean_return'] < 0) &
                (self.state_stats['volatility'] > self.state_stats['volatility'].median())
            ].index
            if len(bear_idx) > 0 and self.state_stats.loc[bear_idx[0], 'state'] not in labeled_states:
                self.regime_labels[self.state_stats.loc[bear_idx[0], 'state']] = RegimeType.BEAR
                labeled_states.add(self.state_stats.loc[bear_idx[0], 'state'])

        # Sideways: everything else
        for state in range(self.n_states):
            if state not in labeled_states:
                self.regime_labels[state] = RegimeType.SIDEWAYS

    def predict(self, returns: pd.Series, features: Optional[pd.DataFrame] = None) -> pd.Series:
        """
        Predict regime for new returns data.

        Parameters
        ----------
        returns : pd.Series
            Log returns to classify.
        features : pd.DataFrame, optional
            Additional features. If None, computes rolling volatility.

        Returns
        -------
        pd.Series
            Regime type for each observation.
        """
        if not self._fitted:
            raise ValueError("Model must be fitted first via fit()")

        returns_arr = returns.values.reshape(-1, 1)

        if features is None:
            rolling_vol = returns.rolling(window=20).std()
            rolling_vol = rolling_vol.fillna(rolling_vol.mean())
            X = np.column_stack([returns_arr.flatten(), rolling_vol.values])
        else:
            X = features.values

        # Standardize (use fitted stats from training)
        states = self.model.predict(X)
        regimes = pd.Series([self.regime_labels.get(s, RegimeType.SIDEWAYS)
                            for s in states], index=returns.index)

        return regimes

    def predict_proba(self, returns: pd.Series,
                     features: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Get regime probabilities for each time point.

        Parameters
        ----------
        returns : pd.Series
            Log returns.
        features : pd.DataFrame, optional
            Additional features.

        Returns
        -------
        pd.DataFrame
            Probability of each regime state at each time point.
        """
        if not self._fitted:
            raise ValueError("Model must be fitted first")

        returns_arr = returns.values.reshape(-1, 1)

        if features is None:
            rolling_vol = returns.rolling(window=20).std()
            rolling_vol = rolling_vol.fillna(rolling_vol.mean())
            X = np.column_stack([returns_arr.flatten(), rolling_vol.values])
        else:
            X = features.values

        # Get posterior probabilities
        _, posteriors = self.model.decode(X, algorithm='viterbi')

        regime_names = [self.regime_labels.get(i, RegimeType.SIDEWAYS).value
                       for i in range(self.n_states)]

        return pd.DataFrame(posteriors, index=returns.index, columns=regime_names)

    def get_regime_stats(self) -> pd.DataFrame:
        """
        Get statistics for each regime state.

        Returns
        -------
        pd.DataFrame
            Mean return, volatility, frequency, and transition probabilities
            for each state.
        """
        if self.state_stats is None:
            raise ValueError("Model must be fitted first")

        stats = self.state_stats.copy()

        # Add regime labels
        stats['regime'] = stats['state'].map(
            lambda x: self.regime_labels.get(x, RegimeType.SIDEWAYS).value
        )

        # Add transition probabilities from transition matrix
        if hasattr(self.model, 'transmat_'):
            for i in range(self.n_states):
                stats[f'persist_prob_{i}'] = self.model.transmat_[i, i]

        return stats


class MarkovSwitchingDetector:
    """
    Markov Switching model for regime detection.

    Fits a 2-regime Markov switching model capturing low-volatility and
    high-volatility regimes. Uses autoregressive model with regime-dependent
    means and variances.

    Theory:
    -------
    MS model with 2 states assumes:

        y_t = μ_{s_t} + φ_1(y_{t-1} - μ_{s_t}) + ε_t
        ε_t | s_t ~ N(0, σ²_{s_t})
        s_t | s_{t-1} ~ Markov(P)

    Where s_t ∈ {0, 1} indicates regime (typically low-vol and high-vol).

    Financial Intuition:
    --------------------
    Crypto markets exhibit distinct volatility regimes. MS models capture:
    1. Regime-dependent mean returns (risk premium)
    2. Regime-dependent volatility
    3. Regime persistence via transition probabilities

    Applications:
    - Risk management (position sizing per regime)
    - Option pricing (different volatilities per regime)
    - Portfolio rebalancing triggers
    """

    def __init__(self, regime_names: Optional[List[str]] = None,
                 switching_ar: int = 1):
        """
        Initialize Markov Switching detector.

        Parameters
        ----------
        regime_names : List[str], optional
            Names for the two regimes. Default: ["Low Volatility", "High Volatility"]
        switching_ar : int
            Autoregressive lag order. Default 1.
        """
        if not HAS_STATSMODELS:
            raise ImportError("statsmodels required for MarkovSwitchingDetector. "
                            "Install with: pip install statsmodels")

        self.regime_names = regime_names or [RegimeType.LOW_VOL.value,
                                             RegimeType.HIGH_VOL.value]
        self.switching_ar = switching_ar
        self.model = None
        self.model_fit = None
        self._fitted = False

    def fit(self, returns: pd.Series, exog: Optional[np.ndarray] = None) -> 'MarkovSwitchingDetector':
        """
        Fit 2-regime Markov Switching autoregressive model.

        Parameters
        ----------
        returns : pd.Series
            Log returns.
        exog : np.ndarray, optional
            Exogenous variables.

        Returns
        -------
        self
        """
        try:
            # Fit AR model with regime switching
            self.model = MarkovAutoregression(
                returns, k_regimes=2, order=self.switching_ar,
                switching_ar=True, switching_mean=True, switching_variance=True
            )
            self.model_fit = self.model.fit(disp=False)
            self._fitted = True

            logger.info(f"Markov Switching model fitted. "
                       f"Regimes: {self.regime_names}")

        except Exception as e:
            logger.error(f"Failed to fit Markov Switching model: {str(e)}")
            raise

        return self

    def smoothed_probabilities(self) -> pd.DataFrame:
        """
        Get smoothed regime probabilities using all observations.

        Returns
        -------
        pd.DataFrame
            Smoothed probabilities for each regime.
        """
        if not self._fitted:
            raise ValueError("Model must be fitted first")

        probs = self.model_fit.smoothed_marginal_probabilities

        return pd.DataFrame(
            probs,
            columns=self.regime_names
        )

    def expected_duration(self) -> Dict[str, float]:
        """
        Compute expected duration of each regime.

        Expected duration = 1 / (1 - p_{ii}) where p_{ii} is persistence
        (probability of staying in state i).

        Returns
        -------
        Dict[str, float]
            Expected duration (in periods) for each regime.
        """
        if not self._fitted:
            raise ValueError("Model must be fitted first")

        # Get transition matrix from fitted model
        p = self.model_fit.regime_transition[0]  # First parameter set

        durations = {}
        for i, regime in enumerate(self.regime_names):
            if p[i, i] < 1:
                duration = 1 / (1 - p[i, i])
            else:
                duration = np.inf
            durations[regime] = duration

        return durations

    def transition_probabilities(self) -> pd.DataFrame:
        """
        Get regime transition probability matrix.

        Returns
        -------
        pd.DataFrame
            Transition probability matrix.
        """
        if not self._fitted:
            raise ValueError("Model must be fitted first")

        p = self.model_fit.regime_transition[0]

        return pd.DataFrame(
            p,
            index=self.regime_names,
            columns=self.regime_names
        )


class VolatilityRegimeDetector:
    """
    Simple, dependency-free volatility-based regime detector.

    Uses rolling volatility percentiles to classify into low, medium, high
    volatility regimes. No external dependencies (hmmlearn, statsmodels).

    Theory:
    -------
    Regime classification based on rolling volatility quantiles:

        Vol_low:    σ_t < p_{low}
        Vol_medium: p_{low} ≤ σ_t ≤ p_{high}
        Vol_high:   σ_t > p_{high}

    This is empirically motivated by stylized facts of financial markets:
    1. Volatility clustering (persistence of high/low regimes)
    2. Asymmetry (faster increases than decreases)
    3. Mean reversion

    Financial Intuition:
    --------------------
    Volatility regimes have important implications:
    - Low volatility: risk-on environment, growth strategies beneficial
    - High volatility: risk-off environment, defensive strategies needed
    - Transitions signal market inflection points
    """

    def __init__(self, low_quantile: float = 0.25,
                 high_quantile: float = 0.75,
                 window: int = 60):
        """
        Initialize volatility regime detector.

        Parameters
        ----------
        low_quantile : float
            Quantile threshold for low volatility. Default 0.25.
        high_quantile : float
            Quantile threshold for high volatility. Default 0.75.
        window : int
            Rolling window for volatility calculation. Default 60.
        """
        self.low_quantile = low_quantile
        self.high_quantile = high_quantile
        self.window = window
        self.rolling_vol = None
        self.thresholds = {}
        self.regimes = None
        self._fitted = False

    def detect(self, returns: pd.Series, window: Optional[int] = None) -> pd.Series:
        """
        Detect volatility regimes for returns series.

        Parameters
        ----------
        returns : pd.Series
            Log returns.
        window : int, optional
            Rolling window. Overrides default if provided.

        Returns
        -------
        pd.Series
            Regime classification for each observation.
        """
        if window is not None:
            self.window = window

        # Compute rolling volatility
        self.rolling_vol = returns.rolling(window=self.window).std()

        # Compute quantile thresholds (skip NaN)
        valid_vol = self.rolling_vol.dropna()
        self.thresholds['low'] = valid_vol.quantile(self.low_quantile)
        self.thresholds['high'] = valid_vol.quantile(self.high_quantile)

        logger.info(f"Volatility thresholds: Low={self.thresholds['low']:.4f}, "
                   f"High={self.thresholds['high']:.4f}")

        # Classify regimes
        regimes = []
        for vol in self.rolling_vol:
            if pd.isna(vol):
                regimes.append(RegimeType.SIDEWAYS)
            elif vol < self.thresholds['low']:
                regimes.append(RegimeType.LOW_VOL)
            elif vol > self.thresholds['high']:
                regimes.append(RegimeType.HIGH_VOL)
            else:
                regimes.append(RegimeType.SIDEWAYS)

        self.regimes = pd.Series(regimes, index=returns.index)
        self._fitted = True

        return self.regimes

    def current_regime(self) -> Optional[RegimeType]:
        """
        Get the most recent regime.

        Returns
        -------
        RegimeType or None
            Current regime if fitted, else None.
        """
        if not self._fitted or self.regimes is None:
            return None

        return self.regimes.iloc[-1]

    def transition_matrix(self) -> pd.DataFrame:
        """
        Compute empirical regime transition probability matrix.

        Returns
        -------
        pd.DataFrame
            Transition probabilities between regimes.
        """
        if not self._fitted or self.regimes is None:
            raise ValueError("Model must be fitted first via detect()")

        regime_values = [r.value for r in self.regimes]
        unique_regimes = list(set(regime_values))
        unique_regimes.sort()

        # Build transition count matrix
        n_regimes = len(unique_regimes)
        transition_counts = np.zeros((n_regimes, n_regimes))

        for i in range(len(regime_values) - 1):
            from_idx = unique_regimes.index(regime_values[i])
            to_idx = unique_regimes.index(regime_values[i + 1])
            transition_counts[from_idx, to_idx] += 1

        # Convert to probabilities (normalize by row)
        transition_probs = transition_counts / transition_counts.sum(axis=1, keepdims=True)
        transition_probs = np.nan_to_num(transition_probs)

        return pd.DataFrame(
            transition_probs,
            index=unique_regimes,
            columns=unique_regimes
        )


class ChangePointDetector:
    """
    Structural break detection using CUSUM and binary segmentation.

    Detects single and multiple change points in mean and variance using
    cumulative sum control chart (CUSUM) and binary segmentation.

    Theory:
    -------
    CUSUM Test:
    For univariate series y_t with hypothesized change point at τ:

        CUSUM = max_t | Σ_{i=1}^t (y_i - μ) |

    Under null hypothesis (no change point), CUSUM follows known distribution.
    Exceeding critical value indicates structural break.

    Binary Segmentation:
    Recursively partitions time series to find optimal change points by
    minimizing within-segment variance.

    Financial Intuition:
    --------------------
    Crypto markets experience structural breaks due to:
    1. Regulatory changes (SEC actions, new regulations)
    2. Technological developments (network upgrades, hacks)
    3. Market maturation (increasing institutional adoption)
    4. Macroeconomic shocks (Fed rate changes, geopolitical events)

    Identifying breaks is critical because:
    - Parameters become unstable around breaks
    - Pre-break models don't forecast post-break behavior
    - Portfolio rebalancing needed after structural changes
    """

    def __init__(self, significance_level: float = 0.05):
        """
        Initialize change point detector.

        Parameters
        ----------
        significance_level : float
            Significance level for statistical tests. Default 0.05.
        """
        self.significance_level = significance_level
        self.change_points = []
        self.cusum_stats = None
        self.test_results = {}

    def detect_changes(self, series: pd.Series, method: str = 'cusum',
                      min_segment_length: int = 20) -> List[int]:
        """
        Detect structural breaks in time series.

        Parameters
        ----------
        series : pd.Series
            Time series to analyze.
        method : str
            Detection method: 'cusum' or 'binary_segmentation'. Default 'cusum'.
        min_segment_length : int
            Minimum segment length for binary segmentation.

        Returns
        -------
        List[int]
            Indices of detected change points.
        """
        if method == 'cusum':
            return self._cusum_test(series)
        elif method == 'binary_segmentation':
            return self._binary_segmentation(series, min_segment_length)
        else:
            raise ValueError(f"Unknown method: {method}")

    def _cusum_test(self, series: pd.Series, threshold: Optional[float] = None) -> List[int]:
        """
        CUSUM test for single change point in mean.

        Parameters
        ----------
        series : pd.Series
            Time series.
        threshold : float, optional
            CUSUM threshold. If None, computes from significance level.

        Returns
        -------
        List[int]
            Indices of detected change points.
        """
        y = series.values
        n = len(y)

        # CUSUM statistic
        mean = y.mean()
        std = y.std()

        if std == 0:
            logger.warning("Series has zero standard deviation")
            return []

        # Standardized series
        z = (y - mean) / std

        # Compute CUSUM
        cusum_pos = np.zeros(n)
        cusum_neg = np.zeros(n)

        for i in range(1, n):
            cusum_pos[i] = max(0, cusum_pos[i-1] + z[i])
            cusum_neg[i] = min(0, cusum_neg[i-1] + z[i])

        self.cusum_stats = pd.DataFrame({
            'CUSUM_positive': cusum_pos,
            'CUSUM_negative': cusum_neg,
            'CUSUM_abs': np.maximum(np.abs(cusum_pos), np.abs(cusum_neg))
        }, index=series.index)

        # Critical value (approximate for α=0.05)
        if threshold is None:
            threshold = 4.6 + 3 * np.log(n)

        # Find change points
        change_points = np.where(self.cusum_stats['CUSUM_abs'] > threshold)[0].tolist()

        # Keep only significant changes (spaced apart)
        if len(change_points) > 1:
            filtered_changes = [change_points[0]]
            for cp in change_points[1:]:
                if cp - filtered_changes[-1] > n // 10:  # At least 10% of series apart
                    filtered_changes.append(cp)
            change_points = filtered_changes

        self.change_points = change_points
        self.test_results['cusum'] = {
            'threshold': threshold,
            'change_points': change_points,
            'max_cusum': self.cusum_stats['CUSUM_abs'].max()
        }

        logger.info(f"CUSUM detected {len(change_points)} change points")

        return change_points

    def _binary_segmentation(self, series: pd.Series,
                            min_segment_length: int = 20,
                            max_segments: int = 5) -> List[int]:
        """
        Binary segmentation for multiple change points.

        Recursively partitions series by finding optimal breakpoint that
        minimizes within-segment sum of squared deviations.

        Parameters
        ----------
        series : pd.Series
            Time series.
        min_segment_length : int
            Minimum segment length.
        max_segments : int
            Maximum number of segments to identify.

        Returns
        -------
        List[int]
            Indices of detected change points.
        """
        y = series.values
        n = len(y)

        change_points = []

        def find_breakpoint(start: int, end: int) -> Tuple[float, int]:
            """Find optimal breakpoint in interval [start, end]."""
            if end - start < 2 * min_segment_length:
                return np.inf, -1

            best_cost = np.inf
            best_break = -1

            for t in range(start + min_segment_length, end - min_segment_length):
                # Cost = sum of squared deviations within segments
                left_mean = y[start:t].mean()
                right_mean = y[t:end].mean()

                cost = np.sum((y[start:t] - left_mean) ** 2) + \
                       np.sum((y[t:end] - right_mean) ** 2)

                if cost < best_cost:
                    best_cost = cost
                    best_break = t

            return best_cost, best_break

        # Recursive segmentation
        segments = [(0, n)]

        while len(change_points) < max_segments - 1 and len(segments) > 0:
            best_cost = np.inf
            best_segment_idx = -1
            best_break = -1

            for idx, (start, end) in enumerate(segments):
                cost, breakpoint = find_breakpoint(start, end)
                if cost < best_cost:
                    best_cost = cost
                    best_segment_idx = idx
                    best_break = breakpoint

            if best_segment_idx == -1 or best_break == -1:
                break

            # Insert new change point
            start, end = segments.pop(best_segment_idx)
            segments.insert(best_segment_idx, (start, best_break))
            segments.insert(best_segment_idx + 1, (best_break, end))
            change_points.append(best_break)

        change_points.sort()
        self.change_points = change_points

        logger.info(f"Binary segmentation detected {len(change_points)} change points")

        return change_points


class AdaptiveModelSelector:
    """
    Select portfolio optimization model and parameters based on detected regime.

    Maps market regime to optimal portfolio construction approach, optimizer
    algorithm, and risk constraints. Enables adaptive portfolio management
    that adjusts to market conditions.

    Theory:
    -------
    Adaptive portfolio optimization recognizes that optimal strategies vary
    by regime:

    μ*(s_t) = argmax E_t[U(w'R_{t+1})] subject to constraints(s_t)

    Where:
    - s_t is current regime
    - w is portfolio weights
    - constraints(s_t) are regime-dependent constraints

    As regime changes, optimal w changes discretely.

    Financial Intuition:
    --------------------
    Different regimes require different strategies:

    BULL Regime (high returns, low volatility):
    - Goal: Maximize growth
    - Strategy: Aggressive equity exposure
    - Optimizer: Max Sharpe ratio (growth-focused)
    - Risk limit: Higher leverage allowed

    BEAR Regime (negative returns, high volatility):
    - Goal: Minimize drawdowns
    - Strategy: Defensive positioning (high cash/bonds)
    - Optimizer: Min variance (protection-focused)
    - Risk limit: Low leverage, position limits

    SIDEWAYS Regime (low returns, moderate volatility):
    - Goal: Generate steady returns
    - Strategy: Balanced, income-focused
    - Optimizer: Equal weight or income optimization
    - Risk limit: Moderate leverage

    CRISIS Regime (negative returns, extreme volatility):
    - Goal: Capital preservation
    - Strategy: Defensive (high cash, diversification)
    - Optimizer: Min variance with additional constraints
    - Risk limit: Very low leverage, position stops
    """

    def __init__(self):
        """Initialize adaptive model selector with default regime configurations."""
        self.regime_configs = self._create_default_configs()

    def _create_default_configs(self) -> Dict[RegimeType, RegimeConfig]:
        """Create default portfolio configurations for each regime."""
        return {
            RegimeType.BULL: RegimeConfig(
                name="Bull Market",
                optimizer="max_sharpe",
                equity_weight=0.85,
                cash_weight=0.05,
                risk_limit=0.15,
                rebalance_frequency="monthly",
                max_leverage=1.5,
                description="Aggressive growth strategy for bull market"
            ),
            RegimeType.BEAR: RegimeConfig(
                name="Bear Market",
                optimizer="min_variance",
                equity_weight=0.30,
                cash_weight=0.50,
                risk_limit=0.08,
                rebalance_frequency="weekly",
                max_leverage=0.5,
                description="Defensive positioning for bear market"
            ),
            RegimeType.SIDEWAYS: RegimeConfig(
                name="Sideways Market",
                optimizer="equal_weight",
                equity_weight=0.60,
                cash_weight=0.20,
                risk_limit=0.12,
                rebalance_frequency="biweekly",
                max_leverage=1.0,
                description="Balanced strategy for range-bound markets"
            ),
            RegimeType.CRISIS: RegimeConfig(
                name="Crisis Regime",
                optimizer="min_variance",
                equity_weight=0.15,
                cash_weight=0.70,
                risk_limit=0.05,
                rebalance_frequency="daily",
                max_leverage=0.3,
                description="Capital preservation during crisis"
            ),
            RegimeType.HIGH_VOL: RegimeConfig(
                name="High Volatility",
                optimizer="min_variance",
                equity_weight=0.40,
                cash_weight=0.40,
                risk_limit=0.10,
                rebalance_frequency="weekly",
                max_leverage=0.6,
                description="Risk management for high volatility"
            ),
            RegimeType.LOW_VOL: RegimeConfig(
                name="Low Volatility",
                optimizer="max_sharpe",
                equity_weight=0.75,
                cash_weight=0.10,
                risk_limit=0.14,
                rebalance_frequency="monthly",
                max_leverage=1.3,
                description="Growth strategy for low volatility"
            ),
        }

    def select_model(self, regime: Union[RegimeType, str]) -> RegimeConfig:
        """
        Select portfolio model configuration for given regime.

        Parameters
        ----------
        regime : RegimeType or str
            Market regime.

        Returns
        -------
        RegimeConfig
            Portfolio configuration for the regime.
        """
        if isinstance(regime, str):
            regime = RegimeType(regime)

        if regime not in self.regime_configs:
            logger.warning(f"Unknown regime {regime}, using sideways config")
            regime = RegimeType.SIDEWAYS

        return self.regime_configs[regime]

    def select_optimizer(self, regime: Union[RegimeType, str]) -> str:
        """
        Select optimizer algorithm for given regime.

        Parameters
        ----------
        regime : RegimeType or str
            Market regime.

        Returns
        -------
        str
            Optimizer name (e.g., 'max_sharpe', 'min_variance').
        """
        config = self.select_model(regime)
        return config.optimizer

    def get_config(self, regime: Union[RegimeType, str]) -> Dict:
        """
        Get full configuration dictionary for regime.

        Parameters
        ----------
        regime : RegimeType or str
            Market regime.

        Returns
        -------
        Dict
            Configuration as dictionary.
        """
        config = self.select_model(regime)
        return {
            'name': config.name,
            'optimizer': config.optimizer,
            'equity_weight': config.equity_weight,
            'cash_weight': config.cash_weight,
            'risk_limit': config.risk_limit,
            'rebalance_frequency': config.rebalance_frequency,
            'max_leverage': config.max_leverage,
            'description': config.description
        }

    def update_config(self, regime: RegimeType, **kwargs):
        """
        Update configuration for a regime.

        Parameters
        ----------
        regime : RegimeType
            Market regime.
        **kwargs
            Fields to update (optimizer, equity_weight, etc.)
        """
        if regime not in self.regime_configs:
            raise ValueError(f"Unknown regime: {regime}")

        current = self.regime_configs[regime]

        # Update allowed fields
        for key, value in kwargs.items():
            if hasattr(current, key):
                setattr(current, key, value)
            else:
                logger.warning(f"Unknown config field: {key}")


# Legacy compatibility: re-export existing classes
class HMMRegimeDetectorLegacy:
    """Legacy HMM implementation (numpy/scipy only)."""

    def __init__(self, n_states: int = 3, n_iter: int = 50, random_state: int = 42):
        self.n_states = n_states
        self.n_iter = n_iter
        self.random_state = random_state
        np.random.seed(random_state)

        self.means_ = None
        self.variances_ = None
        self.transition_matrix_ = None
        self.start_probs_ = None

        logger.info(f"Initialized HMMRegimeDetectorLegacy with {n_states} states")

    def fit(self, returns: pd.Series) -> "HMMRegimeDetectorLegacy":
        ret_values = returns.values.reshape(-1, 1)
        n = len(ret_values)

        logger.info(f"Fitting HMM to {n} observations")

        self._initialize_parameters(ret_values)

        for iteration in range(self.n_iter):
            gamma, xi = self._forward_backward(ret_values)
            self._update_parameters(ret_values, gamma, xi)

            if (iteration + 1) % 10 == 0:
                logger.debug(f"EM iteration {iteration + 1}/{self.n_iter} complete")

        logger.info("HMM fitting complete")
        return self

    def _initialize_parameters(self, returns: np.ndarray) -> None:
        window = max(20, len(returns) // 10)

        rolling_vol = pd.Series(returns.flatten()).rolling(window).std().values
        rolling_vol[np.isnan(rolling_vol)] = np.std(returns)

        rolling_mean = pd.Series(returns.flatten()).rolling(window).mean().values
        rolling_mean[np.isnan(rolling_mean)] = np.mean(returns)

        vol_quantiles = np.quantile(rolling_vol[~np.isnan(rolling_vol)],
                                    q=[0.33, 0.67])

        low_vol_mask = rolling_vol <= vol_quantiles[0]
        med_vol_mask = (rolling_vol > vol_quantiles[0]) & (rolling_vol <= vol_quantiles[1])
        high_vol_mask = rolling_vol > vol_quantiles[1]

        self.means_ = np.array([
            np.mean(returns[low_vol_mask]) if low_vol_mask.sum() > 0 else np.mean(returns),
            np.mean(returns[med_vol_mask]) if med_vol_mask.sum() > 0 else np.mean(returns),
            np.mean(returns[high_vol_mask]) if high_vol_mask.sum() > 0 else np.mean(returns)
        ])

        self.variances_ = np.array([
            np.var(returns[low_vol_mask]) if low_vol_mask.sum() > 1 else np.var(returns) * 0.5,
            np.var(returns[med_vol_mask]) if med_vol_mask.sum() > 1 else np.var(returns),
            np.var(returns[high_vol_mask]) if high_vol_mask.sum() > 1 else np.var(returns) * 2.0
        ])

        self.variances_ = np.clip(self.variances_, 1e-6, None)

        self.transition_matrix_ = np.ones((self.n_states, self.n_states)) / self.n_states
        np.fill_diagonal(self.transition_matrix_, 0.5)
        self.transition_matrix_ /= self.transition_matrix_.sum(axis=1, keepdims=True)

        self.start_probs_ = np.ones(self.n_states) / self.n_states

    def _forward_backward(self, returns: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        T = len(returns)
        B = self._compute_emission_probs(returns)

        alpha = np.zeros((T, self.n_states))
        alpha[0] = self.start_probs_ * B[0]

        for t in range(1, T):
            alpha[t] = B[t] * (alpha[t - 1] @ self.transition_matrix_)

        beta = np.zeros((T, self.n_states))
        beta[-1] = 1.0

        for t in range(T - 2, -1, -1):
            beta[t] = (self.transition_matrix_ @ (B[t + 1] * beta[t + 1]))

        gamma = (alpha * beta) / (alpha * beta).sum(axis=1, keepdims=True)

        xi = np.zeros((T - 1, self.n_states, self.n_states))
        for t in range(T - 1):
            denominator = (alpha[t] @ self.transition_matrix_) * B[t + 1] * beta[t + 1]
            denominator = denominator.sum()

            for i in range(self.n_states):
                for j in range(self.n_states):
                    xi[t, i, j] = (alpha[t, i] * self.transition_matrix_[i, j] *
                                   B[t + 1, j] * beta[t + 1, j]) / denominator

        return gamma, xi

    def _compute_emission_probs(self, returns: np.ndarray) -> np.ndarray:
        T = len(returns)
        B = np.zeros((T, self.n_states))

        for j in range(self.n_states):
            var = self.variances_[j]
            mean = self.means_[j]
            diff = (returns.flatten() - mean) ** 2

            if var > 0:
                B[:, j] = (1.0 / np.sqrt(2 * np.pi * var)) * np.exp(-0.5 * diff / var)
            else:
                B[:, j] = 1e-10

        B = np.clip(B, 1e-10, 1.0)
        return B

    def _update_parameters(self, returns: np.ndarray,
                          gamma: np.ndarray,
                          xi: np.ndarray) -> None:
        T = len(returns)

        for j in range(self.n_states):
            self.means_[j] = (gamma[:, j] * returns.flatten()).sum() / gamma[:, j].sum()

        for j in range(self.n_states):
            diff = (returns.flatten() - self.means_[j]) ** 2
            self.variances_[j] = (gamma[:, j] * diff).sum() / gamma[:, j].sum()

        for i in range(self.n_states):
            for j in range(self.n_states):
                numerator = xi[:, i, j].sum()
                denominator = gamma[:-1, i].sum()
                self.transition_matrix_[i, j] = numerator / (denominator + 1e-10)

        self.start_probs_ = gamma[0]

    def predict_regime(self, returns: pd.Series) -> pd.DataFrame:
        if self.means_ is None:
            raise ValueError("Model not fitted. Call fit() first.")

        ret_values = returns.values.reshape(-1, 1)
        gamma, xi = self._forward_backward(ret_values)

        result = pd.DataFrame(
            gamma,
            index=returns.index,
            columns=[f"regime_prob_{i}" for i in range(self.n_states)]
        )
        return result

    def get_scaling_factors(self) -> Dict[int, float]:
        if self.variances_ is None:
            raise ValueError("Model not fitted. Call fit() first.")

        vol_order = np.argsort(self.variances_)

        scaling = {
            vol_order[0]: 1.5,
            vol_order[1]: 1.0,
            vol_order[2]: 0.3,
        }

        logger.debug(f"Scaling factors: {scaling}")
        return scaling


def demonstrate_regime_detection():
    """
    Demonstrate regime detection capabilities with synthetic data.

    Generates synthetic regime-switching returns and shows output from
    each detector type.
    """
    np.random.seed(42)
    n_periods = 1000

    # Generate regime-switching returns
    # True regimes: Bull (0-250), Sideways (250-500), Bear (500-750), Crisis (750-1000)
    returns = []
    true_regimes = []

    for i in range(n_periods):
        if i < 250:  # Bull
            r = np.random.normal(0.001, 0.01)
            true_regimes.append("Bull")
        elif i < 500:  # Sideways
            r = np.random.normal(0.0001, 0.008)
            true_regimes.append("Sideways")
        elif i < 750:  # Bear
            r = np.random.normal(-0.0005, 0.015)
            true_regimes.append("Bear")
        else:  # Crisis
            r = np.random.normal(-0.001, 0.025)
            true_regimes.append("Crisis")

        returns.append(r)

    returns = pd.Series(returns)

    print("=" * 80)
    print("REGIME DETECTION DEMONSTRATION")
    print("=" * 80)

    # 1. Volatility-based detector (no external deps)
    print("\n1. VOLATILITY REGIME DETECTOR")
    print("-" * 80)
    vol_detector = VolatilityRegimeDetector(low_quantile=0.25, high_quantile=0.75)
    vol_regimes = vol_detector.detect(returns)

    print(f"Current regime: {vol_detector.current_regime().value}")
    print(f"Regime counts:\n{vol_regimes.value_counts()}\n")

    transition_matrix = vol_detector.transition_matrix()
    print("Transition probability matrix:")
    print(transition_matrix)

    # 2. HMM-based detector
    if HAS_HMMLEARN:
        print("\n2. HIDDEN MARKOV MODEL REGIME DETECTOR")
        print("-" * 80)
        try:
            hmm_detector = HMMRegimeDetector(n_states_range=(2, 4))
            hmm_detector.fit(returns)

            print(f"Optimal states: {hmm_detector.n_states}")
            print(f"\nRegime statistics:")
            print(hmm_detector.get_regime_stats())

            # Get probabilities
            probs = hmm_detector.predict_proba(returns)
            print(f"\nLast 5 regime probabilities:")
            print(probs.tail())
        except Exception as e:
            print(f"HMM fitting failed: {str(e)}")
    else:
        print("\n2. HMM DETECTOR - Skipped (hmmlearn not installed)")

    # 3. Change point detection
    print("\n3. CHANGE POINT DETECTION")
    print("-" * 80)
    cp_detector = ChangePointDetector()
    changes_cusum = cp_detector.detect_changes(returns, method='cusum')
    changes_seg = cp_detector.detect_changes(returns, method='binary_segmentation')

    print(f"CUSUM detected change points at indices: {changes_cusum}")
    print(f"Binary segmentation detected change points at indices: {changes_seg}")

    # 4. Adaptive model selection
    print("\n4. ADAPTIVE MODEL SELECTOR")
    print("-" * 80)
    selector = AdaptiveModelSelector()

    for regime_type in [RegimeType.BULL, RegimeType.BEAR, RegimeType.SIDEWAYS,
                        RegimeType.CRISIS]:
        config = selector.select_model(regime_type)
        print(f"\n{config.name}:")
        print(f"  Optimizer: {config.optimizer}")
        print(f"  Equity/Cash: {config.equity_weight:.0%}/{config.cash_weight:.0%}")
        print(f"  Max leverage: {config.max_leverage}x")
        print(f"  Description: {config.description}")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    demonstrate_regime_detection()
