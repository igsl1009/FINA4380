"""
Regime Detection for Crypto Markets - Adapted from Hedge Fund Research.

Implements Hidden Markov Model (HMM) regime detection and momentum classification
for dynamic position sizing and strategy adaptation in crypto markets.

Classes:
    HMMRegimeDetector: Detects 3 market regimes (Low-Vol Accumulation, Trending, High-Vol Crisis)
    MomentumRegimeClassifier: Classifies momentum as trending vs choppy (Theme 9: WAVE)
    RegimeAdaptivePositionSizer: Combines regime detection with position sizing

Usage:
    from models.regime_detector import HMMRegimeDetector, RegimeAdaptivePositionSizer

    detector = HMMRegimeDetector(n_states=3, n_iter=50)
    detector.fit(returns)
    regimes = detector.predict_regime(returns)

    sizer = RegimeAdaptivePositionSizer(base_weight=1.0, regime_detector=detector)
    scaling = sizer.compute_scaling(returns)
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional, List
import logging
import warnings

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


class HMMRegimeDetector:
    """
    Hidden Markov Model for crypto market regime detection.

    Detects 3 regimes:
        - State 0: Low-Vol Accumulation (low vol, low returns)
        - State 1: Trending (moderate vol, positive returns)
        - State 2: High-Vol Crisis (high vol, sharp moves)

    Implementation notes:
        - Uses simplified Gaussian HMM with Baum-Welch EM algorithm
        - No external dependency on hmmlearn (numpy/scipy only)
        - Scalable for daily crypto data

    Parameters:
        n_states: Number of hidden states (default 3)
        n_iter: Number of EM iterations (default 50)
        random_state: For reproducibility (default 42)
    """

    def __init__(self, n_states: int = 3, n_iter: int = 50, random_state: int = 42):
        """Initialize HMM regime detector."""
        self.n_states = n_states
        self.n_iter = n_iter
        self.random_state = random_state
        np.random.seed(random_state)

        # Model parameters (learned during fit)
        self.means_: Optional[np.ndarray] = None
        self.variances_: Optional[np.ndarray] = None
        self.transition_matrix_: Optional[np.ndarray] = None
        self.start_probs_: Optional[np.ndarray] = None

        logger.info(f"Initialized HMMRegimeDetector with {n_states} states, {n_iter} EM iterations")

    def fit(self, returns: pd.Series) -> "HMMRegimeDetector":
        """
        Fit HMM to return data using EM algorithm (Baum-Welch).

        Simplified approach using rolling windows and k-means clustering:
        1. Initialize means using quantile-based clustering on (mean, volatility)
        2. Initialize variances from rolling std
        3. Iterate EM: E-step (forward-backward), M-step (update params)

        Args:
            returns: pd.Series of log returns

        Returns:
            self
        """
        ret_values = returns.values.reshape(-1, 1)
        n = len(ret_values)

        logger.info(f"Fitting HMM to {n} observations")

        # Initialize parameters
        self._initialize_parameters(ret_values)

        # EM algorithm
        for iteration in range(self.n_iter):
            # E-step: compute forward-backward probabilities
            gamma, xi = self._forward_backward(ret_values)

            # M-step: update parameters
            self._update_parameters(ret_values, gamma, xi)

            if (iteration + 1) % 10 == 0:
                logger.debug(f"EM iteration {iteration + 1}/{self.n_iter} complete")

        logger.info("HMM fitting complete")
        return self

    def _initialize_parameters(self, returns: np.ndarray) -> None:
        """
        Initialize HMM parameters using quantile-based approach.

        Uses rolling statistics and quantile clustering to identify regimes by volatility.
        No external dependencies - pure numpy implementation.
        """
        window = max(20, len(returns) // 10)

        # Compute rolling volatility
        rolling_vol = pd.Series(returns.flatten()).rolling(window).std().values
        rolling_vol[np.isnan(rolling_vol)] = np.std(returns)

        # Compute rolling mean
        rolling_mean = pd.Series(returns.flatten()).rolling(window).mean().values
        rolling_mean[np.isnan(rolling_mean)] = np.mean(returns)

        # Use quantile-based clustering on volatility to initialize states
        vol_quantiles = np.quantile(rolling_vol[~np.isnan(rolling_vol)],
                                    q=[0.33, 0.67])

        # Initialize means based on volatility regimes
        low_vol_mask = rolling_vol <= vol_quantiles[0]
        med_vol_mask = (rolling_vol > vol_quantiles[0]) & (rolling_vol <= vol_quantiles[1])
        high_vol_mask = rolling_vol > vol_quantiles[1]

        self.means_ = np.array([
            np.mean(returns[low_vol_mask]) if low_vol_mask.sum() > 0 else np.mean(returns),
            np.mean(returns[med_vol_mask]) if med_vol_mask.sum() > 0 else np.mean(returns),
            np.mean(returns[high_vol_mask]) if high_vol_mask.sum() > 0 else np.mean(returns)
        ])

        # Initialize variances based on volatility regimes
        self.variances_ = np.array([
            np.var(returns[low_vol_mask]) if low_vol_mask.sum() > 1 else np.var(returns) * 0.5,
            np.var(returns[med_vol_mask]) if med_vol_mask.sum() > 1 else np.var(returns),
            np.var(returns[high_vol_mask]) if high_vol_mask.sum() > 1 else np.var(returns) * 2.0
        ])

        # Ensure non-zero variances
        self.variances_ = np.clip(self.variances_, 1e-6, None)

        # Initialize transition matrix (uniform with slight self-preference)
        self.transition_matrix_ = np.ones((self.n_states, self.n_states)) / self.n_states
        np.fill_diagonal(self.transition_matrix_, 0.5)
        self.transition_matrix_ /= self.transition_matrix_.sum(axis=1, keepdims=True)

        # Initialize start probabilities (uniform)
        self.start_probs_ = np.ones(self.n_states) / self.n_states

        logger.debug(f"Initial means: {self.means_}, variances: {self.variances_}")

    def _forward_backward(self, returns: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Forward-backward algorithm for E-step.

        Returns:
            gamma: State occupation probabilities [T, n_states]
            xi: State transition probabilities [T-1, n_states, n_states]
        """
        T = len(returns)

        # Compute emission probabilities
        B = self._compute_emission_probs(returns)  # [T, n_states]

        # Forward pass
        alpha = np.zeros((T, self.n_states))
        alpha[0] = self.start_probs_ * B[0]

        for t in range(1, T):
            alpha[t] = B[t] * (alpha[t - 1] @ self.transition_matrix_)

        # Backward pass
        beta = np.zeros((T, self.n_states))
        beta[-1] = 1.0

        for t in range(T - 2, -1, -1):
            beta[t] = (self.transition_matrix_ @ (B[t + 1] * beta[t + 1]))

        # Compute gamma (state probabilities)
        gamma = (alpha * beta) / (alpha * beta).sum(axis=1, keepdims=True)

        # Compute xi (transition probabilities)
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
        """Compute Gaussian emission probabilities."""
        T = len(returns)
        B = np.zeros((T, self.n_states))

        for j in range(self.n_states):
            # Gaussian PDF: (1 / sqrt(2*pi*var)) * exp(-0.5 * (x - mu)^2 / var)
            var = self.variances_[j]
            mean = self.means_[j]
            diff = (returns.flatten() - mean) ** 2

            if var > 0:
                B[:, j] = (1.0 / np.sqrt(2 * np.pi * var)) * np.exp(-0.5 * diff / var)
            else:
                B[:, j] = 1e-10

        # Avoid underflow
        B = np.clip(B, 1e-10, 1.0)
        return B

    def _update_parameters(self, returns: np.ndarray,
                          gamma: np.ndarray,
                          xi: np.ndarray) -> None:
        """
        M-step: Update HMM parameters based on expected statistics.

        Args:
            returns: Return observations
            gamma: State occupation probabilities
            xi: State transition probabilities
        """
        T = len(returns)

        # Update means
        for j in range(self.n_states):
            self.means_[j] = (gamma[:, j] * returns.flatten()).sum() / gamma[:, j].sum()

        # Update variances
        for j in range(self.n_states):
            diff = (returns.flatten() - self.means_[j]) ** 2
            self.variances_[j] = (gamma[:, j] * diff).sum() / gamma[:, j].sum()

        # Update transition matrix
        for i in range(self.n_states):
            for j in range(self.n_states):
                numerator = xi[:, i, j].sum()
                denominator = gamma[:-1, i].sum()
                self.transition_matrix_[i, j] = numerator / (denominator + 1e-10)

        # Update start probabilities
        self.start_probs_ = gamma[0]

    def predict_regime(self, returns: pd.Series) -> pd.DataFrame:
        """
        Predict regime probabilities for each time point.

        Args:
            returns: pd.Series of log returns

        Returns:
            pd.DataFrame with columns [P_low_vol, P_med_vol, P_high_vol]
            representing probability of each regime at each time
        """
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
        """
        Get position scaling factors per regime.

        Scaling based on volatility regime:
            - Low-vol (state 0): scale = 1.5 (aggressive)
            - Med-vol (state 1): scale = 1.0 (neutral)
            - High-vol (state 2): scale = 0.3 (defensive)

        Returns:
            Dict mapping state index to scaling factor
        """
        if self.variances_ is None:
            raise ValueError("Model not fitted. Call fit() first.")

        # Sort by volatility
        vol_order = np.argsort(self.variances_)

        scaling = {
            vol_order[0]: 1.5,  # Low vol
            vol_order[1]: 1.0,  # Medium vol
            vol_order[2]: 0.3,  # High vol
        }

        logger.debug(f"Scaling factors: {scaling}")
        return scaling


class MomentumRegimeClassifier:
    """
    Classifies market momentum regime as trending, mean-reverting, or random walk.

    Based on Theme 9 (WAVE model) from hedge fund research.
    Uses Hurst exponent and autocorrelation consistency to identify market dynamics.

    Regimes:
        - Trending: H > 0.55 and positive autocorrelation
        - Mean-Reverting: H < 0.45 and negative autocorrelation
        - Random Walk: else
    """

    def __init__(self, random_state: int = 42):
        """Initialize momentum regime classifier."""
        self.random_state = random_state
        logger.info("Initialized MomentumRegimeClassifier")

    def classify(self, returns: pd.Series,
                windows: Optional[List[int]] = None) -> pd.DataFrame:
        """
        Classify momentum regime using Hurst exponent and autocorrelation.

        Args:
            returns: pd.Series of log returns
            windows: Window sizes for analysis (default [10, 20, 50])

        Returns:
            pd.DataFrame with columns:
                - regime: 'Trending', 'Mean-Reverting', or 'Random'
                - hurst_exponent: Hurst exponent value
                - autocorr_lag1: First-lag autocorrelation
                - confidence: Confidence score [0, 1]
        """
        if windows is None:
            windows = [10, 20, 50]

        result = pd.DataFrame(index=returns.index)

        # Compute Hurst exponent
        hurst = self._compute_hurst_exponent(returns, window=windows[1])
        result['hurst_exponent'] = hurst

        # Compute autocorrelation at lag 1
        autocorr = returns.rolling(windows[1]).apply(
            lambda x: x.autocorr(lag=1) if len(x) > 1 else np.nan
        )
        result['autocorr_lag1'] = autocorr

        # Classify regimes
        regimes = []
        confidences = []

        for i in range(len(returns)):
            h = hurst.iloc[i]
            ac = autocorr.iloc[i]

            if pd.isna(h) or pd.isna(ac):
                regimes.append('Random')
                confidences.append(0.0)
                continue

            # Trending regime
            if h > 0.55 and ac > 0.1:
                regimes.append('Trending')
                confidence = min((h - 0.55) * 2, 1.0) * min((ac + 0.5) * 1.5, 1.0)

            # Mean-reverting regime
            elif h < 0.45 and ac < -0.05:
                regimes.append('Mean-Reverting')
                confidence = min((0.45 - h) * 2, 1.0) * min((-ac) * 1.5, 1.0)

            # Random walk
            else:
                regimes.append('Random')
                distance_to_mean = min(abs(h - 0.5), abs(ac))
                confidence = max(0.0, 1.0 - distance_to_mean * 2)

            confidences.append(confidence)

        result['regime'] = regimes
        result['confidence'] = confidences

        return result

    def _compute_hurst_exponent(self, returns: pd.Series,
                               window: int = 20) -> pd.Series:
        """
        Compute rolling Hurst exponent (H).

        H > 0.5: Trending (momentum)
        H = 0.5: Random walk
        H < 0.5: Mean-reverting (antipersistent)

        Uses rescaled range analysis.
        """
        def hurst_rs(series):
            """Rescaled range analysis for a single window."""
            if len(series) < 4:
                return np.nan

            y = np.cumsum(series - series.mean())
            r = np.max(y) - np.min(y)
            s = np.std(series, ddof=1)

            if s == 0:
                return np.nan

            rs = r / s
            h = np.log(rs) / np.log(len(series))
            return h

        hurst = returns.rolling(window).apply(hurst_rs, raw=False)
        return hurst


class RegimeAdaptivePositionSizer:
    """
    Combines HMM regime detection and momentum classification for dynamic position sizing.

    Adapts position scale based on:
        1. Market regime (low-vol, medium-vol, high-vol)
        2. Momentum regime (trending, mean-reverting, random)

    Scaling matrix:
        - Low-vol + Trending: 1.5 (aggressive accumulation)
        - Low-vol + Random: 1.0 (neutral)
        - Low-vol + Mean-Reverting: 0.8 (slight reduction)
        - Med-vol + Trending: 1.2 (strong trend following)
        - Med-vol + Random: 1.0 (neutral)
        - Med-vol + Mean-Reverting: 0.5 (conservative)
        - High-vol + Any: 0.3 (defensive)

    Parameters:
        base_weight: Base position weight (default 1.0)
        regime_detector: HMMRegimeDetector instance
        momentum_classifier: MomentumRegimeClassifier instance
    """

    def __init__(self,
                 base_weight: float = 1.0,
                 regime_detector: Optional[HMMRegimeDetector] = None,
                 momentum_classifier: Optional[MomentumRegimeClassifier] = None):
        """Initialize position sizer."""
        self.base_weight = base_weight
        self.regime_detector = regime_detector or HMMRegimeDetector()
        self.momentum_classifier = momentum_classifier or MomentumRegimeClassifier()

        logger.info(f"Initialized RegimeAdaptivePositionSizer with base_weight={base_weight}")

    def compute_scaling(self, returns: pd.Series) -> pd.Series:
        """
        Compute time-varying position scaling factors.

        Combines regime probabilities and momentum regime into single scaling factor.

        Args:
            returns: pd.Series of log returns

        Returns:
            pd.Series of scaling factors [0, 1.5] with same index as returns
        """
        # Get regime probabilities
        regime_probs = self.regime_detector.predict_regime(returns)

        # Get momentum classification
        momentum_regime = self.momentum_classifier.classify(returns)

        # Define scaling matrix
        scaling_map = {
            ('Low-Vol', 'Trending'): 1.5,
            ('Low-Vol', 'Random'): 1.0,
            ('Low-Vol', 'Mean-Reverting'): 0.8,
            ('Med-Vol', 'Trending'): 1.2,
            ('Med-Vol', 'Random'): 1.0,
            ('Med-Vol', 'Mean-Reverting'): 0.5,
            ('High-Vol', 'Trending'): 0.3,
            ('High-Vol', 'Random'): 0.3,
            ('High-Vol', 'Mean-Reverting'): 0.3,
        }

        scaling_factors = []

        for i in range(len(returns)):
            # Determine dominant volatility regime
            probs = regime_probs.iloc[i]
            dominant_state = probs.idxmax()

            # Map state index to regime name
            state_idx = int(dominant_state.split('_')[-1])
            vol_regimes = ['Low-Vol', 'Med-Vol', 'High-Vol']
            vol_regime = vol_regimes[min(state_idx, 2)]

            # Get momentum regime
            mom_regime = momentum_regime['regime'].iloc[i]

            # Get scaling factor
            scale = scaling_map.get((vol_regime, mom_regime), 1.0)
            scaling_factors.append(scale * self.base_weight)

        return pd.Series(scaling_factors, index=returns.index, name='scaling_factor')

    def get_regime_features(self, returns: pd.Series) -> pd.DataFrame:
        """
        Extract all regime features for use in ML pipeline.

        Args:
            returns: pd.Series of log returns

        Returns:
            pd.DataFrame with 8 features:
                - regime_prob_0, 1, 2: Probability of each HMM state
                - hurst_exponent: Hurst exponent
                - autocorr_lag1: First-lag autocorrelation
                - momentum_regime: Categorical (Trending=1, Random=0, Mean-Reverting=-1)
                - scaling_factor: Computed scaling factor
        """
        # Get HMM regime probabilities
        regime_probs = self.regime_detector.predict_regime(returns)

        # Get momentum regime classification
        momentum_regime = self.momentum_classifier.classify(returns)

        # Compute scaling factors
        scaling = self.compute_scaling(returns)

        # Combine features
        features = regime_probs.copy()
        features['hurst_exponent'] = momentum_regime['hurst_exponent']
        features['autocorr_lag1'] = momentum_regime['autocorr_lag1']

        # Encode momentum regime as numeric
        mom_encoding = {
            'Trending': 1,
            'Random': 0,
            'Mean-Reverting': -1
        }
        features['momentum_regime'] = momentum_regime['regime'].map(mom_encoding)
        features['scaling_factor'] = scaling

        logger.info(f"Extracted regime features: {list(features.columns)}")

        return features
