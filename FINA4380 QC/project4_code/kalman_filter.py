"""
Kalman Filter implementation for dynamic hedge ratio estimation.

Implements a Kalman filter from scratch (no external filter libraries)
for state-space modeling of cointegrated pairs.
"""

import logging
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.linalg import block_diag

logger = logging.getLogger(__name__)


class KalmanFilter:
    """
    Kalman Filter for dynamic hedge ratio estimation in pairs trading.

    State-space model:
        State equation: x_t = F @ x_{t-1} + w_t,  w_t ~ N(0, Q)
        Observation: y_t = H @ x_t + v_t,         v_t ~ N(0, R)

    For pairs trading:
        x_t = [beta_t, alpha_t]  (hedge ratio and intercept)
        y_t = spread_t
    """

    def __init__(
        self,
        initial_state: Optional[np.ndarray] = None,
        initial_covariance: Optional[np.ndarray] = None,
        process_noise: float = 1e-4,
        measurement_noise: float = 1.0,
        state_dim: int = 1,
    ):
        """
        Initialize Kalman Filter.

        Args:
            initial_state: Initial state vector [beta, alpha, ...]
            initial_covariance: Initial state covariance matrix
            process_noise: Process noise variance (Q)
            measurement_noise: Measurement noise variance (R)
            state_dim: Dimension of state vector (1 for beta only, 2 for beta+alpha)
        """
        self.state_dim = state_dim
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise

        # State transition matrix (random walk for each state component)
        self.F = np.eye(state_dim)

        # Observation matrix
        self.H = np.ones((1, state_dim))

        # Process noise covariance
        self.Q = process_noise * np.eye(state_dim)

        # Measurement noise variance
        self.R = np.array([[measurement_noise]])

        # Initialize state
        if initial_state is None:
            self.x = np.zeros(state_dim)
        else:
            self.x = initial_state.copy()

        # Initialize covariance
        if initial_covariance is None:
            self.P = np.eye(state_dim)
        else:
            self.P = initial_covariance.copy()

        # Storage for history
        self.state_history = []
        self.covariance_history = []
        self.innovation_history = []
        self.kalman_gain_history = []
        self.prediction_history = []
        self.residual_history = []

    def predict(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prediction step.

        Returns:
            Predicted state and predicted covariance
        """
        # Predict state: x_predicted = F @ x
        x_predicted = self.F @ self.x

        # Predict covariance: P_predicted = F @ P @ F^T + Q
        P_predicted = self.F @ self.P @ self.F.T + self.Q

        return x_predicted, P_predicted

    def update(
        self,
        observation: float,
        x_predicted: np.ndarray,
        P_predicted: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray]:
        """
        Update step given new observation.

        Args:
            observation: New observation (scalar)
            x_predicted: Predicted state
            P_predicted: Predicted covariance

        Returns:
            Updated state, updated covariance, innovation, Kalman gain
        """
        # Innovation (measurement residual)
        y_pred = self.H @ x_predicted
        innovation = observation - y_pred

        # Innovation covariance: S = H @ P @ H^T + R
        S = self.H @ P_predicted @ self.H.T + self.R
        S_val = S[0, 0] if isinstance(S, np.ndarray) else S

        if S_val != 0:
            S_inv = 1.0 / S_val
        else:
            S_inv = 0

        # Kalman gain: K = P @ H^T @ S^{-1}
        K = P_predicted @ self.H.T * S_inv

        # Update state: x = x_predicted + K @ innovation
        x_updated = x_predicted + K.flatten() * innovation

        # Update covariance: P = (I - K @ H) @ P_predicted
        P_updated = (np.eye(self.state_dim) - K @ self.H) @ P_predicted

        return x_updated, P_updated, innovation, K.flatten()

    def filter_sequence(
        self,
        observations: np.ndarray,
        return_predictions: bool = False,
    ) -> Dict:
        """
        Apply Kalman filter to entire sequence of observations.

        Args:
            observations: Array of observations
            return_predictions: Whether to return one-step-ahead predictions

        Returns:
            Dictionary with filtered states, covariances, etc.
        """
        n_obs = len(observations)

        # Storage
        states = np.zeros((n_obs, self.state_dim))
        covariances = np.zeros((n_obs, self.state_dim, self.state_dim))
        innovations = np.zeros(n_obs)
        kalman_gains = np.zeros((n_obs, self.state_dim))
        predictions = np.zeros(n_obs)

        for i, obs in enumerate(observations):
            # Predict
            x_pred, P_pred = self.predict()
            y_pred = (self.H @ x_pred)[0]
            predictions[i] = y_pred

            # Update
            self.x, self.P, innov, K = self.update(obs, x_pred, P_pred)

            # Store
            states[i] = self.x
            covariances[i] = self.P
            innovations[i] = innov
            kalman_gains[i] = K

        return {
            "states": states,
            "covariances": covariances,
            "innovations": innovations,
            "kalman_gains": kalman_gains,
            "predictions": predictions if return_predictions else None,
        }

    def filter_sequence_online(self, observations: np.ndarray) -> Dict:
        """
        Apply Kalman filter in online fashion (updating internal state).

        Args:
            observations: Array of observations

        Returns:
            Dictionary with results
        """
        return self.filter_sequence(observations, return_predictions=True)

    def rts_smoother(
        self,
        observations: np.ndarray,
    ) -> Dict:
        """
        Rauch-Tuch-Striebel (RTS) smoother for smoothed state estimates.

        Args:
            observations: Array of observations

        Returns:
            Dictionary with smoothed states and covariances
        """
        # First pass: forward filter
        n_obs = len(observations)
        states_f = np.zeros((n_obs, self.state_dim))
        covariances_f = np.zeros((n_obs, self.state_dim, self.state_dim))

        for i, obs in enumerate(observations):
            x_pred, P_pred = self.predict()
            self.x, self.P, _, _ = self.update(obs, x_pred, P_pred)
            states_f[i] = self.x
            covariances_f[i] = self.P

        # Backward pass: smoothing
        states_s = np.zeros((n_obs, self.state_dim))
        covariances_s = np.zeros((n_obs, self.state_dim, self.state_dim))

        # Initialize with last filtered state
        states_s[-1] = states_f[-1]
        covariances_s[-1] = covariances_f[-1]

        # Backward recursion
        for i in range(n_obs - 2, -1, -1):
            # Predict next state
            x_pred = self.F @ states_f[i]
            P_pred = self.F @ covariances_f[i] @ self.F.T + self.Q

            # Smoother gain
            P_pred_inv = np.linalg.inv(P_pred) if np.linalg.det(P_pred) != 0 else np.linalg.pinv(P_pred)
            C = covariances_f[i] @ self.F.T @ P_pred_inv

            # Smoothed state and covariance
            states_s[i] = states_f[i] + C @ (states_s[i + 1] - x_pred)
            covariances_s[i] = covariances_f[i] + C @ (covariances_s[i + 1] - P_pred) @ C.T

        return {
            "states": states_s,
            "covariances": covariances_s,
            "states_filtered": states_f,
            "covariances_filtered": covariances_f,
        }

    def reset(self) -> None:
        """Reset filter to initial state."""
        self.x = np.zeros(self.state_dim)
        self.P = np.eye(self.state_dim)
        self.state_history = []
        self.covariance_history = []
        self.innovation_history = []
        self.kalman_gain_history = []


class RollingOLS:
    """Rolling OLS for comparison with Kalman filter."""

    def __init__(self, window: int = 60):
        """
        Initialize rolling OLS.

        Args:
            window: Window size for rolling regression
        """
        self.window = window

    def fit(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """
        Fit rolling OLS regression.

        Args:
            X: Feature matrix (n_samples, n_features)
            y: Target vector (n_samples,)

        Returns:
            Dictionary with rolling coefficients and residuals
        """
        n_samples = len(y)
        n_features = X.shape[1] if X.ndim > 1 else 1

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        # Pad with NaN for incomplete windows
        coeffs = np.full((n_samples, n_features), np.nan)
        residuals = np.full(n_samples, np.nan)
        r_squared = np.full(n_samples, np.nan)

        for i in range(self.window, n_samples):
            X_window = X[i - self.window : i]
            y_window = y[i - self.window : i]

            # Add constant
            X_window_const = np.column_stack([np.ones(len(X_window)), X_window])

            # Solve least squares
            try:
                coef = np.linalg.lstsq(X_window_const, y_window, rcond=None)[0]
                y_pred = X_window_const @ coef
                residuals[i] = y_window[-1] - (coef[0] + coef[1] * X_window[-1, 0])
                coeffs[i, :] = coef[1:]  # Exclude constant

                # Calculate R-squared
                ss_res = np.sum((y_window - y_pred) ** 2)
                ss_tot = np.sum((y_window - np.mean(y_window)) ** 2)
                r_squared[i] = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

            except np.linalg.LinAlgError:
                continue

        return {
            "coefficients": coeffs,
            "residuals": residuals,
            "r_squared": r_squared,
        }


class ExponentialWeightedOLS:
    """Exponentially weighted OLS for time decay."""

    def __init__(self, half_life: int = 60):
        """
        Initialize EWOLS.

        Args:
            half_life: Half-life of exponential decay in periods
        """
        self.half_life = half_life
        self.lambda_decay = np.exp(-np.log(2) / half_life)

    def fit(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """
        Fit exponentially weighted OLS.

        Args:
            X: Feature matrix
            y: Target vector

        Returns:
            Dictionary with coefficients and predictions
        """
        n_samples = len(y)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        coeffs = np.full((n_samples, X.shape[1]), np.nan)
        predictions = np.full(n_samples, np.nan)
        residuals = np.full(n_samples, np.nan)

        # Compute exponential weights
        weights = self.lambda_decay ** np.arange(n_samples)[::-1]
        weights = weights / np.sum(weights)

        # Fit weighted regression at each point
        for i in range(1, n_samples):
            w = weights[:i] / np.sum(weights[:i])

            X_window = X[:i]
            y_window = y[:i]

            # Weighted least squares
            W = np.diag(np.sqrt(w))
            X_weighted = W @ np.column_stack([np.ones(i), X_window])
            y_weighted = W @ y_window

            try:
                coef = np.linalg.lstsq(X_weighted, y_weighted, rcond=None)[0]
                coeffs[i, :] = coef[1:]
                predictions[i] = coef[0] + coef[1] * X_window[-1, 0]
                residuals[i] = y_window[-1] - predictions[i]
            except np.linalg.LinAlgError:
                continue

        return {
            "coefficients": coeffs,
            "predictions": predictions,
            "residuals": residuals,
        }
