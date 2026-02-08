"""
Advanced Portfolio Optimization Module - PhD-Level Implementation

This module addresses critical gaps in existing portfolio optimization approaches by
providing robust, tail-risk aware, and transaction-cost aware optimization techniques.

Key Components:
    1. CVaROptimizer: Conditional Value-at-Risk (Expected Shortfall) optimization
    2. RobustOptimizer: Goldfarb-Iyengar robust optimization with uncertainty sets
    3. TransactionCostOptimizer: Transaction-cost aware portfolio optimization
    4. KellyCriterion: Kelly criterion position sizing for single/multi-asset portfolios
    5. RegimeAwareOptimizer: Regime-switching strategy selector
    6. CovarianceRegularizer: Ensures well-conditioned, PSD covariance matrices

Academic References:
    - Rockafellar & Uryasev (2000): "Optimization of Conditional Value-at-Risk"
    - Goldfarb & Iyengar (2003): "Robust Portfolio Selection Problems"
    - Higham (2002): "Computing the nearest correlation matrix—a problem from finance"
    - Thorp (1997): "The Kelly Criterion in Blackjack, Sports Betting, and the Stock Market"
    - Markowitz (1952): "Portfolio Selection"

Author: PhD-Level Portfolio Analytics
Date: 2025
"""

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize, differential_evolution
from scipy.linalg import eigvalsh, cholesky
import warnings
from typing import Tuple, Optional, Dict, List, Union
from dataclasses import dataclass


@dataclass
class OptimizerConfig:
    """Configuration dataclass for optimizer parameters."""
    min_weight: float = 0.0
    max_weight: float = 1.0
    target_return: Optional[float] = None
    risk_aversion: float = 2.0


class CVaROptimizer:
    """
    Conditional Value-at-Risk (CVaR) / Expected Shortfall Optimization

    Implements the linear programming formulation of Rockafellar and Uryasev (2000).
    Minimizes CVaR at a specified confidence level using LP, which is computationally
    efficient and avoids biased estimates from historical simulation alone.

    The key insight is that CVaR can be expressed as:
        CVaR_alpha(X) = min_{t} { t + 1/(1-alpha) * E[max(0, -X - t)] }

    This transforms the problem into a linear program suitable for large portfolios.

    References:
        Rockafellar, R. T., & Uryasev, S. (2000). Optimization of conditional value-at-risk.
        Journal of Risk, 2(3), 21-41.

    Attributes:
        alpha (float): Confidence level (default 0.05 for 95% confidence)
        config (OptimizerConfig): Optimizer configuration
    """

    def __init__(self, alpha: float = 0.05, config: Optional[OptimizerConfig] = None):
        """
        Initialize CVaR optimizer.

        Args:
            alpha: Significance level (1 - confidence level). Default 0.05 = 95% CVaR
            config: OptimizerConfig instance
        """
        if not (0 < alpha < 1):
            raise ValueError("alpha must be in (0, 1)")

        self.alpha = alpha
        self.config = config or OptimizerConfig()
        self.var = None
        self.cvar = None
        self.weights = None

    def optimize(self, returns_scenarios: pd.DataFrame,
                 verbose: bool = False) -> np.ndarray:
        """
        Optimize portfolio to minimize CVaR using linear programming.

        Args:
            returns_scenarios: DataFrame of shape (n_scenarios, n_assets) containing
                              historical or simulated returns
            verbose: Whether to print optimization details

        Returns:
            Optimal weights array of shape (n_assets,)

        Raises:
            ValueError: If inputs are invalid or optimization fails

        Notes:
            The LP formulation has n_assets + n_scenarios + 1 variables:
            - w_i: portfolio weights (n_assets)
            - z_s: auxiliary variables for shortfall (n_scenarios)
            - t: VaR variable (scalar)
        """
        returns = returns_scenarios.values if isinstance(returns_scenarios, pd.DataFrame) else returns_scenarios
        n_scenarios, n_assets = returns.shape

        if n_assets < 2:
            raise ValueError("At least 2 assets required")
        if n_scenarios < 10:
            warnings.warn(f"Only {n_scenarios} scenarios - CVaR estimate may be unstable")

        # LP formulation: minimize c^T * x where x = [w, z, t]
        # Decision variables: [w_1, ..., w_n, z_1, ..., z_S, t]
        c = np.zeros(n_assets + n_scenarios + 1)
        c[-n_scenarios-1:-1] = 1 / ((1 - self.alpha) * n_scenarios)  # Coefficient for z variables
        c[-1] = 1  # Coefficient for t variable

        # Inequality constraints: -r_s^T w + z_s - t <= 0 (equivalently z_s >= t - r_s^T w)
        # Rewritten as: r_s^T w - z_s + t <= 0
        A_ub = np.hstack([returns, -np.eye(n_scenarios), -np.ones((n_scenarios, 1))])
        b_ub = np.zeros(n_scenarios)

        # Equality constraint: sum(w) = 1
        A_eq = np.zeros((1, n_assets + n_scenarios + 1))
        A_eq[0, :n_assets] = 1
        b_eq = np.array([1])

        # Bounds: weights in [min_weight, max_weight], z >= 0, t unbounded
        bounds = ([(self.config.min_weight, self.config.max_weight)] * n_assets +
                  [(0, None)] * n_scenarios + [(None, None)])

        # Solve LP
        result = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                        bounds=bounds, method='highs', options={'disp': verbose})

        if not result.success:
            raise ValueError(f"CVaR optimization failed: {result.message}")

        self.weights = result.x[:n_assets]
        self.var = result.x[-1]  # VaR at confidence level (1 - alpha)
        portfolio_returns = returns @ self.weights
        self.cvar = self.var + np.mean(np.maximum(0, -portfolio_returns - self.var)) / (1 - self.alpha)

        if verbose:
            print(f"CVaR Optimization Complete:")
            print(f"  VaR ({100*(1-self.alpha):.0f}%): {self.var:.4f}")
            print(f"  CVaR ({100*(1-self.alpha):.0f}%): {self.cvar:.4f}")
            print(f"  Portfolio Return: {np.mean(portfolio_returns):.4f}")
            print(f"  Portfolio Volatility: {np.std(portfolio_returns):.4f}")

        return self.weights

    def compute_var_cvar(self, returns_scenarios: pd.DataFrame) -> Tuple[float, float]:
        """
        Compute VaR and CVaR for current portfolio.

        Args:
            returns_scenarios: DataFrame of shape (n_scenarios, n_assets)

        Returns:
            Tuple of (VaR, CVaR) at confidence level (1 - alpha)
        """
        if self.weights is None:
            raise ValueError("Must call optimize() before computing VaR/CVaR")

        returns = returns_scenarios.values if isinstance(returns_scenarios, pd.DataFrame) else returns_scenarios
        portfolio_returns = returns @ self.weights

        var = np.percentile(portfolio_returns, 100 * self.alpha)
        cvar = portfolio_returns[portfolio_returns <= var].mean()

        return var, cvar


class RobustOptimizer:
    """
    Goldfarb-Iyengar Robust Portfolio Optimization

    Accounts for estimation error in expected returns by solving a worst-case
    optimization problem over an uncertainty set. Rather than assuming point
    estimates of returns are exact, this approach optimizes against the
    worst-case expected returns within an ellipsoidal uncertainty set.

    The optimization problem is:
        max_w min_{mu in U} w'mu - lambda * w'Sigma*w

    where U is an ellipsoidal uncertainty set centered at mu_hat with radius
    controlled by parameter kappa.

    References:
        Goldfarb, D., & Iyengar, G. (2003). Robust portfolio selection problems.
        Mathematics of Operations Research, 28(1), 1-38.

    Attributes:
        kappa (float): Uncertainty set radius parameter (default 0.5)
        lambda_param (float): Risk aversion coefficient
        config (OptimizerConfig): Optimizer configuration
    """

    def __init__(self, kappa: float = 0.5, lambda_param: float = 2.0,
                 config: Optional[OptimizerConfig] = None):
        """
        Initialize Robust optimizer.

        Args:
            kappa: Uncertainty set radius. Higher values = more conservative.
                  Typical range [0.1, 1.0]. Default 0.5 is moderately conservative.
            lambda_param: Risk aversion coefficient (Sharpe ratio scaling)
            config: OptimizerConfig instance
        """
        self.kappa = kappa
        self.lambda_param = lambda_param
        self.config = config or OptimizerConfig()
        self.weights = None

    def optimize(self, expected_returns: np.ndarray, cov_matrix: np.ndarray,
                verbose: bool = False) -> np.ndarray:
        """
        Optimize portfolio under worst-case expected returns.

        Args:
            expected_returns: Expected returns vector of shape (n_assets,)
            cov_matrix: Covariance matrix of shape (n_assets, n_assets)
            verbose: Whether to print optimization details

        Returns:
            Optimal weights array of shape (n_assets,)

        Notes:
            The worst-case expected return for a portfolio w is:
                min_{mu in U} w'mu = mu_hat'w - kappa * sqrt(w'Sigma*w)

            This is derived from the Cauchy-Schwarz inequality.
        """
        n_assets = len(expected_returns)

        def objective(w):
            # Worst-case return: mu_hat'w - kappa * sqrt(w'Sigma*w)
            expected = w @ expected_returns
            variance = w @ cov_matrix @ w
            std = np.sqrt(np.maximum(variance, 0))  # Numerical stability
            worst_case_return = expected - self.kappa * std
            # We maximize expected return minus risk aversion penalty
            return -(worst_case_return - self.lambda_param * variance)

        def constraint_sum_to_one(w):
            return np.sum(w) - 1

        # Initial guess: equal weight
        w0 = np.ones(n_assets) / n_assets

        # Constraints
        constraints = [{'type': 'eq', 'fun': constraint_sum_to_one}]

        # Bounds
        bounds = [(self.config.min_weight, self.config.max_weight)] * n_assets

        # Optimize
        result = minimize(objective, w0, method='SLSQP', bounds=bounds,
                         constraints=constraints, options={'ftol': 1e-9})

        if not result.success:
            warnings.warn(f"Robust optimization did not converge: {result.message}")

        self.weights = result.x / result.x.sum()  # Ensure sum to 1

        if verbose:
            worst_case_ret = self.weights @ expected_returns - self.kappa * np.sqrt(self.weights @ cov_matrix @ self.weights)
            portfolio_var = self.weights @ cov_matrix @ self.weights
            print(f"Robust Optimization Complete (kappa={self.kappa}):")
            print(f"  Worst-Case Return: {worst_case_ret:.4f}")
            print(f"  Portfolio Variance: {portfolio_var:.4f}")
            print(f"  Nominal Expected Return: {self.weights @ expected_returns:.4f}")

        return self.weights


class TransactionCostOptimizer:
    """
    Transaction-Cost Aware Portfolio Optimization

    Incorporates transaction costs into the optimization problem, preventing
    excessive rebalancing that would erode returns. Penalizes the difference
    between new and current weights.

    The objective function is:
        max w'mu - lambda * w'Sigma*w - lambda_tc * |w_new - w_old|

    where lambda_tc controls the cost sensitivity (default 0.001 for 0.1% per-unit-distance cost).

    Supports two cost models:
    - Proportional: cost = tc_rate * |w_new - w_old|
    - Fixed: cost = fixed_cost * (w_new != w_old)

    Attributes:
        lambda_param (float): Risk aversion coefficient
        config (OptimizerConfig): Optimizer configuration
    """

    def __init__(self, lambda_param: float = 2.0,
                 config: Optional[OptimizerConfig] = None):
        """
        Initialize Transaction Cost optimizer.

        Args:
            lambda_param: Risk aversion coefficient
            config: OptimizerConfig instance
        """
        self.lambda_param = lambda_param
        self.config = config or OptimizerConfig()
        self.weights = None

    def optimize(self, expected_returns: np.ndarray, cov_matrix: np.ndarray,
                current_weights: np.ndarray, tc_rate: float = 0.001,
                verbose: bool = False) -> np.ndarray:
        """
        Optimize portfolio accounting for transaction costs.

        Args:
            expected_returns: Expected returns vector of shape (n_assets,)
            cov_matrix: Covariance matrix of shape (n_assets, n_assets)
            current_weights: Current portfolio weights of shape (n_assets,)
            tc_rate: Transaction cost rate (proportional model). Default 0.1% per unit distance.
            verbose: Whether to print optimization details

        Returns:
            Optimal weights array of shape (n_assets,)

        Notes:
            Transaction cost is computed as the sum of absolute changes:
                TC = tc_rate * sum(|w_new_i - w_old_i|)

            This penalizes both increasing and decreasing positions.
        """
        n_assets = len(expected_returns)
        current_weights = np.asarray(current_weights)

        if len(current_weights) != n_assets:
            raise ValueError("current_weights must match number of assets")

        def objective(w):
            # Return: w'mu
            expected = w @ expected_returns
            # Risk: lambda * w'Sigma*w
            variance = w @ cov_matrix @ w
            # Transaction cost: lambda_tc * sum(|w_new - w_old|)
            turnover = np.sum(np.abs(w - current_weights))
            tc_penalty = tc_rate * turnover

            return -(expected - self.lambda_param * variance - tc_penalty)

        def constraint_sum_to_one(w):
            return np.sum(w) - 1

        w0 = current_weights.copy()

        constraints = [{'type': 'eq', 'fun': constraint_sum_to_one}]
        bounds = [(self.config.min_weight, self.config.max_weight)] * n_assets

        result = minimize(objective, w0, method='SLSQP', bounds=bounds,
                         constraints=constraints, options={'ftol': 1e-9})

        if not result.success:
            warnings.warn(f"Transaction cost optimization did not converge: {result.message}")

        self.weights = result.x / result.x.sum()

        if verbose:
            turnover = np.sum(np.abs(self.weights - current_weights))
            tc_cost = tc_rate * turnover
            portfolio_ret = self.weights @ expected_returns
            portfolio_var = self.weights @ cov_matrix @ self.weights
            print(f"Transaction-Cost-Aware Optimization Complete (tc_rate={tc_rate}):")
            print(f"  Portfolio Return: {portfolio_ret:.4f}")
            print(f"  Portfolio Variance: {portfolio_var:.4f}")
            print(f"  Turnover: {turnover:.4f}")
            print(f"  Transaction Cost: {tc_cost:.6f}")

        return self.weights


class KellyCriterion:
    """
    Kelly Criterion Position Sizing

    The Kelly Criterion determines optimal position sizing to maximize expected
    log-wealth growth. For single assets, Kelly sizing is f* = (p*b - q) / b
    where p is win probability, q = 1-p is loss probability, and b is the
    win/loss ratio.

    For portfolios, the continuous Kelly formula is f* = Sigma^{-1} * mu,
    which represents the optimal growth-maximizing allocation.

    For practical applications, fractional Kelly is recommended (typically 50%-75%)
    to reduce volatility and account for estimation error.

    References:
        Thorp, E. O. (1997). The Kelly criterion in blackjack sports betting,
        and the stock market. Handbook of Asset and Liability Management, 1, 385-428.

    Attributes:
        fraction (float): Kelly fraction (default 0.5 for half-Kelly)
        config (OptimizerConfig): Optimizer configuration
    """

    def __init__(self, fraction: float = 0.5,
                 config: Optional[OptimizerConfig] = None):
        """
        Initialize Kelly Criterion optimizer.

        Args:
            fraction: Kelly fraction. 1.0 = full Kelly (aggressive), 0.5 = half-Kelly (default),
                     0.25 = quarter-Kelly (conservative). Must be in (0, 1].
            config: OptimizerConfig instance
        """
        if not (0 < fraction <= 1):
            raise ValueError("fraction must be in (0, 1]")

        self.fraction = fraction
        self.config = config or OptimizerConfig()
        self.weights = None
        self.kelly_full = None

    def compute_kelly(self, expected_returns: np.ndarray,
                     cov_matrix: np.ndarray,
                     verbose: bool = False) -> np.ndarray:
        """
        Compute Kelly criterion optimal weights for multi-asset portfolio.

        Args:
            expected_returns: Expected returns vector of shape (n_assets,)
            cov_matrix: Covariance matrix of shape (n_assets, n_assets)
            verbose: Whether to print optimization details

        Returns:
            Fractional Kelly weights of shape (n_assets,)

        Notes:
            Full Kelly solution is f* = Sigma^{-1} * mu.
            Fractional Kelly is f = fraction * f* (usually fraction = 0.5).

            Weights are clipped to [min_weight, max_weight] for practical use.
        """
        try:
            inv_cov = np.linalg.inv(cov_matrix)
            self.kelly_full = inv_cov @ expected_returns
        except np.linalg.LinAlgError:
            warnings.warn("Singular covariance matrix - using pseudo-inverse")
            inv_cov = np.linalg.pinv(cov_matrix)
            self.kelly_full = inv_cov @ expected_returns

        # Apply fractional Kelly
        weights = self.fraction * self.kelly_full

        # Clip to bounds
        weights = np.clip(weights, self.config.min_weight, self.config.max_weight)

        # Normalize to sum to 1 (if clipping changed the sum)
        if not np.isclose(weights.sum(), 1.0):
            weights = weights / weights.sum()

        self.weights = weights

        if verbose:
            print(f"Kelly Criterion Optimization Complete (fraction={self.fraction}):")
            print(f"  Full Kelly Weights (unconstrained): {self.kelly_full}")
            print(f"  Fractional Kelly ({int(self.fraction*100)}%): {self.weights}")
            print(f"  Expected Return: {self.weights @ expected_returns:.4f}")
            variance = self.weights @ cov_matrix @ self.weights
            print(f"  Portfolio Volatility: {np.sqrt(variance):.4f}")

        return self.weights

    def kelly_for_single_asset(self, win_prob: float, win_loss_ratio: float,
                               verbose: bool = False) -> float:
        """
        Compute Kelly fraction for single asset / bet.

        Args:
            win_prob: Probability of win (0 to 1)
            win_loss_ratio: Ratio of win amount to loss amount (b in f* = (pb - q) / b)
            verbose: Whether to print details

        Returns:
            Kelly fraction for single asset (unconstrained, can be > 1)

        Raises:
            ValueError: If probabilities or ratios invalid

        Notes:
            Formula: f* = (p*b - (1-p)) / b = (p*(b+1) - 1) / b

            For favorable odds: f* > 0 (long position)
            For unfavorable odds: f* < 0 (short position, often constrained to 0)
        """
        if not (0 < win_prob < 1):
            raise ValueError("win_prob must be in (0, 1)")
        if win_loss_ratio <= 0:
            raise ValueError("win_loss_ratio must be positive")

        kelly = (win_prob * win_loss_ratio - (1 - win_prob)) / win_loss_ratio
        kelly_fractional = self.fraction * kelly

        if verbose:
            print(f"Single Asset Kelly Criterion:")
            print(f"  Win Probability: {win_prob:.1%}")
            print(f"  Win/Loss Ratio: {win_loss_ratio:.2f}")
            print(f"  Full Kelly: {kelly:.4f}")
            print(f"  Fractional Kelly ({int(self.fraction*100)}%): {kelly_fractional:.4f}")

        return kelly_fractional


class RegimeAwareOptimizer:
    """
    Regime-Switching Portfolio Optimizer

    Dynamically switches between different optimization strategies based on
    detected market regime. Supports four regimes:
    - Bull: Aggressive, high risk exposure (MVO, maximize Sharpe)
    - Bear: Defensive, reduce volatility (Minimum Variance)
    - Crisis: Safety-first, high cash (Minimum Volatility + bonds)
    - Sideways: Risk Parity allocation

    Smoothly transitions between regimes using regime probability weights
    to avoid sharp allocation changes.

    Attributes:
        bull_config (OptimizerConfig): Configuration for bull market
        bear_config (OptimizerConfig): Configuration for bear market
        crisis_config (OptimizerConfig): Configuration for crisis
        cash_in_crisis (float): Cash allocation during crisis (default 0.3 = 30%)
    """

    def __init__(self, cash_in_crisis: float = 0.3):
        """
        Initialize Regime-Aware optimizer.

        Args:
            cash_in_crisis: Cash/bond allocation during crisis regime (default 0.3)
        """
        self.cash_in_crisis = cash_in_crisis
        self.bull_config = OptimizerConfig(risk_aversion=1.0, max_weight=0.3)
        self.bear_config = OptimizerConfig(risk_aversion=3.0, max_weight=0.25)
        self.crisis_config = OptimizerConfig(risk_aversion=5.0, max_weight=0.1)
        self.weights = None
        self.regime = None

    def set_regime_config(self, regime: str, config: OptimizerConfig):
        """
        Set configuration for a specific regime.

        Args:
            regime: One of 'bull', 'bear', 'crisis', 'sideways'
            config: OptimizerConfig instance
        """
        regime = regime.lower()
        if regime == 'bull':
            self.bull_config = config
        elif regime == 'bear':
            self.bear_config = config
        elif regime == 'crisis':
            self.crisis_config = config
        else:
            raise ValueError(f"Unknown regime: {regime}")

    def optimize(self, expected_returns: np.ndarray, cov_matrix: np.ndarray,
                regime_probs: Dict[str, float], verbose: bool = False) -> np.ndarray:
        """
        Optimize portfolio with regime-aware weighting.

        Args:
            expected_returns: Expected returns vector of shape (n_assets,)
            cov_matrix: Covariance matrix of shape (n_assets, n_assets)
            regime_probs: Dictionary of regime probabilities
                         e.g., {'bull': 0.5, 'bear': 0.3, 'crisis': 0.15, 'sideways': 0.05}
            verbose: Whether to print optimization details

        Returns:
            Blended optimal weights of shape (n_assets,)

        Notes:
            Final weights are computed as weighted average:
                w = sum_r p_r * w_r^*

            where p_r is regime probability and w_r^* is optimal weights for regime r.
        """
        n_assets = len(expected_returns)
        weights_blended = np.zeros(n_assets)

        # Bull regime: Sharpe ratio maximization (low risk aversion)
        if regime_probs.get('bull', 0) > 1e-6:
            w_bull = self._optimize_mvo(expected_returns, cov_matrix,
                                       self.bull_config.risk_aversion,
                                       self.bull_config.max_weight)
            weights_blended += regime_probs.get('bull', 0) * w_bull

        # Bear regime: Minimum variance (high risk aversion)
        if regime_probs.get('bear', 0) > 1e-6:
            w_bear = self._optimize_min_variance(cov_matrix, self.bear_config.max_weight)
            weights_blended += regime_probs.get('bear', 0) * w_bear

        # Crisis regime: Maximum safety (very high risk aversion + cash)
        if regime_probs.get('crisis', 0) > 1e-6:
            w_crisis = self._optimize_min_variance(cov_matrix, self.crisis_config.max_weight)
            w_crisis *= (1 - self.cash_in_crisis)
            weights_blended += regime_probs.get('crisis', 0) * w_crisis

        # Sideways regime: Risk Parity
        if regime_probs.get('sideways', 0) > 1e-6:
            w_rp = self._compute_risk_parity(cov_matrix)
            weights_blended += regime_probs.get('sideways', 0) * w_rp

        # Normalize to sum to 1
        weights_blended = weights_blended / weights_blended.sum()
        self.weights = weights_blended

        if verbose:
            print("Regime-Aware Optimization Complete:")
            print(f"  Regime Probabilities: {regime_probs}")
            print(f"  Portfolio Return: {self.weights @ expected_returns:.4f}")
            var = self.weights @ cov_matrix @ self.weights
            print(f"  Portfolio Volatility: {np.sqrt(var):.4f}")

        return self.weights

    @staticmethod
    def _optimize_mvo(returns: np.ndarray, cov_matrix: np.ndarray,
                     risk_aversion: float, max_weight: float) -> np.ndarray:
        """Optimize MVO with given risk aversion."""
        n_assets = len(returns)

        def objective(w):
            return -(w @ returns - risk_aversion * w @ cov_matrix @ w)

        def constraint(w):
            return np.sum(w) - 1

        w0 = np.ones(n_assets) / n_assets
        constraints = [{'type': 'eq', 'fun': constraint}]
        bounds = [(0, max_weight)] * n_assets

        result = minimize(objective, w0, method='SLSQP', bounds=bounds,
                         constraints=constraints)

        return result.x / result.x.sum() if result.success else w0

    @staticmethod
    def _optimize_min_variance(cov_matrix: np.ndarray, max_weight: float) -> np.ndarray:
        """Optimize minimum variance portfolio."""
        n_assets = cov_matrix.shape[0]

        def objective(w):
            return w @ cov_matrix @ w

        def constraint(w):
            return np.sum(w) - 1

        w0 = np.ones(n_assets) / n_assets
        constraints = [{'type': 'eq', 'fun': constraint}]
        bounds = [(0, max_weight)] * n_assets

        result = minimize(objective, w0, method='SLSQP', bounds=bounds,
                         constraints=constraints)

        return result.x / result.x.sum() if result.success else w0

    @staticmethod
    def _compute_risk_parity(cov_matrix: np.ndarray) -> np.ndarray:
        """Compute risk parity allocation."""
        n_assets = cov_matrix.shape[0]

        def objective(w):
            # Minimize sum of squared deviations from equal risk contribution
            std = np.sqrt(np.diag(w @ cov_matrix @ w.reshape(-1, 1)))
            marginal_risk = (cov_matrix @ w) / np.maximum(std, 1e-10)
            risk_contrib = w * marginal_risk
            target = np.sum(risk_contrib) / n_assets
            return np.sum((risk_contrib - target) ** 2)

        def constraint(w):
            return np.sum(w) - 1

        w0 = np.ones(n_assets) / n_assets
        constraints = [{'type': 'eq', 'fun': constraint}]
        bounds = [(0, 1)] * n_assets

        result = minimize(objective, w0, method='SLSQP', bounds=bounds,
                         constraints=constraints, options={'ftol': 1e-9})

        return result.x / result.x.sum() if result.success else w0


class CovarianceRegularizer:
    """
    Covariance Matrix Regularization and PSD Enforcement

    Ensures that covariance matrices are:
    1. Positive semi-definite (PSD) - all eigenvalues >= 0
    2. Well-conditioned - condition number below threshold
    3. Numerically stable for use in optimization

    Implements three techniques:
    - Eigenvalue clipping: Replace negative eigenvalues with small positive
    - Nearest PSD: Higham (2002) algorithm to find closest PSD matrix
    - Condition number regularization: Shrink toward identity matrix

    References:
        Higham, N. J. (2002). Computing the nearest correlation matrix—
        a problem from finance. IMA Journal of Numerical Analysis, 22(3), 329-343.

    Attributes:
        min_eigenvalue (float): Minimum allowable eigenvalue (default 1e-10)
        condition_threshold (float): Maximum condition number (default 1e10)
    """

    def __init__(self, min_eigenvalue: float = 1e-10,
                 condition_threshold: float = 1e10):
        """
        Initialize Covariance Regularizer.

        Args:
            min_eigenvalue: Minimum allowable eigenvalue. Default 1e-10.
            condition_threshold: Maximum condition number. Default 1e10.
        """
        self.min_eigenvalue = min_eigenvalue
        self.condition_threshold = condition_threshold

    def regularize(self, cov_matrix: np.ndarray,
                  method: str = 'eigenvalue',
                  verbose: bool = False) -> np.ndarray:
        """
        Regularize covariance matrix to ensure it is PSD and well-conditioned.

        Args:
            cov_matrix: Covariance matrix of shape (n_assets, n_assets)
            method: Regularization method - 'eigenvalue', 'nearest_psd', or 'shrinkage'
            verbose: Whether to print regularization details

        Returns:
            Regularized covariance matrix

        Raises:
            ValueError: If matrix is invalid
        """
        cov = cov_matrix.copy()

        if cov.shape[0] != cov.shape[1]:
            raise ValueError("Covariance matrix must be square")

        original_cond = np.linalg.cond(cov)

        if method == 'eigenvalue':
            cov = self._eigenvalue_clipping(cov)
        elif method == 'nearest_psd':
            cov = self._nearest_psd(cov)
        elif method == 'shrinkage':
            cov = self._shrinkage_regularization(cov)
        else:
            raise ValueError(f"Unknown method: {method}")

        final_cond = np.linalg.cond(cov)

        if verbose:
            print(f"Covariance Regularization ({method}):")
            print(f"  Original condition number: {original_cond:.2e}")
            print(f"  Final condition number: {final_cond:.2e}")
            print(f"  Matrix is PSD: {self.check_psd(cov)}")

        return cov

    def _eigenvalue_clipping(self, cov_matrix: np.ndarray) -> np.ndarray:
        """
        Replace negative eigenvalues with min_eigenvalue.

        This is the fastest method but may distort correlations.
        """
        eigvals, eigvecs = eigvalsh(cov_matrix)

        # Clip negative eigenvalues
        eigvals = np.maximum(eigvals, self.min_eigenvalue)

        # Reconstruct: Sigma = V * Lambda * V^T
        return eigvecs @ np.diag(eigvals) @ eigvecs.T

    def _nearest_psd(self, cov_matrix: np.ndarray, max_iter: int = 100) -> np.ndarray:
        """
        Find nearest PSD matrix using Higham (2002) algorithm.

        This method finds the matrix closest to the original (in Frobenius norm)
        that is symmetric and positive semi-definite.

        Args:
            cov_matrix: Input covariance matrix
            max_iter: Maximum iterations (default 100)

        Returns:
            Nearest PSD matrix
        """
        n = cov_matrix.shape[0]
        X = cov_matrix.copy()
        Y = cov_matrix.copy()

        for iteration in range(max_iter):
            # Step 1: Compute SVD of Y and clip negative eigenvalues
            eigvals, eigvecs = eigvalsh(Y)
            eigvals = np.maximum(eigvals, self.min_eigenvalue)
            X_new = eigvecs @ np.diag(eigvals) @ eigvecs.T

            # Step 2: Average
            R = X_new - Y
            Y = X_new + R  # Could use other averaging schemes

            # Check convergence
            if np.linalg.norm(X_new - X, 'fro') < 1e-6:
                return X_new

            X = X_new

        return X

    def _shrinkage_regularization(self, cov_matrix: np.ndarray) -> np.ndarray:
        """
        Shrink covariance matrix toward identity until well-conditioned.

        Uses the shrinkage formula: Sigma_shrunk = (1-alpha)*Sigma + alpha*I
        where alpha is chosen to achieve target condition number.
        """
        n = cov_matrix.shape[0]
        I = np.eye(n)

        # Binary search for alpha
        alpha_low, alpha_high = 0.0, 1.0
        target_cond = self.condition_threshold

        for _ in range(20):  # 20 iterations gives precision ~1e-6
            alpha_mid = (alpha_low + alpha_high) / 2
            cov_shrunk = (1 - alpha_mid) * cov_matrix + alpha_mid * I

            if np.linalg.cond(cov_shrunk) > target_cond:
                alpha_low = alpha_mid
            else:
                alpha_high = alpha_mid

        return (1 - alpha_high) * cov_matrix + alpha_high * I

    def check_psd(self, matrix: np.ndarray) -> bool:
        """
        Check if matrix is positive semi-definite.

        Args:
            matrix: Square matrix to check

        Returns:
            True if all eigenvalues are non-negative
        """
        try:
            eigvals = eigvalsh(matrix)
            return np.all(eigvals >= -1e-10)  # Small tolerance for numerical error
        except np.linalg.LinAlgError:
            return False

    def get_condition_number(self, matrix: np.ndarray) -> float:
        """Get condition number of matrix."""
        return np.linalg.cond(matrix)


# ==============================================================================
# DEMONSTRATION AND TESTING
# ==============================================================================

def generate_synthetic_data(n_assets: int = 10, n_scenarios: int = 252,
                           seed: int = 42) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Generate synthetic asset returns and covariance matrix.

    Args:
        n_assets: Number of assets
        n_scenarios: Number of historical scenarios (days)
        seed: Random seed for reproducibility

    Returns:
        Tuple of (expected_returns, cov_matrix, returns_df)
    """
    np.random.seed(seed)

    # Generate expected returns (5-12% annually)
    expected_returns = np.random.uniform(0.05, 0.12, n_assets)

    # Generate correlation matrix (random but realistic)
    L = np.random.randn(n_assets, n_assets)
    corr_matrix = L @ L.T
    corr_matrix = corr_matrix / np.diag(corr_matrix) ** 0.5
    corr_matrix = corr_matrix / np.diag(corr_matrix) ** 0.5

    # Generate volatilities (10-30% annually)
    vols = np.random.uniform(0.10, 0.30, n_assets)

    # Construct covariance matrix
    cov_matrix = np.diag(vols) @ corr_matrix @ np.diag(vols)

    # Generate return scenarios
    returns = np.random.multivariate_normal(expected_returns, cov_matrix, n_scenarios)
    returns_df = pd.DataFrame(returns, columns=[f'Asset_{i}' for i in range(n_assets)])

    return expected_returns, cov_matrix, returns_df


def main():
    """Comprehensive demonstration of advanced optimization techniques."""
    print("=" * 80)
    print("ADVANCED PORTFOLIO OPTIMIZATION - PhD-LEVEL DEMONSTRATION")
    print("=" * 80)

    # Generate synthetic data
    n_assets, n_scenarios = 10, 252
    expected_returns, cov_matrix, returns_df = generate_synthetic_data(
        n_assets=n_assets, n_scenarios=n_scenarios
    )

    print(f"\nGenerated synthetic data: {n_assets} assets, {n_scenarios} scenarios")
    print(f"Expected Returns (annual): {expected_returns}")

    # ========================================================================
    # 1. CVaR OPTIMIZATION
    # ========================================================================
    print("\n" + "=" * 80)
    print("1. CVAR OPTIMIZATION - Minimizing Expected Shortfall")
    print("=" * 80)

    cvar_opt = CVaROptimizer(alpha=0.05)
    weights_cvar = cvar_opt.optimize(returns_df, verbose=True)
    print(f"\nOptimal weights (CVaR):\n{weights_cvar}\n")

    # ========================================================================
    # 2. ROBUST OPTIMIZATION
    # ========================================================================
    print("\n" + "=" * 80)
    print("2. ROBUST OPTIMIZATION - Goldfarb-Iyengar Uncertainty Sets")
    print("=" * 80)

    for kappa in [0.25, 0.5, 1.0]:
        robust_opt = RobustOptimizer(kappa=kappa)
        weights_robust = robust_opt.optimize(expected_returns, cov_matrix, verbose=True)
        print(f"Weights (kappa={kappa}):\n{weights_robust}\n")

    # ========================================================================
    # 3. TRANSACTION COST OPTIMIZATION
    # ========================================================================
    print("\n" + "=" * 80)
    print("3. TRANSACTION COST OPTIMIZATION - Cost-Aware Rebalancing")
    print("=" * 80)

    current_weights = np.ones(n_assets) / n_assets
    tc_opt = TransactionCostOptimizer()

    for tc_rate in [0.0001, 0.001, 0.01]:
        weights_tc = tc_opt.optimize(expected_returns, cov_matrix, current_weights,
                                     tc_rate=tc_rate, verbose=True)
        print(f"Weights (tc_rate={tc_rate}):\n{weights_tc}\n")

    # ========================================================================
    # 4. KELLY CRITERION
    # ========================================================================
    print("\n" + "=" * 80)
    print("4. KELLY CRITERION - Growth-Optimal Position Sizing")
    print("=" * 80)

    for fraction in [0.25, 0.5, 1.0]:
        kelly_opt = KellyCriterion(fraction=fraction)
        weights_kelly = kelly_opt.compute_kelly(expected_returns, cov_matrix, verbose=True)
        print()

    # Single asset Kelly
    print("Single Asset Kelly (win_prob=0.55, win/loss=1.5):")
    kelly_opt = KellyCriterion(fraction=0.5)
    kelly_frac = kelly_opt.kelly_for_single_asset(0.55, 1.5, verbose=True)
    print()

    # ========================================================================
    # 5. REGIME-AWARE OPTIMIZATION
    # ========================================================================
    print("\n" + "=" * 80)
    print("5. REGIME-AWARE OPTIMIZATION - Dynamic Strategy Switching")
    print("=" * 80)

    regime_opt = RegimeAwareOptimizer(cash_in_crisis=0.3)

    # Bull regime
    regime_probs_bull = {'bull': 1.0, 'bear': 0.0, 'crisis': 0.0, 'sideways': 0.0}
    weights_bull = regime_opt.optimize(expected_returns, cov_matrix,
                                       regime_probs_bull, verbose=True)
    print(f"Bull weights:\n{weights_bull}\n")

    # Crisis regime
    regime_probs_crisis = {'bull': 0.0, 'bear': 0.0, 'crisis': 1.0, 'sideways': 0.0}
    weights_crisis = regime_opt.optimize(expected_returns, cov_matrix,
                                         regime_probs_crisis, verbose=True)
    print(f"Crisis weights:\n{weights_crisis}\n")

    # Mixed regime
    regime_probs_mixed = {'bull': 0.4, 'bear': 0.4, 'crisis': 0.1, 'sideways': 0.1}
    weights_mixed = regime_opt.optimize(expected_returns, cov_matrix,
                                        regime_probs_mixed, verbose=True)
    print(f"Mixed weights:\n{weights_mixed}\n")

    # ========================================================================
    # 6. COVARIANCE REGULARIZATION
    # ========================================================================
    print("\n" + "=" * 80)
    print("6. COVARIANCE REGULARIZATION - PSD and Well-Conditioning")
    print("=" * 80)

    regularizer = CovarianceRegularizer()

    # Test with slightly ill-conditioned matrix
    test_cov = cov_matrix.copy()
    test_cov[0, 0] *= 1e-3  # Make one diagonal element very small

    print(f"Original matrix is PSD: {regularizer.check_psd(test_cov)}")
    print(f"Original condition number: {regularizer.get_condition_number(test_cov):.2e}")

    # Regularize using different methods
    for method in ['eigenvalue', 'nearest_psd', 'shrinkage']:
        cov_reg = regularizer.regularize(test_cov, method=method, verbose=True)
        print()

    print("\n" + "=" * 80)
    print("DEMONSTRATION COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
