"""
Portfolio Optimization Models for Crypto Allocation.

Takes expected returns and covariance matrices (from return_predictor and
risk_models) and outputs optimal portfolio weights.

Models included:
    1. MeanVarianceOptimizer       - Classic Markowitz MVO
    2. RiskParityOptimizer         - Equal risk contribution
    3. HierarchicalRiskParity      - Clustering-based (Lopez de Prado)
    4. BlackLittermanOptimizer     - Market equilibrium + ML views
    5. MinimumVarianceOptimizer    - Global minimum variance

Usage:
    from models.portfolio_optimizer import MeanVarianceOptimizer

    opt = MeanVarianceOptimizer(risk_free_rate=0.04)
    weights = opt.optimize(expected_returns, cov_matrix)
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from typing import Optional, Dict, Tuple, List
import logging
import warnings

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


# ======================================================================
# 1. Mean-Variance Optimization (Markowitz)
# ======================================================================

class MeanVarianceOptimizer:
    """
    Classic Markowitz Mean-Variance Optimization.

    Maximizes the Sharpe ratio (or a risk-return objective) subject to
    portfolio constraints.

    Args:
        risk_free_rate: Annual risk-free rate (default 4%)
        objective: "max_sharpe", "min_variance", "target_return"
        target_return: Required if objective="target_return"
        long_only: If True, no short selling (weights >= 0)
        max_weight: Maximum weight per asset (e.g., 0.4 = 40%)
        min_weight: Minimum weight per asset (e.g., 0.02 = 2%)
    """

    def __init__(
        self,
        risk_free_rate: float = 0.04,
        objective: str = "max_sharpe",
        target_return: Optional[float] = None,
        long_only: bool = True,
        max_weight: float = 1.0,
        min_weight: float = 0.0,
    ):
        self.risk_free_rate = risk_free_rate
        self.objective = objective
        self.target_return = target_return
        self.long_only = long_only
        self.max_weight = max_weight
        self.min_weight = min_weight

    def optimize(
        self,
        expected_returns: pd.Series,
        cov_matrix: pd.DataFrame,
    ) -> pd.Series:
        """
        Find optimal portfolio weights.

        Args:
            expected_returns: Expected annual return per asset
            cov_matrix: Annualized covariance matrix

        Returns:
            Series of optimal weights indexed by asset name
        """
        n = len(expected_returns)
        assets = expected_returns.index

        mu = expected_returns.values
        sigma = cov_matrix.values

        # Initial guess: equal weight
        w0 = np.ones(n) / n

        # Constraints
        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

        if self.objective == "target_return" and self.target_return is not None:
            constraints.append(
                {"type": "eq", "fun": lambda w: w @ mu - self.target_return}
            )

        # Bounds
        if self.long_only:
            bounds = [(self.min_weight, self.max_weight)] * n
        else:
            bounds = [(-self.max_weight, self.max_weight)] * n

        # Objective function
        if self.objective == "max_sharpe":
            def neg_sharpe(w):
                ret = w @ mu
                vol = np.sqrt(w @ sigma @ w)
                return -(ret - self.risk_free_rate) / vol
            obj = neg_sharpe
        elif self.objective == "min_variance":
            def portfolio_var(w):
                return w @ sigma @ w
            obj = portfolio_var
        else:  # target_return
            def portfolio_var(w):
                return w @ sigma @ w
            obj = portfolio_var

        result = minimize(
            obj, w0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 1000, "ftol": 1e-12},
        )

        if not result.success:
            logger.warning(f"Optimization may not have converged: {result.message}")

        weights = pd.Series(result.x, index=assets)
        weights = weights.clip(lower=0)  # Clean tiny negatives
        weights = weights / weights.sum()  # Re-normalize

        self._log_portfolio(weights, mu, sigma)
        return weights

    def efficient_frontier(
        self,
        expected_returns: pd.Series,
        cov_matrix: pd.DataFrame,
        n_points: int = 50,
    ) -> pd.DataFrame:
        """Compute the efficient frontier (return vs risk trade-off)."""
        min_ret = expected_returns.min()
        max_ret = expected_returns.max()
        target_returns = np.linspace(min_ret, max_ret, n_points)

        frontier = []
        for target in target_returns:
            self.objective = "target_return"
            self.target_return = target
            try:
                weights = self.optimize(expected_returns, cov_matrix)
                port_ret = weights.values @ expected_returns.values
                port_vol = np.sqrt(weights.values @ cov_matrix.values @ weights.values)
                frontier.append({"return": port_ret, "volatility": port_vol})
            except Exception:
                continue

        self.objective = "max_sharpe"  # Reset
        return pd.DataFrame(frontier)

    def _log_portfolio(self, weights, mu, sigma):
        w = weights.values
        ret = w @ mu
        vol = np.sqrt(w @ sigma @ w)
        sharpe = (ret - self.risk_free_rate) / vol
        logger.info(
            f"[MVO] Return={ret:.4f}, Vol={vol:.4f}, Sharpe={sharpe:.4f}, "
            f"Max weight={w.max():.4f}"
        )


# ======================================================================
# 2. Risk Parity
# ======================================================================

class RiskParityOptimizer:
    """
    Risk Parity (Equal Risk Contribution) Portfolio.

    Each asset contributes equally to total portfolio risk.
    Does NOT require expected return estimates — only the covariance matrix.
    This makes it more robust for crypto where return forecasts are noisy.

    Args:
        risk_budget: Custom risk budget per asset (None = equal)
        long_only: Whether to enforce long-only
    """

    def __init__(
        self,
        risk_budget: Optional[np.ndarray] = None,
        long_only: bool = True,
    ):
        self.risk_budget = risk_budget
        self.long_only = long_only

    def optimize(
        self,
        cov_matrix: pd.DataFrame,
        expected_returns: Optional[pd.Series] = None,
    ) -> pd.Series:
        """
        Find risk parity weights.

        Args:
            cov_matrix: Covariance matrix
            expected_returns: Ignored (accepted for API compatibility)

        Returns:
            Risk parity weights
        """
        n = len(cov_matrix)
        assets = cov_matrix.columns
        sigma = cov_matrix.values

        budget = self.risk_budget if self.risk_budget is not None else np.ones(n) / n

        def risk_contribution_error(w):
            w = np.maximum(w, 1e-10)
            port_vol = np.sqrt(w @ sigma @ w)
            marginal_risk = sigma @ w
            risk_contrib = w * marginal_risk / port_vol
            target_risk = budget * port_vol
            return np.sum((risk_contrib - target_risk) ** 2)

        w0 = np.ones(n) / n
        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
        bounds = [(0.01, 1.0)] * n if self.long_only else [(-1.0, 1.0)] * n

        result = minimize(
            risk_contribution_error, w0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 1000, "ftol": 1e-15},
        )

        weights = pd.Series(result.x, index=assets)
        weights = weights / weights.sum()

        # Log risk contributions
        w = weights.values
        port_vol = np.sqrt(w @ sigma @ w)
        marginal = sigma @ w
        risk_contrib = w * marginal / port_vol
        logger.info(
            f"[Risk Parity] Vol={port_vol:.4f}, "
            f"Risk contributions: {dict(zip(assets, risk_contrib.round(4)))}"
        )

        return weights


# ======================================================================
# 3. Hierarchical Risk Parity (HRP)
# ======================================================================

class HierarchicalRiskParity:
    """
    Hierarchical Risk Parity (Lopez de Prado, 2016).

    Uses hierarchical clustering on the correlation matrix to determine
    allocation. More robust than MVO — doesn't require return estimates
    and avoids matrix inversion instability.

    Steps:
        1. Tree clustering on correlation distance
        2. Quasi-diagonalization (reorder assets)
        3. Recursive bisection (allocate weights)
    """

    def optimize(
        self,
        cov_matrix: pd.DataFrame,
        expected_returns: Optional[pd.Series] = None,
    ) -> pd.Series:
        """
        Compute HRP weights.

        Args:
            cov_matrix: Covariance matrix
            expected_returns: Ignored (for API compatibility)

        Returns:
            HRP portfolio weights
        """
        assets = cov_matrix.columns
        corr = self._cov_to_corr(cov_matrix.values)
        n = len(assets)

        # Step 1: Distance matrix and hierarchical clustering
        dist = np.sqrt(0.5 * (1 - corr))
        np.fill_diagonal(dist, 0)

        # Handle potential numerical issues
        dist = np.maximum(dist, 0)
        dist = (dist + dist.T) / 2

        condensed = squareform(dist, checks=False)
        link = linkage(condensed, method="single")

        # Step 2: Quasi-diagonalization
        sort_ix = self._get_quasi_diag(link)
        sort_ix = [int(i) for i in sort_ix if i < n]

        # Step 3: Recursive bisection
        weights = self._recursive_bisection(cov_matrix.values, sort_ix)

        weights_series = pd.Series(0.0, index=assets)
        for i, w in zip(sort_ix, weights):
            weights_series.iloc[i] = w

        weights_series = weights_series / weights_series.sum()
        logger.info(f"[HRP] Weights: {dict(weights_series.round(4))}")
        return weights_series

    def _cov_to_corr(self, cov: np.ndarray) -> np.ndarray:
        d = np.sqrt(np.diag(cov))
        d[d == 0] = 1e-10
        corr = cov / np.outer(d, d)
        corr = np.clip(corr, -1, 1)
        np.fill_diagonal(corr, 1)
        return corr

    def _get_quasi_diag(self, link: np.ndarray) -> List[int]:
        """Quasi-diagonalization: reorder assets by cluster hierarchy."""
        sort_ix = pd.Series([link[-1, 0], link[-1, 1]])
        num_items = link[-1, 3]

        while sort_ix.max() >= num_items:
            sort_ix.index = range(0, sort_ix.shape[0] * 2, 2)
            df0 = sort_ix[sort_ix >= num_items]
            i = df0.index
            j = df0.values - num_items
            sort_ix[i] = link[j.astype(int), 0]
            df0 = pd.Series(link[j.astype(int), 1], index=i + 1)
            sort_ix = pd.concat([sort_ix, df0])
            sort_ix = sort_ix.sort_index()
            sort_ix.index = range(sort_ix.shape[0])

        return sort_ix.astype(int).tolist()

    def _recursive_bisection(self, cov: np.ndarray, sort_ix: List[int]) -> List[float]:
        """Allocate weights via recursive bisection."""
        n = len(sort_ix)
        weights = np.ones(n)

        clusters = [sort_ix]
        while len(clusters) > 0:
            new_clusters = []
            for cluster in clusters:
                if len(cluster) <= 1:
                    continue
                mid = len(cluster) // 2
                left = cluster[:mid]
                right = cluster[mid:]

                # Variance of each sub-cluster
                var_left = self._cluster_var(cov, left)
                var_right = self._cluster_var(cov, right)

                # Allocate inversely proportional to variance
                alpha = 1 - var_left / (var_left + var_right)

                for i in range(n):
                    if sort_ix[i] in left:
                        weights[i] *= alpha
                    elif sort_ix[i] in right:
                        weights[i] *= (1 - alpha)

                new_clusters.extend([left, right])

            clusters = [c for c in new_clusters if len(c) > 1]

        return weights.tolist()

    def _cluster_var(self, cov: np.ndarray, indices: List[int]) -> float:
        """Variance of an inverse-variance weighted cluster."""
        sub_cov = cov[np.ix_(indices, indices)]
        ivp = 1.0 / np.diag(sub_cov)
        ivp = ivp / ivp.sum()
        return float(ivp @ sub_cov @ ivp)


# ======================================================================
# 4. Black-Litterman
# ======================================================================

class BlackLittermanOptimizer:
    """
    Black-Litterman model for combining market equilibrium with ML views.

    Starts from market-cap implied equilibrium returns, then tilts toward
    your ML model's return predictions. This is ideal for incorporating
    ML signals without extreme position sizing.

    Args:
        risk_free_rate: Annual risk-free rate
        tau: Uncertainty scaling factor (default 0.05)
        risk_aversion: Market risk aversion coefficient (default 2.5)
        long_only: Whether to enforce long-only
        max_weight: Maximum weight per asset
    """

    def __init__(
        self,
        risk_free_rate: float = 0.04,
        tau: float = 0.05,
        risk_aversion: float = 2.5,
        long_only: bool = True,
        max_weight: float = 1.0,
    ):
        self.risk_free_rate = risk_free_rate
        self.tau = tau
        self.risk_aversion = risk_aversion
        self.long_only = long_only
        self.max_weight = max_weight

    def optimize(
        self,
        cov_matrix: pd.DataFrame,
        market_caps: pd.Series,
        ml_views: Optional[pd.Series] = None,
        view_confidence: float = 0.5,
    ) -> pd.Series:
        """
        Black-Litterman portfolio optimization.

        Args:
            cov_matrix: Annualized covariance matrix
            market_caps: Market capitalization per asset
            ml_views: ML model's expected return predictions (absolute views)
            view_confidence: Confidence in ML views (0-1)

        Returns:
            Optimal portfolio weights
        """
        assets = cov_matrix.columns
        n = len(assets)
        sigma = cov_matrix.values

        # Step 1: Market equilibrium weights and implied returns
        w_mkt = (market_caps / market_caps.sum()).values
        pi = self.risk_aversion * sigma @ w_mkt  # Implied excess returns

        # Step 2: If no ML views, return equilibrium weights
        if ml_views is None:
            logger.info("[BL] No views provided, returning equilibrium weights.")
            return pd.Series(w_mkt, index=assets)

        # Step 3: Construct view matrices
        # Absolute views: P is identity, Q is the ML predictions
        P = np.eye(n)
        Q = ml_views.reindex(assets).values

        # View uncertainty: higher confidence = lower omega
        omega = np.diag(
            np.diag(self.tau * sigma) * (1 - view_confidence) / view_confidence
        )

        # Step 4: Black-Litterman formula
        tau_sigma = self.tau * sigma
        tau_sigma_inv = np.linalg.inv(tau_sigma)
        omega_inv = np.linalg.inv(omega)

        # Posterior expected returns
        M1 = np.linalg.inv(tau_sigma_inv + P.T @ omega_inv @ P)
        mu_bl = M1 @ (tau_sigma_inv @ pi + P.T @ omega_inv @ Q)

        # Posterior covariance
        sigma_bl = sigma + M1

        # Step 5: Optimize with posterior estimates
        mvo = MeanVarianceOptimizer(
            risk_free_rate=self.risk_free_rate,
            long_only=self.long_only,
            max_weight=self.max_weight,
        )

        expected_returns_bl = pd.Series(mu_bl, index=assets)
        cov_bl = pd.DataFrame(sigma_bl, index=assets, columns=assets)

        weights = mvo.optimize(expected_returns_bl, cov_bl)

        logger.info(
            f"[BL] Equilibrium returns: {dict(zip(assets, pi.round(4)))}"
        )
        logger.info(
            f"[BL] Posterior returns: {dict(zip(assets, mu_bl.round(4)))}"
        )

        return weights


# ======================================================================
# 5. Minimum Variance
# ======================================================================

class MinimumVarianceOptimizer:
    """
    Global Minimum Variance portfolio.

    Ignores expected returns entirely — finds the portfolio with the
    lowest possible volatility. Useful when return forecasts are unreliable.

    Args:
        long_only: Whether to enforce long-only
        max_weight: Maximum weight per asset
    """

    def __init__(self, long_only: bool = True, max_weight: float = 1.0):
        self.long_only = long_only
        self.max_weight = max_weight

    def optimize(
        self,
        cov_matrix: pd.DataFrame,
        expected_returns: Optional[pd.Series] = None,
    ) -> pd.Series:
        """Find minimum variance portfolio weights."""
        mvo = MeanVarianceOptimizer(
            objective="min_variance",
            long_only=self.long_only,
            max_weight=self.max_weight,
        )

        # Create dummy expected returns (not used in min_variance)
        if expected_returns is None:
            expected_returns = pd.Series(0.0, index=cov_matrix.columns)

        return mvo.optimize(expected_returns, cov_matrix)


# ======================================================================
# Convenience
# ======================================================================

def optimize_portfolio(
    expected_returns: Optional[pd.Series],
    cov_matrix: pd.DataFrame,
    method: str = "max_sharpe",
    **kwargs,
) -> pd.Series:
    """
    One-liner portfolio optimization.

    Args:
        expected_returns: Expected returns per asset (can be None for some methods)
        cov_matrix: Covariance matrix
        method: "max_sharpe", "min_variance", "risk_parity", "hrp"
    """
    if method == "max_sharpe":
        opt = MeanVarianceOptimizer(**kwargs)
        return opt.optimize(expected_returns, cov_matrix)
    elif method == "min_variance":
        opt = MinimumVarianceOptimizer(**kwargs)
        return opt.optimize(cov_matrix)
    elif method == "risk_parity":
        opt = RiskParityOptimizer(**kwargs)
        return opt.optimize(cov_matrix)
    elif method == "hrp":
        opt = HierarchicalRiskParity()
        return opt.optimize(cov_matrix)
    else:
        raise ValueError(f"Unknown method: {method}")


if __name__ == "__main__":
    np.random.seed(42)
    assets = ["BTC", "ETH", "SOL", "AVAX", "LINK"]
    n = len(assets)

    # Synthetic data
    expected_returns = pd.Series(
        [0.15, 0.20, 0.25, 0.18, 0.12], index=assets
    )
    cov_true = np.array([
        [0.16, 0.08, 0.06, 0.05, 0.04],
        [0.08, 0.25, 0.10, 0.08, 0.06],
        [0.06, 0.10, 0.36, 0.12, 0.08],
        [0.05, 0.08, 0.12, 0.20, 0.06],
        [0.04, 0.06, 0.08, 0.06, 0.14],
    ])
    cov_matrix = pd.DataFrame(cov_true, index=assets, columns=assets)

    print("=== Max Sharpe ===")
    w = MeanVarianceOptimizer().optimize(expected_returns, cov_matrix)
    print(w.round(4))

    print("\n=== Risk Parity ===")
    w = RiskParityOptimizer().optimize(cov_matrix)
    print(w.round(4))

    print("\n=== HRP ===")
    w = HierarchicalRiskParity().optimize(cov_matrix)
    print(w.round(4))

    print("\n=== Min Variance ===")
    w = MinimumVarianceOptimizer().optimize(cov_matrix)
    print(w.round(4))
