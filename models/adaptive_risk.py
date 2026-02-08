"""
Advanced Adaptive Risk Models for Crypto Portfolio Optimization.

Reverse-engineered from hedge fund research and adapted for crypto markets.
Integrates Conditional Drawdown-at-Risk (CDaR), liquidity-aware risk modeling,
and regime-aware covariance estimation.

Classes:
    1. CDaRConstrainedOptimizer   - MVO with Conditional Drawdown-at-Risk constraints
    2. LiquidityAwareRiskModel    - Order book liquidity into risk estimation
    3. RegimeAwareCovarianceEstimator - Regime-conditioned covariance matrices
    4. AdaptiveRiskManager        - Integrated risk management framework

Usage:
    from models.adaptive_risk import AdaptiveRiskManager

    risk_mgr = AdaptiveRiskManager(cdar_alpha=0.90, max_cdar=0.25)
    risk_report = risk_mgr.get_risk_report(returns_df)
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, Tuple, List, Union
from scipy.optimize import minimize
from scipy.stats import norm
import logging
import warnings

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


# ======================================================================
# 1. CDaR-Constrained Optimizer
# ======================================================================

class CDaRConstrainedOptimizer:
    """
    Mean-Variance Optimization with Conditional Drawdown-at-Risk (CDaR) constraints.

    CDaR is the expected value of drawdowns worse than a given confidence level.
    More practical than max drawdown (which is sensitive to single outliers) and
    captures tail risk better than standard deviation.

    Suitable for crypto with heavy tails and frequent regime changes.

    Parameters:
        alpha: Confidence level for CDaR (0.90 = worst 10% of drawdowns)
               Default 0.90 is suitable for crypto's fat tails
        max_cdar: Maximum acceptable CDaR constraint (e.g., 0.20 = 20%)
        lookback: Lookback window for drawdown computation (default 252 = 1 year)
    """

    def __init__(
        self,
        alpha: float = 0.90,
        max_cdar: float = 0.20,
        lookback: int = 252,
    ):
        """Initialize CDaR-constrained optimizer."""
        if not (0 < alpha < 1):
            raise ValueError(f"alpha must be in (0,1), got {alpha}")
        if not (0 < max_cdar < 1):
            raise ValueError(f"max_cdar must be in (0,1), got {max_cdar}")

        self.alpha = alpha
        self.max_cdar = max_cdar
        self.lookback = lookback

        logger.info(
            f"Initialized CDaRConstrainedOptimizer: alpha={alpha}, "
            f"max_cdar={max_cdar}, lookback={lookback}"
        )

    def compute_cdar(
        self,
        returns: pd.Series,
        alpha: Optional[float] = None,
    ) -> float:
        """
        Compute Conditional Drawdown-at-Risk (CDaR).

        CDaR is the expected (mean) drawdown conditional on being in the worst
        (1-alpha) tail of the drawdown distribution. More robust than max drawdown.

        Algorithm:
            1. Compute cumulative returns (wealth path)
            2. Compute running maximum (high water mark)
            3. Compute drawdowns = (high water mark - cumulative) / high water mark
            4. Sort drawdowns and take mean of worst (1-alpha) proportion

        Args:
            returns: pd.Series of log returns
            alpha: Confidence level (if None, use self.alpha)

        Returns:
            CDaR as a float (e.g., 0.15 = 15% average worst-case drawdown)
        """
        if alpha is None:
            alpha = self.alpha

        returns = returns.dropna()
        if len(returns) == 0:
            return 0.0

        # Compute cumulative returns (wealth path)
        cumulative = (1 + returns).cumprod()

        # Compute running maximum (high water mark)
        running_max = cumulative.expanding().max()

        # Compute drawdowns
        drawdowns = (cumulative - running_max) / running_max
        drawdowns = drawdowns[drawdowns < 0]  # Only negative drawdowns

        if len(drawdowns) == 0:
            return 0.0

        # CDaR = mean of worst (1-alpha) drawdowns
        n_worst = max(1, int(np.ceil(len(drawdowns) * (1 - alpha))))
        cdar = -drawdowns.nsmallest(n_worst).mean()  # Negate to get positive value

        return float(cdar)

    def optimize_with_cdar(
        self,
        expected_returns: pd.Series,
        cov_matrix: pd.DataFrame,
        historical_returns: pd.DataFrame,
        risk_free_rate: float = 0.04,
        long_only: bool = True,
        max_weight: float = 0.4,
        min_weight: float = 0.02,
    ) -> pd.Series:
        """
        Optimize portfolio weights subject to CDaR constraint.

        Objective: Maximize Sharpe ratio subject to:
            - CDaR(portfolio_returns) <= max_cdar
            - sum(weights) = 1
            - min_weight <= weight_i <= max_weight (if long_only, weight_i >= 0)

        Uses scipy.optimize.minimize with constraint checking.

        Args:
            expected_returns: Expected annual returns per asset (pd.Series)
            cov_matrix: Annualized covariance matrix (pd.DataFrame)
            historical_returns: Historical returns for CDaR calculation (pd.DataFrame)
            risk_free_rate: Annual risk-free rate
            long_only: Whether to enforce non-negative weights
            max_weight: Maximum weight per asset
            min_weight: Minimum weight per asset (ignored if long_only=False)

        Returns:
            Optimal portfolio weights as pd.Series
        """
        assets = expected_returns.index
        n_assets = len(assets)

        # Initial guess: equal weight
        x0 = np.ones(n_assets) / n_assets

        # Objective: negative Sharpe ratio (minimize)
        def neg_sharpe_ratio(w: np.ndarray) -> float:
            """Negative Sharpe ratio (for minimization)."""
            ret = np.dot(w, expected_returns.values)
            vol = np.sqrt(w @ cov_matrix.values @ w)
            if vol < 1e-8:
                return 1e10
            return -(ret - risk_free_rate) / vol

        # Constraint: CDaR <= max_cdar
        def cdar_constraint(w: np.ndarray) -> float:
            """CDaR constraint: must be negative (constraint <= 0)."""
            # Compute portfolio returns
            port_returns = historical_returns @ w
            cdar = self.compute_cdar(port_returns, alpha=self.alpha)
            # Return (max_cdar - cdar) so constraint is satisfied when result >= 0
            return self.max_cdar - cdar

        # Constraints and bounds
        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},  # Weights sum to 1
            {'type': 'ineq', 'fun': cdar_constraint},         # CDaR constraint
        ]

        if long_only:
            bounds = [(min_weight, max_weight) for _ in range(n_assets)]
        else:
            bounds = [(None, None) for _ in range(n_assets)]

        # Optimize
        try:
            result = minimize(
                neg_sharpe_ratio,
                x0,
                method='SLSQP',
                bounds=bounds,
                constraints=constraints,
                options={'maxiter': 1000, 'ftol': 1e-9},
            )

            if result.success:
                weights = result.x
                logger.info(
                    f"CDaR optimization converged. Final Sharpe: "
                    f"{-result.fun:.4f}, CDaR: {self.compute_cdar(historical_returns @ weights):.4f}"
                )
            else:
                logger.warning(f"CDaR optimization did not converge: {result.message}")
                weights = x0  # Fallback to equal weight

        except Exception as e:
            logger.error(f"CDaR optimization failed: {e}. Using equal-weight fallback.")
            weights = x0

        return pd.Series(weights, index=assets)


# ======================================================================
# 2. Liquidity-Aware Risk Model
# ======================================================================

class LiquidityAwareRiskModel:
    """
    Incorporates order book liquidity into covariance and risk estimation.

    Less liquid assets experience wider bid-ask spreads and higher execution
    costs. This model inflates their risk estimates to account for liquidity
    premiums and emphasizes diversification away from illiquid positions.

    Theme 10: Adapts to changing market microstructure (order book depth,
    volume concentration).

    Parameters:
        depth_levels: Order book depth levels to consider (e.g., [1, 5, 10] means
                      1%, 5%, 10% of daily volume)
    """

    def __init__(self, depth_levels: List[int] = None):
        """Initialize liquidity-aware risk model."""
        self.depth_levels = depth_levels or [1, 5, 10]
        logger.info(f"Initialized LiquidityAwareRiskModel with depths: {self.depth_levels}")

    def compute_liquidity_adjusted_cov(
        self,
        returns: pd.DataFrame,
        volumes: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Adjust covariance matrix by liquidity-based variance inflation.

        Algorithm:
            1. If volumes provided: compute volume-weighted price impact
               - Assets with lower avg volume get higher inflation factor
            2. If no volumes: use realized volatility as proxy (high vol = lower liquidity)
            3. Inflate diagonal (variances) by liquidity factor
            4. Scale off-diagonals proportionally to maintain positive-definiteness

        Args:
            returns: Asset returns (pd.DataFrame)
            volumes: Daily trading volumes if available (pd.DataFrame)

        Returns:
            Liquidity-adjusted covariance matrix (pd.DataFrame)
        """
        base_cov = returns.cov() * 252  # Annualized
        assets = returns.columns
        n_assets = len(assets)

        if volumes is not None:
            # Compute average volume per asset
            avg_volumes = volumes.mean()
            # Normalize: lowest volume = 1.0, highest = lower factor
            min_vol = avg_volumes.min()
            liquidity_factors = (min_vol / avg_volumes).clip(lower=1.0, upper=2.0)
        else:
            # Use realized volatility as proxy (high vol = lower liquidity in crypto)
            realized_vol = returns.std()
            max_vol = realized_vol.max()
            # Normalize: highest vol = 1.5x inflation, lowest = 1.0x
            liquidity_factors = 1.0 + 0.5 * (realized_vol / max_vol)

        # Apply liquidity adjustment to variances
        adjusted_cov = base_cov.copy()
        for i, asset in enumerate(assets):
            adjusted_cov.iloc[i, i] *= liquidity_factors[asset]

        logger.info(f"Applied liquidity adjustment. Factors: {liquidity_factors.to_dict()}")
        return adjusted_cov

    def compute_symmetry_stress(
        self,
        bid_volumes: Optional[pd.Series] = None,
        ask_volumes: Optional[pd.Series] = None,
    ) -> float:
        """
        Compute order book liquidity symmetry metric (Theme 10).

        High asymmetry (e.g., large bid volume but small ask volume) indicates
        potential stress and directional pressure. Ranges from 0 (perfect symmetry)
        to 1 (extreme asymmetry).

        Algorithm:
            If bid_volumes and ask_volumes provided:
                - Compute bid-ask imbalance: |bid - ask| / (bid + ask)
                - Return mean imbalance
            Otherwise:
                - Return 0.0 (no data, assume symmetric)

        Args:
            bid_volumes: Current bid volumes per level (pd.Series)
            ask_volumes: Current ask volumes per level (pd.Series)

        Returns:
            Stress level in [0, 1] where 1 = extreme asymmetry
        """
        if bid_volumes is None or ask_volumes is None:
            return 0.0

        # Compute imbalance
        imbalance = np.abs(bid_volumes - ask_volumes) / (bid_volumes + ask_volumes + 1e-8)
        stress = float(imbalance.mean())

        return np.clip(stress, 0.0, 1.0)

    def get_risk_state(
        self,
        returns: pd.Series,
        volumes: Optional[pd.Series] = None,
    ) -> str:
        """
        Classify current market risk state based on drawdown, volatility, liquidity.

        Algorithm:
            1. Compute max drawdown from cumulative returns
            2. Compute realized volatility (rolling 20-day std)
            3. Estimate liquidity stress from volume (if available)
            4. Classify:
                - LOW_RISK: DD < 5%, vol < 60% ann, liquidity stress < 0.2
                - HIGH_RISK: DD > 15% or vol > 100% or stress > 0.5
                - MODERATE_RISK: otherwise

        Args:
            returns: Asset returns (pd.Series)
            volumes: Trading volumes (optional, pd.Series)

        Returns:
            Risk state string: "LOW_RISK", "MODERATE_RISK", or "HIGH_RISK"
        """
        returns = returns.dropna()

        # Compute max drawdown
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        max_dd = -((cumulative - running_max) / running_max).min()

        # Compute rolling volatility
        vol_rolling = returns.rolling(20).std() * np.sqrt(252)
        current_vol = vol_rolling.iloc[-1] if len(vol_rolling) > 0 else 0.0

        # Estimate liquidity stress
        if volumes is not None and len(volumes) > 5:
            vol_rolling_vol = volumes.rolling(20).std() / (volumes.rolling(20).mean() + 1e-8)
            liquidity_stress = float(vol_rolling_vol.iloc[-1])
        else:
            liquidity_stress = 0.0

        # Classify
        if max_dd > 0.15 or current_vol > 1.0 or liquidity_stress > 0.5:
            state = "HIGH_RISK"
        elif max_dd > 0.05 or current_vol > 0.60 or liquidity_stress > 0.2:
            state = "MODERATE_RISK"
        else:
            state = "LOW_RISK"

        logger.info(
            f"Risk state: {state} (DD={max_dd:.4f}, Vol={current_vol:.4f}, "
            f"LiqStress={liquidity_stress:.4f})"
        )
        return state


# ======================================================================
# 3. Regime-Aware Covariance Estimator
# ======================================================================

class RegimeAwareCovarianceEstimator:
    """
    Regime-conditioned covariance matrix estimation.

    When markets are in different regimes (low-vol accumulation vs. high-vol crisis),
    the correlation structure changes. This estimator blends regime-specific covariance
    matrices weighted by current regime probabilities.

    Integrates with regime_detector.py HMMRegimeDetector output.

    Parameters:
        n_regimes: Number of regimes to consider (typically 3)
    """

    def __init__(self, n_regimes: int = 3):
        """Initialize regime-aware covariance estimator."""
        self.n_regimes = n_regimes
        self.regime_covs_: Dict[int, pd.DataFrame] = {}
        logger.info(f"Initialized RegimeAwareCovarianceEstimator with {n_regimes} regimes")

    def estimate(
        self,
        returns: pd.DataFrame,
        regime_probs: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Estimate regime-weighted covariance matrix.

        If regime_probs provided (from HMMRegimeDetector.predict_regime_prob):
            1. For each regime k, compute cov_k from returns when in regime k
            2. Get current regime probabilities gamma_k from last row of regime_probs
            3. Blend: cov = sum_k gamma_k * cov_k

        If no regime probs:
            - Fallback to EWMA covariance (exponential weighting)

        Args:
            returns: Historical returns (pd.DataFrame)
            regime_probs: Regime probabilities over time from HMMRegimeDetector
                         Shape: (T, n_regimes) where T = number of periods

        Returns:
            Regime-weighted covariance matrix (pd.DataFrame)
        """
        if regime_probs is None:
            # Fallback: EWMA covariance
            logger.info("No regime probs provided. Using EWMA fallback.")
            return self._estimate_ewma_cov(returns)

        # Ensure regime_probs shape matches
        if len(regime_probs) != len(returns):
            logger.warning(
                f"regime_probs length ({len(regime_probs)}) != returns length "
                f"({len(returns)}). Truncating."
            )
            regime_probs = regime_probs.iloc[:len(returns)]

        # Compute regime-specific covariances
        self.regime_covs_ = {}
        for regime_idx in range(self.n_regimes):
            # Get observations with high probability of this regime
            regime_mask = regime_probs.iloc[:, regime_idx] > 0.5

            if regime_mask.sum() > 5:  # Need at least 5 observations
                regime_returns = returns[regime_mask]
                regime_cov = regime_returns.cov() * 252
            else:
                # Fallback: use full sample
                regime_cov = returns.cov() * 252

            self.regime_covs_[regime_idx] = regime_cov

        # Blend using current regime probabilities (last row)
        current_probs = regime_probs.iloc[-1].values
        blended_cov = np.zeros_like(returns.cov() * 252)

        for regime_idx in range(self.n_regimes):
            blended_cov += current_probs[regime_idx] * self.regime_covs_[regime_idx].values

        blended_cov = pd.DataFrame(
            blended_cov,
            index=returns.columns,
            columns=returns.columns,
        )

        logger.info(
            f"Regime-weighted covariance: probs={current_probs}, "
            f"max_cov={blended_cov.values.max():.4f}"
        )
        return blended_cov

    def estimate_regime_specific(
        self,
        returns: pd.DataFrame,
        regime_labels: pd.Series,
    ) -> Dict[int, pd.DataFrame]:
        """
        Estimate covariance matrices for each regime separately.

        Args:
            returns: Historical returns (pd.DataFrame)
            regime_labels: Regime label per observation (pd.Series, values in 0..n_regimes-1)

        Returns:
            Dict mapping regime_idx -> covariance matrix
        """
        regime_covs = {}

        for regime_idx in range(self.n_regimes):
            mask = regime_labels == regime_idx
            if mask.sum() > 5:
                regime_returns = returns[mask]
                regime_cov = regime_returns.cov() * 252
                regime_covs[regime_idx] = regime_cov
                logger.info(f"Regime {regime_idx}: {mask.sum()} observations")
            else:
                logger.warning(
                    f"Regime {regime_idx}: only {mask.sum()} observations. "
                    f"Using full-sample covariance."
                )
                regime_covs[regime_idx] = returns.cov() * 252

        self.regime_covs_ = regime_covs
        return regime_covs

    @staticmethod
    def _estimate_ewma_cov(returns: pd.DataFrame, span: int = 60) -> pd.DataFrame:
        """Fallback EWMA covariance estimation."""
        assets = returns.columns
        n = len(assets)
        cov_matrix = np.zeros((n, n))

        for i, a1 in enumerate(assets):
            for j, a2 in enumerate(assets):
                if i == j:
                    cov_matrix[i, j] = returns[a1].ewm(span=span).var().iloc[-1]
                else:
                    # Pairwise EWMA covariance
                    cov_matrix[i, j] = (
                        returns[[a1, a2]].ewm(span=span).cov().iloc[-1, -1]
                    )

        return pd.DataFrame(cov_matrix * 252, index=assets, columns=assets)


# ======================================================================
# 4. Adaptive Risk Manager (Top-Level Integration)
# ======================================================================

class AdaptiveRiskManager:
    """
    Top-level risk management integrating all components.

    Provides:
        - Position limits based on current risk state
        - Risk budget allocation (tail risk, vol, drawdown budgets)
        - Comprehensive risk reporting (VaR, CDaR, drawdown, regime state)

    Suitable for dynamic crypto portfolio management with regime-aware constraints.

    Parameters:
        cdar_alpha: Confidence level for CDaR (default 0.90)
        max_cdar: Maximum acceptable portfolio CDaR (default 0.25)
        regime_aware: Whether to use regime-aware covariance (default True)
    """

    def __init__(
        self,
        cdar_alpha: float = 0.90,
        max_cdar: float = 0.25,
        regime_aware: bool = True,
    ):
        """Initialize adaptive risk manager."""
        self.cdar_optimizer = CDaRConstrainedOptimizer(
            alpha=cdar_alpha,
            max_cdar=max_cdar,
        )
        self.liquidity_model = LiquidityAwareRiskModel()
        self.regime_estimator = RegimeAwareCovarianceEstimator(n_regimes=3)
        self.regime_aware = regime_aware

        logger.info(
            f"Initialized AdaptiveRiskManager: cdar_alpha={cdar_alpha}, "
            f"max_cdar={max_cdar}, regime_aware={regime_aware}"
        )

    def compute_position_limits(
        self,
        returns: pd.DataFrame,
        regime_probs: Optional[pd.DataFrame] = None,
    ) -> pd.Series:
        """
        Compute per-asset position limits based on current risk state.

        Algorithm:
            1. Assess risk state (LOW/MODERATE/HIGH)
            2. Compute volatility and liquidity metrics
            3. Assign position limits:
                - LOW_RISK: up to 40% per asset
                - MODERATE_RISK: up to 25% per asset
                - HIGH_RISK: up to 10% per asset
            4. Adjust for liquidity: less liquid assets get lower limits

        Args:
            returns: Historical returns (pd.DataFrame)
            regime_probs: Current regime probabilities (optional, pd.DataFrame)

        Returns:
            Position limits per asset (pd.Series, sums to < 100%)
        """
        assets = returns.columns
        risk_state = self.liquidity_model.get_risk_state(returns[assets[0]])

        # Base limits by risk state
        if risk_state == "LOW_RISK":
            base_limit = 0.40
        elif risk_state == "MODERATE_RISK":
            base_limit = 0.25
        else:  # HIGH_RISK
            base_limit = 0.10

        # Adjust for realized volatility
        realized_vol = returns.std() * np.sqrt(252)
        vol_factor = 1.0 - (realized_vol / realized_vol.max()) * 0.5
        vol_factor = vol_factor.clip(lower=0.3, upper=1.0)

        # Compute limits
        limits = pd.Series(
            base_limit * vol_factor,
            index=assets,
        )

        # Normalize so they don't exceed portfolio capacity
        if limits.sum() > 1.0:
            limits = limits / limits.sum() * 0.95  # Leave 5% for flexibility

        logger.info(
            f"Position limits ({risk_state}): min={limits.min():.3f}, "
            f"max={limits.max():.3f}, sum={limits.sum():.3f}"
        )
        return limits

    def compute_risk_budget(
        self,
        returns: pd.DataFrame,
    ) -> Dict[str, float]:
        """
        Compute risk budget allocation across different risk dimensions.

        Returns a risk budget breakdown:
            - max_drawdown_budget: Total portfolio can lose (e.g., 20%)
            - vol_budget: Annual volatility limit (e.g., 60%)
            - tail_risk_budget: VaR/CDaR limit (e.g., 15%)

        Allocation depends on current risk state and historical metrics.

        Args:
            returns: Historical returns (pd.DataFrame)

        Returns:
            Dict with risk budgets
        """
        # Compute historical metrics
        cumulative = (1 + returns.mean(axis=1)).cumprod()
        running_max = cumulative.expanding().max()
        max_dd_hist = -((cumulative - running_max) / running_max).min()
        vol_hist = returns.mean(axis=1).std() * np.sqrt(252)
        var_95 = returns.mean(axis=1).quantile(0.05)

        # Allocate budgets based on historical levels + buffer
        budget = {
            'max_drawdown_budget': float(np.clip(max_dd_hist * 1.5, 0.10, 0.30)),
            'vol_budget': float(np.clip(vol_hist * 1.2, 0.30, 1.00)),
            'tail_risk_budget': float(np.clip(-var_95 * 1.3, 0.05, 0.20)),
            'var_95': float(var_95),
            'cdar_90': float(self.cdar_optimizer.compute_cdar(returns.mean(axis=1), alpha=0.90)),
        }

        logger.info(f"Risk budget: {budget}")
        return budget

    def get_risk_report(
        self,
        returns: pd.DataFrame,
        regime_probs: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Union[float, str, Dict]]:
        """
        Comprehensive risk report: all key metrics in one dict.

        Includes:
            - drawdown: Current max drawdown
            - cdar_90: Conditional Drawdown-at-Risk (90% confidence)
            - var_95: Value-at-Risk (95% confidence)
            - volatility: Realized annual volatility
            - risk_state: Current market regime (LOW/MODERATE/HIGH_RISK)
            - position_limits: Per-asset position limits
            - risk_budget: Overall portfolio risk budget

        Args:
            returns: Historical returns (pd.DataFrame)
            regime_probs: Regime probabilities (optional, pd.DataFrame)

        Returns:
            Comprehensive risk report as nested dict
        """
        portfolio_returns = returns.mean(axis=1)

        # Compute metrics
        cumulative = (1 + portfolio_returns).cumprod()
        running_max = cumulative.expanding().max()
        current_dd = -((cumulative.iloc[-1] - running_max.iloc[-1]) / running_max.iloc[-1])

        cdar = self.cdar_optimizer.compute_cdar(portfolio_returns, alpha=0.90)
        var_95 = portfolio_returns.quantile(0.05)
        realized_vol = portfolio_returns.std() * np.sqrt(252)

        risk_state = self.liquidity_model.get_risk_state(portfolio_returns)
        position_limits = self.compute_position_limits(returns, regime_probs)
        risk_budget = self.compute_risk_budget(returns)

        report = {
            'current_drawdown': float(current_dd),
            'cdar_90': float(cdar),
            'var_95': float(var_95),
            'realized_volatility': float(realized_vol),
            'risk_state': risk_state,
            'position_limits': position_limits.to_dict(),
            'risk_budget': risk_budget,
            'timestamp': pd.Timestamp.now().isoformat(),
        }

        logger.info(f"Risk report generated: DD={report['current_drawdown']:.4f}, "
                   f"CDaR={report['cdar_90']:.4f}, State={risk_state}")
        return report


if __name__ == "__main__":
    # ========== Demo ==========

    np.random.seed(42)
    n_periods = 500
    n_assets = 3

    # Simulate correlated crypto returns (high volatility, fat tails)
    cov_true = np.array([
        [0.15, 0.12, 0.08],
        [0.12, 0.20, 0.10],
        [0.08, 0.10, 0.25],
    ])
    returns_daily = pd.DataFrame(
        np.random.multivariate_normal([0.0005, 0.0008, 0.0003], cov_true / 252, n_periods),
        columns=['BTC', 'ETH', 'SOL'],
    )

    print("=" * 70)
    print("ADAPTIVE RISK MODULE DEMO")
    print("=" * 70)

    # Demo 1: CDaR Computation
    print("\n[1] CDaR Computation")
    print("-" * 70)
    optimizer = CDaRConstrainedOptimizer(alpha=0.90, max_cdar=0.20)
    cdar_btc = optimizer.compute_cdar(returns_daily['BTC'], alpha=0.90)
    print(f"BTC CDaR(90%): {cdar_btc:.4f}")

    # Demo 2: Liquidity-Aware Risk
    print("\n[2] Liquidity-Aware Risk Model")
    print("-" * 70)
    liquidity_model = LiquidityAwareRiskModel()
    risk_state = liquidity_model.get_risk_state(returns_daily['BTC'])
    print(f"Current risk state: {risk_state}")

    # Demo 3: Regime-Aware Covariance
    print("\n[3] Regime-Aware Covariance (without regime probs)")
    print("-" * 70)
    regime_est = RegimeAwareCovarianceEstimator(n_regimes=3)
    cov_regime = regime_est.estimate(returns_daily)
    print(f"Regime-weighted cov shape: {cov_regime.shape}")
    print(f"Diagonal (annualized variances):\n{np.diag(cov_regime.values)}")

    # Demo 4: Adaptive Risk Manager
    print("\n[4] Adaptive Risk Manager - Full Report")
    print("-" * 70)
    risk_mgr = AdaptiveRiskManager(cdar_alpha=0.90, max_cdar=0.25, regime_aware=True)
    report = risk_mgr.get_risk_report(returns_daily)

    print(f"Current Drawdown: {report['current_drawdown']:.4f}")
    print(f"CDaR(90%): {report['cdar_90']:.4f}")
    print(f"VaR(95%): {report['var_95']:.4f}")
    print(f"Realized Volatility: {report['realized_volatility']:.4f}")
    print(f"Risk State: {report['risk_state']}")
    print(f"Position Limits:\n{pd.Series(report['position_limits'])}")
    print(f"Risk Budget:\n{pd.Series(report['risk_budget'])}")

    print("\n" + "=" * 70)
    print("Demo complete.")
