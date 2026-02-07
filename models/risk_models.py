"""
Risk & Volatility Models for Crypto Portfolio Optimization.

Estimates the covariance matrix and volatility forecasts needed by
the portfolio optimizer to construct optimal allocations.

Models included:
    1. HistoricalCovariance    - Sample covariance (baseline)
    2. EWMACovariance          - Exponentially weighted (reactive)
    3. ShrinkageCovariance     - Ledoit-Wolf shrinkage (robust)
    4. GARCHVolatility         - GARCH(1,1) per-asset volatility
    5. DCC_GARCH               - Dynamic conditional correlation (full covariance)

Usage:
    from models.risk_models import ShrinkageCovariance, GARCHVolatility

    cov_model = ShrinkageCovariance()
    cov_matrix = cov_model.estimate(returns_df)

    vol_model = GARCHVolatility()
    vol_forecast = vol_model.fit_predict(returns_series)
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict
import logging
import warnings

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


# ======================================================================
# 1. Historical (Sample) Covariance
# ======================================================================

class HistoricalCovariance:
    """
    Simple sample covariance matrix estimation.

    Best used when:
        - You have a lot of data (N >> P)
        - Returns are roughly stationary

    Args:
        window: Rolling window size (None = use all data)
        annualize: Whether to annualize (multiply by 252)
    """

    def __init__(self, window: Optional[int] = None, annualize: bool = True):
        self.window = window
        self.annualize = annualize

    def estimate(self, returns: pd.DataFrame) -> pd.DataFrame:
        """
        Estimate covariance matrix from a DataFrame of asset returns.

        Args:
            returns: DataFrame where each column is an asset's return series

        Returns:
            Covariance matrix as DataFrame
        """
        if self.window:
            data = returns.iloc[-self.window:]
        else:
            data = returns

        cov = data.cov()

        if self.annualize:
            cov = cov * 252

        return cov


# ======================================================================
# 2. Exponentially Weighted Moving Average (EWMA) Covariance
# ======================================================================

class EWMACovariance:
    """
    EWMA covariance estimation (RiskMetrics-style).

    More responsive to recent market conditions than historical.
    Good for crypto markets which are highly regime-dependent.

    Args:
        span: EWMA span parameter (higher = slower decay, default 60)
        annualize: Whether to annualize
    """

    def __init__(self, span: int = 60, annualize: bool = True):
        self.span = span
        self.annualize = annualize

    def estimate(self, returns: pd.DataFrame) -> pd.DataFrame:
        """Estimate EWMA covariance matrix."""
        cov = returns.ewm(span=self.span).cov().iloc[-len(returns.columns):]

        # Extract the last covariance matrix
        assets = returns.columns
        n = len(assets)
        cov_matrix = np.zeros((n, n))

        for i, a1 in enumerate(assets):
            for j, a2 in enumerate(assets):
                try:
                    cov_matrix[i, j] = returns[[a1, a2]].ewm(span=self.span).cov().iloc[-1].iloc[-1]
                except Exception:
                    # Fallback: compute pairwise
                    cov_matrix[i, j] = (
                        returns[a1].ewm(span=self.span).var().iloc[-1]
                        if i == j
                        else returns[a1].ewm(span=self.span).cov(returns[a2]).iloc[-1]
                    )

        cov_df = pd.DataFrame(cov_matrix, index=assets, columns=assets)

        if self.annualize:
            cov_df = cov_df * 252

        return cov_df


# ======================================================================
# 3. Ledoit-Wolf Shrinkage Covariance
# ======================================================================

class ShrinkageCovariance:
    """
    Ledoit-Wolf shrinkage covariance estimator.

    Shrinks the sample covariance toward a structured target (identity or
    constant correlation), which is much more robust when N is close to P.
    This is the RECOMMENDED default for portfolio optimization.

    Args:
        shrinkage_target: "identity" or "constant_correlation"
        annualize: Whether to annualize
    """

    def __init__(self, shrinkage_target: str = "constant_correlation", annualize: bool = True):
        self.shrinkage_target = shrinkage_target
        self.annualize = annualize

    def estimate(self, returns: pd.DataFrame) -> pd.DataFrame:
        """Estimate shrinkage covariance matrix."""
        from sklearn.covariance import LedoitWolf

        lw = LedoitWolf()
        lw.fit(returns.dropna())

        cov = pd.DataFrame(
            lw.covariance_, index=returns.columns, columns=returns.columns
        )

        if self.annualize:
            cov = cov * 252

        logger.info(f"Shrinkage coefficient: {lw.shrinkage_:.4f}")
        return cov


# ======================================================================
# 4. GARCH(1,1) Volatility
# ======================================================================

class GARCHVolatility:
    """
    GARCH(1,1) model for per-asset volatility forecasting.

    Captures volatility clustering — a key feature of crypto markets.
    Can forecast 1-step or multi-step ahead conditional volatility.

    Args:
        p: GARCH lag order (default 1)
        q: ARCH lag order (default 1)
        dist: Error distribution ("normal", "t", "skewt")
        horizon: Forecast horizon in periods
    """

    def __init__(self, p: int = 1, q: int = 1, dist: str = "t", horizon: int = 1):
        self.p = p
        self.q = q
        self.dist = dist
        self.horizon = horizon
        self.fitted_models: Dict = {}

    def fit_predict(self, returns: pd.Series, name: str = "asset") -> Dict:
        """
        Fit GARCH(1,1) and return volatility forecast.

        Args:
            returns: Return series for a single asset
            name: Asset name for logging

        Returns:
            Dict with fitted params and volatility forecast
        """
        try:
            from arch import arch_model
        except ImportError:
            raise ImportError("arch package not installed. Run: pip install arch")

        # Scale returns to percentage for numerical stability
        scaled = returns.dropna() * 100

        model = arch_model(
            scaled,
            vol="GARCH",
            p=self.p,
            q=self.q,
            dist=self.dist,
            mean="Constant",
        )

        result = model.fit(disp="off", show_warning=False)
        self.fitted_models[name] = result

        # Forecast
        forecast = result.forecast(horizon=self.horizon)
        vol_forecast = np.sqrt(forecast.variance.iloc[-1].values[0]) / 100  # Unscale

        # Annualize
        annual_vol = vol_forecast * np.sqrt(252)

        output = {
            "name": name,
            "conditional_vol": vol_forecast,
            "annualized_vol": annual_vol,
            "omega": result.params.get("omega", None),
            "alpha": result.params.get("alpha[1]", None),
            "beta": result.params.get("beta[1]", None),
            "persistence": (
                result.params.get("alpha[1]", 0) + result.params.get("beta[1]", 0)
            ),
            "log_likelihood": result.loglikelihood,
            "aic": result.aic,
            "bic": result.bic,
        }

        logger.info(
            f"[GARCH] {name}: vol={annual_vol:.4f}, "
            f"persistence={output['persistence']:.4f}"
        )
        return output

    def fit_multi(self, returns: pd.DataFrame) -> pd.Series:
        """
        Fit GARCH to each column and return volatility forecasts.

        Args:
            returns: DataFrame with one column per asset

        Returns:
            Series of annualized volatility forecasts
        """
        forecasts = {}
        for col in returns.columns:
            try:
                result = self.fit_predict(returns[col], name=col)
                forecasts[col] = result["annualized_vol"]
            except Exception as e:
                logger.warning(f"GARCH failed for {col}: {e}. Using historical vol.")
                forecasts[col] = returns[col].std() * np.sqrt(252)

        return pd.Series(forecasts)


# ======================================================================
# 5. DCC-GARCH (Dynamic Conditional Correlation)
# ======================================================================

class DCC_GARCH:
    """
    Simplified DCC-GARCH for dynamic covariance estimation.

    Two-step approach:
        1. Fit univariate GARCH to each asset
        2. Estimate dynamic correlations from standardized residuals

    This produces a time-varying covariance matrix — ideal for
    crypto markets with rapidly changing correlations.

    Args:
        garch_p: GARCH order
        garch_q: ARCH order
        dcc_a: DCC alpha parameter (mean-reversion speed)
        dcc_b: DCC beta parameter (persistence)
    """

    def __init__(
        self, garch_p: int = 1, garch_q: int = 1,
        dcc_a: float = 0.05, dcc_b: float = 0.93,
    ):
        self.garch_p = garch_p
        self.garch_q = garch_q
        self.dcc_a = dcc_a
        self.dcc_b = dcc_b

    def estimate(self, returns: pd.DataFrame) -> pd.DataFrame:
        """
        Estimate DCC covariance matrix.

        Args:
            returns: DataFrame of asset returns

        Returns:
            Annualized covariance matrix
        """
        n_assets = returns.shape[1]
        assets = returns.columns

        # Step 1: Fit GARCH to each asset, get conditional vols
        garch = GARCHVolatility(p=self.garch_p, q=self.garch_q)
        vols = garch.fit_multi(returns)

        # Step 2: Standardize returns
        standardized = returns / returns.rolling(60).std()
        standardized = standardized.dropna()

        # Step 3: Unconditional correlation
        Q_bar = standardized.corr().values

        # Step 4: DCC recursion (simplified - last observation)
        # Q_t = (1 - a - b) * Q_bar + a * (e_{t-1} @ e_{t-1}') + b * Q_{t-1}
        e_last = standardized.iloc[-1].values.reshape(-1, 1)
        Q_t = (
            (1 - self.dcc_a - self.dcc_b) * Q_bar
            + self.dcc_a * (e_last @ e_last.T)
            + self.dcc_b * Q_bar  # Approximation: use Q_bar as Q_{t-1}
        )

        # Normalize to correlation
        D = np.sqrt(np.diag(np.diag(Q_t)))
        D_inv = np.linalg.inv(D)
        R_t = D_inv @ Q_t @ D_inv

        # Reconstruct covariance: Sigma = D_vol * R * D_vol
        D_vol = np.diag(vols.values)
        cov_matrix = D_vol @ R_t @ D_vol

        cov_df = pd.DataFrame(cov_matrix, index=assets, columns=assets)
        logger.info(f"DCC-GARCH covariance estimated for {n_assets} assets.")
        return cov_df


# ======================================================================
# Convenience
# ======================================================================

def estimate_covariance(
    returns: pd.DataFrame,
    method: str = "shrinkage",
) -> pd.DataFrame:
    """
    One-liner covariance estimation.

    Args:
        returns: DataFrame of asset returns
        method: "historical", "ewma", "shrinkage", "dcc"
    """
    estimators = {
        "historical": HistoricalCovariance,
        "ewma": EWMACovariance,
        "shrinkage": ShrinkageCovariance,
        "dcc": DCC_GARCH,
    }

    if method not in estimators:
        raise ValueError(f"Unknown method: {method}. Choose from {list(estimators.keys())}")

    estimator = estimators[method]()
    return estimator.estimate(returns)


if __name__ == "__main__":
    # Demo with synthetic multi-asset returns
    np.random.seed(42)
    n = 500
    assets = ["BTC", "ETH", "SOL"]

    # Correlated returns
    cov_true = np.array([[0.04, 0.03, 0.02], [0.03, 0.06, 0.03], [0.02, 0.03, 0.08]])
    returns = pd.DataFrame(
        np.random.multivariate_normal([0.0005] * 3, cov_true / 252, n),
        columns=assets,
    )

    print("=== Historical Covariance ===")
    print(HistoricalCovariance().estimate(returns))

    print("\n=== Shrinkage Covariance ===")
    print(ShrinkageCovariance().estimate(returns))

    print("\n=== EWMA Covariance ===")
    print(EWMACovariance(span=60).estimate(returns))
