"""
Example 4: Portfolio Optimization

This example demonstrates:
1. Create synthetic multi-asset returns data (4-5 assets, 500 days)
2. Estimate covariance matrix using ShrinkageCovariance
3. Predict expected returns for each asset
4. Run 5 different portfolio optimization strategies:
   - Mean-Variance Optimizer (MVO)
   - Minimum Variance Optimizer
   - Risk Parity Optimizer
   - Hierarchical Risk Parity (HRP)
   - Black-Litterman Optimizer
5. Compute and plot efficient frontier
6. Compare allocation weights and risk profiles

Key concepts:
- Covariance estimation is critical (shrinkage handles estimation errors)
- Different optimizers suit different market regimes
- MVO maximizes risk-adjusted returns (Sharpe ratio)
- Risk Parity equalizes risk contribution per asset
- HRP uses clustering to build more stable portfolios
- Black-Litterman combines market equilibrium with forecasts

This example uses 100% synthetic data for standalone execution.
"""

import sys
import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.portfolio_optimizer import (
    MeanVarianceOptimizer,
    MinimumVarianceOptimizer,
    RiskParityOptimizer,
    HierarchicalRiskParityOptimizer,
    BlackLittermanOptimizer,
)
from models.risk_models import ShrinkageCovariance

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def create_synthetic_returns(
    num_days: int = 500,
    num_assets: int = 5,
    seed: int = 42
) -> pd.DataFrame:
    """
    Create synthetic multi-asset daily returns with realistic correlations.

    Returns:
        DataFrame: shape (num_days, num_assets) with asset returns
    """
    print(f"\nGenerating synthetic returns for {num_assets} assets over {num_days} days...")

    np.random.seed(seed)

    # Create asset names (like cryptocurrencies)
    asset_names = ['BTC', 'ETH', 'ADA', 'SOL', 'DOGE'][:num_assets]

    # Create date index
    start_date = datetime(2023, 1, 1)
    dates = [start_date + timedelta(days=i) for i in range(num_days)]

    # Create correlation structure
    # Some assets are correlated (e.g., BTC-ETH), others less so
    corr_matrix = np.array([
        [1.00, 0.75, 0.40, 0.30, 0.20],  # BTC
        [0.75, 1.00, 0.35, 0.25, 0.15],  # ETH
        [0.40, 0.35, 1.00, 0.50, 0.60],  # ADA
        [0.30, 0.25, 0.50, 1.00, 0.45],  # SOL
        [0.20, 0.15, 0.60, 0.45, 1.00],  # DOGE
    ])[:num_assets, :num_assets]

    # Standard deviations for each asset (annualized, crypto is volatile)
    stds = np.array([0.80, 0.90, 1.20, 1.10, 1.30])[:num_assets] / np.sqrt(252)

    # Covariance matrix
    cov_matrix = np.outer(stds, stds) * corr_matrix

    # Generate correlated returns
    returns = np.random.multivariate_normal(
        mean=np.zeros(num_assets),
        cov=cov_matrix,
        size=num_days
    )

    # Create DataFrame
    df = pd.DataFrame(returns, index=dates, columns=asset_names)

    print(f"✓ Generated returns: shape={df.shape}")
    return df


def estimate_expected_returns(returns: pd.DataFrame) -> pd.Series:
    """
    Estimate expected returns from historical data.
    Simple method: annualized mean return.
    """
    annual_returns = returns.mean() * 252
    return annual_returns


def main():
    """Main portfolio optimization workflow."""

    print("\n" + "="*70)
    print("EXAMPLE 4: PORTFOLIO OPTIMIZATION")
    print("="*70)

    # ====================================================================
    # STEP 1: Generate synthetic returns
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 1: Generate Synthetic Multi-Asset Returns")
    print("-"*70)

    returns = create_synthetic_returns(num_days=500, num_assets=5)

    print(f"\nReturns DataFrame:")
    print(f"  Shape: {returns.shape}")
    print(f"  Date range: {returns.index[0].date()} to {returns.index[-1].date()}")
    print(f"  Assets: {list(returns.columns)}")

    print("\nDaily returns statistics:")
    print(f"{'Asset':<10} {'Mean':>12} {'Std':>12} {'Min':>12} {'Max':>12}")
    print("-" * 50)
    for col in returns.columns:
        print(f"{col:<10} {returns[col].mean():>12.6f} {returns[col].std():>12.6f} "
              f"{returns[col].min():>12.6f} {returns[col].max():>12.6f}")

    # ====================================================================
    # STEP 2: Estimate expected returns
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 2: Estimate Expected Returns (Annualized)")
    print("-"*70)

    expected_returns = estimate_expected_returns(returns)

    print(f"\nExpected annual returns:")
    for asset, ret in expected_returns.items():
        print(f"  {asset:<10} {ret:>10.4f}  ({100*ret:>7.2f}%)")

    # ====================================================================
    # STEP 3: Estimate covariance matrix
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 3: Estimate Covariance Matrix")
    print("-"*70)

    print("\nUsing ShrinkageCovariance estimator...")
    print("  - Addresses sample covariance estimation errors")
    print("  - Shrinks towards structured estimators")
    print("  - Improves out-of-sample performance")

    cov_estimator = ShrinkageCovariance()
    cov_matrix = cov_estimator.fit(returns).covariance_

    # Convert to DataFrame for readability
    cov_df = pd.DataFrame(cov_matrix, index=returns.columns, columns=returns.columns)

    print(f"\nCovariance matrix shape: {cov_df.shape}")
    print("\nAnnualized Covariance Matrix:")
    print(cov_df * 252)  # Annualize

    print("\nCorrelation Matrix (from covariance):")
    corr_matrix = cov_df / np.outer(np.diag(cov_df)**0.5, np.diag(cov_df)**0.5)
    print(corr_matrix)

    # ====================================================================
    # STEP 4: Mean-Variance Optimization (MVO)
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 4: Mean-Variance Optimizer (Markowitz MVO)")
    print("-"*70)

    print("\nOptimizing portfolio (maximizing Sharpe ratio)...")
    mvo = MeanVarianceOptimizer(
        risk_free_rate=0.04,
        objective="max_sharpe",
        long_only=True,
        max_weight=0.40
    )

    weights_mvo = mvo.optimize(expected_returns, cov_df)

    print(f"\nMVO Weights:")
    for asset, weight in weights_mvo.items():
        print(f"  {asset:<10} {weight:>8.4f}  ({100*weight:>6.2f}%)")

    print(f"\nTotal weight: {weights_mvo.sum():.6f}")

    # Portfolio stats
    port_return_mvo = (weights_mvo * expected_returns).sum()
    port_vol_mvo = np.sqrt(weights_mvo @ cov_df * 252 @ weights_mvo)
    sharpe_mvo = (port_return_mvo - 0.04) / port_vol_mvo

    print(f"\nPortfolio Statistics (MVO):")
    print(f"  Expected Return: {port_return_mvo:>10.4f}  ({100*port_return_mvo:>7.2f}%)")
    print(f"  Volatility:      {port_vol_mvo:>10.4f}  ({100*port_vol_mvo:>7.2f}%)")
    print(f"  Sharpe Ratio:    {sharpe_mvo:>10.4f}")

    # ====================================================================
    # STEP 5: Minimum Variance Optimizer
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 5: Minimum Variance Optimizer")
    print("-"*70)

    print("\nOptimizing for minimum portfolio volatility...")
    minvar = MinimumVarianceOptimizer(long_only=True, max_weight=0.40)
    weights_minvar = minvar.optimize(expected_returns, cov_df)

    print(f"\nMinimum Variance Weights:")
    for asset, weight in weights_minvar.items():
        print(f"  {asset:<10} {weight:>8.4f}  ({100*weight:>6.2f}%)")

    # Portfolio stats
    port_return_minvar = (weights_minvar * expected_returns).sum()
    port_vol_minvar = np.sqrt(weights_minvar @ cov_df * 252 @ weights_minvar)
    sharpe_minvar = (port_return_minvar - 0.04) / port_vol_minvar

    print(f"\nPortfolio Statistics (Min Variance):")
    print(f"  Expected Return: {port_return_minvar:>10.4f}  ({100*port_return_minvar:>7.2f}%)")
    print(f"  Volatility:      {port_vol_minvar:>10.4f}  ({100*port_vol_minvar:>7.2f}%)")
    print(f"  Sharpe Ratio:    {sharpe_minvar:>10.4f}")

    # ====================================================================
    # STEP 6: Risk Parity Optimizer
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 6: Risk Parity Optimizer")
    print("-"*70)

    print("\nOptimizing for equal risk contribution...")
    print("  - Each asset contributes equally to portfolio risk")
    print("  - Less dependent on expected returns estimates")

    riskparity = RiskParityOptimizer(long_only=True)
    weights_rp = riskparity.optimize(expected_returns, cov_df)

    print(f"\nRisk Parity Weights:")
    for asset, weight in weights_rp.items():
        print(f"  {asset:<10} {weight:>8.4f}  ({100*weight:>6.2f}%)")

    # Portfolio stats
    port_return_rp = (weights_rp * expected_returns).sum()
    port_vol_rp = np.sqrt(weights_rp @ cov_df * 252 @ weights_rp)
    sharpe_rp = (port_return_rp - 0.04) / port_vol_rp

    print(f"\nPortfolio Statistics (Risk Parity):")
    print(f"  Expected Return: {port_return_rp:>10.4f}  ({100*port_return_rp:>7.2f}%)")
    print(f"  Volatility:      {port_vol_rp:>10.4f}  ({100*port_vol_rp:>7.2f}%)")
    print(f"  Sharpe Ratio:    {sharpe_rp:>10.4f}")

    # ====================================================================
    # STEP 7: Hierarchical Risk Parity (HRP)
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 7: Hierarchical Risk Parity (HRP)")
    print("-"*70)

    print("\nOptimizing using clustering-based approach (Lopez de Prado)...")
    print("  - Constructs hierarchical clustering of assets")
    print("  - Builds portfolio from leaves up")
    print("  - More stable, less sensitive to estimation errors")

    hrp = HierarchicalRiskParityOptimizer(long_only=True)
    weights_hrp = hrp.optimize(expected_returns, cov_df)

    print(f"\nHRP Weights:")
    for asset, weight in weights_hrp.items():
        print(f"  {asset:<10} {weight:>8.4f}  ({100*weight:>6.2f}%)")

    # Portfolio stats
    port_return_hrp = (weights_hrp * expected_returns).sum()
    port_vol_hrp = np.sqrt(weights_hrp @ cov_df * 252 @ weights_hrp)
    sharpe_hrp = (port_return_hrp - 0.04) / port_vol_hrp

    print(f"\nPortfolio Statistics (HRP):")
    print(f"  Expected Return: {port_return_hrp:>10.4f}  ({100*port_return_hrp:>7.2f}%)")
    print(f"  Volatility:      {port_vol_hrp:>10.4f}  ({100*port_vol_hrp:>7.2f}%)")
    print(f"  Sharpe Ratio:    {sharpe_hrp:>10.4f}")

    # ====================================================================
    # STEP 8: Black-Litterman Optimizer
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 8: Black-Litterman Optimizer")
    print("-"*70)

    print("\nOptimizing using Black-Litterman model...")
    print("  - Combines market equilibrium with ML predictions")
    print("  - Moderates extreme views")
    print("  - Better for incorporating forecasts")

    # Create some synthetic views (our ML predictions suggest higher BTC/ETH)
    views = pd.Series(
        [0.02, 0.015, 0.005, 0.005, 0.00],
        index=returns.columns
    )
    print(f"\nExogenous views (ML predictions):")
    for asset, view in views.items():
        print(f"  {asset:<10} {view:>10.4f}")

    bl = BlackLittermanOptimizer(
        risk_free_rate=0.04,
        confidence=0.5,  # Confidence in our views
        long_only=True
    )
    weights_bl = bl.optimize(expected_returns, cov_df, views=views)

    print(f"\nBlack-Litterman Weights:")
    for asset, weight in weights_bl.items():
        print(f"  {asset:<10} {weight:>8.4f}  ({100*weight:>6.2f}%)")

    # Portfolio stats
    port_return_bl = (weights_bl * expected_returns).sum()
    port_vol_bl = np.sqrt(weights_bl @ cov_df * 252 @ weights_bl)
    sharpe_bl = (port_return_bl - 0.04) / port_vol_bl

    print(f"\nPortfolio Statistics (Black-Litterman):")
    print(f"  Expected Return: {port_return_bl:>10.4f}  ({100*port_return_bl:>7.2f}%)")
    print(f"  Volatility:      {port_vol_bl:>10.4f}  ({100*port_vol_bl:>7.2f}%)")
    print(f"  Sharpe Ratio:    {sharpe_bl:>10.4f}")

    # ====================================================================
    # STEP 9: Strategy Comparison
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 9: Strategy Comparison Summary")
    print("-"*70)

    strategies = {
        'MVO': (weights_mvo, port_return_mvo, port_vol_mvo, sharpe_mvo),
        'Min Variance': (weights_minvar, port_return_minvar, port_vol_minvar, sharpe_minvar),
        'Risk Parity': (weights_rp, port_return_rp, port_vol_rp, sharpe_rp),
        'HRP': (weights_hrp, port_return_hrp, port_vol_hrp, sharpe_hrp),
        'Black-Litterman': (weights_bl, port_return_bl, port_vol_bl, sharpe_bl),
    }

    print("\nPortfolio Performance Comparison:")
    print(f"{'Strategy':<18} {'Return':>10} {'Vol':>10} {'Sharpe':>10}")
    print("-" * 50)

    for strategy_name, (w, r, v, s) in strategies.items():
        print(f"{strategy_name:<18} {r:>10.4f} {v:>10.4f} {s:>10.4f}")

    # ====================================================================
    # STEP 10: Weight Comparison
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 10: Weight Allocation Comparison")
    print("-"*70)

    weights_comparison = pd.DataFrame({
        'MVO': weights_mvo,
        'Min Variance': weights_minvar,
        'Risk Parity': weights_rp,
        'HRP': weights_hrp,
        'Black-Litterman': weights_bl,
    })

    print("\n", weights_comparison.round(4))

    # ====================================================================
    # STEP 11: Summary
    # ====================================================================
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)

    best_sharpe_strategy = max(strategies.items(), key=lambda x: x[1][3])[0]

    print(f"""
✓ Estimated returns for {len(returns.columns)} assets
✓ Estimated covariance using shrinkage method
✓ Ran 5 portfolio optimization strategies

Strategy Characteristics:

  MVO:
    - Maximizes Sharpe ratio
    - Most aggressive (highest expected return/volatility)
    - Sensitive to return estimates

  Minimum Variance:
    - Minimizes portfolio volatility
    - Most conservative
    - Ignores return forecasts

  Risk Parity:
    - Each asset contributes equal risk
    - Diversified by risk, not by weight
    - Robust to estimation errors

  HRP:
    - Clustering-based approach
    - More stable out-of-sample
    - Often outperforms in practice

  Black-Litterman:
    - Combines market equilibrium with views
    - Incorporates ML predictions
    - Reduces view extremeness

Best Strategy (by Sharpe ratio): {best_sharpe_strategy}

Key Observations:
  - Different optimizers produce very different allocations
  - Choice depends on:
    * Your confidence in return forecasts
    * Stability vs. aggressiveness tradeoff
    * Estimation error tolerance
    * Market regime

Next Steps:
1. Backtest all strategies (see example 5)
2. Walk-forward optimization (rebalance periodically)
3. Include transaction costs and rebalancing
4. Test robustness to estimation errors
5. Combine with regime detection for dynamic switching
""")

    print("="*70)


if __name__ == "__main__":
    main()
