# Adaptive Risk Module (adaptive_risk.py)

## Overview

Production-grade risk management module for crypto portfolio optimization, reverse-engineered from hedge fund research. Integrates advanced risk models including Conditional Drawdown-at-Risk (CDaR) constraints, liquidity-aware risk estimation, and regime-aware covariance modeling.

**File**: `/sessions/clever-fervent-gauss/mnt/FINA4380/models/adaptive_risk.py`  
**Lines**: 783 lines of production code  
**Dependencies**: numpy, pandas, scipy

---

## Class 1: CDaRConstrainedOptimizer

Extends portfolio optimization with tail-risk constraints suitable for crypto's fat-tailed distributions.

### Key Methods

#### `compute_cdar(returns: pd.Series, alpha: float = 0.90) -> float`

Computes Conditional Drawdown-at-Risk from a return series.

**Algorithm**:
1. Compute cumulative returns (wealth path)
2. Track running maximum (high water mark)
3. Calculate drawdown series = (HWM - cumulative) / HWM
4. Sort drawdowns and return mean of worst (1-alpha) proportion

**Example**:
```python
optimizer = CDaRConstrainedOptimizer(alpha=0.90)
cdar = optimizer.compute_cdar(returns_series)  # e.g., 0.18 = 18% average worst-case DD
```

#### `optimize_with_cdar(...) -> pd.Series`

Solves MVO with CDaR constraints:

```python
weights = optimizer.optimize_with_cdar(
    expected_returns,
    cov_matrix,
    historical_returns,
    max_cdar=0.20  # Portfolio CDaR <= 20%
)
```

**Uses scipy.optimize.minimize** with:
- Objective: Maximize Sharpe ratio
- Constraint: CDaR(portfolio) <= max_cdar
- Bounds: long_only with per-asset limits

---

## Class 2: LiquidityAwareRiskModel

Incorporates order book microstructure into risk estimation (Theme 10).

### Key Methods

#### `compute_liquidity_adjusted_cov(returns, volumes=None) -> pd.DataFrame`

Adjusts covariance matrix for liquidity premiums.

**Algorithm**:
- If volume data available: Use volume-weighted price impact
- Otherwise: Use realized volatility as liquidity proxy (high vol = lower liquidity)
- Inflate variances of illiquid assets (1.0x to 2.0x factor)
- Preserve positive-definiteness by proportional scaling

**Example**:
```python
liq_model = LiquidityAwareRiskModel()
adj_cov = liq_model.compute_liquidity_adjusted_cov(returns_df, volumes_df)
```

#### `compute_symmetry_stress(bid_volumes=None, ask_volumes=None) -> float`

Measures order book asymmetry (liquidity stress indicator).

Returns: 0.0 (symmetric) to 1.0 (extreme imbalance)

#### `get_risk_state(returns, volumes=None) -> str`

Classifies market state based on drawdown, volatility, and liquidity:

| State | Condition |
|-------|-----------|
| LOW_RISK | DD < 5%, Vol < 60% ann., Stress < 0.2 |
| MODERATE_RISK | DD 5-15%, Vol 60-100%, Stress 0.2-0.5 |
| HIGH_RISK | DD > 15%, Vol > 100%, Stress > 0.5 |

---

## Class 3: RegimeAwareCovarianceEstimator

Regime-conditioned covariance estimation, integrates with regime_detector.py.

### Key Methods

#### `estimate(returns, regime_probs=None) -> pd.DataFrame`

Blends covariance matrices weighted by regime probabilities.

**Algorithm**:
1. For each regime k: compute cov_k from returns when P(regime_k) > 0.5
2. Get current regime probabilities from regime_probs.iloc[-1]
3. Blend: cov = Σ_k γ_k * cov_k

Fallback: EWMA covariance if regime_probs not provided.

**Example**:
```python
from models.regime_detector import HMMRegimeDetector

detector = HMMRegimeDetector()
detector.fit(returns)
regime_probs = detector.predict_regime_prob(returns)

estimator = RegimeAwareCovarianceEstimator(n_regimes=3)
regime_cov = estimator.estimate(returns, regime_probs)
```

#### `estimate_regime_specific(returns, regime_labels) -> dict`

Returns separate covariance matrix for each regime.

---

## Class 4: AdaptiveRiskManager

Top-level integration of all components. Provides position limits, risk budgets, and comprehensive reporting.

### Key Methods

#### `compute_position_limits(returns, regime_probs=None) -> pd.Series`

Computes per-asset position limits based on risk state.

**Logic**:
- LOW_RISK: 40% max per asset
- MODERATE_RISK: 25% max per asset
- HIGH_RISK: 10% max per asset
- Adjusted by realized volatility and liquidity

#### `compute_risk_budget(returns) -> dict`

Allocates risk budgets across dimensions:

```python
budget = {
    'max_drawdown_budget': 0.25,      # Portfolio can lose 25%
    'vol_budget': 0.60,               # Annual vol limit = 60%
    'tail_risk_budget': 0.15,         # VaR/CDaR limit = 15%
    'var_95': -0.0396,                # Value-at-Risk (95% confidence)
    'cdar_90': 0.4521,                # Conditional Drawdown-at-Risk
}
```

#### `get_risk_report(returns, regime_probs=None) -> dict`

Comprehensive risk report with all key metrics:

```python
report = risk_mgr.get_risk_report(returns_df)
# Returns:
# {
#     'current_drawdown': 0.15,
#     'cdar_90': 0.18,
#     'var_95': -0.0396,
#     'realized_volatility': 0.45,
#     'risk_state': 'MODERATE_RISK',
#     'position_limits': {'BTC': 0.25, 'ETH': 0.22, ...},
#     'risk_budget': {...},
#     'timestamp': '2025-02-07T...'
# }
```

---

## Usage Example

```python
import pandas as pd
from models.adaptive_risk import AdaptiveRiskManager
from models.regime_detector import HMMRegimeDetector

# Load historical returns
returns = pd.read_csv('crypto_returns.csv', index_col=0, parse_dates=True)

# Initialize risk manager
risk_mgr = AdaptiveRiskManager(
    cdar_alpha=0.90,    # CDaR confidence
    max_cdar=0.25,      # Max 25% portfolio CDaR
    regime_aware=True
)

# (Optional) Get regime probabilities
detector = HMMRegimeDetector(n_states=3)
detector.fit(returns.iloc[:, 0])  # Use first asset for regime detection
regime_probs = detector.predict_regime_prob(returns)

# Get comprehensive risk report
report = risk_mgr.get_risk_report(returns, regime_probs)

# Extract position limits for portfolio construction
position_limits = pd.Series(report['position_limits'])
print(position_limits)

# Monitor risk budget
risk_budget = report['risk_budget']
print(f"Current vol: {report['realized_volatility']:.2%} / {risk_budget['vol_budget']:.2%}")
```

---

## Integration with Existing Models

### With portfolio_optimizer.py

```python
from models.portfolio_optimizer import MeanVarianceOptimizer
from models.adaptive_risk import CDaRConstrainedOptimizer

# Get optimal weights with CDaR constraint
cdar_opt = CDaRConstrainedOptimizer(max_cdar=0.20)
weights = cdar_opt.optimize_with_cdar(
    expected_returns,
    cov_matrix,
    historical_returns
)
```

### With regime_detector.py

```python
from models.regime_detector import HMMRegimeDetector
from models.adaptive_risk import RegimeAwareCovarianceEstimator

detector = HMMRegimeDetector()
detector.fit(returns.iloc[:, 0])
regime_probs = detector.predict_regime_prob(returns)

estimator = RegimeAwareCovarianceEstimator()
regime_cov = estimator.estimate(returns, regime_probs)
```

### With risk_models.py

```python
from models.risk_models import ShrinkageCovariance
from models.adaptive_risk import LiquidityAwareRiskModel

# Estimate base covariance
cov = ShrinkageCovariance().estimate(returns)

# Adjust for liquidity
liq_model = LiquidityAwareRiskModel()
adj_cov = liq_model.compute_liquidity_adjusted_cov(returns, volumes)
```

---

## Key Design Principles

1. **Fat Tails**: CDaR (alpha=0.90) suited to crypto's leptokurtic distributions
2. **Regime-Aware**: Covariance adapts to market state (accumulation vs. crisis)
3. **Liquidity Integration**: Explicit modeling of order book microstructure
4. **Production-Grade**: Error handling, logging, type hints throughout
5. **Modularity**: Each class can be used independently or integrated

---

## Parameters & Defaults

| Parameter | Default | Range | Meaning |
|-----------|---------|-------|---------|
| cdar_alpha | 0.90 | (0, 1) | CDaR confidence (0.90 = worst 10%) |
| max_cdar | 0.20 | (0, 1) | Portfolio CDaR constraint |
| lookback | 252 | > 0 | Periods for drawdown calculation |
| n_regimes | 3 | > 0 | Number of market regimes |
| depth_levels | [1,5,10] | - | Order book depths (%) |

---

## Testing & Validation

Module includes built-in demo (run `python adaptive_risk.py`):

```
[1] CDaR Computation         - Verify tail-risk metric calculation
[2] Liquidity-Aware Risk     - Test risk state classification
[3] Regime-Aware Covariance  - Validate regime blending logic
[4] Adaptive Risk Manager    - Full integration test
```

---

## Performance Notes

- **Computation**: O(n²) for n assets (covariance), O(T) for CDaR (T periods)
- **Memory**: O(n²) for covariance matrices
- **Suitable Scale**: 10-100+ assets, daily to hourly data

---

## References

- CDaR: Conditional Value-at-Risk (Rockafellar & Uryasev, 2000)
- Regime Detection: Hidden Markov Models (Hamilton, 1989)
- Liquidity: Bid-Ask Spread & Market Microstructure Theory (O'Hara, 1997)
- Covariance: Ledoit-Wolf Shrinkage, EWMA, DCC-GARCH (Engle, 2002)

