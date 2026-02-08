"""
Integration Test for New Modules: advanced_features, regime_detector, adaptive_risk

Tests all three modules with synthetic crypto-like data.
Verifies:
  1. AdvancedFeatureEngineer.compute_all()
  2. HMMRegimeDetector.fit() and predict_regime()
  3. MomentumRegimeClassifier.classify()
  4. CDaRConstrainedOptimizer.compute_cdar()
  5. AdaptiveRiskManager.get_risk_report()

Generates synthetic returns with ~2% daily volatility, 500 periods.
"""

import sys
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# Add project root to path
sys.path.insert(0, '/sessions/clever-fervent-gauss/mnt/FINA4380')

from models.advanced_features import AdvancedFeatureEngineer
from models.regime_detector import HMMRegimeDetector, MomentumRegimeClassifier
from models.adaptive_risk import CDaRConstrainedOptimizer, AdaptiveRiskManager


def generate_synthetic_returns(n_periods=500, n_assets=3, daily_vol=0.02, seed=42):
    """
    Generate synthetic crypto-like returns.

    Args:
        n_periods: Number of trading periods
        n_assets: Number of assets
        daily_vol: Daily volatility (e.g., 0.02 = 2%)
        seed: Random seed

    Returns:
        pd.DataFrame of returns with shape (n_periods, n_assets)
    """
    np.random.seed(seed)

    # Create realistic crypto-like covariance (high correlation, fat tails)
    if n_assets == 3:
        cov = np.array([
            [daily_vol**2, daily_vol**2*0.7, daily_vol**2*0.5],
            [daily_vol**2*0.7, daily_vol**2, daily_vol**2*0.6],
            [daily_vol**2*0.5, daily_vol**2*0.6, (daily_vol*1.5)**2],
        ])
    else:
        cov = np.eye(n_assets) * daily_vol**2

    # Generate returns with slight fat tails
    returns = pd.DataFrame(
        np.random.multivariate_normal(
            mean=[0.0005, 0.0008, 0.0003][:n_assets],
            cov=cov[:n_assets, :n_assets],
            size=n_periods
        ),
        columns=[f'Asset_{i+1}' for i in range(n_assets)]
    )

    return returns


def test_advanced_features(returns_df):
    """Test AdvancedFeatureEngineer.compute_all()"""
    print("\n" + "="*70)
    print("TEST 1: Advanced Feature Engineer")
    print("="*70)

    engineer = AdvancedFeatureEngineer(random_state=42, verbose=True)

    try:
        # Create a DataFrame with log_return_1 column (required by compute_all)
        df_with_returns = returns_df[['Asset_1']].copy()
        df_with_returns.rename(columns={'Asset_1': 'log_return_1'}, inplace=True)

        features = engineer.compute_all(df_with_returns, returns_col='log_return_1')
        print(f"✓ compute_all() executed successfully")
        print(f"  Features shape: {features.shape}")
        print(f"  Feature columns: {features.columns.tolist()}")
        print(f"  Non-NaN rows: {features.notna().sum().sum()} out of {features.size}")
        print(f"  Latest features:\n{features.iloc[-5:]}")
        return features
    except Exception as e:
        print(f"✗ ERROR in compute_all(): {e}")
        import traceback
        traceback.print_exc()
        return None


def test_hmm_regime_detector(returns_df):
    """Test HMMRegimeDetector.fit() and predict_regime()"""
    print("\n" + "="*70)
    print("TEST 2: HMM Regime Detector")
    print("="*70)

    detector = HMMRegimeDetector(n_states=3, n_iter=50, random_state=42)

    try:
        # Fit the model
        detector.fit(returns_df['Asset_1'])
        print(f"✓ fit() executed successfully")

        # Get regime probabilities (predict_regime returns probabilities)
        regime_probs = detector.predict_regime(returns_df['Asset_1'])
        print(f"✓ predict_regime() executed successfully (returns probabilities)")
        print(f"  Regime probabilities shape: {regime_probs.shape}")
        print(f"  Regime columns: {regime_probs.columns.tolist()}")

        # Get regime labels (most likely regime)
        regime_labels = regime_probs.idxmax(axis=1).values
        print(f"  Most likely regime labels shape: {regime_labels.shape}")
        unique_regimes = np.unique(regime_labels)
        print(f"  Unique regimes: {unique_regimes}")
        regime_counts = {}
        for regime in unique_regimes:
            regime_counts[f"regime_{regime}"] = (regime_labels == regime).sum()
        print(f"  Regime counts: {regime_counts}")
        print(f"  Latest probabilities:\n{regime_probs.iloc[-5:]}")

        return regime_labels, regime_probs
    except Exception as e:
        print(f"✗ ERROR in HMMRegimeDetector: {e}")
        import traceback
        traceback.print_exc()
        return None, None


def test_momentum_classifier(returns_df):
    """Test MomentumRegimeClassifier.classify()"""
    print("\n" + "="*70)
    print("TEST 3: Momentum Regime Classifier")
    print("="*70)

    classifier = MomentumRegimeClassifier(random_state=42)

    try:
        momentum_result = classifier.classify(returns_df['Asset_1'])
        print(f"✓ classify() executed successfully")
        print(f"  Result shape: {momentum_result.shape}")
        print(f"  Result columns: {momentum_result.columns.tolist()}")
        print(f"  Result info:\n{momentum_result.head()}")
        return momentum_result
    except Exception as e:
        print(f"✗ ERROR in MomentumRegimeClassifier: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_cdar_optimizer(returns_df):
    """Test CDaRConstrainedOptimizer.compute_cdar()"""
    print("\n" + "="*70)
    print("TEST 4: CDaR Optimizer")
    print("="*70)

    optimizer = CDaRConstrainedOptimizer(alpha=0.90, max_cdar=0.20, lookback=252)

    try:
        cdar_values = {}
        for asset in returns_df.columns:
            cdar = optimizer.compute_cdar(returns_df[asset], alpha=0.90)
            cdar_values[asset] = cdar

        print(f"✓ compute_cdar() executed successfully for all assets")
        print(f"  CDaR values: {cdar_values}")

        # Also test optimization
        expected_returns = returns_df.mean() * 252
        cov_matrix = returns_df.cov() * 252
        weights = optimizer.optimize_with_cdar(
            expected_returns=expected_returns,
            cov_matrix=cov_matrix,
            historical_returns=returns_df,
            risk_free_rate=0.04,
        )
        print(f"✓ optimize_with_cdar() executed successfully")
        print(f"  Optimal weights:\n{weights}")
        print(f"  Weights sum: {weights.sum():.4f}")

        return cdar_values, weights
    except Exception as e:
        print(f"✗ ERROR in CDaRConstrainedOptimizer: {e}")
        return None, None


def test_adaptive_risk_manager(returns_df):
    """Test AdaptiveRiskManager.get_risk_report()"""
    print("\n" + "="*70)
    print("TEST 5: Adaptive Risk Manager")
    print("="*70)

    risk_mgr = AdaptiveRiskManager(
        cdar_alpha=0.90,
        max_cdar=0.25,
        regime_aware=True,
    )

    try:
        risk_report = risk_mgr.get_risk_report(returns_df)
        print(f"✓ get_risk_report() executed successfully")
        print(f"\n  Risk Report Summary:")
        print(f"  ├─ Current Drawdown: {risk_report['current_drawdown']:.4f} ({risk_report['current_drawdown']*100:.2f}%)")
        print(f"  ├─ CDaR(90%): {risk_report['cdar_90']:.4f} ({risk_report['cdar_90']*100:.2f}%)")
        print(f"  ├─ VaR(95%): {risk_report['var_95']:.4f} ({risk_report['var_95']*100:.2f}%)")
        print(f"  ├─ Realized Volatility: {risk_report['realized_volatility']:.4f} ({risk_report['realized_volatility']*100:.2f}%)")
        print(f"  ├─ Risk State: {risk_report['risk_state']}")
        print(f"  ├─ Position Limits:")
        for asset, limit in risk_report['position_limits'].items():
            print(f"  │  └─ {asset}: {limit:.4f} ({limit*100:.2f}%)")
        print(f"  └─ Risk Budget:")
        for key, val in risk_report['risk_budget'].items():
            if isinstance(val, float):
                print(f"     └─ {key}: {val:.4f}" + (f" ({val*100:.2f}%)" if val < 1 else ""))

        return risk_report
    except Exception as e:
        print(f"✗ ERROR in AdaptiveRiskManager: {e}")
        return None


def main():
    """Run all integration tests"""
    print("\n" + "="*70)
    print("FINA4380 NEW MODULES INTEGRATION TEST")
    print("="*70)
    print(f"Timestamp: {datetime.now().isoformat()}")

    # Generate synthetic data
    print("\nGenerating synthetic crypto-like returns...")
    returns_df = generate_synthetic_returns(n_periods=500, n_assets=3, daily_vol=0.02, seed=42)
    print(f"✓ Generated {returns_df.shape[0]} periods × {returns_df.shape[1]} assets")
    print(f"  Mean daily returns: {returns_df.mean().values}")
    print(f"  Daily volatility: {returns_df.std().values}")
    print(f"  Annualized volatility: {(returns_df.std() * np.sqrt(252)).values}")

    # Run tests
    features = test_advanced_features(returns_df)
    regime_labels, regime_probs = test_hmm_regime_detector(returns_df)
    momentum_regimes = test_momentum_classifier(returns_df)
    cdar_values, optimal_weights = test_cdar_optimizer(returns_df)
    risk_report = test_adaptive_risk_manager(returns_df)

    # Summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)

    tests_passed = sum([
        features is not None,
        regime_labels is not None,
        momentum_regimes is not None,
        cdar_values is not None,
        risk_report is not None,
    ])
    tests_total = 5

    print(f"Tests Passed: {tests_passed}/{tests_total}")

    if tests_passed == tests_total:
        print("\n✓ ALL TESTS PASSED")
    else:
        print(f"\n⚠ {tests_total - tests_passed} TEST(S) FAILED")

    # Final summary statistics
    print("\n" + "="*70)
    print("FINAL SUMMARY")
    print("="*70)
    if features is not None:
        print(f"\n1. Advanced Features Generated:")
        print(f"   - Total features: {len(features.columns)}")
        print(f"   - Complete rows (no NaN): {(features.notna().all(axis=1)).sum()}")

    if regime_labels is not None:
        print(f"\n2. Regime Detection:")
        print(f"   - Total regimes: {len(np.unique(regime_labels))}")
        print(f"   - Distribution: {pd.Series(regime_labels).value_counts().to_dict()}")

    if momentum_regimes is not None:
        print(f"\n3. Momentum Classification:")
        if isinstance(momentum_regimes, pd.DataFrame):
            print(f"   - Result columns: {momentum_regimes.columns.tolist()}")
        else:
            print(f"   - Regime types: {list(momentum_regimes.unique())}")

    if cdar_values is not None:
        print(f"\n4. Risk Metrics (CDaR):")
        for asset, cdar in cdar_values.items():
            print(f"   - {asset}: {cdar:.4f} ({cdar*100:.2f}%)")

    if risk_report is not None:
        print(f"\n5. Portfolio Risk Management:")
        print(f"   - Risk State: {risk_report['risk_state']}")
        print(f"   - Portfolio CDaR: {risk_report['cdar_90']:.4f} ({risk_report['cdar_90']*100:.2f}%)")
        print(f"   - Portfolio Volatility: {risk_report['realized_volatility']:.4f} ({risk_report['realized_volatility']*100:.2f}%)")

    print("\n" + "="*70)


if __name__ == "__main__":
    main()
