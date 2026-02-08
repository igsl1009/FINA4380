"""
Example usage of the Regime Detector module for crypto portfolio optimization.

Demonstrates how to integrate regime detection with the broader ML pipeline.
"""

import pandas as pd
import numpy as np
from regime_detector import (
    HMMRegimeDetector,
    MomentumRegimeClassifier,
    RegimeAdaptivePositionSizer
)

def example_regime_detection():
    """Example 1: Basic regime detection on synthetic data."""
    print("\n" + "=" * 70)
    print("EXAMPLE 1: Basic Regime Detection")
    print("=" * 70)

    # Generate synthetic returns
    np.random.seed(42)
    dates = pd.date_range('2023-01-01', periods=252)
    # Create data with regime switches
    regime1 = np.random.randn(80) * 0.01  # Low vol
    regime2 = np.random.randn(86) * 0.025 + 0.001  # Higher vol, trending
    regime3 = np.random.randn(86) * 0.04  # High vol crisis
    returns = pd.Series(
        np.concatenate([regime1, regime2, regime3]),
        index=dates
    )

    # Fit detector
    detector = HMMRegimeDetector(n_states=3, n_iter=50)
    detector.fit(returns)

    # Get regime probabilities
    regimes = detector.predict_regime(returns)
    print(f"\nRegime probabilities computed:")
    print(f"  Shape: {regimes.shape}")
    print(f"\nSample output (indices 0, 80, 166, 251):")
    for idx in [0, 80, 166, 251]:
        probs = regimes.iloc[idx]
        dominant = probs.idxmax()
        print(f"  Day {idx}: {probs.values} (dominant: {dominant})")

    # Get scaling factors
    scaling = detector.get_scaling_factors()
    print(f"\nPosition scaling factors by regime:")
    for state, scale in sorted(scaling.items()):
        print(f"  State {state}: {scale}x")


def example_momentum_classification():
    """Example 2: Momentum regime classification."""
    print("\n" + "=" * 70)
    print("EXAMPLE 2: Momentum Regime Classification")
    print("=" * 70)

    # Generate synthetic data
    np.random.seed(42)
    dates = pd.date_range('2023-01-01', periods=252)

    # Create different momentum regimes
    trending = np.cumsum(np.random.randn(84) * 0.01 + 0.002)  # Trending
    mean_reverting = np.sin(np.linspace(0, 4*np.pi, 84)) * 0.03  # Mean reverting
    random_walk = np.cumsum(np.random.randn(84) * 0.02)  # Random walk

    returns = pd.Series(
        np.concatenate([trending, mean_reverting, random_walk]),
        index=dates
    )
    returns = returns.pct_change().dropna()

    # Classify momentum
    classifier = MomentumRegimeClassifier()
    momentum = classifier.classify(returns)

    print(f"\nMomentum classification computed:")
    print(f"  Shape: {momentum.shape}")
    print(f"\nRegime distribution:")
    print(momentum['regime'].value_counts())

    print(f"\nSample output (indices 10, 50, 100, 150, 200):")
    for idx in [10, 50, 100, 150, 200]:
        row = momentum.iloc[idx]
        print(f"  Day {idx}: H={row['hurst_exponent']:.3f}, AC={row['autocorr_lag1']:.3f}, "
              f"Regime={row['regime']}, Confidence={row['confidence']:.2f}")


def example_position_sizing():
    """Example 3: Adaptive position sizing."""
    print("\n" + "=" * 70)
    print("EXAMPLE 3: Adaptive Position Sizing")
    print("=" * 70)

    # Generate synthetic returns
    np.random.seed(42)
    dates = pd.date_range('2023-01-01', periods=252)
    returns = pd.Series(np.random.randn(252) * 0.02, index=dates)

    # Create sizer with fitted detectors
    detector = HMMRegimeDetector(n_states=3, n_iter=30)
    detector.fit(returns)

    classifier = MomentumRegimeClassifier()

    sizer = RegimeAdaptivePositionSizer(
        base_weight=1.0,
        regime_detector=detector,
        momentum_classifier=classifier
    )

    # Compute scaling factors
    scaling = sizer.compute_scaling(returns)

    print(f"\nPosition scaling computed:")
    print(f"  Shape: {scaling.shape}")
    print(f"  Range: [{scaling.min():.3f}, {scaling.max():.3f}]")
    print(f"  Mean: {scaling.mean():.3f}")
    print(f"\nScaling distribution:")
    print(scaling.describe())

    print(f"\nSample scaling factors (indices 50, 100, 150, 200, 251):")
    for idx in [50, 100, 150, 200, 251]:
        print(f"  Day {idx}: {scaling.iloc[idx]:.3f}x")


def example_feature_extraction():
    """Example 4: Extract regime features for ML pipeline."""
    print("\n" + "=" * 70)
    print("EXAMPLE 4: Regime Features for ML Pipeline")
    print("=" * 70)

    # Generate synthetic returns
    np.random.seed(42)
    dates = pd.date_range('2023-01-01', periods=252)
    returns = pd.Series(np.random.randn(252) * 0.02, index=dates)

    # Create sizer and extract features
    detector = HMMRegimeDetector(n_states=3, n_iter=30)
    detector.fit(returns)

    classifier = MomentumRegimeClassifier()

    sizer = RegimeAdaptivePositionSizer(
        base_weight=1.0,
        regime_detector=detector,
        momentum_classifier=classifier
    )

    features = sizer.get_regime_features(returns)

    print(f"\nRegime feature matrix:")
    print(f"  Shape: {features.shape}")
    print(f"  Columns: {list(features.columns)}")

    print(f"\nFeature statistics:")
    print(features.describe())

    print(f"\nSample feature vectors (indices 100, 150, 200):")
    for idx in [100, 150, 200]:
        print(f"\n  Day {idx}:")
        for col in features.columns:
            val = features[col].iloc[idx]
            if isinstance(val, float):
                print(f"    {col}: {val:.4f}")
            else:
                print(f"    {col}: {val}")


if __name__ == "__main__":
    print("\n" + "#" * 70)
    print("# REGIME DETECTOR MODULE - USAGE EXAMPLES")
    print("#" * 70)

    example_regime_detection()
    example_momentum_classification()
    example_position_sizing()
    example_feature_extraction()

    print("\n" + "=" * 70)
    print("All examples completed successfully!")
    print("=" * 70 + "\n")
