"""
Example 2: Feature Engineering with FeatureEngineer

This example demonstrates:
1. Create synthetic price and volume data
2. Fit the FeatureEngineer to compute technical and statistical features
3. Transform data to get X (features) and y (target returns)
4. Inspect feature importance and target statistics
5. Transform new data using fitted feature engineer

Key concepts:
- fit_transform() learns feature statistics and creates targets
- transform() applies learned transformations to new data
- Features include: returns, momentum, volatility, lag features
- Target is forward-looking returns (multi-period ahead)
- Missing data is handled gracefully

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

from models.feature_engineer import FeatureEngineer

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def create_synthetic_market_data(num_rows: int = 500) -> pd.DataFrame:
    """
    Create synthetic market data with realistic OHLCV and sentiment features.

    Returns:
        DataFrame with columns:
        - price_ohlcv__open, high, low, close, volume
        - sentiment__fear_greed_index
        - sentiment__sentiment_score
    """
    print(f"\nGenerating synthetic market data ({num_rows} rows)...")

    # Create timestamps
    start_date = datetime(2023, 1, 1)
    timestamps = [start_date + timedelta(hours=i) for i in range(num_rows)]

    # Generate realistic price data using random walk
    np.random.seed(42)
    returns = np.random.normal(0.0005, 0.02, num_rows)
    price = 50000 * np.exp(np.cumsum(returns))

    # Create OHLCV data
    data = {
        'timestamp': timestamps,
        'price_ohlcv__open': price + np.random.uniform(-100, 100, num_rows),
        'price_ohlcv__high': price + np.abs(np.random.uniform(0, 500, num_rows)),
        'price_ohlcv__low': price - np.abs(np.random.uniform(0, 500, num_rows)),
        'price_ohlcv__close': price,
        'price_ohlcv__volume': np.random.uniform(100, 1000, num_rows),
    }

    # Add sentiment features
    data['sentiment__fear_greed_index'] = np.random.uniform(20, 80, num_rows)
    data['sentiment__sentiment_score'] = np.random.uniform(-1, 1, num_rows)

    # Create DataFrame
    df = pd.DataFrame(data)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.set_index('timestamp')

    print(f"✓ Generated synthetic data: shape={df.shape}")
    return df


def main():
    """Main feature engineering workflow."""

    print("\n" + "="*70)
    print("EXAMPLE 2: FEATURE ENGINEERING WITH FEATUREENGINEER")
    print("="*70)

    # ====================================================================
    # STEP 1: Create synthetic data
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 1: Generate Synthetic Market Data")
    print("-"*70)

    df_raw = create_synthetic_market_data(num_rows=500)

    print("\nRaw data columns:")
    for col in df_raw.columns:
        print(f"  - {col}")

    print("\nRaw data shape:", df_raw.shape)
    print("\nFirst 5 rows:")
    print(df_raw.head())

    print("\nData statistics:")
    print(df_raw.describe())

    # ====================================================================
    # STEP 2: Initialize FeatureEngineer
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 2: Initialize FeatureEngineer")
    print("-"*70)

    # Create feature engineer with custom parameters
    target_horizon = 1  # Predict 1 period ahead
    lookback_windows = [5, 10, 20]  # Use 5, 10, 20 period windows

    print(f"\nFeatureEngineer Configuration:")
    print(f"  Target horizon: {target_horizon} periods")
    print(f"  Lookback windows: {lookback_windows}")
    print(f"  Target column: price_ohlcv__close")
    print(f"  Scaler: robust (better for crypto outliers)")

    fe = FeatureEngineer(
        target_horizon=target_horizon,
        lookback_windows=lookback_windows,
        target_col="price_ohlcv__close",
        scaler_type="robust",
        drop_na=True
    )

    print("✓ FeatureEngineer initialized")

    # ====================================================================
    # STEP 3: Fit and transform data
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 3: Fit and Transform Data")
    print("-"*70)

    print("\nFitting feature engineer on training data...")
    print("This step learns:")
    print("  - Feature statistics (mean, std) for scaling")
    print("  - Creates returns (historical and forward-looking)")
    print("  - Computes technical indicators (momentum, volatility)")
    print("  - Generates lag features")

    X, y = fe.fit_transform(df_raw)

    print(f"\n✓ Transformation complete")
    print(f"\nFeature matrix (X):")
    print(f"  Shape: {X.shape}")
    print(f"  Rows: {X.shape[0]}, Columns (features): {X.shape[1]}")

    print(f"\nTarget vector (y):")
    print(f"  Shape: {y.shape}")
    print(f"  Type: Forward-looking returns ({target_horizon} periods ahead)")

    # ====================================================================
    # STEP 4: Inspect features
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 4: Inspect Generated Features")
    print("-"*70)

    print(f"\nFeature names ({len(X.columns)} total):")
    for i, feat in enumerate(X.columns[:20], 1):  # Show first 20
        print(f"  {i}. {feat}")

    if len(X.columns) > 20:
        print(f"  ... and {len(X.columns) - 20} more features")

    print(f"\nFeature categories:")
    return_feats = [c for c in X.columns if 'return' in c.lower()]
    momentum_feats = [c for c in X.columns if 'momentum' in c.lower()]
    vol_feats = [c for c in X.columns if 'vol' in c.lower()]
    print(f"  - Return features: {len(return_feats)}")
    print(f"  - Momentum features: {len(momentum_feats)}")
    print(f"  - Volatility features: {len(vol_feats)}")

    # ====================================================================
    # STEP 5: Analyze target statistics
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 5: Target Variable Statistics")
    print("-"*70)

    print(f"\nTarget (forward returns) statistics:")
    print(f"  Mean: {y.mean():.6f}")
    print(f"  Std: {y.std():.6f}")
    print(f"  Min: {y.min():.6f}")
    print(f"  Max: {y.max():.6f}")
    print(f"  Median: {y.median():.6f}")

    # Count positive/negative returns
    positive = (y > 0).sum()
    negative = (y < 0).sum()
    total = len(y)
    print(f"\nReturn distribution:")
    print(f"  Positive (>0): {positive} ({100*positive/total:.1f}%)")
    print(f"  Negative (<0): {negative} ({100*negative/total:.1f}%)")

    # ====================================================================
    # STEP 6: Feature data quality
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 6: Feature Data Quality")
    print("-"*70)

    print("\nFeature matrix statistics:")
    print(f"  Shape: {X.shape}")
    print(f"  Missing values: {X.isnull().sum().sum()}")

    # Check if features are scaled (robust scaler applied)
    print(f"\nFeature value ranges (should be ~[-3, 3] after robust scaling):")
    print(f"  Min value across all features: {X.values.min():.4f}")
    print(f"  Max value across all features: {X.values.max():.4f}")
    print(f"  Mean across all features: {X.values.mean():.6f}")
    print(f"  Std across all features: {X.values.std():.6f}")

    print("\nFirst 5 rows of features (X):")
    print(X.head())

    print("\nFirst 5 target values (y):")
    print(y.head())

    # ====================================================================
    # STEP 7: Transform new data
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 7: Transform New Data (Out-of-Sample)")
    print("-"*70)

    print("\nCreating fresh synthetic data to transform...")
    df_new = create_synthetic_market_data(num_rows=100)

    print(f"New data shape: {df_new.shape}")

    print("\nApplying learned transformation to new data...")
    X_new = fe.transform(df_new)

    print(f"Transformed new data shape: {X_new.shape}")
    print(f"Expected features ({X.shape[1]}): {X_new.shape[1]}")

    if X_new.shape[1] == X.shape[1]:
        print("✓ New data has same number of features as training")
    else:
        print("✗ Warning: Different number of features")

    print("\nFirst 5 rows of new transformed data:")
    print(X_new.head())

    # ====================================================================
    # STEP 8: Summary and next steps
    # ====================================================================
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)

    print(f"""
✓ Created synthetic market data with {df_raw.shape[0]} observations
✓ Initialized FeatureEngineer with lookback windows: {lookback_windows}
✓ Generated {X.shape[1]} features from raw data
✓ Target: {target_horizon}-period forward returns

Feature breakdown:
  - Technical indicators (momentum, volatility)
  - Lag features (historical returns at different windows)
  - Cross-feature relationships
  - Scaled using RobustScaler (resistant to outliers)

Target statistics:
  - Mean return: {y.mean():.6f}
  - Positive returns: {100*positive/total:.1f}%
  - Win rate: Baseline to beat

Next steps:
1. Use X, y to train return prediction models (see example 3)
2. Predicted returns feed into portfolio optimizer
3. Backtest final allocation strategy
4. Compare performance against benchmarks

Key lessons:
- Feature engineering is critical for ML model performance
- Robust scaling helps with crypto's high volatility
- Time-series specific: must use walk-forward methodology
- Out-of-sample features use fit() statistics from training data
""")

    print("="*70)


if __name__ == "__main__":
    main()
