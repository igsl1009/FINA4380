"""
Example 3: Return Prediction Models

This example demonstrates:
1. Create synthetic features and targets
2. Train RandomForest, XGBoost, and Ensemble models
3. Time-series aware train/test split (first 80%, last 20%)
4. Evaluate each model on test set (MSE, RMSE, MAE, R2, IC, Directional Accuracy)
5. Show feature importance for tree-based models
6. Run time-series cross-validation (walk-forward)
7. Compare all 3 models side-by-side

Key concepts:
- Time-series: NEVER shuffle data, use sequential split
- Ensemble combines strengths of multiple models
- Feature importance shows which variables drive predictions
- Cross-validation validates robustness across time periods
- Directional accuracy matters more than magnitude for trading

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

from models.return_predictor import (
    RandomForestPredictor,
    XGBoostPredictor,
    EnsemblePredictor
)

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def create_synthetic_features_targets(num_rows: int = 500) -> tuple:
    """
    Create synthetic feature matrix and target returns.

    Returns:
        X: DataFrame with {num_rows} x 20 features
        y: Series with {num_rows} target returns
    """
    print(f"\nGenerating synthetic features and targets ({num_rows} rows)...")

    np.random.seed(42)

    # Create timestamps
    start_date = datetime(2023, 1, 1)
    timestamps = [start_date + timedelta(hours=i) for i in range(num_rows)]

    # Generate feature matrix (20 features)
    # Simulate: returns, momentum, volatility, volume ratios, sentiment, etc.
    X = pd.DataFrame(
        np.random.randn(num_rows, 20),
        columns=[f"feature_{i:02d}" for i in range(20)],
        index=pd.DatetimeIndex(timestamps)
    )

    # Create structured features with some signal
    X['momentum_5'] = np.random.randn(num_rows) * 0.5
    X['momentum_10'] = X['momentum_5'].rolling(5).mean()
    X['volatility'] = np.abs(np.random.randn(num_rows))
    X['volume_ratio'] = np.random.uniform(0.5, 2.0, num_rows)
    X['sentiment'] = np.random.uniform(-1, 1, num_rows)

    # Create target with some predictable signal from features
    # y should have some correlation with features to make model learning possible
    signal = (
        0.5 * X['momentum_5'] +
        0.3 * X['momentum_10'] +
        -0.2 * X['volatility'] +
        0.4 * X['volume_ratio'] +
        0.2 * X['sentiment']
    )

    # Add noise
    noise = np.random.randn(num_rows) * 0.3
    y = pd.Series(signal + noise, index=X.index, name='fwd_return')

    print(f"✓ Generated X: {X.shape}, y: {y.shape}")
    return X, y


def main():
    """Main return prediction workflow."""

    print("\n" + "="*70)
    print("EXAMPLE 3: RETURN PREDICTION MODELS")
    print("="*70)

    # ====================================================================
    # STEP 1: Create synthetic data
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 1: Generate Synthetic Features and Targets")
    print("-"*70)

    X, y = create_synthetic_features_targets(num_rows=500)

    print(f"\nFeature matrix (X):")
    print(f"  Shape: {X.shape}")
    print(f"  Columns: {list(X.columns)}")

    print(f"\nTarget vector (y):")
    print(f"  Shape: {y.shape}")
    print(f"  Mean: {y.mean():.6f}")
    print(f"  Std: {y.std():.6f}")
    print(f"  Min: {y.min():.6f}")
    print(f"  Max: {y.max():.6f}")

    print("\nFirst 5 rows:")
    print(X.head())

    # ====================================================================
    # STEP 2: Time-series aware train/test split
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 2: Time-Series Train/Test Split")
    print("-"*70)

    # IMPORTANT: For time series, we split by time, not randomly
    # Training: first 80%, Testing: last 20%
    split_idx = int(len(X) * 0.8)

    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    print(f"\nSplit methodology: Sequential (NOT random shuffle)")
    print(f"  Training period: {X_train.index[0]} to {X_train.index[-1]}")
    print(f"  Training samples: {len(X_train)}")
    print(f"\n  Test period: {X_test.index[0]} to {X_test.index[-1]}")
    print(f"  Test samples: {len(X_test)}")

    print(f"\nTrain/Test split ratio: {100*len(X_train)/len(X):.1f}% / {100*len(X_test)/len(X):.1f}%")

    # ====================================================================
    # STEP 3: Train Random Forest model
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 3: Train RandomForest Predictor")
    print("-"*70)

    print("\nTraining RandomForestPredictor...")
    print("  - Ensemble of decision trees")
    print("  - Good baseline, handles non-linearity")
    print("  - Provides feature importance")

    rf_model = RandomForestPredictor(
        n_estimators=100,
        max_depth=10,
        name="RandomForest"
    )

    rf_model.fit(X_train, y_train)
    print("✓ RandomForest model trained")

    # Evaluate on test set
    print("\nEvaluating on test set...")
    rf_metrics = rf_model.evaluate(X_test, y_test)

    print("\nRandomForest Metrics:")
    for metric, value in rf_metrics.items():
        if isinstance(value, float):
            print(f"  {metric:.<30} {value:>10.6f}")

    # Feature importance
    print("\nTop 10 Most Important Features (RandomForest):")
    feature_importance = pd.Series(
        rf_model.model.feature_importances_,
        index=X_train.columns
    ).sort_values(ascending=False)
    for i, (feat, importance) in enumerate(feature_importance.head(10).items(), 1):
        print(f"  {i:2d}. {feat:<20} {importance:.6f}")

    # ====================================================================
    # STEP 4: Train XGBoost model
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 4: Train XGBoost Predictor")
    print("-"*70)

    print("\nTraining XGBoostPredictor...")
    print("  - Gradient boosting (sequential trees)")
    print("  - State-of-the-art for tabular data")
    print("  - Typically outperforms random forest")

    xgb_model = XGBoostPredictor(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        name="XGBoost"
    )

    xgb_model.fit(X_train, y_train)
    print("✓ XGBoost model trained")

    # Evaluate on test set
    print("\nEvaluating on test set...")
    xgb_metrics = xgb_model.evaluate(X_test, y_test)

    print("\nXGBoost Metrics:")
    for metric, value in xgb_metrics.items():
        if isinstance(value, float):
            print(f"  {metric:.<30} {value:>10.6f}")

    # Feature importance
    print("\nTop 10 Most Important Features (XGBoost):")
    feature_importance_xgb = pd.Series(
        xgb_model.model.feature_importances_,
        index=X_train.columns
    ).sort_values(ascending=False)
    for i, (feat, importance) in enumerate(feature_importance_xgb.head(10).items(), 1):
        print(f"  {i:2d}. {feat:<20} {importance:.6f}")

    # ====================================================================
    # STEP 5: Train Ensemble model
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 5: Train Ensemble Predictor")
    print("-"*70)

    print("\nTraining EnsemblePredictor...")
    print("  - Combines RandomForest + XGBoost + LSTM")
    print("  - Leverages strengths of all three models")
    print("  - Often reduces overfitting and improves generalization")

    ensemble_model = EnsemblePredictor(
        weights={'rf': 0.3, 'xgb': 0.4, 'lstm': 0.3},
        name="Ensemble"
    )

    # Train ensemble (trains all internal models)
    ensemble_model.fit(X_train, y_train)
    print("✓ Ensemble model trained")

    # Evaluate on test set
    print("\nEvaluating on test set...")
    ensemble_metrics = ensemble_model.evaluate(X_test, y_test)

    print("\nEnsemble Metrics:")
    for metric, value in ensemble_metrics.items():
        if isinstance(value, float):
            print(f"  {metric:.<30} {value:>10.6f}")

    # ====================================================================
    # STEP 6: Cross-validation with TimeSeriesSplit
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 6: Time-Series Cross-Validation")
    print("-"*70)

    print("\nRunning walk-forward cross-validation (5 folds)...")
    print("  - Each fold trains on progressively more data")
    print("  - Tests on data immediately after training period")
    print("  - Mimics real-world deployment scenario")

    # Run cross-validation for each model
    print("\nRandomForest cross-validation...")
    rf_cv_results = rf_model.cross_validate(X, y, n_splits=5)

    print("\nXGBoost cross-validation...")
    xgb_cv_results = xgb_model.cross_validate(X, y, n_splits=5)

    print("\nEnsemble cross-validation...")
    ensemble_cv_results = ensemble_model.cross_validate(X, y, n_splits=5)

    # Print CV summary
    print("\n" + "-"*70)
    print("Cross-Validation Summary (Mean ± Std)")
    print("-"*70)

    for metric in ['rmse', 'mae', 'r2', 'directional_accuracy', 'ic']:
        print(f"\n{metric.upper()}:")

        rf_mean = np.mean(rf_cv_results[metric])
        rf_std = np.std(rf_cv_results[metric])
        print(f"  RandomForest:  {rf_mean:.6f} ± {rf_std:.6f}")

        xgb_mean = np.mean(xgb_cv_results[metric])
        xgb_std = np.std(xgb_cv_results[metric])
        print(f"  XGBoost:       {xgb_mean:.6f} ± {xgb_std:.6f}")

        ensemble_mean = np.mean(ensemble_cv_results[metric])
        ensemble_std = np.std(ensemble_cv_results[metric])
        print(f"  Ensemble:      {ensemble_mean:.6f} ± {ensemble_std:.6f}")

    # ====================================================================
    # STEP 7: Model comparison
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 7: Model Comparison (Test Set)")
    print("-"*70)

    print("\nTest Set Performance Summary:")
    print(f"{'Model':<15} {'RMSE':>10} {'MAE':>10} {'R2':>10} {'Dir.Acc.':>10} {'IC':>10}")
    print("-" * 65)

    print(f"{'RandomForest':<15} {rf_metrics['rmse']:>10.6f} {rf_metrics['mae']:>10.6f} "
          f"{rf_metrics['r2']:>10.6f} {rf_metrics['directional_accuracy']:>10.4f} {rf_metrics['ic']:>10.6f}")

    print(f"{'XGBoost':<15} {xgb_metrics['rmse']:>10.6f} {xgb_metrics['mae']:>10.6f} "
          f"{xgb_metrics['r2']:>10.6f} {xgb_metrics['directional_accuracy']:>10.4f} {xgb_metrics['ic']:>10.6f}")

    print(f"{'Ensemble':<15} {ensemble_metrics['rmse']:>10.6f} {ensemble_metrics['mae']:>10.6f} "
          f"{ensemble_metrics['r2']:>10.6f} {ensemble_metrics['directional_accuracy']:>10.4f} {ensemble_metrics['ic']:>10.6f}")

    # Rank models
    print("\n" + "-"*70)
    print("Model Rankings by Metric")
    print("-"*70)

    metrics_to_rank = ['rmse', 'mae', 'r2']
    for metric in metrics_to_rank:
        is_minimization = metric in ['rmse', 'mae']
        results = {
            'RandomForest': rf_metrics[metric],
            'XGBoost': xgb_metrics[metric],
            'Ensemble': ensemble_metrics[metric],
        }
        sorted_results = sorted(results.items(),
                               key=lambda x: x[1],
                               reverse=not is_minimization)
        print(f"\n{metric.upper()} (lower is better):")
        for i, (model, value) in enumerate(sorted_results, 1):
            print(f"  {i}. {model:<15} {value:.6f}")

    # ====================================================================
    # STEP 8: Predictions
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 8: Generate Predictions on Test Set")
    print("-"*70)

    rf_preds = rf_model.predict(X_test)
    xgb_preds = xgb_model.predict(X_test)
    ensemble_preds = ensemble_model.predict(X_test)

    print(f"\nPredictions shape: {len(rf_preds)}")
    print(f"\nFirst 10 predictions (RandomForest):")
    print(f"  Actual:    {y_test.iloc[:10].values}")
    print(f"  Predicted: {rf_preds[:10]}")

    print(f"\nFirst 10 predictions (XGBoost):")
    print(f"  Predicted: {xgb_preds[:10]}")

    print(f"\nFirst 10 predictions (Ensemble):")
    print(f"  Predicted: {ensemble_preds[:10]}")

    # ====================================================================
    # STEP 9: Summary
    # ====================================================================
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)

    best_model = 'XGBoost' if xgb_metrics['r2'] > rf_metrics['r2'] else 'RandomForest'
    if ensemble_metrics['r2'] > max(rf_metrics['r2'], xgb_metrics['r2']):
        best_model = 'Ensemble'

    print(f"""
✓ Trained 3 return prediction models on {len(X_train)} training samples
✓ Evaluated on {len(X_test)} test samples
✓ Best performing model: {best_model}

Key findings:
  - RandomForest provides good baseline performance
  - XGBoost typically outperforms with better feature interactions
  - Ensemble combines strengths, reducing individual model weaknesses
  - Directional accuracy often matters more than magnitude
  - Information Coefficient (IC) measures ranking ability

Performance metrics explained:
  - RMSE: Penalizes large errors more (for magnitude)
  - MAE: Average absolute error (intuitive scale)
  - R2: Variance explained (0=random, 1=perfect)
  - Dir.Acc.: % of correct signs (up/down prediction)
  - IC: Correlation between predictions and actuals

Next steps:
1. Use predictions as expected returns for optimizer
2. Feed returns + covariance matrix to portfolio optimizer
3. Backtest allocation strategy on out-of-sample data
4. Monitor prediction quality over time (drift detection)

Key lessons:
- Time-series cross-validation is critical for time-series data
- Ensemble methods combine different model strengths
- Feature importance guides feature engineering improvements
- Ensemble usually beats individual models on unseen data
""")

    print("="*70)


if __name__ == "__main__":
    main()
