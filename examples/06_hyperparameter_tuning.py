"""
Example 6: Hyperparameter Tuning and Validation

This example demonstrates:
1. Use synthetic features and targets
2. Grid search tuning on RandomForest
3. Random search tuning on XGBoost
4. Bayesian optimization tuning (with try/except for Optuna)
5. Print best parameters and results for each
6. Retrain model with best hyperparameters
7. Validate with WalkForwardValidator and StatisticalTests

Key concepts:
- Hyperparameter tuning improves model performance
- Grid search: exhaustive search over parameter grid
- Random search: samples random parameters (faster for large spaces)
- Bayesian optimization: intelligent sampling based on prior results
- Walk-forward validation: time-series aware cross-validation
- Statistical tests: determine if improvements are significant

This example uses 100% synthetic data for standalone execution.
"""

import sys
import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
import warnings

warnings.filterwarnings("ignore")

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.hyperparameter_tuner import (
    GridSearchTuner,
    RandomSearchTuner,
    BayesianTuner,
)
from models.validation import (
    WalkForwardValidator,
    StatisticalTests,
)
from models.return_predictor import (
    RandomForestPredictor,
    XGBoostPredictor,
)

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def create_synthetic_data(num_rows: int = 500) -> tuple:
    """Create synthetic features and targets for model training."""
    print(f"\nGenerating synthetic training data ({num_rows} rows, 20 features)...")

    np.random.seed(42)

    # Create timestamps
    start_date = datetime(2023, 1, 1)
    timestamps = [start_date + timedelta(hours=i) for i in range(num_rows)]

    # Generate feature matrix
    X = pd.DataFrame(
        np.random.randn(num_rows, 20),
        columns=[f"feature_{i:02d}" for i in range(20)],
        index=pd.DatetimeIndex(timestamps)
    )

    # Add some signal
    X['signal_1'] = np.random.randn(num_rows) * 0.5
    X['signal_2'] = X['signal_1'].rolling(5).mean()

    # Create target with correlation to features
    signal = (
        0.5 * X['signal_1'] +
        0.3 * X['signal_2'] +
        -0.2 * np.abs(X['feature_00'])
    )
    noise = np.random.randn(num_rows) * 0.3
    y = pd.Series(signal + noise, index=X.index, name='target')

    print(f"✓ Data shape: X={X.shape}, y={y.shape}")
    return X, y


def main():
    """Main hyperparameter tuning workflow."""

    print("\n" + "="*70)
    print("EXAMPLE 6: HYPERPARAMETER TUNING AND VALIDATION")
    print("="*70)

    # ====================================================================
    # STEP 1: Generate synthetic data
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 1: Generate Synthetic Training Data")
    print("-"*70)

    X, y = create_synthetic_data(num_rows=500)

    print(f"\nData shape: X={X.shape}, y={y.shape}")
    print(f"Date range: {X.index[0]} to {X.index[-1]}")
    print(f"\nTarget statistics:")
    print(f"  Mean: {y.mean():.6f}")
    print(f"  Std: {y.std():.6f}")
    print(f"  Min: {y.min():.6f}")
    print(f"  Max: {y.max():.6f}")

    # ====================================================================
    # STEP 2: Grid Search Tuning (RandomForest)
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 2: Grid Search Tuning (RandomForest)")
    print("-"*70)

    print("\nRandomForest Grid Search Configuration:")
    print("  Testing combinations of:")
    print("    - n_estimators: [50, 100, 200]")
    print("    - max_depth: [5, 10, 15]")
    print("    - min_samples_split: [2, 5, 10]")

    # Define parameter grid
    param_grid_rf = {
        'n_estimators': [50, 100, 200],
        'max_depth': [5, 10, 15],
        'min_samples_split': [2, 5, 10],
    }

    print(f"\nTotal combinations to test: {np.prod([len(v) for v in param_grid_rf.values()])}")

    # Create tuner
    print("\nRunning grid search (this may take a minute)...")
    tuner_grid = GridSearchTuner(
        model_class=RandomForestPredictor,
        param_grid=param_grid_rf,
        cv_folds=3,
        n_jobs=1  # Serial execution for stability
    )

    # Fit tuner
    best_params_rf, best_score_rf, results_rf = tuner_grid.tune(X, y)

    print(f"\n✓ Grid search complete")

    print(f"\nBest RandomForest Hyperparameters:")
    for param, value in best_params_rf.items():
        print(f"  {param:<25} {value}")

    print(f"\nBest CV Score: {best_score_rf:.6f}")

    # Show top 5 results
    print(f"\nTop 5 parameter combinations:")
    top_results = results_rf.nlargest(5, 'mean_test_score')
    print(top_results[['params', 'mean_test_score', 'std_test_score']])

    # ====================================================================
    # STEP 3: Random Search Tuning (XGBoost)
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 3: Random Search Tuning (XGBoost)")
    print("-"*70)

    print("\nXGBoost Random Search Configuration:")
    print("  Testing 20 random combinations of:")
    print("    - n_estimators: [50, 300]")
    print("    - max_depth: [3, 12]")
    print("    - learning_rate: [0.01, 0.2]")
    print("    - subsample: [0.6, 1.0]")

    # Define parameter distributions
    param_dist_xgb = {
        'n_estimators': [50, 100, 150, 200, 250, 300],
        'max_depth': [3, 4, 5, 6, 7, 8, 9, 10, 12],
        'learning_rate': [0.01, 0.05, 0.1, 0.15, 0.2],
        'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
    }

    print(f"\nRunning random search (20 iterations)...")
    tuner_random = RandomSearchTuner(
        model_class=XGBoostPredictor,
        param_distributions=param_dist_xgb,
        n_iter=20,
        cv_folds=3,
        random_state=42,
        n_jobs=1
    )

    # Fit tuner
    best_params_xgb, best_score_xgb, results_xgb = tuner_random.tune(X, y)

    print(f"\n✓ Random search complete")

    print(f"\nBest XGBoost Hyperparameters:")
    for param, value in best_params_xgb.items():
        print(f"  {param:<25} {value}")

    print(f"\nBest CV Score: {best_score_xgb:.6f}")

    # Show top 5 results
    print(f"\nTop 5 sampled combinations:")
    top_results_xgb = results_xgb.nlargest(5, 'mean_test_score')
    print(top_results_xgb[['params', 'mean_test_score', 'std_test_score']])

    # ====================================================================
    # STEP 4: Bayesian Optimization Tuning
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 4: Bayesian Optimization (Optional - requires Optuna)")
    print("-"*70)

    try:
        import optuna
        optuna_available = True
    except ImportError:
        optuna_available = False
        print("\n⚠  Optuna not installed. Skipping Bayesian optimization.")
        print("  Install with: pip install optuna")

    if optuna_available:
        print("\nBayesian Optimization Configuration:")
        print("  Testing 15 iterations with intelligent sampling")
        print("  Using Optuna framework")

        param_ranges_bayes = {
            'n_estimators': (50, 300),
            'max_depth': (3, 12),
            'learning_rate': (0.01, 0.2),
        }

        print(f"\nRunning Bayesian optimization...")
        tuner_bayes = BayesianTuner(
            model_class=XGBoostPredictor,
            param_ranges=param_ranges_bayes,
            n_trials=15,
            cv_folds=3,
            random_state=42,
            n_jobs=1
        )

        # Fit tuner
        best_params_bayes, best_score_bayes, results_bayes = tuner_bayes.tune(X, y)

        print(f"\n✓ Bayesian optimization complete")

        print(f"\nBest Parameters (Bayesian):")
        for param, value in best_params_bayes.items():
            print(f"  {param:<25} {value}")

        print(f"\nBest CV Score: {best_score_bayes:.6f}")

        # Show optimization history
        print(f"\nOptimization history (top 5 trials):")
        top_trials = results_bayes.nlargest(5, 'value')
        print(top_trials[['trial', 'value']])

    # ====================================================================
    # STEP 5: Retrain with best parameters
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 5: Retrain Models with Best Hyperparameters")
    print("-"*70)

    # Split data for final evaluation
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    print(f"\nTrain/Test split: {len(X_train)} / {len(X_test)}")

    # Retrain RandomForest with best params
    print("\nRetraining RandomForest with best parameters...")
    rf_best = RandomForestPredictor(**best_params_rf)
    rf_best.fit(X_train, y_train)
    rf_metrics = rf_best.evaluate(X_test, y_test)

    print(f"RandomForest (Best):")
    print(f"  RMSE: {rf_metrics['rmse']:.6f}")
    print(f"  R2:   {rf_metrics['r2']:.6f}")
    print(f"  IC:   {rf_metrics['ic']:.6f}")

    # Retrain XGBoost with best params
    print("\nRetraining XGBoost with best parameters...")
    xgb_best = XGBoostPredictor(**best_params_xgb)
    xgb_best.fit(X_train, y_train)
    xgb_metrics = xgb_best.evaluate(X_test, y_test)

    print(f"XGBoost (Best):")
    print(f"  RMSE: {xgb_metrics['rmse']:.6f}")
    print(f"  R2:   {xgb_metrics['r2']:.6f}")
    print(f"  IC:   {xgb_metrics['ic']:.6f}")

    # ====================================================================
    # STEP 6: Walk-Forward Validation
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 6: Walk-Forward Validation")
    print("-"*70)

    print("\nWalk-forward validation (5 folds)...")
    print("  - Progressive expanding window")
    print("  - Tests on data never seen during training")

    validator = WalkForwardValidator(n_splits=5, min_train_size=int(len(X) * 0.3))

    print("\nValidating RandomForest...")
    wf_rf = validator.validate(X, y, rf_best)

    print("\nValidating XGBoost...")
    wf_xgb = validator.validate(X, y, xgb_best)

    print(f"\nWalk-Forward Validation Results:")
    print(f"{'Model':<15} {'Mean R2':>10} {'Std R2':>10} {'Mean RMSE':>10}")
    print("-" * 50)
    print(f"{'RandomForest':<15} {wf_rf['r2_mean']:>10.6f} {wf_rf['r2_std']:>10.6f} {wf_rf['rmse_mean']:>10.6f}")
    print(f"{'XGBoost':<15} {wf_xgb['r2_mean']:>10.6f} {wf_xgb['r2_std']:>10.6f} {wf_xgb['rmse_mean']:>10.6f}")

    # ====================================================================
    # STEP 7: Statistical Tests
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 7: Statistical Significance Testing")
    print("-"*70)

    print("\nComparing RandomForest vs XGBoost on test set...")

    rf_preds = rf_best.predict(X_test)
    xgb_preds = xgb_best.predict(X_test)

    # Paired t-test
    stat_tests = StatisticalTests()

    # Compute residuals
    rf_residuals = np.abs(y_test.values - rf_preds)
    xgb_residuals = np.abs(y_test.values - xgb_preds)

    try:
        # Paired t-test
        t_stat, p_value = stat_tests.paired_t_test(rf_residuals, xgb_residuals)

        print(f"\nPaired T-Test (RandomForest vs XGBoost):")
        print(f"  T-statistic: {t_stat:.6f}")
        print(f"  P-value: {p_value:.6f}")

        if p_value < 0.05:
            print(f"  ✓ Difference is statistically significant (p < 0.05)")
            if xgb_residuals.mean() < rf_residuals.mean():
                print(f"    XGBoost is significantly better")
            else:
                print(f"    RandomForest is significantly better")
        else:
            print(f"  ✗ Difference is NOT statistically significant (p >= 0.05)")
    except Exception as e:
        print(f"  Could not perform t-test: {e}")

    # ====================================================================
    # STEP 8: Tuning Strategy Comparison
    # ====================================================================
    print("\n" + "-"*70)
    print("STEP 8: Tuning Strategy Comparison")
    print("-"*70)

    print(f"\nResults Summary:")
    print(f"{'Method':<20} {'Best Score':>12} {'Iterations':>10}")
    print("-" * 45)
    print(f"{'Grid Search':<20} {best_score_rf:>12.6f} {len(results_rf):>10}")
    print(f"{'Random Search':<20} {best_score_xgb:>12.6f} {20:>10}")

    if optuna_available:
        print(f"{'Bayesian (Optuna)':<20} {best_score_bayes:>12.6f} {15:>10}")

    # ====================================================================
    # STEP 9: Summary
    # ====================================================================
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)

    print(f"""
✓ Performed hyperparameter tuning using 3 methods
✓ Evaluated on hold-out test set
✓ Validated with walk-forward cross-validation
✓ Performed statistical significance testing

Tuning Methods Comparison:

1. Grid Search:
   - Exhaustive search over parameter grid
   - Guaranteed to find best in grid
   - Computationally expensive for large spaces
   - Best for: Small grids, discrete parameters

2. Random Search:
   - Randomly samples parameter combinations
   - Often finds good solutions faster
   - Scales better to large parameter spaces
   - Best for: Large search spaces, continuous parameters

3. Bayesian Optimization (Optuna):
   - Intelligent sampling based on prior results
   - Balances exploration vs. exploitation
   - Fewer iterations needed
   - Best for: Expensive functions, many parameters

Best Hyperparameters Found:

  RandomForest (Grid Search):
{chr(10).join(f'    {k}: {v}' for k, v in best_params_rf.items())}

  XGBoost (Random Search):
{chr(10).join(f'    {k}: {v}' for k, v in best_params_xgb.items())}

Performance on Test Set:
  - RandomForest R2: {rf_metrics['r2']:.6f}
  - XGBoost R2: {xgb_metrics['r2']:.6f}

Walk-Forward Validation:
  - RandomForest Mean R2: {wf_rf['r2_mean']:.6f} ± {wf_rf['r2_std']:.6f}
  - XGBoost Mean R2: {wf_xgb['r2_mean']:.6f} ± {wf_xgb['r2_std']:.6f}

Key Insights:
1. Hyperparameter tuning improves model performance
2. Different methods suit different scenarios
3. Validation on unseen data is critical
4. Statistical tests determine true improvement
5. Walk-forward validation mimics live trading

Next Steps:
1. Integrate best model into prediction pipeline
2. Retune periodically as new data arrives
3. Monitor for concept drift over time
4. Test robustness to parameter changes
5. Ensemble multiple tuned models
6. Consider feature selection along with tuning

Important Notes:
- Avoid overfitting during tuning (use proper CV)
- Parameter ranges should be informed by domain knowledge
- Consider computational budget vs. accuracy tradeoff
- Validate on truly out-of-sample data
- Remember: past tuning ≠ future performance
""")

    print("="*70)


if __name__ == "__main__":
    main()
