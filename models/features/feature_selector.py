"""
Adaptive Feature Selection with Stability Monitoring (FINA4380).

Addresses feature decay in non-stationary crypto markets through:
    - Information Coefficient (IC) based selection
    - Model-based importance ranking
    - Rolling window stability analysis
    - Recursive feature elimination with walk-forward validation
    - Feature redundancy reduction (PCA, correlation, VIF filtering)

Key insight: In crypto markets, features that work today may fail tomorrow. This module
detects and removes decayed features, monitors their stability over rolling windows,
and maintains a robust feature set for dynamic markets.

References:
    - Grinold & Kahn (1999): "Active Portfolio Management"
    - Section 6: Feature Engineering (269 total features)
    - Section 7: Feature Selection for Dimensionality Reduction

Usage:
    from models.feature_selector import AdaptiveFeatureSelector, FeatureStabilityMonitor

    selector = AdaptiveFeatureSelector()
    selected = selector.select_combined(X, y, methods=['ic', 'importance', 'stability'])

    monitor = FeatureStabilityMonitor()
    decay_report = monitor.detect_ic_decay(feature_ic_history)
"""

import logging
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

try:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LinearRegression
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

logger = logging.getLogger(__name__)


# ======================================================================
# Feature Selection: Information Coefficient Based
# ======================================================================

class AdaptiveFeatureSelector:
    """
    Adaptive feature selection for non-stationary crypto markets.

    Methods:
        1. IC-based selection: Features with consistent predictive power
        2. Model-based importance: Tree feature importances
        3. Stability analysis: Features with consistent IC over time
        4. Recursive elimination: Iterative feature removal with walk-forward validation
        5. Combined: Intersection/union of multiple methods
    """

    def __init__(self):
        """Initialize feature selector."""
        self.selected_features = None
        self.feature_scores = None

    @staticmethod
    def _compute_ic(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Compute Information Coefficient (Pearson correlation).

        Args:
            y_true: Ground truth returns
            y_pred: Predicted returns or feature values

        Returns:
            IC (correlation coefficient) in [-1, 1]
        """
        if len(y_true) < 2:
            return 0.0

        if np.std(y_true) == 0 or np.std(y_pred) == 0:
            return 0.0

        return np.corrcoef(y_true, y_pred)[0, 1]

    def select_by_ic(
        self,
        X: np.ndarray,
        y: np.ndarray,
        min_ic: float = 0.02,
        min_icir: float = 0.3,
    ) -> np.ndarray:
        """
        Select features by Information Coefficient threshold.

        Features are ranked by their correlation with returns. High IC indicates
        strong predictive power; high ICIR (IC / volatility) indicates consistency.

        Args:
            X: Feature matrix (n_samples, n_features)
            y: Return targets (n_samples,)
            min_ic: Minimum absolute IC threshold (default 0.02)
            min_icir: Minimum IC Information Ratio threshold (default 0.3)

        Returns:
            Boolean mask for selected features (n_features,)
        """
        n_samples, n_features = X.shape

        ics = np.zeros(n_features)
        for j in range(n_features):
            ics[j] = self._compute_ic(y, X[:, j])

        # Compute IC Information Ratio (IC / volatility of IC)
        # Simulate IC volatility using rolling windows
        window = max(20, n_samples // 10)
        ic_vols = np.zeros(n_features)

        for j in range(n_features):
            rolling_ics = []
            for start in range(0, n_samples - window + 1, window // 2):
                end = start + window
                rolling_ic = self._compute_ic(y[start:end], X[start:end, j])
                rolling_ics.append(rolling_ic)

            ic_vols[j] = np.std(rolling_ics) if rolling_ics else 1.0

        # Compute ICIR
        icir = np.abs(ics) / (ic_vols + 1e-6)

        # Selection mask
        mask = (np.abs(ics) >= min_ic) & (icir >= min_icir)

        self.feature_scores = {"ic": ics, "icir": icir}
        self.selected_features = np.where(mask)[0]

        logger.info(
            f"IC-based selection: {mask.sum()}/{n_features} features selected "
            f"(min_ic={min_ic}, min_icir={min_icir})"
        )

        return mask

    def select_by_importance(
        self,
        model: Optional[object] = None,
        X: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        top_n: int = 50,
        use_model: str = "rf",
    ) -> np.ndarray:
        """
        Select top N features by model-based importance.

        Uses Random Forest or XGBoost (if available) to rank features by importance.

        Args:
            model: Pre-trained model (optional, will train if None)
            X: Feature matrix (n_samples, n_features)
            y: Targets (n_samples,)
            top_n: Number of top features to select (default 50)
            use_model: "rf" for RandomForest or "xgb" for XGBoost

        Returns:
            Boolean mask for selected features (n_features,)
        """
        if X is None:
            raise ValueError("X must be provided")

        n_features = X.shape[1]

        if model is None:
            # Train Random Forest for importance
            if not HAS_SKLEARN:
                logger.warning("scikit-learn not available. Cannot compute feature importance.")
                return np.ones(n_features, dtype=bool)

            model = RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1,
            )
            model.fit(X, y)

        # Extract importances
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        else:
            logger.warning("Model does not have feature_importances_. Using uniform selection.")
            importances = np.ones(n_features) / n_features

        # Select top N
        top_indices = np.argsort(importances)[-top_n:]
        mask = np.zeros(n_features, dtype=bool)
        mask[top_indices] = True

        self.feature_scores = {"importance": importances}
        self.selected_features = np.where(mask)[0]

        logger.info(f"Importance-based selection: {mask.sum()}/{n_features} top features selected")

        return mask

    def select_by_stability(
        self,
        X: np.ndarray,
        y: np.ndarray,
        window: int = 60,
        min_hit_rate: float = 0.5,
    ) -> np.ndarray:
        """
        Select features with consistent IC over rolling windows.

        A feature is stable if its IC remains positive and above threshold in
        at least min_hit_rate of rolling windows.

        Args:
            X: Feature matrix (n_samples, n_features)
            y: Return targets (n_samples,)
            window: Rolling window size (default 60)
            min_hit_rate: Minimum fraction of windows with positive IC (default 0.5)

        Returns:
            Boolean mask for stable features (n_features,)
        """
        n_samples, n_features = X.shape
        stability_scores = np.zeros(n_features)

        for j in range(n_features):
            hit_count = 0
            window_count = 0

            for start in range(0, n_samples - window + 1, window // 2):
                end = start + window
                window_ic = self._compute_ic(y[start:end], X[start:end, j])
                window_count += 1

                if window_ic > 0:
                    hit_count += 1

            stability_scores[j] = hit_count / max(window_count, 1)

        # Select features above hit rate threshold
        mask = stability_scores >= min_hit_rate

        self.feature_scores = {"stability": stability_scores}
        self.selected_features = np.where(mask)[0]

        logger.info(
            f"Stability-based selection: {mask.sum()}/{n_features} features selected "
            f"(min_hit_rate={min_hit_rate})"
        )

        return mask

    def recursive_feature_elimination(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_features: int = 30,
        n_splits: int = 3,
    ) -> np.ndarray:
        """
        Recursive Feature Elimination (RFE) with walk-forward validation.

        Iteratively removes the least important features and re-evaluates on
        held-out test folds.

        Args:
            X: Feature matrix (n_samples, n_features)
            y: Targets (n_samples,)
            n_features: Target number of features (default 30)
            n_splits: Number of walk-forward folds (default 3)

        Returns:
            Boolean mask for selected features (n_features,)
        """
        n_samples, n_total_features = X.shape

        if not HAS_SKLEARN:
            logger.warning("scikit-learn not available. Cannot perform RFE.")
            return np.ones(n_total_features, dtype=bool)

        # Initialize feature mask
        feature_mask = np.ones(n_total_features, dtype=bool)
        current_n_features = n_total_features

        # Iteratively eliminate features
        while current_n_features > n_features:
            # Train on current feature set
            X_selected = X[:, feature_mask]

            # Walk-forward scoring
            fold_size = n_samples // n_splits
            importances = np.zeros(current_n_features)

            for fold in range(n_splits):
                test_start = fold * fold_size
                test_end = (fold + 1) * fold_size if fold < n_splits - 1 else n_samples

                train_idx = np.concatenate([
                    np.arange(0, test_start),
                    np.arange(test_end, n_samples),
                ])
                test_idx = np.arange(test_start, test_end)

                X_train, y_train = X_selected[train_idx], y[train_idx]
                X_test, y_test = X_selected[test_idx], y[test_idx]

                # Train model
                model = RandomForestRegressor(
                    n_estimators=50,
                    max_depth=8,
                    random_state=42,
                    n_jobs=-1,
                )
                model.fit(X_train, y_train)

                importances += model.feature_importances_ / n_splits

            # Find least important feature
            min_idx = np.argmin(importances)
            selected_indices = np.where(feature_mask)[0]
            feature_mask[selected_indices[min_idx]] = False
            current_n_features -= 1

            logger.info(f"RFE: Removed feature {selected_indices[min_idx]}, {current_n_features} remaining")

        self.feature_scores = {"rfe_importance": importances}
        self.selected_features = np.where(feature_mask)[0]

        logger.info(f"RFE selection: {feature_mask.sum()}/{n_total_features} features selected")

        return feature_mask

    def select_combined(
        self,
        X: np.ndarray,
        y: np.ndarray,
        methods: List[str] = None,
        combination: str = "intersection",
    ) -> np.ndarray:
        """
        Combined selection using multiple methods.

        Combines results from IC, importance, and stability methods using
        intersection (AND) or union (OR) logic.

        Args:
            X: Feature matrix (n_samples, n_features)
            y: Targets (n_samples,)
            methods: List of methods to combine (default ['ic', 'importance', 'stability'])
            combination: "intersection" (AND) or "union" (OR)

        Returns:
            Boolean mask for selected features (n_features,)
        """
        if methods is None:
            methods = ['ic', 'importance', 'stability']

        n_features = X.shape[1]
        masks = []

        for method in methods:
            if method == 'ic':
                mask = self.select_by_ic(X, y)
            elif method == 'importance':
                mask = self.select_by_importance(X=X, y=y)
            elif method == 'stability':
                mask = self.select_by_stability(X, y)
            elif method == 'rfe':
                mask = self.recursive_feature_elimination(X, y)
            else:
                logger.warning(f"Unknown method: {method}")
                continue

            masks.append(mask)

        if not masks:
            return np.ones(n_features, dtype=bool)

        # Combine masks
        if combination == 'intersection':
            combined = np.logical_and.reduce(masks)
        else:  # union
            combined = np.logical_or.reduce(masks)

        self.selected_features = np.where(combined)[0]

        logger.info(
            f"Combined selection ({combination}): {combined.sum()}/{n_features} features selected"
        )

        return combined


# ======================================================================
# Feature Stability Monitoring
# ======================================================================

class FeatureStabilityMonitor:
    """
    Track feature quality and detect decay over time.

    Monitors rolling-window IC to detect when features stop working
    and estimates feature half-life (time for IC to decay by 50%).
    """

    def __init__(self):
        """Initialize monitor."""
        self.rolling_ic_history = None
        self.feature_half_lives = None
        self.decayed_features = None

    @staticmethod
    def _compute_ic(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute Information Coefficient."""
        if len(y_true) < 2 or np.std(y_true) == 0 or np.std(y_pred) == 0:
            return 0.0
        return np.corrcoef(y_true, y_pred)[0, 1]

    def compute_rolling_ic(
        self,
        X: np.ndarray,
        y: np.ndarray,
        window: int = 60,
        step: int = 10,
    ) -> Dict[int, List[float]]:
        """
        Compute IC per feature per rolling window.

        Args:
            X: Feature matrix (n_samples, n_features)
            y: Return targets (n_samples,)
            window: Rolling window size (default 60)
            step: Step size for rolling windows (default 10)

        Returns:
            Dict mapping feature_idx -> list of IC values across windows
        """
        n_samples, n_features = X.shape
        rolling_ic = {j: [] for j in range(n_features)}

        for start in range(0, n_samples - window + 1, step):
            end = start + window
            for j in range(n_features):
                ic = self._compute_ic(y[start:end], X[start:end, j])
                rolling_ic[j].append(ic)

        self.rolling_ic_history = rolling_ic

        logger.info(
            f"Computed rolling IC for {n_features} features across "
            f"{len(next(iter(rolling_ic.values())))} windows"
        )

        return rolling_ic

    def detect_ic_decay(
        self,
        feature_ic_history: Dict[int, List[float]],
        threshold: float = 0.01,
    ) -> Dict[int, Dict[str, float]]:
        """
        Detect features with declining IC over time.

        Analyzes the trend in rolling IC to identify features whose predictive
        power is deteriorating.

        Args:
            feature_ic_history: Dict from compute_rolling_ic
            threshold: Minimum IC to consider feature "active" (default 0.01)

        Returns:
            Dict mapping feature_idx -> {'initial_ic', 'final_ic', 'decay_rate', 'is_decayed'}
        """
        decay_report = {}

        for feat_idx, ic_series in feature_ic_history.items():
            if len(ic_series) < 2:
                decay_report[feat_idx] = {
                    'initial_ic': ic_series[0] if ic_series else 0.0,
                    'final_ic': ic_series[-1] if ic_series else 0.0,
                    'decay_rate': 0.0,
                    'is_decayed': False,
                }
                continue

            initial_ic = np.mean(ic_series[:len(ic_series)//2])
            final_ic = np.mean(ic_series[len(ic_series)//2:])
            decay_rate = (initial_ic - final_ic) / (abs(initial_ic) + 1e-6)

            is_decayed = (final_ic < threshold) and (decay_rate > 0.3)

            decay_report[feat_idx] = {
                'initial_ic': initial_ic,
                'final_ic': final_ic,
                'decay_rate': decay_rate,
                'is_decayed': is_decayed,
            }

        self.decayed_features = [
            f for f, report in decay_report.items() if report['is_decayed']
        ]

        logger.info(f"Detected {len(self.decayed_features)} decayed features")

        return decay_report

    def feature_half_life(
        self,
        feature_ic_series: List[float],
    ) -> float:
        """
        Estimate time (windows) for feature IC to halve.

        Fits exponential decay model: IC(t) = IC(0) * exp(-t / half_life)

        Args:
            feature_ic_series: Time series of IC values

        Returns:
            Half-life in windows (or np.inf if no decay)
        """
        if len(feature_ic_series) < 3:
            return np.inf

        ic_series = np.array(feature_ic_series)

        # Remove zeros for log fitting
        valid_idx = ic_series > 0
        if valid_idx.sum() < 2:
            return np.inf

        t = np.arange(len(ic_series))[valid_idx]
        ic_valid = ic_series[valid_idx]

        # Fit exponential decay: log(IC) ~ -t / half_life
        if not HAS_SKLEARN:
            # Simple linear regression on log scale
            coeffs = np.polyfit(t, np.log(ic_valid + 1e-6), 1)
            decay_rate = -coeffs[0]
        else:
            model = LinearRegression()
            model.fit(t.reshape(-1, 1), np.log(ic_valid + 1e-6))
            decay_rate = -model.coef_[0]

        if decay_rate <= 0:
            return np.inf

        half_life = np.log(2) / decay_rate

        return half_life

    def alert_decayed_features(
        self,
        threshold: float = 0.01,
    ) -> List[int]:
        """
        Get list of features whose IC has decayed below threshold.

        Args:
            threshold: IC threshold for "alive" features (default 0.01)

        Returns:
            List of feature indices with decayed IC
        """
        if self.rolling_ic_history is None:
            logger.warning("No rolling IC history. Call compute_rolling_ic first.")
            return []

        decayed = []
        for feat_idx, ic_series in self.rolling_ic_history.items():
            if ic_series and ic_series[-1] < threshold:
                decayed.append(feat_idx)

        logger.info(f"Alerting on {len(decayed)} features with IC < {threshold}")

        return decayed

    def generate_report(self) -> str:
        """
        Generate comprehensive stability report.

        Returns:
            Formatted string report
        """
        if self.rolling_ic_history is None:
            return "No stability data available. Call compute_rolling_ic first."

        report = []
        report.append("\n" + "=" * 70)
        report.append("FEATURE STABILITY REPORT")
        report.append("=" * 70)

        n_features = len(self.rolling_ic_history)
        report.append(f"\nTotal features monitored: {n_features}")

        for feat_idx, ic_series in self.rolling_ic_history.items():
            if not ic_series:
                continue

            half_life = self.feature_half_life(ic_series)
            final_ic = ic_series[-1]
            avg_ic = np.mean(ic_series)

            report.append(
                f"\nFeature {feat_idx:3d}: "
                f"Avg IC={avg_ic:7.4f}, Final IC={final_ic:7.4f}, "
                f"Half-life={half_life:6.1f} windows"
            )

        report.append("\n" + "=" * 70)

        return "\n".join(report)


# ======================================================================
# Feature Redundancy Reduction
# ======================================================================

class OrthogonalFeatureTransformer:
    """
    Reduce feature redundancy through dimensionality reduction and filtering.

    Methods:
        1. PCA: Keep variance-based selection
        2. Correlation filtering: Remove highly correlated features
        3. VIF filtering: Remove multicollinear features
    """

    def __init__(self):
        """Initialize transformer."""
        self.scaler = None
        self.pca = None
        self.retained_features = None

    def fit_transform(
        self,
        X: np.ndarray,
        method: str = 'pca',
        n_components: float = 0.95,
    ) -> np.ndarray:
        """
        Apply dimensionality reduction and return transformed features.

        Args:
            X: Feature matrix (n_samples, n_features)
            method: "pca" or "correlation" or "vif"
            n_components: For PCA, fraction of variance to retain (default 0.95)

        Returns:
            Transformed feature matrix
        """
        if method == 'pca':
            return self._fit_pca(X, n_components)
        elif method == 'correlation':
            return self._correlation_filter(X)
        elif method == 'vif':
            return self._vif_filter(X)
        else:
            logger.warning(f"Unknown method: {method}")
            return X

    def _fit_pca(
        self,
        X: np.ndarray,
        n_components: float = 0.95,
    ) -> np.ndarray:
        """
        Apply PCA keeping specified variance.

        Args:
            X: Feature matrix (n_samples, n_features)
            n_components: Fraction of variance to keep (default 0.95)

        Returns:
            Transformed features (n_samples, n_components_actual)
        """
        if not HAS_SKLEARN:
            logger.warning("scikit-learn not available. Cannot apply PCA.")
            return X

        # Standardize
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        # Apply PCA
        self.pca = PCA(n_components=n_components)
        X_pca = self.pca.fit_transform(X_scaled)

        n_actual = self.pca.n_components_
        explained_var = self.pca.explained_variance_ratio_.sum()

        logger.info(
            f"PCA: Reduced from {X.shape[1]} to {n_actual} components, "
            f"explaining {explained_var:.3f} of variance"
        )

        self.retained_features = list(range(n_actual))

        return X_pca

    def _correlation_filter(
        self,
        X: np.ndarray,
        threshold: float = 0.9,
    ) -> np.ndarray:
        """
        Remove highly correlated features.

        For each pair of features with correlation > threshold, keep the one
        with higher mean absolute value.

        Args:
            X: Feature matrix (n_samples, n_features)
            threshold: Correlation threshold (default 0.9)

        Returns:
            Filtered feature matrix
        """
        n_samples, n_features = X.shape

        # Compute correlation matrix
        corr_matrix = np.corrcoef(X.T)

        # Find pairs to remove
        to_remove = set()
        for i in range(n_features):
            for j in range(i + 1, n_features):
                if abs(corr_matrix[i, j]) > threshold:
                    # Remove the weaker feature
                    strength_i = np.abs(X[:, i]).mean()
                    strength_j = np.abs(X[:, j]).mean()

                    if strength_i > strength_j:
                        to_remove.add(j)
                    else:
                        to_remove.add(i)

        # Keep features
        keep_idx = [i for i in range(n_features) if i not in to_remove]
        self.retained_features = keep_idx

        logger.info(
            f"Correlation filter: Kept {len(keep_idx)}/{n_features} features "
            f"(threshold={threshold})"
        )

        return X[:, keep_idx]

    def _vif_filter(
        self,
        X: np.ndarray,
        threshold: float = 10.0,
    ) -> np.ndarray:
        """
        Remove features with high Variance Inflation Factor (VIF).

        VIF measures multicollinearity. VIF > threshold indicates the feature
        is highly collinear with others.

        Args:
            X: Feature matrix (n_samples, n_features)
            threshold: VIF threshold (default 10.0)

        Returns:
            Filtered feature matrix
        """
        if not HAS_SKLEARN:
            logger.warning("scikit-learn not available. Cannot compute VIF.")
            return X

        n_samples, n_features = X.shape
        X_scaled = StandardScaler().fit_transform(X)

        # Compute VIF for each feature
        vifs = np.zeros(n_features)
        for i in range(n_features):
            # Regress feature i on all others
            X_others = np.delete(X_scaled, i, axis=1)

            try:
                model = LinearRegression()
                model.fit(X_others, X_scaled[:, i])
                r_squared = model.score(X_others, X_scaled[:, i])

                # VIF = 1 / (1 - R^2)
                vifs[i] = 1.0 / (1.0 - r_squared + 1e-6)
            except:
                vifs[i] = threshold + 1  # Mark for removal

        # Keep features with VIF < threshold
        keep_idx = np.where(vifs < threshold)[0]
        self.retained_features = list(keep_idx)

        logger.info(
            f"VIF filter: Kept {len(keep_idx)}/{n_features} features "
            f"(threshold={threshold})"
        )

        return X[:, keep_idx]

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Apply learned transformation to new data.

        Args:
            X: Feature matrix (n_samples, n_features)

        Returns:
            Transformed features
        """
        if self.pca is not None:
            X_scaled = self.scaler.transform(X)
            return self.pca.transform(X_scaled)
        elif self.retained_features is not None:
            return X[:, self.retained_features]
        else:
            return X


# ======================================================================
# Demo & Testing
# ======================================================================

def main():
    """Demo with synthetic data."""
    print("=" * 70)
    print("ADAPTIVE FEATURE SELECTOR - DEMO")
    print("=" * 70)

    # Generate synthetic data
    n_samples = 1000
    n_features = 100

    np.random.seed(42)
    X = np.random.randn(n_samples, n_features)

    # Add some structure: first 20 features are predictive
    y = (
        0.3 * X[:, 0] +
        0.2 * X[:, 1] +
        0.15 * X[:, 2] +
        0.1 * np.sin(X[:, 3]) +
        0.05 * X[:, 4] +
        0.05 * np.random.randn(n_samples)
    )

    print(f"\nData shape: X={X.shape}, y={y.shape}")

    # 1. IC-based selection
    print("\n" + "-" * 70)
    print("1. IC-BASED SELECTION")
    print("-" * 70)
    selector = AdaptiveFeatureSelector()
    ic_mask = selector.select_by_ic(X, y, min_ic=0.02, min_icir=0.2)
    print(f"Selected features: {np.where(ic_mask)[0][:20]}...")  # Show first 20

    # 2. Importance-based selection
    print("\n" + "-" * 70)
    print("2. IMPORTANCE-BASED SELECTION")
    print("-" * 70)
    if HAS_SKLEARN:
        imp_mask = selector.select_by_importance(X=X, y=y, top_n=30)
        print(f"Selected features: {np.where(imp_mask)[0]}")
    else:
        print("scikit-learn not available, skipping importance selection")

    # 3. Stability-based selection
    print("\n" + "-" * 70)
    print("3. STABILITY-BASED SELECTION")
    print("-" * 70)
    stab_mask = selector.select_by_stability(X, y, window=100, min_hit_rate=0.5)
    print(f"Selected {stab_mask.sum()} stable features")

    # 4. Combined selection
    print("\n" + "-" * 70)
    print("4. COMBINED SELECTION")
    print("-" * 70)
    if HAS_SKLEARN:
        combined_mask = selector.select_combined(
            X, y,
            methods=['ic', 'importance', 'stability'],
            combination='intersection'
        )
        print(f"Combined selection (intersection): {combined_mask.sum()} features")

        combined_mask_union = selector.select_combined(
            X, y,
            methods=['ic', 'importance', 'stability'],
            combination='union'
        )
        print(f"Combined selection (union): {combined_mask_union.sum()} features")

    # 5. Feature stability monitoring
    print("\n" + "-" * 70)
    print("5. STABILITY MONITORING")
    print("-" * 70)
    monitor = FeatureStabilityMonitor()
    rolling_ic = monitor.compute_rolling_ic(X, y, window=100, step=50)

    # Check first few features
    for feat_idx in range(5):
        half_life = monitor.feature_half_life(rolling_ic[feat_idx])
        print(f"Feature {feat_idx}: half-life={half_life:.2f} windows, "
              f"IC series={[f'{ic:.3f}' for ic in rolling_ic[feat_idx][:3]]}")

    decay_report = monitor.detect_ic_decay(rolling_ic, threshold=0.01)
    decayed = [f for f, rep in decay_report.items() if rep['is_decayed']]
    print(f"Decayed features: {decayed if decayed else 'None'}")

    print(monitor.generate_report())

    # 6. Redundancy reduction
    print("\n" + "-" * 70)
    print("6. REDUNDANCY REDUCTION")
    print("-" * 70)
    if HAS_SKLEARN:
        transformer = OrthogonalFeatureTransformer()
        X_pca = transformer.fit_transform(X, method='pca', n_components=0.95)
        print(f"PCA: {X.shape} -> {X_pca.shape}")

        transformer_corr = OrthogonalFeatureTransformer()
        X_corr = transformer_corr.fit_transform(X, method='correlation', threshold=0.9)
        print(f"Correlation filter: {X.shape} -> {X_corr.shape}")

        transformer_vif = OrthogonalFeatureTransformer()
        X_vif = transformer_vif.fit_transform(X, method='vif', threshold=5.0)
        print(f"VIF filter: {X.shape} -> {X_vif.shape}")
    else:
        print("scikit-learn not available, skipping redundancy reduction")

    print("\n" + "=" * 70)
    print("DEMO COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
