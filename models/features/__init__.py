"""
Feature Engineering
===================
- feature_engineer: Basic feature pipeline (returns, technicals, cross-asset, lags)
- feature_207: All 207 curated features (A1-K8) with per-feature IC analysis
- advanced_features: CDaR, entropy, microstructure features from hedge-fund research
- gp_feature_discovery: Genetic Programming for automated feature discovery
- feature_selector: Adaptive feature selection, stability monitoring, orthogonal transforms
"""
from .feature_engineer import FeatureEngineer
from .feature_207 import FeatureFactory, compute_feature_ic, print_ic_report
from .advanced_features import AdvancedFeatureEngineer
from .gp_feature_discovery import GPFeatureDiscovery
from .feature_selector import (
    AdaptiveFeatureSelector,
    FeatureStabilityMonitor,
    OrthogonalFeatureTransformer,
)
