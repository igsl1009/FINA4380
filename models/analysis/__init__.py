"""
Analysis & Validation
=====================
- ic_analysis: Information Coefficient (IC), ICIR, RIC, rolling IC, IC decay
- validation: Walk-forward CV, Purged K-Fold, CPCV, statistical tests
- visualization: Equity curves, drawdowns, feature importance, dashboard
- backtest_validation: Deflated Sharpe Ratio, PBO, Monte Carlo, decay analysis
- regime_detector: HMM, Markov Switching, Volatility regimes, change-point detection
"""
from .ic_analysis import ICAnalyzer
from .validation import (
    WalkForwardValidator,
    PurgedKFold,
    CombinatorialPurgedCV,
    StatisticalTests,
    RobustnessChecker,
    ModelComparison,
)
from .visualization import PortfolioVisualizer
from .backtest_validation import (
    DeflatedSharpeRatio,
    ProbabilityOfBacktestOverfitting,
    MonteCarloSimulator,
    BacktestQualityScore,
    StrategyDecayAnalyzer,
)
from .regime_detector import (
    HMMRegimeDetector,
    MarkovSwitchingDetector,
    VolatilityRegimeDetector,
    ChangePointDetector,
    AdaptiveModelSelector,
)
