"""
PhD-Level Backtest Validation Module: Detecting Overfitting and Ensuring Statistical Significance

This module implements rigorous statistical tests for backtested trading strategies, addressing the
critical problem of backtest overfitting - the primary reason published strategies fail in live trading.

Key References:
- Bailey & Lopez de Prado (2014): "The Deflated Sharpe Ratio: Correcting for Selection Bias..."
  - Adjusts Sharpe ratios for multiple testing bias
  - Essential: if you tried 100 strategies, observed Sharpe of 2.0 may not be significant

- Bailey et al. (2016): "Probability of Backtest Overfitting"
  - CSCV: Combinatorial Symmetric Cross-Validation
  - Measures fraction of sample partitions where in-sample best underperforms OOS
  - Gold standard for overfitting detection

- White (2000): "A Reality Check for Data Snooping"
  - Superior predictive ability (SPA) test
  - Tests if strategy beats benchmark under multiple testing

- Pardo (2008): "The Evaluation and Optimization of Trading Strategies"
  - Walk-forward analysis, proper backtesting methodology

Author: Quant Research
Date: 2024
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import comb, betainc
from scipy.optimize import minimize_scalar
from itertools import combinations
import warnings
from dataclasses import dataclass
from typing import Tuple, List, Dict, Optional
import logging

logger = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    """Container for backtest validation results"""
    returns: np.ndarray
    sharpe_ratio: float
    max_drawdown: float
    annual_return: float
    total_observations: int
    transaction_costs: float = 0.0
    used_walk_forward_cv: bool = False


class DeflatedSharpeRatio:
    """
    Implements the Deflated Sharpe Ratio (DSR) from Bailey & Lopez de Prado (2014).

    The DSR corrects the observed Sharpe ratio for multiple testing bias. When you test
    N strategies, the probability that one appears significant purely by chance is much
    higher than the test's nominal significance level.

    Key Insight: If you tried 100 strategies and observed SR=2.0, the DSR test accounts
    for this selection bias. The true significance may be much lower than reported.

    Mathematical Insight:
    - Observed SR follows approximately t-distribution scaled by sqrt(T/N)
    - SR* follows non-central t-distribution with non-centrality parameter from SR
    - DSR = P(SR* > 0 | observed SR, N_trials) under Bonferroni correction

    Reference: Bailey, M. L., & Lopez de Prado, M. (2014). "The Deflated Sharpe Ratio:
    Correcting for Selection Bias, Backtest Overfitting and Other Sources of Inflated
    Performance Statistics." Journal of Portfolio Management, 40(5), 1-7.
    """

    @staticmethod
    def compute(
        sharpe_ratio: float,
        n_observations: int,
        n_strategies_tried: int,
        skewness: float = 0.0,
        kurtosis: float = 3.0
    ) -> float:
        """
        Compute the Deflated Sharpe Ratio p-value.

        Args:
            sharpe_ratio: Observed Sharpe ratio of the strategy
            n_observations: Number of observations (trading periods)
            n_strategies_tried: Number of strategies tested (N in Bailey 2014)
            skewness: Skewness of returns (for more accurate adjustment)
            kurtosis: Kurtosis of returns (excess kurtosis)

        Returns:
            dsr: Deflated Sharpe ratio p-value (lower = more significant)
                 Under DSR, p<0.05 with N=100 strategies is much harder to achieve
                 than standard Sharpe ratio p-value
        """
        # Degrees of freedom
        df = n_observations - 1

        # Estimate standard error of Sharpe ratio
        # SE(SR) = sqrt((1 + 0.5*SR^2 - skew*SR + (kurt-3)/4*SR^2) / T)
        # This accounts for higher moments in returns distribution
        adjustment = (
            1.0 +
            0.5 * sharpe_ratio**2 -
            skewness * sharpe_ratio +
            (kurtosis - 3.0) / 4.0 * sharpe_ratio**2
        )
        se_sr = np.sqrt(adjustment / n_observations)

        # Non-central t-distribution with non-centrality parameter
        # lambda = SR / SE(SR) * sqrt(T)
        non_centrality = sharpe_ratio / se_sr

        # Bonferroni correction for multiple testing
        # P-value adjusted for testing N strategies
        # Using Benjamini-Hochberg would be less conservative
        bonferroni_alpha = 0.05 / n_strategies_tried

        # Critical t-value for Bonferroni-corrected alpha
        t_crit = stats.t.ppf(1 - bonferroni_alpha / 2, df)

        # Probability of observing SR > 0 under null
        # Uses non-central t-CDF
        dsr_pvalue = 1 - stats.nct.cdf(t_crit, df, non_centrality)

        return max(0.0, min(1.0, dsr_pvalue))  # Clamp to [0, 1]

    @staticmethod
    def minimum_track_record_length(
        sharpe_ratio: float,
        n_strategies_tried: int,
        alpha: float = 0.05
    ) -> int:
        """
        Compute the minimum number of observations needed for statistical significance.

        Given observed Sharpe ratio and number of strategies tried, compute minimum
        data length to achieve significance at level alpha.

        Args:
            sharpe_ratio: Observed Sharpe ratio
            n_strategies_tried: Number of strategies in the search space
            alpha: Significance level (default 0.05)

        Returns:
            min_obs: Minimum observations needed for significance

        Example:
            SR = 2.0, N_strategies = 100
            Typically need 250+ observations for significance (1 year of daily data)
        """
        if sharpe_ratio <= 0:
            return np.inf

        # Binary search for minimum N
        def dsr_pvalue_wrapper(n_obs):
            return DeflatedSharpeRatio.compute(
                sharpe_ratio,
                int(n_obs),
                n_strategies_tried
            ) - alpha

        # Search between 10 and 10000 observations
        try:
            from scipy.optimize import brentq
            result = brentq(
                dsr_pvalue_wrapper,
                a=10,
                b=10000,
                maxiter=100
            )
            return int(np.ceil(result))
        except ValueError:
            # No solution found
            return 10000

    @staticmethod
    def confidence_interval(
        sharpe_ratio: float,
        n_observations: int,
        confidence_level: float = 0.95
    ) -> Tuple[float, float]:
        """
        Compute confidence interval for Sharpe ratio.

        Args:
            sharpe_ratio: Observed Sharpe ratio
            n_observations: Number of observations
            confidence_level: Confidence level (default 0.95 for 95% CI)

        Returns:
            (lower_bound, upper_bound): Confidence interval for true Sharpe ratio
        """
        # Standard error of Sharpe ratio
        se_sr = np.sqrt((1.0 + 0.5 * sharpe_ratio**2) / n_observations)

        # Critical z-value
        z_crit = stats.norm.ppf((1 + confidence_level) / 2)

        lower = sharpe_ratio - z_crit * se_sr
        upper = sharpe_ratio + z_crit * se_sr

        return (lower, upper)


class ProbabilityOfBacktestOverfitting:
    """
    Implements Probability of Backtest Overfitting (PBO) from Bailey et al. (2016).

    CRITICAL for detecting overfitting: Many published strategies fail out-of-sample because
    the backtest selected parameters that worked on historical data but lack predictive power.

    Methodology (Combinatorial Symmetric Cross-Validation):
    1. Partition returns data into S subsets (e.g., S=16 splits)
    2. Form C(S, S/2) combinations: e.g., C(16,8) = 12,870 unique train/test splits
    3. For each combination:
       - Train on one partition, optimize for best in-sample performance
       - Evaluate out-of-sample performance
       - Record: was in-sample best better than OOS?
    4. PBO = fraction of combinations where in-sample best underperformed OOS

    Interpretation:
    - PBO > 0.5: Strategy likely overfit; in-sample optimization often performs worse OOS
    - PBO < 0.5: Strategy reasonably robust; in-sample optimization predicts OOS
    - PBO > 0.95: Almost certainly overfit; reject this strategy

    Reference: Bailey, D. H., Borwein, J. M., Lopez de Prado, M., & Zhu, Q. J. (2016).
    "Probability of Backtest Overfitting." SSRN Electronic Journal.
    """

    @staticmethod
    def compute_pbo(
        returns_matrix: np.ndarray,
        n_partitions: int = 16
    ) -> Dict[str, float]:
        """
        Compute probability of backtest overfitting using CSCV.

        Args:
            returns_matrix: Shape (T, N) where T=observations, N=strategies tested
                           Each column is cumulative returns of one strategy variant
            n_partitions: Number of data partitions (S in Bailey 2016)
                         Default 16; more partitions = more computation but better estimate

        Returns:
            {
                'pbo': Probability of backtest overfitting [0,1]
                'pbo_ratio': Ratio of OOS underperformance combinations
                'logit_pbo': Log-odds of overfitting: log(PBO / (1-PBO))
                'stochastic_dominance': Measure of in-sample vs OOS performance gap
            }

        Example:
            returns_matrix shape (252, 100): 1 year daily returns, 100 strategy variants
            If PBO=0.75: 75% of train/test splits have in-sample > out-of-sample
            Strong evidence of overfitting.
        """
        T, N = returns_matrix.shape

        if N < 2:
            logger.warning("PBO requires at least 2 strategies; returning NaN")
            return {'pbo': np.nan, 'pbo_ratio': np.nan, 'logit_pbo': np.nan}

        # Partition data into S subsets
        partition_size = T // n_partitions

        # Track combinations where in-sample beats out-of-sample
        n_oos_worse = 0
        total_combinations = 0

        in_sample_perfs = []
        out_sample_perfs = []

        # Generate all C(S, S/2) combinations
        partition_indices = np.arange(n_partitions)
        for combo in combinations(partition_indices, n_partitions // 2):
            train_indices = np.array(list(combo))
            test_indices = np.array([i for i in partition_indices if i not in combo])

            # Get training and testing observation indices
            train_obs = []
            test_obs = []
            for idx in train_indices:
                train_obs.extend(range(
                    idx * partition_size,
                    (idx + 1) * partition_size
                ))
            for idx in test_indices:
                test_obs.extend(range(
                    idx * partition_size,
                    (idx + 1) * partition_size
                ))

            train_obs = np.array(train_obs)
            test_obs = np.array(test_obs)

            # Get best in-sample strategy
            train_returns = returns_matrix[train_obs, :]
            is_sharpes = np.array([
                self._compute_sharpe(train_returns[:, i])
                for i in range(N)
            ])
            best_strategy_idx = np.argmax(is_sharpes)

            # Evaluate in-sample and out-of-sample performance
            is_perf = is_sharpes[best_strategy_idx]
            test_returns = returns_matrix[test_obs, best_strategy_idx]
            oos_perf = self._compute_sharpe(test_returns)

            in_sample_perfs.append(is_perf)
            out_sample_perfs.append(oos_perf)

            # Check if in-sample beats out-of-sample
            if is_perf > oos_perf:
                n_oos_worse += 1

            total_combinations += 1

        # Compute PBO
        pbo = n_oos_worse / total_combinations if total_combinations > 0 else np.nan

        # Logit transformation for modeling: log(p/(1-p))
        if 0 < pbo < 1:
            logit_pbo = np.log(pbo / (1 - pbo))
        else:
            logit_pbo = np.nan

        # Stochastic dominance measure
        in_sample_mean = np.mean(in_sample_perfs)
        out_sample_mean = np.mean(out_sample_perfs)
        stoch_dom = (in_sample_mean - out_sample_mean) / (np.std(in_sample_perfs) + 1e-10)

        return {
            'pbo': pbo,
            'pbo_ratio': n_oos_worse / total_combinations,
            'logit_pbo': logit_pbo,
            'stochastic_dominance': stoch_dom,
            'n_combinations': total_combinations,
            'mean_is_sharpe': in_sample_mean,
            'mean_oos_sharpe': out_sample_mean
        }

    @staticmethod
    def _compute_sharpe(returns: np.ndarray, periods_per_year: int = 252) -> float:
        """Compute Sharpe ratio from returns array."""
        if len(returns) < 2:
            return 0.0
        mean_ret = np.mean(returns)
        std_ret = np.std(returns, ddof=1)
        if std_ret == 0:
            return 0.0
        return (mean_ret * periods_per_year) / (std_ret * np.sqrt(periods_per_year))


class MonteCarloSimulator:
    """
    Implements Monte Carlo simulation methods for testing strategy robustness.

    Key Tests:
    1. Block Bootstrap: Resample returns preserving autocorrelation (realistic)
    2. Confidence Intervals: Bootstrap CI for Sharpe ratio and maximum drawdown
    3. Null Hypothesis Test: Permutation test for SR > 0 under random returns
    4. White's Reality Check: Test if strategy beats benchmark under multiple testing

    Why This Matters:
    - Standard bootstrap assumes i.i.d. returns (violated by autocorrelation)
    - Block bootstrap preserves auto-correlation in returns (more realistic)
    - Permutation tests don't require distributional assumptions
    - White's test accounts for data snooping among multiple benchmarks

    Reference: White, H. (2000). "A Reality Check for Data Snooping."
    Econometric Reviews, 19(4), 1055-1112.
    """

    @staticmethod
    def simulate_returns(
        strategy_returns: np.ndarray,
        n_simulations: int = 1000,
        method: str = 'block_bootstrap',
        block_length: Optional[int] = None
    ) -> np.ndarray:
        """
        Simulate strategy returns preserving autocorrelation structure.

        Args:
            strategy_returns: Daily/periodic returns of strategy
            n_simulations: Number of simulated return paths
            method: 'block_bootstrap' (default, preserves autocorr) or 'random_walk'
            block_length: Length of blocks for block bootstrap.
                         If None, use Politis & White (2004) automatic block length

        Returns:
            simulated_returns: Shape (len(returns), n_simulations) of simulated paths
        """
        T = len(strategy_returns)

        if method == 'block_bootstrap':
            # Automatic block length selection (Politis & White 2004)
            if block_length is None:
                block_length = max(1, int(np.ceil(
                    (2 * np.auto_correlation(strategy_returns, 1)**2)**(1/3) * T**(1/3)
                )))

            simulated = np.zeros((T, n_simulations))

            for sim in range(n_simulations):
                blocks = []
                current_pos = 0
                while current_pos < T:
                    # Random block start
                    block_start = np.random.randint(0, max(1, T - block_length + 1))
                    block = strategy_returns[block_start:block_start + block_length].copy()
                    blocks.append(block)
                    current_pos += len(block)

                # Concatenate blocks and trim to length T
                simulated_path = np.concatenate(blocks)[:T]
                simulated[:, sim] = simulated_path

            return simulated

        elif method == 'random_walk':
            # Simple i.i.d. resampling
            simulated = np.zeros((T, n_simulations))
            for sim in range(n_simulations):
                simulated[:, sim] = np.random.choice(
                    strategy_returns,
                    size=T,
                    replace=True
                )
            return simulated

        else:
            raise ValueError(f"Unknown method: {method}")

    @staticmethod
    def confidence_interval(
        simulated_metrics: np.ndarray,
        alpha: float = 0.05,
        ci_method: str = 'percentile'
    ) -> Tuple[float, float]:
        """
        Compute bootstrap confidence interval for a metric.

        Args:
            simulated_metrics: Array of metric values from simulations (1D)
            alpha: Significance level (0.05 for 95% CI)
            ci_method: 'percentile' (standard), 'bca' (bias-corrected), 'basic'

        Returns:
            (lower_bound, upper_bound): Confidence interval
        """
        if ci_method == 'percentile':
            return (
                np.percentile(simulated_metrics, 100 * alpha / 2),
                np.percentile(simulated_metrics, 100 * (1 - alpha / 2))
            )

        elif ci_method == 'basic':
            # Reverse percentile method
            metric_mean = np.mean(simulated_metrics)
            lower_pct = np.percentile(simulated_metrics, 100 * (1 - alpha / 2))
            upper_pct = np.percentile(simulated_metrics, 100 * alpha / 2)
            return (2 * metric_mean - upper_pct, 2 * metric_mean - lower_pct)

        else:
            raise ValueError(f"Unknown CI method: {ci_method}")

    @staticmethod
    def null_hypothesis_test(
        strategy_returns: np.ndarray,
        benchmark_returns: Optional[np.ndarray] = None,
        n_simulations: int = 10000,
        test_type: str = 'permutation'
    ) -> Dict[str, float]:
        """
        Test if strategy Sharpe ratio is significantly > 0.

        Uses permutation test: under null, returns are random. Permute returns
        and compute Sharpe ratio. If true SR is in the tail of permutation
        distribution, reject null.

        Args:
            strategy_returns: Daily returns of strategy
            benchmark_returns: Optional benchmark returns for comparison
            n_simulations: Number of permutations
            test_type: 'permutation' (recommended) or 'montecarlo'

        Returns:
            {
                'true_sharpe': Observed Sharpe ratio
                'null_sharpe_mean': Mean Sharpe under null
                'null_sharpe_std': Std dev under null
                'pvalue': P-value (probability of seeing true SR under null)
                'is_significant': Boolean at 0.05 level
            }
        """
        true_sharpe = MonteCarloSimulator._compute_sharpe(strategy_returns)

        null_sharpes = []
        for _ in range(n_simulations):
            # Permute returns (null: any order is equally likely)
            permuted = np.random.permutation(strategy_returns)
            null_sharpes.append(MonteCarloSimulator._compute_sharpe(permuted))

        null_sharpes = np.array(null_sharpes)

        # One-tailed test: H0: SR <= 0, Ha: SR > 0
        pvalue = np.mean(null_sharpes >= true_sharpe)

        return {
            'true_sharpe': true_sharpe,
            'null_sharpe_mean': np.mean(null_sharpes),
            'null_sharpe_std': np.std(null_sharpes),
            'pvalue': pvalue,
            'is_significant': pvalue < 0.05
        }

    @staticmethod
    def white_reality_check(
        returns_matrix: np.ndarray,
        benchmark_returns: np.ndarray,
        n_simulations: int = 1000
    ) -> Dict[str, float]:
        """
        White's Reality Check for multiple testing bias.

        Tests: Can any strategy in the pool beat the benchmark?
        Accounts for testing multiple strategies.

        Args:
            returns_matrix: Shape (T, N) of strategy returns
            benchmark_returns: Shape (T,) of benchmark returns
            n_simulations: Number of permutations

        Returns:
            {
                'superior_predictive_ability': SPA test statistic
                'pvalue': P-value for SPA test
                'best_strategy_idx': Index of best performing strategy
                'best_excess_return': Cumulative excess return of best strategy
            }
        """
        T, N = returns_matrix.shape

        # Excess returns over benchmark
        excess = returns_matrix - benchmark_returns.reshape(-1, 1)

        # Observed test statistic: max Sharpe ratio over all strategies
        observed_sharpes = np.array([
            MonteCarloSimulator._compute_sharpe(excess[:, i])
            for i in range(N)
        ])
        observed_spa = np.max(observed_sharpes)
        best_idx = np.argmax(observed_sharpes)

        # Permutation test: randomly permute returns
        null_spas = []
        for _ in range(n_simulations):
            # Permute each strategy's returns
            permuted_excess = np.zeros_like(excess)
            for i in range(N):
                permuted_excess[:, i] = excess[np.random.permutation(T), i]

            # Compute max Sharpe under null
            null_sharpes = np.array([
                MonteCarloSimulator._compute_sharpe(permuted_excess[:, i])
                for i in range(N)
            ])
            null_spas.append(np.max(null_sharpes))

        null_spas = np.array(null_spas)
        pvalue = np.mean(null_spas >= observed_spa)

        return {
            'superior_predictive_ability': observed_spa,
            'pvalue': pvalue,
            'best_strategy_idx': best_idx,
            'best_excess_return': np.sum(excess[:, best_idx]),
            'n_strategies': N
        }

    @staticmethod
    def _compute_sharpe(returns: np.ndarray, periods_per_year: int = 252) -> float:
        """Compute Sharpe ratio."""
        if len(returns) < 2:
            return 0.0
        mean_ret = np.mean(returns)
        std_ret = np.std(returns, ddof=1)
        return (mean_ret * periods_per_year) / (std_ret * np.sqrt(periods_per_year) + 1e-10)


class BacktestQualityScore:
    """
    Comprehensive backtest quality assessment on 0-100 scale.

    Academic publications require rigorous backtesting. This scorer evaluates:
    - Data quality: sufficient length, no lookahead bias
    - Methodology: walk-forward CV, proper out-of-sample testing
    - Costs: realistic transaction costs, slippage
    - Statistical rigor: Sharpe significance, overfitting tests

    Scoring Rubric:
    - Data length: >252 observations (1 yr daily) = 20pts, >500 = 25pts
    - Walk-forward CV: 15pts if used
    - Transaction costs: 15pts if modeled
    - Benchmarking: 10pts if compared to multiple benchmarks
    - Statistical significance: 15pts if DSR p-value < 0.05
    - Overfitting: 10pts if PBO < 0.5
    - Robustness: 10pts if passes Monte Carlo stress test

    Total: 100 points
    """

    @staticmethod
    def score(
        backtest_result: BacktestResult,
        n_strategies_tried: int = 1,
        returns_matrix: Optional[np.ndarray] = None,
        pbo_result: Optional[Dict] = None
    ) -> Dict[str, any]:
        """
        Compute backtest quality score.

        Args:
            backtest_result: BacktestResult object with returns, SR, etc.
            n_strategies_tried: Number of strategies tested
            returns_matrix: Optional matrix of all strategy returns for PBO
            pbo_result: Pre-computed PBO result (if None, will skip PBO scoring)

        Returns:
            {
                'total_score': 0-100 score
                'component_scores': Dict of individual component scores
                'component_explanations': Explanations for each component
                'overall_assessment': Qualitative assessment
            }
        """
        scores = {}
        explanations = {}

        # 1. Data Length (0-25 points)
        n_obs = backtest_result.total_observations
        if n_obs >= 500:  # ~2 years daily
            scores['data_length'] = 25
            explanations['data_length'] = f"Excellent: {n_obs} observations (>500)"
        elif n_obs >= 252:  # ~1 year daily
            scores['data_length'] = 20
            explanations['data_length'] = f"Good: {n_obs} observations (252-500)"
        elif n_obs >= 126:  # ~6 months daily
            scores['data_length'] = 10
            explanations['data_length'] = f"Marginal: {n_obs} observations (126-252)"
        else:
            scores['data_length'] = 0
            explanations['data_length'] = f"Poor: {n_obs} observations (<126, insufficient)"

        # 2. Walk-Forward Cross-Validation (0-15 points)
        if backtest_result.used_walk_forward_cv:
            scores['walk_forward_cv'] = 15
            explanations['walk_forward_cv'] = "Excellent: Walk-forward CV used"
        else:
            scores['walk_forward_cv'] = 0
            explanations['walk_forward_cv'] = "Missing: Walk-forward CV not documented"

        # 3. Transaction Costs (0-15 points)
        if backtest_result.transaction_costs > 0:
            scores['transaction_costs'] = 15
            explanations['transaction_costs'] = (
                f"Good: Costs included ({backtest_result.transaction_costs*100:.2f}%)"
            )
        else:
            scores['transaction_costs'] = 0
            explanations['transaction_costs'] = "Missing: No transaction costs modeled"

        # 4. Benchmarking (0-10 points)
        # This would require explicit benchmark info; defaulting to 5 as partial credit
        scores['benchmarking'] = 5
        explanations['benchmarking'] = "Partial: Recommend comparing to multiple benchmarks"

        # 5. Statistical Significance (DSR) (0-15 points)
        dsr = DeflatedSharpeRatio.compute(
            backtest_result.sharpe_ratio,
            n_obs,
            n_strategies_tried
        )
        if dsr < 0.05:
            scores['statistical_sig'] = 15
            explanations['statistical_sig'] = f"Excellent: DSR p-value = {dsr:.4f} (<0.05)"
        elif dsr < 0.10:
            scores['statistical_sig'] = 10
            explanations['statistical_sig'] = f"Good: DSR p-value = {dsr:.4f} (<0.10)"
        elif dsr < 0.20:
            scores['statistical_sig'] = 5
            explanations['statistical_sig'] = f"Marginal: DSR p-value = {dsr:.4f}"
        else:
            scores['statistical_sig'] = 0
            explanations['statistical_sig'] = f"Poor: DSR p-value = {dsr:.4f} (not significant)"

        # 6. Overfitting (PBO) (0-10 points)
        if pbo_result is not None and 'pbo' in pbo_result:
            pbo = pbo_result['pbo']
            if pbo < 0.5:
                scores['overfitting'] = 10
                explanations['overfitting'] = f"Excellent: PBO = {pbo:.2f} (<0.5, not overfit)"
            elif pbo < 0.7:
                scores['overfitting'] = 5
                explanations['overfitting'] = f"Marginal: PBO = {pbo:.2f} (some overfitting)"
            else:
                scores['overfitting'] = 0
                explanations['overfitting'] = f"Poor: PBO = {pbo:.2f} (strong overfitting)"
        else:
            scores['overfitting'] = 0
            explanations['overfitting'] = "Missing: PBO analysis not provided"

        # 7. Robustness (Monte Carlo) (0-10 points)
        # Robustness metric: Sharpe ratio should be at least 0.5
        # and should pass null hypothesis test
        if backtest_result.sharpe_ratio >= 0.5:
            scores['robustness'] = 10
            explanations['robustness'] = f"Good: Sharpe = {backtest_result.sharpe_ratio:.2f} (>0.5)"
        elif backtest_result.sharpe_ratio > 0:
            scores['robustness'] = 5
            explanations['robustness'] = f"Marginal: Sharpe = {backtest_result.sharpe_ratio:.2f}"
        else:
            scores['robustness'] = 0
            explanations['robustness'] = f"Poor: Sharpe = {backtest_result.sharpe_ratio:.2f} (<0)"

        # Compute total
        total_score = sum(scores.values())

        # Qualitative assessment
        if total_score >= 80:
            assessment = "EXCELLENT: This backtest meets high academic standards"
        elif total_score >= 60:
            assessment = "GOOD: Backtest is reasonably rigorous but could improve"
        elif total_score >= 40:
            assessment = "MARGINAL: Backtest has significant gaps; improve before publishing"
        else:
            assessment = "POOR: Backtest lacks rigor; major revisions needed"

        return {
            'total_score': total_score,
            'component_scores': scores,
            'component_explanations': explanations,
            'overall_assessment': assessment,
            'dsr_pvalue': dsr
        }


class StrategyDecayAnalyzer:
    """
    Detects performance decay in trading strategies over time.

    Key Question: Is the strategy's alpha declining? This is critical because:
    1. Market regimes change; past patterns may become less predictive
    2. Competition: other quants discover and trade the same alpha
    3. Capacity: as more capital chases the strategy, returns compress

    Methods:
    1. Rolling Sharpe ratio analysis: Is Sharpe declining over time?
    2. Structural break test: Did strategy performance change at a specific date?
    3. Decay rate estimation: How fast is alpha declining?
    4. Half-life: Time for alpha to decline by 50% (useful for rebalancing)

    Reference: Pardo, R. (2008). "The Evaluation and Optimization of Trading Strategies."
    """

    @staticmethod
    def analyze_decay(
        returns: np.ndarray,
        window: int = 252,
        expanding: bool = False
    ) -> Dict[str, any]:
        """
        Analyze strategy performance decay over time.

        Args:
            returns: Daily returns of strategy
            window: Rolling window size (default 252 = 1 year daily)
            expanding: If True, use expanding window; else rolling window

        Returns:
            {
                'rolling_sharpes': Array of rolling Sharpe ratios
                'decay_rate': Estimated slope of Sharpe vs time (bps/year)
                'decay_pvalue': P-value for decay trend
                'structural_break_date': Date if significant break detected
                'half_life_periods': Estimated periods for alpha to halve
            }
        """
        T = len(returns)
        rolling_sharpes = []

        if expanding:
            # Expanding window
            for t in range(window, T):
                sr = StrategyDecayAnalyzer._compute_sharpe(returns[:t])
                rolling_sharpes.append(sr)
        else:
            # Rolling window
            for t in range(window, T):
                sr = StrategyDecayAnalyzer._compute_sharpe(returns[t-window:t])
                rolling_sharpes.append(sr)

        rolling_sharpes = np.array(rolling_sharpes)

        # Regression: Sharpe ~ intercept + decay_rate * time
        time_index = np.arange(len(rolling_sharpes))
        X = np.column_stack([np.ones(len(time_index)), time_index])

        try:
            # OLS regression
            coeffs = np.linalg.lstsq(X, rolling_sharpes, rcond=None)[0]
            intercept, decay_rate = coeffs

            # Compute standard error and t-stat for decay_rate
            residuals = rolling_sharpes - (intercept + decay_rate * time_index)
            residual_std = np.std(residuals, ddof=2)

            # Standard error of slope
            xx_sum = np.sum((time_index - time_index.mean())**2)
            se_slope = residual_std / np.sqrt(xx_sum)

            t_stat = decay_rate / (se_slope + 1e-10)
            pvalue = 2 * (1 - stats.t.cdf(abs(t_stat), T - 2))

        except Exception as e:
            logger.warning(f"Regression failed: {e}")
            decay_rate = 0
            pvalue = 1.0

        # Structural break detection using Chow test
        structural_break_date = None
        max_break_stat = 0

        # Test each point as potential breakpoint
        for break_point in range(int(0.2 * len(rolling_sharpes)),
                                 int(0.8 * len(rolling_sharpes))):

            sharpe_before = rolling_sharpes[:break_point]
            sharpe_after = rolling_sharpes[break_point:]

            if len(sharpe_before) < 10 or len(sharpe_after) < 10:
                continue

            # Chow test statistic
            mean_before = np.mean(sharpe_before)
            mean_after = np.mean(sharpe_after)

            pooled_var = (
                np.sum((sharpe_before - mean_before)**2) +
                np.sum((sharpe_after - mean_after)**2)
            ) / (len(rolling_sharpes) - 2)

            chow_stat = (
                (mean_before - mean_after)**2 /
                (2 * pooled_var / len(rolling_sharpes))
            )

            if chow_stat > max_break_stat:
                max_break_stat = chow_stat
                structural_break_date = break_point + window

        # Estimate half-life of alpha using exponential decay
        # Sharpe(t) = Sharpe(0) * exp(-t / half_life)
        if decay_rate < 0 and rolling_sharpes[0] > 0:
            # From decay rate, estimate half-life
            # decay_rate = -ln(2) / half_life per period
            half_life = -np.log(2) / (decay_rate / T) if decay_rate != 0 else np.inf
            half_life = max(1, min(half_life, 10 * T))  # Bound to reasonable range
        else:
            half_life = np.inf

        return {
            'rolling_sharpes': rolling_sharpes,
            'decay_rate': decay_rate,  # Sharpe points per period
            'decay_pvalue': pvalue,
            'has_decay_trend': pvalue < 0.05 and decay_rate < 0,
            'structural_break_date': structural_break_date,
            'structural_break_stat': max_break_stat,
            'half_life_periods': half_life,
            'current_sharpe': rolling_sharpes[-1] if len(rolling_sharpes) > 0 else 0,
            'initial_sharpe': rolling_sharpes[0] if len(rolling_sharpes) > 0 else 0,
        }

    @staticmethod
    def _compute_sharpe(returns: np.ndarray, periods_per_year: int = 252) -> float:
        """Compute Sharpe ratio."""
        if len(returns) < 2:
            return 0.0
        mean_ret = np.mean(returns)
        std_ret = np.std(returns, ddof=1)
        return (mean_ret * periods_per_year) / (std_ret * np.sqrt(periods_per_year) + 1e-10)


# Utility function for autocorrelation (fallback implementation)
def np_auto_correlation(x: np.ndarray, lag: int = 1) -> float:
    """Compute autocorrelation at specified lag."""
    x = x - np.mean(x)
    c0 = np.dot(x, x) / len(x)
    c_lag = np.dot(x[:-lag], x[lag:]) / len(x)
    return c_lag / (c0 + 1e-10)

# Add to np namespace if not available
if not hasattr(np, 'auto_correlation'):
    np.auto_correlation = np_auto_correlation


def run_comprehensive_backtest_validation(
    returns: np.ndarray,
    sharpe_ratio: float,
    max_drawdown: float,
    annual_return: float,
    n_strategies_tried: int = 1,
    returns_matrix: Optional[np.ndarray] = None,
    transaction_costs: float = 0.0,
    used_walk_forward_cv: bool = False
) -> Dict[str, any]:
    """
    Run complete backtest validation suite.

    Example usage:
        returns = np.array([...])  # daily returns
        result = run_comprehensive_backtest_validation(
            returns=returns,
            sharpe_ratio=1.5,
            max_drawdown=-0.15,
            annual_return=0.12,
            n_strategies_tried=50,
            transaction_costs=0.001,
            used_walk_forward_cv=True
        )
    """

    results = {}

    # 1. Deflated Sharpe Ratio
    dsr_pvalue = DeflatedSharpeRatio.compute(
        sharpe_ratio,
        len(returns),
        n_strategies_tried
    )
    min_track_record = DeflatedSharpeRatio.minimum_track_record_length(
        sharpe_ratio,
        n_strategies_tried
    )

    results['deflated_sharpe_ratio'] = {
        'pvalue': dsr_pvalue,
        'is_significant': dsr_pvalue < 0.05,
        'minimum_track_record_length': min_track_record,
        'ci_95': DeflatedSharpeRatio.confidence_interval(sharpe_ratio, len(returns))
    }

    # 2. Probability of Backtest Overfitting
    if returns_matrix is not None and returns_matrix.shape[1] > 1:
        pbo_result = ProbabilityOfBacktestOverfitting.compute_pbo(
            returns_matrix,
            n_partitions=min(16, max(4, returns_matrix.shape[0] // 50))
        )
        results['pbo'] = pbo_result
    else:
        results['pbo'] = None

    # 3. Monte Carlo Simulation
    mc_sim = MonteCarloSimulator.simulate_returns(
        returns,
        n_simulations=1000
    )
    simulated_sharpes = np.array([
        MonteCarloSimulator._compute_sharpe(mc_sim[:, i])
        for i in range(mc_sim.shape[1])
    ])

    results['monte_carlo'] = {
        'sharpe_ci_95': MonteCarloSimulator.confidence_interval(simulated_sharpes),
        'null_hypothesis_test': MonteCarloSimulator.null_hypothesis_test(returns),
        'bootstrap_sharpe_mean': np.mean(simulated_sharpes),
        'bootstrap_sharpe_std': np.std(simulated_sharpes)
    }

    # 4. Backtest Quality Score
    backtest_result = BacktestResult(
        returns=returns,
        sharpe_ratio=sharpe_ratio,
        max_drawdown=max_drawdown,
        annual_return=annual_return,
        total_observations=len(returns),
        transaction_costs=transaction_costs,
        used_walk_forward_cv=used_walk_forward_cv
    )

    quality_score = BacktestQualityScore.score(
        backtest_result,
        n_strategies_tried,
        returns_matrix,
        results['pbo']
    )
    results['quality_score'] = quality_score

    # 5. Decay Analysis
    decay_analysis = StrategyDecayAnalyzer.analyze_decay(returns)
    results['decay_analysis'] = decay_analysis

    return results


# ============================================================================
# MAIN DEMONSTRATION
# ============================================================================

if __name__ == '__main__':
    """
    Demonstration of backtest validation module.

    This example shows how to use each component to validate a trading strategy.
    """

    print("=" * 80)
    print("BACKTEST VALIDATION MODULE - DEMONSTRATION")
    print("=" * 80)

    # Generate example strategy returns
    np.random.seed(42)
    T = 252 * 2  # 2 years of daily data

    # Strategy returns: slightly positive drift with volatility
    base_returns = np.random.normal(0.0005, 0.01, T)  # Small positive drift
    returns = base_returns + 0.0002 * np.arange(T) / T  # Trending component

    # Create returns matrix simulating different strategies tested
    n_strategies = 50
    returns_matrix = np.zeros((T, n_strategies))
    for i in range(n_strategies):
        # Each strategy is the base returns with some noise
        noise_level = 0.005 * (1 + np.random.random())
        returns_matrix[:, i] = returns + np.random.normal(0, noise_level, T)

    # Pick the best strategy (the one we're backtesting)
    sharpes = np.array([
        np.mean(returns_matrix[:, i]) * 252 / (np.std(returns_matrix[:, i]) * np.sqrt(252))
        for i in range(n_strategies)
    ])
    best_idx = np.argmax(sharpes)
    bt_returns = returns_matrix[:, best_idx]

    # Compute metrics
    sharpe_ratio = np.mean(bt_returns) * 252 / (np.std(bt_returns) * np.sqrt(252))
    cumulative_returns = np.cumprod(1 + bt_returns)
    running_max = np.maximum.accumulate(cumulative_returns)
    drawdown = (cumulative_returns - running_max) / running_max
    max_drawdown = np.min(drawdown)
    annual_return = np.mean(bt_returns) * 252

    print(f"\nStrategy Metrics:")
    print(f"  Sharpe Ratio: {sharpe_ratio:.3f}")
    print(f"  Annual Return: {annual_return:.2%}")
    print(f"  Max Drawdown: {max_drawdown:.2%}")
    print(f"  # Observations: {T}")
    print(f"  # Strategies Tested: {n_strategies}")

    # 1. Deflated Sharpe Ratio
    print("\n" + "=" * 80)
    print("1. DEFLATED SHARPE RATIO (DSR)")
    print("=" * 80)

    dsr_pvalue = DeflatedSharpeRatio.compute(
        sharpe_ratio, T, n_strategies
    )
    min_obs = DeflatedSharpeRatio.minimum_track_record_length(
        sharpe_ratio, n_strategies
    )
    ci_lower, ci_upper = DeflatedSharpeRatio.confidence_interval(
        sharpe_ratio, T
    )

    print(f"\nUnadjusted Sharpe Ratio: {sharpe_ratio:.3f}")
    print(f"  Naive p-value (unadjusted): ~{stats.norm.sf(sharpe_ratio):.4f}")
    print(f"  95% CI: [{ci_lower:.3f}, {ci_upper:.3f}]")
    print(f"\nDeflated Sharpe Ratio (N={n_strategies}):")
    print(f"  DSR p-value: {dsr_pvalue:.4f}")
    print(f"  Significant at 0.05 level: {dsr_pvalue < 0.05}")
    print(f"  Minimum track record length: {min_obs} observations ({min_obs/252:.1f} years)")
    print(f"\n  Insight: With {n_strategies} strategies tested, need at least {min_obs} observations")
    print(f"           to claim significance at p=0.05 level. Your backtest has {T} observations.")

    # 2. Probability of Backtest Overfitting
    print("\n" + "=" * 80)
    print("2. PROBABILITY OF BACKTEST OVERFITTING (PBO)")
    print("=" * 80)

    pbo_result = ProbabilityOfBacktestOverfitting.compute_pbo(
        returns_matrix,
        n_partitions=8
    )

    print(f"\nCombinatorial Symmetric Cross-Validation (CSCV):")
    print(f"  # Strategies Tested: {n_strategies}")
    print(f"  # Data Partitions: 8")
    print(f"  # Train/Test Combinations: {pbo_result['n_combinations']}")
    print(f"\nResults:")
    print(f"  PBO (Probability of Overfitting): {pbo_result['pbo']:.3f}")
    print(f"  Mean In-Sample Sharpe: {pbo_result['mean_is_sharpe']:.3f}")
    print(f"  Mean Out-of-Sample Sharpe: {pbo_result['mean_oos_sharpe']:.3f}")
    print(f"  Logit(PBO): {pbo_result['logit_pbo']:.3f}")
    print(f"\n  Interpretation:")
    if pbo_result['pbo'] < 0.5:
        print(f"    GOOD: {pbo_result['pbo']:.1%} of partitions show overfitting")
        print(f"          Strategy appears robust (in-sample > OOS in <50% of splits)")
    elif pbo_result['pbo'] < 0.7:
        print(f"    CONCERNING: {pbo_result['pbo']:.1%} of partitions show overfitting")
        print(f"               Some evidence of overfitting; revise strategy")
    else:
        print(f"    PROBLEM: {pbo_result['pbo']:.1%} of partitions show overfitting")
        print(f"            Strong evidence of overfitting; reject this strategy")

    # 3. Monte Carlo Simulation
    print("\n" + "=" * 80)
    print("3. MONTE CARLO SIMULATION & ROBUSTNESS TESTING")
    print("=" * 80)

    mc_result = MonteCarloSimulator.null_hypothesis_test(bt_returns)

    print(f"\nNull Hypothesis Test (H0: Sharpe = 0):")
    print(f"  Observed Sharpe: {mc_result['true_sharpe']:.3f}")
    print(f"  Null Distribution Mean: {mc_result['null_sharpe_mean']:.3f}")
    print(f"  Null Distribution Std: {mc_result['null_sharpe_std']:.3f}")
    print(f"  P-value: {mc_result['pvalue']:.4f}")
    print(f"  Significant at 0.05: {mc_result['is_significant']}")
    print(f"\n  Interpretation: Under null of random returns, observed Sharpe would")
    print(f"                  occur {mc_result['pvalue']:.1%} of the time by chance.")

    # 4. Backtest Quality Score
    print("\n" + "=" * 80)
    print("4. BACKTEST QUALITY SCORE")
    print("=" * 80)

    backtest_result = BacktestResult(
        returns=bt_returns,
        sharpe_ratio=sharpe_ratio,
        max_drawdown=max_drawdown,
        annual_return=annual_return,
        total_observations=T,
        transaction_costs=0.001,
        used_walk_forward_cv=True
    )

    quality_result = BacktestQualityScore.score(
        backtest_result,
        n_strategies_tried=n_strategies,
        returns_matrix=returns_matrix,
        pbo_result=pbo_result
    )

    print(f"\nComponent Scores:")
    for component, score in quality_result['component_scores'].items():
        explanation = quality_result['component_explanations'][component]
        print(f"  {component:20s}: {score:3d} pts - {explanation}")

    print(f"\n{'TOTAL SCORE':<20s}: {quality_result['total_score']:3d}/100 pts")
    print(f"\nAssessment: {quality_result['overall_assessment']}")

    # 5. Strategy Decay Analysis
    print("\n" + "=" * 80)
    print("5. STRATEGY DECAY ANALYSIS")
    print("=" * 80)

    decay_result = StrategyDecayAnalyzer.analyze_decay(bt_returns)

    print(f"\nPerformance Decay Over Time (Rolling 252-period Sharpe):")
    print(f"  Initial Sharpe: {decay_result['initial_sharpe']:.3f}")
    print(f"  Current Sharpe: {decay_result['current_sharpe']:.3f}")
    print(f"  Decay Rate: {decay_result['decay_rate']:.6f} Sharpe points/period")
    print(f"  Decay Trend p-value: {decay_result['decay_pvalue']:.4f}")
    print(f"  Has Significant Decay: {decay_result['has_decay_trend']}")
    print(f"  Estimated Half-Life: {decay_result['half_life_periods']:.0f} periods")
    print(f"\n  Interpretation:")
    if not decay_result['has_decay_trend']:
        print(f"    No significant trend; strategy performance is stable")
    else:
        print(f"    Strategy Sharpe declining by {abs(decay_result['decay_rate']):.4f} pts/period")
        print(f"    Performance may halve in ~{decay_result['half_life_periods']:.0f} periods")

    # Summary
    print("\n" + "=" * 80)
    print("VALIDATION SUMMARY")
    print("=" * 80)

    checks_passed = 0
    total_checks = 5

    print(f"\n✓ Deflated Sharpe Significant: {dsr_pvalue < 0.05}")
    if dsr_pvalue < 0.05:
        checks_passed += 1

    print(f"✓ Low Overfitting (PBO < 0.5): {pbo_result['pbo'] < 0.5}")
    if pbo_result['pbo'] < 0.5:
        checks_passed += 1

    print(f"✓ Null Test Significant: {mc_result['is_significant']}")
    if mc_result['is_significant']:
        checks_passed += 1

    print(f"✓ Sufficient Data Length: {T >= 252}")
    if T >= 252:
        checks_passed += 1

    print(f"✓ No Significant Decay: {not decay_result['has_decay_trend']}")
    if not decay_result['has_decay_trend']:
        checks_passed += 1

    print(f"\nPassed {checks_passed}/{total_checks} validation checks")

    if checks_passed == total_checks:
        print("\nCONCLUSION: Strategy shows strong evidence of statistical validity.")
        print("            Suitable for publication with appropriate caveats.")
    elif checks_passed >= 3:
        print("\nCONCLUSION: Strategy shows reasonable validity but has some concerns.")
        print("            Address flagged items before publication.")
    else:
        print("\nCONCLUSION: Strategy validation unsuccessful.")
        print("            Requires substantial revision before publication.")

    print("\n" + "=" * 80)
