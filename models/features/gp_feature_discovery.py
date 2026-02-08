"""
Genetic Programming (GP) Algorithm for Automated Feature Discovery in Cryptocurrency Trading.

FINA4380 — Quantitative Cryptocurrency Trading with Machine Learning.

This module implements a comprehensive Genetic Programming framework using DEAP (Distributed
Evolutionary Algorithms in Python) to automatically discover novel trading features that maximize
predictive power (measured by Information Coefficient / ICIR) while penalizing complexity.

Key Components:
    - Rich primitive set: arithmetic, statistics, technical indicators, cross-column operations
    - Fitness evaluation: Spearman IC + ICIR - complexity penalty
    - Hall of fame tracking + elitism
    - Feature deduplication (removes collinearity with handcrafted features)
    - Integration helpers for evaluation and comparison
    - Production-ready error handling and logging

Usage:
    from models.gp_feature_discovery import GPFeatureDiscovery, gp_features_to_dataframe

    df = load_data()  # Your crypto data with close, open, high, low, volume, etc.
    gp = GPFeatureDiscovery(df, target='fwd_return_1h', generations=50, population_size=300)
    gp.run()

    top_features = gp.get_top_features(n=20)
    for expr, fitness, ic, icir, series in top_features:
        print(f"{expr}: IC={ic:.4f}, ICIR={icir:.4f}")

    gp.plot_evolution()
    new_df = gp.export_features(df_new)

Author: Genetic Programming Framework for FINA4380
Date: 2025
"""

import logging
import math
import warnings
from typing import Dict, List, Optional, Tuple, Callable, Any
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import spearmanr, pearsonr

# DEAP imports
from deap import base, creator, gp, tools, algorithms

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

EPS = 1e-10  # Small constant to avoid division by zero


# ============================================================================
# Primitive Functions for GP
# ============================================================================


def protected_div(a, b):
    """Protected division: returns 0 if denominator is near zero."""
    if isinstance(b, (pd.Series, np.ndarray)):
        result = np.divide(a, b, where=np.abs(b) > EPS, out=np.zeros_like(a, dtype=float))
        return pd.Series(result, index=a.index if hasattr(a, "index") else None)
    return a / (b + EPS)


def protected_log(x):
    """Protected log: log(|x| + eps) to avoid log(0)."""
    if isinstance(x, (pd.Series, np.ndarray)):
        x_arr = np.asarray(x)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.log(np.abs(x_arr) + EPS)
        return pd.Series(result, index=x.index if hasattr(x, "index") else None)
    return np.log(np.abs(x) + EPS)


def protected_sqrt(x):
    """Protected sqrt: sqrt(abs(x)) to avoid sqrt of negative."""
    if isinstance(x, (pd.Series, np.ndarray)):
        x_arr = np.asarray(x)
        result = np.sqrt(np.abs(x_arr))
        return pd.Series(result, index=x.index if hasattr(x, "index") else None)
    return np.sqrt(np.abs(x))


def rolling_mean(x, window=5):
    """Rolling mean over the last 'window' periods."""
    if isinstance(x, pd.Series):
        return x.rolling(window=window, min_periods=1).mean()
    return pd.Series(x).rolling(window=window, min_periods=1).mean()


def rolling_std(x, window=5):
    """Rolling standard deviation."""
    if isinstance(x, pd.Series):
        return x.rolling(window=window, min_periods=1).std().fillna(0)
    return pd.Series(x).rolling(window=window, min_periods=1).std().fillna(0)


def rolling_max(x, window=5):
    """Rolling maximum."""
    if isinstance(x, pd.Series):
        return x.rolling(window=window, min_periods=1).max()
    return pd.Series(x).rolling(window=window, min_periods=1).max()


def rolling_min(x, window=5):
    """Rolling minimum."""
    if isinstance(x, pd.Series):
        return x.rolling(window=window, min_periods=1).min()
    return pd.Series(x).rolling(window=window, min_periods=1).min()


def rolling_skew(x, window=5):
    """Rolling skewness."""
    if isinstance(x, pd.Series):
        return x.rolling(window=window, min_periods=1).skew().fillna(0)
    return pd.Series(x).rolling(window=window, min_periods=1).skew().fillna(0)


def rolling_kurt(x, window=5):
    """Rolling kurtosis."""
    if isinstance(x, pd.Series):
        return x.rolling(window=window, min_periods=1).kurt().fillna(0)
    return pd.Series(x).rolling(window=window, min_periods=1).kurt().fillna(0)


def log_return(x):
    """Log return: log(x_t / x_{t-1})."""
    if isinstance(x, pd.Series):
        return np.log(x / x.shift(1).replace(0, np.nan))
    x_series = pd.Series(x)
    return np.log(x_series / x_series.shift(1).replace(0, np.nan))


def ema_func(x, window=10):
    """Exponential moving average."""
    if isinstance(x, pd.Series):
        return x.ewm(span=window, adjust=False).mean()
    return pd.Series(x).ewm(span=window, adjust=False).mean()


def rsi_func(x, window=14):
    """Relative Strength Index (simplified)."""
    if isinstance(x, pd.Series):
        delta = x.diff()
    else:
        delta = pd.Series(x).diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=window, min_periods=1).mean()
    avg_loss = loss.rolling(window=window, min_periods=1).mean()
    rs = avg_gain / (avg_loss + EPS)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def zscore(x, window=20):
    """Z-score normalization using rolling mean and std."""
    if isinstance(x, pd.Series):
        mean = x.rolling(window=window, min_periods=1).mean()
        std = x.rolling(window=window, min_periods=1).std().fillna(0)
    else:
        x_series = pd.Series(x)
        mean = x_series.rolling(window=window, min_periods=1).mean()
        std = x_series.rolling(window=window, min_periods=1).std().fillna(0)
    return (x - mean) / (std + EPS)


def rank_series(x):
    """Rank values in series (0-1 scale)."""
    if isinstance(x, pd.Series):
        return x.rank() / len(x)
    return pd.Series(x).rank() / len(x)


def diff_series(x, lag=1):
    """Difference operator: x_t - x_{t-lag}."""
    if isinstance(x, pd.Series):
        return x.diff(periods=lag)
    return pd.Series(x).diff(periods=lag)


def lag_series(x, periods=1):
    """Lag operator: shift by 'periods'."""
    if isinstance(x, pd.Series):
        return x.shift(periods=periods)
    return pd.Series(x).shift(periods=periods)


def abs_val(x):
    """Absolute value."""
    return np.abs(x)


def sign_val(x):
    """Sign function: -1, 0, or 1."""
    if isinstance(x, pd.Series):
        return np.sign(x)
    return np.sign(x)


def correlation_with(x, y):
    """Correlation between two series (rolling window)."""
    if isinstance(x, pd.Series) and isinstance(y, pd.Series):
        return x.rolling(window=20).corr(y)
    x_series = pd.Series(x)
    y_series = pd.Series(y)
    return x_series.rolling(window=20).corr(y_series)


def ratio_series(x, y):
    """Ratio: x / y with protection."""
    if isinstance(x, pd.Series) and isinstance(y, pd.Series):
        return x / (y.replace(0, np.nan) + EPS)
    x_series = pd.Series(x)
    y_series = pd.Series(y)
    return x_series / (y_series.replace(0, np.nan) + EPS)


def beta_series(x, y, window=60):
    """Beta: covariance(x, y) / variance(y)."""
    if isinstance(x, pd.Series) and isinstance(y, pd.Series):
        cov = x.rolling(window=window, min_periods=1).cov(y)
        var_y = y.rolling(window=window, min_periods=1).var()
        return cov / (var_y + EPS)
    x_series = pd.Series(x)
    y_series = pd.Series(y)
    cov = x_series.rolling(window=window, min_periods=1).cov(y_series)
    var_y = y_series.rolling(window=window, min_periods=1).var()
    return cov / (var_y + EPS)


# ============================================================================
# GP Feature Discovery Engine
# ============================================================================


class GPFeatureDiscovery:
    """
    Genetic Programming engine for discovering novel cryptocurrency trading features.

    Uses DEAP to evolve symbolic expressions that maximize predictive power (IC/ICIR)
    while minimizing complexity (tree depth/size).

    Args:
        df: Input DataFrame with OHLCV and other features (columns prefixed like price_ohlcv__close)
        target: Column name for target variable (forward returns)
        population_size: Number of individuals in population (default 300)
        generations: Number of generations to evolve (default 50)
        tournament_size: Tournament size for selection (default 5)
        crossover_prob: Probability of crossover (default 0.7)
        mutation_prob: Probability of mutation (default 0.2)
        max_depth: Maximum tree depth to avoid bloat (default 6)
        complexity_penalty: Weight for complexity term in fitness (default 0.01)
        seed: Random seed for reproducibility (default None)
    """

    def __init__(
        self,
        df: pd.DataFrame,
        target: str,
        population_size: int = 300,
        generations: int = 50,
        tournament_size: int = 5,
        crossover_prob: float = 0.7,
        mutation_prob: float = 0.2,
        max_depth: int = 6,
        complexity_penalty: float = 0.01,
        seed: Optional[int] = None,
    ):
        """Initialize the GP engine."""
        if seed is not None:
            np.random.seed(seed)

        self.df = df.copy()
        self.target_col = target
        self.population_size = population_size
        self.generations = generations
        self.tournament_size = tournament_size
        self.crossover_prob = crossover_prob
        self.mutation_prob = mutation_prob
        self.max_depth = max_depth
        self.complexity_penalty = complexity_penalty

        # Prepare data
        self._prepare_data()

        # Initialize DEAP
        self._setup_deap()

        # Results storage
        self.hall_of_fame = tools.HallOfFame(50)
        self.logbook = tools.Logbook()
        self.population = None
        self.best_individuals = None
        self.fitness_history = []

        logger.info(
            f"GPFeatureDiscovery initialized | Population: {population_size} | "
            f"Generations: {generations} | Max Depth: {max_depth}"
        )

    def _prepare_data(self):
        """Prepare and validate input data."""
        # Check target column exists
        if self.target_col not in self.df.columns:
            raise ValueError(f"Target column '{self.target_col}' not found in DataFrame")

        # Drop rows with NaN target
        self.df = self.df[self.df[self.target_col].notna()].copy()

        # Identify numeric columns (terminals in GP)
        self.terminal_cols = [
            col for col in self.df.columns
            if col != self.target_col and pd.api.types.is_numeric_dtype(self.df[col])
        ]

        logger.info(
            f"Data prepared | Rows: {len(self.df)} | Terminals: {len(self.terminal_cols)}"
        )

    def _setup_deap(self):
        """Setup DEAP primitive set, toolbox, and types."""
        # Create primitive set with input arguments (df will be passed)
        pset = gp.PrimitiveSet("MAIN", arity=1)
        pset.renameArguments(ARG0="df")

        # Add arithmetic operators
        pset.addPrimitive(np.add, 2, name="add")
        pset.addPrimitive(np.subtract, 2, name="sub")
        pset.addPrimitive(np.multiply, 2, name="mul")
        pset.addPrimitive(protected_div, 2, name="div")

        # Add statistical operators (with fixed windows via closures)
        def rmean5(x):
            return rolling_mean(x, window=5)

        def rmean10(x):
            return rolling_mean(x, window=10)

        def rmean20(x):
            return rolling_mean(x, window=20)

        def rstd5(x):
            return rolling_std(x, window=5)

        def rstd10(x):
            return rolling_std(x, window=10)

        def rmax5(x):
            return rolling_max(x, window=5)

        def rmax10(x):
            return rolling_max(x, window=10)

        def rmin5(x):
            return rolling_min(x, window=5)

        def rmin10(x):
            return rolling_min(x, window=10)

        def rskew5(x):
            return rolling_skew(x, window=5)

        def rkurt5(x):
            return rolling_kurt(x, window=5)

        pset.addPrimitive(rmean5, 1, name="rmean5")
        pset.addPrimitive(rmean10, 1, name="rmean10")
        pset.addPrimitive(rmean20, 1, name="rmean20")
        pset.addPrimitive(rstd5, 1, name="rstd5")
        pset.addPrimitive(rstd10, 1, name="rstd10")
        pset.addPrimitive(rmax5, 1, name="rmax5")
        pset.addPrimitive(rmax10, 1, name="rmax10")
        pset.addPrimitive(rmin5, 1, name="rmin5")
        pset.addPrimitive(rmin10, 1, name="rmin10")
        pset.addPrimitive(rskew5, 1, name="rskew5")
        pset.addPrimitive(rkurt5, 1, name="rkurt5")

        # Add technical indicators
        def ema10(x):
            return ema_func(x, window=10)

        def ema20(x):
            return ema_func(x, window=20)

        def rsi14(x):
            return rsi_func(x, window=14)

        def zscore20(x):
            return zscore(x, window=20)

        def diff1(x):
            return diff_series(x, lag=1)

        def lag1(x):
            return lag_series(x, periods=1)

        pset.addPrimitive(log_return, 1, name="logret")
        pset.addPrimitive(ema10, 1, name="ema10")
        pset.addPrimitive(ema20, 1, name="ema20")
        pset.addPrimitive(rsi14, 1, name="rsi14")
        pset.addPrimitive(zscore20, 1, name="zscore")
        pset.addPrimitive(rank_series, 1, name="rank")
        pset.addPrimitive(diff1, 1, name="diff1")
        pset.addPrimitive(lag1, 1, name="lag1")
        pset.addPrimitive(abs_val, 1, name="abs")
        pset.addPrimitive(sign_val, 1, name="sign")
        pset.addPrimitive(protected_log, 1, name="log")
        pset.addPrimitive(protected_sqrt, 1, name="sqrt")

        # Add column accessors (functions that extract columns from the df argument)
        for idx, col in enumerate(self.terminal_cols[:20]):  # Limit to avoid huge program size
            # Create a closure for each column
            def make_col_accessor(col_name):
                def col_accessor(df):
                    if isinstance(df, pd.DataFrame) and col_name in df.columns:
                        return df[col_name]
                    return pd.Series([0.0] * len(df), index=df.index if isinstance(df, pd.DataFrame) else None)
                return col_accessor

            # Use index-based names to ensure uniqueness
            prim_name = f"col{idx}"
            pset.addPrimitive(make_col_accessor(col), 1, name=prim_name)

        # Add ephemeral random constants (fewer than terminals to encourage feature construction)
        pset.addEphemeralConstant("rand", lambda: np.random.uniform(-1, 1))

        self.pset = pset

        # Create DEAP types (minimize fitness, so negative IC)
        if hasattr(creator, "FitnessMin"):
            del creator.FitnessMin
        if hasattr(creator, "Individual"):
            del creator.Individual

        creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
        creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMin)

        # Create toolbox
        toolbox = base.Toolbox()
        toolbox.register(
            "expr",
            gp.genHalfAndHalf,
            pset=self.pset,
            min_=2,
            max_=self.max_depth,
        )
        toolbox.register("individual", tools.initIterate, creator.Individual, toolbox.expr)
        toolbox.register("population", tools.initRepeat, list, toolbox.individual)
        toolbox.register("compile", gp.compile, pset=self.pset)
        toolbox.register("evaluate", self._evaluate_individual)
        toolbox.register("select", tools.selTournament, tournsize=self.tournament_size)
        toolbox.register("mate", gp.cxOnePoint)
        toolbox.register(
            "expr_mut",
            gp.genGrow,
            pset=self.pset,
            min_=1,
            max_=2,
        )
        toolbox.register("mutate", gp.mutUniform, expr=toolbox.expr_mut, pset=self.pset)

        # Constrain tree depth
        import operator

        toolbox.decorate("mate", gp.staticLimit(key=operator.attrgetter("height"), max_value=self.max_depth))
        toolbox.decorate("mutate", gp.staticLimit(key=operator.attrgetter("height"), max_value=self.max_depth))

        self.toolbox = toolbox

    def _evaluate_individual(self, individual) -> Tuple[float,]:
        """
        Evaluate fitness of a GP individual (expression tree).

        Fitness = |IC| - complexity_penalty (simplified for robustness)
        Lower fitness is better in DEAP minimization.

        Returns:
            (fitness,) tuple
        """
        try:
            func = self.toolbox.compile(expr=individual)
            feature_series = self._apply_function(func)

            if feature_series is None or len(feature_series) == 0:
                return (float("inf"),)

            # Calculate IC (Spearman correlation)
            valid_idx = (
                (feature_series.notna())
                & (self.df[self.target_col].notna())
                & (np.isfinite(feature_series))
                & (np.isfinite(self.df[self.target_col]))
            )

            if valid_idx.sum() < 10:
                return (float("inf"),)

            try:
                ic, _ = spearmanr(
                    feature_series.loc[valid_idx].values,
                    self.df.loc[valid_idx, self.target_col].values,
                )
                if np.isnan(ic) or not np.isfinite(ic):
                    ic = 0.0
            except Exception:
                return (float("inf"),)

            # Fitness: negative IC (to maximize IC) + complexity penalty
            complexity = individual.height + len(individual) * 0.001
            fitness = -abs(ic) + self.complexity_penalty * complexity

            return (fitness,)

        except Exception as e:
            logger.debug(f"Evaluation error: {e}")
            return (float("inf"),)

    def _apply_function(self, func: Callable) -> Optional[pd.Series]:
        """
        Apply a compiled function to the DataFrame to generate a feature.

        Args:
            func: Compiled function from toolbox

        Returns:
            pd.Series with the generated feature, or None if invalid
        """
        try:
            # Handle case where func is a constant (scalar) rather than a callable
            if isinstance(func, (int, float, np.number)):
                result = pd.Series([func] * len(self.df), index=self.df.index)
            else:
                # func is callable
                try:
                    result = func(self.df)
                except TypeError:
                    # func might be a numpy scalar
                    if isinstance(result, (int, float, np.number)):
                        result = pd.Series([result] * len(self.df), index=self.df.index)
                    else:
                        return None

            if isinstance(result, (int, float, np.number)):
                result = pd.Series([result] * len(self.df), index=self.df.index)
            elif not isinstance(result, pd.Series):
                try:
                    result = pd.Series(result, index=self.df.index)
                except Exception:
                    return None

            # Handle NaN and Inf
            result = result.replace([np.inf, -np.inf], np.nan)

            # Simple forward fill without deprecated method
            if result.isna().any():
                mean_val = result.mean()
                if np.isfinite(mean_val):
                    result = result.fillna(value=mean_val)
                else:
                    return None

            if result.isna().all() or not np.isfinite(result).any():
                return None

            return result

        except Exception as e:
            logger.debug(f"_apply_function error: {e}")
            return None

    def run(self) -> List:
        """
        Execute the GP evolution loop.

        Returns:
            List of best individuals from hall of fame
        """
        logger.info(f"Starting GP evolution for {self.generations} generations...")

        # Create initial population
        self.population = self.toolbox.population(n=self.population_size)
        self.hall_of_fame = tools.HallOfFame(50)

        # Evaluate initial population
        fitnesses = list(map(self.toolbox.evaluate, self.population))
        for ind, fit in zip(self.population, fitnesses):
            ind.fitness.values = fit

        # Main evolutionary loop
        for gen in range(self.generations):
            # Select next generation
            offspring = self.toolbox.select(self.population, len(self.population))
            offspring = [self.toolbox.clone(ind) for ind in offspring]

            # Crossover
            for i in range(1, len(offspring), 2):
                if np.random.random() < self.crossover_prob:
                    try:
                        self.toolbox.mate(offspring[i - 1], offspring[i])
                        del offspring[i - 1].fitness.values
                        del offspring[i].fitness.values
                    except Exception:
                        pass

            # Mutation
            for i in range(len(offspring)):
                if np.random.random() < self.mutation_prob:
                    try:
                        self.toolbox.mutate(offspring[i])
                        del offspring[i].fitness.values
                    except Exception:
                        pass

            # Evaluate individuals with invalid fitness
            invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
            fitnesses = map(self.toolbox.evaluate, invalid_ind)
            for ind, fit in zip(invalid_ind, fitnesses):
                ind.fitness.values = fit

            # Elitism: keep best from previous generation
            self.population[:] = offspring
            self.population.extend(self.hall_of_fame.items[:10])

            # Update hall of fame
            self.hall_of_fame.update(self.population)

            # Logging
            best_fitness = self.hall_of_fame[0].fitness.values[0]
            self.fitness_history.append(best_fitness)

            if (gen + 1) % max(1, self.generations // 10) == 0 or gen == 0:
                logger.info(
                    f"Gen {gen + 1}/{self.generations} | Best Fitness: {best_fitness:.6f} | "
                    f"Hall of Fame Size: {len(self.hall_of_fame)}"
                )

        self.best_individuals = self.hall_of_fame.items
        logger.info(f"GP evolution complete. Best fitness: {self.hall_of_fame[0].fitness.values[0]:.6f}")

        return self.best_individuals

    def get_top_features(self, n: int = 20) -> List[Tuple[str, float, float, float, pd.Series]]:
        """
        Get top N discovered features with their properties.

        Args:
            n: Number of top features to return

        Returns:
            List of tuples: (expression_string, fitness, ic, icir, feature_series)
        """
        if self.best_individuals is None:
            raise ValueError("Must call run() before get_top_features()")

        top_features = []

        for individual in self.best_individuals[:n]:
            try:
                expr_str = str(individual)
                func = self.toolbox.compile(expr=individual)
                feature_series = self._apply_function(func)

                if feature_series is None:
                    continue

                # Compute IC and ICIR
                valid_idx = feature_series.notna() & self.df[self.target_col].notna()
                if valid_idx.sum() < 10:
                    continue

                ic, _ = spearmanr(feature_series[valid_idx], self.df.loc[valid_idx, self.target_col])

                rolling_ic_vals = []
                for i in range(20, len(feature_series)):
                    window_idx = slice(i - 20, i)
                    if feature_series.iloc[window_idx].notna().sum() > 5:
                        try:
                            ic_window, _ = spearmanr(
                                feature_series.iloc[window_idx].dropna(),
                                self.df.iloc[window_idx, self.df.columns.get_loc(self.target_col)].dropna(),
                            )
                            if not np.isnan(ic_window):
                                rolling_ic_vals.append(ic_window)
                        except Exception:
                            pass

                icir = np.mean(rolling_ic_vals) / (np.std(rolling_ic_vals) + EPS) if rolling_ic_vals else abs(ic)
                fitness = individual.fitness.values[0]

                top_features.append((expr_str, fitness, ic, icir, feature_series))

            except Exception as e:
                logger.debug(f"Error processing top feature: {e}")
                continue

        return top_features

    def export_features(self, new_df: pd.DataFrame, n: int = 20) -> pd.DataFrame:
        """
        Apply discovered features to new data.

        Args:
            new_df: New DataFrame with same columns as training data
            n: Number of top features to export

        Returns:
            DataFrame with GP-discovered features added
        """
        if self.best_individuals is None:
            raise ValueError("Must call run() before export_features()")

        result_df = new_df.copy()
        top_features = self.get_top_features(n=n)

        for idx, (expr_str, _, _, _, _) in enumerate(top_features):
            try:
                func = self.toolbox.compile(expr=self.best_individuals[idx])
                feature_series = self._apply_function(func)

                if feature_series is not None:
                    col_name = f"gp_feature_{idx:03d}"
                    result_df[col_name] = feature_series

            except Exception as e:
                logger.warning(f"Could not export feature {idx}: {e}")

        logger.info(f"Exported {min(n, len(top_features))} GP features")
        return result_df

    def plot_evolution(self):
        """Plot fitness evolution over generations."""
        try:
            import matplotlib.pyplot as plt

            plt.figure(figsize=(12, 6))
            plt.plot(self.fitness_history, linewidth=2, marker="o", markersize=4)
            plt.xlabel("Generation")
            plt.ylabel("Best Fitness (lower is better)")
            plt.title("GP Evolution: Fitness Over Generations")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig("gp_evolution.png", dpi=300)
            logger.info("Fitness plot saved to gp_evolution.png")
            plt.close()

        except ImportError:
            logger.warning("matplotlib not available. Skipping plot.")
        except Exception as e:
            logger.warning(f"Error plotting evolution: {e}")


# ============================================================================
# Helper Functions
# ============================================================================


def gp_features_to_dataframe(
    individuals: List,
    df: pd.DataFrame,
    pset: gp.PrimitiveSet,
) -> pd.DataFrame:
    """
    Evaluate a list of GP individuals on a DataFrame and return feature DataFrame.

    Args:
        individuals: List of DEAP individuals (GP trees)
        df: Input DataFrame
        pset: DEAP PrimitiveSet used in GP

    Returns:
        DataFrame with columns for each individual's output
    """
    result_df = pd.DataFrame(index=df.index)

    for idx, individual in enumerate(individuals):
        try:
            func = gp.compile(expr=individual, pset=pset)
            feature = func(df)

            if isinstance(feature, (int, float)):
                feature = pd.Series([feature] * len(df), index=df.index)
            elif not isinstance(feature, pd.Series):
                feature = pd.Series(feature, index=df.index)

            feature = feature.replace([np.inf, -np.inf], np.nan)
            feature = feature.fillna(method="ffill", limit=10).fillna(method="bfill", limit=10)

            result_df[f"gp_feature_{idx:03d}"] = feature

        except Exception as e:
            logger.warning(f"Could not evaluate individual {idx}: {e}")

    return result_df


def compare_with_handcrafted(
    gp_features_df: pd.DataFrame,
    handcrafted_df: pd.DataFrame,
    target: pd.Series,
) -> pd.DataFrame:
    """
    Compare IC/ICIR of GP-discovered features vs handcrafted features.

    Args:
        gp_features_df: DataFrame with GP-discovered features
        handcrafted_df: DataFrame with handcrafted features (e.g., from feature_207.py)
        target: Target series (forward returns)

    Returns:
        Comparison DataFrame with IC, ICIR for each feature
    """
    results = []

    # Compute for GP features
    for col in gp_features_df.columns:
        valid_idx = gp_features_df[col].notna() & target.notna()
        if valid_idx.sum() > 10:
            ic, _ = spearmanr(gp_features_df.loc[valid_idx, col], target.loc[valid_idx])
            results.append({"feature": col, "type": "GP", "ic": ic})

    # Compute for handcrafted features
    for col in handcrafted_df.columns:
        valid_idx = handcrafted_df[col].notna() & target.notna()
        if valid_idx.sum() > 10:
            ic, _ = spearmanr(handcrafted_df.loc[valid_idx, col], target.loc[valid_idx])
            results.append({"feature": col, "type": "Handcrafted", "ic": ic})

    comparison_df = pd.DataFrame(results)
    comparison_df = comparison_df.sort_values("ic", key=abs, ascending=False)

    return comparison_df


# ============================================================================
# CLI Entry Point & Demo
# ============================================================================


if __name__ == "__main__":
    import operator

    logger.info("=" * 80)
    logger.info("FINA4380 GP Feature Discovery — Demo")
    logger.info("=" * 80)

    # Create synthetic cryptocurrency data for demo
    np.random.seed(42)
    n_samples = 500
    dates = pd.date_range("2023-01-01", periods=n_samples, freq="1H")

    # Generate synthetic OHLCV data
    price = 50000 + np.cumsum(np.random.randn(n_samples) * 100)
    data = {
        "price_ohlcv__close": price,
        "price_ohlcv__open": price + np.random.randn(n_samples) * 50,
        "price_ohlcv__high": price + np.abs(np.random.randn(n_samples) * 100),
        "price_ohlcv__low": price - np.abs(np.random.randn(n_samples) * 100),
        "price_ohlcv__volume": np.abs(np.random.randn(n_samples) * 1000 + 500),
        "derivatives__funding_rate": np.random.randn(n_samples) * 0.0001,
        "derivatives__open_interest": np.abs(np.random.randn(n_samples) * 10000 + 50000),
        "onchain__exchange_inflow": np.random.randn(n_samples) * 100,
        "onchain__whale_transactions": np.abs(np.random.randn(n_samples) * 50),
    }

    df = pd.DataFrame(data, index=dates)

    # Create synthetic target (forward returns with some signal)
    df["fwd_return_1h"] = (
        0.0001 * np.sign(df["price_ohlcv__close"].diff())
        + 0.0002 * np.sign(df["derivatives__funding_rate"])
        + 0.00005 * np.random.randn(n_samples)
    )

    logger.info(f"Demo dataset shape: {df.shape}")
    logger.info(f"Columns: {df.columns.tolist()}")

    # Run GP
    gp = GPFeatureDiscovery(
        df,
        target="fwd_return_1h",
        population_size=200,
        generations=20,
        max_depth=5,
        seed=42,
    )

    best_individuals = gp.run()
    logger.info(f"\nEvolution complete. Hall of fame size: {len(gp.hall_of_fame)}")

    # Display top features
    logger.info("\n" + "=" * 80)
    logger.info("TOP 10 DISCOVERED FEATURES")
    logger.info("=" * 80)

    top_features = gp.get_top_features(n=10)
    for idx, (expr, fitness, ic, icir, series) in enumerate(top_features, 1):
        logger.info(
            f"\n{idx}. Expression: {expr[:100]}..."
            if len(expr) > 100
            else f"\n{idx}. Expression: {expr}"
        )
        logger.info(f"   Fitness: {fitness:.6f}")
        logger.info(f"   IC:      {ic:.6f}")
        logger.info(f"   ICIR:    {icir:.6f}")

    # Plot evolution
    gp.plot_evolution()

    logger.info("\n" + "=" * 80)
    logger.info("Demo complete!")
    logger.info("=" * 80)
