"""
Information Coefficient (IC) Analysis for All Features — FINA4380.

Computes comprehensive IC metrics for every feature in the dataset to
assess their individual predictive power for forward returns.

Metrics computed per feature:
    - IC:     Pearson correlation with forward returns
    - RIC:    Rank IC (Spearman correlation)
    - ICIR:   IC Information Ratio  = mean(IC) / std(IC)   (higher = more consistent)
    - RICIR:  Rank IC Information Ratio
    - t-stat: Statistical significance of IC
    - p-value: Two-sided p-value for IC significance
    - Hit Rate: % of rolling windows where IC > 0

Additionally:
    - Rolling IC over time (detects IC decay)
    - IC by feature group (price, volatility, technical, etc.)
    - Feature ranking and selection recommendations
    - Turnover analysis (IC stability across periods)

Usage:
    from models.ic_analysis import ICAnalyzer

    analyzer = ICAnalyzer(X, y)
    results = analyzer.compute_all()
    analyzer.print_summary()
    analyzer.save_report("results/ic_report.csv")
"""

import logging
from typing import Dict, List, Optional, Tuple
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


# ======================================================================
# Feature Group Definitions
# ======================================================================

FEATURE_GROUPS = {
    "Price (A)": [
        "log_return", "simple_return", "price_ohlcv__open", "price_ohlcv__high",
        "price_ohlcv__low", "price_ohlcv__close", "price_ohlcv__volume",
    ],
    "Volatility (B)": [
        "realized_vol", "rolling_sharpe", "bb_width", "bb_position",
        "skew_", "kurt_",
    ],
    "Technical (C)": [
        "momentum_", "zscore_", "rsi_", "macd", "drawdown_",
        "volume_sma", "vwap",
    ],
    "Volume (D)": [
        "volume", "quote_volume", "taker_buy", "volume_sma_ratio",
    ],
    "Microstructure (E)": [
        "orderbook", "spread", "imbalance", "depth_bid", "depth_ask",
        "ob_buy", "ob_sell",
    ],
    "Derivatives (F)": [
        "derivatives", "funding", "open_interest", "mark_price", "index_price",
    ],
    "On-Chain (G)": [
        "onchain", "network", "whale", "exchange_metrics",
        "exchange_outflow", "exchange_inflow", "net_flow",
    ],
    "Sentiment (H)": [
        "sentiment", "fear_greed", "fgi_", "social",
    ],
    "Macro (I)": [
        "macro", "btc_dominance", "total_market", "corr_20",
    ],
    "Temporal (J)": [
        "temporal", "hour", "day_of_week", "month",
    ],
    "Lag Features (K)": [
        "_lag1", "_lag2", "_lag3", "_lag4", "_lag5",
    ],
}


# ======================================================================
# IC Analyzer
# ======================================================================

class ICAnalyzer:
    """
    Comprehensive Information Coefficient analysis for feature selection.

    Computes IC, RIC, ICIR, RICIR, and statistical tests for every feature
    against the forward return target.

    Args:
        X:             Feature DataFrame
        y:             Target Series (forward returns)
        rolling_window: Window size for rolling IC computation
        min_periods:   Minimum non-NaN values to compute IC
    """

    def __init__(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        rolling_window: int = 60,
        min_periods: int = 30,
    ):
        # Align X and y on index
        common_idx = X.index.intersection(y.index)
        self.X = X.loc[common_idx].copy()
        self.y = y.loc[common_idx].copy()
        self.rolling_window = rolling_window
        self.min_periods = min_periods

        self.feature_names = self.X.columns.tolist()
        self.n_features = len(self.feature_names)
        self.n_samples = len(self.X)

        # Results storage
        self.ic_results: Optional[pd.DataFrame] = None
        self.rolling_ic: Optional[pd.DataFrame] = None
        self.group_results: Optional[pd.DataFrame] = None

        logger.info(
            f"ICAnalyzer initialized | Features: {self.n_features} | "
            f"Samples: {self.n_samples} | Rolling window: {rolling_window}"
        )

    # ------------------------------------------------------------------
    # Core IC Computations
    # ------------------------------------------------------------------

    def compute_ic(self) -> pd.DataFrame:
        """
        Compute full-sample IC (Pearson) and RIC (Spearman) for every feature.

        Returns DataFrame with columns:
            feature, ic, ric, ic_tstat, ic_pvalue, ric_tstat, ric_pvalue,
            abs_ic, abs_ric
        """
        results = []

        for col in self.feature_names:
            x = self.X[col].values
            y_vals = self.y.values

            # Drop NaN pairs
            mask = ~(np.isnan(x) | np.isnan(y_vals))
            x_clean = x[mask]
            y_clean = y_vals[mask]

            if len(x_clean) < self.min_periods:
                results.append({
                    "feature": col,
                    "ic": np.nan, "ric": np.nan,
                    "ic_tstat": np.nan, "ic_pvalue": np.nan,
                    "ric_tstat": np.nan, "ric_pvalue": np.nan,
                })
                continue

            # Pearson IC
            ic, ic_pval = stats.pearsonr(x_clean, y_clean)

            # Spearman Rank IC
            ric, ric_pval = stats.spearmanr(x_clean, y_clean)

            # t-statistic for IC significance
            n = len(x_clean)
            ic_tstat = ic * np.sqrt(n - 2) / np.sqrt(1 - ic ** 2) if abs(ic) < 1 else 0
            ric_tstat = ric * np.sqrt(n - 2) / np.sqrt(1 - ric ** 2) if abs(ric) < 1 else 0

            results.append({
                "feature": col,
                "ic": ic,
                "ric": ric,
                "ic_tstat": ic_tstat,
                "ic_pvalue": ic_pval,
                "ric_tstat": ric_tstat,
                "ric_pvalue": ric_pval,
            })

        df = pd.DataFrame(results)
        df["abs_ic"] = df["ic"].abs()
        df["abs_ric"] = df["ric"].abs()
        df["significant_5pct"] = df["ic_pvalue"] < 0.05
        df["significant_1pct"] = df["ic_pvalue"] < 0.01

        # Sort by absolute IC
        df = df.sort_values("abs_ic", ascending=False).reset_index(drop=True)

        self.ic_results = df
        logger.info(f"IC computed for {len(df)} features")
        return df

    def compute_rolling_ic(self) -> pd.DataFrame:
        """
        Compute rolling IC over time for every feature.

        This detects IC decay — features whose predictive power
        changes over time. Essential for walk-forward feature selection.

        Returns DataFrame: rows = timestamps, columns = features, values = rolling IC
        """
        rolling_ics = {}

        for col in self.feature_names:
            x = self.X[col]
            y = self.y

            # Rolling Pearson correlation
            rolling_corr = x.rolling(
                window=self.rolling_window,
                min_periods=self.min_periods,
            ).corr(y)

            rolling_ics[col] = rolling_corr

        self.rolling_ic = pd.DataFrame(rolling_ics, index=self.X.index)
        logger.info(
            f"Rolling IC computed | Window: {self.rolling_window} | "
            f"Shape: {self.rolling_ic.shape}"
        )
        return self.rolling_ic

    def compute_icir(self) -> pd.DataFrame:
        """
        Compute ICIR (IC Information Ratio) and RICIR for every feature.

        ICIR = mean(rolling_IC) / std(rolling_IC)

        Higher ICIR means the feature has consistent predictive power.
        ICIR > 0.5 is generally considered good for financial prediction.

        Returns updated ic_results DataFrame with ICIR columns.
        """
        if self.rolling_ic is None:
            self.compute_rolling_ic()
        if self.ic_results is None:
            self.compute_ic()

        # Compute ICIR from rolling ICs
        ic_mean = self.rolling_ic.mean()
        ic_std = self.rolling_ic.std()
        icir = ic_mean / ic_std.replace(0, np.nan)

        # Rank IC version
        rolling_ric = {}
        for col in self.feature_names:
            x_rank = self.X[col].rank()
            y_rank = self.y.rank()
            rolling_ric[col] = x_rank.rolling(
                window=self.rolling_window, min_periods=self.min_periods
            ).corr(y_rank)

        rolling_ric_df = pd.DataFrame(rolling_ric, index=self.X.index)
        ric_mean = rolling_ric_df.mean()
        ric_std = rolling_ric_df.std()
        ricir = ric_mean / ric_std.replace(0, np.nan)

        # Hit rate: % of rolling windows where IC > 0
        hit_rate = (self.rolling_ic > 0).mean()

        # IC turnover: std of IC differences (lower = more stable)
        ic_turnover = self.rolling_ic.diff().std()

        # Merge into results
        icir_df = pd.DataFrame({
            "feature": self.feature_names,
            "icir": icir.values,
            "ricir": ricir.values,
            "rolling_ic_mean": ic_mean.values,
            "rolling_ic_std": ic_std.values,
            "hit_rate": hit_rate.values,
            "ic_turnover": ic_turnover.values,
        })

        self.ic_results = self.ic_results.merge(icir_df, on="feature", how="left")
        self.ic_results["abs_icir"] = self.ic_results["icir"].abs()

        # Re-sort by ICIR
        self.ic_results = self.ic_results.sort_values(
            "abs_icir", ascending=False
        ).reset_index(drop=True)

        logger.info("ICIR and RICIR computed for all features")
        return self.ic_results

    # ------------------------------------------------------------------
    # Group Analysis
    # ------------------------------------------------------------------

    def _classify_feature(self, feature_name: str) -> str:
        """Classify a feature into its group."""
        feat_lower = feature_name.lower()
        for group_name, patterns in FEATURE_GROUPS.items():
            for pattern in patterns:
                if pattern.lower() in feat_lower:
                    return group_name
        return "Other"

    def compute_group_ic(self) -> pd.DataFrame:
        """
        Compute average IC metrics per feature group.

        Helps identify which categories of features are most predictive.
        """
        if self.ic_results is None:
            self.compute_icir()

        # Classify features
        self.ic_results["group"] = self.ic_results["feature"].apply(self._classify_feature)

        # Group-level aggregation
        group_agg = self.ic_results.groupby("group").agg({
            "ic": ["mean", "std", "count"],
            "ric": "mean",
            "abs_ic": "mean",
            "abs_ric": "mean",
            "icir": "mean",
            "ricir": "mean",
            "hit_rate": "mean",
            "significant_5pct": "sum",
        })

        # Flatten multi-level columns
        group_agg.columns = [
            "ic_mean", "ic_std", "n_features",
            "ric_mean", "abs_ic_mean", "abs_ric_mean",
            "icir_mean", "ricir_mean", "hit_rate_mean",
            "n_significant_5pct",
        ]

        group_agg["pct_significant"] = (
            group_agg["n_significant_5pct"] / group_agg["n_features"] * 100
        )

        group_agg = group_agg.sort_values("abs_ic_mean", ascending=False)

        self.group_results = group_agg
        logger.info(f"Group IC analysis computed for {len(group_agg)} groups")
        return group_agg

    # ------------------------------------------------------------------
    # Feature Selection
    # ------------------------------------------------------------------

    def select_features(
        self,
        ic_threshold: float = 0.02,
        icir_threshold: float = 0.3,
        pvalue_threshold: float = 0.05,
        max_features: Optional[int] = None,
        method: str = "icir",
    ) -> List[str]:
        """
        Select the best features based on IC analysis.

        Args:
            ic_threshold:    Minimum absolute IC
            icir_threshold:  Minimum absolute ICIR
            pvalue_threshold: Maximum p-value for significance
            max_features:    Maximum number of features to return
            method:          Ranking method: "ic", "ric", "icir", "ricir"

        Returns:
            List of selected feature names, ranked by chosen method.
        """
        if self.ic_results is None:
            self.compute_icir()

        df = self.ic_results.copy()

        # Apply filters
        mask = (
            (df["abs_ic"] >= ic_threshold)
            & (df["ic_pvalue"] <= pvalue_threshold)
        )

        if "abs_icir" in df.columns:
            mask &= df["abs_icir"] >= icir_threshold

        selected = df[mask].copy()

        # Rank by chosen method
        sort_col = {
            "ic": "abs_ic",
            "ric": "abs_ric",
            "icir": "abs_icir",
            "ricir": ("ricir" if "ricir" in df.columns else "abs_ric"),
        }.get(method, "abs_ic")

        if isinstance(sort_col, str) and sort_col in selected.columns:
            selected = selected.sort_values(sort_col, ascending=False)

        if max_features:
            selected = selected.head(max_features)

        features = selected["feature"].tolist()
        logger.info(
            f"Selected {len(features)} features "
            f"(IC > {ic_threshold}, ICIR > {icir_threshold}, p < {pvalue_threshold})"
        )
        return features

    # ------------------------------------------------------------------
    # Convenience: Compute Everything
    # ------------------------------------------------------------------

    def compute_all(self) -> pd.DataFrame:
        """
        Run all IC analyses: IC, rolling IC, ICIR, and group analysis.

        Returns the full per-feature results DataFrame.
        """
        logger.info("Running full IC analysis...")
        self.compute_ic()
        self.compute_rolling_ic()
        self.compute_icir()
        self.compute_group_ic()
        logger.info("Full IC analysis complete!")
        return self.ic_results

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def print_summary(self, top_n: int = 20):
        """Print a formatted summary of IC results."""
        if self.ic_results is None:
            self.compute_all()

        print("\n" + "=" * 80)
        print("FINA4380 — Feature IC Analysis Summary")
        print("=" * 80)

        print(f"\nDataset: {self.n_samples} samples × {self.n_features} features")
        print(f"Rolling window: {self.rolling_window}")

        # --- Top features ---
        print(f"\n{'─' * 80}")
        print(f"TOP {top_n} FEATURES BY ICIR")
        print(f"{'─' * 80}")
        print(f"{'Rank':>4}  {'Feature':<40}  {'IC':>7}  {'RIC':>7}  {'ICIR':>7}  {'Hit%':>6}  {'Sig':>4}")
        print(f"{'─' * 80}")

        for i, row in self.ic_results.head(top_n).iterrows():
            sig = "***" if row.get("significant_1pct", False) else ("**" if row.get("significant_5pct", False) else "")
            icir_val = row.get("icir", np.nan)
            hr_val = row.get("hit_rate", np.nan)
            print(
                f"{i+1:4d}  {row['feature']:<40}  "
                f"{row['ic']:>7.4f}  {row['ric']:>7.4f}  "
                f"{icir_val:>7.3f}  "
                f"{hr_val*100:>5.1f}%  {sig}"
            )

        # --- Bottom features ---
        print(f"\n{'─' * 80}")
        print(f"BOTTOM 5 FEATURES BY ICIR")
        print(f"{'─' * 80}")
        bottom = self.ic_results.tail(5)
        for i, row in bottom.iterrows():
            icir_val = row.get("icir", np.nan)
            print(f"  {row['feature']:<40}  IC={row['ic']:>7.4f}  ICIR={icir_val:>7.3f}")

        # --- Group summary ---
        if self.group_results is not None:
            print(f"\n{'─' * 80}")
            print("IC BY FEATURE GROUP")
            print(f"{'─' * 80}")
            print(f"{'Group':<25}  {'#Feat':>6}  {'Mean IC':>8}  {'Mean ICIR':>10}  {'Hit%':>6}  {'%Sig':>6}")
            print(f"{'─' * 80}")

            for group, row in self.group_results.iterrows():
                print(
                    f"{group:<25}  {int(row['n_features']):>6}  "
                    f"{row['ic_mean']:>8.4f}  {row['icir_mean']:>10.3f}  "
                    f"{row['hit_rate_mean']*100:>5.1f}%  "
                    f"{row['pct_significant']:>5.1f}%"
                )

        # --- Significance summary ---
        total = len(self.ic_results)
        sig_5 = self.ic_results["significant_5pct"].sum()
        sig_1 = self.ic_results.get("significant_1pct", pd.Series([False] * total)).sum()
        print(f"\n{'─' * 80}")
        print(f"SIGNIFICANCE SUMMARY")
        print(f"  Total features:        {total}")
        print(f"  Significant at 5%:     {sig_5} ({sig_5/total*100:.1f}%)")
        print(f"  Significant at 1%:     {sig_1} ({sig_1/total*100:.1f}%)")

        # Feature selection recommendation
        selected = self.select_features()
        print(f"\n  Recommended features:  {len(selected)} (IC>0.02, ICIR>0.3, p<0.05)")
        print("=" * 80)

    def save_report(self, path: str):
        """Save the full IC analysis results to CSV."""
        if self.ic_results is None:
            self.compute_all()

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        self.ic_results.to_csv(path, index=False, float_format="%.6f")
        logger.info(f"IC report saved to {path}")

        # Also save group results
        if self.group_results is not None:
            group_path = path.parent / f"{path.stem}_groups{path.suffix}"
            self.group_results.to_csv(group_path, float_format="%.6f")
            logger.info(f"Group IC report saved to {group_path}")

        # Save rolling IC summary stats
        if self.rolling_ic is not None:
            rolling_path = path.parent / f"{path.stem}_rolling_stats{path.suffix}"
            rolling_stats = self.rolling_ic.describe().T
            rolling_stats.to_csv(rolling_path, float_format="%.6f")
            logger.info(f"Rolling IC stats saved to {rolling_path}")

    # ------------------------------------------------------------------
    # Decay Analysis
    # ------------------------------------------------------------------

    def compute_ic_decay(
        self,
        horizons: Optional[List[int]] = None,
    ) -> pd.DataFrame:
        """
        Compute IC at different forecast horizons to detect decay.

        For each feature, computes IC(feature_t, return_{t+h}) for
        h = 1, 2, 3, 5, 10, ... to see how quickly predictive power
        decays with the forecast horizon.

        Args:
            horizons: List of forward horizons (in periods)

        Returns:
            DataFrame with IC values at each horizon.
        """
        if horizons is None:
            horizons = [1, 2, 3, 5, 10, 20]

        y_base = self.y.values
        decay_results = []

        for col in self.feature_names:
            x = self.X[col].values
            row = {"feature": col}

            for h in horizons:
                # Shift target by additional h periods
                if h == 1:
                    y_h = y_base
                else:
                    y_h = pd.Series(y_base).shift(-h + 1).values

                mask = ~(np.isnan(x) | np.isnan(y_h))
                if mask.sum() < self.min_periods:
                    row[f"ic_h{h}"] = np.nan
                    continue

                ic, _ = stats.pearsonr(x[mask], y_h[mask])
                row[f"ic_h{h}"] = ic

            decay_results.append(row)

        decay_df = pd.DataFrame(decay_results)
        logger.info(f"IC decay computed for horizons: {horizons}")
        return decay_df


# ======================================================================
# Quick-Start Functions
# ======================================================================

def quick_ic_analysis(
    X: pd.DataFrame,
    y: pd.Series,
    save_path: Optional[str] = None,
    print_summary: bool = True,
) -> pd.DataFrame:
    """
    One-liner IC analysis.

    Usage:
        from models.ic_analysis import quick_ic_analysis

        # After feature engineering
        results = quick_ic_analysis(X, y, save_path="results/ic_report.csv")
    """
    analyzer = ICAnalyzer(X, y)
    results = analyzer.compute_all()

    if print_summary:
        analyzer.print_summary()

    if save_path:
        analyzer.save_report(save_path)

    return results


def ic_feature_selection(
    X: pd.DataFrame,
    y: pd.Series,
    ic_threshold: float = 0.02,
    icir_threshold: float = 0.3,
    max_features: Optional[int] = None,
) -> List[str]:
    """
    One-liner feature selection via IC analysis.

    Usage:
        from models.ic_analysis import ic_feature_selection

        selected_cols = ic_feature_selection(X, y, max_features=50)
        X_selected = X[selected_cols]
    """
    analyzer = ICAnalyzer(X, y)
    analyzer.compute_all()
    return analyzer.select_features(
        ic_threshold=ic_threshold,
        icir_threshold=icir_threshold,
        max_features=max_features,
    )


# ======================================================================
# Main — Demo
# ======================================================================

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    print("=" * 60)
    print("FINA4380 — Feature IC Analysis (Demo)")
    print("=" * 60)

    # --- Synthetic data for testing ---
    np.random.seed(42)
    N = 500

    # Create features with varying levels of predictive power
    feature_data = {
        # Strong signal
        "momentum_5": np.random.randn(N) * 0.1,
        "momentum_10": np.random.randn(N) * 0.1,
        "realized_vol_20": np.random.randn(N) * 0.1,
        "rsi_14": np.random.randn(N) * 0.1,
        "macd": np.random.randn(N) * 0.1,
        "bb_position": np.random.randn(N) * 0.1,
        # Moderate signal
        "orderbook__imbalance_ratio": np.random.randn(N) * 0.1,
        "derivatives__funding_rate": np.random.randn(N) * 0.1,
        "sentiment__fear_greed_index": np.random.randn(N) * 0.1,
        "macro__btc_dominance": np.random.randn(N) * 0.1,
        # Weak / no signal
        "noise_feature_1": np.random.randn(N) * 0.1,
        "noise_feature_2": np.random.randn(N) * 0.1,
        "noise_feature_3": np.random.randn(N) * 0.1,
    }

    X = pd.DataFrame(feature_data)

    # Target with varying signal from different features
    y = pd.Series(
        0.05 * X["momentum_5"]
        + 0.03 * X["rsi_14"]
        + 0.02 * X["orderbook__imbalance_ratio"]
        + 0.01 * X["sentiment__fear_greed_index"]
        + 0.005 * np.random.randn(N),  # noise
        name="fwd_return",
    )

    # Run analysis
    results = quick_ic_analysis(X, y, save_path=None)

    # Feature selection
    selected = ic_feature_selection(X, y, ic_threshold=0.01, icir_threshold=0.1)
    print(f"\nSelected features ({len(selected)}): {selected}")

    print("\nDone!")
