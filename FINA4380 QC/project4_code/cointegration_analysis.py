"""
Cointegration analysis module for identifying pairs trading opportunities.

Implements multiple cointegration tests and ranks pairs by strength.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import argrelextrema
from statsmodels.tsa.stattools import adfuller, coint, kpss

logger = logging.getLogger(__name__)


class CointegrationAnalyzer:
    """Analyzes cointegration relationships among financial time series."""

    def __init__(self, min_obs: int = 50):
        """
        Initialize analyzer.

        Args:
            min_obs: Minimum observations required for tests
        """
        self.min_obs = min_obs

    def adf_test(self, series: np.ndarray, maxlag: int = None) -> Dict:
        """
        Augmented Dickey-Fuller test.

        H0: Series has a unit root (non-stationary)
        H1: Series is stationary

        Args:
            series: Time series data
            maxlag: Maximum lags to use

        Returns:
            Dictionary with test results
        """
        try:
            result = adfuller(series, maxlag=maxlag, autolag="AIC")
            return {
                "statistic": result[0],
                "pvalue": result[1],
                "n_lags": result[2],
                "n_obs": result[3],
                "critical_values": result[4],
                "ic_best": result[5],
                "is_stationary": result[1] < 0.05,
            }
        except Exception as e:
            logger.warning(f"ADF test failed: {str(e)}")
            return {"statistic": np.nan, "pvalue": 1.0, "is_stationary": False}

    def kpss_test(self, series: np.ndarray) -> Dict:
        """
        KPSS test (alternative to ADF).

        H0: Series is stationary
        H1: Series has a unit root

        Args:
            series: Time series data

        Returns:
            Dictionary with test results
        """
        try:
            result = kpss(series, regression="c", nlags="auto")
            return {
                "statistic": result[0],
                "pvalue": result[1],
                "n_lags": result[2],
                "critical_values": result[3],
                "is_stationary": result[1] > 0.05,
            }
        except Exception as e:
            logger.warning(f"KPSS test failed: {str(e)}")
            return {"statistic": np.nan, "pvalue": 1.0, "is_stationary": False}

    def phillips_perron_test(self, series: np.ndarray) -> Dict:
        """
        Phillips-Perron test for unit roots.

        Args:
            series: Time series data

        Returns:
            Dictionary with test results
        """
        try:
            from statsmodels.tsa.stattools import phillips_perron

            result = phillips_perron(series, regression="c")
            return {
                "statistic": result[0],
                "pvalue": result[1],
                "n_lags": result[2] if len(result) > 2 else np.nan,
                "is_stationary": result[1] < 0.05,
            }
        except Exception as e:
            logger.warning(f"Phillips-Perron test failed: {str(e)}")
            return {"statistic": np.nan, "pvalue": 1.0, "is_stationary": False}

    def engle_granger_test(
        self,
        y: np.ndarray,
        x: np.ndarray,
    ) -> Dict:
        """
        Engle-Granger two-step cointegration test.

        Tests if residuals from OLS regression are stationary.

        Args:
            y: First series
            x: Second series

        Returns:
            Dictionary with test results
        """
        try:
            # Step 1: OLS regression
            X = np.column_stack([np.ones(len(x)), x])
            coef = np.linalg.lstsq(X, y, rcond=None)[0]

            # Step 2: Test residuals for stationarity
            residuals = y - (coef[0] + coef[1] * x)

            # Apply ADF test to residuals
            adf_result = self.adf_test(residuals)

            return {
                "coefficient": coef[1],
                "intercept": coef[0],
                "residual_adf_statistic": adf_result["statistic"],
                "residual_adf_pvalue": adf_result["pvalue"],
                "is_cointegrated": adf_result["pvalue"] < 0.05,
                "residuals": residuals,
            }
        except Exception as e:
            logger.warning(f"Engle-Granger test failed: {str(e)}")
            return {"is_cointegrated": False, "residual_adf_pvalue": 1.0}

    def johansen_test(self, data: pd.DataFrame) -> Dict:
        """
        Johansen cointegration test (simplified version).

        For pairs, uses canonical correlation.

        Args:
            data: DataFrame with 2 or more series

        Returns:
            Dictionary with test results
        """
        try:
            from statsmodels.tsa.vector_ar.vecm import coint_johansen

            if data.shape[1] < 2:
                return {"is_cointegrated": False, "trace_statistic": np.nan}

            # Johansen test
            result = coint_johansen(data, det_order=0, k_ar_diff=1)

            # Check if at least one cointegrating relationship exists
            trace_stat = result.lr1[0]  # First eigenvalue
            crit_value = result.cvt[0, 1]  # 5% critical value

            is_coint = trace_stat > crit_value

            return {
                "trace_statistic": trace_stat,
                "critical_value_5pct": crit_value,
                "is_cointegrated": is_coint,
                "eigenvalues": result.eig[0][:2],
            }
        except Exception as e:
            logger.warning(f"Johansen test failed: {str(e)}")
            return {"is_cointegrated": False, "trace_statistic": np.nan}

    def half_life_of_mean_reversion(
        self,
        spread: np.ndarray,
        min_obs: int = 10,
    ) -> float:
        """
        Calculate half-life of mean reversion.

        Uses exponential decay model: spread_t = mean + (spread_{t-1} - mean) * exp(-lambda * dt)

        Args:
            spread: Spread time series
            min_obs: Minimum observations required

        Returns:
            Half-life in periods (or np.nan if calculation fails)
        """
        if len(spread) < min_obs:
            return np.nan

        try:
            # Remove NaN values
            spread_clean = spread[~np.isnan(spread)]
            if len(spread_clean) < min_obs:
                return np.nan

            # Demean
            spread_mean = spread_clean - np.mean(spread_clean)

            # Regression: delta_spread = -lambda * spread_{t-1}
            delta_spread = np.diff(spread_mean)
            spread_lag = spread_mean[:-1]

            # OLS: delta_spread = alpha + beta * spread_lag
            X = np.column_stack([np.ones(len(spread_lag)), spread_lag])
            try:
                coef = np.linalg.lstsq(X, delta_spread, rcond=None)[0]
                beta = coef[1]

                if beta >= 0 or beta < -1:
                    return np.nan

                # lambda = -beta, half_life = ln(2) / lambda
                half_life = np.log(2) / (-beta)
                return half_life

            except np.linalg.LinAlgError:
                return np.nan

        except Exception as e:
            logger.warning(f"Half-life calculation failed: {str(e)}")
            return np.nan

    def hurst_exponent(
        self,
        series: np.ndarray,
        max_lag: int = None,
    ) -> float:
        """
        Calculate Hurst exponent.

        H < 0.5: Mean-reverting (good for pairs trading)
        H = 0.5: Random walk
        H > 0.5: Trending

        Args:
            series: Time series data
            max_lag: Maximum lag to test

        Returns:
            Hurst exponent
        """
        if len(series) < 10:
            return np.nan

        try:
            series = np.asarray(series)
            series = series[~np.isnan(series)]

            if len(series) < 10:
                return np.nan

            if max_lag is None:
                max_lag = len(series) // 2

            lags = np.arange(2, min(max_lag, len(series) // 2))
            tau = []

            for lag in lags:
                # Rescaled range
                mean_diff = np.mean(np.diff(series[: lag * (len(series) // lag)]))
                Y = np.cumsum(series[: lag * (len(series) // lag)] - mean_diff)

                # Split into chunks
                n_chunks = len(series) // lag
                chunks = [Y[i * lag : (i + 1) * lag] for i in range(n_chunks)]

                R = 0
                S = 0
                for chunk in chunks:
                    if len(chunk) > 0:
                        chunk_mean = np.mean(chunk)
                        Y_chunk = np.cumsum(chunk - chunk_mean)
                        R += np.max(Y_chunk) - np.min(Y_chunk)
                        S += np.std(chunk, ddof=1)

                tau.append((R / len(chunks)) / (S / len(chunks) + 1e-10))

            # Linear regression on log-log plot
            lags_log = np.log(lags)
            tau_log = np.log(tau)

            coef = np.polyfit(lags_log, tau_log, 1)
            hurst = coef[0]

            return max(0.0, min(1.0, hurst))

        except Exception as e:
            logger.warning(f"Hurst exponent calculation failed: {str(e)}")
            return np.nan

    def test_pair(
        self,
        y: pd.Series,
        x: pd.Series,
        verbose: bool = False,
    ) -> Dict:
        """
        Comprehensive test of cointegration for a pair.

        Args:
            y: First series
            x: Second series
            verbose: Print detailed results

        Returns:
            Dictionary with all test results
        """
        # Remove NaN values
        valid_idx = ~(y.isna() | x.isna())
        y_clean = y[valid_idx].values
        x_clean = x[valid_idx].values

        if len(y_clean) < self.min_obs:
            return {"n_obs": len(y_clean), "is_cointegrated": False}

        # Engle-Granger test
        eg_result = self.engle_granger_test(y_clean, x_clean)
        residuals = eg_result.get("residuals", np.array([]))

        # Calculate metrics
        half_life = self.half_life_of_mean_reversion(residuals) if len(residuals) > 0 else np.nan
        hurst = self.hurst_exponent(residuals) if len(residuals) > 0 else np.nan

        result = {
            "n_obs": len(y_clean),
            "eg_coefficient": eg_result.get("coefficient", np.nan),
            "eg_intercept": eg_result.get("intercept", np.nan),
            "eg_pvalue": eg_result.get("residual_adf_pvalue", 1.0),
            "eg_is_cointegrated": eg_result.get("is_cointegrated", False),
            "half_life": half_life,
            "hurst_exponent": hurst,
            "residual_mean": np.mean(residuals) if len(residuals) > 0 else np.nan,
            "residual_std": np.std(residuals) if len(residuals) > 0 else np.nan,
        }

        if verbose:
            logger.info(f"Pair results: {result}")

        return result

    def scan_pairs(
        self,
        data: Dict[str, pd.Series],
        min_obs: int = 252,
    ) -> pd.DataFrame:
        """
        Scan all possible pairs for cointegration.

        Args:
            data: Dictionary mapping symbols to price series
            min_obs: Minimum observations in pair

        Returns:
            DataFrame with ranking of pairs
        """
        symbols = list(data.keys())
        n_symbols = len(symbols)

        logger.info(f"Scanning {n_symbols * (n_symbols - 1) // 2} possible pairs...")

        results = []

        for i in range(n_symbols):
            for j in range(i + 1, n_symbols):
                sym1, sym2 = symbols[i], symbols[j]

                # Get overlapping data
                valid_idx = ~(data[sym1].isna() | data[sym2].isna())
                if valid_idx.sum() < min_obs:
                    continue

                y = data[sym1][valid_idx]
                x = data[sym2][valid_idx]

                # Test cointegration
                pair_result = self.test_pair(y, x)
                pair_result["symbol1"] = sym1
                pair_result["symbol2"] = sym2

                results.append(pair_result)

        # Create DataFrame and sort by p-value
        df_results = pd.DataFrame(results)

        if len(df_results) == 0:
            logger.warning("No valid pairs found!")
            return pd.DataFrame()

        df_results = df_results.sort_values("eg_pvalue").reset_index(drop=True)

        # Add ranking
        df_results["rank"] = np.arange(1, len(df_results) + 1)

        logger.info(f"Found {len(df_results)} valid pairs")
        logger.info(f"Top 10 pairs:")
        print(df_results[["rank", "symbol1", "symbol2", "eg_pvalue", "half_life", "hurst_exponent"]].head(10))

        return df_results

    def plot_cointegration_heatmap(
        self,
        data: Dict[str, pd.Series],
        max_symbols: int = 30,
        save_path: Optional[str] = None,
    ) -> None:
        """
        Create heatmap of cointegration p-values.

        Args:
            data: Dictionary mapping symbols to price series
            max_symbols: Maximum symbols to include
            save_path: Path to save figure
        """
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns

            symbols = list(data.keys())[:max_symbols]
            n_symbols = len(symbols)

            # Initialize p-value matrix
            pvalue_matrix = np.ones((n_symbols, n_symbols))

            logger.info(f"Creating cointegration heatmap for {n_symbols} symbols...")

            for i in range(n_symbols):
                for j in range(i, n_symbols):
                    if i == j:
                        pvalue_matrix[i, j] = 0
                    else:
                        valid_idx = ~(data[symbols[i]].isna() | data[symbols[j]].isna())
                        if valid_idx.sum() > self.min_obs:
                            y = data[symbols[i]][valid_idx].values
                            x = data[symbols[j]][valid_idx].values
                            result = self.engle_granger_test(y, x)
                            pvalue = result.get("residual_adf_pvalue", 1.0)
                            pvalue_matrix[i, j] = pvalue
                            pvalue_matrix[j, i] = pvalue

            # Plot
            fig, ax = plt.subplots(figsize=(14, 12))
            sns.heatmap(
                pvalue_matrix,
                xticklabels=symbols,
                yticklabels=symbols,
                cmap="RdYlGn_r",
                center=0.05,
                cbar_kws={"label": "Engle-Granger p-value"},
                ax=ax,
            )
            ax.set_title("Cointegration P-values (Lower = Stronger Cointegration)")
            plt.tight_layout()

            if save_path:
                plt.savefig(save_path, dpi=150, bbox_inches="tight")
                logger.info(f"Saved heatmap to {save_path}")

            plt.show()

        except ImportError:
            logger.warning("matplotlib/seaborn not available for plotting")


def main() -> None:
    """Example usage."""
    # This would be called from main.py
    pass


if __name__ == "__main__":
    main()
