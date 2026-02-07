"""
Principal Component Analysis (PCA) for Financial Data
FINA4380

Implements PCA from scratch using eigendecomposition of the covariance matrix,
with utilities for applying it to stock return data.
"""

import numpy as np
import pandas as pd


class PCA:
    """Principal Component Analysis via eigendecomposition of the covariance matrix.

    Parameters
    ----------
    n_components : int or None
        Number of principal components to retain. If None, all components are kept.
    """

    def __init__(self, n_components=None):
        self.n_components = n_components
        self.components_ = None       # eigenvectors (loadings), shape (n_components, n_features)
        self.eigenvalues_ = None       # eigenvalues
        self.explained_variance_ = None
        self.explained_variance_ratio_ = None
        self.mean_ = None
        self.std_ = None

    def fit(self, X):
        """Fit PCA on data matrix X.

        Parameters
        ----------
        X : np.ndarray or pd.DataFrame of shape (n_samples, n_features)
            Each row is an observation (e.g. a date), each column is a variable
            (e.g. a stock's return).

        Returns
        -------
        self
        """
        if isinstance(X, pd.DataFrame):
            X = X.values

        n_samples, n_features = X.shape

        # Center and standardize (correlation-based PCA, standard in finance)
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0, ddof=1)
        Z = (X - self.mean_) / self.std_

        # Covariance matrix (equals the correlation matrix since data is standardized)
        cov_matrix = np.cov(Z, rowvar=False)

        # Eigendecomposition
        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

        # Sort by descending eigenvalue
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

        # Determine number of components
        k = self.n_components if self.n_components is not None else n_features

        self.eigenvalues_ = eigenvalues[:k]
        self.components_ = eigenvectors[:, :k].T  # shape (k, n_features)
        self.explained_variance_ = eigenvalues[:k]
        self.explained_variance_ratio_ = eigenvalues[:k] / eigenvalues.sum()

        return self

    def transform(self, X):
        """Project data onto the principal components.

        Parameters
        ----------
        X : np.ndarray or pd.DataFrame of shape (n_samples, n_features)

        Returns
        -------
        scores : np.ndarray of shape (n_samples, n_components)
            The principal component scores (factor values).
        """
        if isinstance(X, pd.DataFrame):
            X = X.values
        Z = (X - self.mean_) / self.std_
        return Z @ self.components_.T

    def fit_transform(self, X):
        """Fit and transform in one step."""
        self.fit(X)
        return self.transform(X)

    def inverse_transform(self, scores):
        """Reconstruct data from principal component scores.

        Parameters
        ----------
        scores : np.ndarray of shape (n_samples, n_components)

        Returns
        -------
        X_reconstructed : np.ndarray of shape (n_samples, n_features)
        """
        Z_approx = scores @ self.components_
        return Z_approx * self.std_ + self.mean_

    def summary(self):
        """Print a variance-explained summary table."""
        cumulative = np.cumsum(self.explained_variance_ratio_)
        rows = []
        for i in range(len(self.eigenvalues_)):
            rows.append({
                "Component": i + 1,
                "Eigenvalue": self.eigenvalues_[i],
                "Variance Explained (%)": self.explained_variance_ratio_[i] * 100,
                "Cumulative (%)": cumulative[i] * 100,
            })
        df = pd.DataFrame(rows).set_index("Component")
        print(df.to_string(float_format="%.4f"))
        return df


def fetch_returns(tickers, start="2020-01-01", end="2024-12-31"):
    """Download adjusted close prices and compute daily log returns.

    Parameters
    ----------
    tickers : list of str
        Stock ticker symbols.
    start, end : str
        Date range in YYYY-MM-DD format.

    Returns
    -------
    returns : pd.DataFrame
        Daily log returns with dates as index and tickers as columns.
    """
    import yfinance as yf

    prices = yf.download(tickers, start=start, end=end, auto_adjust=True)["Close"]
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(tickers[0])
    prices = prices[tickers]  # ensure consistent column order
    log_returns = np.log(prices / prices.shift(1)).dropna()
    return log_returns
