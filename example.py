"""
Example: PCA on stock returns
FINA4380

Demonstrates how to use the PCA class to extract principal components
from a universe of stock returns and visualize the results.

Usage:
    python example.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pca import PCA, fetch_returns


def main():
    # --- 1. Get data ---
    tickers = ["AAPL", "MSFT", "GOOG", "AMZN", "META",
               "JPM", "BAC", "GS", "XOM", "CVX"]
    print(f"Downloading daily returns for {len(tickers)} stocks...")
    returns = fetch_returns(tickers, start="2020-01-01", end="2024-12-31")
    print(f"Data shape: {returns.shape[0]} days x {returns.shape[1]} stocks\n")

    # --- 2. Fit PCA (keep all components) ---
    model = PCA()
    scores = model.fit_transform(returns)

    print("=== Variance Explained ===")
    model.summary()
    print()

    # --- 3. Scree plot ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    axes[0].bar(range(1, len(model.eigenvalues_) + 1), model.eigenvalues_, color="steelblue")
    axes[0].set_xlabel("Principal Component")
    axes[0].set_ylabel("Eigenvalue")
    axes[0].set_title("Scree Plot")
    axes[0].set_xticks(range(1, len(model.eigenvalues_) + 1))

    # --- 4. Cumulative variance explained ---
    cumulative = np.cumsum(model.explained_variance_ratio_) * 100
    axes[1].plot(range(1, len(cumulative) + 1), cumulative, "o-", color="steelblue")
    axes[1].axhline(y=80, linestyle="--", color="gray", label="80% threshold")
    axes[1].set_xlabel("Number of Components")
    axes[1].set_ylabel("Cumulative Variance Explained (%)")
    axes[1].set_title("Cumulative Variance Explained")
    axes[1].set_xticks(range(1, len(cumulative) + 1))
    axes[1].legend()

    # --- 5. Loadings heatmap for first 3 PCs ---
    n_show = min(3, len(model.eigenvalues_))
    loadings = pd.DataFrame(
        model.components_[:n_show].T,
        index=tickers,
        columns=[f"PC{i+1}" for i in range(n_show)],
    )
    print("=== Loadings (first 3 PCs) ===")
    print(loadings.round(3).to_string())
    print()

    im = axes[2].imshow(loadings.values, aspect="auto", cmap="RdBu_r", vmin=-0.6, vmax=0.6)
    axes[2].set_xticks(range(n_show))
    axes[2].set_xticklabels(loadings.columns)
    axes[2].set_yticks(range(len(tickers)))
    axes[2].set_yticklabels(tickers)
    axes[2].set_title("Factor Loadings Heatmap")
    fig.colorbar(im, ax=axes[2], shrink=0.8)

    plt.tight_layout()
    plt.savefig("pca_results.png", dpi=150)
    print("Saved plot to pca_results.png")
    plt.show()

    # --- 6. Interpretation ---
    print("\n=== Interpretation ===")
    print(f"PC1 explains {model.explained_variance_ratio_[0]*100:.1f}% of variance.")
    pc1_loadings = loadings["PC1"]
    if pc1_loadings.std() < 0.15:
        print("PC1 loads roughly equally on all stocks -> market factor.")
    else:
        top = pc1_loadings.abs().nlargest(3).index.tolist()
        print(f"PC1 is most heavily loaded on: {', '.join(top)}")

    if n_show >= 2:
        print(f"PC2 explains {model.explained_variance_ratio_[1]*100:.1f}% of variance.")
        pc2 = loadings["PC2"]
        pos = pc2[pc2 > 0.1].index.tolist()
        neg = pc2[pc2 < -0.1].index.tolist()
        if pos and neg:
            print(f"  PC2 contrasts {', '.join(pos)} vs {', '.join(neg)} -> possible sector factor.")


if __name__ == "__main__":
    main()
