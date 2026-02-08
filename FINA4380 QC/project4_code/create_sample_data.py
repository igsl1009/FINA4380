"""
Create synthetic sample data for backtesting the pairs trading system.

This is useful for development/testing without relying on live API calls.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os

def create_synthetic_pairs():
    """Create synthetic cointegrated price pairs."""

    # Create date range (5 years of daily data)
    end_date = datetime(2026, 2, 7)
    start_date = end_date - timedelta(days=5*365)
    dates = pd.date_range(start=start_date, end=end_date, freq='D')

    np.random.seed(42)

    data_dir = "data"
    os.makedirs(data_dir, exist_ok=True)

    # Create multiple cointegrated pairs
    pairs = [
        ("PAIR1_A", "PAIR1_B", 1.5),  # PAIR1_B = 1.5 * PAIR1_A + noise
        ("PAIR2_A", "PAIR2_B", 0.8),  # PAIR2_B = 0.8 * PAIR2_A + noise
        ("PAIR3_A", "PAIR3_B", 2.0),  # PAIR3_B = 2.0 * PAIR3_A + noise
        ("PAIR4_A", "PAIR4_B", 1.2),  # PAIR4_B = 1.2 * PAIR4_A + noise
        ("PAIR5_A", "PAIR5_B", 0.9),  # PAIR5_B = 0.9 * PAIR5_A + noise
    ]

    # Generate base price series (GBM-like random walk)
    base_prices = {}
    for sym in ["PAIR1_A", "PAIR2_A", "PAIR3_A", "PAIR4_A", "PAIR5_A"]:
        # Geometric Brownian Motion
        returns = np.random.normal(0.0001, 0.02, len(dates))
        prices = 100 * np.exp(np.cumsum(returns))
        base_prices[sym] = prices

    # Create cointegrated pairs
    for sym_a, sym_b, beta in pairs:
        prices_a = base_prices[sym_a]

        # Create cointegrated series: sym_b = beta * sym_a + mean_reverting_noise
        noise = np.random.normal(0, 2, len(dates))
        mean_reversion = 5 * np.sin(np.arange(len(dates)) * 2 * np.pi / 252)  # Annual cycle
        prices_b = beta * prices_a + 10 + noise + mean_reversion

        # Create OHLCV data
        high = np.maximum(prices_a, prices_a * (1 + np.abs(np.random.normal(0, 0.01, len(dates)))))
        low = np.minimum(prices_a, prices_a * (1 - np.abs(np.random.normal(0, 0.01, len(dates)))))
        close = prices_a
        open_ = np.roll(close, 1)
        open_[0] = close[0]
        volume = np.random.uniform(1e6, 1e7, len(dates))

        df_a = pd.DataFrame({
            'open': open_,
            'high': high,
            'low': low,
            'close': close,
            'adj close': close,
            'volume': volume
        }, index=dates)

        # Create OHLCV for pair B
        high_b = np.maximum(prices_b, prices_b * (1 + np.abs(np.random.normal(0, 0.01, len(dates)))))
        low_b = np.minimum(prices_b, prices_b * (1 - np.abs(np.random.normal(0, 0.01, len(dates)))))
        close_b = prices_b
        open_b = np.roll(close_b, 1)
        open_b[0] = close_b[0]
        volume_b = np.random.uniform(0.5e6, 0.8e7, len(dates))

        df_b = pd.DataFrame({
            'open': open_b,
            'high': high_b,
            'low': low_b,
            'close': close_b,
            'adj close': close_b,
            'volume': volume_b
        }, index=dates)

        # Save to CSV
        df_a.to_csv(os.path.join(data_dir, f"stock_{sym_a}.csv"))
        df_b.to_csv(os.path.join(data_dir, f"stock_{sym_b}.csv"))

        print(f"✓ Created {sym_a} and {sym_b}")

    # Create some uncorrelated pairs for noise
    uncorrelated = ["UNCORR1", "UNCORR2", "UNCORR3"]
    for sym in uncorrelated:
        returns = np.random.normal(0.0001, 0.02, len(dates))
        prices = 100 * np.exp(np.cumsum(returns))

        high = np.maximum(prices, prices * (1 + np.abs(np.random.normal(0, 0.01, len(dates)))))
        low = np.minimum(prices, prices * (1 - np.abs(np.random.normal(0, 0.01, len(dates)))))
        close = prices
        open_ = np.roll(close, 1)
        open_[0] = close[0]
        volume = np.random.uniform(1e6, 1e7, len(dates))

        df = pd.DataFrame({
            'open': open_,
            'high': high,
            'low': low,
            'close': close,
            'adj close': close,
            'volume': volume
        }, index=dates)

        df.to_csv(os.path.join(data_dir, f"stock_{sym}.csv"))
        print(f"✓ Created {sym}")

    print("\nSample data created successfully!")
    print(f"Location: {data_dir}/")
    print(f"Total files: {len(os.listdir(data_dir))}")


if __name__ == "__main__":
    create_synthetic_pairs()
