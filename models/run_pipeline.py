"""
FINA4380 — End-to-End Pipeline: Binance API → Feature Engineering → LSTM Model.

This script ties everything together:
    1. Fetches BTC/USDT data from Binance
    2. Engineers features using FeatureEngineer
    3. Trains the Multi-Stage LSTM model
    4. Generates predictions and evaluation metrics
    5. Saves model checkpoint and results

Usage:
    # Set API keys first
    export BINANCE_API_KEY='your_key'
    export BINANCE_API_SECRET='your_secret'

    # Run the pipeline
    python -m models.run_pipeline

    # Or with custom settings
    python -m models.run_pipeline --symbol BTCUSDT --interval 1h --lookback 60 --epochs 50
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from models.binance_connector import BinanceConnector, quick_fetch
from models.data_loader import CryptoDataLoader
from models.feature_engineer import FeatureEngineer
from models.lstm_model import (
    ModelConfig,
    CryptoMultiStageModel,
    MultiStageTrainer,
    CryptoSequenceDataset,
    build_dataloaders,
    compute_metrics,
)

logger = logging.getLogger(__name__)


def setup_logging(verbose: bool = True):
    level = logging.INFO if verbose else logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(name)s] %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def step1_fetch_data(
    symbol: str = "BTCUSDT",
    interval: str = "1h",
    lookback_days: int = 30,
    db_path: str = "crypto_data/crypto_data.db",
) -> pd.DataFrame:
    """
    Step 1: Fetch data from Binance API and store to SQLite.

    Returns the raw merged DataFrame.
    """
    logger.info("=" * 60)
    logger.info("STEP 1: Fetching data from Binance API")
    logger.info("=" * 60)

    connector = BinanceConnector(db_path=db_path)
    connector.collect_all(symbol, interval, lookback_days)

    # Load the collected data
    loader = CryptoDataLoader(db_path)
    raw_df = loader.load_all(symbol=symbol)

    logger.info(f"Raw data loaded: {raw_df.shape}")
    return raw_df


def step2_engineer_features(
    raw_df: pd.DataFrame,
    target_horizon: int = 1,
) -> tuple:
    """
    Step 2: Transform raw data into ML-ready features.

    Returns (X, y, feature_engineer) tuple.
    """
    logger.info("=" * 60)
    logger.info("STEP 2: Feature Engineering")
    logger.info("=" * 60)

    fe = FeatureEngineer(
        target_horizon=target_horizon,
        lookback_windows=[5, 10, 20, 50],
        scaler_type="robust",
    )

    X, y = fe.fit_transform(raw_df, normalize=True)

    logger.info(f"Features: {X.shape} | Target: {y.shape}")
    logger.info(f"Feature columns: {len(X.columns)}")
    logger.info(f"Target stats: mean={y.mean():.6f}, std={y.std():.6f}")

    return X, y, fe


def step3_train_model(
    X: pd.DataFrame,
    y: pd.Series,
    cfg: ModelConfig,
) -> tuple:
    """
    Step 3: Train the Multi-Stage LSTM model.

    Returns (model, trainer, predictions, test_targets) tuple.
    """
    logger.info("=" * 60)
    logger.info("STEP 3: Training Multi-Stage LSTM Model")
    logger.info("=" * 60)

    # Combine features + target for the dataset builder
    full_df = X.copy()
    full_df["fwd_return"] = y

    # Build data loaders (chronological 60/20/20 split)
    train_loader, val_loader, test_loader = build_dataloaders(full_df, cfg)

    # Create model
    model = CryptoMultiStageModel(cfg)
    logger.info(f"Model parameters: {model.count_parameters():,}")

    # Train
    trainer = MultiStageTrainer(model, cfg)
    history = trainer.train(train_loader, val_loader, verbose=True)

    # Predict on test set
    predictions = trainer.predict(test_loader)

    # Extract test targets for evaluation
    test_targets = {
        "return_target": [],
        "direction_label": [],
    }
    for batch in test_loader:
        if "return_target" in batch:
            test_targets["return_target"].append(batch["return_target"].numpy())
        if "direction_label" in batch:
            test_targets["direction_label"].append(batch["direction_label"].numpy())

    test_targets = {k: np.concatenate(v) for k, v in test_targets.items()}

    return model, trainer, predictions, test_targets


def step4_evaluate(
    predictions: dict,
    test_targets: dict,
) -> dict:
    """
    Step 4: Evaluate model performance.

    Returns metrics dictionary.
    """
    logger.info("=" * 60)
    logger.info("STEP 4: Evaluation")
    logger.info("=" * 60)

    pred_direction = predictions["direction_probs"].argmax(axis=1)

    # Trim to matching length
    min_len = min(
        len(predictions["return_mag"]),
        len(test_targets["return_target"]),
    )

    metrics = compute_metrics(
        pred_returns=predictions["return_mag"][:min_len],
        true_returns=test_targets["return_target"][:min_len],
        pred_direction=pred_direction[:min_len],
        true_direction=test_targets["direction_label"][:min_len],
    )

    logger.info("Test Set Metrics:")
    for k, v in metrics.items():
        logger.info(f"  {k:25s}: {v:.4f}")

    # Additional analysis
    confidence = predictions["confidence"][:min_len]
    high_conf_mask = confidence > 0.6
    if high_conf_mask.sum() > 0:
        hc_acc = np.mean(
            pred_direction[:min_len][high_conf_mask]
            == test_targets["direction_label"][:min_len][high_conf_mask]
        )
        logger.info(f"  {'high_conf_accuracy':25s}: {hc_acc:.4f} "
                     f"({high_conf_mask.sum()} samples)")

    return metrics


def step5_save_results(
    trainer: MultiStageTrainer,
    metrics: dict,
    predictions: dict,
    output_dir: str = "results",
):
    """
    Step 5: Save model checkpoint and results.
    """
    logger.info("=" * 60)
    logger.info("STEP 5: Saving Results")
    logger.info("=" * 60)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Save model checkpoint
    ckpt_path = output_path / f"model_{timestamp}.pt"
    trainer.save(str(ckpt_path))

    # Save metrics
    metrics_df = pd.DataFrame([metrics])
    metrics_path = output_path / f"metrics_{timestamp}.csv"
    metrics_df.to_csv(metrics_path, index=False)

    # Save predictions
    pred_df = pd.DataFrame({
        "return_pred": predictions["return_mag"],
        "volatility_pred": predictions["volatility"],
        "confidence": predictions["confidence"],
        "direction_up_prob": predictions["direction_probs"][:, 2],
        "direction_flat_prob": predictions["direction_probs"][:, 1],
        "direction_down_prob": predictions["direction_probs"][:, 0],
    })
    pred_path = output_path / f"predictions_{timestamp}.csv"
    pred_df.to_csv(pred_path, index=False)

    # Save training history
    if trainer.training_history:
        hist_df = pd.DataFrame(trainer.training_history)
        hist_path = output_path / f"training_history_{timestamp}.csv"
        hist_df.to_csv(hist_path, index=False)

    logger.info(f"Results saved to {output_path}/")
    logger.info(f"  Model checkpoint: {ckpt_path.name}")
    logger.info(f"  Metrics:          {metrics_path.name}")
    logger.info(f"  Predictions:      {pred_path.name}")


# ======================================================================
# Main Entry Point
# ======================================================================

def main():
    parser = argparse.ArgumentParser(
        description="FINA4380 — Binance → LSTM Pipeline"
    )
    parser.add_argument("--symbol", default="BTCUSDT", help="Trading pair")
    parser.add_argument("--interval", default="1h", help="Candle interval")
    parser.add_argument("--lookback", type=int, default=30, help="Days of history")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--seq_length", type=int, default=12, help="Sequence length")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience")
    parser.add_argument("--db_path", default="crypto_data/crypto_data.db", help="DB path")
    parser.add_argument("--output_dir", default="results", help="Output directory")
    parser.add_argument("--skip_fetch", action="store_true", help="Skip Binance fetch, use existing DB")
    parser.add_argument("--verbose", action="store_true", default=True)

    args = parser.parse_args()
    setup_logging(args.verbose)

    logger.info("=" * 60)
    logger.info("FINA4380 — Multi-Stage Crypto Deep Learning Pipeline")
    logger.info(f"Symbol: {args.symbol} | Interval: {args.interval}")
    logger.info(f"Lookback: {args.lookback}d | Epochs: {args.epochs}")
    logger.info("=" * 60)

    # --- Step 1: Fetch Data ---
    if not args.skip_fetch:
        raw_df = step1_fetch_data(
            args.symbol, args.interval, args.lookback, args.db_path
        )
    else:
        logger.info("Skipping Binance fetch, loading from existing DB...")
        loader = CryptoDataLoader(args.db_path)
        raw_df = loader.load_all(symbol=args.symbol)

    if raw_df.empty:
        logger.error("No data available. Check your API keys and connection.")
        sys.exit(1)

    # --- Step 2: Feature Engineering ---
    X, y, fe = step2_engineer_features(raw_df)

    # --- Step 3: Configure and Train ---
    cfg = ModelConfig(
        seq_length=args.seq_length,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        patience=args.patience,
    )

    model, trainer, predictions, test_targets = step3_train_model(X, y, cfg)

    # --- Step 4: Evaluate ---
    metrics = step4_evaluate(predictions, test_targets)

    # --- Step 5: Save ---
    step5_save_results(trainer, metrics, predictions, args.output_dir)

    logger.info("\nPipeline complete!")


if __name__ == "__main__":
    main()
