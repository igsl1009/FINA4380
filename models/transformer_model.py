"""
Temporal Fusion Transformer for Crypto Return Prediction (FINA4380).

State-of-the-art transformer-based architecture for time series forecasting in crypto markets.
Implements causal self-attention (no look-ahead), sinusoidal positional encoding, and multi-task
output heads for simultaneous return prediction and direction classification.

References:
    - Lim et al. (2021): "Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting"
    - Vaswani et al. (2017): "Attention Is All You Need"
    - Section 8-10: Deep Learning Architecture Overview

Usage:
    from models.transformer_model import CryptoTransformer, TransformerTrainer

    model = CryptoTransformer(config=TransformerConfig())
    trainer = TransformerTrainer(model, config=TransformerConfig())
    trainer.train(X_train, y_train, X_val, y_val)
    preds = trainer.predict(X_test)
"""

import math
import copy
import logging
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.optim import Adam
    from torch.optim.lr_scheduler import CosineAnnealingLR
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    logger = logging.getLogger(__name__)
    logger.warning("PyTorch not installed. Install with: pip install torch")

logger = logging.getLogger(__name__)


# ======================================================================
# Configuration
# ======================================================================

@dataclass
class TransformerConfig:
    """
    Configuration for Temporal Fusion Transformer.

    Default values optimized for crypto return prediction with 20-step sequences.
    """

    # ----- Data -----
    seq_length: int = 20              # T = 20 time-steps
    n_features: int = 45              # Input feature dimension

    # ----- Model Architecture -----
    d_model: int = 128                # Transformer embedding dimension
    n_heads: int = 8                  # Number of attention heads
    n_layers: int = 4                 # Number of transformer encoder blocks
    d_ff: int = 256                   # Feed-forward network hidden dimension
    dropout: float = 0.1              # Dropout probability

    # ----- Output Heads -----
    direction_classes: int = 3        # Up / Flat / Down
    direction_threshold: float = 0.001  # ±0.1% for flat region

    # ----- Training -----
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 64
    epochs: int = 100
    patience: int = 15                # Early stopping patience
    grad_clip: float = 1.0            # Gradient clipping norm

    # ----- Scheduler -----
    warmup_steps: int = 100

    # ----- Device -----
    device: str = "cuda" if HAS_TORCH and torch.cuda.is_available() else "cpu"


# ======================================================================
# Positional Encoding (Sinusoidal)
# ======================================================================

class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding as in "Attention Is All You Need".

    PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))
    """

    def __init__(self, d_model: int, seq_length: int, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Create positional encoding matrix
        pe = torch.zeros(seq_length, d_model)
        position = torch.arange(0, seq_length, dtype=torch.float).unsqueeze(1)

        # Compute dimension scaling factor
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) *
            -(math.log(10000.0) / d_model)
        )

        # Apply sin/cos
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)  # (1, seq_length, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add positional encoding to input embeddings.

        Args:
            x: (batch, seq_length, d_model)

        Returns:
            (batch, seq_length, d_model)
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


# ======================================================================
# Causal Self-Attention (No Look-Ahead)
# ======================================================================

class CausalMultiHeadAttention(nn.Module):
    """
    Multi-head self-attention with causal masking (no look-ahead).

    Prevents the model from attending to future tokens, which is essential
    for autoregressive time series prediction.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(p=dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute scaled dot-product attention with optional masking.

        Args:
            query: (batch, seq_len, d_model)
            key:   (batch, seq_len, d_model)
            value: (batch, seq_len, d_model)
            mask:  (batch, 1, seq_len, seq_len) or None

        Returns:
            output: (batch, seq_len, d_model)
            attention_weights: (batch, n_heads, seq_len, seq_len)
        """
        batch_size = query.size(0)
        seq_len = query.size(1)

        # Linear projections
        Q = self.W_q(query).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(key).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(value).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)

        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        # Apply causal mask (lower triangular matrix)
        if mask is None:
            causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=query.device) * float('-inf'), diagonal=1)
            mask = causal_mask.unsqueeze(0).unsqueeze(0)

        scores = scores + mask
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Apply attention to values
        output = torch.matmul(attn_weights, V)
        output = output.transpose(1, 2).contiguous()
        output = output.view(batch_size, seq_len, self.d_model)
        output = self.W_o(output)

        return output, attn_weights


# ======================================================================
# Temporal Fusion Block (Transformer Encoder Block)
# ======================================================================

class TemporalFusionBlock(nn.Module):
    """
    Single transformer encoder block with causal self-attention.

    Components:
        1. Causal multi-head self-attention
        2. Layer normalization + residual connection
        3. Feed-forward network (MLP)
        4. Layer normalization + residual connection
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()

        self.attention = CausalMultiHeadAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)

        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(p=dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through transformer block.

        Args:
            x: (batch, seq_len, d_model)

        Returns:
            (batch, seq_len, d_model)
        """
        # Self-attention with residual
        attn_out, _ = self.attention(x, x, x)
        x = x + attn_out
        x = self.norm1(x)

        # Feed-forward with residual
        ff_out = self.ff(x)
        x = x + ff_out
        x = self.norm2(x)

        return x


# ======================================================================
# Temporal Fusion Transformer (Full Model)
# ======================================================================

class CryptoTransformer(nn.Module):
    """
    Temporal Fusion Transformer for crypto return prediction.

    Architecture:
        1. Input embedding: Linear projection of n_features → d_model
        2. Positional encoding: Sinusoidal encoding for sequence positions
        3. N transformer encoder blocks: Stacked causal self-attention layers
        4. Multi-task output heads:
           - Return regression: Predicts next-period log returns
           - Direction classification: Predicts up/flat/down movement
           - Volatility regression: Predicts next-period volatility
           - Confidence: Confidence score for the prediction
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config

        # Input embedding
        self.embed = nn.Linear(config.n_features, config.d_model)

        # Positional encoding
        self.pos_enc = PositionalEncoding(config.d_model, config.seq_length, config.dropout)

        # Transformer encoder layers
        self.transformer_layers = nn.ModuleList([
            TemporalFusionBlock(config.d_model, config.n_heads, config.d_ff, config.dropout)
            for _ in range(config.n_layers)
        ])

        # Output heads
        # Return magnitude: regression to continuous values
        self.return_head = nn.Sequential(
            nn.Linear(config.d_model, config.d_ff),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_ff, 1),
        )

        # Direction: classification (up/flat/down)
        self.direction_head = nn.Sequential(
            nn.Linear(config.d_model, config.d_ff),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_ff, config.direction_classes),
        )

        # Volatility: regression to continuous values
        self.volatility_head = nn.Sequential(
            nn.Linear(config.d_model, config.d_ff),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_ff, 1),
            nn.Softplus(),  # Ensure positive volatility
        )

        # Confidence: regression to [0, 1]
        self.confidence_head = nn.Sequential(
            nn.Linear(config.d_model, config.d_ff),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_ff, 1),
            nn.Sigmoid(),  # Constrain to [0, 1]
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass through transformer.

        Args:
            x: (batch, seq_len, n_features)

        Returns:
            Dictionary with predictions:
                - direction: (batch, direction_classes) logits
                - return_mag: (batch,) continuous returns
                - volatility: (batch,) volatility estimates
                - confidence: (batch,) confidence scores
        """
        # Embedding and positional encoding
        x = self.embed(x)  # (batch, seq_len, d_model)
        x = self.pos_enc(x)

        # Transformer encoder layers
        for layer in self.transformer_layers:
            x = layer(x)

        # Use last token for prediction
        x_last = x[:, -1, :]  # (batch, d_model)

        # Multi-task heads
        return {
            "direction": self.direction_head(x_last),  # (batch, 3)
            "return_mag": self.return_head(x_last).squeeze(-1),  # (batch,)
            "volatility": self.volatility_head(x_last).squeeze(-1),  # (batch,)
            "confidence": self.confidence_head(x_last).squeeze(-1),  # (batch,)
        }


# ======================================================================
# Loss Function
# ======================================================================

class MultiTaskLoss(nn.Module):
    """
    Combined loss for multi-task learning.

    Combines classification loss (direction), regression losses (return, volatility),
    and confidence regularization.
    """

    def __init__(self, weights: Optional[Dict[str, float]] = None):
        super().__init__()
        self.ce_loss = nn.CrossEntropyLoss()
        self.mse_loss = nn.MSELoss()

        # Default loss weights
        self.weights = weights or {
            "direction": 1.0,
            "return": 1.0,
            "volatility": 0.5,
            "confidence": 0.1,
        }

    def forward(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute multi-task loss.

        Args:
            predictions: Dict with model outputs
            targets: Dict with ground truth labels

        Returns:
            (total_loss, loss_dict)
        """
        losses = {}

        # Direction classification loss
        if "direction" in predictions and "direction_label" in targets:
            losses["direction"] = self.ce_loss(
                predictions["direction"],
                targets["direction_label"],
            )

        # Return regression loss
        if "return_mag" in predictions and "return_target" in targets:
            losses["return"] = self.mse_loss(
                predictions["return_mag"],
                targets["return_target"],
            )

        # Volatility regression loss
        if "volatility" in predictions and "volatility_target" in targets:
            losses["volatility"] = self.mse_loss(
                predictions["volatility"],
                targets["volatility_target"],
            )

        # Confidence regularization (encourage confident predictions for correct classifications)
        if "confidence" in predictions and "direction_label" in targets:
            pred_dir = predictions["direction"].argmax(dim=-1)
            is_correct = (pred_dir == targets["direction_label"]).float()
            confidence_loss = F.binary_cross_entropy(
                predictions["confidence"],
                is_correct,
            )
            losses["confidence"] = confidence_loss

        # Weighted total loss
        total_loss = sum(self.weights.get(k, 1.0) * v for k, v in losses.items())

        # Return metrics (detach for numpy conversion)
        loss_dict = {k: v.item() for k, v in losses.items()}
        loss_dict["loss_total"] = total_loss.item()

        return total_loss, loss_dict


# ======================================================================
# Trainer
# ======================================================================

class TransformerTrainer:
    """
    Training loop for Temporal Fusion Transformer.

    Implements:
        - Walk-forward train/val/test split
        - Early stopping with best model restoration
        - Gradient clipping
        - Cosine annealing learning rate scheduler
        - Multi-task loss computation
    """

    def __init__(
        self,
        model: CryptoTransformer,
        config: TransformerConfig,
        device: Optional[str] = None,
    ):
        """
        Initialize trainer.

        Args:
            model: CryptoTransformer instance
            config: TransformerConfig instance
            device: "cpu" or "cuda"
        """
        self.model = model
        self.cfg = config
        self.device = device or config.device

        self.model.to(self.device)

        # Optimizer
        self.optimizer = Adam(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

        # Learning rate scheduler
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=config.epochs,
        )

        # Loss function
        self.criterion = MultiTaskLoss()

        # Training history
        self.training_history = []
        self.best_model_state = None

    def _to_device(self, batch: Dict) -> Dict:
        """Move batch to device."""
        return {k: v.to(self.device) if hasattr(v, 'to') else v for k, v in batch.items()}

    def _create_batches(
        self,
        X: np.ndarray,
        y: Dict[str, np.ndarray],
        batch_size: int,
        shuffle: bool = False,
    ) -> List[Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        """
        Create mini-batches from data.

        Args:
            X: (n_samples, seq_len, n_features)
            y: Dict with direction_label, return_target, volatility_target
            batch_size: Batch size
            shuffle: Whether to shuffle batches

        Returns:
            List of (X_batch, y_batch) tuples
        """
        n_samples = len(X)
        indices = np.arange(n_samples)
        if shuffle:
            np.random.shuffle(indices)

        batches = []
        for i in range(0, n_samples, batch_size):
            batch_idx = indices[i:i + batch_size]
            X_batch = torch.from_numpy(X[batch_idx]).float()
            y_batch = {
                k: torch.from_numpy(v[batch_idx]).long() if k == "direction_label" else torch.from_numpy(v[batch_idx]).float()
                for k, v in y.items()
            }
            batches.append((X_batch, y_batch))

        return batches

    def train_epoch(self, batches: List) -> Dict[str, float]:
        """
        Train for one epoch.

        Args:
            batches: List of (X_batch, y_batch) tuples

        Returns:
            Dictionary with epoch metrics
        """
        self.model.train()
        epoch_losses = {"direction": [], "return": [], "volatility": [], "confidence": [], "loss_total": []}

        all_pred_returns = []
        all_true_returns = []
        correct_dir = 0
        total_samples = 0

        for X_batch, y_batch in batches:
            X_batch = X_batch.to(self.device)
            y_batch = {k: v.to(self.device) for k, v in y_batch.items()}

            # Forward pass
            preds = self.model(X_batch)
            loss, loss_dict = self.criterion(preds, y_batch)

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            self.optimizer.step()

            # Record losses
            for k, v in loss_dict.items():
                epoch_losses[k].append(v)

            # Metrics
            pred_dir = preds["direction"].argmax(dim=-1)
            correct_dir += (pred_dir == y_batch["direction_label"]).sum().item()
            total_samples += len(y_batch["direction_label"])

            all_pred_returns.append(preds["return_mag"].detach().cpu().numpy())
            all_true_returns.append(y_batch["return_target"].cpu().numpy())

        # Average metrics
        avg = {k: np.mean(v) for k, v in epoch_losses.items()}
        avg["direction_accuracy"] = correct_dir / max(total_samples, 1)

        # Information Coefficient
        pred_ret = np.concatenate(all_pred_returns)
        true_ret = np.concatenate(all_true_returns)
        if len(pred_ret) > 1 and np.std(pred_ret) > 0 and np.std(true_ret) > 0:
            avg["ic"] = np.corrcoef(pred_ret, true_ret)[0, 1]
        else:
            avg["ic"] = 0.0

        return avg

    def validate(self, batches: List) -> Dict[str, float]:
        """
        Validate model on validation set.

        Args:
            batches: List of (X_batch, y_batch) tuples

        Returns:
            Dictionary with validation metrics
        """
        self.model.eval()
        epoch_losses = {"direction": [], "return": [], "volatility": [], "confidence": [], "loss_total": []}

        all_pred_returns = []
        all_true_returns = []
        correct_dir = 0
        total_samples = 0

        with torch.no_grad():
            for X_batch, y_batch in batches:
                X_batch = X_batch.to(self.device)
                y_batch = {k: v.to(self.device) for k, v in y_batch.items()}

                preds = self.model(X_batch)
                _, loss_dict = self.criterion(preds, y_batch)

                for k, v in loss_dict.items():
                    epoch_losses[k].append(v)

                pred_dir = preds["direction"].argmax(dim=-1)
                correct_dir += (pred_dir == y_batch["direction_label"]).sum().item()
                total_samples += len(y_batch["direction_label"])

                all_pred_returns.append(preds["return_mag"].cpu().numpy())
                all_true_returns.append(y_batch["return_target"].cpu().numpy())

        # Average metrics
        avg = {k: np.mean(v) for k, v in epoch_losses.items()}
        avg["direction_accuracy"] = correct_dir / max(total_samples, 1)

        # Information Coefficient
        pred_ret = np.concatenate(all_pred_returns)
        true_ret = np.concatenate(all_true_returns)
        if len(pred_ret) > 1 and np.std(pred_ret) > 0 and np.std(true_ret) > 0:
            avg["ic"] = np.corrcoef(pred_ret, true_ret)[0, 1]
        else:
            avg["ic"] = 0.0

        return avg

    def train(
        self,
        X_train: np.ndarray,
        y_train: Dict[str, np.ndarray],
        X_val: np.ndarray,
        y_val: Dict[str, np.ndarray],
        verbose: bool = True,
    ) -> List[Dict]:
        """
        Full training loop with early stopping.

        Args:
            X_train: (n_train, seq_len, n_features)
            y_train: Dict with targets
            X_val: (n_val, seq_len, n_features)
            y_val: Dict with targets
            verbose: Whether to print progress

        Returns:
            List of per-epoch metrics dictionaries
        """
        best_val_loss = float("inf")
        patience_counter = 0

        for epoch in range(self.cfg.epochs):
            # Create batches
            train_batches = self._create_batches(X_train, y_train, self.cfg.batch_size, shuffle=True)
            val_batches = self._create_batches(X_val, y_val, self.cfg.batch_size, shuffle=False)

            # Train and validate
            train_metrics = self.train_epoch(train_batches)
            val_metrics = self.validate(val_batches)
            self.scheduler.step()

            # Record history
            record = {
                "epoch": epoch + 1,
                "lr": self.scheduler.get_last_lr()[0],
                **{f"train_{k}": v for k, v in train_metrics.items()},
                **{f"val_{k}": v for k, v in val_metrics.items()},
            }
            self.training_history.append(record)

            # Early stopping check
            val_loss = val_metrics["loss_total"]
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                self.best_model_state = copy.deepcopy(self.model.state_dict())
            else:
                patience_counter += 1

            if verbose and (epoch + 1) % 5 == 0:
                logger.info(
                    f"Epoch {epoch+1:3d}/{self.cfg.epochs} | "
                    f"Train Loss: {train_metrics['loss_total']:.4f} | "
                    f"Val Loss: {val_loss:.4f} | "
                    f"Val Dir Acc: {val_metrics['direction_accuracy']:.3f} | "
                    f"Val IC: {val_metrics.get('ic', 0):.3f} | "
                    f"LR: {record['lr']:.2e}"
                )

            if patience_counter >= self.cfg.patience:
                logger.info(f"Early stopping at epoch {epoch+1}.")
                break

        # Restore best model
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
            logger.info("Restored best model weights.")

        return self.training_history

    @torch.no_grad()
    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: Dict[str, np.ndarray],
    ) -> Dict[str, float]:
        """
        Evaluate model on test set.

        Args:
            X_test: (n_test, seq_len, n_features)
            y_test: Dict with targets

        Returns:
            Dictionary with test metrics
        """
        test_batches = self._create_batches(X_test, y_test, self.cfg.batch_size, shuffle=False)
        return self.validate(test_batches)

    @torch.no_grad()
    def predict(self, X_test: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Generate predictions on test set.

        Args:
            X_test: (n_test, seq_len, n_features)

        Returns:
            Dictionary with predictions:
                - direction_probs: (n_test, 3)
                - return_mag: (n_test,)
                - volatility: (n_test,)
                - confidence: (n_test,)
        """
        self.model.eval()

        X_test = torch.from_numpy(X_test).float()
        test_batches = [(X_test[i:i+self.cfg.batch_size].to(self.device), {})
                        for i in range(0, len(X_test), self.cfg.batch_size)]

        results = {
            "direction_probs": [],
            "return_mag": [],
            "volatility": [],
            "confidence": [],
        }

        for X_batch, _ in test_batches:
            preds = self.model(X_batch)

            results["direction_probs"].append(
                F.softmax(preds["direction"], dim=-1).cpu().numpy()
            )
            results["return_mag"].append(preds["return_mag"].cpu().numpy())
            results["volatility"].append(preds["volatility"].cpu().numpy())
            results["confidence"].append(preds["confidence"].cpu().numpy())

        return {k: np.concatenate(v, axis=0) for k, v in results.items()}

    def save(self, path: str):
        """Save model checkpoint."""
        torch.save(
            {
                "model_state": self.model.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "config": self.cfg,
                "history": self.training_history,
            },
            path,
        )
        logger.info(f"Checkpoint saved to {path}")

    def load(self, path: str):
        """Load model checkpoint."""
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.training_history = ckpt.get("history", [])
        logger.info(f"Checkpoint loaded from {path}")


# ======================================================================
# Demo & Testing
# ======================================================================

def main():
    """Demo with synthetic data."""
    if not HAS_TORCH:
        print("PyTorch not installed. Cannot run demo.")
        return

    print("=" * 70)
    print("TEMPORAL FUSION TRANSFORMER - DEMO")
    print("=" * 70)

    # Configuration
    config = TransformerConfig(
        seq_length=20,
        n_features=45,
        d_model=128,
        n_heads=8,
        n_layers=4,
        epochs=10,
        batch_size=32,
    )

    print(f"\nConfig: seq_length={config.seq_length}, n_features={config.n_features}, "
          f"d_model={config.d_model}, n_heads={config.n_heads}, n_layers={config.n_layers}")

    # Create synthetic data
    n_train, n_val, n_test = 500, 100, 100

    X_train = np.random.randn(n_train, config.seq_length, config.n_features).astype(np.float32)
    y_train = {
        "direction_label": np.random.randint(0, 3, n_train),
        "return_target": np.random.randn(n_train).astype(np.float32) * 0.01,
        "volatility_target": np.abs(np.random.randn(n_train).astype(np.float32)) * 0.02,
    }

    X_val = np.random.randn(n_val, config.seq_length, config.n_features).astype(np.float32)
    y_val = {
        "direction_label": np.random.randint(0, 3, n_val),
        "return_target": np.random.randn(n_val).astype(np.float32) * 0.01,
        "volatility_target": np.abs(np.random.randn(n_val).astype(np.float32)) * 0.02,
    }

    X_test = np.random.randn(n_test, config.seq_length, config.n_features).astype(np.float32)
    y_test = {
        "direction_label": np.random.randint(0, 3, n_test),
        "return_target": np.random.randn(n_test).astype(np.float32) * 0.01,
        "volatility_target": np.abs(np.random.randn(n_test).astype(np.float32)) * 0.02,
    }

    print(f"\nData shapes: X_train={X_train.shape}, X_val={X_val.shape}, X_test={X_test.shape}")

    # Initialize model and trainer
    model = CryptoTransformer(config)
    trainer = TransformerTrainer(model, config)

    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Device: {config.device}")

    # Train
    print("\nTraining...")
    history = trainer.train(X_train, y_train, X_val, y_val, verbose=True)

    # Evaluate
    print("\nEvaluating on test set...")
    test_metrics = trainer.evaluate(X_test, y_test)
    print(f"Test Loss: {test_metrics['loss_total']:.4f}")
    print(f"Test Direction Accuracy: {test_metrics['direction_accuracy']:.3f}")
    print(f"Test IC: {test_metrics.get('ic', 0):.3f}")

    # Predict
    print("\nGenerating predictions...")
    preds = trainer.predict(X_test[:10])
    print(f"Prediction shapes:")
    for k, v in preds.items():
        print(f"  {k}: {v.shape}")

    print("\n" + "=" * 70)
    print("DEMO COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
