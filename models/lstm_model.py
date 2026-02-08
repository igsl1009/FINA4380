"""
Multi-Stage Deep Learning Model for Crypto Portfolio Optimization (FINA4380).

Implements the architecture described in the project PDF:
    Stage 1: Multi-Scale 1D-CNN for price/technical pattern extraction
    Stage 2: Bidirectional LSTM with Temporal Attention for sequential features
    Stage 3: MLP for static / macro features
    Stage 4: Cross-Modal Gated Attention Fusion
    Stage 5: Multi-Task Output Heads (Direction, Return, Volatility, Confidence)

References:
    - Section 8:  Deep Learning Architecture Overview
    - Section 9:  Detailed Architecture (269 → 97 reduced features)
    - Section 10: Training Methodology
    - Section 17: Hyperparameter Recommendations
    - Section 18: Modular Code Design

Usage:
    from models.lstm_model import CryptoMultiStageModel, MultiStageTrainer

    model  = CryptoMultiStageModel(config)
    trainer = MultiStageTrainer(model, config)
    trainer.train(train_loader, val_loader)
    preds  = trainer.predict(test_loader)
"""

import math
import copy
import logging
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

logger = logging.getLogger(__name__)


# ======================================================================
# Configuration
# ======================================================================

@dataclass
class ModelConfig:
    """
    Central configuration for the multi-stage model.

    Default values follow the PDF recommendations (Sections 8-9, 17).
    """

    # ----- Data -----
    seq_length: int = 12             # T = 12 time-steps (hours)
    total_features: int = 207        # Total raw features before grouping

    # Feature-group dimensions (after optional reduction)
    price_tech_dim: int = 45         # Price + Technical features → CNN
    sequential_dim: int = 37         # Microstructure + On-Chain → BiLSTM
    static_dim: int = 15             # Sentiment + Macro + Temporal → MLP

    # ----- CNN Encoder (Stage 1) -----
    cnn_filters: int = 64            # Filters per kernel size
    cnn_kernels: List[int] = field(default_factory=lambda: [3, 5, 7])
    cnn_output_dim: int = 192        # After pooling & projection
    cnn_dropout: float = 0.2

    # ----- BiLSTM Encoder (Stage 2) -----
    lstm_hidden: int = 128           # Hidden size per direction → 256 total
    lstm_layers: int = 2             # Stacked layers
    lstm_dropout: float = 0.3
    lstm_output_dim: int = 256       # = lstm_hidden * 2 (bidirectional)

    # ----- Temporal Attention -----
    attn_heads: int = 4              # Multi-head attention heads
    attn_dim: int = 256              # Must equal lstm_output_dim

    # ----- MLP Encoder (Stage 3) -----
    mlp_hidden: List[int] = field(default_factory=lambda: [128, 64])
    mlp_dropout: float = 0.3
    mlp_output_dim: int = 64

    # ----- Cross-Modal Fusion (Stage 4) -----
    fusion_dim: int = 128            # Common projection space
    fusion_dropout: float = 0.2

    # ----- Multi-Task Heads (Stage 5) -----
    direction_classes: int = 3       # Up / Flat / Down
    direction_threshold: float = 0.001  # ±0.1% for flat region

    # ----- Training -----
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 64
    epochs: int = 100
    patience: int = 15               # Early stopping patience
    grad_clip: float = 1.0           # Gradient clipping norm

    # Loss weights (λ1·L_dir + λ2·L_ret + λ3·L_vol + λ4·L_reg)
    lambda_direction: float = 1.0
    lambda_return: float = 2.0
    lambda_volatility: float = 0.5
    lambda_confidence: float = 0.3

    # Focal loss gamma for direction head
    focal_gamma: float = 2.0

    # ----- Device -----
    device: str = "auto"             # "auto", "cpu", or "cuda"

    def resolve_device(self) -> torch.device:
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)


# ======================================================================
# Stage 1 — Multi-Scale 1D-CNN Encoder
# ======================================================================

class SqueezeExcitation(nn.Module):
    """Squeeze-and-Excitation block for channel recalibration (Sec 9.5.1)."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(channels // reduction, 1)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, channels, seq_len)
        scale = x.mean(dim=-1)                 # (batch, channels)
        scale = self.fc(scale).unsqueeze(-1)   # (batch, channels, 1)
        return x * scale


class ResidualConvBlock(nn.Module):
    """Residual Conv1D block with BatchNorm and SE attention."""

    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=pad)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=pad)
        self.bn2 = nn.BatchNorm1d(channels)
        self.se = SqueezeExcitation(channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        return self.relu(out + residual)


class MultiScaleCNNEncoder(nn.Module):
    """
    Multi-scale 1D-CNN for price & technical features (Section 9.5.1).

    Applies parallel Conv1D filters with different kernel sizes (3, 5, 7)
    to capture short-, medium-, and long-range patterns, followed by
    residual blocks, squeeze-and-excitation, and global average pooling.

    Input:  (batch, seq_len, price_tech_dim)
    Output: (batch, cnn_output_dim)
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        in_channels = cfg.price_tech_dim

        # Multi-scale parallel convolutions
        self.branches = nn.ModuleList()
        for k in cfg.cnn_kernels:
            branch = nn.Sequential(
                nn.Conv1d(in_channels, cfg.cnn_filters, kernel_size=k, padding=k // 2),
                nn.BatchNorm1d(cfg.cnn_filters),
                nn.ReLU(inplace=True),
                ResidualConvBlock(cfg.cnn_filters, kernel_size=k),
            )
            self.branches.append(branch)

        concat_dim = cfg.cnn_filters * len(cfg.cnn_kernels)

        # Projection to output dimension
        self.projection = nn.Sequential(
            nn.Linear(concat_dim, cfg.cnn_output_dim),
            nn.LayerNorm(cfg.cnn_output_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(cfg.cnn_dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, features) → conv expects (batch, features, seq_len)
        x = x.permute(0, 2, 1)

        branch_outs = []
        for branch in self.branches:
            out = branch(x)                        # (batch, filters, seq_len)
            out = out.mean(dim=-1)                 # Global Average Pooling → (batch, filters)
            branch_outs.append(out)

        # Concatenate multi-scale features
        concat = torch.cat(branch_outs, dim=-1)    # (batch, filters * num_kernels)
        return self.projection(concat)             # (batch, cnn_output_dim)


# ======================================================================
# Stage 2 — Bidirectional LSTM with Temporal Attention
# ======================================================================

class TemporalAttention(nn.Module):
    """
    Multi-Head Self-Attention over LSTM hidden states (Section 9.5.2).

    Learns which time-steps are most relevant for prediction.

    Input:  (batch, seq_len, hidden_dim)
    Output: (batch, hidden_dim)
    """

    def __init__(self, hidden_dim: int, num_heads: int = 4):
        super().__init__()
        assert hidden_dim % num_heads == 0, (
            f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})"
        )
        self.mha = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            batch_first=True,
            dropout=0.1,
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Self-attention: Q = K = V = x
        attn_out, _ = self.mha(x, x, x)          # (batch, seq_len, hidden)
        attn_out = self.norm(attn_out + x)        # Residual + LayerNorm

        # Weighted sum over time via learned attention scores
        # Use mean pooling of attended output
        return attn_out.mean(dim=1)               # (batch, hidden_dim)


class BiLSTMEncoder(nn.Module):
    """
    2-Layer Bidirectional LSTM with Temporal Attention (Section 9.5.2).

    Architecture:
        Layer 1: BiLSTM → h_t ∈ R^256 (128 per direction)
        Layer 2: BiLSTM + Dropout(0.3)
        Layer 3: Multi-Head Temporal Attention

    Input:  (batch, seq_len, sequential_dim)
    Output: (batch, lstm_output_dim)  [256]
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=cfg.sequential_dim,
            hidden_size=cfg.lstm_hidden,
            num_layers=cfg.lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=cfg.lstm_dropout if cfg.lstm_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(cfg.lstm_dropout)
        self.attention = TemporalAttention(
            hidden_dim=cfg.lstm_output_dim,
            num_heads=cfg.attn_heads,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # LSTM forward pass
        lstm_out, _ = self.lstm(x)                # (batch, seq_len, 2*hidden)
        lstm_out = self.dropout(lstm_out)

        # Temporal attention pooling
        context = self.attention(lstm_out)         # (batch, lstm_output_dim)
        return context


# ======================================================================
# Stage 3 — MLP Encoder for Static Features
# ======================================================================

class MLPEncoder(nn.Module):
    """
    MLP for static / slowly-changing features (Section 9.5.3).

    Processes sentiment, macro, and temporal features that don't need
    sequential treatment.

    Architecture: D → 128 → 64 → 64

    Input:  (batch, static_dim)
    Output: (batch, mlp_output_dim)
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        layers = []
        in_dim = cfg.static_dim

        for hidden in cfg.mlp_hidden:
            layers.extend([
                nn.Linear(in_dim, hidden),
                nn.LayerNorm(hidden),
                nn.ReLU(inplace=True),
                nn.Dropout(cfg.mlp_dropout),
            ])
            in_dim = hidden

        # Final projection to output_dim if last hidden != output_dim
        if cfg.mlp_hidden[-1] != cfg.mlp_output_dim:
            layers.extend([
                nn.Linear(cfg.mlp_hidden[-1], cfg.mlp_output_dim),
                nn.ReLU(inplace=True),
            ])

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ======================================================================
# Stage 4 — Cross-Modal Gated Attention Fusion
# ======================================================================

class CrossModalFusion(nn.Module):
    """
    Gated Attention Fusion of CNN, LSTM, and MLP outputs (Section 9.6).

    Projects each encoder output to a common dimension, computes
    cross-attention weights, and produces a fused representation.

    Inputs:  cnn_out (batch, cnn_output_dim)
             lstm_out (batch, lstm_output_dim)
             mlp_out (batch, mlp_output_dim)
    Output:  (batch, fusion_dim)
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()

        # Project each modality to common fusion_dim
        self.proj_cnn = nn.Linear(cfg.cnn_output_dim, cfg.fusion_dim)
        self.proj_lstm = nn.Linear(cfg.lstm_output_dim, cfg.fusion_dim)
        self.proj_mlp = nn.Linear(cfg.mlp_output_dim, cfg.fusion_dim)

        # Gating mechanism: learn importance of each modality
        self.gate = nn.Sequential(
            nn.Linear(cfg.fusion_dim * 3, cfg.fusion_dim),
            nn.ReLU(inplace=True),
            nn.Linear(cfg.fusion_dim, 3),
            nn.Softmax(dim=-1),
        )

        self.norm = nn.LayerNorm(cfg.fusion_dim)
        self.dropout = nn.Dropout(cfg.fusion_dropout)

    def forward(
        self,
        cnn_out: torch.Tensor,
        lstm_out: torch.Tensor,
        mlp_out: torch.Tensor,
    ) -> torch.Tensor:
        # Project to common space
        h_cnn = torch.relu(self.proj_cnn(cnn_out))    # (batch, fusion_dim)
        h_lstm = torch.relu(self.proj_lstm(lstm_out))  # (batch, fusion_dim)
        h_mlp = torch.relu(self.proj_mlp(mlp_out))    # (batch, fusion_dim)

        # Compute gating weights
        concat = torch.cat([h_cnn, h_lstm, h_mlp], dim=-1)  # (batch, 3*fusion_dim)
        gates = self.gate(concat)                             # (batch, 3)

        # Weighted fusion
        fused = (
            gates[:, 0:1] * h_cnn
            + gates[:, 1:2] * h_lstm
            + gates[:, 2:3] * h_mlp
        )

        fused = self.norm(fused)
        fused = self.dropout(fused)
        return fused                                          # (batch, fusion_dim)


# ======================================================================
# Stage 5 — Multi-Task Output Heads
# ======================================================================

class DirectionHead(nn.Module):
    """3-class direction classification: Up / Flat / Down (Section 9.7)."""

    def __init__(self, input_dim: int, num_classes: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)       # Raw logits; softmax applied in loss


class ReturnHead(nn.Module):
    """Return magnitude regression (Section 9.7)."""

    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class VolatilityHead(nn.Module):
    """Volatility prediction (Section 9.7). Output > 0 via softplus."""

    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
            nn.Softplus(),         # Ensures positive volatility
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class ConfidenceHead(nn.Module):
    """Prediction confidence ∈ [0, 1] (Section 9.7)."""

    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
            nn.Sigmoid(),          # Bounded [0, 1]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


# ======================================================================
# Full Model — CryptoMultiStageModel
# ======================================================================

class CryptoMultiStageModel(nn.Module):
    """
    Complete Multi-Stage Deep Learning Architecture (Section 8 & 9).

    Pipeline:
        [Price/Tech features]  → CNN Encoder    → ─┐
        [Sequential features]  → BiLSTM Encoder → ─┤→ Cross-Modal Fusion → Output Heads
        [Static features]      → MLP Encoder    → ─┘

    Output dictionary:
        direction:   (batch, 3)   — logits for Up/Flat/Down
        return_mag:  (batch,)     — predicted return magnitude
        volatility:  (batch,)     — predicted volatility
        confidence:  (batch,)     — prediction confidence [0, 1]

    Parameters: ~1.6M (matching PDF Section 9.9)
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg

        # Stage 1: CNN for price/technical
        self.cnn_encoder = MultiScaleCNNEncoder(cfg)

        # Stage 2: BiLSTM for sequential
        self.lstm_encoder = BiLSTMEncoder(cfg)

        # Stage 3: MLP for static
        self.mlp_encoder = MLPEncoder(cfg)

        # Stage 4: Cross-Modal Fusion
        self.fusion = CrossModalFusion(cfg)

        # Stage 5: Multi-Task Heads
        self.direction_head = DirectionHead(cfg.fusion_dim, cfg.direction_classes)
        self.return_head = ReturnHead(cfg.fusion_dim)
        self.volatility_head = VolatilityHead(cfg.fusion_dim)
        self.confidence_head = ConfidenceHead(cfg.fusion_dim)

    def forward(
        self,
        x_price_tech: torch.Tensor,    # (batch, seq_len, price_tech_dim)
        x_sequential: torch.Tensor,    # (batch, seq_len, sequential_dim)
        x_static: torch.Tensor,        # (batch, static_dim)
    ) -> Dict[str, torch.Tensor]:

        # Encode each feature group
        cnn_out = self.cnn_encoder(x_price_tech)     # (batch, cnn_output_dim)
        lstm_out = self.lstm_encoder(x_sequential)    # (batch, lstm_output_dim)
        mlp_out = self.mlp_encoder(x_static)          # (batch, mlp_output_dim)

        # Fuse modalities
        fused = self.fusion(cnn_out, lstm_out, mlp_out)  # (batch, fusion_dim)

        # Multi-task predictions
        return {
            "direction": self.direction_head(fused),
            "return_mag": self.return_head(fused),
            "volatility": self.volatility_head(fused),
            "confidence": self.confidence_head(fused),
        }

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ======================================================================
# Loss Functions (Section 9.8)
# ======================================================================

class FocalLoss(nn.Module):
    """
    Focal Loss for direction classification (Section 9.8).

    Addresses class imbalance by down-weighting easy examples.
    L_focal = -α(1-p_t)^γ · log(p_t)
    """

    def __init__(self, gamma: float = 2.0, weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-ce_loss)
        focal = ((1 - pt) ** self.gamma) * ce_loss
        return focal.mean()


class MultiTaskLoss(nn.Module):
    """
    Combined multi-task loss (Section 9.8):

        L_total = λ1·L_direction + λ2·L_return + λ3·L_volatility + λ4·L_confidence

    Components:
        L_direction:  Focal Loss (handles class imbalance)
        L_return:     Huber Loss (robust to outliers)
        L_volatility: MSE on log-volatility
        L_confidence: BCE (confidence should reflect accuracy)
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.focal = FocalLoss(gamma=cfg.focal_gamma)
        self.huber = nn.SmoothL1Loss()   # Huber loss
        self.mse = nn.MSELoss()
        self.bce = nn.BCELoss()

    def forward(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Args:
            predictions: Model output dict with keys direction, return_mag,
                        volatility, confidence
            targets:     Dict with keys direction_label (LongTensor),
                        return_target (float), volatility_target (float)

        Returns:
            total_loss: Combined scalar loss
            loss_dict:  Individual losses for logging
        """
        # 1. Direction loss (Focal)
        loss_dir = self.focal(predictions["direction"], targets["direction_label"])

        # 2. Return magnitude loss (Huber)
        loss_ret = self.huber(predictions["return_mag"], targets["return_target"])

        # 3. Volatility loss (MSE on log scale for stability)
        pred_vol = torch.log1p(predictions["volatility"])
        tgt_vol = torch.log1p(targets["volatility_target"])
        loss_vol = self.mse(pred_vol, tgt_vol)

        # 4. Confidence loss (should be high when prediction is correct)
        # Confidence target: 1 if direction correct, 0 otherwise
        pred_dir_class = predictions["direction"].argmax(dim=-1)
        correct = (pred_dir_class == targets["direction_label"]).float().detach()
        loss_conf = self.bce(predictions["confidence"], correct)

        # Weighted sum
        total = (
            self.cfg.lambda_direction * loss_dir
            + self.cfg.lambda_return * loss_ret
            + self.cfg.lambda_volatility * loss_vol
            + self.cfg.lambda_confidence * loss_conf
        )

        loss_dict = {
            "loss_total": total.item(),
            "loss_direction": loss_dir.item(),
            "loss_return": loss_ret.item(),
            "loss_volatility": loss_vol.item(),
            "loss_confidence": loss_conf.item(),
        }

        return total, loss_dict


# ======================================================================
# Dataset
# ======================================================================

class CryptoSequenceDataset(Dataset):
    """
    PyTorch Dataset that slices a DataFrame into overlapping sequences
    and splits features into the three groups expected by the model.

    Args:
        df:              Full feature DataFrame (from FeatureEngineer)
        target_col:      Column name for forward returns
        seq_length:      Number of time-steps per sample
        price_tech_cols: Columns for CNN encoder
        sequential_cols: Columns for BiLSTM encoder
        static_cols:     Columns for MLP encoder
        direction_threshold: Threshold for flat class label
    """

    def __init__(
        self,
        df: pd.DataFrame,
        target_col: str = "fwd_return",
        seq_length: int = 12,
        price_tech_cols: Optional[List[str]] = None,
        sequential_cols: Optional[List[str]] = None,
        static_cols: Optional[List[str]] = None,
        direction_threshold: float = 0.001,
    ):
        self.seq_length = seq_length
        self.direction_threshold = direction_threshold

        # Separate target
        self.targets = df[target_col].values if target_col in df.columns else None

        # Auto-assign feature groups if not specified
        feature_cols = [c for c in df.columns if c != target_col]

        if price_tech_cols is None:
            price_tech_cols = self._auto_select(feature_cols, [
                "momentum", "realized_vol", "rolling_sharpe", "zscore",
                "skew", "kurt", "drawdown", "rsi", "macd", "bb_",
                "log_return", "volume_sma", "vwap",
            ])
        if sequential_cols is None:
            sequential_cols = self._auto_select(feature_cols, [
                "orderbook", "derivatives", "onchain", "network",
                "exchange_metrics", "whale", "ob_buy", "ob_sell",
                "funding", "corr_20",
            ])
        if static_cols is None:
            static_cols = self._auto_select(feature_cols, [
                "sentiment", "fear_greed", "fgi_", "macro",
                "alternative", "temporal", "social",
            ])

        # Ensure at least some features per group (fallback: split evenly)
        if len(price_tech_cols) == 0:
            n = len(feature_cols)
            price_tech_cols = feature_cols[: n // 3]
        if len(sequential_cols) == 0:
            n = len(feature_cols)
            sequential_cols = feature_cols[n // 3: 2 * n // 3]
        if len(static_cols) == 0:
            n = len(feature_cols)
            static_cols = feature_cols[2 * n // 3:]

        self.price_tech_cols = price_tech_cols
        self.sequential_cols = sequential_cols
        self.static_cols = static_cols

        # Extract numpy arrays for fast access
        self.price_tech_data = df[price_tech_cols].values.astype(np.float32)
        self.sequential_data = df[sequential_cols].values.astype(np.float32)
        self.static_data = df[static_cols].values.astype(np.float32)

        # Compute realized volatility target (rolling 5-period std of returns)
        if self.targets is not None:
            returns = pd.Series(self.targets)
            self.vol_targets = returns.rolling(5, min_periods=1).std().values.astype(np.float32)
        else:
            self.vol_targets = None

        # Valid indices (need seq_length history)
        self.valid_len = len(df) - seq_length

        logger.info(
            f"Dataset created: {self.valid_len} samples | "
            f"Groups: price_tech={len(price_tech_cols)}, "
            f"sequential={len(sequential_cols)}, "
            f"static={len(static_cols)}"
        )

    @staticmethod
    def _auto_select(all_cols: List[str], patterns: List[str]) -> List[str]:
        """Select columns matching any of the given patterns."""
        selected = []
        for col in all_cols:
            col_lower = col.lower()
            if any(p in col_lower for p in patterns):
                selected.append(col)
        return selected

    def _make_direction_label(self, ret: float) -> int:
        """Convert return to direction class: 0=Down, 1=Flat, 2=Up."""
        if ret > self.direction_threshold:
            return 2   # Up
        elif ret < -self.direction_threshold:
            return 0   # Down
        else:
            return 1   # Flat

    def __len__(self) -> int:
        return self.valid_len

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # Sequence window
        start = idx
        end = idx + self.seq_length

        # Feature groups (sequences for CNN and LSTM, last step for MLP)
        x_price_tech = torch.tensor(self.price_tech_data[start:end])
        x_sequential = torch.tensor(self.sequential_data[start:end])
        x_static = torch.tensor(self.static_data[end - 1])  # Latest time-step

        sample = {
            "x_price_tech": x_price_tech,
            "x_sequential": x_sequential,
            "x_static": x_static,
        }

        # Targets
        if self.targets is not None:
            target_idx = end   # The value at seq_length+idx
            if target_idx < len(self.targets):
                ret = self.targets[target_idx]
                vol = self.vol_targets[target_idx] if self.vol_targets is not None else 0.0
            else:
                ret = 0.0
                vol = 0.0

            sample["return_target"] = torch.tensor(ret, dtype=torch.float32)
            sample["direction_label"] = torch.tensor(
                self._make_direction_label(ret), dtype=torch.long
            )
            sample["volatility_target"] = torch.tensor(vol, dtype=torch.float32)

        return sample


# ======================================================================
# Trainer — Walk-Forward Training (Section 10)
# ======================================================================

class MultiStageTrainer:
    """
    Training pipeline for CryptoMultiStageModel.

    Implements:
        - Walk-forward validation (chronological splits)
        - Early stopping with patience
        - Gradient clipping
        - Learning rate scheduling (cosine annealing)
        - Multi-task loss balancing
        - Comprehensive evaluation metrics
    """

    def __init__(self, model: CryptoMultiStageModel, cfg: ModelConfig):
        self.model = model
        self.cfg = cfg
        self.device = cfg.resolve_device()
        self.model.to(self.device)

        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=cfg.epochs,
            eta_min=1e-6,
        )
        self.criterion = MultiTaskLoss(cfg)
        self.best_model_state = None
        self.training_history: List[Dict] = []

        logger.info(
            f"Trainer initialized | Device: {self.device} | "
            f"Parameters: {model.count_parameters():,}"
        )

    def _to_device(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {k: v.to(self.device) for k, v in batch.items()}

    def train_epoch(self, loader: DataLoader) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        epoch_losses = {
            "loss_total": [], "loss_direction": [], "loss_return": [],
            "loss_volatility": [], "loss_confidence": [],
        }
        correct_dir = 0
        total_samples = 0

        for batch in loader:
            batch = self._to_device(batch)

            # Forward pass
            preds = self.model(
                batch["x_price_tech"],
                batch["x_sequential"],
                batch["x_static"],
            )

            # Compute multi-task loss
            targets = {
                "direction_label": batch["direction_label"],
                "return_target": batch["return_target"],
                "volatility_target": batch["volatility_target"],
            }
            loss, loss_dict = self.criterion(preds, targets)

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            self.optimizer.step()

            # Accumulate metrics
            for k, v in loss_dict.items():
                epoch_losses[k].append(v)

            pred_dir = preds["direction"].argmax(dim=-1)
            correct_dir += (pred_dir == batch["direction_label"]).sum().item()
            total_samples += len(batch["direction_label"])

        # Average losses
        avg = {k: np.mean(v) for k, v in epoch_losses.items()}
        avg["direction_accuracy"] = correct_dir / max(total_samples, 1)
        return avg

    @torch.no_grad()
    def validate(self, loader: DataLoader) -> Dict[str, float]:
        """Validate on held-out data."""
        self.model.eval()
        epoch_losses = {
            "loss_total": [], "loss_direction": [], "loss_return": [],
            "loss_volatility": [], "loss_confidence": [],
        }
        all_pred_returns = []
        all_true_returns = []
        correct_dir = 0
        total_samples = 0

        for batch in loader:
            batch = self._to_device(batch)

            preds = self.model(
                batch["x_price_tech"],
                batch["x_sequential"],
                batch["x_static"],
            )

            targets = {
                "direction_label": batch["direction_label"],
                "return_target": batch["return_target"],
                "volatility_target": batch["volatility_target"],
            }
            _, loss_dict = self.criterion(preds, targets)

            for k, v in loss_dict.items():
                epoch_losses[k].append(v)

            pred_dir = preds["direction"].argmax(dim=-1)
            correct_dir += (pred_dir == batch["direction_label"]).sum().item()
            total_samples += len(batch["direction_label"])

            all_pred_returns.append(preds["return_mag"].cpu().numpy())
            all_true_returns.append(batch["return_target"].cpu().numpy())

        # Average losses
        avg = {k: np.mean(v) for k, v in epoch_losses.items()}
        avg["direction_accuracy"] = correct_dir / max(total_samples, 1)

        # Information Coefficient (IC)
        pred_ret = np.concatenate(all_pred_returns)
        true_ret = np.concatenate(all_true_returns)
        if len(pred_ret) > 1 and np.std(pred_ret) > 0 and np.std(true_ret) > 0:
            avg["ic"] = np.corrcoef(pred_ret, true_ret)[0, 1]
        else:
            avg["ic"] = 0.0

        return avg

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        verbose: bool = True,
    ) -> List[Dict]:
        """
        Full training loop with early stopping.

        Returns:
            List of per-epoch metrics dictionaries.
        """
        best_val_loss = float("inf")
        patience_counter = 0

        for epoch in range(self.cfg.epochs):
            train_metrics = self.train_epoch(train_loader)
            val_metrics = self.validate(val_loader)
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
    def predict(self, loader: DataLoader) -> Dict[str, np.ndarray]:
        """
        Generate predictions on a DataLoader.

        Returns dict with numpy arrays:
            direction_probs: (N, 3)
            return_mag:      (N,)
            volatility:      (N,)
            confidence:      (N,)
        """
        self.model.eval()
        results = {
            "direction_probs": [],
            "return_mag": [],
            "volatility": [],
            "confidence": [],
        }

        for batch in loader:
            batch = self._to_device(batch)
            preds = self.model(
                batch["x_price_tech"],
                batch["x_sequential"],
                batch["x_static"],
            )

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
# Walk-Forward Cross-Validation (Section 10)
# ======================================================================

def walk_forward_split(
    df: pd.DataFrame,
    n_splits: int = 5,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
) -> List[Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    """
    Chronological walk-forward splits for time-series data.

    Each fold expands the training window while maintaining temporal order:
        |--- train ---|--- val ---|--- test ---|
                       |--- train ---|--- val ---|--- test ---|
                                      |--- train ---|--- val ---|--- test ---|

    Args:
        df: Full DataFrame (time-indexed)
        n_splits: Number of walk-forward folds
        train_ratio: Minimum fraction for training
        val_ratio: Fraction for validation

    Returns:
        List of (train_df, val_df, test_df) tuples
    """
    n = len(df)
    test_ratio = 1.0 - train_ratio - val_ratio
    min_train = int(n * train_ratio)
    step = int(n * test_ratio / n_splits) if n_splits > 1 else int(n * test_ratio)

    splits = []
    for i in range(n_splits):
        train_end = min_train + i * step
        val_end = train_end + int(n * val_ratio)
        test_end = min(val_end + step, n)

        if val_end >= n or test_end > n:
            break

        splits.append((
            df.iloc[:train_end],
            df.iloc[train_end:val_end],
            df.iloc[val_end:test_end],
        ))

    logger.info(f"Created {len(splits)} walk-forward splits from {n} samples.")
    return splits


# ======================================================================
# Evaluation Metrics (Section 9.9, 10)
# ======================================================================

def compute_metrics(
    pred_returns: np.ndarray,
    true_returns: np.ndarray,
    pred_direction: np.ndarray,
    true_direction: np.ndarray,
) -> Dict[str, float]:
    """
    Comprehensive evaluation metrics for crypto return prediction.

    Computes:
        IC:   Information Coefficient (Pearson correlation)
        RIC:  Rank Information Coefficient (Spearman)
        ICIR: IC Information Ratio (IC_mean / IC_std)
        DA:   Directional Accuracy
        MSE:  Mean Squared Error
        MAE:  Mean Absolute Error
    """
    from scipy.stats import spearmanr

    metrics = {}

    # Return prediction metrics
    if len(pred_returns) > 1:
        metrics["mse"] = float(np.mean((pred_returns - true_returns) ** 2))
        metrics["mae"] = float(np.mean(np.abs(pred_returns - true_returns)))
        metrics["rmse"] = float(np.sqrt(metrics["mse"]))

        # IC (Pearson)
        if np.std(pred_returns) > 1e-10 and np.std(true_returns) > 1e-10:
            metrics["ic"] = float(np.corrcoef(pred_returns, true_returns)[0, 1])
        else:
            metrics["ic"] = 0.0

        # RIC (Spearman rank)
        try:
            ric, _ = spearmanr(pred_returns, true_returns)
            metrics["ric"] = float(ric) if not np.isnan(ric) else 0.0
        except Exception:
            metrics["ric"] = 0.0

    # Direction metrics
    metrics["direction_accuracy"] = float(np.mean(pred_direction == true_direction))

    return metrics


# ======================================================================
# End-to-End Pipeline
# ======================================================================

def build_dataloaders(
    df: pd.DataFrame,
    cfg: ModelConfig,
    target_col: str = "fwd_return",
    train_frac: float = 0.6,
    val_frac: float = 0.2,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Build train / val / test DataLoaders from a full feature DataFrame.

    Performs chronological splitting (no data leakage).

    Args:
        df: Full feature DataFrame (from FeatureEngineer.fit_transform)
        cfg: ModelConfig
        target_col: Name of the target column
        train_frac: Training set fraction
        val_frac: Validation set fraction

    Returns:
        train_loader, val_loader, test_loader
    """
    n = len(df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    logger.info(
        f"Data split: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}"
    )

    # Create datasets
    train_ds = CryptoSequenceDataset(
        train_df, target_col=target_col, seq_length=cfg.seq_length,
        direction_threshold=cfg.direction_threshold,
    )
    val_ds = CryptoSequenceDataset(
        val_df, target_col=target_col, seq_length=cfg.seq_length,
        price_tech_cols=train_ds.price_tech_cols,
        sequential_cols=train_ds.sequential_cols,
        static_cols=train_ds.static_cols,
        direction_threshold=cfg.direction_threshold,
    )
    test_ds = CryptoSequenceDataset(
        test_df, target_col=target_col, seq_length=cfg.seq_length,
        price_tech_cols=train_ds.price_tech_cols,
        sequential_cols=train_ds.sequential_cols,
        static_cols=train_ds.static_cols,
        direction_threshold=cfg.direction_threshold,
    )

    # Update config dimensions based on actual data
    cfg.price_tech_dim = len(train_ds.price_tech_cols)
    cfg.sequential_dim = len(train_ds.sequential_cols)
    cfg.static_dim = len(train_ds.static_cols)

    logger.info(
        f"Feature groups: price_tech={cfg.price_tech_dim}, "
        f"sequential={cfg.sequential_dim}, static={cfg.static_dim}"
    )

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=False, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False,
    )
    test_loader = DataLoader(
        test_ds, batch_size=cfg.batch_size, shuffle=False,
    )

    return train_loader, val_loader, test_loader


def run_pipeline(
    df: pd.DataFrame,
    target_col: str = "fwd_return",
    cfg: Optional[ModelConfig] = None,
    verbose: bool = True,
) -> Tuple[CryptoMultiStageModel, MultiStageTrainer, Dict[str, np.ndarray]]:
    """
    End-to-end pipeline: data → model → train → predict.

    Usage:
        from models.lstm_model import run_pipeline
        from models.feature_engineer import FeatureEngineer
        from models.data_loader import CryptoDataLoader

        # Load and engineer features
        loader = CryptoDataLoader("crypto_data/crypto_data.db")
        raw_df = loader.load_all()
        fe = FeatureEngineer(target_horizon=1)
        X, y = fe.fit_transform(raw_df, normalize=True)

        # Reattach target for the pipeline
        full_df = X.copy()
        full_df["fwd_return"] = y

        # Run the full pipeline
        model, trainer, predictions = run_pipeline(full_df)

    Args:
        df: Feature DataFrame with target column
        target_col: Name of target column
        cfg: Model configuration (uses defaults if None)
        verbose: Print training progress

    Returns:
        model: Trained CryptoMultiStageModel
        trainer: MultiStageTrainer with training history
        predictions: Dict of test-set predictions
    """
    if cfg is None:
        cfg = ModelConfig()

    # Setup logging
    if verbose:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(name)s] %(message)s",
            datefmt="%H:%M:%S",
        )

    logger.info("=" * 60)
    logger.info("FINA4380 — Multi-Stage Crypto Deep Learning Pipeline")
    logger.info("=" * 60)

    # Build data loaders
    train_loader, val_loader, test_loader = build_dataloaders(
        df, cfg, target_col=target_col
    )

    # Build model (dimensions set by build_dataloaders)
    model = CryptoMultiStageModel(cfg)
    logger.info(f"Model parameters: {model.count_parameters():,}")

    # Train
    trainer = MultiStageTrainer(model, cfg)
    history = trainer.train(train_loader, val_loader, verbose=verbose)

    # Predict on test set
    predictions = trainer.predict(test_loader)
    logger.info(
        f"Predictions generated: {predictions['return_mag'].shape[0]} samples"
    )

    return model, trainer, predictions


# ======================================================================
# Main — Demo with Synthetic Data
# ======================================================================

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    print("=" * 60)
    print("FINA4380 — Multi-Stage Crypto LSTM Model (Demo)")
    print("=" * 60)

    # --- Synthetic data for testing ---
    np.random.seed(42)
    N = 1000  # time-steps
    cfg = ModelConfig(
        seq_length=12,
        price_tech_dim=20,
        sequential_dim=15,
        static_dim=10,
        epochs=10,          # Short for demo
        batch_size=32,
        patience=5,
    )

    # Create synthetic feature DataFrame
    n_features = cfg.price_tech_dim + cfg.sequential_dim + cfg.static_dim
    cols = (
        [f"price_feat_{i}" for i in range(cfg.price_tech_dim)]
        + [f"seq_feat_{i}" for i in range(cfg.sequential_dim)]
        + [f"static_feat_{i}" for i in range(cfg.static_dim)]
    )
    data = np.random.randn(N, n_features).astype(np.float32) * 0.1

    # Synthetic target: slight signal from first feature + noise
    target = 0.01 * data[:, 0] + 0.005 * np.random.randn(N)

    df = pd.DataFrame(data, columns=cols)
    df["fwd_return"] = target

    # Set explicit column groups for demo
    price_cols = [f"price_feat_{i}" for i in range(cfg.price_tech_dim)]
    seq_cols = [f"seq_feat_{i}" for i in range(cfg.sequential_dim)]
    stat_cols = [f"static_feat_{i}" for i in range(cfg.static_dim)]

    # Split
    train_end = int(N * 0.6)
    val_end = int(N * 0.8)

    train_ds = CryptoSequenceDataset(
        df.iloc[:train_end], seq_length=cfg.seq_length,
        price_tech_cols=price_cols, sequential_cols=seq_cols, static_cols=stat_cols,
    )
    val_ds = CryptoSequenceDataset(
        df.iloc[train_end:val_end], seq_length=cfg.seq_length,
        price_tech_cols=price_cols, sequential_cols=seq_cols, static_cols=stat_cols,
    )
    test_ds = CryptoSequenceDataset(
        df.iloc[val_end:], seq_length=cfg.seq_length,
        price_tech_cols=price_cols, sequential_cols=seq_cols, static_cols=stat_cols,
    )

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=False, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False)

    # Build and train
    model = CryptoMultiStageModel(cfg)
    print(f"\nModel parameters: {model.count_parameters():,}")
    print(f"Feature groups: price_tech={cfg.price_tech_dim}, "
          f"sequential={cfg.sequential_dim}, static={cfg.static_dim}")

    trainer = MultiStageTrainer(model, cfg)
    history = trainer.train(train_loader, val_loader, verbose=True)

    # Predict
    preds = trainer.predict(test_loader)
    print(f"\nPrediction shapes:")
    for k, v in preds.items():
        print(f"  {k}: {v.shape}")

    print(f"\nDirection probability sample (first 5):")
    print(preds["direction_probs"][:5])
    print(f"\nReturn magnitude sample (first 10):")
    print(preds["return_mag"][:10])
    print(f"\nConfidence sample (first 10):")
    print(preds["confidence"][:10])

    print("\nDone! Model is ready for integration with data_loader and feature_engineer.")
