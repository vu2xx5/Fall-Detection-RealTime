"""
ImprovedBiLSTM architecture & checkpoint loader for fall_bilstm_v2.pt.

Reconstructs the exact neural network from the training notebook:
  - Input projection: Linear(108 -> 96) + LayerNorm(96) + GELU + Dropout(0.35)
  - Temporal encoder: 2-layer Bidirectional LSTM (hidden=96, batch_first=True, dropout=0.35)
  - Dual pooling:     Additive Tanh Attention over T + Temporal Max-Pooling -> 384-dim vector
  - Classifier head:  Linear(384 -> 96) + LayerNorm(96) + GELU + Dropout(0.35) + Linear(96 -> 1)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

EXPECTED_FEATURE_SCHEMA = (
    "xy34+confidence17+mask17+aspect+velocity34+visible+mean_conf+angle+dangle+daspect"
)


def resolve_device(preferred: str = "auto") -> torch.device:
    """Resolve optimal PyTorch execution device ('cuda', 'mps', or 'cpu')."""
    pref = (preferred or "auto").strip().lower()
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ImprovedBiLSTM(nn.Module):
    """Exact ImprovedBiLSTM architecture trained in fall_detection_v2_3datasets_colab_fixed."""

    def __init__(self, in_dim: int = 108, hidden: int = 96, dropout: float = 0.35) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden = hidden
        self.dropout = dropout

        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.lstm = nn.LSTM(
            hidden,
            hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.attn = nn.Sequential(
            nn.Linear(hidden * 2, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden * 4, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(96, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Standardized feature tensor of shape (B, T, 108).
        Returns:
            Raw logits tensor of shape (B,). Apply torch.sigmoid() for probabilities.
        """
        h, _ = self.lstm(self.proj(x))
        w = torch.softmax(self.attn(h), dim=1)
        att = (w * h).sum(1)
        pooled = torch.cat([att, h.max(1).values], dim=1)
        return self.head(pooled).squeeze(1)


@dataclass(frozen=True)
class CheckpointMetadata:
    """All metadata saved inside the fall_bilstm_v2.pt artifact."""

    mean: np.ndarray
    std: np.ndarray
    threshold: float
    seq_len: int
    frame_stride: int
    raw_dim: int
    feature_dim: int
    pose_model: str
    feature_schema: str
    cfg: dict[str, Any]
    test_metrics: dict[str, Any]


class FallBiLSTMClassifier:
    """Loads fall_bilstm_v2.pt, stores exact normalization stats, and runs batched inference."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str | torch.device = "auto",
        override_threshold: float | None = None,
        override_seq_len: int | None = None,
        override_frame_stride: int | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"BiLSTM checkpoint not found at: {self.checkpoint_path}"
            )

        self.device = (
            device if isinstance(device, torch.device) else resolve_device(device)
        )

        raw_ckpt = torch.load(
            self.checkpoint_path, map_location="cpu", weights_only=False
        )
        if not isinstance(raw_ckpt, dict) or "state_dict" not in raw_ckpt:
            raise ValueError(
                f"Invalid checkpoint format in {self.checkpoint_path}: missing 'state_dict'."
            )

        cfg = dict(raw_ckpt.get("cfg", {}))
        feature_dim = int(raw_ckpt.get("feature_dim", 108))
        raw_dim = int(raw_ckpt.get("raw_dim", 52))
        hidden = int(cfg.get("hidden", 96))
        dropout = float(cfg.get("dropout", 0.35))

        mean = np.asarray(raw_ckpt["mean"], dtype=np.float32).reshape(-1)
        std = np.asarray(raw_ckpt["std"], dtype=np.float32).reshape(-1)
        if mean.shape != (feature_dim,) or std.shape != (feature_dim,):
            raise ValueError(
                f"Expected mean/std shape ({feature_dim},), got mean={mean.shape}, std={std.shape}"
            )
        # Guard against zero division even though training added 1e-5
        std = np.maximum(std, 1e-6)

        threshold = (
            float(override_threshold)
            if override_threshold is not None
            else float(raw_ckpt.get("threshold", 0.4581))
        )
        seq_len = (
            int(override_seq_len)
            if override_seq_len is not None
            else int(raw_ckpt.get("seq_len", 30))
        )
        frame_stride = (
            int(override_frame_stride)
            if override_frame_stride is not None
            else int(raw_ckpt.get("frame_stride", 2))
        )
        pose_model = str(raw_ckpt.get("pose_model", "yolo11n-pose.pt"))
        feature_schema = str(raw_ckpt.get("feature_schema", EXPECTED_FEATURE_SCHEMA))
        test_metrics = dict(raw_ckpt.get("test_metrics", {}))

        if feature_schema != EXPECTED_FEATURE_SCHEMA:
            logger.warning(
                "Checkpoint feature_schema '%s' differs from expected '%s'",
                feature_schema,
                EXPECTED_FEATURE_SCHEMA,
            )

        self.meta = CheckpointMetadata(
            mean=mean,
            std=std,
            threshold=threshold,
            seq_len=seq_len,
            frame_stride=frame_stride,
            raw_dim=raw_dim,
            feature_dim=feature_dim,
            pose_model=pose_model,
            feature_schema=feature_schema,
            cfg=cfg,
            test_metrics=test_metrics,
        )

        self.model = ImprovedBiLSTM(
            in_dim=feature_dim,
            hidden=hidden,
            dropout=dropout,
        )
        self.model.load_state_dict(raw_ckpt["state_dict"], strict=True)
        self.model.to(self.device)
        self.model.eval()

        logger.info(
            "Loaded %s on %s | in_dim=%d hidden=%d dropout=%.2f | "
            "seq_len=%d stride=%d threshold=%.4f | pose=%s",
            self.checkpoint_path.name,
            self.device,
            feature_dim,
            hidden,
            dropout,
            seq_len,
            frame_stride,
            threshold,
            pose_model,
        )

    @torch.inference_mode()
    def predict_standardized_batch(self, x_standardized: np.ndarray) -> np.ndarray:
        """
        Run batched forward pass on standardized windows (N, seq_len, 108).

        Returns:
            1D float32 numpy array of fall probabilities in [0, 1] with shape (N,).
        """
        if len(x_standardized) == 0:
            return np.empty((0,), dtype=np.float32)
        xb = torch.from_numpy(np.ascontiguousarray(x_standardized, dtype=np.float32)).to(
            self.device
        )
        logits = self.model(xb)
        probs = torch.sigmoid(logits).detach().cpu().numpy().astype(np.float32)
        return probs.reshape(-1)
