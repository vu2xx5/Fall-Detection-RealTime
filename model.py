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
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def _safe_checkpoint_globals() -> list[Any]:
    """Allowlist minimal NumPy primitives required to load fall_bilstm_v2.pt with weights_only=True."""
    allowed: list[Any] = [np.ndarray, np.dtype]
    for mod_name in ("_core.multiarray", "core.multiarray"):
        mod: Any = np
        for attr in mod_name.split("."):
            mod = getattr(mod, attr, None)
            if mod is None:
                break
        if mod is not None:
            for sym in ("_reconstruct", "scalar"):
                obj = getattr(mod, sym, None)
                if obj is not None and obj not in allowed:
                    allowed.append(obj)
    dtypes_mod = getattr(np, "dtypes", None)
    if dtypes_mod is not None:
        for dtype_cls_name in (
            "Float32DType",
            "Float64DType",
            "Float16DType",
            "Int64DType",
            "Int32DType",
            "BoolDType",
            "UInt8DType",
        ):
            cls = getattr(dtypes_mod, dtype_cls_name, None)
            if cls is not None and cls not in allowed:
                allowed.append(cls)
    return allowed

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

    def forward_with_attention(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Standardized feature tensor of shape (B, T, 108) or unbatched (T, 108).
        Returns:
            Tuple `(logits, attn_weights)`:
              - `logits`: shape `(B,)` raw logits.
              - `attn_weights`: shape `(B, T)` temporal softmax attention weights summing to 1.
        """
        if x.ndim == 2:
            x = x.unsqueeze(0)
        h, _ = self.lstm(self.proj(x))
        w = torch.softmax(self.attn(h), dim=1)
        att = (w * h).sum(1)
        pooled = torch.cat([att, h.max(1).values], dim=1)
        logits = self.head(pooled).squeeze(1)
        return logits, w.squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Standardized feature tensor of shape (B, T, 108) or unbatched (T, 108).
        Returns:
            Raw logits tensor of shape (B,). Apply torch.sigmoid() for probabilities.
        """
        logits, _ = self.forward_with_attention(x)
        return logits


def extract_projection_feature_weights(model: nn.Module) -> np.ndarray:
    """
    Extract L2 norm of each input feature column from the first projection Linear layer
    (`proj[0].weight` of shape `(hidden, 108)`) for <0.1ms realtime joint attribution.
    """
    proj = getattr(model, "proj", None)
    if proj is not None and len(proj) > 0 and hasattr(proj[0], "weight"):
        w = proj[0].weight.detach().cpu().numpy().astype(np.float32)  # (hidden, in_dim)
        return np.linalg.norm(w, axis=0).astype(np.float32)
    return np.ones((108,), dtype=np.float32)


def compute_fast_joint_importance(
    x_standardized: np.ndarray,
    attn_weights: np.ndarray,
    proj_feature_weights: np.ndarray | None = None,
) -> np.ndarray:
    """
    Compute lightweight per-joint importance scores in `[0, 1]` with shape `(B, 17)`
    by combining temporal attention weights `(B, T)`, standardized input magnitudes
    `(B, T, 108)`, and first-layer projection weights `(108,)`.

    Runs in <0.1 ms with zero backprop and works identically across PyTorch, ONNX, and TensorRT.
    """
    arr = np.asarray(x_standardized, dtype=np.float32)
    att = np.asarray(attn_weights, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, ...]
    if att.ndim == 1:
        att = att[None, ...]

    bsz, _, fdim = arr.shape
    if bsz == 0:
        return np.empty((0, 17), dtype=np.float32)
    if fdim < 103:
        return np.zeros((bsz, 17), dtype=np.float32)

    weighted_abs = np.einsum("bt,btd->bd", np.clip(att, 0.0, 1.0), np.abs(arr))
    if proj_feature_weights is not None and len(proj_feature_weights) == fdim:
        feat_contrib = weighted_abs * np.asarray(proj_feature_weights, dtype=np.float32)[None, :]
    else:
        feat_contrib = weighted_abs

    joint_scores = np.zeros((bsz, 17), dtype=np.float32)
    # Schema: [0:34] xy (17*2), [34:51] conf (17), [51:68] mask (17), [69:103] vel (17*2)
    xy_c = feat_contrib[:, :34].reshape(bsz, 17, 2).sum(axis=2)
    conf_c = feat_contrib[:, 34:51]
    mask_c = feat_contrib[:, 51:68]
    vel_c = feat_contrib[:, 69:103].reshape(bsz, 17, 2).sum(axis=2)
    joint_scores = xy_c + conf_c + mask_c + vel_c

    max_vals = np.maximum(joint_scores.max(axis=1, keepdims=True), 1e-6)
    norm_scores = np.clip(joint_scores / max_vals, 0.0, 1.0).astype(np.float32)
    return norm_scores


@dataclass(frozen=True)
class CheckpointMetadata:
    """All metadata saved inside fall_bilstm_v2.pt / fall_bilstm_v3_*.pt artifacts."""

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
    temperature: float = 1.0
    model_type: str = "improved_bilstm"
    is_ensemble: bool = False
    num_members: int = 1


class FallBiLSTMClassifier:
    """
    Loads single (`fall_bilstm_v2.pt` / `fall_bilstm_v3_best.pt`) or multi-seed ensemble
    (`fall_bilstm_v3_ensemble.pt`) PyTorch checkpoints securely with `weights_only=True`,
    stores exact normalization stats, and runs batched inference + attention attribution.
    """

    backend_name: str = "pytorch"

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

        safe_globals = _safe_checkpoint_globals()
        if hasattr(torch.serialization, "safe_globals"):
            with torch.serialization.safe_globals(safe_globals):
                raw_ckpt = torch.load(
                    self.checkpoint_path, map_location="cpu", weights_only=True
                )
        else:
            raw_ckpt = torch.load(
                self.checkpoint_path, map_location="cpu", weights_only=True
            )

        is_ensemble = bool(raw_ckpt.get("is_ensemble", False)) and bool(
            raw_ckpt.get("members")
        )
        if not isinstance(raw_ckpt, dict) or (
            "state_dict" not in raw_ckpt and not is_ensemble
        ):
            raise ValueError(
                f"Invalid checkpoint format in {self.checkpoint_path}: missing 'state_dict'."
            )
        if "mean" not in raw_ckpt or "std" not in raw_ckpt:
            raise ValueError(
                f"Invalid checkpoint format in {self.checkpoint_path}: missing 'mean' or 'std'."
            )

        cfg = dict(raw_ckpt.get("cfg", {}))
        feature_dim = int(raw_ckpt.get("feature_dim", 108))
        raw_dim = int(raw_ckpt.get("raw_dim", 52))
        hidden = int(cfg.get("hidden", 96))
        dropout = float(cfg.get("dropout", 0.35))
        if feature_dim < 1 or raw_dim < 1 or hidden < 1:
            raise ValueError(
                f"Invalid model dimensions in {self.checkpoint_path}: "
                f"feature_dim={feature_dim}, raw_dim={raw_dim}, hidden={hidden}."
            )
        if not math.isfinite(dropout) or not (0.0 <= dropout < 1.0):
            raise ValueError(f"Invalid dropout in {self.checkpoint_path}: {dropout!r}.")

        mean = np.asarray(raw_ckpt["mean"], dtype=np.float32).reshape(-1)
        std = np.asarray(raw_ckpt["std"], dtype=np.float32).reshape(-1)
        if mean.shape != (feature_dim,) or std.shape != (feature_dim,):
            raise ValueError(
                f"Expected mean/std shape ({feature_dim},), got mean={mean.shape}, std={std.shape}"
            )
        if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std)):
            raise ValueError(
                f"Invalid checkpoint normalization stats in {self.checkpoint_path}: "
                "mean and std must contain only finite values."
            )
        if np.any(std < 0.0):
            raise ValueError(
                f"Invalid checkpoint normalization stats in {self.checkpoint_path}: "
                "std must be non-negative."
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
        temperature = float(raw_ckpt.get("temperature", 1.0))
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise ValueError(
                f"Temperature must be finite and > 0 in {self.checkpoint_path}, got {temperature!r}."
            )
        if not math.isfinite(threshold) or not (0.0 < threshold < 1.0):
            raise ValueError(
                f"Decision threshold must be finite and strictly in (0, 1), got {threshold!r}."
            )
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len!r}.")
        if frame_stride < 1:
            raise ValueError(f"frame_stride must be >= 1, got {frame_stride!r}.")
        pose_model = str(raw_ckpt.get("pose_model", "yolo11n-pose.pt"))
        feature_schema = str(raw_ckpt.get("feature_schema", EXPECTED_FEATURE_SCHEMA))
        model_type = str(raw_ckpt.get("model_type", "improved_bilstm"))
        test_metrics = dict(raw_ckpt.get("test_metrics", {}))

        if feature_schema != EXPECTED_FEATURE_SCHEMA:
            logger.warning(
                "Checkpoint feature_schema '%s' differs from expected '%s'",
                feature_schema,
                EXPECTED_FEATURE_SCHEMA,
            )

        self.members: list[nn.Module] = []
        self._member_scales: list[torch.Tensor] = []
        self._member_shifts: list[torch.Tensor] = []
        self._member_temps: list[float] = []
        self._member_weights: list[float] = []

        if is_ensemble:
            raw_members = list(raw_ckpt["members"])
            weight_sum = sum(max(float(m.get("weight", 1.0)), 1e-6) for m in raw_members)
            for m_dict in raw_members:
                m_net = ImprovedBiLSTM(in_dim=feature_dim, hidden=hidden, dropout=dropout)
                m_net.load_state_dict(m_dict["state_dict"], strict=True)
                m_net.to(self.device)
                m_net.eval()
                self.members.append(m_net)

                m_mean = np.asarray(m_dict.get("mean", mean), dtype=np.float32).reshape(-1)
                m_std = np.maximum(
                    np.asarray(m_dict.get("std", std), dtype=np.float32).reshape(-1), 1e-6
                )
                # Affine transform from reference-standardized x to member-standardized x_k:
                # x_k = x * (std / m_std) + (mean - m_mean) / m_std
                scale_k = torch.from_numpy((std / m_std).astype(np.float32)).to(self.device)
                shift_k = torch.from_numpy(((mean - m_mean) / m_std).astype(np.float32)).to(
                    self.device
                )
                self._member_scales.append(scale_k)
                self._member_shifts.append(shift_k)
                m_temp = float(m_dict.get("temperature", 1.0))
                self._member_temps.append(m_temp if (math.isfinite(m_temp) and m_temp > 0.0) else 1.0)
                self._member_weights.append(max(float(m_dict.get("weight", 1.0)), 1e-6) / weight_sum)
            self.model = self.members[0]
        else:
            net = ImprovedBiLSTM(in_dim=feature_dim, hidden=hidden, dropout=dropout)
            net.load_state_dict(raw_ckpt["state_dict"], strict=True)
            net.to(self.device)
            net.eval()
            self.model = net
            self.members = [net]
            self._member_scales = [torch.ones((feature_dim,), dtype=torch.float32, device=self.device)]
            self._member_shifts = [torch.zeros((feature_dim,), dtype=torch.float32, device=self.device)]
            self._member_temps = [temperature]
            self._member_weights = [1.0]

        self.proj_feature_weights = np.mean(
            np.stack([extract_projection_feature_weights(m) for m in self.members], axis=0),
            axis=0,
        ).astype(np.float32)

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
            temperature=temperature,
            model_type=model_type,
            is_ensemble=is_ensemble,
            num_members=len(self.members),
        )

        logger.info(
            "Loaded %s on %s | type=%s members=%d in_dim=%d hidden=%d dropout=%.2f | "
            "seq_len=%d stride=%d threshold=%.4f temp=%.3f | pose=%s",
            self.checkpoint_path.name,
            self.device,
            model_type,
            len(self.members),
            feature_dim,
            hidden,
            dropout,
            seq_len,
            frame_stride,
            threshold,
            temperature,
            pose_model,
        )

    def _prepare_batch_array(self, x_standardized: np.ndarray) -> np.ndarray:
        arr = np.asarray(x_standardized, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[None, ...]
        if arr.ndim != 3:
            raise ValueError(
                f"Expected 3D batch (N, T, {self.meta.feature_dim}) or "
                f"2D window (T, {self.meta.feature_dim}), got shape {arr.shape}."
            )
        if arr.shape[0] == 0:
            return arr
        if arr.shape[1] == 0 or arr.shape[2] != self.meta.feature_dim:
            raise ValueError(
                f"Expected window shape (N, T>=1, {self.meta.feature_dim}), got {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            logger.warning(
                "Non-finite values detected in BiLSTM input batch; sanitizing before inference."
            )
            arr = np.nan_to_num(arr, nan=0.0, posinf=10.0, neginf=-10.0)
        return np.ascontiguousarray(arr, dtype=np.float32)

    @torch.inference_mode()
    def predict_with_explanation(
        self, x_standardized: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Run batched inference returning `(probs (N,), attn_weights (N, T), joint_importance (N, 17))`.
        """
        arr = self._prepare_batch_array(x_standardized)
        if arr.shape[0] == 0:
            return (
                np.empty((0,), dtype=np.float32),
                np.empty((0, self.meta.seq_len), dtype=np.float32),
                np.empty((0, 17), dtype=np.float32),
            )

        xb = torch.from_numpy(arr).to(self.device)
        prob_accum: torch.Tensor | None = None
        attn_accum: torch.Tensor | None = None

        for net, scale_k, shift_k, temp_k, weight_k in zip(
            self.members,
            self._member_scales,
            self._member_shifts,
            self._member_temps,
            self._member_weights,
        ):
            xk = xb * scale_k + shift_k if self.meta.is_ensemble else xb
            logits_k, attn_k = net.forward_with_attention(xk)
            probs_k = torch.sigmoid(logits_k / temp_k)
            prob_accum = probs_k * weight_k if prob_accum is None else (prob_accum + probs_k * weight_k)
            attn_accum = attn_k * weight_k if attn_accum is None else (attn_accum + attn_k * weight_k)

        probs = prob_accum.detach().cpu().numpy().astype(np.float32).reshape(-1)
        attn = attn_accum.detach().cpu().numpy().astype(np.float32)
        if not np.all(np.isfinite(probs)):
            probs = np.nan_to_num(probs, nan=0.0, posinf=1.0, neginf=0.0)
        if not np.all(np.isfinite(attn)):
            attn = np.nan_to_num(attn, nan=0.0, posinf=0.0, neginf=0.0)
        probs = np.clip(probs, 0.0, 1.0).astype(np.float32)
        joint_imp = compute_fast_joint_importance(arr, attn, self.proj_feature_weights)
        return probs, attn, joint_imp

    @torch.inference_mode()
    def predict_standardized_batch(self, x_standardized: np.ndarray) -> np.ndarray:
        """
        Run batched forward pass on standardized windows (N, seq_len, 108) or single window (seq_len, 108).

        Returns:
            1D float32 numpy array of finite fall probabilities in [0, 1] with shape (N,).
        """
        arr = self._prepare_batch_array(x_standardized)
        if arr.shape[0] == 0:
            return np.empty((0,), dtype=np.float32)

        xb = torch.from_numpy(arr).to(self.device)
        if not self.meta.is_ensemble:
            logits = self.model(xb)
            probs = torch.sigmoid(logits / self._member_temps[0]).detach().cpu().numpy().astype(np.float32).reshape(-1)
        else:
            prob_accum: torch.Tensor | None = None
            for net, scale_k, shift_k, temp_k, weight_k in zip(
                self.members,
                self._member_scales,
                self._member_shifts,
                self._member_temps,
                self._member_weights,
            ):
                probs_k = torch.sigmoid(net(xb * scale_k + shift_k) / temp_k)
                prob_accum = probs_k * weight_k if prob_accum is None else (prob_accum + probs_k * weight_k)
            probs = prob_accum.detach().cpu().numpy().astype(np.float32).reshape(-1)

        if not np.all(np.isfinite(probs)):
            probs = np.nan_to_num(probs, nan=0.0, posinf=1.0, neginf=0.0)
        return np.clip(probs, 0.0, 1.0).astype(np.float32)
