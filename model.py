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


# ==============================================================================
# Direction 01 SOTA Skeleton Architectures (ST-GCN & Skeleton Transformer)
# 100% ONNX opset-17 & TensorRT FP16 native; accept identical (B, T, 108) input.
# ==============================================================================

# Anatomical COCO-17 parent index for each joint (used to derive Bone Vectors inside forward)
_COCO_PARENT_IDX: tuple[int, ...] = (
    5,   # 0 Nose       -> L-Shoulder
    0,   # 1 L-Eye      -> Nose
    0,   # 2 R-Eye      -> Nose
    1,   # 3 L-Ear      -> L-Eye
    2,   # 4 R-Ear      -> R-Eye
    11,  # 5 L-Shoulder -> L-Hip
    12,  # 6 R-Shoulder -> R-Hip
    5,   # 7 L-Elbow    -> L-Shoulder
    6,   # 8 R-Elbow    -> R-Shoulder
    7,   # 9 L-Wrist    -> L-Elbow
    8,   # 10 R-Wrist   -> R-Elbow
    12,  # 11 L-Hip     -> R-Hip (pelvis bridge)
    11,  # 12 R-Hip     -> L-Hip
    11,  # 13 L-Knee    -> L-Hip
    12,  # 14 R-Knee    -> R-Hip
    13,  # 15 L-Ankle   -> L-Knee
    14,  # 16 R-Ankle   -> R-Knee
)

# Directed anatomical edges (parent -> child) for 3-partition ST-GCN adjacency
_COCO_DIRECTED_EDGES: tuple[tuple[int, int], ...] = (
    (11, 12), (5, 6), (11, 5), (12, 6),           # Torso frame
    (5, 0), (6, 0), (0, 1), (0, 2), (1, 3), (2, 4),  # Head
    (5, 7), (7, 9), (6, 8), (8, 10),              # Arms
    (11, 13), (13, 15), (12, 14), (14, 16),       # Legs
)


def _build_coco17_adjacency() -> torch.Tensor:
    """Build normalized 3-partition COCO-17 adjacency tensor `(3, 17, 17)` (self, centripetal, centrifugal)."""
    n = 17
    a_self = np.eye(n, dtype=np.float32)
    a_in = np.zeros((n, n), dtype=np.float32)
    a_out = np.zeros((n, n), dtype=np.float32)
    for parent, child in _COCO_DIRECTED_EDGES:
        a_in[parent, child] = 1.0
        a_out[child, parent] = 1.0

    def _norm(mat: np.ndarray) -> np.ndarray:
        deg = mat.sum(axis=1, keepdims=True)
        inv_d = np.where(deg > 0.0, 1.0 / np.maximum(deg, 1e-6), 0.0)
        return (mat * inv_d).astype(np.float32)

    stacked = np.stack([a_self, _norm(a_in), _norm(a_out)], axis=0)
    return torch.from_numpy(stacked)


class DropPath(nn.Module):
    """Stochastic Depth regularization for residual blocks (no-op at eval / ONNX export)."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob <= 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        rand = keep + torch.rand(shape, dtype=x.dtype, device=x.device)
        return x.div(keep) * torch.floor(rand)


class SkeletonStreamExtractor(nn.Module):
    """
    Derives Multi-Stream physical skeleton tensors directly from standardized `(B, T, 108)`:
      - `nodes`: `(B, 10, T, 17)` = [xy(2), bone_xy(2), vel(2), acc(2), conf(1), mask(1)]
      - `glob`:  `(B, T, 6)`      = [aspect, visible, mean_conf, torso_angle, dangle, daspect]
      - `flat`:  `(B, T, 176)`    = [x_108, bone_xy_34, acc_34]
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer(
            "parent_idx", torch.tensor(_COCO_PARENT_IDX, dtype=torch.long), persistent=False
        )

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_t, _ = x.shape
        xy = x[:, :, :34].reshape(bsz, seq_t, 17, 2)
        conf = x[:, :, 34:51].unsqueeze(-1)
        mask = x[:, :, 51:68].unsqueeze(-1)
        vel = x[:, :, 69:103].reshape(bsz, seq_t, 17, 2)

        # Anatomical bone vectors (joint - parent_joint) via ONNX-safe index_select
        parent_xy = torch.index_select(xy, dim=2, index=self.parent_idx)
        bone_xy = xy - parent_xy

        # 2nd-order joint acceleration d(vel)/dt via ONNX-safe slice + concat
        zero_step = torch.zeros_like(vel[:, :1, :, :])
        acc = torch.cat([zero_step, vel[:, 1:, :, :] - vel[:, :-1, :, :]], dim=1)

        # Node tensor: (B, T, 17, 10) -> (B, 10, T, 17)
        nodes = torch.cat([xy, bone_xy, vel, acc, conf, mask], dim=-1).permute(0, 3, 1, 2).contiguous()

        # Global kinematic scalars: [aspect(68), visible(103), mean_conf(104), angle(105), dangle(106), daspect(107)]
        glob = torch.cat([x[:, :, 68:69], x[:, :, 103:108]], dim=-1)

        # Enriched flat sequence: 108 + 34 (bone) + 34 (acc) = 176 channels
        flat = torch.cat(
            [x, bone_xy.reshape(bsz, seq_t, 34), acc.reshape(bsz, seq_t, 34)], dim=-1
        )
        return nodes, glob, flat


class _AdaptiveSTGCNBlock(nn.Module):
    """Adaptive Spatial Graph Conv (fixed + learnable adjacency) + Multi-Scale TCN (k=3,5,9)."""

    def __init__(
        self,
        in_c: int,
        out_c: int,
        a_fixed: torch.Tensor,
        dropout: float = 0.25,
        drop_path: float = 0.05,
    ) -> None:
        super().__init__()
        self.register_buffer("a_fixed", a_fixed.clone())
        self.a_adapt = nn.Parameter(torch.zeros_like(a_fixed))

        self.gcn_convs = nn.ModuleList(
            [nn.Conv2d(in_c, out_c, kernel_size=1, bias=False) for _ in range(3)]
        )
        self.gcn_bn = nn.BatchNorm2d(out_c)
        self.act = nn.GELU()

        # Multi-Scale Temporal Convolution (k=3, 5, 9) capturing rapid impact + full tumble
        c1 = out_c // 3
        c2 = out_c // 3
        c3 = out_c - c1 - c2
        self.tcn_b1 = nn.Conv2d(out_c, c1, kernel_size=(3, 1), padding=(1, 0), bias=False)
        self.tcn_b2 = nn.Conv2d(out_c, c2, kernel_size=(5, 1), padding=(2, 0), bias=False)
        self.tcn_b3 = nn.Conv2d(out_c, c3, kernel_size=(9, 1), padding=(4, 0), bias=False)
        self.tcn_fuse = nn.Sequential(
            nn.BatchNorm2d(out_c),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv2d(out_c, out_c, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_c),
        )
        self.residual = (
            nn.Identity()
            if in_c == out_c
            else nn.Sequential(nn.Conv2d(in_c, out_c, kernel_size=1, bias=False), nn.BatchNorm2d(out_c))
        )
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T, 17)
        a_eff = self.a_fixed + self.a_adapt  # (3, 17, 17)
        g = torch.matmul(self.gcn_convs[0](x), a_eff[0])
        g = g + torch.matmul(self.gcn_convs[1](x), a_eff[1])
        g = g + torch.matmul(self.gcn_convs[2](x), a_eff[2])
        g = self.act(self.gcn_bn(g))

        t_out = torch.cat([self.tcn_b1(g), self.tcn_b2(g), self.tcn_b3(g)], dim=1)
        t_out = self.tcn_fuse(t_out)
        return self.act(self.residual(x) + self.drop_path(t_out))


class STGCNFallNet(nn.Module):
    """
    Direction 01 SOTA Architecture A — Adaptive Multi-Scale ST-GCN (~1.3M params).

    Exploits anatomical COCO-17 graph connectivity with intrinsic Joint + Bone + Velocity +
    Acceleration streams, learnable adaptive graph residuals, multi-scale TCN (k=3,5,9),
    global kinematic fusion, and interpretable Temporal Attention + Max Pooling.
    """

    def __init__(
        self,
        in_dim: int = 108,
        hidden: int = 96,
        dropout: float = 0.30,
        drop_path: float = 0.10,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden = hidden
        self.dropout = dropout
        self.streams = SkeletonStreamExtractor()

        a_fixed = _build_coco17_adjacency()
        c0 = max(48, int(hidden))
        c1 = int(round(c0 * 1.25))
        c2 = int(round(c0 * 1.50))
        c3 = int(round(c0 * 2.00))

        self.node_stem = nn.Sequential(
            nn.BatchNorm2d(10),
            nn.Conv2d(10, c0, kernel_size=1, bias=False),
            nn.BatchNorm2d(c0),
            nn.GELU(),
        )
        dp_rates = [drop_path * i / 3.0 for i in range(4)]
        self.blocks = nn.Sequential(
            _AdaptiveSTGCNBlock(c0, c0, a_fixed, dropout=dropout * 0.7, drop_path=dp_rates[0]),
            _AdaptiveSTGCNBlock(c0, c1, a_fixed, dropout=dropout * 0.7, drop_path=dp_rates[1]),
            _AdaptiveSTGCNBlock(c1, c2, a_fixed, dropout=dropout * 0.85, drop_path=dp_rates[2]),
            _AdaptiveSTGCNBlock(c2, c3, a_fixed, dropout=dropout, drop_path=dp_rates[3]),
        )

        glob_dim = 48
        self.glob_proj = nn.Sequential(
            nn.Linear(6, glob_dim),
            nn.LayerNorm(glob_dim),
            nn.GELU(),
        )
        fused_dim = c3 * 2 + glob_dim
        self.temporal_norm = nn.LayerNorm(fused_dim)
        self.attn = nn.Sequential(
            nn.Linear(fused_dim, 96),
            nn.Tanh(),
            nn.Linear(96, 1),
        )
        self.head = nn.Sequential(
            nn.Linear(fused_dim * 2, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward_with_attention(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim == 2:
            x = x.unsqueeze(0)
        nodes, glob, _ = self.streams(x)
        h = self.blocks(self.node_stem(nodes))  # (B, c3, T, 17)
        # Spatial mean + max pooling across the 17 joints -> (B, T, 2*c3)
        h_mean = h.mean(dim=-1).transpose(1, 2)
        h_max = h.max(dim=-1).values.transpose(1, 2)
        g_emb = self.glob_proj(glob)  # (B, T, glob_dim)

        seq = self.temporal_norm(torch.cat([h_mean, h_max, g_emb], dim=-1))
        w = torch.softmax(self.attn(seq), dim=1)  # (B, T, 1)
        att = (w * seq).sum(dim=1)
        pooled = torch.cat([att, seq.max(dim=1).values], dim=1)
        logits = self.head(pooled).squeeze(1)
        return logits, w.squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_attention(x)
        return logits


class _ExplicitMultiHeadSelfAttention(nn.Module):
    """Explicit MatMul Multi-Head Self-Attention (100% ONNX opset-17 & TensorRT FP16 safe)."""

    def __init__(self, d_model: int, n_heads: int = 4, attn_dropout: float = 0.15) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = float(self.head_dim ** -0.5)

        self.qkv = nn.Linear(d_model, d_model * 3, bias=True)
        self.attn_drop = nn.Dropout(attn_dropout)
        self.out_proj = nn.Linear(d_model, d_model, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_t, d_m = x.shape
        qkv = self.qkv(x).reshape(bsz, seq_t, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, T, D_h)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(torch.softmax(scores, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().reshape(bsz, seq_t, d_m)
        return self.out_proj(out)


class _PreNormTransformerBlock(nn.Module):
    """Pre-Norm Temporal Transformer Encoder block with DropPath."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        mlp_ratio: float = 2.5,
        dropout: float = 0.25,
        drop_path: float = 0.08,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.mhsa = _ExplicitMultiHeadSelfAttention(d_model, n_heads=n_heads, attn_dropout=dropout * 0.5)
        self.drop1 = nn.Dropout(dropout)
        self.dp1 = DropPath(drop_path)

        mlp_hidden = int(round(d_model * mlp_ratio))
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, d_model),
            nn.Dropout(dropout),
        )
        self.dp2 = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.dp1(self.drop1(self.mhsa(self.norm1(x))))
        x = x + self.dp2(self.mlp(self.norm2(x)))
        return x


class SkeletonTransformerFallNet(nn.Module):
    """
    Direction 01 SOTA Architecture B — Multi-Scale Skeleton Transformer (~1.6M params).

    Combines intrinsic Joint + Bone + Velocity + Acceleration features (176 channels) through
    a dual-scale local Conv1d stem (k=3, k=5), 4 Pre-Norm Multi-Head Self-Attention layers
    comparing pre-fall / impact / post-fall states globally, and Temporal Attention + Max Pooling.
    """

    def __init__(
        self,
        in_dim: int = 108,
        hidden: int = 160,
        dropout: float = 0.30,
        n_heads: int = 4,
        num_layers: int = 4,
        drop_path: float = 0.10,
        max_len: int = 128,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        # Ensure d_model is divisible by n_heads and even for dual-scale stem
        d_model = max(64, int(round(hidden / (n_heads * 2))) * (n_heads * 2))
        self.hidden = d_model
        self.dropout = dropout
        self.streams = SkeletonStreamExtractor()

        enriched_dim = in_dim + 68  # 108 + 34 (bone) + 34 (acc) = 176
        half_d = d_model // 2
        self.in_norm = nn.LayerNorm(enriched_dim)
        self.conv_k3 = nn.Conv1d(enriched_dim, half_d, kernel_size=3, padding=1)
        self.conv_k5 = nn.Conv1d(enriched_dim, d_model - half_d, kernel_size=5, padding=2)
        self.stem_norm = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.pos_emb = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)

        dp_rates = [drop_path * i / max(num_layers - 1, 1) for i in range(num_layers)]
        self.layers = nn.ModuleList(
            [
                _PreNormTransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    mlp_ratio=2.5,
                    dropout=dropout,
                    drop_path=dp_rates[i],
                )
                for i in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.attn = nn.Sequential(
            nn.Linear(d_model, 96),
            nn.Tanh(),
            nn.Linear(96, 1),
        )
        self.head = nn.Sequential(
            nn.Linear(d_model * 2, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward_with_attention(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim == 2:
            x = x.unsqueeze(0)
        _, _, flat = self.streams(x)  # (B, T, 176)
        seq_t = flat.shape[1]
        z = self.in_norm(flat).transpose(1, 2)  # (B, 176, T)
        h = torch.cat([self.conv_k3(z), self.conv_k5(z)], dim=1).transpose(1, 2)  # (B, T, d_model)
        h = self.stem_norm(h) + self.pos_emb[:, :seq_t, :]
        for layer in self.layers:
            h = layer(h)
        h = self.final_norm(h)

        w = torch.softmax(self.attn(h), dim=1)  # (B, T, 1)
        att = (w * h).sum(dim=1)
        pooled = torch.cat([att, h.max(dim=1).values], dim=1)
        logits = self.head(pooled).squeeze(1)
        return logits, w.squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_attention(x)
        return logits


def create_sequence_model(
    model_type: str = "improved_bilstm",
    in_dim: int = 108,
    hidden: int = 96,
    dropout: float = 0.35,
    cfg: dict[str, Any] | None = None,
) -> nn.Module:
    """Instantiate any supported temporal fall architecture from checkpoint metadata."""
    key = (model_type or "improved_bilstm").strip().lower()
    extra = dict(cfg or {})
    if key in ("improved_bilstm", "bilstm"):
        return ImprovedBiLSTM(in_dim=in_dim, hidden=hidden, dropout=dropout)
    if key in ("stgcn", "st_gcn", "st-gcn"):
        return STGCNFallNet(
            in_dim=in_dim,
            hidden=int(extra.get("hidden", hidden)),
            dropout=float(extra.get("dropout", dropout)),
            drop_path=float(extra.get("drop_path", 0.10)),
        )
    if key in ("skeleton_transformer", "transformer"):
        return SkeletonTransformerFallNet(
            in_dim=in_dim,
            hidden=int(extra.get("hidden", max(hidden, 160))),
            dropout=float(extra.get("dropout", dropout)),
            n_heads=int(extra.get("n_heads", 4)),
            num_layers=int(extra.get("num_layers", 4)),
            drop_path=float(extra.get("drop_path", 0.10)),
        )
    raise ValueError(
        f"Unsupported model_type={model_type!r}. Expected 'improved_bilstm', 'stgcn', or 'skeleton_transformer'."
    )


def extract_projection_feature_weights(model: nn.Module, in_dim: int = 108) -> np.ndarray:
    """
    Extract L2 norm of each input feature column from the first input projection layer
    for <0.1ms realtime joint attribution across BiLSTM, ST-GCN, and Skeleton Transformer.
    """
    proj = getattr(model, "proj", None)
    if proj is not None and len(proj) > 0 and hasattr(proj[0], "weight"):
        w = proj[0].weight.detach().cpu().numpy().astype(np.float32)  # (hidden, in_dim)
        if w.shape[1] == in_dim:
            return np.linalg.norm(w, axis=0).astype(np.float32)
    # SkeletonTransformerFallNet: aggregate input norms from dual-scale Conv1d stem on first 108 chans
    c3 = getattr(model, "conv_k3", None)
    c5 = getattr(model, "conv_k5", None)
    if c3 is not None and c5 is not None and hasattr(c3, "weight") and hasattr(c5, "weight"):
        w3 = c3.weight.detach().cpu().numpy().astype(np.float32)[:, :in_dim, :]
        w5 = c5.weight.detach().cpu().numpy().astype(np.float32)[:, :in_dim, :]
        n3 = np.linalg.norm(w3, axis=(0, 2))
        n5 = np.linalg.norm(w5, axis=(0, 2))
        return (0.5 * (n3 + n5)).astype(np.float32)
    return np.ones((in_dim,), dtype=np.float32)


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

        if not isinstance(raw_ckpt, dict):
            raise ValueError(
                f"Invalid checkpoint format in {self.checkpoint_path}: expected a dict, "
                f"got {type(raw_ckpt).__name__}."
            )
        is_ensemble = bool(raw_ckpt.get("is_ensemble", False)) and bool(
            raw_ckpt.get("members")
        )
        if "state_dict" not in raw_ckpt and not is_ensemble:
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

            def _member_weight(m: dict[str, Any]) -> float:
                # max(nan, 1e-6) returns nan -> would poison every probability to NaN -> 0.0
                try:
                    w = float(m.get("weight", 1.0))
                except (TypeError, ValueError):
                    w = 1.0
                return max(w, 1e-6) if math.isfinite(w) else 1.0

            weight_sum = sum(_member_weight(m) for m in raw_members)
            for m_dict in raw_members:
                m_type = str(m_dict.get("model_type", model_type))
                m_cfg = dict(m_dict.get("cfg", cfg))
                m_hidden = int(m_cfg.get("hidden", hidden))
                m_dropout = float(m_cfg.get("dropout", dropout))
                m_net = create_sequence_model(
                    model_type=m_type,
                    in_dim=feature_dim,
                    hidden=m_hidden,
                    dropout=m_dropout,
                    cfg=m_cfg,
                )
                m_net.load_state_dict(m_dict["state_dict"], strict=True)
                m_net.to(self.device)
                m_net.eval()
                self.members.append(m_net)

                raw_m_mean = m_dict.get("mean")
                raw_m_std = m_dict.get("std")
                m_mean = (
                    mean
                    if raw_m_mean is None
                    else np.asarray(raw_m_mean, dtype=np.float32).reshape(-1)
                )
                m_std_raw = (
                    std
                    if raw_m_std is None
                    else np.asarray(raw_m_std, dtype=np.float32).reshape(-1)
                )
                if m_mean.shape != (feature_dim,) or m_std_raw.shape != (feature_dim,):
                    raise ValueError(
                        f"Invalid ensemble member mean/std shape in {self.checkpoint_path}: "
                        f"expected ({feature_dim},), got mean={m_mean.shape}, std={m_std_raw.shape}."
                    )
                if not np.all(np.isfinite(m_mean)) or not np.all(np.isfinite(m_std_raw)):
                    raise ValueError(
                        f"Invalid ensemble member normalization stats in {self.checkpoint_path}: "
                        "mean and std must contain only finite values."
                    )
                if np.any(m_std_raw < 0.0):
                    raise ValueError(
                        f"Invalid ensemble member normalization stats in {self.checkpoint_path}: "
                        "std must be non-negative."
                    )
                m_std = np.maximum(m_std_raw, 1e-6)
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
                self._member_weights.append(_member_weight(m_dict) / weight_sum)
            self.model = self.members[0]
        else:
            net = create_sequence_model(
                model_type=model_type,
                in_dim=feature_dim,
                hidden=hidden,
                dropout=dropout,
                cfg=cfg,
            )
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
            np.stack(
                [extract_projection_feature_weights(m, in_dim=feature_dim) for m in self.members],
                axis=0,
            ),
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
