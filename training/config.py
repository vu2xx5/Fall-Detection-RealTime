"""
Central configuration dataclasses for the Fall Detection v3 modular training pipeline.

Supports Direction 02 (Asymmetric Focal Loss + 2-Stage Hard Negative Mining + Source Balancing),
Direction 03 (Domain Generalization Augmentations + Multi-Seed Training/Ensemble), and
modular architecture plugging (ImprovedBiLSTM + future ST-GCN / Skeleton Transformer).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from features import FEATURE_DIM, RAW_DIM

EXPECTED_FEATURE_SCHEMA = (
    "xy34+confidence17+mask17+aspect+velocity34+visible+mean_conf+angle+dangle+daspect"
)


@dataclass
class AugmentationConfig:
    """Physically consistent 2D skeleton & temporal domain-generalization augmentations."""

    enabled: bool = True
    p_flip: float = 0.50
    p_roll: float = 0.50
    max_roll_deg: float = 18.0
    p_perspective: float = 0.50
    scale_x_range: tuple[float, float] = (0.82, 1.22)
    scale_y_range: tuple[float, float] = (0.75, 1.25)
    max_shear_x: float = 0.12
    p_speed: float = 0.50
    speed_range: tuple[float, float] = (0.70, 1.40)
    p_frame_drop: float = 0.25
    max_dropped_frames: int = 2
    p_occlusion: float = 0.50
    p_jitter: float = 0.60
    xy_jitter_std: float = 0.012
    conf_jitter_std: float = 0.04


@dataclass
class LossHNMConfig:
    """Asymmetric Binary Focal Loss + 2-Stage Hard Negative Mining + Calibration."""

    loss_type: str = "asymmetric_focal"  # "asymmetric_focal" | "focal" | "bce"
    focal_alpha: float = 0.35
    focal_gamma_pos: float = 1.5
    focal_gamma_neg: float = 2.5
    label_smoothing: float = 0.02

    # Level A: Online Hard Negative Mining (OHEM-lite inside each mini-batch)
    use_online_hnm: bool = True
    ohem_neg_top_ratio: float = 0.35
    ohem_hard_weight: float = 2.0
    ohem_easy_weight: float = 0.5

    # Level B: Epoch-Level Curriculum Hard Negative Refresh in Sampler
    use_epoch_hnm: bool = True
    hnm_start_epoch: int = 4
    hnm_refresh_every: int = 2
    hnm_prob_thresh: float = 0.25
    hnm_boost_scale: float = 3.0
    hnm_max_boost: float = 4.0

    # Calibration & Precision-aware threshold selection
    use_temperature_scaling: bool = True
    threshold_beta: float = 1.0
    min_val_event_recall: float = 0.96
    threshold_sweep_betas: tuple[float, ...] = (0.5, 1.0, 1.25, 1.5, 2.0)


@dataclass
class TrainConfig:
    """Top-level modular training configuration for Fall Detection v3."""

    # Model architecture selection (pluggable via training.models.MODEL_REGISTRY)
    model_name: str = "improved_bilstm"
    in_dim: int = FEATURE_DIM
    raw_dim: int = RAW_DIM
    seq_len: int = 30
    frame_stride: int = 2
    hidden: int = 96
    dropout: float = 0.35
    model_kwargs: dict[str, Any] = field(default_factory=dict)

    # Multi-seed & CV split control (outer_seed=42 keeps exact v2 outer test comparability)
    outer_seed: int = 42
    outer_splits: int = 5
    inner_splits: int = 5
    seeds: tuple[int, ...] = (42, 102, 202, 303, 404)

    # Optimization
    epochs: int = 45
    patience: int = 8
    batch_size: int = 64
    eval_batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-3
    grad_clip: float = 1.0
    scheduler: str = "cosine"  # "cosine" | "plateau"
    warmup_epochs: int = 2
    use_ema: bool = True
    ema_decay: float = 0.995
    use_amp: bool = True
    auto_tune_hardware: bool = False
    checkpoint_cache_dir: str | None = None
    num_workers: int = 2
    chunk_size: int = 10000

    # Source balancing (eliminates 96.42% SAFER dominance)
    use_source_balanced_sampler: bool = True
    epoch_samples: int = 100000
    target_pos_ratio: float = 0.30
    # Normalized dynamically across whichever datasets are present in training
    source_target_weights: dict[str, float] = field(
        default_factory=lambda: {
            "safer": 0.26,
            "kaggle": 0.13,
            "le2i": 0.13,
            "occu": 0.10,
            "urfd": 0.07,
            "caucafall": 0.09,
            "gmdcsa24": 0.09,
            "outdoor_street": 0.06,
            "vn_traffic": 0.07,
            "custom_vn": 0.08,
        }
    )

    pose_model: str = "yolo11s-pose.pt"
    feature_schema: str = EXPECTED_FEATURE_SCHEMA
    aug: AugmentationConfig = field(default_factory=AugmentationConfig)
    loss_hnm: LossHNMConfig = field(default_factory=LossHNMConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def auto_tune_config_for_gpu(cfg: TrainConfig) -> TrainConfig:
    """
    Adapt batch size, eval batch size, DataLoader workers, and LR to detected CUDA GPU
    (e.g. Colab Pro L4 / A100 with >=20 GB VRAM & >=8 CPU cores vs T4 with 2 cores).
    """
    import copy
    import os
    import torch

    tuned = copy.deepcopy(cfg)
    if not torch.cuda.is_available():
        return tuned

    props = torch.cuda.get_device_properties(0)
    vram_gb = float(props.total_memory) / (1024.0 ** 3)
    cpu_cnt = os.cpu_count() or 2

    if vram_gb >= 20.0 and cpu_cnt >= 6:
        # Colab Pro L4 (22.5 GB, 12 vCPU) or A100 (40/80 GB, 12 vCPU)
        if tuned.batch_size < 256:
            scale = 256.0 / max(tuned.batch_size, 1)
            tuned.batch_size = 256
            tuned.lr = min(tuned.lr * float(scale ** 0.5), 2.5e-3)
        tuned.eval_batch_size = max(tuned.eval_batch_size, 1024)
        tuned.num_workers = min(8, max(4, cpu_cnt - 2))
    elif vram_gb >= 14.0:
        # Colab T4 (15 GB, 2 vCPU)
        tuned.batch_size = max(tuned.batch_size, 128)
        tuned.eval_batch_size = max(tuned.eval_batch_size, 512)
        tuned.num_workers = min(4, max(2, cpu_cnt))
    return tuned
