"""Modular Fall Detection v3 training package (Directions 02 & 03)."""

from training.augmentations import (
    apply_domain_augmentation,
    aspect_kpts_to_raw52,
    project_3d_skeleton_view,
    raw52_to_aspect_kpts,
)
from training.config import AugmentationConfig, LossHNMConfig, TrainConfig, auto_tune_config_for_gpu
from training.datasets import (
    DynamicSourceHNMSampler,
    RawMemmapFallDataset,
    compute_mean_std_from_raw_chunked,
    merge_sources_to_raw_memmap,
)
from training.losses import (
    AsymmetricFocalHNMWithLogitsLoss,
    TemperatureScaler,
    choose_threshold_precision_aware,
    sweep_thresholds_by_beta,
)
from training.models import (
    MODEL_REGISTRY,
    BaseFallSequenceModel,
    build_model,
    list_registered_models,
    register_model,
)
from training.trainer import (
    ModelEMA,
    compute_metrics_dict,
    evaluate_detailed,
    evaluate_ood_with_anti_adl,
    run_multi_architecture_benchmark,
    run_multiseed_experiment,
    seed_everything,
    train_single_seed,
)

__all__ = [
    "AugmentationConfig",
    "LossHNMConfig",
    "TrainConfig",
    "auto_tune_config_for_gpu",
    "ModelEMA",
    "run_multi_architecture_benchmark",
    "MODEL_REGISTRY",
    "BaseFallSequenceModel",
    "build_model",
    "list_registered_models",
    "register_model",
    "apply_domain_augmentation",
    "raw52_to_aspect_kpts",
    "aspect_kpts_to_raw52",
    "project_3d_skeleton_view",
    "AsymmetricFocalHNMWithLogitsLoss",
    "TemperatureScaler",
    "choose_threshold_precision_aware",
    "sweep_thresholds_by_beta",
    "RawMemmapFallDataset",
    "DynamicSourceHNMSampler",
    "compute_mean_std_from_raw_chunked",
    "merge_sources_to_raw_memmap",
    "seed_everything",
    "compute_metrics_dict",
    "evaluate_detailed",
    "evaluate_ood_with_anti_adl",
    "train_single_seed",
    "run_multiseed_experiment",
]
