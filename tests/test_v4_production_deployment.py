"""
Production Deployment QA & Gatekeeper Suite for Fall Detection v4 All-in-One (`auto`).

Covers:
  1. Real trained v4 weights (`models/v4/`): metadata sanity, PyTorch-vs-ONNX numerical parity
     (< 1e-4) across Heterogeneous 9-Member Ensemble, ST-GCN, and Skeleton Transformer, plus
     INT8 quantized ONNX inference sanity for the cleaned production inventory (ST-GCN INT8 &
     Skeleton Transformer INT8; auto-skipped gracefully if `models/v4/` is absent).
  2. All-in-One (`auto`) 2-Stage Adaptive Cascade + Auto-MPS tests:
     - Real-weight Stage-1 calm gate (`stage2_escalated_samples == 0`) vs Stage-2 escalation
       matching `fall_v4_hetero_ensemble.onnx` `< 1e-6`, plus `predict_with_explanation` parity.
     - Exact affine normalization rescaling unit test when Stage 1 & Stage 2 have distinct
       `mean`/`std`, plus edge-input sanitization.
     - Auto-MPS multi-person (`N >= 3`) batch routing (mocked + live) & runtime fallback, plus
       graceful fallback to `fall_bilstm_v2.pt` when `models/v4/` is absent (`tmp_path`).
  3. Real-pixel End-to-End `FallDetectionEngine` verification in default All-in-One mode
     (`model_profile="auto"`, `scene_mode="auto"`, `explain_hud=True`) on `rapid_fall.mp4`,
     `standing_walk.mp4` (confirming majority Stage-1 fast path), and `slow_lie_down.mp4`.
  4. Adaptive `--scene auto` guard verification: zero error/download when local env weights are
     missing, plus dynamic `auto:indoor` -> `auto:outdoor` promotion (`detect_stride 15 -> 3`,
     clutter filter active) on vehicle/hazard detection and relaxation after hold window.
  5. Runtime profile resolution & graceful fallback tests (`config.py` + `main.py` CLI).
  6. Hanoi Street ROI JSON validation (`configs/hanoi_street_roi.example.json`) via
     `outdoor_guard.ROIZoneManager`.
  7. TensorRT 10.x compatibility fix (`export_edge.py`) when `EXPLICIT_BATCH` is absent
     (plus TensorRT 8/9 backward compatibility).
  8. Multi-trial SAFER OOD evaluation fix (`training/trainer.py::evaluate_ood_with_anti_adl`)
     distinguishing multi-trial true detections from spurious alerts & pure ADL false alarms.
  9. Side-by-side comparison CLI smoke test (`scripts/compare_v2_vs_v4_video.py`) via subprocess
     covering `legacy-v2,auto,accurate,fast` with JSON `cascade_stats` & rendered MP4 output.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
import torch

import config as cfg_mod
import edge_runtime as er_mod
import export_edge
import main as main_mod
from config import (
    DEFAULT_MODEL_PROFILE,
    LEGACY_V2_CHECKPOINT_PATH,
    MODEL_PROFILES,
    SystemConfig,
    resolve_default_checkpoint,
)
from conftest import ROOT_DIR, StubBiLSTMClassifier, bbox_from_kpts, build_real_pixel_video, make_pose
from edge_runtime import (
    AdaptiveCascadeFallClassifier,
    OnnxFallClassifier,
    load_all_in_one_classifier,
    load_fall_classifier,
)
from features import FEATURE_DIM, build_features, normalize_frame, standardize_features
from main import FallDetectionEngine, describe_classifier, parse_args
from model import CheckpointMetadata, FallBiLSTMClassifier
from outdoor_guard import (
    HeavySceneGuard,
    ROIZoneManager,
    TrackedObstacle,
    compute_fps_normalized_stride,
    find_local_env_weights,
    has_local_env_weights,
    has_outdoor_traffic_or_hazard,
)
from stream_loader import VideoStreamReader
from training.trainer import evaluate_ood_with_anti_adl

MODELS_V4_DIR = ROOT_DIR / "models" / "v4"
YOLO11N_WEIGHTS = ROOT_DIR / "yolo11n-pose.pt"

_V4_CORE_FILES = (
    MODELS_V4_DIR / "fall_v4_hetero_ensemble.pt",
    MODELS_V4_DIR / "fall_v4_hetero_ensemble.onnx",
    MODELS_V4_DIR / "fall_stgcn_v4_best.pt",
    MODELS_V4_DIR / "fall_stgcn_v4_best.onnx",
    MODELS_V4_DIR / "fall_skeleton_transformer_v4_best.pt",
    MODELS_V4_DIR / "fall_skeleton_transformer_v4_best.onnx",
)
HAS_V4_WEIGHTS = MODELS_V4_DIR.is_dir() and all(p.is_file() for p in _V4_CORE_FILES)
HAS_YOLO11N = YOLO11N_WEIGHTS.is_file()

skip_if_no_v4 = pytest.mark.skipif(
    not HAS_V4_WEIGHTS,
    reason="Real trained v4 weights not present under models/v4/ (gitignored; download from Drive).",
)
skip_if_no_v4_or_yolo = pytest.mark.skipif(
    not (HAS_V4_WEIGHTS and HAS_YOLO11N),
    reason="Requires models/v4/ trained weights and yolo11n-pose.pt for real-pixel E2E check.",
)


def _make_realistic_standardized_batch(
    mean: np.ndarray,
    std: np.ndarray,
    seed: int = 2026,
) -> np.ndarray:
    """Build a 4-window batch mixing realistic pose trajectories (fall + ADL) and Gaussian probes."""
    raw_windows = []

    # Window 0: Rapid fall trajectory (standing -> 85 deg horizontal)
    seq_fall = []
    for t in range(30):
        prog = float(np.clip((t - 8) / 10.0, 0.0, 1.0))
        seq_fall.append(normalize_frame(make_pose(tilt_deg=85.0 * prog)))
    raw_windows.append(np.stack(seq_fall, axis=0))

    # Window 1: Upright walking / slight knee bend ADL
    seq_walk = []
    for t in range(30):
        seq_walk.append(
            normalize_frame(
                make_pose(
                    tilt_deg=0.0,
                    knee_bend=0.35 * float(np.sin(np.pi * t / 29.0)),
                    cx=280.0 + 3.0 * t,
                )
            )
        )
    raw_windows.append(np.stack(seq_walk, axis=0))

    # Window 2: Deep waist bend (hard ADL)
    seq_bend = []
    for t in range(30):
        bend_p = float(np.sin(np.pi * t / 29.0))
        seq_bend.append(normalize_frame(make_pose(waist_bend_deg=70.0 * bend_p)))
    raw_windows.append(np.stack(seq_bend, axis=0))

    raw_np = np.stack(raw_windows, axis=0).astype(np.float32)  # (3, 30, 52)
    feats = build_features(raw_np)  # (3, 30, 108)
    std_feats = standardize_features(feats, mean, std)

    rng = np.random.default_rng(seed)
    noise_win = rng.normal(0.0, 0.5, size=(1, 30, FEATURE_DIM)).astype(np.float32)
    return np.concatenate([std_feats, noise_win], axis=0).astype(np.float32)


# ==============================================================================
# 1. Real Trained v4 Weights & PyTorch-vs-ONNX Parity (+ INT8 Sanity)
# ==============================================================================


@skip_if_no_v4
@pytest.mark.parametrize(
    ("stem", "expected_model_type", "expected_members"),
    [
        ("fall_v4_hetero_ensemble", "heterogeneous_ensemble", 9),
        ("fall_stgcn_v4_best", "stgcn", 1),
        ("fall_skeleton_transformer_v4_best", "skeleton_transformer", 1),
    ],
)
def test_real_v4_weights_pytorch_vs_onnx_parity(
    stem: str,
    expected_model_type: str,
    expected_members: int,
) -> None:
    pt_path = MODELS_V4_DIR / f"{stem}.pt"
    onnx_path = MODELS_V4_DIR / f"{stem}.onnx"

    clf_pt = FallBiLSTMClassifier(pt_path, device="cpu")
    clf_ox = load_fall_classifier(onnx_path, device="cpu", backend="onnx")

    assert isinstance(clf_ox, OnnxFallClassifier)
    assert clf_pt.meta.model_type == expected_model_type
    assert clf_ox.meta.model_type == expected_model_type
    assert clf_pt.meta.num_members == expected_members
    assert clf_ox.meta.num_members == expected_members
    assert clf_pt.meta.seq_len == 30 and clf_ox.meta.seq_len == 30
    assert clf_pt.meta.frame_stride == 2 and clf_ox.meta.frame_stride == 2
    assert clf_pt.meta.feature_dim == FEATURE_DIM and clf_ox.meta.feature_dim == FEATURE_DIM
    assert clf_pt.meta.threshold == pytest.approx(clf_ox.meta.threshold, abs=1e-6)
    assert 0.0 < clf_pt.meta.threshold < 1.0

    x_batch = _make_realistic_standardized_batch(clf_pt.meta.mean, clf_pt.meta.std)

    for bs in (1, 4):
        xb = x_batch[:bs]
        p_pt = clf_pt.predict_standardized_batch(xb)
        p_ox = clf_ox.predict_standardized_batch(xb)
        assert p_pt.shape == (bs,) and p_ox.shape == (bs,)
        assert np.all(np.isfinite(p_pt)) and np.all((p_pt >= 0.0) & (p_pt <= 1.0))
        assert np.all(np.isfinite(p_ox)) and np.all((p_ox >= 0.0) & (p_ox <= 1.0))

        max_prob_diff = float(np.max(np.abs(p_pt - p_ox)))
        assert max_prob_diff < 1e-4, (
            f"{stem} (batch={bs}) PyTorch vs ONNX prob diff {max_prob_diff:.2e} >= 1e-4"
        )

        pe_pt, attn_pt, j_pt = clf_pt.predict_with_explanation(xb)
        pe_ox, attn_ox, j_ox = clf_ox.predict_with_explanation(xb)
        assert pe_pt.shape == (bs,) and pe_ox.shape == (bs,)
        assert attn_pt.shape == (bs, 30) and attn_ox.shape == (bs, 30)
        assert j_pt.shape == (bs, 17) and j_ox.shape == (bs, 17)
        assert float(np.max(np.abs(pe_pt - pe_ox))) < 1e-4
        assert float(np.max(np.abs(attn_pt - attn_ox))) < 1e-4
        assert float(np.max(np.abs(j_pt - j_ox))) < 1e-4


@skip_if_no_v4
def test_real_v4_int8_onnx_inference_sanity() -> None:
    int8_models = [
        MODELS_V4_DIR / "fall_stgcn_v4_best_int8.onnx",
        MODELS_V4_DIR / "fall_skeleton_transformer_v4_best_int8.onnx",
    ]
    existing_int8 = [p for p in int8_models if p.is_file()]
    assert len(existing_int8) == len(int8_models), (
        f"Expected cleaned INT8 ONNX models {[p.name for p in int8_models]} in models/v4/, "
        f"found {[p.name for p in existing_int8]}"
    )

    for int8_path in existing_int8:
        clf_int8 = load_fall_classifier(int8_path, device="cpu", backend="onnx")
        assert isinstance(clf_int8, OnnxFallClassifier)
        assert 0.0 < clf_int8.meta.threshold < 1.0

        xb = _make_realistic_standardized_batch(clf_int8.meta.mean, clf_int8.meta.std)
        probs = clf_int8.predict_standardized_batch(xb)
        pe, attn, joints = clf_int8.predict_with_explanation(xb)

        assert probs.shape == (4,)
        assert np.all(np.isfinite(probs)) and np.all((probs >= 0.0) & (probs <= 1.0))
        assert np.allclose(probs, pe, atol=1e-5)
        assert attn.shape == (4, 30) and np.all(np.isfinite(attn))
        assert joints.shape == (4, 17) and np.all(np.isfinite(joints))

        # Rapid fall window (idx 0) should score strictly higher than calm upright walk (idx 1)
        assert float(probs[0]) > float(probs[1]), (
            f"INT8 sanity check failed for {int8_path.name}: "
            f"fall={probs[0]:.4f} <= walk={probs[1]:.4f}"
        )


# ==============================================================================
# 2. All-in-One (`auto`) Adaptive Cascade + Auto-MPS + Fallback Tests
# ==============================================================================


class _RecordingStubClassifier:
    """Minimal recording stub adhering to the FallClassifier contract for unit tests."""

    def __init__(
        self,
        *,
        mean: np.ndarray,
        std: np.ndarray,
        prob_value: float = 0.10,
        backend_name: str = "onnx",
        model_type: str = "stgcn",
        num_members: int = 1,
        threshold: float = 0.5582,
        checkpoint_path: str | Path = "stub.onnx",
        fail_on_call: bool = False,
    ) -> None:
        self.meta = CheckpointMetadata(
            mean=np.asarray(mean, dtype=np.float32),
            std=np.asarray(std, dtype=np.float32),
            threshold=float(threshold),
            seq_len=30,
            frame_stride=2,
            raw_dim=52,
            feature_dim=FEATURE_DIM,
            pose_model="yolo11n-pose.pt",
            feature_schema="v4_test",
            cfg={},
            test_metrics={},
            temperature=1.0,
            model_type=model_type,
            is_ensemble=num_members > 1,
            num_members=num_members,
        )
        self.backend_name = backend_name
        self.device = torch.device("cpu")
        self.checkpoint_path = Path(checkpoint_path)
        self.active_providers = ["CPUExecutionProvider"]
        self.proj_feature_weights = np.ones((FEATURE_DIM,), dtype=np.float32)
        self._prob_value = float(prob_value)
        self._fail_on_call = bool(fail_on_call)
        self.seen_batches: list[np.ndarray] = []
        self.explain_batches: list[np.ndarray] = []

    def predict_standardized_batch(self, x_standardized: np.ndarray) -> np.ndarray:
        arr = np.asarray(x_standardized, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[None, ...]
        self.seen_batches.append(arr.copy())
        if self._fail_on_call:
            raise RuntimeError("simulated MPS inference failure")
        return np.full((arr.shape[0],), self._prob_value, dtype=np.float32)

    def predict_with_explanation(
        self, x_standardized: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        arr = np.asarray(x_standardized, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[None, ...]
        self.explain_batches.append(arr.copy())
        if self._fail_on_call:
            raise RuntimeError("simulated MPS explain failure")
        bsz, seq_t = arr.shape[0], arr.shape[1]
        probs = np.full((bsz,), self._prob_value, dtype=np.float32)
        attn = np.full((bsz, seq_t), 1.0 / max(seq_t, 1), dtype=np.float32)
        joints = np.full((bsz, 17), self._prob_value, dtype=np.float32)
        return probs, attn, joints


@skip_if_no_v4
def test_adaptive_cascade_real_weights_stage_routing_parity_and_explain() -> None:
    cascade = load_all_in_one_classifier(device="cpu", backend="onnx")
    assert isinstance(cascade, AdaptiveCascadeFallClassifier)
    assert cascade.backend_name == "cascade-onnx"
    assert cascade.meta.model_type == "heterogeneous_ensemble"
    assert cascade.meta.num_members == 9
    assert cascade.meta.threshold == pytest.approx(0.5582, abs=1e-3)

    clf_acc = load_fall_classifier(
        MODELS_V4_DIR / "fall_v4_hetero_ensemble.onnx", device="cpu", backend="onnx"
    )
    x_batch = _make_realistic_standardized_batch(cascade.meta.mean, cascade.meta.std)

    # 1. Calm upright walking window (idx 1) must stay on Stage-1 fast path only
    x_walk = x_batch[1:2]
    p_walk = cascade.predict_standardized_batch(x_walk)
    st_walk = cascade.cascade_stats()
    assert p_walk.shape == (1,) and np.isfinite(p_walk[0])
    assert float(p_walk[0]) < cascade.gate_threshold
    assert st_walk["total_samples"] == 1
    assert st_walk["stage1_only_samples"] == 1
    assert st_walk["stage2_escalated_samples"] == 0
    assert st_walk["escalation_rate"] == pytest.approx(0.0)

    # 2. Fall-like window (idx 0) must escalate to Stage-2 and match standalone ensemble < 1e-6
    cascade.reset_cascade_stats()
    x_fall = x_batch[0:1]
    p_fall = cascade.predict_standardized_batch(x_fall)
    p_acc_fall = clf_acc.predict_standardized_batch(x_fall)
    st_fall = cascade.cascade_stats()
    assert st_fall["total_samples"] == 1
    assert st_fall["stage1_only_samples"] == 0
    assert st_fall["stage2_escalated_samples"] == 1
    assert st_fall["escalation_rate"] == pytest.approx(1.0)
    assert float(np.max(np.abs(p_fall - p_acc_fall))) < 1e-6

    # 3. predict_with_explanation on full 4-window batch: shapes, finiteness & Stage-2 parity
    cascade.reset_cascade_stats()
    pe, attn, joints = cascade.predict_with_explanation(x_batch)
    pe_acc, attn_acc, joints_acc = clf_acc.predict_with_explanation(x_fall)
    st_mix = cascade.cascade_stats()
    assert pe.shape == (4,) and np.all(np.isfinite(pe)) and np.all((pe >= 0.0) & (pe <= 1.0))
    assert attn.shape == (4, 30) and np.all(np.isfinite(attn))
    assert joints.shape == (4, 17) and np.all(np.isfinite(joints))
    assert st_mix["total_samples"] == 4
    assert st_mix["stage1_only_samples"] >= 1
    assert st_mix["stage2_escalated_samples"] >= 1
    assert float(np.max(np.abs(pe[0:1] - pe_acc))) < 1e-6
    assert float(np.max(np.abs(attn[0:1] - attn_acc))) < 1e-6
    assert float(np.max(np.abs(joints[0:1] - joints_acc))) < 1e-6


def test_adaptive_cascade_exact_affine_normalization_rescaling_and_edge_inputs() -> None:
    rng = np.random.default_rng(77)
    fast_mean = rng.uniform(-3.0, 3.0, size=(FEATURE_DIM,)).astype(np.float32)
    fast_std = rng.uniform(0.25, 2.5, size=(FEATURE_DIM,)).astype(np.float32)
    acc_mean = rng.uniform(-3.0, 3.0, size=(FEATURE_DIM,)).astype(np.float32)
    acc_std = rng.uniform(0.25, 2.5, size=(FEATURE_DIM,)).astype(np.float32)

    fast_stub = _RecordingStubClassifier(mean=fast_mean, std=fast_std, prob_value=0.05)
    acc_stub = _RecordingStubClassifier(
        mean=acc_mean, std=acc_std, prob_value=0.91, model_type="heterogeneous_ensemble", num_members=9
    )
    cascade = AdaptiveCascadeFallClassifier(
        fast_clf=fast_stub,
        accurate_clf=acc_stub,
        gate_threshold=0.20,
        allow_mps=False,
    )
    assert cascade._needs_fast_rescale is True

    x_raw = rng.normal(1.5, 2.0, size=(2, 30, FEATURE_DIM)).astype(np.float32)
    x_acc = standardize_features(x_raw, acc_mean, acc_std)
    expected_x_fast = standardize_features(x_raw, fast_mean, fast_std)

    probs = cascade.predict_standardized_batch(x_acc)
    assert probs.shape == (2,) and np.allclose(probs, 0.05)
    assert len(fast_stub.seen_batches) == 1
    assert len(acc_stub.seen_batches) == 0
    assert float(np.max(np.abs(fast_stub.seen_batches[0] - expected_x_fast))) < 1e-5

    pe, attn, joints = cascade.predict_with_explanation(x_acc)
    assert pe.shape == (2,) and attn.shape == (2, 30) and joints.shape == (2, 17)
    assert len(fast_stub.explain_batches) == 1
    assert float(np.max(np.abs(fast_stub.explain_batches[0] - expected_x_fast))) < 1e-5

    # Identical mean/std disables unnecessary rescaling
    same_fast = _RecordingStubClassifier(mean=acc_mean, std=acc_std, prob_value=0.05)
    same_cascade = AdaptiveCascadeFallClassifier(
        fast_clf=same_fast, accurate_clf=acc_stub, gate_threshold=0.20, allow_mps=False
    )
    assert same_cascade._needs_fast_rescale is False

    # Empty batch, 2D single-window promotion, and NaN/Inf sanitization
    empty_p = cascade.predict_standardized_batch(np.empty((0, 30, FEATURE_DIM), dtype=np.float32))
    assert empty_p.shape == (0,)
    ep, ea, ej = cascade.predict_with_explanation(np.empty((0, 30, FEATURE_DIM), dtype=np.float32))
    assert ep.shape == (0,) and ea.shape == (0, 30) and ej.shape == (0, 17)

    p_2d = cascade.predict_standardized_batch(x_acc[0])
    assert p_2d.shape == (1,) and np.isfinite(p_2d[0])

    x_bad = x_acc.copy()
    x_bad[0, 3, 5] = np.nan
    x_bad[1, 7, 9] = np.inf
    p_bad = cascade.predict_standardized_batch(x_bad)
    assert p_bad.shape == (2,) and np.all(np.isfinite(p_bad))


def test_adaptive_cascade_auto_mps_multi_person_routing_and_error_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mean = np.zeros((FEATURE_DIM,), dtype=np.float32)
    std = np.ones((FEATURE_DIM,), dtype=np.float32)
    fake_mps_pt = tmp_path / "fall_v4_hetero_ensemble.pt"
    fake_mps_pt.write_bytes(b"mps-stub")

    fast_stub = _RecordingStubClassifier(mean=mean, std=std, prob_value=0.80)
    acc_stub = _RecordingStubClassifier(
        mean=mean, std=std, prob_value=0.77, model_type="heterogeneous_ensemble", num_members=9
    )
    mps_stub = _RecordingStubClassifier(
        mean=mean, std=std, prob_value=0.79, backend_name="pytorch", model_type="heterogeneous_ensemble", num_members=9
    )
    mps_init_calls: list[dict] = []

    def _fake_mps_ctor(**kwargs):
        mps_init_calls.append(kwargs)
        return mps_stub

    monkeypatch.setattr(er_mod, "_mps_available", lambda: True)
    monkeypatch.setattr(er_mod, "FallBiLSTMClassifier", _fake_mps_ctor)

    cascade = AdaptiveCascadeFallClassifier(
        fast_clf=fast_stub,
        accurate_clf=acc_stub,
        gate_threshold=0.20,
        mps_batch_threshold=3,
        accurate_mps_path=fake_mps_pt,
        allow_mps=True,
    )

    x4 = np.zeros((4, 30, FEATURE_DIM), dtype=np.float32)

    # N=1 and N=2 (< 3) stay on CPU ONNX Stage 2; MPS must NOT load yet
    p1 = cascade.predict_standardized_batch(x4[:1])
    p2 = cascade.predict_standardized_batch(x4[:2])
    assert np.allclose(p1, 0.77) and np.allclose(p2, 0.77)
    assert len(mps_init_calls) == 0
    assert cascade.backend_name == "cascade-onnx"
    assert cascade.cascade_stats()["mps_loaded"] is False
    assert cascade.cascade_stats()["mps_batch_calls"] == 0

    # N=3 triggers lazy MPS load ONCE and routes Stage 2 to MPS
    p3 = cascade.predict_standardized_batch(x4[:3])
    assert np.allclose(p3, 0.79)
    assert len(mps_init_calls) == 1
    assert mps_init_calls[0]["device"] == "mps"
    assert cascade.backend_name == "cascade-onnx+mps"
    assert cascade.cascade_stats()["mps_loaded"] is True
    assert cascade.cascade_stats()["mps_batch_calls"] == 1

    # N=4 via predict_with_explanation reuses the same MPS instance
    pe4, attn4, j4 = cascade.predict_with_explanation(x4)
    assert np.allclose(pe4, 0.79)
    assert attn4.shape == (4, 30) and j4.shape == (4, 17)
    assert len(mps_init_calls) == 1
    assert cascade.cascade_stats()["mps_batch_calls"] == 2

    # If MPS fails at runtime, seamlessly fall back to Stage-2 ONNX without crashing
    mps_stub._fail_on_call = True
    p_fallback = cascade.predict_standardized_batch(x4[:3])
    assert np.allclose(p_fallback, 0.77)
    assert cascade.backend_name == "cascade-onnx"
    assert cascade.cascade_stats()["mps_loaded"] is False

    # allow_mps=False (e.g. --device cpu) never loads MPS even for N >= 3
    mps_init_calls.clear()
    cpu_only = AdaptiveCascadeFallClassifier(
        fast_clf=_RecordingStubClassifier(mean=mean, std=std, prob_value=0.80),
        accurate_clf=_RecordingStubClassifier(mean=mean, std=std, prob_value=0.77),
        gate_threshold=0.20,
        mps_batch_threshold=3,
        accurate_mps_path=fake_mps_pt,
        allow_mps=False,
    )
    p_cpu = cpu_only.predict_standardized_batch(x4)
    assert np.allclose(p_cpu, 0.77)
    assert len(mps_init_calls) == 0
    assert cpu_only.cascade_stats()["mps_loaded"] is False


@skip_if_no_v4
@pytest.mark.skipif(
    not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
    reason="Requires Apple Silicon MPS for live Auto-MPS routing test.",
)
def test_adaptive_cascade_auto_mps_live_batch_routing() -> None:
    cascade = load_all_in_one_classifier(device="auto", backend="onnx", mps_batch_threshold=3)
    assert isinstance(cascade, AdaptiveCascadeFallClassifier)
    clf_acc = load_fall_classifier(
        MODELS_V4_DIR / "fall_v4_hetero_ensemble.onnx", device="cpu", backend="onnx"
    )
    x_fall_one = _make_realistic_standardized_batch(cascade.meta.mean, cascade.meta.std)[0:1]
    x_fall_3 = np.repeat(x_fall_one, 3, axis=0)

    p_mps = cascade.predict_standardized_batch(x_fall_3)
    p_onnx = clf_acc.predict_standardized_batch(x_fall_3)
    stats = cascade.cascade_stats()

    assert cascade.backend_name == "cascade-onnx+mps"
    assert stats["mps_loaded"] is True
    assert stats["mps_batch_calls"] == 1
    assert stats["stage2_escalated_samples"] == 3
    assert float(np.max(np.abs(p_mps - p_onnx))) < 1e-4


def test_load_all_in_one_classifier_graceful_fallback_without_v4_weights(tmp_path: Path) -> None:
    v2_src = ROOT_DIR / "fall_bilstm_v2.pt"
    assert v2_src.is_file(), "Expected tracked fall_bilstm_v2.pt at repo root"
    v2_copy = tmp_path / "fall_bilstm_v2.pt"
    shutil.copy2(v2_src, v2_copy)

    x_zero = np.zeros((2, 30, FEATURE_DIM), dtype=np.float32)
    for req_backend in ("auto", "onnx", "pytorch"):
        clf = load_all_in_one_classifier(device="cpu", backend=req_backend, base_dir=tmp_path)
        assert isinstance(clf, FallBiLSTMClassifier)
        assert not isinstance(clf, AdaptiveCascadeFallClassifier)
        assert clf.checkpoint_path == v2_copy
        probs = clf.predict_standardized_batch(x_zero)
        assert probs.shape == (2,) and np.all(np.isfinite(probs))
        assert np.all((probs >= 0.0) & (probs <= 1.0))


# ==============================================================================
# 3. Real-Pixel End-to-End FallDetectionEngine Verification (All-in-One `auto`)
# ==============================================================================


@skip_if_no_v4_or_yolo
def test_e2e_real_pixel_videos_with_default_all_in_one_auto_mode(tmp_path: Path) -> None:
    default_cfg = SystemConfig()
    assert default_cfg.bilstm.model_profile == DEFAULT_MODEL_PROFILE == "auto"
    assert default_cfg.outdoor.scene_mode == "auto"
    assert Path(default_cfg.bilstm.checkpoint_path).name == "fall_v4_hetero_ensemble.onnx"
    assert Path(resolve_default_checkpoint("auto", backend="onnx")).name == "fall_v4_hetero_ensemble.onnx"

    rapid_mp4 = build_real_pixel_video(tmp_path / "rapid_fall.mp4", mode="rapid_fall")
    walk_mp4 = build_real_pixel_video(tmp_path / "standing_walk.mp4", mode="standing_walk")
    slow_mp4 = build_real_pixel_video(tmp_path / "slow_lie_down.mp4", mode="slow_lie_down")

    def _run_engine(video_path: Path) -> tuple[dict, dict]:
        cfg = SystemConfig(source=str(video_path), device="cpu")
        cfg.pose.yolo_weights = str(YOLO11N_WEIGHTS)
        cfg.display.show_window = False
        cfg.display.explain_hud = True
        cfg.telegram.enabled = False
        cfg.telegram.save_snapshots_dir = None
        engine = FallDetectionEngine(cfg)
        assert isinstance(engine.classifier, AdaptiveCascadeFallClassifier)
        assert engine.classifier.cascade_stats()["total_samples"] == 0, (
            "Warmup pass must not pollute cascade_stats() before run()"
        )
        assert engine.backend_name == "cascade-onnx"
        assert engine.model_profile == "auto (all-in-one)"
        assert engine.effective_scene_label == "auto:indoor"
        assert "auto (all-in-one)" in engine.classifier_summary
        assert "stgcn(gate>=0.20)" in engine.classifier_summary
        assert "fall_v4_hetero_ensemble.onnx" in engine.classifier_summary
        summary = engine.run()
        return summary, engine.classifier.cascade_stats()

    res_fall, stats_fall = _run_engine(rapid_mp4)
    res_walk, stats_walk = _run_engine(walk_mp4)
    res_slow, stats_slow = _run_engine(slow_mp4)

    assert res_fall["falls_confirmed"] >= 1, f"Expected >= 1 alert on rapid_fall, got {res_fall}"
    assert stats_fall["stage2_escalated_samples"] >= 1, (
        f"Expected rapid_fall to escalate to Stage 2, got {stats_fall}"
    )

    assert res_walk["falls_confirmed"] == 0, f"Expected 0 alerts on standing_walk, got {res_walk}"
    assert stats_walk["total_samples"] >= 1, f"Expected inference windows on standing_walk, got {stats_walk}"
    assert stats_walk["stage1_only_samples"] > stats_walk["stage2_escalated_samples"], (
        f"Expected majority Stage-1 fast path on standing_walk, got {stats_walk}"
    )
    assert stats_walk["escalation_rate"] < 0.25, (
        f"Unexpectedly high Stage-2 escalation on standing_walk: {stats_walk}"
    )

    assert res_slow["falls_confirmed"] == 0, f"Expected 0 alerts on slow_lie_down, got {res_slow}"
    assert stats_slow["total_samples"] >= 1


# ==============================================================================
# 4. Adaptive `--scene auto` Guard Tests (Zero Download & Dynamic Promotion)
# ==============================================================================


def test_scene_auto_missing_env_weights_skips_download_cleanly(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    missing_primary = str(tmp_path / "missing_yoloe_11l_seg.pt")
    missing_fallback = str(tmp_path / "missing_yolo11l_seg.pt")
    assert has_local_env_weights(missing_primary, missing_fallback, base_dir=tmp_path) is False

    present_file = tmp_path / "present_yolo11l_seg.pt"
    present_file.write_bytes(b"stub")
    assert has_local_env_weights(missing_primary, present_file.name, base_dir=tmp_path) is True

    mean = np.zeros((FEATURE_DIM,), dtype=np.float32)
    std = np.ones((FEATURE_DIM,), dtype=np.float32)
    stub_clf = _RecordingStubClassifier(mean=mean, std=std, prob_value=0.05)

    cfg = SystemConfig(source=str(tmp_path / "dummy.mp4"), device="cpu")
    cfg.outdoor.scene_mode = "auto"
    cfg.outdoor.enable_env_model = True
    cfg.outdoor.env_model_weights = missing_primary
    cfg.outdoor.env_fallback_weights = missing_fallback
    cfg.outdoor.auto_env_light_weights = str(tmp_path / "missing_yolo11s_seg.pt")
    cfg.outdoor.roi_config_path = None
    cfg.display.show_window = False
    cfg.telegram.enabled = False
    cfg.telegram.save_snapshots_dir = None

    orig_find_local = main_mod.find_local_env_weights
    empty_lookup_dir = tmp_path / "empty_env_root"
    empty_lookup_dir.mkdir()

    with (
        caplog.at_level(logging.INFO),
        patch("main.load_all_in_one_classifier", return_value=stub_clf),
        patch("main.YOLO", return_value=MagicMock()),
        patch(
            "main.find_local_env_weights",
            side_effect=lambda *args, **kwargs: orig_find_local(
                *args, base_dir=empty_lookup_dir, **kwargs
            ),
        ),
        patch("main.HeavySceneGuard") as mock_guard_cls,
    ):
        engine = FallDetectionEngine(cfg)
        try:
            assert engine.scene_guard is None
            assert engine.effective_scene_label == "auto:indoor"
            mock_guard_cls.assert_not_called()
        finally:
            engine.alerter.close()

    assert "without downloading heavy scene model" in caplog.text


def test_find_local_env_weights_priority_and_empty_dir(tmp_path: Path) -> None:
    # 1. Empty directory -> None (zero downloads)
    assert (
        find_local_env_weights(
            "yoloe-11l-seg.pt",
            "yolo11l-seg.pt",
            extra_candidates=("yolo11s-seg.pt", "yolo11n-seg.pt"),
            base_dir=tmp_path,
        )
        is None
    )

    # 2. Only yolo11n-seg.pt present -> finds yolo11n-seg.pt
    n_seg = tmp_path / "yolo11n-seg.pt"
    n_seg.write_bytes(b"n-seg")
    assert Path(
        find_local_env_weights("yoloe-11l-seg.pt", "yolo11l-seg.pt", base_dir=tmp_path) or ""
    ) == n_seg

    # 3. Adding yolo11s-seg.pt -> prefers yolo11s-seg.pt over yolo11n-seg.pt
    s_seg = tmp_path / "yolo11s-seg.pt"
    s_seg.write_bytes(b"s-seg")
    assert Path(
        find_local_env_weights("yoloe-11l-seg.pt", "yolo11l-seg.pt", base_dir=tmp_path) or ""
    ) == s_seg
    # Backward compat: has_local_env_weights only checks (weights, fallback_weights)
    assert has_local_env_weights("yoloe-11l-seg.pt", "yolo11l-seg.pt", base_dir=tmp_path) is False

    # 4. Adding yolo11l-seg.pt -> prefers yolo11l-seg.pt > yolo11s-seg.pt
    l_seg = tmp_path / "yolo11l-seg.pt"
    l_seg.write_bytes(b"l-seg")
    assert Path(
        find_local_env_weights("yoloe-11l-seg.pt", "yolo11l-seg.pt", base_dir=tmp_path) or ""
    ) == l_seg

    # 5. Adding yoloe-11l-seg.pt -> strictly prefers yoloe-11l-seg.pt > yolo11l-seg.pt > yolo11s-seg.pt
    e_seg = tmp_path / "yoloe-11l-seg.pt"
    e_seg.write_bytes(b"e-seg")
    assert Path(
        find_local_env_weights("yoloe-11l-seg.pt", "yolo11l-seg.pt", base_dir=tmp_path) or ""
    ) == e_seg


def test_auto_hd_cctv_pose_upgrade_and_local_seg_discovery(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """
    Verify FallDetectionEngine Auto-HD CCTV Pose upgrade & local seg discovery:
      - `scene_mode="auto"` discovers local `yolo11s-seg.pt` and loads HeavySceneGuard(probe_stride=15).
      - On `>= 1920px` stream without explicit overrides, upgrades to `yolo11m-pose.pt @ 960` (`det_conf=0.22`).
      - Stays on `yolo11n-pose.pt @ 640` on `640x480` stream.
      - Stays on `yolo11n-pose.pt @ 640` on `>= 1920px` stream when `--yolo-weights`, `--imgsz`,
        or `--scene indoor` is explicitly set!
    """
    mean = np.zeros((FEATURE_DIM,), dtype=np.float32)
    std = np.ones((FEATURE_DIM,), dtype=np.float32)
    stub_clf = _RecordingStubClassifier(mean=mean, std=std, prob_value=0.05)

    local_s_seg = tmp_path / "yolo11s-seg.pt"
    local_s_seg.write_bytes(b"seg-stub")
    local_m_pose = tmp_path / "yolo11m-pose.pt"
    local_m_pose.write_bytes(b"pose-m-stub")
    orig_find_local = main_mod.find_local_env_weights

    def _run_mocked_stream(cfg: SystemConfig, width: int, height: int) -> tuple[FallDetectionEngine, list[str], MagicMock]:
        dummy_frame = np.zeros((height, width, 3), dtype=np.uint8)
        idx = {"i": 0}
        cap = MagicMock()
        cap.isOpened.return_value = True
        cap.get.side_effect = lambda prop: {
            cv2.CAP_PROP_FPS: 30.0,
            cv2.CAP_PROP_FRAME_WIDTH: float(width),
            cv2.CAP_PROP_FRAME_HEIGHT: float(height),
        }.get(prop, 0.0)

        def _read():
            if idx["i"] >= 2:
                return (False, None)
            idx["i"] += 1
            return (True, dummy_frame)

        cap.read.side_effect = _read

        loaded_yolo_targets: list[str] = []

        def _fake_yolo(target, *args, **kwargs):
            loaded_yolo_targets.append(str(target))
            m = MagicMock()
            m.track.return_value = []
            return m

        mock_guard_inst = MagicMock()
        mock_guard_inst.detect_stride = cfg.outdoor.auto_env_probe_stride
        mock_guard_inst.update_from_frame.return_value = []
        mock_guard_inst.has_outdoor_traffic_or_hazard.return_value = False

        cfg.display.show_window = False
        cfg.telegram.enabled = False
        cfg.telegram.save_snapshots_dir = None
        cfg.outdoor.auto_hd_pose_weights = str(local_m_pose)

        with (
            patch("main.load_all_in_one_classifier", return_value=stub_clf),
            patch("main.YOLO", side_effect=_fake_yolo),
            patch(
                "main.find_local_env_weights",
                side_effect=lambda *args, **kwargs: orig_find_local(
                    *args, base_dir=tmp_path, **kwargs
                ),
            ),
            patch("main.HeavySceneGuard", return_value=mock_guard_inst) as mock_guard_cls,
            patch("stream_loader.cv2.VideoCapture", return_value=cap),
        ):
            engine = FallDetectionEngine(cfg)
            engine.run()
            return engine, loaded_yolo_targets, mock_guard_cls

    # Case A: >= 1920px HD CCTV in default `--scene auto` -> auto-discovers yolo11s-seg.pt + upgrades to yolo11m-pose.pt @ 960
    cfg_hd = parse_args(["--source", str(tmp_path / "hd.mp4"), "--device", "cpu"])
    with caplog.at_level(logging.INFO):
        eng_hd, targets_hd, guard_cls_hd = _run_mocked_stream(cfg_hd, width=3420, height=2214)
    guard_cls_hd.assert_called_once()
    assert Path(guard_cls_hd.call_args.kwargs["weights"]) == local_s_seg
    assert guard_cls_hd.call_args.kwargs["load_model"] is True
    assert guard_cls_hd.call_args.kwargs["detect_stride"] == cfg_hd.outdoor.auto_env_probe_stride
    assert eng_hd._auto_hd_pose_upgraded is True
    assert len(targets_hd) == 2
    assert Path(targets_hd[0]).name == "yolo11n-pose.pt"
    assert Path(targets_hd[1]) == local_m_pose
    assert eng_hd.cfg.pose.imgsz == 960
    assert eng_hd.cfg.pose.det_conf == pytest.approx(0.22)
    assert "Auto-scene HD CCTV (3420x2214 >= 1920px): upgraded pose -> yolo11m-pose.pt" in caplog.text

    # Case B: 640x480 stream in `--scene auto` -> stays on yolo11n-pose.pt @ 640
    cfg_sd = parse_args(["--source", str(tmp_path / "sd.mp4"), "--device", "cpu"])
    eng_sd, targets_sd, _ = _run_mocked_stream(cfg_sd, width=640, height=480)
    assert eng_sd._auto_hd_pose_upgraded is False
    assert len(targets_sd) == 1
    assert Path(targets_sd[0]).name == "yolo11n-pose.pt"
    assert eng_sd.cfg.pose.imgsz == 640
    assert eng_sd.cfg.pose.det_conf == pytest.approx(0.15)

    # Case C: >= 1920px stream with explicit `--yolo-weights yolo11n-pose.pt` -> stays on yolo11n-pose.pt @ 640
    cfg_ovr_w = parse_args(
        ["--source", str(tmp_path / "hd.mp4"), "--device", "cpu", "--yolo-weights", "yolo11n-pose.pt"]
    )
    eng_ovr_w, targets_ovr_w, _ = _run_mocked_stream(cfg_ovr_w, width=1920, height=1080)
    assert eng_ovr_w._auto_hd_pose_upgraded is False
    assert len(targets_ovr_w) == 1
    assert Path(targets_ovr_w[0]).name == "yolo11n-pose.pt"
    assert eng_ovr_w.cfg.pose.imgsz == 640

    # Case D: >= 1920px stream with explicit `--imgsz 640` -> stays on yolo11n-pose.pt @ 640
    cfg_ovr_sz = parse_args(
        ["--source", str(tmp_path / "hd.mp4"), "--device", "cpu", "--imgsz", "640"]
    )
    eng_ovr_sz, targets_ovr_sz, _ = _run_mocked_stream(cfg_ovr_sz, width=1920, height=1080)
    assert eng_ovr_sz._auto_hd_pose_upgraded is False
    assert len(targets_ovr_sz) == 1
    assert eng_ovr_sz.cfg.pose.imgsz == 640

    # Case E: >= 1920px stream with explicit `--scene indoor` -> stays on yolo11n-pose.pt @ 640 and no HeavySceneGuard
    cfg_indoor = parse_args(
        ["--source", str(tmp_path / "hd.mp4"), "--device", "cpu", "--scene", "indoor"]
    )
    eng_indoor, targets_indoor, guard_cls_indoor = _run_mocked_stream(cfg_indoor, width=1920, height=1080)
    assert eng_indoor._auto_hd_pose_upgraded is False
    assert len(targets_indoor) == 1
    assert Path(targets_indoor[0]).name == "yolo11n-pose.pt"
    assert eng_indoor.cfg.pose.imgsz == 640
    guard_cls_indoor.assert_not_called()


def test_scene_auto_adaptive_guard_promotes_filters_and_relaxes_after_hold(
    tmp_path: Path,
) -> None:
    # 1. Direct helper checks: traffic/hazard triggers vs indoor furniture/animals ignored
    car_obs = TrackedObstacle(1, "vehicle", "car", np.array([10, 10, 150, 120], np.float32), 0.9, 1.0)
    moto_obs = TrackedObstacle(2, "two_wheeler", "motorcycle", np.array([10, 10, 90, 90], np.float32), 0.9, 1.0)
    hazard_obs = TrackedObstacle(3, "hazard", "open manhole", np.array([20, 20, 80, 80], np.float32), 0.9, 1.0)
    table_obs = TrackedObstacle(4, "static_furniture", "table", np.array([20, 20, 180, 150], np.float32), 0.9, 1.0)
    dog_obs = TrackedObstacle(5, "animal", "dog", np.array([20, 20, 60, 60], np.float32), 0.9, 1.0)

    assert has_outdoor_traffic_or_hazard([car_obs]) is True
    assert has_outdoor_traffic_or_hazard([moto_obs]) is True
    assert has_outdoor_traffic_or_hazard([{"category": "motorcycle"}]) is True
    assert has_outdoor_traffic_or_hazard([hazard_obs]) is True
    assert has_outdoor_traffic_or_hazard([table_obs, dog_obs]) is False
    assert has_outdoor_traffic_or_hazard([]) is False
    assert has_outdoor_traffic_or_hazard(None) is False

    real_guard = HeavySceneGuard(detect_stride=15, load_model=False)
    assert real_guard.detect_stride == 15
    assert real_guard.set_detect_stride(0) == 1
    assert real_guard.set_detect_stride(15) == 15

    # 2. Full FallDetectionEngine loop with mocked HeavySceneGuard & VideoCapture:
    #    10 FPS stream (25 frames = 2.5s), hold = 0.8s, probe stride = 15, active stride = 3
    fake_env_weight = tmp_path / "local_yoloe.pt"
    fake_env_weight.write_bytes(b"stub")

    mean = np.zeros((FEATURE_DIM,), dtype=np.float32)
    std = np.ones((FEATURE_DIM,), dtype=np.float32)
    stub_clf = _RecordingStubClassifier(mean=mean, std=std, prob_value=0.05)

    n_frames = 25
    fps = 10.0
    frame_idx = {"i": 0}
    dummy_frame = np.full((480, 640, 3), 80, dtype=np.uint8)
    cap = MagicMock()
    cap.isOpened.return_value = True
    cap.get.side_effect = lambda prop: {
        cv2.CAP_PROP_FPS: fps,
        cv2.CAP_PROP_FRAME_WIDTH: 640.0,
        cv2.CAP_PROP_FRAME_HEIGHT: 480.0,
    }.get(prop, 0.0)

    def _read_frame():
        if frame_idx["i"] >= n_frames:
            return (False, None)
        frame_idx["i"] += 1
        return (True, dummy_frame)

    cap.read.side_effect = _read_frame

    # Every frame has 1 normal person (id=1) + 1 tiny 10px clutter artifact (id=99)
    normal_kpts = make_pose(tilt_deg=0.0, cx=320.0, ankle_y=400.0)
    normal_bb = bbox_from_kpts(normal_kpts)
    tiny_kpts = np.zeros((17, 3), dtype=np.float32)
    tiny_bb = np.array([10.0, 10.0, 20.0, 20.0], dtype=np.float32)  # 10x10 < 24px -> dropped by clutter filter

    yolo_mock = MagicMock()
    yolo_mock.track.return_value = [
        SimpleNamespace(
            boxes=SimpleNamespace(
                id=torch.tensor([1.0, 99.0]),
                xyxy=torch.from_numpy(np.stack([normal_bb, tiny_bb], axis=0)),
            ),
            keypoints=SimpleNamespace(
                data=torch.from_numpy(np.stack([normal_kpts, tiny_kpts], axis=0))
            ),
        )
    ]

    # Timeline:
    #   Frames 1..3  (t=0.1..0.3s): indoor table only -> auto:indoor, stride=15, clutter filter OFF
    #   Frames 4..6  (t=0.4..0.6s): car detected      -> auto:outdoor, stride=3, clutter filter ON
    #   Frames 7..13 (t=0.7..1.3s): clear (<=0.7s < 0.75s hold) -> stays auto:outdoor, stride=3
    #   Frames 14..20(t=1.4..2.0s): clear (>=0.8s >= 0.75s)     -> relaxes to auto:indoor, stride=15
    #   Frames 21..25(t=2.1..2.5s): open manhole      -> re-promotes to auto:outdoor, stride=3
    def _mock_update_from_frame(_frame: np.ndarray, _now: float) -> list[TrackedObstacle]:
        f = frame_idx["i"]
        if 1 <= f <= 3:
            return [table_obs]
        if 4 <= f <= 6:
            return [car_obs]
        if f >= 21:
            return [hazard_obs]
        return []

    real_guard.update_from_frame = _mock_update_from_frame  # type: ignore[method-assign]

    cfg = SystemConfig(source=str(tmp_path / "street_transition.mp4"), device="cpu")
    cfg.outdoor.scene_mode = "auto"
    cfg.outdoor.enable_env_model = True
    cfg.outdoor.env_model_weights = str(fake_env_weight)
    cfg.outdoor.auto_env_probe_stride = 15
    cfg.outdoor.env_detect_stride = 3
    cfg.outdoor.auto_outdoor_hold_seconds = 0.75
    cfg.display.show_window = False
    cfg.telegram.enabled = False
    cfg.telegram.save_snapshots_dir = None

    trace: list[tuple[int, str, int, bool, list[int]]] = []
    clutter_frames: set[int] = set()
    orig_clutter = main_mod.filter_outdoor_clutter_detections

    def _spy_clutter(*args, **kwargs):
        clutter_frames.add(frame_idx["i"])
        return orig_clutter(*args, **kwargs)

    with (
        patch("main.load_all_in_one_classifier", return_value=stub_clf),
        patch("main.YOLO", return_value=yolo_mock),
        patch("main.HeavySceneGuard", return_value=real_guard) as mock_guard_ctor,
        patch("main.filter_outdoor_clutter_detections", side_effect=_spy_clutter),
        patch("stream_loader.cv2.VideoCapture", return_value=cap),
    ):
        engine = FallDetectionEngine(cfg)
        mock_guard_ctor.assert_called_once()
        assert mock_guard_ctor.call_args.kwargs["detect_stride"] == 15
        assert mock_guard_ctor.call_args.kwargs["load_model"] is True

        orig_proc = engine.fall_tracker.process_detections

        def _spy_proc(*args, **kwargs):
            f = frame_idx["i"]
            t_ids = kwargs["track_ids"] if "track_ids" in kwargs else args[0]
            trace.append(
                (f, engine.effective_scene_label, real_guard.detect_stride, f in clutter_frames, t_ids.tolist())
            )
            return orig_proc(*args, **kwargs)

        engine.fall_tracker.process_detections = _spy_proc  # type: ignore[method-assign]
        summary = engine.run()

    assert summary["frames"] == n_frames
    by_frame = {f: (lbl, stride, filtered, ids) for f, lbl, stride, filtered, ids in trace}

    # Phase 1: indoor table -> auto:indoor, stride=15, clutter filter NOT active (tiny id=99 kept)
    for f in (1, 2, 3):
        assert by_frame[f] == ("auto:indoor", 15, False, [1, 99]), f"Frame {f}: {by_frame[f]}"

    # Phase 2: car detected -> promotes to auto:outdoor, stride=3, clutter filter drops id=99
    for f in (4, 5, 6):
        assert by_frame[f] == ("auto:outdoor", 3, True, [1]), f"Frame {f}: {by_frame[f]}"

    # Phase 3: hold window (< 0.8s after frame 6) -> stays auto:outdoor, stride=3
    for f in (7, 10, 13):
        assert by_frame[f] == ("auto:outdoor", 3, True, [1]), f"Frame {f}: {by_frame[f]}"

    # Phase 4: hold window expired (>= 0.8s at frame 14) -> relaxes to auto:indoor, stride=15
    for f in (14, 17, 20):
        assert by_frame[f] == ("auto:indoor", 15, False, [1, 99]), f"Frame {f}: {by_frame[f]}"

    # Phase 5: hazard (open manhole) -> re-promotes to auto:outdoor, stride=3
    for f in (21, 25):
        assert by_frame[f] == ("auto:outdoor", 3, True, [1]), f"Frame {f}: {by_frame[f]}"


# ==============================================================================
# 3. Runtime Profile & Fallback Tests (config.py + main.py)
# ==============================================================================


def test_resolve_default_checkpoint_profiles_backends_and_fallbacks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Populate a fake repo root with v4 weights + legacy v2
    v4_dir = tmp_path / "models" / "v4"
    v4_dir.mkdir(parents=True)
    for fname in (
        "fall_v4_hetero_ensemble.onnx",
        "fall_v4_hetero_ensemble.pt",
        "fall_v4_hetero_ensemble.engine",
        "fall_stgcn_v4_best.onnx",
        "fall_stgcn_v4_best.pt",
        "fall_skeleton_transformer_v4_best.onnx",
        "fall_skeleton_transformer_v4_best.pt",
    ):
        (v4_dir / fname).write_bytes(b"stub")
    (tmp_path / "fall_bilstm_v2.pt").write_bytes(b"stub")

    monkeypatch.setattr(cfg_mod, "_onnxruntime_available", lambda: True)

    # Default / auto / onnx -> prefer .onnx (including `auto` and `all-in-one` alias)
    assert Path(resolve_default_checkpoint("auto", "auto", tmp_path)).name == "fall_v4_hetero_ensemble.onnx"
    assert Path(resolve_default_checkpoint("all-in-one", "auto", tmp_path)).name == "fall_v4_hetero_ensemble.onnx"
    assert Path(resolve_default_checkpoint("accurate", "auto", tmp_path)).name == "fall_v4_hetero_ensemble.onnx"
    assert Path(resolve_default_checkpoint("fast", "auto", tmp_path)).name == "fall_stgcn_v4_best.onnx"
    assert Path(resolve_default_checkpoint("ultra-fast", "auto", tmp_path)).name == "fall_skeleton_transformer_v4_best.onnx"
    assert Path(resolve_default_checkpoint("legacy-v2", "auto", tmp_path)).name == "fall_bilstm_v2.pt"

    # backend="pytorch" -> strictly prefers .pt
    assert Path(resolve_default_checkpoint("auto", "pytorch", tmp_path)).name == "fall_v4_hetero_ensemble.pt"
    assert Path(resolve_default_checkpoint("accurate", "pytorch", tmp_path)).name == "fall_v4_hetero_ensemble.pt"
    assert Path(resolve_default_checkpoint("fast", "pytorch", tmp_path)).name == "fall_stgcn_v4_best.pt"
    assert Path(resolve_default_checkpoint("ultra-fast", "pytorch", tmp_path)).name == "fall_skeleton_transformer_v4_best.pt"
    assert Path(resolve_default_checkpoint("legacy-v2", "pytorch", tmp_path)).name == "fall_bilstm_v2.pt"

    # backend="tensorrt" -> prefers .engine, then falls back to .onnx when .engine absent
    assert Path(resolve_default_checkpoint("auto", "tensorrt", tmp_path)).name == "fall_v4_hetero_ensemble.engine"
    assert Path(resolve_default_checkpoint("accurate", "tensorrt", tmp_path)).name == "fall_v4_hetero_ensemble.engine"
    assert Path(resolve_default_checkpoint("fast", "tensorrt", tmp_path)).name == "fall_stgcn_v4_best.onnx"

    # If onnxruntime is unavailable, backend="auto" falls back to .pt
    monkeypatch.setattr(cfg_mod, "_onnxruntime_available", lambda: False)
    assert Path(resolve_default_checkpoint("auto", "auto", tmp_path)).name == "fall_v4_hetero_ensemble.pt"
    assert Path(resolve_default_checkpoint("accurate", "auto", tmp_path)).name == "fall_v4_hetero_ensemble.pt"
    monkeypatch.setattr(cfg_mod, "_onnxruntime_available", lambda: True)

    # Invalid profile / backend -> clear ValueError
    with pytest.raises(ValueError, match="Unknown model profile"):
        resolve_default_checkpoint("nonexistent-profile", base_dir=tmp_path)
    with pytest.raises(ValueError, match="Unknown backend"):
        resolve_default_checkpoint("accurate", backend="openvino", base_dir=tmp_path)

    # Fresh clone WITHOUT models/v4/ -> graceful fallback to fall_bilstm_v2.pt
    fresh_clone = tmp_path / "fresh_clone"
    fresh_clone.mkdir()
    (fresh_clone / "fall_bilstm_v2.pt").write_bytes(b"v2-stub")
    for prof in ("auto", "all-in-one", "accurate", "fast", "ultra-fast", "legacy-v2"):
        for be in ("auto", "onnx", "pytorch", "tensorrt"):
            resolved = Path(resolve_default_checkpoint(prof, backend=be, base_dir=fresh_clone))
            assert resolved == fresh_clone / "fall_bilstm_v2.pt"

    # Completely empty dir -> still returns final fallback path cleanly without raising
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    assert Path(resolve_default_checkpoint("auto", base_dir=empty_dir)) == (
        empty_dir / "fall_bilstm_v2.pt"
    )
    assert Path(LEGACY_V2_CHECKPOINT_PATH).name == "fall_bilstm_v2.pt"
    assert set(MODEL_PROFILES.keys()) == {"auto", "accurate", "fast", "ultra-fast", "legacy-v2"}


def test_main_parse_args_model_profile_and_checkpoint_override() -> None:
    # Default -> auto (All-in-One) + scene=auto
    cfg_def = parse_args([])
    assert cfg_def.bilstm.model_profile == DEFAULT_MODEL_PROFILE == "auto"
    assert cfg_def.outdoor.scene_mode == "auto"
    assert cfg_def.bilstm.checkpoint_path == resolve_default_checkpoint("auto", backend="auto")

    # Explicit --model-profile choices (including `all-in-one` alias -> `auto`)
    for prof in ("auto", "accurate", "fast", "ultra-fast", "legacy-v2"):
        cfg_p = parse_args(["--model-profile", prof])
        assert cfg_p.bilstm.model_profile == prof
        assert cfg_p.bilstm.checkpoint_path == resolve_default_checkpoint(prof, backend="auto")

    cfg_alias = parse_args(["--model-profile", "all-in-one"])
    assert cfg_alias.bilstm.model_profile == "auto"
    assert cfg_alias.bilstm.checkpoint_path == resolve_default_checkpoint("auto", backend="auto")

    for sc in ("auto", "indoor", "outdoor"):
        assert parse_args(["--scene", sc]).outdoor.scene_mode == sc

    # --model-profile + --backend pytorch resolves .pt (or v2 fallback if models/v4 absent)
    cfg_pt = parse_args(["--model-profile", "fast", "--backend", "pytorch"])
    assert cfg_pt.bilstm.backend == "pytorch"
    assert cfg_pt.bilstm.checkpoint_path == resolve_default_checkpoint("fast", backend="pytorch")
    assert cfg_pt.bilstm.checkpoint_path.endswith(".pt")

    # Explicit --checkpoint ALWAYS overrides --model-profile
    cfg_ovr = parse_args(
        ["--model-profile", "fast", "--checkpoint", "custom_models/my_fall.pt"]
    )
    assert cfg_ovr.bilstm.checkpoint_path == "custom_models/my_fall.pt"
    assert cfg_ovr.bilstm.model_profile == "custom"

    # Blank --checkpoint rejected cleanly by argparse
    with pytest.raises(SystemExit):
        parse_args(["--checkpoint", "   "])

    # describe_classifier formats single v4 ensemble metadata cleanly
    stub_clf = SimpleNamespace(
        checkpoint_path=Path("models/v4/fall_v4_hetero_ensemble.onnx"),
        backend_name="onnx",
        active_providers=["CPUExecutionProvider"],
        meta=SimpleNamespace(model_type="heterogeneous_ensemble", num_members=9, threshold=0.5582),
    )
    desc = describe_classifier(stub_clf, model_profile="accurate")
    assert "profile=accurate" in desc
    assert "fall_v4_hetero_ensemble.onnx" in desc
    assert "v4 heterogeneous_ensemble" in desc
    assert "9 members" in desc
    assert "thr=0.5582" in desc
    assert "backend=onnx" in desc

    # describe_classifier formats All-in-One cascade metadata cleanly
    stub_cascade = SimpleNamespace(
        fast_clf=SimpleNamespace(meta=SimpleNamespace(model_type="stgcn")),
        accurate_clf=stub_clf,
        gate_threshold=0.20,
        checkpoint_path=Path("models/v4/fall_v4_hetero_ensemble.onnx"),
        backend_name="cascade-onnx",
        active_providers=["CPUExecutionProvider"],
        meta=SimpleNamespace(model_type="heterogeneous_ensemble", num_members=9, threshold=0.5582),
    )
    desc_auto = describe_classifier(stub_cascade, model_profile="auto")
    assert "profile=auto (all-in-one)" in desc_auto
    assert "stgcn(gate>=0.20)" in desc_auto
    assert "fall_v4_hetero_ensemble.onnx" in desc_auto
    assert "backend=cascade-onnx" in desc_auto


# ==============================================================================
# 4. Hanoi Street ROI Config Validation
# ==============================================================================


def test_hanoi_street_roi_example_json_parses_via_outdoor_guard() -> None:
    roi_path = ROOT_DIR / "configs" / "hanoi_street_roi.example.json"
    assert roi_path.is_file(), f"Missing Hanoi ROI example config: {roi_path}"

    mgr = ROIZoneManager.from_json_file(roi_path)
    assert len(mgr.hazard_zones) >= 1, "Expected non-empty hazard_zones"
    assert len(mgr.safe_exit_zones) >= 1, "Expected non-empty safe_exit_zones"
    assert len(mgr.ignore_zones) >= 1, "Expected non-empty ignore_zones"

    frame_shape = (720, 1280)
    h, w = frame_shape

    for group_name, zones in (
        ("hazard_zones", mgr.hazard_zones),
        ("safe_exit_zones", mgr.safe_exit_zones),
        ("ignore_zones", mgr.ignore_zones),
    ):
        names = [z.name for z in zones]
        assert all(bool(n.strip()) for n in names), f"Empty zone name in {group_name}"
        assert len(names) == len(set(names)), f"Duplicate zone names in {group_name}: {names}"
        for z in zones:
            assert z.points_norm.ndim == 2 and z.points_norm.shape[1] == 2
            assert z.points_norm.shape[0] >= 3
            assert np.all(np.isfinite(z.points_norm))
            assert float(z.points_norm.min()) >= 0.0 and float(z.points_norm.max()) <= 1.0

    # Verify actual geometric point-in-polygon matching at each zone's centroid
    hz0 = mgr.hazard_zones[0]
    hz_cx = float(hz0.points_norm[:, 0].mean() * w)
    hz_cy = float(hz0.points_norm[:, 1].mean() * h)
    assert mgr.match_hazard_zone((hz_cx, hz_cy), frame_shape) == hz0.name

    se0 = mgr.safe_exit_zones[0]
    se_cx = float(se0.points_norm[:, 0].mean() * w)
    se_cy = float(se0.points_norm[:, 1].mean() * h)
    assert mgr.match_safe_exit((se_cx, se_cy), frame_shape) == se0.name

    ig0 = mgr.ignore_zones[0]
    ig_cx = float(ig0.points_norm[:, 0].mean() * w)
    ig_cy = float(ig0.points_norm[:, 1].mean() * h)
    ig_bbox = np.array([ig_cx - 10, ig_cy - 10, ig_cx + 10, ig_cy + 10], dtype=np.float32)
    assert mgr.is_in_ignore_zone(ig_bbox, frame_shape) is True


# ==============================================================================
# 5. TensorRT 10.x Compatibility Fix (export_edge.py)
# ==============================================================================


def _make_fake_tensorrt_module(trt_major: int) -> tuple[types.ModuleType, dict]:
    """Build a self-contained mock `tensorrt` module for TRT 10.x (no EXPLICIT_BATCH) or TRT 8/9."""
    calls: dict = {
        "create_network_flags": [],
        "memory_pool_calls": [],
        "max_workspace_size": None,
        "fp16_flag_set": False,
        "profile_shapes": [],
        "build_method": None,
    }

    fake_trt = types.ModuleType("tensorrt")

    class _FakeLogger:
        WARNING = 2

        def __init__(self, level: int) -> None:
            self.level = level

    class _FakeInput:
        name = "input_features"

    class _FakeNetwork:
        def get_input(self, idx: int) -> _FakeInput:
            assert idx == 0
            return _FakeInput()

    class _FakeParser:
        num_errors = 0

        def __init__(self, network: object, logger: object) -> None:
            self.network = network

        def parse(self, raw_bytes: bytes) -> bool:
            return len(raw_bytes) > 0

        def get_error(self, idx: int) -> str:
            return ""

    class _FakeOptProfile:
        def set_shape(self, name: str, min: tuple, opt: tuple, max: tuple) -> None:
            calls["profile_shapes"].append((name, min, opt, max))

    class _FakeConfig:
        def __init__(self) -> None:
            self.profiles: list = []
            if trt_major < 10:
                self.max_workspace_size = 0

        def set_flag(self, flag: object) -> None:
            if flag == "FP16":
                calls["fp16_flag_set"] = True

        def add_optimization_profile(self, prof: object) -> None:
            self.profiles.append(prof)

    if trt_major >= 10:
        def _set_memory_pool_limit(self, pool_type: object, size: int) -> None:
            calls["memory_pool_calls"].append((pool_type, size))

        _FakeConfig.set_memory_pool_limit = _set_memory_pool_limit
        fake_trt.MemoryPoolType = SimpleNamespace(WORKSPACE="WORKSPACE")
        # TensorRT 10.x: NetworkDefinitionCreationFlag has NO EXPLICIT_BATCH attribute!
        fake_trt.NetworkDefinitionCreationFlag = SimpleNamespace(STRONGLY_TYPED=0)
    else:
        fake_trt.NetworkDefinitionCreationFlag = SimpleNamespace(EXPLICIT_BATCH=0)

    class _FakeBuilder:
        platform_has_fast_fp16 = True

        def __init__(self, logger: object) -> None:
            self.logger = logger

        def create_network(self, flags: int = 0) -> _FakeNetwork:
            calls["create_network_flags"].append(flags)
            return _FakeNetwork()

        def create_builder_config(self) -> _FakeConfig:
            return _FakeConfig()

        def create_optimization_profile(self) -> _FakeOptProfile:
            return _FakeOptProfile()

    if trt_major >= 10:
        def _build_serialized_network(self, network: object, config: object) -> bytes:
            calls["build_method"] = "build_serialized_network"
            return b"FAKE_TRT10_ENGINE_BYTES"

        _FakeBuilder.build_serialized_network = _build_serialized_network
    else:
        class _FakeEngine:
            def serialize(self) -> bytes:
                return b"FAKE_TRT8_ENGINE_BYTES"

        def _build_engine(self, network: object, config: object) -> _FakeEngine:
            calls["build_method"] = "build_engine"
            calls["max_workspace_size"] = getattr(config, "max_workspace_size", None)
            return _FakeEngine()

        _FakeBuilder.build_engine = _build_engine

    fake_trt.Logger = _FakeLogger
    fake_trt.Builder = _FakeBuilder
    fake_trt.OnnxParser = _FakeParser
    fake_trt.BuilderFlag = SimpleNamespace(FP16="FP16")
    return fake_trt, calls


def test_export_tensorrt_10x_without_explicit_batch_and_8x_compat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    onnx_src = tmp_path / "dummy_v4.onnx"
    onnx_src.write_bytes(b"FAKE_ONNX_MODEL_PAYLOAD")
    meta_src = tmp_path / "dummy_v4.meta.json"
    meta_src.write_text(json.dumps({"seq_len": 30, "feature_dim": FEATURE_DIM}), encoding="utf-8")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    # 1. TensorRT 10.x (NO EXPLICIT_BATCH) -> must call create_network(0) without AttributeError
    fake_trt10, calls10 = _make_fake_tensorrt_module(trt_major=10)
    assert not hasattr(fake_trt10.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH")
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt10)

    out10 = tmp_path / "dummy_v4_trt10.engine"
    res10 = export_edge.export_classifier_tensorrt(onnx_src, output_engine_path=out10, fp16=True)
    assert calls10["create_network_flags"] == [0]
    assert calls10["build_method"] == "build_serialized_network"
    assert calls10["fp16_flag_set"] is True
    assert len(calls10["memory_pool_calls"]) == 1
    assert out10.is_file() and out10.read_bytes() == b"FAKE_TRT10_ENGINE_BYTES"
    assert Path(res10["meta_path"]).is_file()
    assert res10["fp16"] is True

    # 2. TensorRT 8/9 (EXPLICIT_BATCH=0, max_workspace_size, build_engine) -> backward compat
    fake_trt8, calls8 = _make_fake_tensorrt_module(trt_major=8)
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt8)

    out8 = tmp_path / "dummy_v4_trt8.engine"
    res8 = export_edge.export_classifier_tensorrt(onnx_src, output_engine_path=out8, fp16=True)
    assert calls8["create_network_flags"] == [1]  # 1 << 0
    assert calls8["build_method"] == "build_engine"
    assert calls8["max_workspace_size"] == 1024 * (1 << 20)
    assert out8.is_file() and out8.read_bytes() == b"FAKE_TRT8_ENGINE_BYTES"
    assert res8["fp16"] is True


# ==============================================================================
# 6. Multi-Trial OOD Metric Fix (training/trainer.py)
# ==============================================================================


def _make_fall_trial_block(label_positive: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """
    Build a 240-frame (8.0s @ 30 FPS) single fall-and-recovery trial block:
      - [0..39]:    upright standing
      - [40..57]:   rapid 0.6s collapse (0 -> 85 deg)
      - [58..99]:   horizontal on floor (triggers 1 confirmed fall around frame ~60)
      - [100..239]: recovers upright for 4.67s (> 4.0s hold + 8 strided recovery steps)
    """
    kpts_list: list[np.ndarray] = []
    labels = np.zeros(240, dtype=np.int64)
    for f in range(240):
        if f < 40:
            tilt = 0.0
        elif f < 58:
            prog = float((f - 40) / 17.0) ** 1.35
            tilt = 85.0 * prog
        elif f < 100:
            tilt = 85.0
        else:
            tilt = 0.0
        kpts_list.append(make_pose(tilt_deg=tilt, cx=320.0, ankle_y=420.0))
        if label_positive and 40 <= f <= 99:
            labels[f] = 1
    return np.stack(kpts_list, axis=0), labels


def test_evaluate_ood_with_anti_adl_multitrial_vs_spurious_and_pure_adl(
    classifier: FallBiLSTMClassifier,
) -> None:
    stub_clf = StubBiLSTMClassifier(classifier, prob_fn=0.95)

    # Video A: 3 distinct ground-truth fall trials in one long file -> ALL 3 alerts matched, 0 spurious!
    b1_k, b1_y = _make_fall_trial_block(label_positive=True)
    b2_k, b2_y = _make_fall_trial_block(label_positive=True)
    b3_k, b3_y = _make_fall_trial_block(label_positive=True)
    vid_3trials = {
        "frame_dir": "safer_multitrial_3falls",
        "keypoints": np.concatenate([b1_k, b2_k, b3_k], axis=0),
        "labels": np.concatenate([b1_y, b2_y, b3_y], axis=0),
        "has_fall": True,
    }

    # Video B: Pure ADL video (gentle walking/standing) -> 0 alerts, 0% FA rate!
    adl_kpts = np.stack(
        [
            make_pose(
                tilt_deg=0.0,
                knee_bend=0.35 * float(np.sin(np.pi * f / 179.0)),
                cx=280.0 + 0.5 * f,
            )
            for f in range(180)
        ],
        axis=0,
    )
    vid_adl = {
        "frame_dir": "safer_pure_adl_01",
        "keypoints": adl_kpts,
        "labels": np.zeros(180, dtype=np.int64),
        "has_fall": False,
    }

    rep_clean = evaluate_ood_with_anti_adl(
        [vid_3trials, vid_adl],
        classifier=stub_clf,
        fps=30.0,
        tolerance_frames=60,
    )
    assert rep_clean["videos_total"] == 2
    assert rep_clean["fall_videos_total"] == 1
    assert rep_clean["fall_videos_detected"] == 1
    assert rep_clean["adl_videos_total"] == 1
    assert rep_clean["adl_videos_false_alarm"] == 0
    assert rep_clean["adl_video_false_alarm_rate"] == 0.0
    assert rep_clean["ood_adl_false_alarm_rate"] == 0.0
    assert rep_clean["fall_segments_total"] == 3
    assert rep_clean["matched_fall_segments"] == 3
    assert rep_clean["fall_segment_recall"] == pytest.approx(1.0)
    assert rep_clean["true_fall_alerts"] == 3
    assert rep_clean["spurious_alerts_total"] == 0
    assert rep_clean["event_recall"] == pytest.approx(1.0)
    assert rep_clean["ood_video_fall_recall"] == pytest.approx(1.0)
    assert rep_clean["event_precision"] == pytest.approx(1.0)
    assert rep_clean["per_video"][0]["alerts"] == 3
    assert rep_clean["per_video"][0]["spurious_alerts"] == 0
    assert rep_clean["per_video"][1]["alerts"] == 0

    # Video C: 1 true labeled fall + 1 UNLABELED fall far outside tolerance (>60 frames away) -> 1 spurious!
    gt_k, gt_y = _make_fall_trial_block(label_positive=True)
    sp_k, sp_y = _make_fall_trial_block(label_positive=False)  # labels all 0 -> ~200 frames past GT segment
    vid_with_spurious = {
        "frame_dir": "safer_1true_1spurious",
        "keypoints": np.concatenate([gt_k, sp_k], axis=0),
        "labels": np.concatenate([gt_y, sp_y], axis=0),
        "has_fall": True,
    }
    rep_spur = evaluate_ood_with_anti_adl(
        [vid_with_spurious, vid_adl],
        classifier=StubBiLSTMClassifier(classifier, prob_fn=0.95),
        fps=30.0,
        tolerance_frames=60,
    )
    assert rep_spur["fall_segments_total"] == 1
    assert rep_spur["matched_fall_segments"] == 1
    assert rep_spur["true_fall_alerts"] == 1
    assert rep_spur["spurious_alerts_total"] == 1
    assert rep_spur["event_precision"] == pytest.approx(0.5)
    assert rep_spur["adl_video_false_alarm_rate"] == 0.0
    assert len(rep_spur["per_video"][0]["spurious_alert_frames"]) == 1


# ==============================================================================
# 7. Comparison Script Smoke Test (scripts/compare_v2_vs_v4_video.py)
# ==============================================================================


@pytest.mark.skipif(not HAS_YOLO11N, reason="Requires yolo11n-pose.pt for comparison script smoke test.")
def test_compare_v2_vs_v4_video_cli_smoke(tmp_path: Path) -> None:
    clip_mp4 = build_real_pixel_video(tmp_path / "short_rapid_fall.mp4", mode="rapid_fall")
    out_json = tmp_path / "cmp_report.json"
    out_sbs = tmp_path / "cmp_side_by_side.mp4"

    cmd = [
        sys.executable,
        str(ROOT_DIR / "scripts" / "compare_v2_vs_v4_video.py"),
        "--video",
        str(clip_mp4),
        "--profiles",
        "legacy-v2,auto,accurate,fast",
        "--device",
        "cpu",
        "--yolo-weights",
        str(YOLO11N_WEIGHTS),
        "--imgsz",
        "320",
        "--max-frames",
        "75",
        "--out-json",
        str(out_json),
        "--save-side-by-side",
        str(out_sbs),
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    assert proc.returncode == 0, (
        f"compare_v2_vs_v4_video.py failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert "Cascade Esc%" in proc.stdout

    assert out_json.is_file(), "Expected comparison JSON report to be created"
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert "results" in report and len(report["results"]) >= 1
    assert "legacy-v2" in report["profiles_executed"]
    if HAS_V4_WEIGHTS:
        assert report["profiles_executed"] == ["legacy-v2", "auto", "accurate", "fast"]
        assert len(report["results"]) == 4

    by_prof = {item["profile"]: item for item in report["results"]}
    for item in report["results"]:
        assert item["frames"] == 75
        assert item["wall_fps"] > 0.0
        assert item["avg_inference_latency_ms"] > 0.0
        assert 0.0 <= item["max_fall_probability"] <= 1.0
        assert isinstance(item["total_alerts"], int) and item["total_alerts"] >= 0

    if HAS_V4_WEIGHTS:
        auto_item = by_prof["auto"]
        assert "cascade_stats" in auto_item
        cs = auto_item["cascade_stats"]
        assert cs["total_samples"] >= 1
        assert cs["stage1_only_samples"] + cs["stage2_escalated_samples"] == cs["total_samples"]
        assert 0.0 <= cs["escalation_rate"] <= 1.0
        assert auto_item["max_fall_probability"] == pytest.approx(
            by_prof["accurate"]["max_fall_probability"], abs=1e-3
        )

    assert out_sbs.is_file() and out_sbs.stat().st_size > 10_000, (
        f"Expected non-empty side-by-side MP4 at {out_sbs}"
    )
    cap = cv2.VideoCapture(str(out_sbs))
    try:
        assert cap.isOpened()
        ok, frame = cap.read()
        assert ok and frame is not None and frame.size > 0
    finally:
        cap.release()


# ==============================================================================
# 8. CCTV 60 FPS Decimation, Stride Normalization & Display Downscale Tests
# ==============================================================================


def test_video_stream_reader_grab_and_skip_frames_file_vs_live(tmp_path: Path) -> None:
    """Verify `grab()` / `skip_frames()` work on local files and are strict no-ops on live streams."""
    # 1. Local file: cap.grab() advances without decoding RGB and stops cleanly at EOF
    grab_state = {"remaining": 3}
    cap_file = MagicMock()
    cap_file.isOpened.return_value = True
    cap_file.get.side_effect = lambda prop: {
        cv2.CAP_PROP_FPS: 60.0,
        cv2.CAP_PROP_FRAME_WIDTH: 1920.0,
        cv2.CAP_PROP_FRAME_HEIGHT: 1080.0,
    }.get(prop, 0.0)

    def _fake_grab() -> bool:
        if grab_state["remaining"] <= 0:
            return False
        grab_state["remaining"] -= 1
        return True

    cap_file.grab.side_effect = _fake_grab

    with patch("stream_loader.cv2.VideoCapture", return_value=cap_file):
        with VideoStreamReader(str(tmp_path / "cctv_60fps.mp4")) as reader:
            assert reader.is_live is False
            assert reader.is_network_stream is False
            assert reader.skip_frames(0) == 0
            assert reader.skip_frames(-2) == 0
            assert reader.grab() is True
            assert reader.skip_frames(5) == 2  # Only 2 remaining -> stops cleanly at EOF
            assert reader.grab() is False
            assert cap_file.grab.call_count == 5

    # 2. Live webcam (int source): grab() & skip_frames() MUST be strict no-ops
    cap_live = MagicMock()
    cap_live.isOpened.return_value = True
    cap_live.get.side_effect = lambda prop: {
        cv2.CAP_PROP_FPS: 60.0,
        cv2.CAP_PROP_FRAME_WIDTH: 1920.0,
        cv2.CAP_PROP_FRAME_HEIGHT: 1080.0,
    }.get(prop, 0.0)

    with patch("stream_loader.cv2.VideoCapture", return_value=cap_live):
        with VideoStreamReader(0) as live_reader:
            assert live_reader.is_live is True
            assert live_reader.grab() is False
            assert live_reader.skip_frames(3) == 0
            cap_live.grab.assert_not_called()

    # 3. compute_fps_normalized_stride: never shrinks below base_stride (preserves 10 FPS test)
    assert compute_fps_normalized_stride(3, 30.0, 5.0) == 6
    assert compute_fps_normalized_stride(15, 30.0, 1.5) == 20
    assert compute_fps_normalized_stride(3, 60.0, 5.0) == 12
    assert compute_fps_normalized_stride(15, 60.0, 1.5) == 40
    assert compute_fps_normalized_stride(3, 10.0, 5.0) == 3
    assert compute_fps_normalized_stride(15, 10.0, 1.5) == 15
    assert compute_fps_normalized_stride(3, 0.0, 5.0) == 3
    assert compute_fps_normalized_stride(3, float("nan"), 5.0) == 3


def test_high_fps_decimation_exact_clock_no_fps_cap_live_and_display_downscale(
    tmp_path: Path,
) -> None:
    """
    Verify CCTV 60 FPS / HD+ speedup contract:
      1. Default 1920x1080 @ 60 FPS local file uses `frame_step=2` (`effective_fps=30.0`),
         preserves exact `stream_clock = raw_frame_idx / 60.0` (`1/60, 3/60, ...`), opens
         `VideoWriter` at `effective_fps=30.0` (1.0x playback), and downscales ONLY `cv2.imshow`
         to `max_display_width=1280` while keeping full `1920x1080` for YOLO AI,
         `PreEventFrameBuffer`, and `VideoWriter`.
      2. `--no-fps-cap` disables decimation (`frame_step=1`, processes all 12/12 raw frames).
      3. Live camera (`is_live=True`, 1920x1080 @ 60 FPS) NEVER skips frames (`frame_step=1`).
    """
    mean = np.zeros((FEATURE_DIM,), dtype=np.float32)
    std = np.ones((FEATURE_DIM,), dtype=np.float32)
    stub_clf = _RecordingStubClassifier(mean=mean, std=std, prob_value=0.05)

    n_raw = 12
    fps = 60.0
    W, H = 1920, 1080
    hd_frame = np.full((H, W, 3), 64, dtype=np.uint8)

    def _run_case(
        cfg: SystemConfig,
        *,
        is_live_cam: bool = False,
        show_window: bool = False,
        save_out: Path | None = None,
    ) -> dict:
        state = {"pos": 0, "grabs": 0}
        cap = MagicMock()
        cap.isOpened.return_value = True
        cap.get.side_effect = lambda prop: {
            cv2.CAP_PROP_FPS: fps,
            cv2.CAP_PROP_FRAME_WIDTH: float(W),
            cv2.CAP_PROP_FRAME_HEIGHT: float(H),
        }.get(prop, 0.0)

        def _read():
            if state["pos"] >= n_raw:
                return (False, None)
            state["pos"] += 1
            return (True, hd_frame)

        def _grab():
            if state["pos"] >= n_raw:
                return False
            state["pos"] += 1
            state["grabs"] += 1
            return True

        cap.read.side_effect = _read
        cap.grab.side_effect = _grab

        yolo_input_shapes: list[tuple[int, int, int]] = []
        yolo_mock = MagicMock()

        def _fake_track(*args, **kwargs):
            frame = args[0] if args else kwargs["source"]
            yolo_input_shapes.append(tuple(frame.shape))
            return []

        yolo_mock.track.side_effect = _fake_track

        imshow_shapes: list[tuple[int, int, int]] = []
        writer_fps_seen: list[float] = []
        writer_frame_shapes: list[tuple[int, int, int]] = []

        mock_writer = MagicMock()
        mock_writer.isOpened.return_value = True
        mock_writer.write.side_effect = lambda fr: writer_frame_shapes.append(tuple(fr.shape))

        def _fake_writer(path, fourcc, w_fps, size):
            writer_fps_seen.append(float(w_fps))
            return mock_writer

        cfg.outdoor.scene_mode = "indoor"
        cfg.outdoor.enable_env_model = False
        cfg.display.show_window = show_window
        cfg.display.save_output_path = str(save_out) if save_out is not None else None
        cfg.telegram.enabled = False
        cfg.telegram.save_snapshots_dir = None

        seen_clocks: list[float] = []
        pre_buf_shapes: list[tuple[int, int, int]] = []

        with (
            patch("main.load_all_in_one_classifier", return_value=stub_clf),
            patch("main.YOLO", return_value=yolo_mock),
            patch("stream_loader.cv2.VideoCapture", return_value=cap),
            patch("main.cv2.VideoWriter", side_effect=_fake_writer),
            patch("main.cv2.imshow", side_effect=lambda _n, fr: imshow_shapes.append(tuple(fr.shape))),
            patch("main.cv2.waitKey", return_value=255),
            patch("main.cv2.getWindowProperty", return_value=1.0),
            patch("main.cv2.destroyAllWindows"),
        ):
            engine = FallDetectionEngine(cfg)
            orig_proc = engine.fall_tracker.process_detections

            def _spy_proc(*args, **kwargs):
                clk = kwargs["now_mono"] if "now_mono" in kwargs else args[3]
                seen_clocks.append(float(clk))
                return orig_proc(*args, **kwargs)

            orig_rec = engine.pre_event_buffer.record

            def _spy_rec(fr, now_mono):
                pre_buf_shapes.append(tuple(fr.shape))
                return orig_rec(fr, now_mono)

            engine.fall_tracker.process_detections = _spy_proc  # type: ignore[method-assign]
            engine.pre_event_buffer.record = _spy_rec  # type: ignore[method-assign]

            summary = engine.run(max_frames=n_raw if is_live_cam else None)
            return {
                "summary": summary,
                "clocks": seen_clocks,
                "grabs": state["grabs"],
                "yolo_shapes": yolo_input_shapes,
                "pre_buf_shapes": pre_buf_shapes,
                "imshow_shapes": imshow_shapes,
                "writer_fps": writer_fps_seen,
                "writer_shapes": writer_frame_shapes,
            }

    # Case 1: Default 1920x1080 @ 60 FPS local file -> step=2, exact stream_clock, display downscaled to 1280x720
    cfg_dec = parse_args(["--source", str(tmp_path / "hd60.mp4"), "--device", "cpu"])
    assert cfg_dec.display.disable_fps_cap is False
    out_dec = _run_case(cfg_dec, show_window=True, save_out=tmp_path / "saved_30fps.mp4")

    assert out_dec["summary"]["frame_step"] == 2
    assert out_dec["summary"]["frames"] == 6
    assert out_dec["summary"]["raw_frames"] == 12
    assert out_dec["summary"]["effective_fps"] == pytest.approx(30.0)
    assert out_dec["grabs"] == 6
    expected_clocks = [raw_idx / fps for raw_idx in (1, 3, 5, 7, 9, 11)]
    assert out_dec["clocks"] == pytest.approx(expected_clocks, abs=1e-6)
    # Full 1920x1080 preserved for YOLO AI, PreEventFrameBuffer, and VideoWriter (at 30 FPS)!
    assert all(s == (H, W, 3) for s in out_dec["yolo_shapes"])
    assert all(s == (H, W, 3) for s in out_dec["pre_buf_shapes"])
    assert out_dec["writer_fps"] == [pytest.approx(30.0)]
    assert all(s == (H, W, 3) for s in out_dec["writer_shapes"])
    # ONLY cv2.imshow downscaled to 1280x720!
    assert len(out_dec["imshow_shapes"]) == 6
    assert all(s == (720, 1280, 3) for s in out_dec["imshow_shapes"])

    # Case 2: `--no-fps-cap` -> disables decimation, processes all 12/12 raw frames at 60 FPS
    cfg_nocap = parse_args(["--source", str(tmp_path / "hd60.mp4"), "--device", "cpu", "--no-fps-cap"])
    assert cfg_nocap.display.disable_fps_cap is True
    out_nocap = _run_case(cfg_nocap, show_window=False, save_out=tmp_path / "saved_60fps.mp4")

    assert out_nocap["summary"]["frame_step"] == 1
    assert out_nocap["summary"]["frames"] == 12
    assert out_nocap["summary"]["raw_frames"] == 12
    assert out_nocap["summary"]["effective_fps"] == pytest.approx(60.0)
    assert out_nocap["grabs"] == 0
    assert out_nocap["clocks"] == pytest.approx([i / fps for i in range(1, 13)], abs=1e-6)
    assert out_nocap["writer_fps"] == [pytest.approx(60.0)]

    # Case 3: Live camera (`source="0"`, `is_live=True`) at 1920x1080 @ 60 FPS -> NEVER skips!
    cfg_live = parse_args(["--source", "0", "--device", "cpu"])
    out_live = _run_case(cfg_live, is_live_cam=True, show_window=False)

    assert out_live["summary"]["frame_step"] == 1
    assert out_live["summary"]["frames"] == 12
    assert out_live["grabs"] == 0


def test_scene_guard_fast_two_wheeler_tracking_parked_car_glitch_and_low_fps_memory() -> None:
    """
    Regression tests for HeavySceneGuard tracking, parked-car spike immunity, and low-FPS retention:
      1. Fast-moving motorcycle/car at 5 Hz (`dt=0.20s`, +64px/step) keeps a single continuous
         `obs_id`, sets `is_moving=True`, leaves zero static ghosts, and keeps rider protection ON.
      2. Stationary parked car with a 1-frame mask-merge jump + snap-back (or 1-frame resize that
         then stops) NEVER flips `is_moving=True` or pollutes `_moving_vehicle_history`.
      3. Low-FPS (`10 FPS`) `update_from_frame` with `detect_stride=15` (`dt=1.5s > 1.2s`) retains
         obstacles across probe intervals without expiring, while direct `update_obstacles()` still
         honors `obstacle_memory_seconds=1.2s` strictly.
    """
    # 1. Fast moving motorcycle at 5 Hz (320 px/s, 80x110 px -> cdist = 0.58 > 0.55 on Step 1)
    guard_fast = HeavySceneGuard(load_model=False, detect_stride=6)
    t = 10.0
    for step in range(8):
        t += 0.20
        if step == 5:
            continue  # also survive 1 missed detection (dt=0.40s)
        x1 = 100.0 + step * 64.0
        obs = guard_fast.update_obstacles(
            [
                {
                    "category": "two_wheeler",
                    "label": "motorcycle",
                    "bbox_xyxy": np.array([x1, 200.0, x1 + 80.0, 310.0], dtype=np.float32),
                    "confidence": 0.88,
                }
            ],
            t,
        )
        assert len(obs) == 1, f"Expected single continuous track at step={step}, got {obs}"
        assert obs[0].obs_id == 1

    assert obs[0].seen_count == 7
    assert obs[0].is_moving is True
    rider_bbox = np.array([x1 + 5.0, 140.0, x1 + 75.0, 290.0], dtype=np.float32)
    assert guard_fast.is_active_two_wheeler_rider(rider_bbox, torso_angle_rad=0.15, is_horizontal=False) is True

    # 2a. Stationary parked car with 1-frame mask-merge centroid jump + snap-back -> MUST stay static
    guard_parked = HeavySceneGuard(load_model=False, detect_stride=6)
    t = 20.0
    parked_bb = np.array([200.0, 200.0, 500.0, 420.0], dtype=np.float32)
    merged_bb = np.array([200.0, 200.0, 840.0, 420.0], dtype=np.float32)
    for _ in range(4):
        t += 0.20
        guard_parked.update_obstacles([{"category": "vehicle", "label": "car", "bbox_xyxy": parked_bb}], t)
    t += 0.20
    guard_parked.update_obstacles([{"category": "vehicle", "label": "car", "bbox_xyxy": merged_bb}], t)
    assert all(not o.is_moving for o in guard_parked.obstacles.values())
    t += 0.20
    guard_parked.update_obstacles([{"category": "vehicle", "label": "car", "bbox_xyxy": parked_bb}], t)
    assert all(not o.is_moving for o in guard_parked.obstacles.values())
    assert len(guard_parked._moving_vehicle_history) == 0

    # 2b. Stationary truck whose mask widens/shifts once then stops -> EMA decay must NOT flip is_moving
    guard_truck = HeavySceneGuard(load_model=False, detect_stride=6)
    t = 30.0
    guard_truck.update_obstacles(
        [{"category": "vehicle", "label": "truck", "bbox_xyxy": np.array([1257.0, 590.0, 2301.0, 1185.0], np.float32)}],
        t,
    )
    t += 0.20
    guard_truck.update_obstacles(
        [{"category": "vehicle", "label": "truck", "bbox_xyxy": np.array([1557.0, 593.0, 2310.0, 1167.0], np.float32)}],
        t,
    )
    t += 0.20
    guard_truck.update_obstacles(
        [{"category": "vehicle", "label": "truck", "bbox_xyxy": np.array([1572.0, 594.0, 2322.0, 1156.0], np.float32)}],
        t,
    )
    assert all(not o.is_moving for o in guard_truck.obstacles.values())

    # 3. Low-FPS (10 FPS) update_from_frame probe_stride=15 retains indoor table across 1.5s interval,
    #    while direct update_obstacles() preserves strict obstacle_memory_seconds=1.2s expiration.
    guard_lowfps = HeavySceneGuard(load_model=False, detect_stride=15, obstacle_memory_seconds=1.2)
    guard_lowfps._model = SimpleNamespace(predict=lambda **_kw: [None])
    guard_lowfps._unpack_ultralytics_result = lambda _res: [
        {
            "category": "static_furniture",
            "label": "table",
            "bbox_xyxy": np.array([100.0, 200.0, 300.0, 350.0], dtype=np.float32),
            "confidence": 0.90,
        }
    ]
    dummy = np.zeros((64, 64, 3), dtype=np.uint8)
    for k in range(20):
        obs_low = guard_lowfps.update_from_frame(dummy, (k + 1) * 0.1)
        assert len(obs_low) == 1, f"Lost indoor obstacle at 10 FPS frame={k+1}"
    assert obs_low[0].obs_id == 1 and obs_low[0].seen_count == 2

    guard_direct = HeavySceneGuard(load_model=False, detect_stride=15, obstacle_memory_seconds=1.2)
    guard_direct.update_obstacles(
        [{"category": "static_furniture", "label": "table", "bbox_xyxy": np.array([100.0, 200.0, 300.0, 350.0], np.float32)}],
        0.1,
    )
    assert len(guard_direct.update_obstacles([], 1.5)) == 0
