"""
Comprehensive unit & integration test suite for Fall Detection v3 improvements:
  - Direction 02: Asymmetric Focal Loss, 2-stage Hard Negative Mining, Source Balancing,
                  Temperature Scaling, Precision-aware threshold selection, Le2i/URFD parsers
  - Direction 03: Geometrically exact Domain Augmentation (52-dim raw -> 108-dim parity),
                  Modular ModelRegistry, Multi-Seed training, Single & Ensemble artifacts,
                  End-to-End OOD + Anti-ADL evaluation
  - Direction 04: Temporal Attention + SHAP / Integrated Gradients explainability,
                  Realtime `--explain-hud` visualizer overlay, ONNX FP32/INT8 single &
                  ensemble export/parity, and end-to-end `FallDetectionEngine --backend onnx`
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from anti_adl import MultiPersonFallTracker, PersonRenderInfo, PersonStatus
from config import SystemConfig
from edge_runtime import OnnxFallClassifier, load_fall_classifier
from explainability import (
    aggregate_feature_group_importance,
    aggregate_joint_importance,
    compute_shap_attributions,
    run_error_explanation_suite,
)
from export_edge import export_classifier_onnx
from features import FEATURE_DIM, RAW_DIM, build_features, normalize_frame, standardize_features
from main import FallDetectionEngine, parse_args
from model import FallBiLSTMClassifier, ImprovedBiLSTM
from conftest import ROOT_DIR, build_real_pixel_video, make_pose, run_single_person_sequence
from training.augmentations import (
    apply_domain_augmentation,
    aspect_kpts_to_raw52,
    project_3d_skeleton_view,
    raw52_to_aspect_kpts,
)
from training.config import AugmentationConfig, LossHNMConfig, TrainConfig
from training.datasets import (
    DynamicSourceHNMSampler,
    compute_mean_std_from_raw_chunked,
    merge_sources_to_raw_memmap,
)
from training.extract_public_datasets import (
    extract_video_raw52,
    parse_le2i_annotation,
    parse_urfd_fall_csv,
    slice_sequence_to_windows,
)
from training.losses import (
    AsymmetricFocalHNMWithLogitsLoss,
    TemperatureScaler,
    choose_threshold_precision_aware,
)
from training.models import MODEL_REGISTRY, build_model, list_registered_models, register_model
from training.trainer import run_multiseed_experiment
from visualizer import render_frame_overlay


# ==============================================================================
# Direction 02 Tests — Focal Loss, HNM, Source Balancing, Calibration & Parsers
# ==============================================================================

def test_asymmetric_focal_hnm_loss_focuses_hard_negatives() -> None:
    cfg = LossHNMConfig(
        loss_type="asymmetric_focal",
        focal_alpha=0.35,
        focal_gamma_pos=1.5,
        focal_gamma_neg=2.5,
        label_smoothing=0.0,
        use_online_hnm=True,
        ohem_neg_top_ratio=0.5,
        ohem_hard_weight=2.0,
        ohem_easy_weight=0.5,
    )
    crit = AsymmetricFocalHNMWithLogitsLoss(cfg)

    easy_neg_logits = torch.tensor([-4.0, -4.0], requires_grad=True)
    hard_neg_logits = torch.tensor([+3.0, +3.0], requires_grad=True)
    zeros = torch.zeros(2)

    loss_easy = crit(easy_neg_logits, zeros)
    loss_hard = crit(hard_neg_logits, zeros)
    assert torch.isfinite(loss_easy) and torch.isfinite(loss_hard)
    assert float(loss_hard.item()) > float(loss_easy.item()) * 100.0

    # Mixed batch gradient check
    mixed_logits = torch.tensor([-3.5, -2.0, 2.5, 1.8, -1.5, 2.2], requires_grad=True)
    mixed_targets = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 1.0])
    loss_mixed = crit(mixed_logits, mixed_targets)
    loss_mixed.backward()
    assert mixed_logits.grad is not None and torch.all(torch.isfinite(mixed_logits.grad))
    # Hard negative (idx 2, logit=+2.5) must get much stronger gradient than easy negative (idx 0, logit=-3.5)
    assert abs(float(mixed_logits.grad[2])) > abs(float(mixed_logits.grad[0])) * 20.0


def test_temperature_scaler_and_precision_aware_threshold() -> None:
    rng = np.random.default_rng(7)
    y = np.array([0] * 160 + [1] * 40, dtype=np.int64)
    # Overconfident logits with noisy overlap -> temperature > 1 should lower NLL
    raw_logits = np.where(y == 1, rng.normal(4.5, 3.0, size=200), rng.normal(-4.5, 3.5, size=200)).astype(np.float32)
    groups = np.array([f"g{i // 10}" for i in range(200)])

    scaler = TemperatureScaler()
    temp = scaler.fit(raw_logits, y)
    assert 0.25 <= temp <= 10.0

    def _nll(p: np.ndarray) -> float:
        pc = np.clip(p, 1e-6, 1.0 - 1e-6)
        return float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc)))

    p_raw = 1.0 / (1.0 + np.exp(-np.clip(raw_logits, -40, 40)))
    p_cal = scaler.predict_proba(raw_logits)
    assert _nll(p_cal) <= _nll(p_raw) + 1e-4

    thr_f1 = choose_threshold_precision_aware(y, p_cal, groups=groups, beta=1.0, min_event_recall=0.90)
    thr_f2 = choose_threshold_precision_aware(y, p_cal, groups=groups, beta=2.0, min_event_recall=0.90)
    assert 0.05 <= thr_f1 <= 0.95 and 0.05 <= thr_f2 <= 0.95
    assert thr_f1 >= thr_f2 - 1e-6


def test_dynamic_source_hnm_sampler_balances_sources_and_boosts_hard_negatives() -> None:
    # Mimic 96% SAFER, 2% Kaggle, 2% OCCU imbalance
    n_safer, n_kag, n_occu = 4800, 100, 100
    sources = np.array(["safer"] * n_safer + ["kaggle"] * n_kag + ["occu"] * n_occu)
    y = np.zeros(len(sources), dtype=np.int64)
    y[:240] = 1
    y[n_safer : n_safer + 40] = 1
    y[n_safer + n_kag : n_safer + n_kag + 20] = 1

    sampler = DynamicSourceHNMSampler(
        y_train=y,
        sources_train=sources,
        source_target_weights={"safer": 0.40, "kaggle": 0.30, "occu": 0.30},
        target_pos_ratio=0.30,
        num_samples=20000,
        seed=42,
    )
    drawn = np.array(list(iter(sampler)))
    safer_share = float(np.mean(sources[drawn] == "safer"))
    kag_share = float(np.mean(sources[drawn] == "kaggle"))
    pos_share = float(np.mean(y[drawn] == 1))

    assert 0.37 <= safer_share <= 0.43
    assert 0.27 <= kag_share <= 0.33
    assert 0.27 <= pos_share <= 0.33

    # Update HNM: make 50 SAFER negatives "hard" (p=0.95) and rest "easy" (p=0.01)
    neg_idx = np.nonzero(y == 0)[0]
    neg_probs = np.full(len(neg_idx), 0.01, dtype=np.float32)
    hard_subset = neg_idx[:50]
    neg_probs[:50] = 0.95

    stats = sampler.update_hard_negatives(
        local_neg_indices=neg_idx,
        neg_probs=neg_probs,
        prob_thresh=0.25,
        boost_scale=3.0,
        max_boost=4.0,
    )
    assert stats["hard_neg_count"] == 50
    # Hard negatives must now have ~3.7x higher weight than easy SAFER negatives
    easy_safer_neg = neg_idx[100]
    ratio = float(sampler.current_weights[hard_subset[0]] / sampler.current_weights[easy_safer_neg])
    assert 3.0 <= ratio <= 4.05
    # Positive ratio must still be preserved after HNM renormalization
    drawn_hnm = np.array(list(iter(sampler)))
    assert 0.27 <= float(np.mean(y[drawn_hnm] == 1)) <= 0.33


def test_public_dataset_parsers_le2i_urfd_and_window_slicer(tmp_path: Path) -> None:
    # Le2i annotation test
    le2i_txt = tmp_path / "video_01.txt"
    le2i_txt.write_text("11\n40\n11,1,10,20,30,40\n", encoding="utf-8")
    lbl = parse_le2i_annotation(le2i_txt, num_frames=100)
    assert lbl.sum() == 30 and lbl[9] == 0 and lbl[10] == 1 and lbl[39] == 1 and lbl[40] == 0

    le2i_adl = tmp_path / "adl_01.txt"
    le2i_adl.write_text("0\n0\n", encoding="utf-8")
    assert parse_le2i_annotation(le2i_adl, num_frames=80).sum() == 0

    # URFD CSV test (-1=not lying -> 0, 0=falling -> 1, 1=lying -> 1)
    urfd_csv = tmp_path / "urfall-cam0-falls.csv"
    urfd_csv.write_text(
        "fall-01,1,-1,0.1\nfall-01,2,0,0.5\nfall-01,3,1,0.9\n", encoding="utf-8"
    )
    parsed = parse_urfd_fall_csv(urfd_csv)
    assert parsed["fall-01"] == {1: 0, 2: 1, 3: 1}

    # Window slicer boundary-drop test: 2 fall steps (after stride 2) -> ambiguous border dropped
    raw_seq = np.stack([normalize_frame(make_pose(tilt_deg=float(t))) for t in range(120)], axis=0)
    border_labels = np.zeros(120, dtype=np.int64)
    border_labels[56:60] = 1  # only 2 steps after stride 2 -> 0 < n_fall < 5
    xs, ys, gs, vs = slice_sequence_to_windows(raw_seq, border_labels, "le2i:test", seq_len=30, frame_stride=2)
    assert all(y_i == 0 for y_i in ys)


def test_safe_ffmpeg_video_extraction_and_corrupt_file_skip(tmp_path: Path) -> None:
    from ultralytics import YOLO

    # 1. Valid video extracted via isolated `ffmpeg -an` subprocess + batched stride=2
    vid_path = build_real_pixel_video(tmp_path / "sample_walk.mp4", mode="standing_walk")
    pose_model = YOLO(str(ROOT_DIR / "yolo11n-pose.pt"))
    raw_seq = extract_video_raw52(
        vid_path, pose_model, imgsz=320, device="cpu", frame_stride=2, batch_size=8
    )
    assert raw_seq.shape[0] == 100 and raw_seq.shape[1] == RAW_DIM
    # Strided indices (0, 2, 4...) have valid detections; odd skipped frames are zero
    assert np.any(raw_seq[::2] > 0.0)
    assert np.all(raw_seq[1::2] == 0.0)

    # 2. Corrupt binary .avi must be skipped cleanly without crashing Python/FFmpeg
    corrupt_avi = tmp_path / "corrupt_mp3_header.avi"
    corrupt_avi.write_bytes(b"RIFF\x00\x00\x00\x00AVI BAD_MP3_HEADER_DATA" * 64)
    raw_bad = extract_video_raw52(
        corrupt_avi, pose_model, imgsz=320, device="cpu", frame_stride=2, batch_size=8
    )
    assert raw_bad.shape == (0, RAW_DIM)


# ==============================================================================
# Direction 03 Tests — Domain Augmentation, Modular Registry & Multi-Seed
# ==============================================================================

def test_raw52_roundtrip_and_domain_augmentation_108dim_consistency() -> None:
    raw_seq = np.stack(
        [normalize_frame(make_pose(tilt_deg=85.0 * min(t / 15.0, 1.0))) for t in range(30)],
        axis=0,
    )
    coords, conf, valid = raw52_to_aspect_kpts(raw_seq)
    reconstructed = aspect_kpts_to_raw52(coords, conf, valid)
    np.testing.assert_allclose(reconstructed, raw_seq, rtol=1e-5, atol=1e-5)

    # Stress-test all domain augmentations turned on at p=1.0
    cfg_all = AugmentationConfig(
        enabled=True,
        p_flip=1.0,
        p_roll=1.0,
        p_perspective=1.0,
        p_speed=1.0,
        p_frame_drop=1.0,
        p_occlusion=1.0,
        p_jitter=1.0,
    )
    for seed in range(20):
        aug_raw = apply_domain_augmentation(raw_seq, cfg=cfg_all, rng=np.random.default_rng(seed))
        assert aug_raw.shape == (30, RAW_DIM)
        assert np.all(np.isfinite(aug_raw))

        feat = build_features(aug_raw)
        assert feat.shape == (30, FEATURE_DIM)
        assert np.all(np.isfinite(feat))

        # Mask must remain strictly binary {0, 1}
        mask = feat[:, 51:68]
        assert np.all((mask == 0.0) | (mask == 1.0))
        # Visible fraction must match exact mask mean
        np.testing.assert_allclose(feat[:, 103], mask.mean(axis=1), atol=1e-6)
        # Aspect ratio within valid bounds
        assert np.all((feat[:, 68] >= 0.0) & (feat[:, 68] <= 5.0))
        # Torso angle must be zero whenever any torso keypoint is missing
        torso_ok = mask[:, [5, 6, 11, 12]].min(axis=1)
        assert np.all(feat[torso_ok == 0.0, 105] == 0.0)


def test_project_3d_skeleton_view_produces_valid_raw52() -> None:
    rng = np.random.default_rng(99)
    kpts_3d = rng.normal(0.0, 0.5, size=(30, 17, 3)).astype(np.float32)
    conf = np.full((30, 17), 0.9, dtype=np.float32)
    raw = project_3d_skeleton_view(kpts_3d, conf, azimuth_deg=35.0, elevation_deg=25.0)
    assert raw.shape == (30, RAW_DIM)
    assert np.all(np.isfinite(raw))
    assert np.any(raw > 0.0)


def test_modular_model_registry() -> None:
    assert "improved_bilstm" in list_registered_models()
    m = build_model("improved_bilstm", in_dim=108, hidden=32, dropout=0.1)
    x = torch.randn(2, 30, 108)
    logits, attn = m.forward_with_attention(x)
    assert logits.shape == (2,) and attn.shape == (2, 30)
    np.testing.assert_allclose(attn.detach().numpy().sum(axis=1), np.ones(2), atol=1e-5)

    # Register & build a mock pluggable model (simulating Direction 01 ST-GCN/Transformer plugin)
    @register_model("_test_dummy_plugin")
    def _make_dummy(in_dim: int = 108, hidden: int = 32, dropout: float = 0.1) -> nn.Module:
        class _DummyNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc = nn.Linear(in_dim, 1)

            def forward(self, x_in: torch.Tensor) -> torch.Tensor:
                return self.fc(x_in.mean(dim=1)).squeeze(-1)

        return _DummyNet()

    try:
        dm = build_model("_test_dummy_plugin", in_dim=108)
        assert dm(x).shape == (2,)
    finally:
        MODEL_REGISTRY.pop("_test_dummy_plugin", None)


def test_multiseed_experiment_smoke_single_and_ensemble_artifacts(tmp_path: Path) -> None:
    # Build small realistic multi-source synthetic dataset (3 sources, 30 groups, 90 windows)
    def _make_win(is_fall: bool, phase: float) -> np.ndarray:
        seq = []
        for t in range(30):
            if is_fall:
                p = float(np.clip((t - 6 - phase) / 10.0, 0.0, 1.0))
                k = make_pose(tilt_deg=85.0 * p)
            else:
                k = make_pose(knee_bend=0.6 * np.sin(np.pi * t / 29.0), waist_bend_deg=15.0)
            seq.append(normalize_frame(k))
        return np.stack(seq, axis=0).astype(np.float32)

    parts = []
    for src_name, n_groups in (("safer", 15), ("kaggle", 10), ("le2i", 10)):
        xs, ys, gs, vs = [], [], [], []
        for g_i in range(n_groups):
            is_fall = (g_i % 2) == 1
            for w_i in range(2):
                w = _make_win(is_fall, phase=float(w_i))
                xs.append(w)
                ys.append(1 if is_fall else 0)
                gs.append(f"{src_name}:vid_{g_i}")
                vs.append(float(np.mean(w[:, 2:51:3] >= 0.20)))
        parts.append((src_name, np.stack(xs), np.array(ys, np.int64), np.array(gs, object), np.array(vs, np.float32)))

    X_raw_mmap, y_all, groups, vis, sources = merge_sources_to_raw_memmap(
        parts, out_raw_path=tmp_path / "X_raw.npy"
    )
    assert X_raw_mmap.shape == (70, 30, RAW_DIM)

    # Mock OOD windows + 2 OOD full videos (1 fall + 1 ADL) for End-to-End Anti-ADL check
    ood_raw = np.stack([_make_win(i % 2 == 1, 0.0) for i in range(10)], axis=0)
    ood_y = np.array([i % 2 for i in range(10)], dtype=np.int64)
    ood_g = np.array([f"ood:v{i // 2}" for i in range(10)], dtype=object)

    fall_vid_kpts = np.stack(
        [make_pose(tilt_deg=85.0 * float(np.clip((f - 30) / 14.0, 0.0, 1.0))) for f in range(95)],
        axis=0,
    )
    adl_vid_kpts = np.stack(
        [make_pose(tilt_deg=0.0, knee_bend=0.5 * float(np.sin(np.pi * f / 94.0))) for f in range(95)],
        axis=0,
    )
    ood_videos = [
        {
            "frame_dir": "ood_fall_01",
            "group": "safer:ood_fall_01",
            "keypoints": fall_vid_kpts,
            "labels": np.array([1 if 30 <= f <= 70 else 0 for f in range(95)], dtype=np.int64),
            "has_fall": True,
        },
        {
            "frame_dir": "ood_adl_01",
            "group": "safer:ood_adl_01",
            "keypoints": adl_vid_kpts,
            "labels": np.zeros(95, dtype=np.int64),
            "has_fall": False,
        },
    ]

    cfg = TrainConfig(
        seeds=(42, 102),
        epochs=2,
        patience=2,
        batch_size=16,
        eval_batch_size=32,
        hidden=16,
        dropout=0.1,
        epoch_samples=64,
        num_workers=0,
        outer_splits=3,
        inner_splits=2,
    )
    cfg.loss_hnm.hnm_start_epoch = 2
    cfg.loss_hnm.hnm_refresh_every = 1

    save_dir = tmp_path / "v3_out"
    report = run_multiseed_experiment(
        X_raw=X_raw_mmap,
        y_all=y_all,
        groups=groups,
        sources=sources,
        quality=vis,
        cfg=cfg,
        save_dir=save_dir,
        ood_raw=ood_raw,
        ood_y=ood_y,
        ood_groups=ood_g,
        ood_videos=ood_videos,
        device="cpu",
        verbose=False,
    )

    best_pt = Path(report["artifacts"]["single_best"])
    ens_pt = Path(report["artifacts"]["ensemble"])
    assert best_pt.is_file() and ens_pt.is_file()
    assert (save_dir / "v3_multiseed_report.json").is_file()
    assert "pr_auc" in report["multiseed_aggregate"]["test"]
    assert report["ood_anti_adl_ensemble"]["videos_total"] == 2

    # Verify secure weights_only=True loading & inference for BOTH single & ensemble checkpoints
    clf_best = FallBiLSTMClassifier(best_pt, device="cpu")
    clf_ens = FallBiLSTMClassifier(ens_pt, device="cpu")
    assert not clf_best.meta.is_ensemble and clf_best.meta.num_members == 1
    assert clf_ens.meta.is_ensemble and clf_ens.meta.num_members == 2

    # Export ensemble checkpoint to ONNX & verify parity!
    ens_onnx_res = export_classifier_onnx(ens_pt, tmp_path / "ens.onnx", verify_parity=True)
    assert ens_onnx_res["parity"]["passed"] is True
    assert ens_onnx_res["is_ensemble"] is True and ens_onnx_res["num_members"] == 2

    # Verify ensemble classifier runs seamlessly inside MultiPersonFallTracker
    sys_cfg = SystemConfig()
    tracker = MultiPersonFallTracker(
        clf_ens, sys_cfg.pose, sys_cfg.bilstm, sys_cfg.anti_adl, collect_explanations=True
    )
    res_seq = run_single_person_sequence(tracker, list(adl_vid_kpts[:40]), person_id=1)
    assert res_seq["track"] is not None
    assert res_seq["track"].last_attn_weights is not None
    assert res_seq["track"].last_attn_weights.shape == (30,)
    assert res_seq["track"].last_joint_importance.shape == (17,)


# ==============================================================================
# Direction 04 Tests — Attention / SHAP Explainability, HUD & ONNX / TensorRT
# ==============================================================================

def test_predict_with_explanation_shapes_and_invariants(classifier: FallBiLSTMClassifier) -> None:
    rng = np.random.default_rng(11)
    x = rng.normal(0.0, 1.0, size=(5, 30, 108)).astype(np.float32)
    probs, attn, joint_imp = classifier.predict_with_explanation(x)
    assert probs.shape == (5,) and np.all((probs >= 0.0) & (probs <= 1.0))
    assert attn.shape == (5, 30) and np.all(attn >= 0.0)
    np.testing.assert_allclose(attn.sum(axis=1), np.ones(5), atol=1e-5)
    assert joint_imp.shape == (5, 17) and np.all((joint_imp >= 0.0) & (joint_imp <= 1.0))


def test_onnx_fp32_and_int8_export_parity_and_loader(tmp_path: Path) -> None:
    ckpt = ROOT_DIR / "fall_bilstm_v2.pt"
    onnx_out = tmp_path / "fall_bilstm_v2.onnx"
    res = export_classifier_onnx(ckpt, onnx_out, opset=17, verify_parity=True, quantize_int8=True)
    assert res["parity"]["passed"] is True
    assert res["parity"]["max_prob_diff"] < 1e-4
    assert res["parity"]["max_attn_diff"] < 1e-4
    assert Path(res["int8"]["onnx_path"]).is_file()

    # Auto-detect ONNX via unified factory across variable batch sizes (1, 3, 8)
    pt_clf = FallBiLSTMClassifier(ckpt, device="cpu")
    ox_clf = load_fall_classifier(onnx_out, device="cpu", backend="auto")
    assert isinstance(ox_clf, OnnxFallClassifier)

    rng = np.random.default_rng(77)
    for bs in (1, 3, 8):
        x = rng.normal(0.0, 1.0, size=(bs, 30, 108)).astype(np.float32)
        p_pt, a_pt, j_pt = pt_clf.predict_with_explanation(x)
        p_ox, a_ox, j_ox = ox_clf.predict_with_explanation(x)
        np.testing.assert_allclose(p_ox, p_pt, atol=1e-4)
        np.testing.assert_allclose(a_ox, a_pt, atol=1e-4)
        np.testing.assert_allclose(j_ox, j_pt, atol=1e-4)


def test_tensorrt_backend_reports_clear_error_without_cuda(tmp_path: Path) -> None:
    if torch.cuda.is_available():
        pytest.skip("CUDA is available on this host; skip non-CUDA guard test.")
    fake_engine = tmp_path / "dummy.engine"
    fake_engine.write_bytes(b"FAKE")
    with pytest.raises(RuntimeError, match="NVIDIA CUDA GPU"):
        load_fall_classifier(fake_engine, backend="tensorrt")


def test_offline_explainability_shap_and_ig_suite(
    classifier: FallBiLSTMClassifier, tmp_path: Path
) -> None:
    bg = np.stack(
        [np.stack([normalize_frame(make_pose(tilt_deg=float(i))) for _ in range(30)]) for i in range(6)],
        axis=0,
    )
    fall_win = np.stack(
        [normalize_frame(make_pose(tilt_deg=85.0 * float(np.clip((t - 8) / 10.0, 0, 1)))) for t in range(30)]
    )
    sit_win = np.stack(
        [normalize_frame(make_pose(knee_bend=0.85 * float(np.clip((t - 8) / 10.0, 0, 1)))) for t in range(30)]
    )
    x_eval = np.stack([fall_win, sit_win], axis=0)
    y_eval = np.array([1, 0], dtype=np.int64)

    summary = run_error_explanation_suite(
        classifier=classifier,
        X_raw_bg=bg,
        X_raw_eval=x_eval,
        y_eval=y_eval,
        out_dir=tmp_path / "expl_shap",
        case_names=["RapidFall", "FastSit"],
        method="shap",
        nsamples=12,
    )
    assert summary["attribution_method"] in ("shap_gradient_explainer", "integrated_gradients")
    assert Path(summary["figures"]["feature_groups"]).is_file()
    assert Path(summary["figures"]["coco17_joints"]).is_file()
    assert (tmp_path / "expl_shap" / "explainability_summary.json").is_file()
    total_pct = sum(v["share_pct"] for v in summary["feature_group_importance"].values())
    assert 99.0 <= total_pct <= 101.0

    # Also verify exact Integrated Gradients path directly
    std_bg = standardize_features(build_features(bg), classifier.meta.mean, classifier.meta.std)
    std_ev = standardize_features(build_features(x_eval), classifier.meta.mean, classifier.meta.std)
    ig_vals, used = compute_shap_attributions(classifier, std_bg, std_ev, method="ig")
    assert used == "integrated_gradients" and ig_vals.shape == (2, 30, 108)
    assert aggregate_joint_importance(ig_vals).shape == (17,)
    assert len(aggregate_feature_group_importance(ig_vals)) == 10


def test_realtime_explain_hud_and_end_to_end_onnx_engine(tmp_path: Path) -> None:
    # 1. Visualizer HUD render test with attention sparkline & joint heatmap
    frame = np.full((360, 640, 3), 60, dtype=np.uint8)
    kpts = make_pose(tilt_deg=70.0)
    person = PersonRenderInfo(
        person_id=1,
        bbox_xyxy=np.array([150.0, 100.0, 400.0, 320.0], dtype=np.float32),
        keypoints=kpts,
        status=PersonStatus.VERIFYING,
        probability=0.82,
        detail_note="2/3",
        attn_weights=np.linspace(0.01, 0.08, 30, dtype=np.float32),
        joint_importance=np.linspace(0.0, 1.0, 17, dtype=np.float32),
    )
    out_plain = render_frame_overlay(
        frame, [person], fps=30.0, threshold=0.4581, source_label="test", device_label="cpu/onnx", telegram_status="off", show_explain_hud=False
    )
    out_expl = render_frame_overlay(
        frame, [person], fps=30.0, threshold=0.4581, source_label="test", device_label="cpu/onnx", telegram_status="off", show_explain_hud=True
    )
    assert out_expl.shape == frame.shape
    # Explain HUD must draw extra visual elements (sparkline + heatmap joints)
    assert not np.array_equal(out_plain, out_expl)

    # 2. CLI parser check for new v3 flags
    cfg_cli = parse_args(["--backend", "onnx", "--explain-hud", "--no-display", "--no-telegram"])
    assert cfg_cli.bilstm.backend == "onnx"
    assert cfg_cli.display.explain_hud is True

    # 3. End-to-End real-pixel video inference using ONNX backend + --explain-hud
    onnx_path = tmp_path / "fall_bilstm_v2.onnx"
    export_classifier_onnx(ROOT_DIR / "fall_bilstm_v2.pt", onnx_path, verify_parity=True)
    rapid_mp4 = build_real_pixel_video(tmp_path / "rapid_fall.mp4", mode="rapid_fall")

    cfg = SystemConfig(source=str(rapid_mp4), device="cpu")
    cfg.pose.yolo_weights = str(ROOT_DIR / "yolo11n-pose.pt")
    cfg.bilstm.checkpoint_path = str(onnx_path)
    cfg.bilstm.backend = "onnx"
    cfg.display.show_window = False
    cfg.display.explain_hud = True
    cfg.telegram.enabled = False

    engine = FallDetectionEngine(cfg)
    assert engine.backend_name == "onnx"
    summary = engine.run()
    assert summary["falls_confirmed"] == 1
