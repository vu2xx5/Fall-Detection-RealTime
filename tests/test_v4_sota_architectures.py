"""
Comprehensive test suite for Fall Detection v4 SOTA Architectures & Training Upgrades:
  - Direction 01: SkeletonStreamExtractor (Bone + Acceleration), Adaptive Multi-Scale ST-GCN,
                  ONNX-safe Skeleton Transformer, Heterogeneous 3-Arch Ensemble (`weights_only=True`)
  - Direction 03: ModelEMA, Colab Pro GPU hardware auto-tuning, Per-Seed Drive Auto-Save & Resume
  - Direction 04: Single ONNX export + parity (<1e-4) for ST-GCN, Skeleton Transformer, AND
                  Heterogeneous 3-Arch Ensemble, plus SHAP / IG explainability on Heterogeneous Ensemble
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from conftest import make_pose
from edge_runtime import OnnxFallClassifier, load_fall_classifier
from explainability import compute_shap_attributions, run_error_explanation_suite
from export_edge import export_classifier_onnx
from features import FEATURE_DIM, RAW_DIM, build_features, normalize_frame, standardize_features
from model import (
    FallBiLSTMClassifier,
    ImprovedBiLSTM,
    STGCNFallNet,
    SkeletonStreamExtractor,
    SkeletonTransformerFallNet,
    create_sequence_model,
)
from training.config import TrainConfig, auto_tune_config_for_gpu
from training.datasets import merge_sources_to_raw_memmap
from training.models import build_model, list_registered_models
from training.trainer import (
    ModelEMA,
    run_multi_architecture_benchmark,
    run_multiseed_experiment,
)


def _build_synthetic_multisource_dataset(tmp_path: Path):
    """Build a compact realistic 3-source dataset + OOD videos for fast CPU smoke benchmarks."""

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
    for src_name, n_groups in (("safer", 12), ("kaggle", 8), ("le2i", 8)):
        xs, ys, gs, vs = [], [], [], []
        for g_i in range(n_groups):
            is_fall = (g_i % 2) == 1
            for w_i in range(2):
                w = _make_win(is_fall, phase=float(w_i))
                xs.append(w)
                ys.append(1 if is_fall else 0)
                gs.append(f"{src_name}:vid_{g_i}")
                vs.append(float(np.mean(w[:, 2:51:3] >= 0.20)))
        parts.append(
            (
                src_name,
                np.stack(xs),
                np.array(ys, np.int64),
                np.array(gs, object),
                np.array(vs, np.float32),
            )
        )

    X_raw_mmap, y_all, groups, vis, sources = merge_sources_to_raw_memmap(
        parts, out_raw_path=tmp_path / "X_raw_v4.npy"
    )
    ood_raw = np.stack([_make_win(i % 2 == 1, 0.0) for i in range(8)], axis=0)
    ood_y = np.array([i % 2 for i in range(8)], dtype=np.int64)
    ood_g = np.array([f"ood:v{i // 2}" for i in range(8)], dtype=object)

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
    return X_raw_mmap, y_all, groups, vis, sources, ood_raw, ood_y, ood_g, ood_videos


def test_skeleton_stream_extractor_bone_and_acceleration_math() -> None:
    ext = SkeletonStreamExtractor()
    x = torch.randn(3, 30, FEATURE_DIM)
    nodes, glob, flat = ext(x)
    assert nodes.shape == (3, 10, 30, 17)
    assert glob.shape == (3, 30, 6)
    assert flat.shape == (3, 30, 176)
    assert torch.all(torch.isfinite(nodes))
    assert torch.all(torch.isfinite(glob))
    assert torch.all(torch.isfinite(flat))

    # Verify exact anatomical bone vector for Left Elbow (7) relative to Left Shoulder (5)
    # Channel order in `nodes`: [xy(0:2), bone_xy(2:4), vel(4:6), acc(6:8), conf(8), mask(9)]
    xy = x[:, :, 0:34].reshape(3, 30, 17, 2)
    expected_bone_elbow = xy[:, :, 7, :] - xy[:, :, 5, :]
    got_bone_elbow = nodes[:, 2:4, :, 7].permute(0, 2, 1)  # (B, T, 2)
    torch.testing.assert_close(got_bone_elbow, expected_bone_elbow, atol=1e-6, rtol=1e-6)

    # Verify 2nd-order acceleration equals vel[t] - vel[t-1] (0 at t=0)
    vel = x[:, :, 69:103].reshape(3, 30, 17, 2)
    expected_acc_t5 = vel[:, 5, :, :] - vel[:, 4, :, :]
    got_acc_t5 = nodes[:, 6:8, 5, :].permute(0, 2, 1)  # (B, 17, 2)
    torch.testing.assert_close(got_acc_t5, expected_acc_t5, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(nodes[:, 6:8, 0, :], torch.zeros(3, 2, 17), atol=1e-6, rtol=1e-6)


def test_stgcn_and_skeleton_transformer_forward_attention_and_registry() -> None:
    registered = list_registered_models()
    assert "improved_bilstm" in registered
    assert "stgcn" in registered
    assert "skeleton_transformer" in registered

    for arch_name, cls_type, kwargs in (
        ("improved_bilstm", ImprovedBiLSTM, {"hidden": 96, "dropout": 0.35}),
        ("stgcn", STGCNFallNet, {"hidden": 96, "dropout": 0.30}),
        (
            "skeleton_transformer",
            SkeletonTransformerFallNet,
            {"hidden": 160, "dropout": 0.30, "n_heads": 4, "num_layers": 4},
        ),
    ):
        net = build_model(arch_name, in_dim=FEATURE_DIM, **kwargs)
        assert isinstance(net, cls_type)
        n_params = sum(p.numel() for p in net.parameters())
        assert 50_000 < n_params < 2_500_000

        net.eval()
        xb = torch.randn(4, 30, FEATURE_DIM)
        logits, attn = net.forward_with_attention(xb)
        assert logits.shape == (4,)
        assert attn.shape == (4, 30)
        assert torch.all(torch.isfinite(logits))
        assert torch.all(attn >= 0.0)
        np.testing.assert_allclose(attn.detach().numpy().sum(axis=1), np.ones(4), atol=1e-5)

        # Forward matches forward_with_attention logits
        logits_only = net(xb)
        torch.testing.assert_close(logits_only, logits, atol=1e-6, rtol=1e-6)

        # Unbatched (T, 108) input also supported
        u_logits, u_attn = net.forward_with_attention(xb[0])
        assert u_logits.shape == (1,) and u_attn.shape == (1, 30)

        # Factory parity check
        net2 = create_sequence_model(arch_name, in_dim=FEATURE_DIM, cfg=kwargs)
        assert isinstance(net2, cls_type)


def test_model_ema_and_colab_pro_gpu_auto_tuning(monkeypatch: pytest.MonkeyPatch) -> None:
    net = STGCNFallNet(in_dim=FEATURE_DIM, hidden=16, dropout=0.1)
    ema = ModelEMA(net, decay=0.9)
    with torch.no_grad():
        for p in net.parameters():
            p.fill_(1.0)
    ema_before = {k: v.clone() for k, v in ema.state_dict_cpu().items()}
    ema.update(net)
    ema_after = ema.state_dict_cpu()
    # Step 1 uses warmup effective decay: min(decay, (1 + step) / (10 + step)) = 2 / 11
    eff_d = min(0.9, (1.0 + 1) / (10.0 + 1))
    for name, p in net.named_parameters():
        expected = eff_d * ema_before[name] + (1.0 - eff_d) * torch.ones_like(p)
        torch.testing.assert_close(ema_after[name], expected, atol=1e-5, rtol=1e-5)

    # Simulate Colab Pro A100 (40 GB VRAM, 12 vCPU)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx: SimpleNamespace(total_memory=40 * (1024 ** 3)),
    )
    import os

    monkeypatch.setattr(os, "cpu_count", lambda: 12)
    base_cfg = TrainConfig(batch_size=64, eval_batch_size=256, lr=1e-3, num_workers=2)
    tuned = auto_tune_config_for_gpu(base_cfg)
    assert tuned.batch_size == 256
    assert tuned.eval_batch_size == 1024
    assert tuned.num_workers == 8
    assert tuned.lr > base_cfg.lr and tuned.lr <= 2.5e-3
    # Original config untouched
    assert base_cfg.batch_size == 64


def test_multiseed_per_seed_drive_cache_auto_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    X_raw, y_all, groups, vis, sources, ood_raw, ood_y, ood_g, _ = _build_synthetic_multisource_dataset(
        tmp_path
    )
    cache_dir = tmp_path / "drive_seed_cache"
    cfg = TrainConfig(
        model_name="stgcn",
        seeds=(42, 102),
        epochs=2,
        patience=2,
        batch_size=16,
        eval_batch_size=32,
        hidden=16,
        dropout=0.1,
        epoch_samples=48,
        num_workers=0,
        outer_splits=3,
        inner_splits=2,
        warmup_epochs=1,
        use_ema=True,
        use_amp=False,
        checkpoint_cache_dir=str(cache_dir),
    )
    cfg.loss_hnm.hnm_start_epoch = 2

    save_dir = tmp_path / "run1"
    rep1 = run_multiseed_experiment(
        X_raw=X_raw,
        y_all=y_all,
        groups=groups,
        sources=sources,
        quality=vis,
        cfg=cfg,
        save_dir=save_dir,
        ood_raw=ood_raw,
        ood_y=ood_y,
        ood_groups=ood_g,
        device="cpu",
        verbose=False,
    )
    cache_42 = cache_dir / "stgcn_seed_42.pt"
    cache_102 = cache_dir / "stgcn_seed_102.pt"
    assert cache_42.is_file() and cache_102.is_file()

    # Simulate Colab disconnect after seed 42 finished: remove seed 102 cache and re-run
    cache_102.unlink()
    import training.trainer as trainer_mod

    real_train_single = trainer_mod.train_single_seed
    trained_seeds: list[int] = []

    def _spy_train_single(*args, **kwargs):
        trained_seeds.append(int(kwargs["seed"]))
        return real_train_single(*args, **kwargs)

    monkeypatch.setattr(trainer_mod, "train_single_seed", _spy_train_single)

    rep2 = run_multiseed_experiment(
        X_raw=X_raw,
        y_all=y_all,
        groups=groups,
        sources=sources,
        quality=vis,
        cfg=cfg,
        save_dir=tmp_path / "run2",
        ood_raw=ood_raw,
        ood_y=ood_y,
        ood_groups=ood_g,
        device="cpu",
        verbose=False,
    )
    # Seed 42 was resumed directly from cache; ONLY seed 102 had to train!
    assert trained_seeds == [102]
    assert cache_102.is_file()
    assert rep2["per_seed"][0]["seed"] == 42
    assert rep2["per_seed"][0]["test_eval"]["overall"]["pr_auc"] == pytest.approx(
        rep1["per_seed"][0]["test_eval"]["overall"]["pr_auc"], abs=1e-6
    )


def test_multi_architecture_benchmark_hetero_ensemble_onnx_and_shap(tmp_path: Path) -> None:
    X_raw, y_all, groups, vis, sources, ood_raw, ood_y, ood_g, ood_videos = (
        _build_synthetic_multisource_dataset(tmp_path)
    )
    base_cfg = TrainConfig(
        seeds=(42, 102),
        epochs=2,
        patience=2,
        batch_size=16,
        eval_batch_size=32,
        epoch_samples=48,
        num_workers=0,
        outer_splits=3,
        inner_splits=2,
        warmup_epochs=1,
        use_ema=True,
        use_amp=False,
        checkpoint_cache_dir=str(tmp_path / "cache"),
    )
    base_cfg.loss_hnm.hnm_start_epoch = 2

    tiny_specs = {
        "improved_bilstm": {"hidden": 16, "dropout": 0.10},
        "stgcn": {"hidden": 16, "dropout": 0.10, "model_kwargs": {"drop_path": 0.05}},
        "skeleton_transformer": {
            "hidden": 32,
            "dropout": 0.10,
            "model_kwargs": {"n_heads": 4, "num_layers": 2, "drop_path": 0.05},
        },
    }
    out_dir = tmp_path / "v4_bench"
    summary = run_multi_architecture_benchmark(
        X_raw=X_raw,
        y_all=y_all,
        groups=groups,
        sources=sources,
        quality=vis,
        base_cfg=base_cfg,
        save_dir=out_dir,
        arch_specs=tiny_specs,
        ood_raw=ood_raw,
        ood_y=ood_y,
        ood_groups=ood_g,
        ood_videos=ood_videos,
        device="cpu",
        verbose=False,
    )

    assert (out_dir / "v4_multi_arch_benchmark.json").is_file()
    assert len(summary["comparison_table"]) == 4  # 3 archs + HETEROGENEOUS_ENSEMBLE
    assert summary["num_total_members"] == 6
    assert summary["hetero_ood_anti_adl"]["videos_total"] == 2

    stgcn_pt = out_dir / "fall_stgcn_v4_best.pt"
    trans_pt = out_dir / "fall_skeleton_transformer_v4_best.pt"
    hetero_pt = Path(summary["hetero_ensemble_path"])
    assert stgcn_pt.is_file() and trans_pt.is_file() and hetero_pt.is_file()

    # 1. Secure `weights_only=True` loading for ST-GCN, Skeleton Transformer, AND Heterogeneous Ensemble
    clf_stgcn = FallBiLSTMClassifier(stgcn_pt, device="cpu")
    clf_trans = FallBiLSTMClassifier(trans_pt, device="cpu")
    clf_hetero = FallBiLSTMClassifier(hetero_pt, device="cpu")

    assert clf_stgcn.meta.model_type == "stgcn" and not clf_stgcn.meta.is_ensemble
    assert clf_trans.meta.model_type == "skeleton_transformer" and not clf_trans.meta.is_ensemble
    assert clf_hetero.meta.is_ensemble and clf_hetero.meta.num_members == 6
    assert {type(m) for m in clf_hetero.members} == {
        ImprovedBiLSTM,
        STGCNFallNet,
        SkeletonTransformerFallNet,
    }

    # 2. Single ONNX graph export + exact numerical parity (<1e-4) for ALL THREE
    for name, ckpt_p in (
        ("stgcn", stgcn_pt),
        ("transformer", trans_pt),
        ("hetero_3arch", hetero_pt),
    ):
        onnx_p = tmp_path / f"{name}.onnx"
        res_ox = export_classifier_onnx(ckpt_p, onnx_p, opset=17, verify_parity=True)
        assert res_ox["parity"]["passed"] is True, f"{name} ONNX parity failed: {res_ox}"
        assert res_ox["parity"]["max_prob_diff"] < 1e-4
        assert res_ox["parity"]["max_attn_diff"] < 1e-4

    # 3. Auto-load Heterogeneous 3-Arch ONNX via edge_runtime & match PyTorch across batch sizes
    ox_hetero = load_fall_classifier(tmp_path / "hetero_3arch.onnx", device="cpu", backend="auto")
    assert isinstance(ox_hetero, OnnxFallClassifier)
    rng = np.random.default_rng(123)
    for bs in (1, 3):
        x_in = rng.normal(0.0, 1.0, size=(bs, 30, FEATURE_DIM)).astype(np.float32)
        p_pt, a_pt, j_pt = clf_hetero.predict_with_explanation(x_in)
        p_ox, a_ox, j_ox = ox_hetero.predict_with_explanation(x_in)
        np.testing.assert_allclose(p_ox, p_pt, atol=1e-4)
        np.testing.assert_allclose(a_ox, a_pt, atol=1e-4)
        np.testing.assert_allclose(j_ox, j_pt, atol=1e-4)

    # 4. Offline Explainability (IG + SHAP suite) on Heterogeneous 3-Arch Ensemble
    bg = ood_raw[:4]
    ev = ood_raw[:2]
    std_bg = standardize_features(build_features(bg), clf_hetero.meta.mean, clf_hetero.meta.std)
    std_ev = standardize_features(build_features(ev), clf_hetero.meta.mean, clf_hetero.meta.std)
    ig_vals, used_method = compute_shap_attributions(clf_hetero, std_bg, std_ev, method="ig")
    assert used_method == "integrated_gradients" and ig_vals.shape == (2, 30, FEATURE_DIM)
    assert np.all(np.isfinite(ig_vals))

    expl_summary = run_error_explanation_suite(
        classifier=clf_hetero,
        X_raw_bg=bg,
        X_raw_eval=ev,
        y_eval=ood_y[:2],
        out_dir=tmp_path / "hetero_expl",
        case_names=["HeteroCaseA", "HeteroCaseB"],
        method="shap",
        nsamples=8,
    )
    assert Path(expl_summary["figures"]["feature_groups"]).is_file()
    assert Path(expl_summary["figures"]["coco17_joints"]).is_file()
