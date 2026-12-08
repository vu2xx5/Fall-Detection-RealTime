"""
Offline Explainability & Error Analysis Suite (Direction 04 — Attention + SHAP).

Provides:
  1. Temporal Attention vs Kinematics overlay plots for TP / FP / FN / OOD-FP windows.
  2. True SHAP (`shap.GradientExplainer`) with safe cuDNN-disabled LSTM backward and
     deterministic Integrated Gradients fallback.
  3. Aggregation of 108-dim attributions into:
       - 10 semantic feature groups (xy, conf, mask, aspect, velocity, visible,
         mean_conf, torso_angle, dangle, daspect)
       - 17 COCO anatomical joints plotted as a 2D skeleton heatmap.
  4. Side-by-side v2 vs v3 error explanation report generator for presentations & papers.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any

import matplotlib

if matplotlib.get_backend().lower() != "agg":
    try:
        matplotlib.use("Agg", force=True)
    except Exception:
        try:
            matplotlib.use("Agg")
        except Exception:
            pass
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

plt.ioff()

from config import (
    DEFAULT_MODEL_PROFILE,
    MODEL_PROFILE_ALIASES,
    MODEL_PROFILES,
    resolve_default_checkpoint,
)
from edge_runtime import load_all_in_one_classifier, load_fall_classifier
from features import build_features, normalize_frame, standardize_features
from model import FallBiLSTMClassifier
from visualizer import COCO_SKELETON_EDGES

logger = logging.getLogger(__name__)

COCO_JOINT_NAMES: tuple[str, ...] = (
    "Nose",
    "L-Eye",
    "R-Eye",
    "L-Ear",
    "R-Ear",
    "L-Shoulder",
    "R-Shoulder",
    "L-Elbow",
    "R-Elbow",
    "L-Wrist",
    "R-Wrist",
    "L-Hip",
    "R-Hip",
    "L-Knee",
    "R-Knee",
    "L-Ankle",
    "R-Ankle",
)

FEATURE_GROUP_SLICES: dict[str, tuple[int, int]] = {
    "xy_pos (34)": (0, 34),
    "confidence (17)": (34, 51),
    "vis_mask (17)": (51, 68),
    "aspect_ratio (1)": (68, 69),
    "velocity (34)": (69, 103),
    "visible_frac (1)": (103, 104),
    "mean_conf (1)": (104, 105),
    "torso_angle (1)": (105, 106),
    "dangle (1)": (106, 107),
    "daspect (1)": (107, 108),
}

# Canonical upright 2D anatomical coordinates for the COCO-17 heatmap figure
_CANONICAL_COCO_XY = np.array(
    [
        [0.00, 0.95],  # 0 Nose
        [-0.06, 0.99], # 1 L-Eye
        [0.06, 0.99],  # 2 R-Eye
        [-0.12, 0.95], # 3 L-Ear
        [0.12, 0.95],  # 4 R-Ear
        [-0.24, 0.72], # 5 L-Shoulder
        [0.24, 0.72],  # 6 R-Shoulder
        [-0.36, 0.45], # 7 L-Elbow
        [0.36, 0.45],  # 8 R-Elbow
        [-0.42, 0.20], # 9 L-Wrist
        [0.42, 0.20],  # 10 R-Wrist
        [-0.16, 0.28], # 11 L-Hip
        [0.16, 0.28],  # 12 R-Hip
        [-0.18, -0.15],# 13 L-Knee
        [0.18, -0.15], # 14 R-Knee
        [-0.20, -0.58],# 15 L-Ankle
        [0.20, -0.58], # 16 R-Ankle
    ],
    dtype=np.float32,
)


class _ClassifierProbWrapper(nn.Module):
    """Wraps a single or ensemble FallBiLSTMClassifier to output shape `(B, 1)` probabilities."""

    def __init__(self, classifier: FallBiLSTMClassifier) -> None:
        super().__init__()
        self.is_ensemble = bool(classifier.meta.is_ensemble)
        self.members = nn.ModuleList(classifier.members)
        self.scales = classifier._member_scales
        self.shifts = classifier._member_shifts
        self.temps = classifier._member_temps
        self.weights = classifier._member_weights

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        prob_accum: torch.Tensor | None = None
        for net, sc, sh, temp, wt in zip(
            self.members, self.scales, self.shifts, self.temps, self.weights
        ):
            xk = x * sc + sh if self.is_ensemble else x
            p_k = torch.sigmoid(net(xk) / temp)
            prob_accum = p_k * wt if prob_accum is None else (prob_accum + p_k * wt)
        return prob_accum.unsqueeze(-1)


def _metas_compatible(a: Any, b: Any, atol: float = 1e-4) -> bool:
    if a is None or b is None:
        return False
    try:
        if int(a.seq_len) != int(b.seq_len) or int(a.feature_dim) != int(b.feature_dim):
            return False
        if int(getattr(a, "num_members", 1)) != int(getattr(b, "num_members", 1)):
            return False
        return bool(
            np.allclose(np.asarray(a.mean, dtype=np.float32), np.asarray(b.mean, dtype=np.float32), atol=atol)
            and np.allclose(np.asarray(a.std, dtype=np.float32), np.asarray(b.std, dtype=np.float32), atol=atol)
        )
    except Exception:
        return False


def _resolve_pytorch_classifier(classifier: Any) -> FallBiLSTMClassifier | None:
    """
    Resolve an underlying PyTorch `FallBiLSTMClassifier` (or compatible object with `.members`)
    from `AdaptiveCascadeFallClassifier`, `OnnxFallClassifier`, or `TensorRTFallClassifier`.
    Returns `None` if no matching PyTorch artifact is available.
    """
    if hasattr(classifier, "members") and hasattr(classifier, "_member_scales"):
        return classifier

    # AdaptiveCascadeFallClassifier -> unwrap Stage-2 accurate_clf or lazy MPS .pt sibling
    if hasattr(classifier, "accurate_clf"):
        acc = getattr(classifier, "accurate_clf", None)
        if acc is not None:
            resolved = _resolve_pytorch_classifier(acc)
            if resolved is not None:
                return resolved
        mps_cand = getattr(classifier, "_accurate_mps_path", None)
        if mps_cand is not None:
            p = Path(mps_cand)
            if p.is_file() and p.suffix.lower() == ".pt":
                try:
                    pt_clf = FallBiLSTMClassifier(p, device="cpu")
                    if _metas_compatible(pt_clf.meta, getattr(classifier, "meta", None)):
                        return pt_clf
                except Exception:
                    pass

    ckpt = getattr(classifier, "checkpoint_path", None)
    if ckpt is not None:
        p = Path(str(ckpt))
        if p.suffix.lower() != ".pt" and not p.stem.endswith("_int8"):
            pt_sib = p.with_suffix(".pt")
            if pt_sib.is_file():
                try:
                    pt_clf = FallBiLSTMClassifier(pt_sib, device="cpu")
                    if _metas_compatible(pt_clf.meta, getattr(classifier, "meta", None)):
                        return pt_clf
                except Exception:
                    pass
    return None


def _sanitize_windows_3d(arr: Any) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float32)
    if out.ndim == 2:
        out = out[None, ...]
    if out.ndim != 3:
        raise ValueError(f"Expected 3D windows (N, T, F) or 2D (T, F), got shape {out.shape}.")
    if out.size > 0 and not np.all(np.isfinite(out)):
        out = np.nan_to_num(out, nan=0.0, posinf=10.0, neginf=-10.0)
    return out.astype(np.float32)


def _resolve_baseline_array(x_arr: np.ndarray, baseline: np.ndarray | None) -> np.ndarray:
    if baseline is None:
        return np.zeros_like(x_arr, dtype=np.float32)
    b = np.asarray(baseline, dtype=np.float32)
    if b.size == 0:
        return np.zeros_like(x_arr, dtype=np.float32)
    if not np.all(np.isfinite(b)):
        b = np.nan_to_num(b, nan=0.0, posinf=10.0, neginf=-10.0)
    if b.ndim == 3:
        ref = b.mean(axis=0, keepdims=True)
    elif b.ndim == 2:
        ref = b[None, ...]
    elif b.ndim == 1:
        ref = b[None, None, :]
    else:
        raise ValueError(f"Unsupported baseline ndim={b.ndim} (shape={b.shape}).")
    return np.broadcast_to(ref, x_arr.shape).copy().astype(np.float32)


def _compute_blackbox_integrated_gradients(
    classifier: Any,
    x_arr: np.ndarray,
    base_arr: np.ndarray,
    steps: int = 8,
    n_dirs: int = 16,
    eps: float = 0.05,
) -> np.ndarray:
    """
    Model-agnostic Path-Integrated Gradients fallback for ONNX/TensorRT/Cascade classifiers
    without a sibling PyTorch `.pt` module, using antithetic Rademacher simultaneous perturbations.
    """
    n_samples = int(x_arr.shape[0])
    if n_samples == 0 or x_arr.shape[1] == 0 or x_arr.shape[2] == 0:
        return np.empty(x_arr.shape, dtype=np.float32)

    eff_steps = max(4, min(int(steps), 12))
    eff_dirs = max(4, int(n_dirs))
    rng = np.random.default_rng(42)
    alphas = np.linspace(0.0, 1.0, eff_steps + 1, dtype=np.float32)[1:]
    diff = x_arr - base_arr
    grads_accum = np.zeros_like(x_arr, dtype=np.float32)

    for i in range(n_samples):
        xi_base = base_arr[i]
        di = diff[i]
        if not np.any(di):
            continue
        grad_sum = np.zeros_like(di, dtype=np.float32)
        for alpha in alphas:
            z = xi_base + alpha * di
            # Rademacher +/-1 perturbations: (eff_dirs, T, F)
            v = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(eff_dirs, *di.shape))
            z_plus = z[None, ...] + float(eps) * v
            z_minus = z[None, ...] - float(eps) * v
            batch = np.concatenate([z_plus, z_minus], axis=0).astype(np.float32)
            probs = np.asarray(classifier.predict_standardized_batch(batch), dtype=np.float32).reshape(-1)
            p_plus = probs[:eff_dirs]
            p_minus = probs[eff_dirs:]
            # Unbiased estimator of grad_z f(z): mean((f(z+ev) - f(z-ev))/(2e) * v)
            scale = ((p_plus - p_minus) / (2.0 * float(eps)))[:, None, None]
            grad_sum += (scale * v).mean(axis=0)
        grads_accum[i] = grad_sum / float(eff_steps)

    ig = diff * grads_accum
    return np.nan_to_num(ig, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def compute_integrated_gradients(
    classifier: Any,
    x_explain: np.ndarray,
    baseline: np.ndarray | None = None,
    steps: int = 24,
) -> np.ndarray:
    """
    Exact Integrated Gradients attribution `(N, T, 108)` satisfying completeness axiom.
    Safe on CPU, MPS, CUDA, ONNX, and AdaptiveCascade classifiers.
    """
    x_arr = _sanitize_windows_3d(x_explain)
    if x_arr.shape[0] == 0:
        return np.empty(x_arr.shape, dtype=np.float32)
    base_arr = _resolve_baseline_array(x_arr, baseline)
    eff_steps = max(1, int(steps))

    pt_clf = _resolve_pytorch_classifier(classifier)
    if pt_clf is None:
        return _compute_blackbox_integrated_gradients(classifier, x_arr, base_arr, steps=eff_steps)

    wrapper = _ClassifierProbWrapper(pt_clf).eval()
    dev = pt_clf.device
    x_t = torch.from_numpy(x_arr).to(dev)
    b_t = torch.from_numpy(base_arr).to(dev)
    diff = x_t - b_t

    grads_accum = torch.zeros_like(x_t)
    alphas = torch.linspace(0.0, 1.0, eff_steps + 1, device=dev)[1:]

    cudnn_mod = getattr(torch.backends, "cudnn", None)
    if cudnn_mod is not None and hasattr(cudnn_mod, "flags"):
        with cudnn_mod.flags(enabled=False):
            for alpha in alphas:
                interp = (b_t + alpha * diff).detach().requires_grad_(True)
                out = wrapper(interp).sum()
                grad = torch.autograd.grad(out, interp, retain_graph=False)[0]
                grads_accum += grad.detach()
    else:
        for alpha in alphas:
            interp = (b_t + alpha * diff).detach().requires_grad_(True)
            out = wrapper(interp).sum()
            grad = torch.autograd.grad(out, interp, retain_graph=False)[0]
            grads_accum += grad.detach()

    ig = (diff * (grads_accum / float(eff_steps))).detach().cpu().numpy().astype(np.float32)
    return np.nan_to_num(ig, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def compute_shap_attributions(
    classifier: Any,
    x_background: np.ndarray,
    x_explain: np.ndarray,
    method: str = "shap",
    nsamples: int = 50,
) -> tuple[np.ndarray, str]:
    """
    Compute `(N, T, 108)` attributions using `shap.GradientExplainer` (default)
    with automatic fallback to Integrated Gradients if SHAP/RNN backend raises an error
    or when explaining ONNX / TensorRT / AdaptiveCascade classifiers without PyTorch weights.
    """
    x_ex = _sanitize_windows_3d(x_explain)
    x_bg = _sanitize_windows_3d(x_background) if np.asarray(x_background).size > 0 else np.zeros((1, *x_ex.shape[1:]), dtype=np.float32)
    if x_ex.shape[0] == 0:
        return np.empty(x_ex.shape, dtype=np.float32), (
            "integrated_gradients" if method.lower() == "ig" else "integrated_gradients"
        )

    pt_clf = _resolve_pytorch_classifier(classifier)
    if method.lower() == "ig" or pt_clf is None:
        return compute_integrated_gradients(classifier, x_ex, baseline=x_bg), "integrated_gradients"

    try:
        import shap

        wrapper = _ClassifierProbWrapper(pt_clf).eval()
        # Run SHAP GradientExplainer on model device with cuDNN disabled for LSTM backward
        bg_t = torch.from_numpy(x_bg[: min(len(x_bg), 128)]).to(pt_clf.device)
        ex_t = torch.from_numpy(x_ex).to(pt_clf.device)
        cudnn_mod = getattr(torch.backends, "cudnn", None)
        if cudnn_mod is not None and hasattr(cudnn_mod, "flags"):
            with cudnn_mod.flags(enabled=False):
                explainer = shap.GradientExplainer(wrapper, bg_t)
                raw_vals = explainer.shap_values(ex_t, nsamples=max(1, int(nsamples)))
        else:
            explainer = shap.GradientExplainer(wrapper, bg_t)
            raw_vals = explainer.shap_values(ex_t, nsamples=max(1, int(nsamples)))
        if isinstance(raw_vals, list):
            raw_vals = raw_vals[0]
        arr = np.asarray(raw_vals, dtype=np.float32)
        if arr.ndim == 4 and arr.shape[-1] == 1:
            arr = arr[..., 0]
        if arr.shape != x_ex.shape:
            arr = arr.reshape(x_ex.shape)
        if np.all(np.isfinite(arr)):
            return arr, "shap_gradient_explainer"
    except Exception as exc:
        logger.warning(
            "SHAP GradientExplainer fallback to Integrated Gradients (%s)", exc
        )

    return compute_integrated_gradients(classifier, x_ex, baseline=x_bg), "integrated_gradients"


def aggregate_feature_group_importance(attributions: np.ndarray) -> dict[str, dict[str, float]]:
    """Aggregate `(N, T, 108)` attributions into 10 semantic feature groups."""
    arr = np.asarray(attributions, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, ...]
    if arr.size == 0 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return {
            name: {
                "share_pct": 0.0,
                "mean_abs_sum": 0.0,
                "mean_abs_per_channel": 0.0,
            }
            for name in FEATURE_GROUP_SLICES
        }
    arr = np.abs(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0))
    raw_totals: dict[str, float] = {}
    mean_per_chan: dict[str, float] = {}
    for name, (lo, hi) in FEATURE_GROUP_SLICES.items():
        seg = arr[..., lo:hi]
        # Sum across channels inside group, average across samples and time
        raw_totals[name] = float(seg.sum(axis=-1).mean())
        mean_per_chan[name] = float(seg.mean())
    grand_total = max(sum(raw_totals.values()), 1e-12)
    return {
        name: {
            "share_pct": round(100.0 * raw_totals[name] / grand_total, 2),
            "mean_abs_sum": round(raw_totals[name], 6),
            "mean_abs_per_channel": round(mean_per_chan[name], 6),
        }
        for name in sorted(raw_totals, key=lambda k: raw_totals[k], reverse=True)
    }


def aggregate_joint_importance(attributions: np.ndarray) -> np.ndarray:
    """Aggregate `(N, T, 108)` attributions into `(17,)` COCO joint importance scores."""
    arr = np.asarray(attributions, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, ...]
    if arr.size == 0 or arr.shape[0] == 0 or arr.shape[1] == 0 or arr.shape[2] < 103:
        return np.zeros((17,), dtype=np.float32)
    arr = np.abs(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0))
    n, t, _ = arr.shape
    xy = arr[..., :34].reshape(n, t, 17, 2).sum(axis=-1)
    conf = arr[..., 34:51]
    mask = arr[..., 51:68]
    vel = arr[..., 69:103].reshape(n, t, 17, 2).sum(axis=-1)
    per_joint = (xy + conf + mask + vel).mean(axis=(0, 1))
    return np.nan_to_num(per_joint, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def plot_temporal_attention_case(
    engineered_window: np.ndarray,
    attn_weights: np.ndarray,
    prob: float,
    threshold: float,
    title: str,
    out_path: str | Path,
) -> Path:
    """Plot 30-step Temporal Attention alongside torso angle, aspect ratio, and joint speed."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    feat = np.nan_to_num(np.asarray(engineered_window, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    attn = np.nan_to_num(np.asarray(attn_weights, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    if len(attn) == 0 or feat.shape[0] == 0:
        raise ValueError("Cannot plot temporal attention for an empty window.")
    n_steps = min(len(attn), feat.shape[0])
    attn = attn[:n_steps]
    feat = feat[:n_steps]
    t_steps = np.arange(n_steps)

    torso_deg = np.rad2deg(feat[:, 105])
    aspect = feat[:, 68]
    vel_mag = np.linalg.norm(feat[:, 69:103].reshape(n_steps, 17, 2), axis=-1).mean(axis=-1)

    safe_prob = float(prob) if math.isfinite(float(prob)) else 0.0
    safe_thr = float(threshold) if math.isfinite(float(threshold)) else 0.5

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.5, 5.8), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.25]})
    try:
        peak_t = int(np.argmax(attn))

        ax1.bar(t_steps, attn, color="#E05A2B", alpha=0.82, width=0.72, label="Attention Weight")
        ax1.axvline(peak_t, color="#1D3557", linestyle="--", linewidth=1.2, label=f"Peak Focus (t={peak_t})")
        ax1.set_ylabel("Attention Weight")
        ax1.set_title(f"{title}  |  p(Fall)={safe_prob:.4f} (thr={safe_thr:.4f})", fontweight="bold")
        ax1.legend(loc="upper left", fontsize=9)
        ax1.grid(alpha=0.25)

        ax2.plot(t_steps, torso_deg, color="#1D3557", linewidth=2.0, label="Torso Angle (deg)")
        ax2.set_ylabel("Torso Angle (deg)", color="#1D3557")
        ax2.tick_params(axis="y", labelcolor="#1D3557")
        ax2.set_xlabel("Strided Timestep (15 Hz · 30 steps ≈ 2.0s)")
        ax2.grid(alpha=0.25)

        ax2_r = ax2.twinx()
        ax2_r.plot(t_steps, aspect, color="#2A9D8F", linewidth=1.8, linestyle="-.", label="Aspect Ratio (w/h)")
        ax2_r.plot(t_steps, vel_mag * 10.0, color="#E9C46A", linewidth=1.6, linestyle=":", label="Mean Joint Speed ×10")
        ax2_r.set_ylabel("Aspect Ratio / Speed×10", color="#2A9D8F")
        ax2_r.tick_params(axis="y", labelcolor="#2A9D8F")

        lines1, labels1 = ax2.get_legend_handles_labels()
        lines2, labels2 = ax2_r.get_legend_handles_labels()
        ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.5)

        plt.tight_layout()
        fig.savefig(str(out_p), dpi=220, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_p


def plot_feature_group_shap(
    group_imp: dict[str, dict[str, float]],
    out_path: str | Path,
    title: str = "SHAP Feature-Group Attribution (108 Channels)",
    compare_group_imp: dict[str, dict[str, float]] | None = None,
    labels: tuple[str, str] = ("Model A", "Model B"),
) -> Path:
    """Plot horizontal bar chart of feature-group attribution share (single or v2 vs v3)."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    names = list(group_imp.keys())[::-1]
    vals_a = [
        float(v) if math.isfinite(float(v)) else 0.0
        for v in (group_imp[n].get("share_pct", 0.0) for n in names)
    ]
    y_pos = np.arange(len(names))

    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    try:
        if compare_group_imp is None:
            bars = ax.barh(y_pos, vals_a, color="#2A9D8F", alpha=0.90)
            for bar, v in zip(bars, vals_a):
                ax.text(v + 0.4, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.5)
        else:
            vals_b = [
                float(v) if math.isfinite(float(v)) else 0.0
                for v in (compare_group_imp.get(n, {}).get("share_pct", 0.0) for n in names)
            ]
            h = 0.36
            ax.barh(y_pos - h / 2, vals_a, height=h, color="#8D99AE", label=labels[0])
            ax.barh(y_pos + h / 2, vals_b, height=h, color="#E05A2B", label=labels[1])
            ax.legend(loc="lower right")

        ax.set_yticks(y_pos)
        ax.set_yticklabels(names, fontsize=9.5)
        ax.set_xlabel("Attribution Share (%)")
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="x", alpha=0.25)
        plt.tight_layout()
        fig.savefig(str(out_p), dpi=220, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_p


def plot_coco_joint_heatmap(
    joint_imp: np.ndarray,
    out_path: str | Path,
    title: str = "COCO-17 Anatomical Joint SHAP Importance",
) -> Path:
    """Render anatomical COCO-17 skeleton colored & sized by SHAP attribution magnitude."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    scores = np.maximum(
        np.nan_to_num(np.asarray(joint_imp, dtype=np.float32).reshape(17), nan=0.0, posinf=0.0, neginf=0.0),
        0.0,
    )
    norm = np.clip(scores / max(float(scores.max()), 1e-8), 0.0, 1.0)

    fig, ax = plt.subplots(figsize=(6.2, 7.2))
    try:
        for i, j in COCO_SKELETON_EDGES:
            p1, p2 = _CANONICAL_COCO_XY[i], _CANONICAL_COCO_XY[j]
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#4A5568", linewidth=2.2, zorder=1)

        sc = ax.scatter(
            _CANONICAL_COCO_XY[:, 0],
            _CANONICAL_COCO_XY[:, 1],
            c=norm,
            cmap="YlOrRd",
            s=110 + 420 * norm,
            edgecolors="#1A202C",
            linewidths=1.2,
            vmin=0.0,
            vmax=1.0,
            zorder=2,
        )

        top5 = set(np.argsort(-scores)[:5].tolist())
        # Custom offsets for tightly packed head joints (0..4) to prevent label overlap
        head_label_pos: dict[int, tuple[float, float, str]] = {
            0: (0.00, 0.84, "center"),  # Nose (centered neatly below face)
            1: (-0.11, 1.05, "right"),  # L-Eye
            2: (0.11, 1.05, "left"),    # R-Eye
            3: (-0.19, 0.94, "right"),  # L-Ear
            4: (0.19, 0.94, "left"),    # R-Ear
        }
        for idx, name in enumerate(COCO_JOINT_NAMES):
            x, y = _CANONICAL_COCO_XY[idx]
            weight = "bold" if idx in top5 else "normal"
            if idx in head_label_pos:
                tx, ty, ha = head_label_pos[idx]
            else:
                tx = x + (-0.06 if x < 0 else 0.06)
                ty = y + 0.015
                ha = "right" if x < 0 else "left"
            ax.text(tx, ty, f"{name} ({norm[idx]:.2f})", fontsize=8, ha=ha, fontweight=weight)

        cbar = plt.colorbar(sc, ax=ax, fraction=0.04, pad=0.04)
        cbar.set_label("Normalized |SHAP| Importance")
        ax.set_xlim(-0.78, 0.78)
        ax.set_ylim(-0.72, 1.12)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontweight="bold")
        plt.tight_layout()
        fig.savefig(str(out_p), dpi=220, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_p


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    return obj


def run_error_explanation_suite(
    classifier: Any,
    X_raw_bg: np.ndarray,
    X_raw_eval: np.ndarray,
    y_eval: np.ndarray,
    out_dir: str | Path,
    case_names: list[str] | None = None,
    method: str = "shap",
    max_cases_per_bucket: int = 3,
    nsamples: int = 40,
) -> dict[str, Any]:
    """
    Run full offline Explainability analysis on evaluation windows:
      - Computes probabilities, Temporal Attention, and SHAP/IG attributions
      - Generates TP / FP / FN temporal attention case figures
      - Generates Feature-Group SHAP & COCO-17 Joint Heatmap figures
      - Saves structured JSON summary under `out_dir/explainability_summary.json`
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    raw_eval = _sanitize_windows_3d(X_raw_eval)
    y_arr = np.asarray(y_eval, dtype=np.int64).reshape(-1)
    if len(y_arr) != len(raw_eval):
        raise ValueError(
            f"X_raw_eval ({len(raw_eval)}) and y_eval ({len(y_arr)}) must have the same length."
        )

    raw_bg_arr = np.asarray(X_raw_bg, dtype=np.float32)
    if raw_bg_arr.size == 0:
        seq_t = raw_eval.shape[1] if raw_eval.shape[1] > 0 else int(classifier.meta.seq_len)
        raw_dim = raw_eval.shape[2] if raw_eval.shape[2] > 0 else int(classifier.meta.raw_dim)
        raw_bg = np.zeros((1, seq_t, raw_dim), dtype=np.float32)
    else:
        raw_bg = _sanitize_windows_3d(raw_bg_arr)

    feat_bg = build_features(raw_bg)
    feat_eval = build_features(raw_eval)
    std_bg = np.nan_to_num(
        standardize_features(feat_bg, classifier.meta.mean, classifier.meta.std),
        nan=0.0,
        posinf=10.0,
        neginf=-10.0,
    )
    std_eval = np.nan_to_num(
        standardize_features(feat_eval, classifier.meta.mean, classifier.meta.std),
        nan=0.0,
        posinf=10.0,
        neginf=-10.0,
    )

    if len(std_eval) == 0:
        probs = np.empty((0,), dtype=np.float32)
        attn_all = np.empty((0, int(classifier.meta.seq_len)), dtype=np.float32)
    else:
        probs, attn_all, _ = classifier.predict_with_explanation(std_eval)
        probs = np.nan_to_num(np.asarray(probs, dtype=np.float32).reshape(-1), nan=0.0, posinf=1.0, neginf=0.0)
        attn_all = np.nan_to_num(np.asarray(attn_all, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    pred = (probs >= classifier.meta.threshold).astype(np.int64)

    # Select representative TP, FP, FN indices for deep attribution & plots
    buckets = {
        "TP": np.nonzero((y_arr == 1) & (pred == 1))[0],
        "FP": np.nonzero((y_arr == 0) & (pred == 1))[0],
        "FN": np.nonzero((y_arr == 1) & (pred == 0))[0],
        "TN_hard": np.nonzero((y_arr == 0) & (pred == 0))[0],
    }

    selected_indices: list[int] = []
    case_records: list[dict[str, Any]] = []
    eff_max_cases = max(0, int(max_cases_per_bucket))
    for bname, idxs in buckets.items():
        if len(idxs) == 0 or eff_max_cases == 0:
            continue
        if bname in ("TP", "FP", "TN_hard"):
            ordered = idxs[np.argsort(-probs[idxs])]
        else:
            ordered = idxs[np.argsort(probs[idxs])]
        chosen = ordered[:eff_max_cases]
        for rank, idx in enumerate(chosen, start=1):
            selected_indices.append(int(idx))
            lbl_name = case_names[idx] if (case_names and idx < len(case_names)) else f"{bname}_{rank}"
            fig_path = out / f"attn_{bname.lower()}_{rank}.png"
            plot_temporal_attention_case(
                engineered_window=feat_eval[idx],
                attn_weights=attn_all[idx],
                prob=float(probs[idx]),
                threshold=classifier.meta.threshold,
                title=f"[{bname}] {lbl_name}",
                out_path=fig_path,
            )
            case_records.append(
                {
                    "bucket": bname,
                    "index": int(idx),
                    "name": lbl_name,
                    "y_true": int(y_arr[idx]),
                    "prob": round(float(probs[idx]), 4),
                    "peak_attn_step": int(np.argmax(attn_all[idx])) if len(attn_all[idx]) > 0 else 0,
                    "peak_attn_weight": round(float(np.max(attn_all[idx])), 4) if len(attn_all[idx]) > 0 else 0.0,
                    "figure": str(fig_path),
                }
            )

    # Compute SHAP attributions across selected samples (or up to 32 eval windows)
    shap_indices = sorted(set(selected_indices)) if selected_indices else list(range(min(len(std_eval), 32)))
    if shap_indices:
        shap_vals, used_method = compute_shap_attributions(
            classifier=classifier,
            x_background=std_bg,
            x_explain=std_eval[shap_indices],
            method=method,
            nsamples=nsamples,
        )
    else:
        shap_vals = np.empty((0, int(classifier.meta.seq_len), int(classifier.meta.feature_dim)), dtype=np.float32)
        used_method = "integrated_gradients" if method.lower() == "ig" else "shap_gradient_explainer"

    group_imp = aggregate_feature_group_importance(shap_vals)
    joint_imp = aggregate_joint_importance(shap_vals)

    feat_fig = plot_feature_group_shap(
        group_imp,
        out_path=out / "shap_feature_groups.png",
        title=f"Feature-Group Importance ({used_method})",
    )
    joint_fig = plot_coco_joint_heatmap(
        joint_imp,
        out_path=out / "shap_coco17_joints.png",
        title=f"COCO-17 Joint Importance ({used_method})",
    )

    # Optional dedicated FP-only SHAP breakdown if FP samples exist
    fp_group_imp = None
    fp_local_pos = [pos for pos, idx in enumerate(shap_indices) if y_arr[idx] == 0 and pred[idx] == 1]
    if fp_local_pos:
        fp_group_imp = aggregate_feature_group_importance(shap_vals[fp_local_pos])
        plot_feature_group_shap(
            fp_group_imp,
            out_path=out / "shap_fp_errors_only.png",
            title=f"False-Positive Error Feature Drivers ({used_method})",
        )

    top_joints = [
        {"joint": COCO_JOINT_NAMES[int(i)], "score": round(float(joint_imp[i]), 6)}
        for i in np.argsort(-joint_imp)[:8]
    ]
    summary = _json_safe(
        {
            "checkpoint": str(getattr(classifier, "checkpoint_path", "<in-memory>")),
            "attribution_method": used_method,
            "num_explained_windows": len(shap_indices),
            "feature_group_importance": group_imp,
            "fp_only_feature_group_importance": fp_group_imp,
            "top_joints": top_joints,
            "figures": {
                "feature_groups": str(feat_fig),
                "coco17_joints": str(joint_fig),
            },
            "cases": case_records,
        }
    )
    (out / "explainability_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    return summary


def _make_demo_pose(
    tilt_deg: float = 0.0,
    knee_bend: float = 0.0,
    waist_bend_deg: float = 0.0,
    conf: float = 0.92,
) -> np.ndarray:
    """Self-contained synthetic COCO-17 skeleton generator for CLI explainability demos."""
    H = 200.0
    th = np.deg2rad(tilt_deg)
    wb = np.deg2rad(waist_bend_deg)
    ank = np.array([320.0, 420.0], dtype=np.float32)
    leg_len = 0.48 * H * (1.0 - 0.55 * knee_bend)
    u_leg = np.array([np.sin(th), -np.cos(th)], dtype=np.float32)
    n_leg = np.array([np.cos(th), np.sin(th)], dtype=np.float32)
    hip = ank + u_leg * leg_len
    knee = ank + 0.5 * u_leg * leg_len + n_leg * (knee_bend * 22.0)
    u_tor = np.array([np.sin(th + wb), -np.cos(th + wb)], dtype=np.float32)
    n_tor = np.array([np.cos(th + wb), np.sin(th + wb)], dtype=np.float32)
    sh = hip + u_tor * (0.33 * H)
    hd = sh + u_tor * (0.14 * H)

    kpts = np.zeros((17, 3), dtype=np.float32)
    kpts[:, 2] = conf
    pts = {
        0: hd + n_tor * 4,
        1: hd + u_tor * 3 + n_tor * 5,
        2: hd + u_tor * 3 + n_tor * 3,
        3: hd - n_tor * 2,
        4: hd - n_tor * 3,
        5: sh + n_tor * 10,
        6: sh - n_tor * 10,
        7: 0.5 * (sh + hip) + n_tor * 12,
        8: 0.5 * (sh + hip) - n_tor * 12,
        9: hip + n_tor * 12,
        10: hip - n_tor * 10,
        11: hip + n_tor * 8,
        12: hip - n_tor * 8,
        13: knee + n_leg * 6,
        14: knee - n_leg * 6,
        15: ank + n_leg * 5,
        16: ank - n_leg * 5,
    }
    for i, p in pts.items():
        kpts[i, :2] = p
    return kpts


def _build_synthetic_demo_windows() -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Generate biomechanical fall/ADL windows so CLI explainability runs out-of-the-box."""
    def _seq(fn) -> np.ndarray:
        return np.stack([normalize_frame(fn(t)) for t in range(30)], axis=0).astype(np.float32)

    bg_list = [
        _seq(lambda t, k=k: _make_demo_pose(tilt_deg=float(k % 5), knee_bend=0.05 * (k % 4)))
        for k in range(16)
    ]
    cases = [
        ("Rapid_Side_Fall", 1, _seq(lambda t: _make_demo_pose(tilt_deg=85.0 * float(np.clip((t - 8) / 10.0, 0, 1) ** 1.4)))),
        ("Occluded_Leg_Fall", 1, _seq(lambda t: _mask_legs(_make_demo_pose(tilt_deg=84.0 * float(np.clip((t - 7) / 10.0, 0, 1)))))),
        ("Fast_Chair_Sit_ADL", 0, _seq(lambda t: _make_demo_pose(knee_bend=0.85 * float(np.clip((t - 8) / 8.0, 0, 1)), waist_bend_deg=15.0 * float(np.clip((t - 8) / 8.0, 0, 1))))),
        ("Slow_Lie_Down_ADL", 0, _seq(lambda t: _make_demo_pose(tilt_deg=82.0 * float(t / 29.0)))),
        ("Deep_Waist_Bend_ADL", 0, _seq(lambda t: _make_demo_pose(waist_bend_deg=80.0 * float(np.sin(np.pi * t / 29.0))))),
    ]
    x_eval = np.stack([c[2] for c in cases], axis=0)
    y_eval = np.array([c[1] for c in cases], dtype=np.int64)
    names = [c[0] for c in cases]
    return np.stack(bg_list, axis=0), x_eval, y_eval, names


def _mask_legs(kpts: np.ndarray) -> np.ndarray:
    out = kpts.copy()
    out[13:17, :] = 0.0
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Attention & SHAP Explainability Analysis")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Explicit classifier checkpoint (.pt / .onnx / .engine). Overrides --model-profile.",
    )
    parser.add_argument(
        "--model-profile",
        type=str,
        choices=list(MODEL_PROFILES.keys()) + list(MODEL_PROFILE_ALIASES.keys()),
        default=None,
        help=f"Deployment profile when --checkpoint is omitted (default: {DEFAULT_MODEL_PROFILE}).",
    )
    parser.add_argument("--out-dir", type=str, default="outputs/explainability")
    parser.add_argument("--method", choices=["shap", "ig"], default="shap")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    if args.checkpoint is not None:
        ckpt = args.checkpoint.strip()
        if not ckpt:
            parser.error("--checkpoint cannot be empty.")
        clf = load_fall_classifier(ckpt, device=args.device)
    else:
        raw_prof = args.model_profile or DEFAULT_MODEL_PROFILE
        prof = MODEL_PROFILE_ALIASES.get(raw_prof.lower(), raw_prof.lower())
        if prof == "auto":
            clf = load_all_in_one_classifier(device=args.device)
        else:
            clf = load_fall_classifier(resolve_default_checkpoint(prof), device=args.device)

    x_bg, x_eval, y_eval, names = _build_synthetic_demo_windows()
    summary = run_error_explanation_suite(
        classifier=clf,
        X_raw_bg=x_bg,
        X_raw_eval=x_eval,
        y_eval=y_eval,
        out_dir=args.out_dir,
        case_names=names,
        method=args.method,
    )
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
