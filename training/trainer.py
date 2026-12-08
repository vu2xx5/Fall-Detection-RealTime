"""
Multi-Seed Trainer, Source-Balanced + 2-Stage Hard Negative Mining loop,
and 2-Level Evaluation (Raw Window-Level + End-to-End Anti-ADL OOD).
"""

from __future__ import annotations

import copy
import gc
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader

from anti_adl import MultiPersonFallTracker
from config import AntiADLConfig, BiLSTMConfig, PoseTrackingConfig
from model import resolve_device
from training.config import TrainConfig, auto_tune_config_for_gpu
from training.datasets import (
    DynamicSourceHNMSampler,
    RawMemmapFallDataset,
    compute_mean_std_from_raw_chunked,
)
from training.losses import (
    AsymmetricFocalHNMWithLogitsLoss,
    TemperatureScaler,
    choose_threshold_precision_aware,
    sweep_thresholds_by_beta,
)
from training.models import build_model


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ModelEMA:
    """Exponential Moving Average of model weights for smoother OOD generalization."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = float(np.clip(decay, 0.9, 0.9999))
        self.step_count = 0
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().clone().float() for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.step_count += 1
        eff_decay = min(self.decay, (1.0 + self.step_count) / (10.0 + self.step_count))
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(eff_decay).add_(v.detach().float(), alpha=1.0 - eff_decay)
            else:
                self.shadow[k] = v.detach().clone()

    def state_dict_cpu(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.shadow.items()}


def _resolve_amp_dtype(device: torch.device, use_amp: bool) -> torch.dtype | None:
    if not use_amp or device.type != "cuda":
        return None
    if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _atomic_torch_save(payload: dict[str, Any], target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    try:
        torch.save(payload, str(tmp_path))
        os.replace(str(tmp_path), str(target_path))
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


@torch.inference_mode()
def predict_logits(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    chunks = []
    for batch in loader:
        xb = batch[0].to(device, non_blocking=True)
        logits = model(xb).detach().cpu().numpy().reshape(-1)
        chunks.append(logits)
    return np.concatenate(chunks, axis=0).astype(np.float32) if chunks else np.empty((0,), dtype=np.float32)


def sigmoid_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    raw = np.nan_to_num(np.asarray(logits, dtype=np.float64), nan=0.0, posinf=40.0, neginf=-40.0)
    scaled = np.clip(raw / max(float(temperature), 1e-4), -40.0, 40.0)
    return (1.0 / (1.0 + np.exp(-scaled))).astype(np.float32)


def compute_metrics_dict(
    y: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    groups: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute comprehensive window-level, confusion-matrix, and video-event metrics."""
    y_arr = np.asarray(y, dtype=np.int64).reshape(-1)
    p_arr = np.nan_to_num(np.asarray(probs, dtype=np.float32).reshape(-1), nan=0.0, posinf=1.0, neginf=0.0)
    pred = (p_arr >= float(threshold)).astype(np.int64)

    has_both = len(np.unique(y_arr)) > 1
    cm = confusion_matrix(y_arr, pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    event_recall_val = float("nan")
    adl_fa_val = float("nan")
    if groups is not None:
        g_arr = np.asarray(groups)
        ev_hits, adl_alarms = [], []
        for g in np.unique(g_arr):
            m = g_arr == g
            if y_arr[m].max() > 0:
                ev_hits.append(int(np.any((pred[m] == 1) & (y_arr[m] == 1))))
            else:
                adl_alarms.append(int(np.any(pred[m] == 1)))
        if ev_hits:
            event_recall_val = float(np.mean(ev_hits))
        if adl_alarms:
            adl_fa_val = float(np.mean(adl_alarms))

    return {
        "pr_auc": float(average_precision_score(y_arr, p_arr)) if has_both else float("nan"),
        "roc_auc": float(roc_auc_score(y_arr, p_arr)) if has_both else float("nan"),
        "recall": float(recall_score(y_arr, pred, zero_division=0)),
        "precision": float(precision_score(y_arr, pred, zero_division=0)),
        "f1": float(f1_score(y_arr, pred, zero_division=0)),
        "threshold": float(threshold),
        "event_recall": event_recall_val,
        "adl_video_false_alarm": adl_fa_val,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "fpr": float(fp / max(fp + tn, 1)),
    }


def evaluate_detailed(
    y: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    groups: np.ndarray,
    sources: np.ndarray | None = None,
    quality: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate overall, per-source, and occlusion-bucket metrics."""
    report: dict[str, Any] = {
        "overall": compute_metrics_dict(y, probs, threshold, groups),
        "per_source": {},
        "occlusion_recall": {},
    }
    if sources is not None:
        src_arr = np.asarray(sources)
        for src in np.unique(src_arr):
            m = src_arr == src
            report["per_source"][str(src)] = compute_metrics_dict(
                y[m], probs[m], threshold, groups[m]
            )
    if quality is not None:
        q = np.asarray(quality, dtype=np.float32)
        pred = (probs >= float(threshold)).astype(np.int64)
        for name, mask in (
            ("low_lt_0.35", q < 0.35),
            ("mid_0.35_0.65", (q >= 0.35) & (q < 0.65)),
            ("high_ge_0.65", q >= 0.65),
        ):
            if np.any(mask) and len(np.unique(y[mask])) > 1:
                report["occlusion_recall"][name] = {
                    "n": int(mask.sum()),
                    "recall": float(recall_score(y[mask], pred[mask], zero_division=0)),
                    "precision": float(precision_score(y[mask], pred[mask], zero_division=0)),
                }
    return report


def _extract_positive_segments(labels: np.ndarray) -> list[tuple[int, int]]:
    """Extract contiguous [start, end] (inclusive) positive fall label segments."""
    arr = (np.asarray(labels, dtype=np.int64).reshape(-1) > 0).astype(np.int8)
    if arr.size == 0 or not np.any(arr):
        return []
    padded = np.pad(arr, (1, 1), mode="constant", constant_values=0)
    diffs = np.diff(padded)
    starts = np.nonzero(diffs == 1)[0]
    ends = np.nonzero(diffs == -1)[0] - 1
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def evaluate_ood_with_anti_adl(
    ood_videos: list[dict[str, Any]],
    classifier: Any,
    fps: float = 30.0,
    pose_cfg: PoseTrackingConfig | None = None,
    bilstm_cfg: BiLSTMConfig | None = None,
    anti_adl_cfg: AntiADLConfig | None = None,
    tolerance_frames: int = 60,
) -> dict[str, Any]:
    """
    Quantitatively evaluate End-to-End (Model + 3-Stage Anti-ADL Filter) on full OOD videos
    (e.g. all 30 SAFER Non-Lab videos) using `MultiPersonFallTracker`.

    Supports multi-trial fall videos (e.g., 14-16 fall trials inside one 10-15 minute file)
    by matching each triggered alert frame against actual contiguous ground-truth fall
    segments (`labels == 1`) within `±tolerance_frames`.
    """
    p_cfg = pose_cfg or PoseTrackingConfig()
    b_cfg = bilstm_cfg or BiLSTMConfig()
    a_cfg = anti_adl_cfg or AntiADLConfig()
    tol = max(0, int(tolerance_frames))
    eff_fps = float(fps) if (fps is not None and np.isfinite(fps) and float(fps) > 0.0) else 30.0

    fall_videos_total = 0
    fall_videos_detected = 0
    adl_videos_total = 0
    adl_videos_false_alarm = 0
    total_fall_segments = 0
    total_matched_segments = 0
    total_true_fall_alerts = 0
    total_spurious_alerts = 0
    per_video: list[dict[str, Any]] = []

    for vid in ood_videos:
        tracker = MultiPersonFallTracker(classifier, p_cfg, b_cfg, a_cfg)
        kpts_seq = vid["keypoints"]  # (T, 17, 3)
        labels = np.asarray(vid["labels"], dtype=np.int64).reshape(-1)  # (T,)
        has_fall = bool(vid["has_fall"])

        triggered_frames: list[int] = []
        for f_idx in range(len(kpts_seq)):
            kpts = np.asarray(kpts_seq[f_idx], dtype=np.float32)
            valid = (
                (kpts[:, 2] >= p_cfg.min_keypoint_conf)
                & (kpts[:, 0] > 0)
                & (kpts[:, 1] > 0)
                & np.isfinite(kpts[:, 0])
                & np.isfinite(kpts[:, 1])
                & np.isfinite(kpts[:, 2])
            )
            if np.any(valid):
                x1, y1 = float(kpts[valid, 0].min()) - 8.0, float(kpts[valid, 1].min()) - 8.0
                x2, y2 = float(kpts[valid, 0].max()) + 8.0, float(kpts[valid, 1].max()) + 8.0
            else:
                x1, y1, x2, y2 = 0.0, 0.0, 1.0, 1.0
            bbox = np.array([[x1, y1, x2, y2]], dtype=np.float32)
            t_sec = (f_idx + 1) / eff_fps
            _, events = tracker.process_detections(
                track_ids=np.array([1], dtype=np.int64),
                bboxes_xyxy=bbox,
                keypoints_batch=kpts[None, :, :],
                now_mono=t_sec,
                now_wall=1700000000.0 + t_sec,
            )
            if events:
                triggered_frames.append(f_idx)

        n_frames = len(labels)
        fall_segments = _extract_positive_segments(labels) if has_fall else []
        vid_true_alerts = 0
        vid_spurious_frames: list[int] = []

        if has_fall:
            fall_videos_total += 1
            total_fall_segments += len(fall_segments)

            for tf in triggered_frames:
                win_lo = max(0, int(tf) - tol)
                win_hi = min(n_frames - 1, int(tf) + tol)
                is_true_alert = (
                    n_frames > 0
                    and win_lo <= win_hi
                    and bool(np.any(labels[win_lo : win_hi + 1] > 0))
                )
                if is_true_alert:
                    vid_true_alerts += 1
                else:
                    vid_spurious_frames.append(int(tf))

            matched_seg_indices = {
                seg_idx
                for seg_idx, (seg_s, seg_e) in enumerate(fall_segments)
                if any((seg_s - tol) <= tf <= (seg_e + tol) for tf in triggered_frames)
            }
            vid_matched_segments = len(matched_seg_indices)
            total_matched_segments += vid_matched_segments
            if vid_matched_segments > 0 or vid_true_alerts > 0:
                fall_videos_detected += 1
        else:
            adl_videos_total += 1
            vid_matched_segments = 0
            vid_spurious_frames = [int(tf) for tf in triggered_frames]
            if triggered_frames:
                adl_videos_false_alarm += 1

        vid_spurious_alerts = len(vid_spurious_frames)
        total_true_fall_alerts += vid_true_alerts
        total_spurious_alerts += vid_spurious_alerts

        per_video.append(
            {
                "frame_dir": vid["frame_dir"],
                "has_fall": has_fall,
                "alerts": len(triggered_frames),
                "alert_frames": triggered_frames,
                "fall_segments_total": len(fall_segments),
                "matched_fall_segments": vid_matched_segments,
                "fall_segment_recall": (
                    float(vid_matched_segments / len(fall_segments))
                    if fall_segments
                    else None
                ),
                "true_fall_alerts": vid_true_alerts,
                "spurious_alerts": vid_spurious_alerts,
                "spurious_alert_frames": vid_spurious_frames,
            }
        )

    tp_events = total_true_fall_alerts
    fp_events = total_spurious_alerts
    event_recall = float(fall_videos_detected / max(fall_videos_total, 1)) if fall_videos_total else float("nan")
    event_precision = float(tp_events / (tp_events + fp_events)) if (tp_events + fp_events) > 0 else 1.0
    adl_fa_rate = float(adl_videos_false_alarm / max(adl_videos_total, 1)) if adl_videos_total else 0.0
    fall_segment_recall = (
        float(total_matched_segments / total_fall_segments)
        if total_fall_segments > 0
        else float("nan")
    )

    return {
        "videos_total": len(ood_videos),
        "fall_videos_total": fall_videos_total,
        "fall_videos_detected": fall_videos_detected,
        "adl_videos_total": adl_videos_total,
        "adl_videos_false_alarm": adl_videos_false_alarm,
        "event_recall": event_recall,
        "event_precision": event_precision,
        "ood_video_fall_recall": event_recall,
        "adl_video_false_alarm_rate": adl_fa_rate,
        "ood_adl_false_alarm_rate": adl_fa_rate,
        "fall_segments_total": total_fall_segments,
        "matched_fall_segments": total_matched_segments,
        "fall_segment_recall": fall_segment_recall,
        "true_fall_alerts": total_true_fall_alerts,
        "true_fall_alerts_total": total_true_fall_alerts,
        "spurious_alerts_total": fp_events,
        "tolerance_frames": tol,
        "per_video": per_video,
    }


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _clean_json(obj.tolist())
    return obj


def train_single_seed(
    seed: int,
    X_raw: np.ndarray,
    y_all: np.ndarray,
    groups: np.ndarray,
    sources: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    cfg: TrainConfig,
    device: torch.device,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train one seed with Focal Loss + 2-Stage HNM + Source Balancing + Domain Augmentation."""
    seed_everything(seed)
    ytr, yva = y_all[tr_idx], y_all[va_idx]
    str_tr = sources[tr_idx]

    sampler: DynamicSourceHNMSampler | None = None
    if cfg.use_source_balanced_sampler:
        sampler = DynamicSourceHNMSampler(
            y_train=ytr,
            sources_train=str_tr,
            source_target_weights=cfg.source_target_weights,
            target_pos_ratio=cfg.target_pos_ratio,
            num_samples=min(cfg.epoch_samples, max(len(tr_idx), cfg.batch_size * 4)),
            seed=seed,
        )
        mean, std = compute_mean_std_from_raw_chunked(
            X_raw, tr_idx, chunk_size=cfg.chunk_size, sample_weights=sampler.base_weights
        )
    else:
        mean, std = compute_mean_std_from_raw_chunked(X_raw, tr_idx, chunk_size=cfg.chunk_size)

    train_ds = RawMemmapFallDataset(
        X_raw, y_all, mean, std, indices=tr_idx, train=True, aug_cfg=cfg.aug
    )
    val_ds = RawMemmapFallDataset(
        X_raw, y_all, mean, std, indices=va_idx, train=False
    )

    pin_mem = device.type == "cuda"
    train_dl = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=cfg.num_workers,
        pin_memory=pin_mem,
    )
    val_dl = DataLoader(
        val_ds,
        batch_size=cfg.eval_batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin_mem,
    )

    # Negative-only loader for Epoch-Level Curriculum Hard Negative Mining
    neg_local_indices = np.nonzero(ytr == 0)[0]
    neg_global_indices = tr_idx[neg_local_indices]
    neg_eval_dl: DataLoader | None = None
    if sampler is not None and cfg.loss_hnm.use_epoch_hnm and len(neg_global_indices) > 0:
        neg_eval_ds = RawMemmapFallDataset(
            X_raw, y_all, mean, std, indices=neg_global_indices, train=False
        )
        neg_eval_dl = DataLoader(
            neg_eval_ds,
            batch_size=cfg.eval_batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=pin_mem,
        )

    model = build_model(
        model_name=cfg.model_name,
        in_dim=cfg.in_dim,
        hidden=cfg.hidden,
        dropout=cfg.dropout,
        **cfg.model_kwargs,
    ).to(device)

    amp_dtype = _resolve_amp_dtype(device, cfg.use_amp)
    use_grad_scaler = amp_dtype == torch.float16
    grad_scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler) if hasattr(torch, "amp") else None
    ema = ModelEMA(model, decay=cfg.ema_decay) if cfg.use_ema else None
    ema_eval_model = (
        build_model(
            model_name=cfg.model_name,
            in_dim=cfg.in_dim,
            hidden=cfg.hidden,
            dropout=cfg.dropout,
            **cfg.model_kwargs,
        ).to(device)
        if ema is not None
        else None
    )

    criterion = AsymmetricFocalHNMWithLogitsLoss(cfg.loss_hnm)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    warmup_eps = max(0, min(int(cfg.warmup_epochs), max(cfg.epochs - 1, 0)))
    if cfg.scheduler == "cosine":
        scheduler: Any = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(cfg.epochs - warmup_eps, 1), eta_min=cfg.lr * 0.03
        )
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=3
        )

    best_ap = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_val_logits: np.ndarray | None = None
    best_epoch = 0
    bad_epochs = 0
    history: list[dict[str, float]] = []

    for ep in range(1, cfg.epochs + 1):
        # Linear LR warmup for stable Transformer / ST-GCN start
        if warmup_eps > 0 and ep <= warmup_eps:
            warm_lr = cfg.lr * (float(ep) / float(warmup_eps))
            for pg in optimizer.param_groups:
                pg["lr"] = warm_lr

        # Level B: Refresh Hard Negative Mining weights periodically after warmup
        hnm_stats: dict[str, float] = {}
        if (
            sampler is not None
            and neg_eval_dl is not None
            and ep >= cfg.loss_hnm.hnm_start_epoch
            and (ep - cfg.loss_hnm.hnm_start_epoch) % max(cfg.loss_hnm.hnm_refresh_every, 1) == 0
        ):
            neg_logits = predict_logits(model, neg_eval_dl, device)
            neg_probs = sigmoid_np(neg_logits)
            hnm_stats = sampler.update_hard_negatives(
                local_neg_indices=neg_local_indices,
                neg_probs=neg_probs,
                prob_thresh=cfg.loss_hnm.hnm_prob_thresh,
                boost_scale=cfg.loss_hnm.hnm_boost_scale,
                max_boost=cfg.loss_hnm.hnm_max_boost,
            )

        model.train()
        total_loss = 0.0
        total_seen = 0
        for xb, yb in train_dl:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits = model(xb)
                    loss = criterion(logits, yb)
            else:
                logits = model(xb)
                loss = criterion(logits, yb)

            if use_grad_scaler and grad_scaler is not None:
                grad_scaler.scale(loss).backward()
                grad_scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                grad_scaler.step(optimizer)
                grad_scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()

            if ema is not None:
                ema.update(model)

            total_loss += float(loss.item()) * len(xb)
            total_seen += len(xb)

        val_logits = predict_logits(model, val_dl, device)
        val_probs = sigmoid_np(val_logits)
        val_ap = float(average_precision_score(yva, val_probs)) if len(np.unique(yva)) > 1 else 0.0
        chosen_state_fn = lambda: {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        # Evaluate EMA shadow weights and prefer whichever yields higher validation PR-AUC
        if ema is not None and ema_eval_model is not None and ep >= max(2, warmup_eps):
            ema_eval_model.load_state_dict(ema.shadow, strict=True)
            ema_logits = predict_logits(ema_eval_model, val_dl, device)
            ema_probs = sigmoid_np(ema_logits)
            ema_ap = float(average_precision_score(yva, ema_probs)) if len(np.unique(yva)) > 1 else 0.0
            if ema_ap > val_ap:
                val_ap = ema_ap
                val_logits = ema_logits
                chosen_state_fn = ema.state_dict_cpu

        if ep > warmup_eps:
            if cfg.scheduler == "cosine":
                scheduler.step()
            else:
                scheduler.step(val_ap)

        ep_rec = {
            "epoch": ep,
            "train_loss": total_loss / max(total_seen, 1),
            "val_pr_auc": val_ap,
            "lr": float(optimizer.param_groups[0]["lr"]),
            **hnm_stats,
        }
        history.append(ep_rec)
        if verbose:
            hnm_msg = (
                f" | HNM_hard={int(hnm_stats['hard_neg_count'])} ({hnm_stats['hard_neg_ratio']*100:.1f}%)"
                if hnm_stats
                else ""
            )
            print(
                f"[{cfg.model_name}|seed={seed}] Epoch {ep:02d}/{cfg.epochs} | "
                f"loss={ep_rec['train_loss']:.4f} | val_PR_AUC={val_ap:.4f}{hnm_msg}"
            )

        if val_ap > best_ap + 1e-5:
            best_ap = val_ap
            best_state = chosen_state_fn()
            best_val_logits = val_logits.copy()
            best_epoch = ep
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                break

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_val_logits = predict_logits(model, val_dl, device)
        best_epoch = len(history)

    model.load_state_dict(best_state)

    # Calibrate probabilities via Temperature Scaling on Validation logits
    temperature = 1.0
    if cfg.loss_hnm.use_temperature_scaling and best_val_logits is not None:
        scaler = TemperatureScaler()
        temperature = scaler.fit(best_val_logits, yva)

    val_probs_cal = sigmoid_np(best_val_logits, temperature=temperature)
    threshold = choose_threshold_precision_aware(
        yva,
        val_probs_cal,
        groups=groups[va_idx],
        beta=cfg.loss_hnm.threshold_beta,
        min_event_recall=cfg.loss_hnm.min_val_event_recall,
    )
    beta_thresholds = sweep_thresholds_by_beta(
        yva,
        val_probs_cal,
        groups=groups[va_idx],
        betas=cfg.loss_hnm.threshold_sweep_betas,
        min_event_recall=cfg.loss_hnm.min_val_event_recall,
    )
    val_metrics = compute_metrics_dict(yva, val_probs_cal, threshold, groups[va_idx])

    gc.collect()
    return {
        "seed": seed,
        "model": model,
        "state_dict": best_state,
        "mean": mean,
        "std": std,
        "temperature": float(temperature),
        "threshold": float(threshold),
        "beta_thresholds": beta_thresholds,
        "best_epoch": int(best_epoch),
        "epochs_used": len(history),
        "val_metrics": val_metrics,
        "history": history,
    }


def _aggregate_seed_metrics(seed_metrics_list: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    keys = ("pr_auc", "roc_auc", "recall", "precision", "f1", "event_recall", "fp", "fpr")
    agg: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = [float(m[k]) for m in seed_metrics_list if k in m and m[k] is not None and np.isfinite(m[k])]
        if vals:
            agg[k] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
            }
    return agg


def run_multiseed_experiment(
    X_raw: np.ndarray,
    y_all: np.ndarray,
    groups: np.ndarray,
    sources: np.ndarray,
    quality: np.ndarray,
    cfg: TrainConfig,
    save_dir: str | Path,
    ood_raw: np.ndarray | None = None,
    ood_y: np.ndarray | None = None,
    ood_groups: np.ndarray | None = None,
    ood_videos: list[dict[str, Any]] | None = None,
    device: str | torch.device = "auto",
    verbose: bool = True,
    artifact_prefix: str | None = None,
) -> dict[str, Any]:
    """
    Execute full Multi-Seed experiment (Directions 01 + 02 + 03) with Per-Seed Auto-Save & Resume:
      1. Fixed outer `StratifiedGroupKFold(n_splits=5, random_state=42)` test split.
      2. Train N seeds with Source Balancing + Focal Loss + 2-Stage HNM + Domain Aug + EMA + AMP.
      3. Persist each finished seed atomically to `cfg.checkpoint_cache_dir` (e.g. Google Drive)
         and auto-resume cleanly if interrupted mid-run.
      4. Report per-seed + `mean ± std` + Multi-Seed Ensemble across Internal & OOD sets.
      5. Save both `<prefix>_best.pt` (single best) & `<prefix>_ensemble.pt`.
    """
    eff_cfg = auto_tune_config_for_gpu(cfg) if cfg.auto_tune_hardware else cfg
    if not eff_cfg.seeds:
        raise ValueError("TrainConfig.seeds cannot be empty.")
    dev = device if isinstance(device, torch.device) else resolve_device(device)
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(eff_cfg.checkpoint_cache_dir) if eff_cfg.checkpoint_cache_dir else None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    prefix = artifact_prefix or (
        "fall_bilstm_v3"
        if eff_cfg.model_name == "improved_bilstm"
        else f"fall_{eff_cfg.model_name}_v4"
    )

    _, source_ids = np.unique(sources, return_inverse=True)
    strat_target = source_ids * 2 + y_all

    outer = StratifiedGroupKFold(
        n_splits=eff_cfg.outer_splits, shuffle=True, random_state=eff_cfg.outer_seed
    )
    train_val_idx, test_idx = next(outer.split(np.zeros(len(y_all)), strat_target, groups))
    if verbose:
        print(
            f"[{eff_cfg.model_name}] Outer Split | Train+Val: {len(train_val_idx)} | Test: {len(test_idx)} | "
            f"Test Fall: {int(y_all[test_idx].sum())} | Test Groups: {len(np.unique(groups[test_idx]))} | "
            f"batch={eff_cfg.batch_size} workers={eff_cfg.num_workers}"
        )

    y_test = y_all[test_idx]
    g_test = groups[test_idx]
    s_test = sources[test_idx]
    q_test = quality[test_idx]

    seed_results: list[dict[str, Any]] = []
    test_probs_per_seed: list[np.ndarray] = []
    ood_probs_per_seed: list[np.ndarray] = []

    inner_folds = list(
        StratifiedGroupKFold(
            n_splits=eff_cfg.inner_splits, shuffle=True, random_state=eff_cfg.outer_seed
        ).split(np.zeros(len(train_val_idx)), strat_target[train_val_idx], groups[train_val_idx])
    )

    model_cfg_dict = {
        "hidden": eff_cfg.hidden,
        "dropout": eff_cfg.dropout,
        "epochs": eff_cfg.epochs,
        "batch": eff_cfg.batch_size,
        "lr": eff_cfg.lr,
        "wd": eff_cfg.weight_decay,
        "model_name": eff_cfg.model_name,
        **eff_cfg.model_kwargs,
    }

    for s_i, seed in enumerate(eff_cfg.seeds):
        seed_cache_file = (
            cache_dir / f"{eff_cfg.model_name}_seed_{seed}.pt" if cache_dir is not None else None
        )
        res: dict[str, Any] | None = None
        if seed_cache_file is not None and seed_cache_file.is_file():
            try:
                cached = torch.load(str(seed_cache_file), map_location="cpu", weights_only=False)
                if isinstance(cached, dict):
                    cached_test = cached.get("test_probs")
                    cached_ood = cached.get("ood_probs")
                    has_ood = ood_raw is not None and ood_y is not None and ood_groups is not None
                    valid_test = (
                        cached_test is not None
                        and len(cached_test) == len(y_test)
                        and "state_dict" in cached
                        and "mean" in cached
                        and "std" in cached
                    )
                    valid_ood = (not has_ood) or (cached_ood is not None and len(cached_ood) == len(ood_y))
                    if (
                        valid_test
                        and valid_ood
                        and cached.get("model_type") == eff_cfg.model_name
                        and int(cached.get("seed", -1)) == int(seed)
                    ):
                        res = cached
                        if verbose:
                            tm = res["test_eval"]["overall"]
                            ap_v = tm.get("pr_auc")
                            ap_s = f"{float(ap_v):.4f}" if ap_v is not None and np.isfinite(ap_v) else "nan"
                            print(
                                f"✓ [RESUME {eff_cfg.model_name}|seed={seed}] Loaded from {seed_cache_file.name} | "
                                f"TEST PR-AUC={ap_s} Prec={tm['precision']*100:.2f}% FP={tm['fp']}"
                            )
            except Exception as exc:
                if verbose:
                    print(f"[RESUME WARN] Ignoring unreadable cache {seed_cache_file}: {exc}")

        if res is None:
            tr_rel, va_rel = inner_folds[s_i % len(inner_folds)]
            tr_idx = train_val_idx[tr_rel]
            va_idx = train_val_idx[va_rel]

            res = train_single_seed(
                seed=seed,
                X_raw=X_raw,
                y_all=y_all,
                groups=groups,
                sources=sources,
                tr_idx=tr_idx,
                va_idx=va_idx,
                cfg=eff_cfg,
                device=dev,
                verbose=verbose,
            )

            test_dl = DataLoader(
                RawMemmapFallDataset(X_raw, y_all, res["mean"], res["std"], indices=test_idx, train=False),
                batch_size=eff_cfg.eval_batch_size,
                shuffle=False,
                num_workers=eff_cfg.num_workers,
            )
            test_logits = predict_logits(res["model"], test_dl, dev)
            test_probs = sigmoid_np(test_logits, temperature=res["temperature"])
            test_eval = evaluate_detailed(y_test, test_probs, res["threshold"], g_test, s_test, q_test)
            res["test_probs"] = test_probs
            res["test_eval"] = test_eval

            if ood_raw is not None and ood_y is not None and ood_groups is not None:
                ood_dl = DataLoader(
                    RawMemmapFallDataset(ood_raw, ood_y, res["mean"], res["std"], train=False),
                    batch_size=eff_cfg.eval_batch_size,
                    shuffle=False,
                    num_workers=eff_cfg.num_workers,
                )
                ood_logits = predict_logits(res["model"], ood_dl, dev)
                ood_probs = sigmoid_np(ood_logits, temperature=res["temperature"])
                res["ood_probs"] = ood_probs
                res["ood_metrics"] = compute_metrics_dict(ood_y, ood_probs, res["threshold"], ood_groups)
            else:
                res["ood_probs"] = None
                res["ood_metrics"] = None

            res["model_type"] = eff_cfg.model_name
            res["model_cfg"] = dict(model_cfg_dict)
            # Free live GPU module reference after saving CPU state_dict
            res.pop("model", None)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if seed_cache_file is not None:
                _atomic_torch_save(res, seed_cache_file)
                if verbose:
                    print(f"  ↳ Saved seed checkpoint cache -> {seed_cache_file}")

            if verbose:
                tm = test_eval["overall"]
                om = res["ood_metrics"]
                ood_str = (
                    f" | OOD PR-AUC={om['pr_auc']:.4f} Prec={om['precision']*100:.2f}% Rec={om['recall']*100:.2f}%"
                    if om
                    else ""
                )
                print(
                    f"==> [{eff_cfg.model_name}|seed={seed}] TEST PR-AUC={tm['pr_auc']:.4f} | "
                    f"Prec={tm['precision']*100:.2f}% | Rec={tm['recall']*100:.2f}% | "
                    f"F1={tm['f1']*100:.2f}% | FP={tm['fp']}{ood_str}"
                )

        test_probs_per_seed.append(np.asarray(res["test_probs"], dtype=np.float32))
        if res.get("ood_probs") is not None:
            ood_probs_per_seed.append(np.asarray(res["ood_probs"], dtype=np.float32))
        seed_results.append(res)

    # Aggregate Multi-Seed mean +/- std
    test_agg = _aggregate_seed_metrics([r["test_eval"]["overall"] for r in seed_results])
    ood_agg = (
        _aggregate_seed_metrics([r["ood_metrics"] for r in seed_results if r["ood_metrics"]])
        if ood_probs_per_seed
        else None
    )

    # Multi-Seed Ensemble probability averaging (using median calibrated Val threshold)
    ens_threshold = float(np.median([r["threshold"] for r in seed_results]))
    ens_test_probs = np.mean(np.stack(test_probs_per_seed, axis=0), axis=0).astype(np.float32)
    ens_test_eval = evaluate_detailed(y_test, ens_test_probs, ens_threshold, g_test, s_test, q_test)

    ens_ood_metrics = None
    ens_ood_probs = None
    if ood_probs_per_seed and ood_y is not None and ood_groups is not None:
        ens_ood_probs = np.mean(np.stack(ood_probs_per_seed, axis=0), axis=0).astype(np.float32)
        ens_ood_metrics = compute_metrics_dict(ood_y, ens_ood_probs, ens_threshold, ood_groups)

    # Identify best single seed by Validation PR-AUC
    val_aps = [
        float(v) if (v is not None and np.isfinite(v)) else -1.0
        for v in (r["val_metrics"].get("pr_auc") for r in seed_results)
    ]
    best_idx = int(np.argmax(val_aps))
    best_res = seed_results[best_idx]

    # Collect top-50 Hard Negative Test FP indices for Explainability error analysis
    neg_test_mask = y_test == 0
    neg_test_indices = np.nonzero(neg_test_mask)[0]
    top_fp_records: list[dict[str, Any]] = []
    if len(neg_test_indices) > 0:
        order_fp = neg_test_indices[np.argsort(-ens_test_probs[neg_test_indices])[:50]]
        for local_i in order_fp:
            top_fp_records.append(
                {
                    "test_local_idx": int(local_i),
                    "global_idx": int(test_idx[local_i]),
                    "source": str(s_test[local_i]),
                    "group": str(g_test[local_i]),
                    "prob": float(ens_test_probs[local_i]),
                }
            )

    # Save Single Best Model checkpoint (`<prefix>_best.pt`)
    best_ckpt_path = out_dir / f"{prefix}_best.pt"
    best_artifact = {
        "is_ensemble": False,
        "model_type": eff_cfg.model_name,
        "seed": int(best_res["seed"]),
        "state_dict": best_res["state_dict"],
        "mean": best_res["mean"].astype(np.float32),
        "std": best_res["std"].astype(np.float32),
        "temperature": float(best_res["temperature"]),
        "threshold": float(best_res["threshold"]),
        "seq_len": int(eff_cfg.seq_len),
        "frame_stride": int(eff_cfg.frame_stride),
        "raw_dim": int(eff_cfg.raw_dim),
        "feature_dim": int(eff_cfg.in_dim),
        "pose_model": eff_cfg.pose_model,
        "feature_schema": eff_cfg.feature_schema,
        "cfg": dict(model_cfg_dict),
        "test_metrics": _clean_json(best_res["test_eval"]["overall"]),
        "ood_metrics": _clean_json(best_res["ood_metrics"]),
        "multiseed_summary": _clean_json({"test": test_agg, "ood": ood_agg}),
    }
    _atomic_torch_save(best_artifact, best_ckpt_path)

    # Save Multi-Seed Ensemble checkpoint (`<prefix>_ensemble.pt`)
    ens_ckpt_path = out_dir / f"{prefix}_ensemble.pt"
    members_payload = [
        {
            "seed": int(r["seed"]),
            "model_type": eff_cfg.model_name,
            "cfg": dict(r.get("model_cfg", model_cfg_dict)),
            "state_dict": r["state_dict"],
            "mean": r["mean"].astype(np.float32),
            "std": r["std"].astype(np.float32),
            "temperature": float(r["temperature"]),
            "weight": float(1.0 / len(seed_results)),
            "val_pr_auc": float(r["val_metrics"].get("pr_auc", 0.5)),
        }
        for r in seed_results
    ]
    ens_artifact = {
        "is_ensemble": True,
        "model_type": eff_cfg.model_name,
        "state_dict": best_res["state_dict"],
        "members": members_payload,
        "mean": best_res["mean"].astype(np.float32),
        "std": best_res["std"].astype(np.float32),
        "temperature": 1.0,
        "threshold": float(ens_threshold),
        "seq_len": int(eff_cfg.seq_len),
        "frame_stride": int(eff_cfg.frame_stride),
        "raw_dim": int(eff_cfg.raw_dim),
        "feature_dim": int(eff_cfg.in_dim),
        "pose_model": eff_cfg.pose_model,
        "feature_schema": eff_cfg.feature_schema,
        "cfg": dict(model_cfg_dict),
        "test_metrics": _clean_json(ens_test_eval["overall"]),
        "ood_metrics": _clean_json(ens_ood_metrics),
        "multiseed_summary": _clean_json({"test": test_agg, "ood": ood_agg}),
    }
    _atomic_torch_save(ens_artifact, ens_ckpt_path)

    # Optional End-to-End OOD + Anti-ADL evaluation across full 30 SAFER Non-Lab videos
    ood_anti_adl_best = None
    ood_anti_adl_ens = None
    if ood_videos:
        from model import FallBiLSTMClassifier

        clf_best = FallBiLSTMClassifier(best_ckpt_path, device=dev)
        ood_anti_adl_best = evaluate_ood_with_anti_adl(ood_videos, clf_best)
        clf_ens = FallBiLSTMClassifier(ens_ckpt_path, device=dev)
        ood_anti_adl_ens = evaluate_ood_with_anti_adl(ood_videos, clf_ens)

    report = _clean_json(
        {
            "model_name": eff_cfg.model_name,
            "config": eff_cfg.to_dict(),
            "best_seed": int(best_res["seed"]),
            "artifacts": {
                "single_best": str(best_ckpt_path),
                "ensemble": str(ens_ckpt_path),
            },
            "multiseed_aggregate": {"test": test_agg, "ood": ood_agg},
            "per_seed": [
                {
                    "seed": int(r["seed"]),
                    "best_epoch": r["best_epoch"],
                    "epochs_used": r["epochs_used"],
                    "temperature": r["temperature"],
                    "threshold": r["threshold"],
                    "beta_thresholds": r["beta_thresholds"],
                    "val_metrics": r["val_metrics"],
                    "test_eval": r["test_eval"],
                    "ood_metrics": r["ood_metrics"],
                }
                for r in seed_results
            ],
            "ensemble_test_eval": ens_test_eval,
            "ensemble_ood_metrics": ens_ood_metrics,
            "ood_anti_adl_best": ood_anti_adl_best,
            "ood_anti_adl_ensemble": ood_anti_adl_ens,
            "top_hard_negative_test_fps": top_fp_records,
        }
    )

    report_name = "v3_multiseed_report.json" if prefix == "fall_bilstm_v3" else f"{prefix}_report.json"
    report_path = out_dir / report_name
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Attach non-JSON runtime arrays under underscore keys for in-memory multi-arch fusion
    report["_ens_test_probs"] = ens_test_probs
    report["_ens_ood_probs"] = ens_ood_probs
    report["_members_payload"] = members_payload
    report["_test_idx"] = test_idx
    return report


def run_multi_architecture_benchmark(
    X_raw: np.ndarray,
    y_all: np.ndarray,
    groups: np.ndarray,
    sources: np.ndarray,
    quality: np.ndarray,
    base_cfg: TrainConfig,
    save_dir: str | Path,
    arch_specs: dict[str, dict[str, Any]] | None = None,
    ood_raw: np.ndarray | None = None,
    ood_y: np.ndarray | None = None,
    ood_groups: np.ndarray | None = None,
    ood_videos: list[dict[str, Any]] | None = None,
    device: str | torch.device = "auto",
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Direction 01 + 02 + 03 SOTA Benchmark & Heterogeneous Multi-Architecture Ensemble:
      Trains `improved_bilstm`, `stgcn`, and `skeleton_transformer` on the EXACT same
      `StratifiedGroupKFold` outer test split, persists every seed atomically for resume,
      fuses all trained architectures into `fall_v4_hetero_ensemble.pt`, and outputs
      a complete ablation comparison table (Internal Test + SAFER OOD Raw + Anti-ADL).
    """
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device if isinstance(device, torch.device) else resolve_device(device)

    specs = arch_specs if arch_specs is not None else {
        "improved_bilstm": {"hidden": 96, "dropout": 0.35},
        "stgcn": {"hidden": 96, "dropout": 0.30, "model_kwargs": {"drop_path": 0.10}},
        "skeleton_transformer": {
            "hidden": 160,
            "dropout": 0.30,
            "model_kwargs": {"n_heads": 4, "num_layers": 4, "drop_path": 0.10},
        },
    }
    if not specs:
        raise ValueError("arch_specs cannot be empty.")

    per_arch_reports: dict[str, dict[str, Any]] = {}
    arch_test_probs: list[np.ndarray] = []
    arch_ood_probs: list[np.ndarray] = []
    arch_weights: list[float] = []
    all_members: list[dict[str, Any]] = []
    all_thresholds: list[float] = []
    test_idx_ref: np.ndarray | None = None

    for arch_name, overrides in specs.items():
        arch_cfg = copy.deepcopy(base_cfg)
        arch_cfg.model_name = arch_name
        if "hidden" in overrides:
            arch_cfg.hidden = int(overrides["hidden"])
        if "dropout" in overrides:
            arch_cfg.dropout = float(overrides["dropout"])
        if "lr" in overrides:
            arch_cfg.lr = float(overrides["lr"])
        if "model_kwargs" in overrides:
            arch_cfg.model_kwargs = dict(overrides["model_kwargs"])

        if verbose:
            print(f"\n==================== TRAINING ARCHITECTURE: {arch_name.upper()} ====================")
        rep = run_multiseed_experiment(
            X_raw=X_raw,
            y_all=y_all,
            groups=groups,
            sources=sources,
            quality=quality,
            cfg=arch_cfg,
            save_dir=out_dir,
            ood_raw=ood_raw,
            ood_y=ood_y,
            ood_groups=ood_groups,
            ood_videos=ood_videos,
            device=dev,
            verbose=verbose,
            artifact_prefix=f"fall_{arch_name}_v4",
        )
        per_arch_reports[arch_name] = {k: v for k, v in rep.items() if not str(k).startswith("_")}
        test_idx_ref = rep["_test_idx"]

        val_ap_vals = [
            float(v) if (v is not None and np.isfinite(v)) else 0.5
            for v in (r["val_metrics"].get("pr_auc") for r in rep["per_seed"])
        ]
        val_pr_mean = float(np.mean(val_ap_vals)) if val_ap_vals else 0.5
        arch_w = max(val_pr_mean, 0.1)
        arch_weights.append(arch_w)
        arch_test_probs.append(rep["_ens_test_probs"])
        if rep["_ens_ood_probs"] is not None:
            arch_ood_probs.append(rep["_ens_ood_probs"])
        all_thresholds.append(float(rep["ensemble_test_eval"]["overall"]["threshold"]))

        # Store members weighted proportionally to architecture quality
        arch_mems = rep["_members_payload"]
        for m in arch_mems:
            m_copy = dict(m)
            m_copy["weight"] = arch_w / max(len(arch_mems), 1)
            all_members.append(m_copy)

    # Normalize heterogeneous ensemble weights
    w_arr = np.asarray(arch_weights, dtype=np.float64)
    w_arr = w_arr / max(float(w_arr.sum()), 1e-8)
    total_m_w = sum(float(m["weight"]) for m in all_members)
    for m in all_members:
        m["weight"] = float(m["weight"]) / max(total_m_w, 1e-8)

    hetero_threshold = float(np.average(all_thresholds, weights=w_arr))
    hetero_test_probs = np.tensordot(w_arr, np.stack(arch_test_probs, axis=0), axes=([0], [0])).astype(np.float32)

    assert test_idx_ref is not None
    y_test = y_all[test_idx_ref]
    g_test = groups[test_idx_ref]
    s_test = sources[test_idx_ref]
    q_test = quality[test_idx_ref]
    hetero_test_eval = evaluate_detailed(y_test, hetero_test_probs, hetero_threshold, g_test, s_test, q_test)

    hetero_ood_metrics = None
    if arch_ood_probs and ood_y is not None and ood_groups is not None:
        hetero_ood_probs = np.tensordot(w_arr, np.stack(arch_ood_probs, axis=0), axes=([0], [0])).astype(np.float32)
        hetero_ood_metrics = compute_metrics_dict(ood_y, hetero_ood_probs, hetero_threshold, ood_groups)

    ref_m = all_members[0]
    hetero_ckpt_path = out_dir / "fall_v4_hetero_ensemble.pt"
    hetero_artifact = {
        "is_ensemble": True,
        "model_type": "heterogeneous_ensemble",
        "architectures": list(specs.keys()),
        "state_dict": ref_m["state_dict"],
        "members": all_members,
        "mean": np.asarray(ref_m["mean"], dtype=np.float32),
        "std": np.asarray(ref_m["std"], dtype=np.float32),
        "temperature": 1.0,
        "threshold": float(hetero_threshold),
        "seq_len": int(base_cfg.seq_len),
        "frame_stride": int(base_cfg.frame_stride),
        "raw_dim": int(base_cfg.raw_dim),
        "feature_dim": int(base_cfg.in_dim),
        "pose_model": base_cfg.pose_model,
        "feature_schema": base_cfg.feature_schema,
        "cfg": dict(ref_m["cfg"]),
        "test_metrics": _clean_json(hetero_test_eval["overall"]),
        "ood_metrics": _clean_json(hetero_ood_metrics),
    }
    _atomic_torch_save(hetero_artifact, hetero_ckpt_path)

    hetero_ood_anti_adl = None
    if ood_videos:
        from model import FallBiLSTMClassifier

        clf_h = FallBiLSTMClassifier(hetero_ckpt_path, device=dev)
        hetero_ood_anti_adl = evaluate_ood_with_anti_adl(ood_videos, clf_h)

    comparison_rows = []
    for arch_name, rep in per_arch_reports.items():
        tm = rep["ensemble_test_eval"]["overall"]
        om = rep.get("ensemble_ood_metrics") or {}
        aa = rep.get("ood_anti_adl_ensemble") or {}
        comparison_rows.append(
            {
                "model": f"{arch_name} (v4 {len(base_cfg.seeds)}-seed ens)",
                "test_pr_auc": tm.get("pr_auc"),
                "test_precision": tm.get("precision"),
                "test_recall": tm.get("recall"),
                "test_f1": tm.get("f1"),
                "test_fp": tm.get("fp"),
                "ood_pr_auc": om.get("pr_auc"),
                "ood_precision": om.get("precision"),
                "ood_recall": om.get("recall"),
                "ood_event_recall": om.get("event_recall"),
                "ood_anti_adl_ev_rec": aa.get("event_recall"),
                "ood_anti_adl_spurious": aa.get("spurious_alerts_total"),
            }
        )
    hm = hetero_test_eval["overall"]
    hom = hetero_ood_metrics or {}
    haa = hetero_ood_anti_adl or {}
    comparison_rows.append(
        {
            "model": f"HETEROGENEOUS_ENSEMBLE ({len(all_members)} models)",
            "test_pr_auc": hm.get("pr_auc"),
            "test_precision": hm.get("precision"),
            "test_recall": hm.get("recall"),
            "test_f1": hm.get("f1"),
            "test_fp": hm.get("fp"),
            "ood_pr_auc": hom.get("pr_auc"),
            "ood_precision": hom.get("precision"),
            "ood_recall": hom.get("recall"),
            "ood_event_recall": hom.get("event_recall"),
            "ood_anti_adl_ev_rec": haa.get("event_recall"),
            "ood_anti_adl_spurious": haa.get("spurious_alerts_total"),
        }
    )

    summary = _clean_json(
        {
            "architectures": list(specs.keys()),
            "hetero_ensemble_path": str(hetero_ckpt_path),
            "num_total_members": len(all_members),
            "arch_fusion_weights": {a: float(w) for a, w in zip(specs.keys(), w_arr)},
            "comparison_table": comparison_rows,
            "per_architecture": per_arch_reports,
            "hetero_test_eval": hetero_test_eval,
            "hetero_ood_metrics": hetero_ood_metrics,
            "hetero_ood_anti_adl": hetero_ood_anti_adl,
        }
    )
    (out_dir / "v4_multi_arch_benchmark.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
