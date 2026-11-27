"""
Exact feature engineering & kinematic analysis pipeline.

Replicates `normalize_frame` (52 raw dims) and `build_features` (108 engineered dims)
from the training notebook bit-for-bit, plus `(x - mean) / std` standardization and
occlusion-aware kinematic metrics for the Anti-ADL post-processing filter.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

RAW_DIM: int = 52
FEATURE_DIM: int = 108
CORE_KEYPOINT_INDICES = (0, 5, 6, 11, 12)  # nose, l_shoulder, r_shoulder, l_hip, r_hip
TORSO_KEYPOINT_INDICES = (5, 6, 11, 12)


def normalize_frame(kpts: np.ndarray, min_conf: float = 0.20) -> np.ndarray:
    """
    Exact replica of notebook `normalize_frame(kpts)`:
    17x3 -> 52 float32 vector:
      - out[0:51]: interleaved [x_norm, y_norm, conf_masked] for 17 COCO keypoints
      - out[51]:   person keypoint tight-bbox aspect ratio clip(w / h, 0, 5)
    """
    out = np.zeros(RAW_DIM, dtype=np.float32)
    kpts_arr = np.asarray(kpts, dtype=np.float32).reshape(-1, 3)[:17]
    if len(kpts_arr) != 17:
        return out

    x, y, c = kpts_arr.T
    valid = (c >= min_conf) & (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y) & np.isfinite(c)
    if valid.sum() < 2:
        return out

    xmin, xmax = x[valid].min(), x[valid].max()
    ymin, ymax = y[valid].min(), y[valid].max()
    w, h = max(float(xmax - xmin), 1e-5), max(float(ymax - ymin), 1e-5)

    xy = np.stack(
        [
            np.where(valid, np.clip((x - xmin) / w, 0.0, 1.0), 0.0),
            np.where(valid, np.clip((y - ymin) / h, 0.0, 1.0), 0.0),
        ],
        axis=1,
    )
    out[:51] = np.stack([xy[:, 0], xy[:, 1], np.where(valid, c, 0.0)], axis=1).ravel()
    out[51] = np.clip(w / h, 0.0, 5.0)
    return out


def build_features(raw: np.ndarray, min_conf: float = 0.20) -> np.ndarray:
    """
    Exact replica of notebook `build_features(raw)`:
    Transforms raw sequences of shape (N, T, 52) into engineered features (N, T, 108).

    Feature schema (108 channels):
      [0:34]    xy (17 * 2)
      [34:51]   confidence (17)
      [51:68]   visibility mask (conf >= 0.20) (17)
      [68:69]   aspect ratio w / h (1)
      [69:103]  velocity d(xy) (17 * 2)
      [103:104] visible fraction (1)
      [104:105] mean visible confidence (1)
      [105:106] torso_angle (radians, 0=upright, pi/2=horizontal) (1)
      [106:107] dangle = d(torso_angle) (1)
      [107:108] daspect = d(aspect) (1)
    """
    raw_arr = np.asarray(raw, dtype=np.float32)
    squeeze_batch = False
    if raw_arr.ndim == 2:
        raw_arr = raw_arr[None, ...]
        squeeze_batch = True

    n, t, d = raw_arr.shape
    if d != RAW_DIM:
        raise ValueError(f"Expected raw feature dim {RAW_DIM}, got {d}")

    a = raw_arr[..., :51].reshape(n, t, 17, 3)
    xy, conf = a[..., :2], a[..., 2]
    mask = (conf >= min_conf).astype(np.float32)
    vel = np.diff(xy, axis=1, prepend=xy[:, :1]).reshape(n, t, 34)

    shoulder = (xy[:, :, 5] + xy[:, :, 6]) / 2.0
    aspect = raw_arr[..., 51:52]
    hip = (xy[:, :, 11] + xy[:, :, 12]) / 2.0

    dx = (shoulder[..., 0] - hip[..., 0]) * aspect[..., 0]
    dy = hip[..., 1] - shoulder[..., 1]
    ok = mask[:, :, TORSO_KEYPOINT_INDICES].min(axis=2)
    torso_angle = np.arctan2(np.abs(dx), dy) * ok

    visible = mask.mean(axis=2, keepdims=True)
    mean_conf = (conf * mask).sum(axis=2, keepdims=True) / np.maximum(
        mask.sum(axis=2, keepdims=True), 1.0
    )
    dangle = np.diff(torso_angle, axis=1, prepend=torso_angle[:, :1])[..., None]
    daspect = np.diff(aspect[..., 0], axis=1, prepend=aspect[:, :1, 0])[..., None]

    out = np.concatenate(
        [
            xy.reshape(n, t, 34),
            conf,
            mask,
            aspect,
            vel,
            visible,
            mean_conf,
            torso_angle[..., None],
            dangle,
            daspect,
        ],
        axis=-1,
    ).astype(np.float32)

    if out.shape[-1] != FEATURE_DIM:
        raise AssertionError(f"Expected {FEATURE_DIM} features, got {out.shape}")
    return out[0] if squeeze_batch else out


def standardize_features(
    features: np.ndarray, mean: np.ndarray, std: np.ndarray
) -> np.ndarray:
    """Standardize engineered features with training statistics: (x - mean) / std."""
    return ((features - mean) / std).astype(np.float32)


@dataclass(frozen=True)
class FramePoseSample:
    """Per-frame pose representation containing both normalized raw features and pixel geometry."""

    raw_52: np.ndarray              # (52,) normalized vector for BiLSTM
    kpts_px: np.ndarray             # (17, 3) raw [x_px, y_px, conf]
    valid_mask: np.ndarray          # (17,) bool mask where conf >= 0.20 & x > 0 & y > 0
    valid_count: int
    mean_conf_all: float
    mean_conf_valid: float
    w_px: float
    h_px: float
    scale_px: float                 # max(w_px, h_px) — camera-distance-invariant body scale
    aspect: float
    torso_ok: bool
    torso_angle: float
    torso_dy: float                 # normalized (hip_y - shoulder_y)
    leg_ok: bool
    leg_angle: float                # radians from vertical (hip_mid -> ankle_mid/knee_mid in pixel space)
    leg_dy_ratio: float             # (ankle_y - hip_y) / h_px in pixel space
    is_noisy_or_occluded: bool
    head_sh_ok: bool = False
    head_sh_angle: float = 0.0      # radians from vertical (head_mid -> shoulder_mid in pixel space)
    head_sh_dx_ratio: float = 0.0   # |sh_x - head_x| / max(|sh_r_x - sh_l_x|, 1.0)
    sh_line_ok: bool = False
    sh_line_angle: float = 0.0      # radians from horizontal (shoulder-to-shoulder line tilt)
    leg_dy_scale_ratio: float = 0.0 # (ankle_y/knee_y - hip_y) / scale_px (body-length normalized)
    timestamp_mono: float = 0.0     # monotonic timestamp (seconds) for gap/FPS-aware kinematics


def extract_frame_sample(
    kpts: np.ndarray,
    min_kpt_conf: float = 0.20,
    min_frame_mean_conf: float = 0.20,
    min_valid_keypoints: int = 4,
    timestamp_mono: float = 0.0,
) -> FramePoseSample:
    """
    Evaluate keypoint quality, reject noisy/heavily-occluded frames (< 0.20 confidence),
    and compute the 52-dim normalized frame vector plus pixel-scale metadata.
    """
    kpts_arr = np.asarray(kpts, dtype=np.float32).reshape(-1, 3)[:17]
    if len(kpts_arr) != 17:
        zeros_k = np.zeros((17, 3), dtype=np.float32)
        return FramePoseSample(
            raw_52=np.zeros(RAW_DIM, dtype=np.float32),
            kpts_px=zeros_k,
            valid_mask=np.zeros(17, dtype=bool),
            valid_count=0,
            mean_conf_all=0.0,
            mean_conf_valid=0.0,
            w_px=0.0,
            h_px=0.0,
            scale_px=0.0,
            aspect=0.0,
            torso_ok=False,
            torso_angle=0.0,
            torso_dy=0.0,
            leg_ok=False,
            leg_angle=0.0,
            leg_dy_ratio=0.0,
            is_noisy_or_occluded=True,
            timestamp_mono=float(timestamp_mono),
        )

    x, y, c = kpts_arr.T
    valid_mask = (
        (c >= min_kpt_conf)
        & (x > 0)
        & (y > 0)
        & np.isfinite(x)
        & np.isfinite(y)
        & np.isfinite(c)
    )
    valid_count = int(valid_mask.sum())
    c_finite = c[np.isfinite(c)]
    mean_conf_all = (
        float(np.clip(c_finite, 0.0, 1.0).mean()) if len(c_finite) > 0 else 0.0
    )
    mean_conf_valid = float(c[valid_mask].mean()) if valid_count > 0 else 0.0

    # Gate occlusion on visible keypoints (`mean_conf_valid`) + minimum valid count so
    # half-body / cropped-leg frames (4-8 visible joints, off-screen legs=0) are NOT dropped.
    is_noisy = (valid_count < min_valid_keypoints) or (
        mean_conf_valid < min_frame_mean_conf
    )
    if is_noisy or valid_count < 2:
        return FramePoseSample(
            raw_52=np.zeros(RAW_DIM, dtype=np.float32),
            kpts_px=kpts_arr.copy(),
            valid_mask=valid_mask,
            valid_count=valid_count,
            mean_conf_all=mean_conf_all,
            mean_conf_valid=mean_conf_valid,
            w_px=0.0,
            h_px=0.0,
            scale_px=0.0,
            aspect=0.0,
            torso_ok=False,
            torso_angle=0.0,
            torso_dy=0.0,
            leg_ok=False,
            leg_angle=0.0,
            leg_dy_ratio=0.0,
            is_noisy_or_occluded=True,
            timestamp_mono=float(timestamp_mono),
        )

    raw_52 = normalize_frame(kpts_arr, min_conf=min_kpt_conf)
    w_px = float(max(x[valid_mask].max() - x[valid_mask].min(), 1e-5))
    h_px = float(max(y[valid_mask].max() - y[valid_mask].min(), 1e-5))
    scale_px = float(max(w_px, h_px))
    aspect = float(raw_52[51])

    xy_norm = raw_52[:51].reshape(17, 3)[:, :2]
    sh_vis = valid_mask[[5, 6]]
    hp_vis = valid_mask[[11, 12]]
    torso_ok = bool(np.any(sh_vis) and np.any(hp_vis))
    if torso_ok:
        # Use exact 4-point midpoints when all 4 torso joints are visible (matches training),
        # or prefer the matched anatomical side pair (L-sh/L-hip or R-sh/R-hip) under
        # single-hip/shoulder occlusion to avoid lateral width bias.
        if sh_vis.all() and hp_vis.all():
            sh = (xy_norm[5] + xy_norm[6]) * 0.5
            hp = (xy_norm[11] + xy_norm[12]) * 0.5
        elif valid_mask[5] and valid_mask[11] and not (valid_mask[6] and valid_mask[12]):
            sh = xy_norm[5]
            hp = xy_norm[11]
        elif valid_mask[6] and valid_mask[12] and not (valid_mask[5] and valid_mask[11]):
            sh = xy_norm[6]
            hp = xy_norm[12]
        else:
            sh = xy_norm[[5, 6]][sh_vis].mean(axis=0)
            hp = xy_norm[[11, 12]][hp_vis].mean(axis=0)
        dx = float((sh[0] - hp[0]) * aspect)
        dy = float(hp[1] - sh[1])
        torso_angle = float(np.arctan2(abs(dx), dy))
        torso_dy = dy
    else:
        torso_angle = 0.0
        torso_dy = 0.0

    # Upper-body head-to-shoulder and shoulder-line orientation cues (for hips-cropped webcam views)
    if valid_mask[5] and valid_mask[6]:
        sh_line_ok = True
        sh_span_x = abs(float(kpts_arr[6, 0] - kpts_arr[5, 0]))
        sh_line_angle = float(
            np.arctan2(
                abs(float(kpts_arr[6, 1] - kpts_arr[5, 1])),
                sh_span_x,
            )
        )
    else:
        sh_line_ok = False
        sh_span_x = 0.0
        sh_line_angle = 0.0

    head_vis = valid_mask[:5]
    if np.any(head_vis) and np.any(sh_vis):
        head_px = kpts_arr[:5][head_vis, :2].mean(axis=0)
        sh_px = kpts_arr[[5, 6]][sh_vis, :2].mean(axis=0)
        head_sh_dx = abs(float(sh_px[0] - head_px[0]))
        head_sh_ok = True
        head_sh_angle = float(
            np.arctan2(head_sh_dx, float(sh_px[1] - head_px[1]))
        )
        head_sh_dx_ratio = float(head_sh_dx / max(sh_span_x, 1.0)) if sh_line_ok else 1.0
    else:
        head_sh_ok = False
        head_sh_angle = 0.0
        head_sh_dx_ratio = 0.0

    # Lower-body (hip -> ankle, with hip -> knee fallback when ankles are occluded)
    # to distinguish standing waist-bends, bent-knee lifting, and kneeling from falls.
    ank_vis = valid_mask[[15, 16]]
    knee_vis = valid_mask[[13, 14]]
    if np.any(hp_vis) and np.any(ank_vis):
        hip_px = kpts_arr[[11, 12]][hp_vis, :2].mean(axis=0)
        ank_px = kpts_arr[[15, 16]][ank_vis, :2].mean(axis=0)
        leg_dx = float(abs(ank_px[0] - hip_px[0]))
        leg_dy = float(ank_px[1] - hip_px[1])
        leg_ok = True
        leg_angle = float(np.arctan2(leg_dx, leg_dy))
        leg_dy_ratio = float(leg_dy / max(h_px, 1e-5))
        leg_dy_scale_ratio = float(leg_dy / max(scale_px, 1e-5))
    elif np.any(hp_vis) and np.any(knee_vis):
        hip_px = kpts_arr[[11, 12]][hp_vis, :2].mean(axis=0)
        knee_px = kpts_arr[[13, 14]][knee_vis, :2].mean(axis=0)
        leg_dx = float(abs(knee_px[0] - hip_px[0]))
        leg_dy = float(knee_px[1] - hip_px[1])
        leg_ok = True
        leg_angle = float(np.arctan2(leg_dx, leg_dy))
        leg_dy_ratio = float(leg_dy / max(h_px, 1e-5))
        leg_dy_scale_ratio = float(leg_dy / max(scale_px, 1e-5))
    else:
        leg_ok = False
        leg_angle = 0.0
        leg_dy_ratio = 0.0
        leg_dy_scale_ratio = 0.0

    return FramePoseSample(
        raw_52=raw_52,
        kpts_px=kpts_arr.copy(),
        valid_mask=valid_mask,
        valid_count=valid_count,
        mean_conf_all=mean_conf_all,
        mean_conf_valid=mean_conf_valid,
        w_px=w_px,
        h_px=h_px,
        scale_px=scale_px,
        aspect=aspect,
        torso_ok=torso_ok,
        torso_angle=torso_angle,
        torso_dy=torso_dy,
        leg_ok=leg_ok,
        leg_angle=leg_angle,
        leg_dy_ratio=leg_dy_ratio,
        is_noisy_or_occluded=False,
        head_sh_ok=head_sh_ok,
        head_sh_angle=head_sh_angle,
        head_sh_dx_ratio=head_sh_dx_ratio,
        sh_line_ok=sh_line_ok,
        sh_line_angle=sh_line_angle,
        leg_dy_scale_ratio=leg_dy_scale_ratio,
        timestamp_mono=float(timestamp_mono),
    )


@dataclass(frozen=True)
class WindowKinematics:
    """Occlusion-masked kinematic descriptors extracted from a person's sliding window."""

    max_core_velocity: float        # Max scale-normalized speed of head/shoulders/hips
    max_downward_velocity: float    # Max downward (+y) speed of head/shoulders
    max_torso_angle_rate: float     # Max positive (toward horizontal) dangle across valid steps
    max_raw_aspect_rate: float      # Max positive daspect across valid steps
    max_damped_aspect_rate: float   # Max positive daspect / (1 + prev_aspect^2)
    curr_aspect: float
    curr_torso_angle: float
    curr_torso_dy: float
    curr_torso_ok: bool
    curr_h_px: float
    # Recent-tail rates (prevents stale ~2s window spikes from refreshing impulse memory)
    recent_core_velocity: float = 0.0
    recent_downward_velocity: float = 0.0
    recent_torso_angle_rate: float = 0.0
    recent_raw_aspect_rate: float = 0.0
    recent_damped_aspect_rate: float = 0.0
    recent_hip_ok: bool = False
    recent_hip_velocity: float = 0.0
    had_non_horizontal_prior: bool = True


def compute_window_kinematics(
    samples: Sequence[FramePoseSample],
    engineered_window: np.ndarray,
    sustained_lag_steps: int = 4,
    recent_tail_steps: int = 5,
    max_gap_seconds: float = 1.0,
) -> WindowKinematics:
    """
    Compute jitter-resistant, occlusion-masked kinematic rates over the buffered window.

    Uses a short multi-step lag (`sustained_lag_steps=4` strided steps ≈ 0.27s at 30 FPS)
    and left/right midpoint averaging for shoulders & hips so single-frame YOLO pose jitter
    or left-right joint swaps during side-view transitions never masquerade as a rapid fall:
      - Core velocity: sustained speed of head, shoulder-midpoint, and hip-midpoint
      - Torso angular rate (`dangle` integral): positive (toward horizontal) tilt rate only
      - Damped `daspect` integral: (arctan(aspect[t]) - arctan(aspect[t-k])) / eff_lag
      - Recent-tail rates: restricted to the last `recent_tail_steps` pairs so old motions
        cannot continuously re-latch `last_impulse_time`.
    """
    curr = samples[-1]
    n = len(samples)
    if n < 2:
        return WindowKinematics(
            max_core_velocity=0.0,
            max_downward_velocity=0.0,
            max_torso_angle_rate=0.0,
            max_raw_aspect_rate=0.0,
            max_damped_aspect_rate=0.0,
            curr_aspect=curr.aspect,
            curr_torso_angle=curr.torso_angle,
            curr_torso_dy=curr.torso_dy,
            curr_torso_ok=curr.torso_ok,
            curr_h_px=curr.h_px,
        )

    lag = min(max(1, sustained_lag_steps), n - 1)
    tail_start = max(lag, n - max(1, recent_tail_steps))

    max_core_vel = 0.0
    max_down_vel = 0.0
    max_dangle = 0.0
    max_raw_dasp = 0.0
    max_damped_dasp = 0.0

    rec_core_vel = 0.0
    rec_down_vel = 0.0
    rec_dangle = 0.0
    rec_raw_dasp = 0.0
    rec_damped_dasp = 0.0
    rec_hip_ok = False
    rec_hip_vel = 0.0

    # Check whether the person was non-horizontal before the current frame (rejects rolling
    # over while already lying horizontally in bed). Use index iteration so deque inputs work.
    had_non_horizontal_prior = False
    for idx in range(n - 1):
        s = samples[idx]
        if s.is_noisy_or_occluded:
            continue
        if s.torso_ok:
            if s.torso_angle < 0.95:
                had_non_horizontal_prior = True
                break
        elif s.aspect < 1.15 or (s.head_sh_ok and s.head_sh_angle < 0.70):
            had_non_horizontal_prior = True
            break

    def _anchor_points(s: FramePoseSample) -> list[tuple[np.ndarray, bool, bool]]:
        """Return [(xy_px, is_valid, is_upper_body), ...] for head, shoulder-mid, hip-mid."""
        anchors: list[tuple[np.ndarray, bool, bool]] = []
        head_vis = s.valid_mask[:5]
        if np.any(head_vis):
            anchors.append((s.kpts_px[:5][head_vis, :2].mean(axis=0), True, True))
        else:
            anchors.append((np.zeros(2, dtype=np.float32), False, True))

        sh_vis = s.valid_mask[[5, 6]]
        if np.any(sh_vis):
            anchors.append((s.kpts_px[[5, 6]][sh_vis, :2].mean(axis=0), True, True))
        else:
            anchors.append((np.zeros(2, dtype=np.float32), False, True))

        hp_vis = s.valid_mask[[11, 12]]
        if np.any(hp_vis):
            anchors.append((s.kpts_px[[11, 12]][hp_vis, :2].mean(axis=0), True, False))
        else:
            anchors.append((np.zeros(2, dtype=np.float32), False, False))

        return anchors

    cached_anchors = [_anchor_points(s) for s in samples]

    for i in range(lag, n):
        prev_s = samples[i - lag]
        cur_s = samples[i]
        if prev_s.is_noisy_or_occluded or cur_s.is_noisy_or_occluded:
            continue

        # Time-gap & FPS-aware normalization when monotonic timestamps are populated
        eff_lag = float(lag)
        if prev_s.timestamp_mono > 0.0 and cur_s.timestamp_mono > 0.0:
            dt = cur_s.timestamp_mono - prev_s.timestamp_mono
            if dt > max_gap_seconds:
                # Skip pairs spanning a long occlusion gap to prevent synthetic velocity spikes
                continue
            if dt > 0.0:
                # 15.0 strided steps/sec = 30 FPS / stride 2 reference cadence
                eff_lag = max(dt * 15.0, 1.0)

        in_recent_tail = i >= tail_start
        ref_scale = max(prev_s.scale_px, cur_s.scale_px, 1.0)
        denom = eff_lag * ref_scale

        # 1. Sustained core body velocity (head, mid-shoulder, mid-hip)
        prev_anc = cached_anchors[i - lag]
        cur_anc = cached_anchors[i]
        for a_idx in range(3):
            p_xy, p_ok, is_upper = prev_anc[a_idx]
            c_xy, c_ok, _ = cur_anc[a_idx]
            if p_ok and c_ok:
                dx_px = float(c_xy[0] - p_xy[0])
                dy_px = float(c_xy[1] - p_xy[1])
                speed = float(np.hypot(dx_px, dy_px)) / denom
                if speed > max_core_vel:
                    max_core_vel = speed
                if in_recent_tail and speed > rec_core_vel:
                    rec_core_vel = speed
                if a_idx == 2 and in_recent_tail:
                    rec_hip_ok = True
                    if speed > rec_hip_vel:
                        rec_hip_vel = speed
                if is_upper:
                    down_v = dy_px / denom
                    if down_v > max_down_vel:
                        max_down_vel = down_v
                    if in_recent_tail and down_v > rec_down_vel:
                        rec_down_vel = down_v

        # 2. Positive (toward horizontal) torso angular rate — ignores standing back up!
        if prev_s.torso_ok and cur_s.torso_ok:
            da = (cur_s.torso_angle - prev_s.torso_angle) / eff_lag
            if da > max_dangle:
                max_dangle = da
            if in_recent_tail and da > rec_dangle:
                rec_dangle = da

        # 3. Sustained aspect expansion rate (raw `daspect` and exact arctan integral)
        dasp = (cur_s.aspect - prev_s.aspect) / eff_lag
        if dasp > max_raw_dasp:
            max_raw_dasp = dasp
        if in_recent_tail and dasp > rec_raw_dasp:
            rec_raw_dasp = dasp
        damped = (float(np.arctan(cur_s.aspect)) - float(np.arctan(prev_s.aspect))) / eff_lag
        if damped > max_damped_dasp:
            max_damped_dasp = damped
        if in_recent_tail and damped > rec_damped_dasp:
            rec_damped_dasp = damped

    _ = engineered_window

    return WindowKinematics(
        max_core_velocity=max_core_vel,
        max_downward_velocity=max_down_vel,
        max_torso_angle_rate=max_dangle,
        max_raw_aspect_rate=max_raw_dasp,
        max_damped_aspect_rate=max_damped_dasp,
        curr_aspect=curr.aspect,
        curr_torso_angle=curr.torso_angle,
        curr_torso_dy=curr.torso_dy,
        curr_torso_ok=curr.torso_ok,
        curr_h_px=curr.h_px,
        recent_core_velocity=rec_core_vel,
        recent_downward_velocity=rec_down_vel,
        recent_torso_angle_rate=rec_dangle,
        recent_raw_aspect_rate=rec_raw_dasp,
        recent_damped_aspect_rate=rec_damped_dasp,
        recent_hip_ok=rec_hip_ok,
        recent_hip_velocity=rec_hip_vel,
        had_non_horizontal_prior=had_non_horizontal_prior,
    )
