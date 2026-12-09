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


def _coerce_kpts_17x3(kpts: np.ndarray | None) -> np.ndarray | None:
    """Safely view/reshape input keypoints as (17, 3) float32, returning None if malformed."""
    if kpts is None:
        return None
    arr = np.asarray(kpts, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[0] >= 17 and arr.shape[1] >= 3:
        return arr[:17, :3]
    if arr.size >= 17 * 3 and arr.size % 3 == 0:
        return arr.reshape(-1, 3)[:17]
    return None


def normalize_frame(kpts: np.ndarray, min_conf: float = 0.20) -> np.ndarray:
    """
    Exact replica of notebook `normalize_frame(kpts)`:
    17x3 -> 52 float32 vector:
      - out[0:51]: interleaved [x_norm, y_norm, conf_masked] for 17 COCO keypoints
      - out[51]:   person keypoint tight-bbox aspect ratio clip(w / h, 0, 5)
    """
    out = np.zeros(RAW_DIM, dtype=np.float32)
    kpts_arr = _coerce_kpts_17x3(kpts)
    if kpts_arr is None:
        return out

    x, y, c = kpts_arr.T
    valid = (c >= min_conf) & (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y) & np.isfinite(c)
    if valid.sum() < 2:
        return out

    xmin, xmax = x[valid].min(), x[valid].max()
    ymin, ymax = y[valid].min(), y[valid].max()
    w, h = max(float(xmax - xmin), 1e-5), max(float(ymax - ymin), 1e-5)

    with np.errstate(invalid="ignore", over="ignore"):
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
    elif raw_arr.ndim != 3:
        raise ValueError(
            f"Expected 2D (T, {RAW_DIM}) or 3D (N, T, {RAW_DIM}) raw array, got shape {raw_arr.shape}"
        )

    n, t, d = raw_arr.shape
    if d != RAW_DIM:
        raise ValueError(f"Expected raw feature dim {RAW_DIM}, got {d}")
    if n == 0 or t == 0:
        empty = np.zeros((n, t, FEATURE_DIM), dtype=np.float32)
        return empty[0] if squeeze_batch else empty
    if not np.all(np.isfinite(raw_arr)):
        raw_arr = np.nan_to_num(raw_arr, nan=0.0, posinf=0.0, neginf=0.0)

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
    f_arr = np.asarray(features, dtype=np.float32)
    m_arr = np.asarray(mean, dtype=np.float32)
    s_arr = np.asarray(std, dtype=np.float32)
    if not np.all(np.isfinite(f_arr)):
        f_arr = np.nan_to_num(f_arr, nan=0.0, posinf=0.0, neginf=0.0)
    if not np.all(np.isfinite(m_arr)):
        m_arr = np.nan_to_num(m_arr, nan=0.0, posinf=0.0, neginf=0.0)
    if np.any(s_arr == 0.0) or not np.all(np.isfinite(s_arr)):
        s_arr = np.where(np.isfinite(s_arr) & (s_arr != 0.0), s_arr, np.float32(1.0))
    return ((f_arr - m_arr) / s_arr).astype(np.float32)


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
    head_below_sh_ratio: float = 0.0 # (head_y - sh_y) / sh_span_px (positive when head below shoulders)
    thigh_ok: bool = False
    thigh_angle: float = 0.0        # radians from vertical (hip -> knee)
    thigh_dy_ratio: float = 0.0     # (knee_y - hip_y) / h_px
    thigh_dy_scale_ratio: float = 0.0
    shin_ok: bool = False
    shin_angle: float = 0.0         # radians from vertical (knee -> ankle)
    shin_dy_ratio: float = 0.0      # (ankle_y - knee_y) / h_px
    shin_dy_scale_ratio: float = 0.0
    is_plank_arm_propped: bool = False  # vertical straight-arm high-plank / push-up support


def _matched_segment_pair(
    pts: np.ndarray,
    valid_mask: np.ndarray,
    left_a: int,
    right_a: int,
    left_b: int,
    right_b: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Compute anatomical segment endpoints (a -> b) without diagonal left-to-right width bias:
      - All 4 joints visible -> exact left/right midpoints
      - Only left side visible -> (left_a, left_b)
      - Only right side visible -> (right_a, right_b)
      - Pure cross-body diagonal (e.g. L-shoulder + R-hip only) -> None
    """
    a_l, a_r = bool(valid_mask[left_a]), bool(valid_mask[right_a])
    b_l, b_r = bool(valid_mask[left_b]), bool(valid_mask[right_b])
    if a_l and a_r and b_l and b_r:
        return (pts[left_a] + pts[right_a]) * 0.5, (pts[left_b] + pts[right_b]) * 0.5
    if a_l and b_l and not (a_r and b_r):
        return pts[left_a], pts[left_b]
    if a_r and b_r and not (a_l and b_l):
        return pts[right_a], pts[right_b]
    if a_l and b_l and a_r and b_r:
        return (pts[left_a] + pts[right_a]) * 0.5, (pts[left_b] + pts[right_b]) * 0.5
    return None


def extract_frame_sample(
    kpts: np.ndarray,
    min_kpt_conf: float = 0.20,
    min_frame_mean_conf: float = 0.32,
    min_valid_keypoints: int = 4,
    timestamp_mono: float = 0.0,
) -> FramePoseSample:
    """
    Evaluate keypoint quality, reject noisy/heavily-occluded frames (< 0.20 confidence),
    and compute the 52-dim normalized frame vector plus pixel-scale metadata.
    """
    ts_mono = float(timestamp_mono) if np.isfinite(timestamp_mono) else 0.0
    kpts_arr = _coerce_kpts_17x3(kpts)
    if kpts_arr is None:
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
            timestamp_mono=ts_mono,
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
            timestamp_mono=ts_mono,
        )

    raw_52 = normalize_frame(kpts_arr, min_conf=min_kpt_conf)
    w_px = float(max(x[valid_mask].max() - x[valid_mask].min(), 1e-5))
    h_px = float(max(y[valid_mask].max() - y[valid_mask].min(), 1e-5))
    scale_px = float(max(w_px, h_px))
    aspect = float(raw_52[51])

    kpts_xy = kpts_arr[:, :2]
    sh_vis = valid_mask[[5, 6]]
    torso_pair = _matched_segment_pair(kpts_xy, valid_mask, 5, 6, 11, 12)
    torso_ok = torso_pair is not None
    if torso_pair is not None:
        # Use exact 4-point midpoints when all 4 torso joints are visible, or matched
        # anatomical side pair (L-sh/L-hip or R-sh/R-hip) under partial occlusion.
        # Computed in unclipped pixel space (consistent with leg/thigh/shin/head angles)
        # so flat-on-floor poses with w_px / h_px > 5.0 are never biased upright by aspect clipping.
        sh_t, hp_t = torso_pair
        dx_px = abs(float(sh_t[0] - hp_t[0]))
        dy_px = float(hp_t[1] - sh_t[1])
        torso_angle = float(np.arctan2(dx_px, dy_px))
        torso_dy = float(dy_px / h_px)
    else:
        torso_angle = 0.0
        torso_dy = 0.0

    # Upper-body head-to-shoulder and shoulder-line orientation cues (for hips-cropped webcam views)
    if valid_mask[5] and valid_mask[6]:
        sh_span_x = abs(float(kpts_arr[6, 0] - kpts_arr[5, 0]))
        sh_span_y = abs(float(kpts_arr[6, 1] - kpts_arr[5, 1]))
        sh_span_px = float(np.hypot(sh_span_x, sh_span_y))
        # Reject collapsed side-profile shoulder overlap where atan2(dy, dx) explodes on tiny noise
        if sh_span_px >= 0.15 * scale_px:
            sh_line_ok = True
            sh_line_angle = float(np.arctan2(sh_span_y, sh_span_x))
        else:
            sh_line_ok = False
            sh_line_angle = 0.0
    else:
        sh_line_ok = False
        sh_span_x = 0.0
        sh_span_px = 0.0
        sh_line_angle = 0.0

    head_vis = valid_mask[:5]
    # Require both shoulders for head-to-shoulder angle so single-shoulder occlusion
    # never shifts the neck anchor laterally by half a shoulder width.
    if np.any(head_vis) and sh_vis.all():
        head_px = kpts_arr[:5][head_vis, :2].mean(axis=0)
        sh_px = kpts_arr[[5, 6], :2].mean(axis=0)
        head_sh_dx = abs(float(sh_px[0] - head_px[0]))
        head_sh_ok = True
        head_sh_angle = float(
            np.arctan2(head_sh_dx, float(sh_px[1] - head_px[1]))
        )
        head_sh_dx_ratio = float(head_sh_dx / max(sh_span_x, 1.0)) if sh_line_ok else 1.0
        head_below_sh_ratio = (
            float((head_px[1] - sh_px[1]) / max(sh_span_px, 1.0)) if sh_line_ok else 0.0
        )
    else:
        head_sh_ok = False
        head_sh_angle = 0.0
        head_sh_dx_ratio = 0.0
        head_below_sh_ratio = 0.0

    # Lower-body segments: thigh (hip->knee), shin (knee->ankle), and overall leg (hip->ankle)
    # to distinguish standing waist-bends, kneeling (vertical thighs), seated desk-slumps
    # (vertical shins), and sofa/couch recline from flat-on-floor falls.
    thigh_pair = _matched_segment_pair(kpts_xy, valid_mask, 11, 12, 13, 14)
    if thigh_pair is not None:
        hp_t, kn_t = thigh_pair
        th_dx = float(abs(kn_t[0] - hp_t[0]))
        th_dy = float(kn_t[1] - hp_t[1])
        thigh_ok = True
        thigh_angle = float(np.arctan2(th_dx, th_dy))
        thigh_dy_ratio = float(th_dy / max(h_px, 1e-5))
        thigh_dy_scale_ratio = float(th_dy / max(scale_px, 1e-5))
    else:
        thigh_ok = False
        thigh_angle = 0.0
        thigh_dy_ratio = 0.0
        thigh_dy_scale_ratio = 0.0

    shin_pair = _matched_segment_pair(kpts_xy, valid_mask, 13, 14, 15, 16)
    if shin_pair is not None:
        kn_s, an_s = shin_pair
        shn_dx = float(abs(an_s[0] - kn_s[0]))
        shn_dy = float(an_s[1] - kn_s[1])
        shin_ok = True
        shin_angle = float(np.arctan2(shn_dx, shn_dy))
        shin_dy_ratio = float(shn_dy / max(h_px, 1e-5))
        shin_dy_scale_ratio = float(shn_dy / max(scale_px, 1e-5))
    else:
        shin_ok = False
        shin_angle = 0.0
        shin_dy_ratio = 0.0
        shin_dy_scale_ratio = 0.0

    leg_pair = _matched_segment_pair(kpts_xy, valid_mask, 11, 12, 15, 16)
    if leg_pair is None:
        leg_pair = thigh_pair
    if leg_pair is None:
        leg_pair = shin_pair
    if leg_pair is not None:
        leg_top, leg_bot = leg_pair
        leg_dx = float(abs(leg_bot[0] - leg_top[0]))
        leg_dy = float(leg_bot[1] - leg_top[1])
        leg_ok = True
        leg_angle = float(np.arctan2(leg_dx, leg_dy))
        leg_dy_ratio = float(leg_dy / max(h_px, 1e-5))
        leg_dy_scale_ratio = float(leg_dy / max(scale_px, 1e-5))
    else:
        leg_ok = False
        leg_angle = 0.0
        leg_dy_ratio = 0.0
        leg_dy_scale_ratio = 0.0

    # Straight-arm high-plank / push-up / burpee support detection:
    # shoulders & hips propped well off floor directly above vertically planted wrists at ankle level.
    is_plank_arm_propped = False
    wr_vis = valid_mask[[9, 10]]
    ank_vis = valid_mask[[15, 16]]
    if torso_ok and leg_ok and np.any(sh_vis) and np.any(wr_vis) and np.any(ank_vis):
        sh_m = kpts_xy[[5, 6]][sh_vis].mean(axis=0)
        wr_m = kpts_xy[[9, 10]][wr_vis].mean(axis=0)
        an_m = kpts_xy[[15, 16]][ank_vis].mean(axis=0)
        arm_dy = float(wr_m[1] - sh_m[1])
        arm_dx = abs(float(wr_m[0] - sh_m[0]))
        if (
            arm_dy >= 0.55 * h_px
            and arm_dy >= 0.20 * scale_px
            and arm_dx / max(arm_dy, 1.0) < 0.40
            and abs(float(wr_m[1] - an_m[1])) <= 0.18 * h_px
            and torso_dy >= 0.28
            and torso_angle < 1.35
            and leg_dy_ratio >= 0.30
        ):
            is_plank_arm_propped = True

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
        timestamp_mono=ts_mono,
        head_below_sh_ratio=head_below_sh_ratio,
        thigh_ok=thigh_ok,
        thigh_angle=thigh_angle,
        thigh_dy_ratio=thigh_dy_ratio,
        thigh_dy_scale_ratio=thigh_dy_scale_ratio,
        shin_ok=shin_ok,
        shin_angle=shin_angle,
        shin_dy_ratio=shin_dy_ratio,
        shin_dy_scale_ratio=shin_dy_scale_ratio,
        is_plank_arm_propped=is_plank_arm_propped,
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
    recent_hip_downward_velocity: float = 0.0
    had_non_horizontal_prior: bool = True
    recent_ankle_ok: bool = False
    recent_ankle_downward_velocity: float = 0.0
    recent_abs_torso_angle_change: float = 0.0
    recent_abs_aspect_change: float = 0.0
    recent_shoulder_downward_velocity: float = 0.0


def _smooth_scalar_series(
    values: list[float],
    valid_flags: list[bool],
    timestamps: list[float],
    half_w: int,
    max_gap_seconds: float,
    endpoint_active_motion: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Zero-latency glitch-resistant 3-point median smoother for scalar posture series:
      - Interior points (`0 < j < n-1`): centered median over valid local neighbors
        (exact identity on monotonic ramps, 100% rejects 1-sample glitches).
      - Newest endpoint (`j == n-1`): preserves monotonic fall progression (or an orientation
        flip during already-active rapid body motion) with ZERO step latency, while clamping
        sudden 1-frame glitch spikes out of calm/slow motion to `median(a, b, c)`.
    """
    n = len(values)
    out = np.zeros(n, dtype=np.float32)
    ok = np.zeros(n, dtype=bool)
    if half_w <= 0 or n <= 2:
        for j in range(n):
            if valid_flags[j]:
                out[j] = values[j]
                ok[j] = True
        return out, ok

    for j in range(n):
        if not valid_flags[j]:
            continue
        tj = timestamps[j]
        if j == 0:
            out[j] = values[j]
            ok[j] = True
            continue
        if j == n - 1:
            if endpoint_active_motion:
                out[j] = values[j]
                ok[j] = True
                continue
            # Causal endpoint check: allow latest value without lag ONLY when preceded
            # by sustained same-direction movement (kills 1-frame spikes out of slow motion!).
            prev2 = [
                m
                for m in (j - 2, j - 1)
                if m >= 0
                and valid_flags[m]
                and (tj <= 0.0 or timestamps[m] <= 0.0 or abs(tj - timestamps[m]) <= max_gap_seconds)
            ]
            if len(prev2) == 2:
                a, b, c = values[prev2[0]], values[prev2[1]], values[j]
                d1, d2 = b - a, c - b
                same_dir = (d1 > 0.0 and d2 > 0.0) or (d1 < 0.0 and d2 < 0.0)
                if same_dir and abs(d1) >= 0.25 * abs(d2):
                    out[j] = c
                else:
                    out[j] = float(np.median([a, b, c]))
            else:
                out[j] = values[j]
            ok[j] = True
            continue

        lo = max(0, j - half_w)
        hi = min(n, j + half_w + 1)
        nbr_vals = [
            values[m]
            for m in range(lo, hi)
            if valid_flags[m]
            and (tj <= 0.0 or timestamps[m] <= 0.0 or abs(tj - timestamps[m]) <= max_gap_seconds)
        ]
        if nbr_vals:
            out[j] = float(np.median(nbr_vals))
            ok[j] = True
    return out, ok


def compute_window_kinematics(
    samples: Sequence[FramePoseSample],
    engineered_window: np.ndarray,
    sustained_lag_steps: int = 4,
    recent_tail_steps: int = 5,
    max_gap_seconds: float = 1.0,
) -> WindowKinematics:
    """
    Compute jitter-resistant, occlusion-masked kinematic rates over the buffered window.

    Adapts multi-step lag (`~0.27-0.30s` physical window, up to `sustained_lag_steps=4`)
    to the actual stream cadence so low-FPS (< 4 FPS) feeds keep valid kinematics, uses
    running median smoothing to annihilate 1-3 frame YOLO pose glitches without distorting
    monotonic fall ramps, and matches identical visible keypoint indices across pairs so
    partial occlusion flickering never teleports anchor midpoints.
    """
    n = len(samples)
    if n == 0:
        return WindowKinematics(
            max_core_velocity=0.0,
            max_downward_velocity=0.0,
            max_torso_angle_rate=0.0,
            max_raw_aspect_rate=0.0,
            max_damped_aspect_rate=0.0,
            curr_aspect=0.0,
            curr_torso_angle=0.0,
            curr_torso_dy=0.0,
            curr_torso_ok=False,
            curr_h_px=0.0,
        )
    curr = samples[-1]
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

    # Adapt smoothing lag to actual inter-sample cadence (prevents <4 FPS cliff where
    # lag=4 spans >1.0s and skips every pair).
    step_dts: list[float] = []
    for k in range(1, n):
        p_t = samples[k - 1].timestamp_mono
        c_t = samples[k].timestamp_mono
        if p_t > 0.0 and c_t > p_t:
            dt_step = c_t - p_t
            if dt_step <= max_gap_seconds:
                step_dts.append(dt_step)
    if step_dts:
        recent_dts = step_dts[-8:]
        median_step_dt = float(np.median(recent_dts))
        target_lag = max(1, int(round(0.30 / max(median_step_dt, 1e-3))))
        lag = min(max(1, sustained_lag_steps), target_lag, n - 1)
    else:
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
    rec_hip_down_vel = 0.0
    rec_ank_ok = False
    rec_ank_down_vel = 0.0
    rec_abs_da = 0.0
    rec_abs_dasp = 0.0
    rec_sh_down_vel = 0.0

    # Check whether the person had a sustained CONSECUTIVE non-horizontal prior posture:
    # - Standing on upright legs (even when deeply bent at waist >2s) counts as non-horizontal.
    # - Requiring consecutive non-horizontal frames (< 0.75 rad / ~43 deg) rejects both
    #   isolated 1-frame glitches and brief bed roll-over / half-get-up props.
    valid_prior_count = 0
    consec_non_horiz = 0
    max_consec_non_horiz = 0
    for idx in range(n - 1):
        s = samples[idx]
        if s.is_noisy_or_occluded:
            continue
        valid_prior_count += 1
        upright_legs_prior = (
            s.leg_ok
            and s.leg_angle < 0.65
            and s.leg_dy_ratio >= 0.42
            and s.leg_dy_scale_ratio >= 0.38
        )
        if upright_legs_prior:
            is_non_horiz = True
        elif s.torso_ok:
            is_non_horiz = s.torso_angle < 0.75
        else:
            is_non_horiz = s.aspect < 1.15 or (s.head_sh_ok and s.head_sh_angle < 0.70)

        if is_non_horiz:
            consec_non_horiz += 1
            if consec_non_horiz > max_consec_non_horiz:
                max_consec_non_horiz = consec_non_horiz
        else:
            consec_non_horiz = 0

    min_prior_req = 3 if valid_prior_count >= 6 else (2 if valid_prior_count >= 2 else 1)
    had_non_horizontal_prior = max_consec_non_horiz >= min_prior_req

    # Zero-latency 3-point median smoothing (at lag>=2) annihilates 1-frame YOLO glitches
    # without delaying monotonic fall ramps; paired with head-outlier gating below, it also
    # suppresses multi-frame head-teleport outliers during slow ADLs.
    scalar_hw = 1 if lag >= 2 else 0
    pos_hw = 1 if lag >= 3 else 0

    # Check if body was ALREADY in rapid core motion immediately prior to `n-1`
    # (allows rapid top-down 180-deg radial flips at `n-1` without clamping them as glitches).
    endpoint_active_motion = False
    if n >= 3 and not samples[n - 2].is_noisy_or_occluded and not samples[n - 3].is_noisy_or_occluded:
        s_prev2, s_prev1 = samples[n - 3], samples[n - 2]
        dt_pre = (
            s_prev1.timestamp_mono - s_prev2.timestamp_mono
            if (s_prev1.timestamp_mono > 0.0 and s_prev2.timestamp_mono > 0.0)
            else 0.0667
        )
        if 0.0 < dt_pre <= max_gap_seconds:
            sh_b = (s_prev1.valid_mask & s_prev2.valid_mask)[[5, 6]]
            if np.any(sh_b):
                idxs_sh = np.array([5, 6], dtype=np.int64)[sh_b]
                d_pre = s_prev1.kpts_px[idxs_sh, :2].mean(axis=0) - s_prev2.kpts_px[idxs_sh, :2].mean(axis=0)
                pre_v = float(np.hypot(float(d_pre[0]), float(d_pre[1]))) / (
                    max(dt_pre * 15.0, 1.0) * max(s_prev1.scale_px, s_prev2.scale_px, 1.0)
                )
                endpoint_active_motion = pre_v >= 0.08

    ts_list = [s.timestamp_mono for s in samples]
    valid_list = [not s.is_noisy_or_occluded for s in samples]
    sm_aspect, _ = _smooth_scalar_series(
        [s.aspect for s in samples],
        valid_list,
        ts_list,
        scalar_hw,
        max_gap_seconds,
        endpoint_active_motion=endpoint_active_motion,
    )
    sm_ta, sm_ta_ok = _smooth_scalar_series(
        [s.torso_angle for s in samples],
        [not s.is_noisy_or_occluded and s.torso_ok for s in samples],
        ts_list,
        scalar_hw,
        max_gap_seconds,
        endpoint_active_motion=endpoint_active_motion,
    )
    sm_hsh, sm_hsh_ok = _smooth_scalar_series(
        [s.head_sh_angle for s in samples],
        [not s.is_noisy_or_occluded and s.head_sh_ok for s in samples],
        ts_list,
        scalar_hw,
        max_gap_seconds,
        endpoint_active_motion=endpoint_active_motion,
    )
    sm_shl, sm_shl_ok = _smooth_scalar_series(
        [s.sh_line_angle for s in samples],
        [not s.is_noisy_or_occluded and s.sh_line_ok for s in samples],
        ts_list,
        scalar_hw,
        max_gap_seconds,
        endpoint_active_motion=endpoint_active_motion,
    )

    sm_kpts_xy = np.zeros((n, 17, 2), dtype=np.float32)
    for j in range(n):
        sj = samples[j]
        sm_kpts_xy[j] = sj.kpts_px[:, :2]
        if sj.is_noisy_or_occluded or pos_hw <= 0 or j == 0:
            continue
        tj = sj.timestamp_mono
        if j == n - 1:
            if endpoint_active_motion:
                continue
            # Causal endpoint check per keypoint coordinate: keep real monotonic drop,
            # reject single-frame position teleport at n-1.
            p_prev = [
                m
                for m in (j - 2, j - 1)
                if m >= 0
                and not samples[m].is_noisy_or_occluded
                and (tj <= 0.0 or samples[m].timestamp_mono <= 0.0 or abs(tj - samples[m].timestamp_mono) <= 0.50)
            ]
            if len(p_prev) == 2:
                m0, m1 = p_prev
                for k_idx in (0, 1, 2, 3, 4, 5, 6, 11, 12, 15, 16):
                    if not (sj.valid_mask[k_idx] and samples[m0].valid_mask[k_idx] and samples[m1].valid_mask[k_idx]):
                        continue
                    pa = samples[m0].kpts_px[k_idx, :2]
                    pb = samples[m1].kpts_px[k_idx, :2]
                    pc = sj.kpts_px[k_idx, :2]
                    d1 = float(np.linalg.norm(pb - pa))
                    d2 = float(np.linalg.norm(pc - pb))
                    if d2 > 2.5 * max(d1, 2.0) and d2 > 0.35 * max(sj.scale_px, 1.0):
                        sm_kpts_xy[j, k_idx] = np.median(np.stack([pa, pb, pc], axis=0), axis=0)
            continue

        lo = max(0, j - pos_hw)
        hi = min(n, j + pos_hw + 1)
        p_nbrs = [
            m
            for m in range(lo, hi)
            if not samples[m].is_noisy_or_occluded
            and (
                tj <= 0.0
                or samples[m].timestamp_mono <= 0.0
                or abs(samples[m].timestamp_mono - tj) <= 0.50
            )
        ]
        if len(p_nbrs) >= 2:
            for k_idx in (0, 1, 2, 3, 4, 5, 6, 11, 12, 15, 16):
                if not sj.valid_mask[k_idx]:
                    continue
                pts_k = [
                    samples[m].kpts_px[k_idx, :2]
                    for m in p_nbrs
                    if samples[m].valid_mask[k_idx]
                ]
                if len(pts_k) >= 2:
                    sm_kpts_xy[j, k_idx] = np.median(np.stack(pts_k, axis=0), axis=0)

    head_idxs = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    sh_idxs = np.array([5, 6], dtype=np.int64)
    hp_idxs = np.array([11, 12], dtype=np.int64)
    ank_idxs = np.array([15, 16], dtype=np.int64)

    for i in range(lag, n):
        p_idx = i - lag
        prev_s = samples[p_idx]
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
        both_mask = prev_s.valid_mask & cur_s.valid_mask

        # 1. Sustained core body velocity using ONLY mutually visible joint indices
        #    (eliminates midpoint teleportation when 1 shoulder or 1 hip flickers <0.20 conf).
        sh_vel = 0.0
        sh_both = sh_idxs[both_mask[sh_idxs]]
        sh_ok_pair = len(sh_both) > 0
        if sh_ok_pair:
            d_sh = sm_kpts_xy[i, sh_both].mean(axis=0) - sm_kpts_xy[p_idx, sh_both].mean(axis=0)
            sh_vel = float(np.hypot(float(d_sh[0]), float(d_sh[1]))) / denom
            sh_down_v = float(d_sh[1]) / denom
            if sh_vel > max_core_vel:
                max_core_vel = sh_vel
            if in_recent_tail and sh_vel > rec_core_vel:
                rec_core_vel = sh_vel
            if sh_down_v > max_down_vel:
                max_down_vel = sh_down_v
            if in_recent_tail:
                if sh_down_v > rec_down_vel:
                    rec_down_vel = sh_down_v
                if sh_down_v > rec_sh_down_vel:
                    rec_sh_down_vel = sh_down_v

        hd_both = head_idxs[both_mask[head_idxs]]
        if len(hd_both) > 0:
            d_hd = sm_kpts_xy[i, hd_both].mean(axis=0) - sm_kpts_xy[p_idx, hd_both].mean(axis=0)
            hd_vel = float(np.hypot(float(d_hd[0]), float(d_hd[1]))) / denom
            hd_down_v = float(d_hd[1]) / denom
            # Suppress isolated multi-frame head-keypoint teleport outliers when shoulders
            # barely moved (a real body fall always accelerates the shoulders too).
            head_is_outlier = (
                sh_ok_pair
                and hd_vel > 0.15
                and hd_vel > 2.5 * max(sh_vel, 0.025)
            )
            if not head_is_outlier:
                if hd_vel > max_core_vel:
                    max_core_vel = hd_vel
                if in_recent_tail and hd_vel > rec_core_vel:
                    rec_core_vel = hd_vel
                if hd_down_v > max_down_vel:
                    max_down_vel = hd_down_v
                if in_recent_tail and hd_down_v > rec_down_vel:
                    rec_down_vel = hd_down_v

        hp_both = hp_idxs[both_mask[hp_idxs]]
        if len(hp_both) > 0:
            d_hp = sm_kpts_xy[i, hp_both].mean(axis=0) - sm_kpts_xy[p_idx, hp_both].mean(axis=0)
            hp_vel = float(np.hypot(float(d_hp[0]), float(d_hp[1]))) / denom
            hp_down_v = float(d_hp[1]) / denom
            if hp_vel > max_core_vel:
                max_core_vel = hp_vel
            if in_recent_tail:
                rec_hip_ok = True
                if hp_vel > rec_core_vel:
                    rec_core_vel = hp_vel
                if hp_vel > rec_hip_vel:
                    rec_hip_vel = hp_vel
                if hp_down_v > rec_hip_down_vel:
                    rec_hip_down_vel = hp_down_v

        ank_both = ank_idxs[both_mask[ank_idxs]]
        if in_recent_tail and len(ank_both) > 0:
            d_ank = sm_kpts_xy[i, ank_both].mean(axis=0) - sm_kpts_xy[p_idx, ank_both].mean(axis=0)
            ank_down_v = float(d_ank[1]) / denom
            rec_ank_ok = True
            if ank_down_v > rec_ank_down_vel:
                rec_ank_down_vel = ank_down_v

        # 2. Positive (toward horizontal) torso angular rate — ignores standing back up!
        if sm_ta_ok[p_idx] and sm_ta_ok[i]:
            raw_delta_a = float(sm_ta[i] - sm_ta[p_idx])
            da = raw_delta_a / eff_lag
            if da > max_dangle:
                max_dangle = da
            if in_recent_tail:
                if da > rec_dangle:
                    rec_dangle = da
                if abs(raw_delta_a) > rec_abs_da:
                    rec_abs_da = abs(raw_delta_a)
        elif (
            sm_hsh_ok[p_idx]
            and sm_hsh_ok[i]
            and sm_shl_ok[p_idx]
            and sm_shl_ok[i]
        ):
            # Chest-up webcam fallback (hips cropped): require BOTH head-shoulder and
            # shoulder-line angles to tilt rapidly together (ignores isolated head nods or shrugs)
            da = (
                min(
                    float(sm_hsh[i] - sm_hsh[p_idx]),
                    float(sm_shl[i] - sm_shl[p_idx]),
                )
                / eff_lag
            )
            if da > max_dangle:
                max_dangle = da
            if in_recent_tail and da > rec_dangle:
                rec_dangle = da

        # 3. Sustained aspect expansion rate (raw `daspect` and exact arctan integral)
        raw_delta_asp = float(sm_aspect[i] - sm_aspect[p_idx])
        dasp = raw_delta_asp / eff_lag
        if dasp > max_raw_dasp:
            max_raw_dasp = dasp
        if in_recent_tail:
            if dasp > rec_raw_dasp:
                rec_raw_dasp = dasp
            if abs(raw_delta_asp) > rec_abs_dasp:
                rec_abs_dasp = abs(raw_delta_asp)
        damped = (
            float(np.arctan(float(sm_aspect[i]))) - float(np.arctan(float(sm_aspect[p_idx])))
        ) / eff_lag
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
        recent_hip_downward_velocity=rec_hip_down_vel,
        had_non_horizontal_prior=had_non_horizontal_prior,
        recent_ankle_ok=rec_ank_ok,
        recent_ankle_downward_velocity=rec_ank_down_vel,
        recent_abs_torso_angle_change=rec_abs_da,
        recent_abs_aspect_change=rec_abs_dasp,
        recent_shoulder_downward_velocity=rec_sh_down_vel,
    )
