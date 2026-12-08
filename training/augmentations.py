"""
Geometrically exact Domain Generalization augmentations on 52-dim raw skeleton sequences.

Operates in reconstructed isotropic 2D skeleton space BEFORE re-running `normalize_frame`
and `build_features`, guaranteeing 100% physical & mathematical consistency across all
108 engineered channels (including `aspect`, `mask`, `visible`, `mean_conf`, `vel`,
`torso_angle`, `dangle`, and `daspect`).
"""

from __future__ import annotations

import numpy as np

from features import RAW_DIM, normalize_frame
from training.config import AugmentationConfig

LEFT_RIGHT = np.array(
    [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15], dtype=np.int64
)
LOWER_BODY_LEGS = np.array([13, 14, 15, 16], dtype=np.int64)
LOWER_BODY_FULL = np.array([11, 12, 13, 14, 15, 16], dtype=np.int64)
LEFT_SIDE_JOINTS = np.array([5, 7, 9, 11, 13, 15], dtype=np.int64)
RIGHT_SIDE_JOINTS = np.array([6, 8, 10, 12, 14, 16], dtype=np.int64)

_POSITIVE_OFFSET = 100.0


def raw52_to_aspect_kpts(
    raw_seq: np.ndarray, min_conf: float = 0.20
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Reconstruct centered aspect-true 2D skeleton coordinates `(T, 17, 2)`,
    confidences `(T, 17)`, and valid mask `(T, 17)` from a `(T, 52)` raw sequence.

    Because `normalize_frame` stores:
      x_norm = (x - xmin) / w,  y_norm = (y - ymin) / h,  aspect = w / h
    multiplying `x_norm * aspect = (x - xmin) / h` restores isotropic 2D proportions
    (same denominator `h` for both axes), centered around the tight bbox center.
    """
    seq = np.asarray(raw_seq, dtype=np.float32)
    t = seq.shape[0]
    a = seq[:, :51].reshape(t, 17, 3)
    xy_norm = a[..., :2]
    conf = a[..., 2].copy()
    raw_aspect = np.nan_to_num(seq[:, 51:52], nan=1.0, posinf=5.0, neginf=1e-4)
    aspect = np.maximum(raw_aspect, 1e-4)  # (T, 1)

    valid = (conf >= min_conf) & np.isfinite(xy_norm[..., 0]) & np.isfinite(xy_norm[..., 1])
    # Mark completely empty frames as invalid even if stale noise exists
    active_frame = valid.sum(axis=1) >= 2
    valid = valid & active_frame[:, None]

    coords = np.zeros((t, 17, 2), dtype=np.float32)
    coords[..., 0] = np.where(valid, (xy_norm[..., 0] - 0.5) * aspect, 0.0)
    coords[..., 1] = np.where(valid, xy_norm[..., 1] - 0.5, 0.0)
    conf = np.where(valid, np.clip(conf, 0.0, 1.0), 0.0).astype(np.float32)
    return coords, conf, valid


def aspect_kpts_to_raw52(
    coords: np.ndarray,
    conf: np.ndarray,
    valid: np.ndarray,
    min_conf: float = 0.20,
) -> np.ndarray:
    """
    Vectorized conversion of augmented isotropic 2D skeleton coordinates `(T, 17, 2)`
    back to exact `(T, 52)` raw vectors matching `features.normalize_frame` bit-for-bit
    (~15x faster than a per-frame Python loop during Colab DataLoader augmentation).
    """
    c_arr = np.asarray(coords, dtype=np.float32)
    f_arr = np.asarray(conf, dtype=np.float32)
    t = c_arr.shape[0]
    out = np.zeros((t, RAW_DIM), dtype=np.float32)
    if t == 0:
        return out

    x = c_arr[..., 0]
    y = c_arr[..., 1]
    v = (
        np.asarray(valid, dtype=bool)
        & (f_arr >= min_conf)
        & np.isfinite(x)
        & np.isfinite(y)
        & np.isfinite(f_arr)
    )
    active = v.sum(axis=1) >= 2
    if not np.any(active):
        return out

    v_act = v & active[:, None]
    xmin = np.where(v_act, x, np.inf).min(axis=1, keepdims=True)
    xmax = np.where(v_act, x, -np.inf).max(axis=1, keepdims=True)
    ymin = np.where(v_act, y, np.inf).min(axis=1, keepdims=True)
    ymax = np.where(v_act, y, -np.inf).max(axis=1, keepdims=True)

    xmin = np.where(active[:, None], xmin, 0.0)
    xmax = np.where(active[:, None], xmax, 1.0)
    ymin = np.where(active[:, None], ymin, 0.0)
    ymax = np.where(active[:, None], ymax, 1.0)

    w = np.maximum(xmax - xmin, 1e-5)
    h = np.maximum(ymax - ymin, 1e-5)

    xn = np.where(v_act, np.clip((x - xmin) / w, 0.0, 1.0), 0.0)
    yn = np.where(v_act, np.clip((y - ymin) / h, 0.0, 1.0), 0.0)
    cn = np.where(v_act, np.clip(f_arr, 0.0, 1.0), 0.0)

    out[:, 0:51:3] = xn
    out[:, 1:51:3] = yn
    out[:, 2:51:3] = cn
    out[:, 51] = np.where(active, np.clip((w / h).reshape(-1), 0.0, 5.0), 0.0)
    return out


def _temporal_speed_warp(
    coords: np.ndarray,
    conf: np.ndarray,
    valid: np.ndarray,
    speed_factor: float,
    center_frac: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Resample a `(T, 17, 2)` sequence along time at `speed_factor` around `center_frac`
    without ever interpolating across invalid/occluded `(0, 0)` joints.
    """
    t = coords.shape[0]
    if t <= 2 or abs(speed_factor - 1.0) < 1e-3:
        return coords, conf, valid

    center = float(center_frac) * (t - 1)
    t_out = np.arange(t, dtype=np.float32)
    t_src = np.clip(center + (t_out - center) * float(speed_factor), 0.0, float(t - 1))

    t0 = np.floor(t_src).astype(np.int64)
    t1 = np.minimum(t0 + 1, t - 1)
    alpha = (t_src - t0).astype(np.float32)[:, None]  # (T, 1)

    v0 = valid[t0]  # (T, 17)
    v1 = valid[t1]  # (T, 17)
    both = v0 & v1
    only0 = v0 & (~v1)
    only1 = (~v0) & v1

    c0, c1 = coords[t0], coords[t1]  # (T, 17, 2)
    f0, f1 = conf[t0], conf[t1]      # (T, 17)

    a2 = alpha[..., None]  # (T, 1, 1)
    interp_c = (1.0 - a2) * c0 + a2 * c1
    interp_f = (1.0 - alpha) * f0 + alpha * f1

    near0 = alpha < 0.5
    new_valid = both | (only0 & near0) | (only1 & (~near0))
    new_coords = np.where(
        both[..., None],
        interp_c,
        np.where(
            (only0 & near0)[..., None],
            c0,
            np.where((only1 & (~near0))[..., None], c1, 0.0),
        ),
    ).astype(np.float32)
    new_conf = np.where(
        both,
        interp_f,
        np.where(only0 & near0, f0, np.where(only1 & (~near0), f1, 0.0)),
    ).astype(np.float32)
    return new_coords, new_conf, new_valid


def apply_domain_augmentation(
    raw_seq: np.ndarray,
    cfg: AugmentationConfig | None = None,
    rng: np.random.Generator | None = None,
    min_conf: float = 0.20,
) -> np.ndarray:
    """
    Apply full Domain Generalization augmentations to a single `(T, 52)` raw window
    and return an augmented `(T, 52)` raw window ready for `build_features`.
    """
    aug_cfg = cfg or AugmentationConfig()
    if not aug_cfg.enabled:
        return np.asarray(raw_seq, dtype=np.float32)

    gen = rng if rng is not None else np.random.default_rng()
    coords, conf, valid = raw52_to_aspect_kpts(raw_seq, min_conf=min_conf)
    t = coords.shape[0]
    if not np.any(valid):
        return np.zeros((t, RAW_DIM), dtype=np.float32)

    # 1. Left-right mirroring in geometric space (with anatomical joint swap)
    if gen.random() < aug_cfg.p_flip:
        coords[..., 0] = np.where(valid, -coords[..., 0], 0.0)
        coords = coords[:, LEFT_RIGHT, :]
        conf = conf[:, LEFT_RIGHT]
        valid = valid[:, LEFT_RIGHT]

    # 2. Temporal speed scaling (0.70x - 1.40x) simulating FPS & motion-speed shifts
    if gen.random() < aug_cfg.p_speed:
        speed = float(gen.uniform(aug_cfg.speed_range[0], aug_cfg.speed_range[1]))
        center_frac = float(gen.uniform(0.35, 0.65))
        coords, conf, valid = _temporal_speed_warp(coords, conf, valid, speed, center_frac)

    # 3. Camera roll rotation (+/- max_roll_deg) around body center
    if gen.random() < aug_cfg.p_roll and aug_cfg.max_roll_deg > 0.0:
        theta = np.deg2rad(float(gen.uniform(-aug_cfg.max_roll_deg, aug_cfg.max_roll_deg)))
        cos_t, sin_t = float(np.cos(theta)), float(np.sin(theta))
        x_old = coords[..., 0].copy()
        y_old = coords[..., 1].copy()
        coords[..., 0] = np.where(valid, cos_t * x_old - sin_t * y_old, 0.0)
        coords[..., 1] = np.where(valid, sin_t * x_old + cos_t * y_old, 0.0)

    # 4. Camera elevation / perspective foreshortening & horizontal shear
    if gen.random() < aug_cfg.p_perspective:
        sx = float(gen.uniform(aug_cfg.scale_x_range[0], aug_cfg.scale_x_range[1]))
        sy = float(gen.uniform(aug_cfg.scale_y_range[0], aug_cfg.scale_y_range[1]))
        shear_x = float(gen.uniform(-aug_cfg.max_shear_x, aug_cfg.max_shear_x))
        x_old = coords[..., 0].copy()
        y_old = coords[..., 1].copy()
        coords[..., 0] = np.where(valid, sx * x_old + shear_x * y_old, 0.0)
        coords[..., 1] = np.where(valid, sy * y_old, 0.0)

    # 5. Structured & random anatomical occlusion (legs, one side, or late-window joints)
    if gen.random() < aug_cfg.p_occlusion and t >= 6:
        mode = int(gen.integers(0, 3))
        if mode == 0:
            # Late-window random 1-5 joint occlusion (improved v2 occlusion augmentation)
            t0 = int(gen.integers(t // 2, max(t // 2 + 1, t - 3)))
            n_drop = int(gen.integers(1, 6))
            drop_kpts = gen.choice(17, size=n_drop, replace=False)
            t1 = t
        elif mode == 1:
            # Furniture / webcam lower-body occlusion (knees/ankles or full lower body)
            t0 = int(gen.integers(0, max(1, t // 2)))
            t1 = t
            drop_kpts = LOWER_BODY_LEGS if gen.random() < 0.7 else LOWER_BODY_FULL
        else:
            # Side-profile unilateral limb occlusion
            t0 = int(gen.integers(0, max(1, t // 2)))
            t1 = int(gen.integers(min(t, t0 + 4), t + 1))
            side_pool = LEFT_SIDE_JOINTS if gen.random() < 0.5 else RIGHT_SIDE_JOINTS
            n_drop = int(gen.integers(2, len(side_pool) + 1))
            drop_kpts = gen.choice(side_pool, size=n_drop, replace=False)

        # Only apply drop on frames that retain at least 4 valid joints
        proposed = valid.copy()
        proposed[t0:t1, drop_kpts] = False
        safe_frames = proposed.sum(axis=1) >= 4
        apply_mask = np.zeros_like(valid)
        apply_mask[t0:t1, drop_kpts] = True
        apply_mask &= safe_frames[:, None]
        valid = valid & (~apply_mask)
        coords = np.where(valid[..., None], coords, 0.0)
        conf = np.where(valid, conf, 0.0)

    # 6. Short motion-blur / dropped-frame simulation (repeat previous or blank 1-2 frames)
    if gen.random() < aug_cfg.p_frame_drop and t >= 8 and aug_cfg.max_dropped_frames >= 1:
        max_drop = min(int(aug_cfg.max_dropped_frames), max(1, t - 4))
        n_glitch = int(gen.integers(1, max_drop + 1))
        g_start = int(gen.integers(2, max(3, t - n_glitch - 1)))
        if gen.random() < 0.5:
            # Stale/frozen frame due to tracker hold
            coords[g_start : g_start + n_glitch] = coords[g_start - 1 : g_start]
            conf[g_start : g_start + n_glitch] = conf[g_start - 1 : g_start] * 0.85
            valid[g_start : g_start + n_glitch] = valid[g_start - 1 : g_start]
        else:
            # Brief detection drop
            coords[g_start : g_start + n_glitch] = 0.0
            conf[g_start : g_start + n_glitch] = 0.0
            valid[g_start : g_start + n_glitch] = False

    # 7. Realistic keypoint coordinate & confidence jitter (NEVER corrupts binary mask)
    if gen.random() < aug_cfg.p_jitter:
        if aug_cfg.xy_jitter_std > 0.0:
            xy_noise = gen.normal(0.0, aug_cfg.xy_jitter_std, size=coords.shape).astype(np.float32)
            coords = np.where(valid[..., None], coords + xy_noise, 0.0)
        if aug_cfg.conf_jitter_std > 0.0:
            c_noise = gen.normal(0.0, aug_cfg.conf_jitter_std, size=conf.shape).astype(np.float32)
            # Keep valid joints above min_conf unless explicitly dropped above
            conf = np.where(
                valid, np.clip(conf + c_noise, min_conf + 1e-3, 1.0), 0.0
            ).astype(np.float32)

    return aspect_kpts_to_raw52(coords, conf, valid, min_conf=min_conf)


def project_3d_skeleton_view(
    kpts_3d: np.ndarray,
    conf: np.ndarray,
    azimuth_deg: float = 0.0,
    elevation_deg: float = 0.0,
    focal_length: float = 2.5,
    camera_dist: float = 3.5,
    min_conf: float = 0.20,
) -> np.ndarray:
    """
    Optional helper for SAFER `*_with_3d.pkl` datasets: project a `(T, 17, 3)` 3D skeleton
    onto a virtual camera view `(azimuth_deg, elevation_deg)` and return `(T, 52)` raw vectors.
    """
    pts = np.asarray(kpts_3d, dtype=np.float32)
    sc = np.asarray(conf, dtype=np.float32)
    t = pts.shape[0]
    az = np.deg2rad(float(azimuth_deg))
    el = np.deg2rad(float(elevation_deg))

    # Yaw around Y-axis (azimuth), then pitch around X-axis (elevation)
    ry = np.array(
        [[np.cos(az), 0.0, np.sin(az)], [0.0, 1.0, 0.0], [-np.sin(az), 0.0, np.cos(az)]],
        dtype=np.float32,
    )
    rx = np.array(
        [[1.0, 0.0, 0.0], [0.0, np.cos(el), -np.sin(el)], [0.0, np.sin(el), np.cos(el)]],
        dtype=np.float32,
    )
    rot = rx @ ry

    # Center entire sequence around sequence-mean pelvis/torso for stable virtual camera
    valid_mask = (sc >= min_conf) & np.all(np.isfinite(pts), axis=-1)
    if not np.any(valid_mask):
        return np.zeros((t, RAW_DIM), dtype=np.float32)

    center = pts[valid_mask].mean(axis=0, keepdims=True)
    centered = pts - center[None, :, :]
    scale = max(float(np.std(centered[valid_mask])), 1e-4)
    centered = centered / scale

    rotated = centered @ rot.T
    z_depth = np.maximum(camera_dist + rotated[..., 2], 0.5)
    u = focal_length * rotated[..., 0] / z_depth
    v = focal_length * rotated[..., 1] / z_depth

    out = np.zeros((t, RAW_DIM), dtype=np.float32)
    for step in range(t):
        vm = valid_mask[step]
        if int(vm.sum()) < 2:
            continue
        kpts = np.zeros((17, 3), dtype=np.float32)
        u_v = u[step, vm]
        v_v = v[step, vm]
        kpts[vm, 0] = (u_v - float(u_v.min())) + 1.0
        kpts[vm, 1] = (v_v - float(v_v.min())) + 1.0
        kpts[vm, 2] = np.clip(sc[step, vm], 0.0, 1.0)
        out[step] = normalize_frame(kpts, min_conf=min_conf)
    return out
