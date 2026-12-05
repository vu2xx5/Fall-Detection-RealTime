"""
Exhaustive Missed-Fall (False Negative) Audit & Adversarial Test Suite.

Created by `missed-fall-hunter` to systematically audit `features.py`, `anti_adl.py`,
`config.py`, `model.py`, and `main.py` across all 9 attack-matrix categories, using BOTH
the real trained `fall_bilstm_v2.pt` checkpoint AND `StubBiLSTMClassifier` (`p=0.95`).

Structure:
  - Section A (`test_bug_01_*` .. `test_bug_13_*`):
      Genuine, reproducible CODE/LOGIC missed-fall bugs in `anti_adl.py` / `features.py`.
      Each test asserts the CORRECT detection behavior (no xfail), so failures directly
      reproduce confirmed false-negative bugs for Phase 2 fixes.
  - Section B (`test_ood_*` / `test_tradeoff_*`):
      Explicit separation of BiLSTM model-weight OOD limitations and inherent Anti-ADL
      FP/FN boundary trade-offs (asserts exact observed boundaries so they are never
      confused with actionable code bugs).
  - Section C (`test_regression_*`):
      Verified healthy fall-detection regression guards across the full 9-category matrix
      (left/right symmetry, post-fall rolling/twitching, early entry during warmup,
      mid-fall occlusion & 4-kpt edge crops, multi-person overlapping/bystander scenes,
      8..120 FPS cadence, and 450..800px close-up scales).
"""

from __future__ import annotations

import numpy as np
import pytest

from anti_adl import FallConfirmationEvent, MultiPersonFallTracker, PersonStatus
from config import SystemConfig
from features import (
    build_features,
    extract_frame_sample,
    normalize_frame,
    standardize_features,
)
from model import FallBiLSTMClassifier

from conftest import (
    StubBiLSTMClassifier,
    bbox_from_kpts,
    make_pose,
    run_single_person_sequence,
)


# ==============================================================================
# Shared Synthetic Generators & Helpers (self-contained, deterministic)
# ==============================================================================


def _make_tracker(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    use_stub: bool = False,
    stub_prob: float = 0.95,
) -> MultiPersonFallTracker:
    clf = StubBiLSTMClassifier(classifier, prob_fn=stub_prob) if use_stub else classifier
    return MultiPersonFallTracker(
        classifier=clf,
        pose_cfg=system_config.pose,
        bilstm_cfg=system_config.bilstm,
        anti_adl_cfg=system_config.anti_adl,
    )


def _visible_bbox(kpts: np.ndarray, pad: float = 10.0) -> np.ndarray:
    vis = (kpts[:, 2] >= 0.20) & (kpts[:, 0] > 0) & (kpts[:, 1] > 0)
    if not np.any(vis):
        return np.array([100.0, 100.0, 220.0, 260.0], dtype=np.float32)
    x, y = kpts[vis, 0], kpts[vis, 1]
    return np.array(
        [float(x.min()) - pad, float(y.min()) - pad, float(x.max()) + pad, float(y.max()) + pad],
        dtype=np.float32,
    )


def _run_visible_seq(
    tracker: MultiPersonFallTracker,
    kpts_seq: list[np.ndarray],
    person_id: int = 1,
    fps: float = 30.0,
) -> dict:
    events: list[FallConfirmationEvent] = []
    statuses: list[PersonStatus] = []
    probs: list[float] = []
    for f_idx, kpts in enumerate(kpts_seq, start=1):
        t = f_idx / fps
        ui, ev = tracker.process_detections(
            track_ids=np.array([person_id], dtype=np.int64),
            bboxes_xyxy=_visible_bbox(kpts)[None, :],
            keypoints_batch=kpts[None, :, :],
            now_mono=t,
            now_wall=1700000000.0 + t,
        )
        events.extend(ev)
        if ui:
            statuses.append(ui[0].status)
            probs.append(ui[0].probability)
    return {
        "events": events,
        "statuses": statuses,
        "probs": probs,
        "max_prob": max(probs) if probs else 0.0,
        "end_status": statuses[-1] if statuses else None,
        "track": tracker.tracks.get(person_id),
    }


def _make_articulated_pose(
    ank_l: tuple[float, float],
    ank_r: tuple[float, float],
    knee_l: tuple[float, float],
    knee_r: tuple[float, float],
    hip: tuple[float, float],
    sh: tuple[float, float],
    hd: tuple[float, float],
    el_l: tuple[float, float] | None = None,
    el_r: tuple[float, float] | None = None,
    wr_l: tuple[float, float] | None = None,
    wr_r: tuple[float, float] | None = None,
    conf: float = 0.92,
) -> np.ndarray:
    ank_l_v = np.array(ank_l, dtype=np.float32)
    ank_r_v = np.array(ank_r, dtype=np.float32)
    knee_l_v = np.array(knee_l, dtype=np.float32)
    knee_r_v = np.array(knee_r, dtype=np.float32)
    hip_v = np.array(hip, dtype=np.float32)
    sh_v = np.array(sh, dtype=np.float32)
    hd_v = np.array(hd, dtype=np.float32)

    u = sh_v - hip_v
    un = u / (float(np.linalg.norm(u)) + 1e-6)
    n = np.array([-un[1], un[0]], dtype=np.float32)

    el_l_v = np.array(el_l, dtype=np.float32) if el_l is not None else 0.5 * (sh_v + hip_v) + n * 10.0
    el_r_v = np.array(el_r, dtype=np.float32) if el_r is not None else 0.5 * (sh_v + hip_v) - n * 10.0
    wr_l_v = np.array(wr_l, dtype=np.float32) if wr_l is not None else hip_v + n * 12.0
    wr_r_v = np.array(wr_r, dtype=np.float32) if wr_r is not None else hip_v - n * 12.0

    kpts = np.zeros((17, 3), dtype=np.float32)
    kpts[:, 2] = conf
    pts = {
        0: hd_v + n * 4.0,
        1: hd_v + un * 3.0 + n * 5.0,
        2: hd_v + un * 3.0 + n * 3.0,
        3: hd_v - n * 2.0,
        4: hd_v - n * 3.0,
        5: sh_v + n * 10.0,
        6: sh_v - n * 10.0,
        7: el_l_v,
        8: el_r_v,
        9: wr_l_v,
        10: wr_r_v,
        11: hip_v + n * 8.0,
        12: hip_v - n * 8.0,
        13: knee_l_v,
        14: knee_r_v,
        15: ank_l_v,
        16: ank_r_v,
    }
    for i, pt in pts.items():
        kpts[i, :2] = pt
    return kpts


def _make_3d_eye_level_axial_pose(
    prog: float,
    yaw_deg: float = 15.0,
    toward: bool = False,
    conf: float = 0.92,
) -> np.ndarray:
    """Eye-level (cam_y=1.55m) 3D pinhole projection of an axial fall."""
    sign = -1.0 if toward else 1.0
    pitch = float(np.deg2rad(85.0 * prog))
    yaw = float(np.deg2rad(yaw_deg))
    u = np.array(
        [np.sin(pitch) * np.sin(yaw), np.cos(pitch), sign * np.sin(pitch) * np.cos(yaw)],
        dtype=np.float32,
    )
    r = np.array([np.cos(yaw), 0.0, -np.sin(yaw)], dtype=np.float32)
    fwd = np.cross(u, r)

    ank = np.array([0.0, 0.05, 0.0], dtype=np.float32)
    knee = ank + u * 0.45
    hip = ank + u * 0.90
    sh = ank + u * 1.42
    hd = ank + u * 1.65

    cam = np.array([0.0, 1.55, -2.8], dtype=np.float32)
    fx, fy, cx, cy = 550.0, 550.0, 320.0, 260.0
    arm_out = 0.20 + 0.15 * float(prog)

    pts3d = {
        0: hd - fwd * 0.08,
        1: hd - fwd * 0.07 - r * 0.04 + u * 0.03,
        2: hd - fwd * 0.07 + r * 0.04 + u * 0.03,
        3: hd - r * 0.08,
        4: hd + r * 0.08,
        5: sh - r * 0.20,
        6: sh + r * 0.20,
        7: 0.5 * (sh + hip) - r * (0.22 + arm_out * 0.5),
        8: 0.5 * (sh + hip) + r * (0.22 + arm_out * 0.5),
        9: hip - r * (0.20 + arm_out),
        10: hip + r * (0.20 + arm_out),
        11: hip - r * 0.14,
        12: hip + r * 0.14,
        13: knee - r * 0.12,
        14: knee + r * 0.12,
        15: ank - r * 0.10,
        16: ank + r * 0.10,
    }
    kpts = np.zeros((17, 3), dtype=np.float32)
    for idx, p3 in pts3d.items():
        rel = p3 - cam
        z = max(float(rel[2]), 0.35)
        kpts[idx] = [cx + fx * float(rel[0]) / z, cy - fy * float(rel[1]) / z, conf]
    return kpts


def _make_3d_elevated_cctv_axial_pose(
    prog: float,
    cam_y: float = 2.6,
    cam_z: float = -3.0,
    yaw_deg: float = 20.0,
    toward: bool = False,
    conf: float = 0.92,
) -> np.ndarray:
    """
    Realistic elevated wall/ceiling-mounted CCTV pinhole projection (cam_y=2.2..3.0m)
    looking downward at a person falling axially away from or toward the camera.
    """
    sign = -1.0 if toward else 1.0
    pitch = float(np.deg2rad(86.0 * prog))
    yaw = float(np.deg2rad(yaw_deg))
    u = np.array(
        [np.sin(pitch) * np.sin(yaw), np.cos(pitch), sign * np.sin(pitch) * np.cos(yaw)],
        dtype=np.float32,
    )
    r = np.array([np.cos(yaw), 0.0, -np.sin(yaw)], dtype=np.float32)
    fwd = np.cross(u, r)

    ank = np.array([0.0, 0.05, 0.0], dtype=np.float32)
    knee = ank + u * 0.45
    hip = ank + u * 0.90
    sh = ank + u * 1.42
    hd = ank + u * 1.65

    cam = np.array([0.0, cam_y, cam_z], dtype=np.float32)
    target = np.array([0.0, 0.7, 0.0], dtype=np.float32)
    z_axis = target - cam
    z_axis /= float(np.linalg.norm(z_axis))
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    x_axis = np.cross(world_up, z_axis)
    x_axis /= float(np.linalg.norm(x_axis))
    y_down = np.cross(x_axis, z_axis)
    y_down /= float(np.linalg.norm(y_down))

    fx, fy, cx, cy = 550.0, 550.0, 320.0, 240.0
    arm_out = 0.18 + 0.12 * float(prog)
    pts3d = {
        0: hd - fwd * 0.08,
        1: hd - fwd * 0.07 - r * 0.04 + u * 0.03,
        2: hd - fwd * 0.07 + r * 0.04 + u * 0.03,
        3: hd - r * 0.08,
        4: hd + r * 0.08,
        5: sh - r * 0.20,
        6: sh + r * 0.20,
        7: 0.5 * (sh + hip) - r * (0.22 + arm_out * 0.5),
        8: 0.5 * (sh + hip) + r * (0.22 + arm_out * 0.5),
        9: hip - r * (0.20 + arm_out),
        10: hip + r * (0.20 + arm_out),
        11: hip - r * 0.14,
        12: hip + r * 0.14,
        13: knee - r * 0.12,
        14: knee + r * 0.12,
        15: ank - r * 0.10,
        16: ank + r * 0.10,
    }
    kpts = np.zeros((17, 3), dtype=np.float32)
    for idx, p3 in pts3d.items():
        rel = p3 - cam
        xc = float(np.dot(rel, x_axis))
        yc = float(np.dot(rel, y_down))
        zc = max(float(np.dot(rel, z_axis)), 0.35)
        kpts[idx] = [cx + fx * xc / zc, cy + fy * yc / zc, conf]
    return kpts


def _make_topdown_pose(prog: float, dir_angle_deg: float = 90.0) -> np.ndarray:
    """Overhead CCTV projection: compact standing body stretching radially."""
    ang = np.deg2rad(dir_angle_deg)
    l_leg = 18.0 + 55.0 * prog
    l_tor = 22.0 + 48.0 * prog
    l_hd = 10.0 + 18.0 * prog
    u0 = np.array([0.0, -1.0], dtype=np.float32)
    u1 = np.array([np.sin(ang), -np.cos(ang)], dtype=np.float32)
    u = (1.0 - prog) * u0 + prog * u1
    norm = float(np.linalg.norm(u))
    u = u / norm if norm >= 0.05 else u1
    n = np.array([-u[1], u[0]], dtype=np.float32)

    ank = np.array([320.0, 300.0], dtype=np.float32)
    hip = ank + u * l_leg
    knee = 0.5 * (ank + hip)
    sh = hip + u * l_tor
    hd = sh + u * l_hd
    return _make_articulated_pose(
        tuple(ank + n * 6.0),
        tuple(ank - n * 6.0),
        tuple(knee + n * 7.0),
        tuple(knee - n * 7.0),
        tuple(hip),
        tuple(sh),
        tuple(hd),
        el_l=tuple(0.5 * (sh + hip) + n * 18.0),
        el_r=tuple(0.5 * (sh + hip) - n * 18.0),
        wr_l=tuple(hip + n * 22.0),
        wr_r=tuple(hip - n * 22.0),
    )


def _make_webcam_upper_body(
    cx: float = 320.0,
    hip_y: float = 440.0,
    torso_h: float = 150.0,
    shoulder_half_w: float = 65.0,
    hip_half_w: float = 48.0,
    torso_tilt_deg: float = 0.0,
    include_hips: bool = True,
    conf: float = 0.90,
) -> np.ndarray:
    kpts = np.zeros((17, 3), dtype=np.float32)
    th = float(np.deg2rad(torso_tilt_deg))
    u = np.array([np.sin(th), -np.cos(th)], dtype=np.float32)
    n = np.array([np.cos(th), np.sin(th)], dtype=np.float32)

    hip_mid = np.array([cx, hip_y], dtype=np.float32)
    sh_mid = hip_mid + u * float(torso_h)
    head_mid = sh_mid + u * (0.42 * float(torso_h))

    sh_l = sh_mid - n * shoulder_half_w
    sh_r = sh_mid + n * shoulder_half_w
    hp_l = hip_mid - n * hip_half_w
    hp_r = hip_mid + n * hip_half_w

    arm_upper = 0.55 * float(torso_h)
    arm_fore = 0.50 * float(torso_h)
    elb_l = sh_l - n * 15.0 + np.array([0.0, arm_upper * 0.75], dtype=np.float32)
    elb_r = sh_r + n * 15.0 + np.array([0.0, arm_upper * 0.75], dtype=np.float32)
    wri_l = elb_l + n * 10.0 + np.array([0.0, arm_fore * 0.35], dtype=np.float32)
    wri_r = elb_r - n * 10.0 + np.array([0.0, arm_fore * 0.35], dtype=np.float32)

    pts = {
        0: head_mid,
        1: head_mid + np.array([-9.0, -8.0], dtype=np.float32),
        2: head_mid + np.array([9.0, -8.0], dtype=np.float32),
        3: head_mid + np.array([-18.0, -4.0], dtype=np.float32),
        4: head_mid + np.array([18.0, -4.0], dtype=np.float32),
        5: sh_l,
        6: sh_r,
        7: elb_l,
        8: elb_r,
        9: wri_l,
        10: wri_r,
    }
    if include_hips:
        pts[11] = hp_l
        pts[12] = hp_r

    for idx, pt in pts.items():
        kpts[idx, :2] = pt
        kpts[idx, 2] = conf
    return kpts


# ==============================================================================
# SECTION A: CONFIRMED CODE / LOGIC MISSED-FALL BUGS (MUST BE FIXED)
# ==============================================================================


@pytest.mark.parametrize(
    "cam_y,yaw_deg",
    [
        (2.2, 20.0),
        (2.6, 20.0),
        (2.6, 35.0),
        (3.0, 35.0),
    ],
    ids=["cctv2.2m_yaw20", "cctv2.6m_yaw20", "cctv2.6m_yaw35", "cctv3.0m_yaw35"],
)
@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_bug_01a_elevated_cctv_axial_fall_away_rejected_by_horizontal_gate(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    cam_y: float,
    yaw_deg: float,
    use_stub: bool,
) -> None:
    """
    [CRITICAL BUG - anti_adl.py:254-292]
    Wall/ceiling-mounted CCTV (cam_y=2.2..3.0m) observing a person falling flat (86 deg)
    away from camera at diagonal yaw=20..35 deg. Real BiLSTM fires p=0.92..1.00, yet
    perspective foreshortening gives torso_dy=0.26..0.27 (> 0.25), torso_angle=0.48..0.78
    (< 0.82), and h_px/ref_h=0.45..0.58 (> 0.45) so both Rule 1 and Rule 3 reject it.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = [
        _make_3d_elevated_cctv_axial_pose(
            float(np.clip((f / 2.0 - 22.0) / 7.0, 0.0, 1.0) ** 1.3),
            cam_y=cam_y,
            yaw_deg=yaw_deg,
            toward=False,
        )
        for f in range(1, 165)
    ]
    res = run_single_person_sequence(tr, seq, person_id=101)
    s_end = extract_frame_sample(seq[-1])
    ref_h = res["track"].ref_standing_h_px if res["track"] else None
    assert len(res["events"]) == 1, (
        f"MISSED elevated CCTV axial fall (cam_y={cam_y}m, yaw={yaw_deg}deg, stub={use_stub}): "
        f"max_prob={res['max_prob']:.3f}, end(asp={s_end.aspect:.2f}, ta={s_end.torso_angle:.2f}, "
        f"tdy={s_end.torso_dy:.3f}, leg_a={s_end.leg_angle:.2f}, h/ref={s_end.h_px / (ref_h or 1):.2f})"
    )


def test_bug_01b_elevated_cctv_pure_axial_away_yaw0_vetoed_by_clearly_standing_legs(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
) -> None:
    """
    [CRITICAL BUG - anti_adl.py:199-211]
    Pure axial fall directly away from an elevated CCTV camera (cam_y=2.2m, yaw=0 deg):
    the person lies flat on the floor (h_px/ref_h=0.46, aspect=1.08), yet perspective
    projects ankles below hips vertically (leg_angle=0.0 < 0.35, leg_dy_scale_ratio=0.58 >= 0.55).
    `clearly_standing_legs` falsely overrides `is_strongly_foreshortened` and vetoes the fall.
    """
    tr = _make_tracker(classifier, system_config, use_stub=True, stub_prob=0.95)
    seq = [
        _make_3d_elevated_cctv_axial_pose(
            float(np.clip((f / 2.0 - 22.0) / 7.0, 0.0, 1.0) ** 1.3),
            cam_y=2.2,
            yaw_deg=0.0,
            toward=False,
        )
        for f in range(1, 165)
    ]
    res = run_single_person_sequence(tr, seq, person_id=102)
    s_end = extract_frame_sample(seq[-1])
    assert len(res["events"]) == 1, (
        f"MISSED elevated CCTV yaw=0 axial fall vetoed by clearly_standing_legs! "
        f"end(asp={s_end.aspect:.2f}, leg_a={s_end.leg_angle:.2f}, "
        f"leg_sc={s_end.leg_dy_scale_ratio:.2f}, tdy={s_end.torso_dy:.2f})"
    )


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_bug_02_blur_recovery_poisoned_by_first_noisy_reappearance_frame(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    use_stub: bool,
) -> None:
    """
    [CRITICAL BUG - anti_adl.py:685, 831-851]
    Person falls to 65 deg (real BiLSTM fires), vanishes into 1.5s motion blur, and
    reappears flat on the floor under new ByteTrack ID #42. If frame 1 of ID #42 is still
    low-confidence/blurred (`conf=0.12`, `is_noisy_or_occluded=True`), Path B rejects it at
    line 685 and `process_detections` permanently creates a brand-new empty `self.tracks[42]`.
    On frame 2+ (crisp `conf=0.92` on floor), relinking is NEVER retried -> missed fall.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    fps = 30.0
    f = 0
    events: list[FallConfirmationEvent] = []

    for _ in range(44):
        f += 1
        k = make_pose(tilt_deg=0.0)
        tr.process_detections(
            np.array([1], np.int64), bbox_from_kpts(k)[None], k[None], f / fps, 1700000000.0 + f / fps
        )
    for j in range(1, 13):
        f += 1
        k = make_pose(tilt_deg=65.0 * (j / 12.0))
        _, ev = tr.process_detections(
            np.array([1], np.int64), bbox_from_kpts(k)[None], k[None], f / fps, 1700000000.0 + f / fps
        )
        events.extend(ev)
    for _ in range(45):  # 1.5s motion-blur dropout
        f += 1
        tr.process_detections(
            np.empty((0,), np.int64),
            np.empty((0, 4), np.float32),
            np.empty((0, 17, 3), np.float32),
            f / fps,
            1700000000.0 + f / fps,
        )
    # Frame 1 of reappeared ID #42: still blurry/occluded (conf=0.12)
    f += 1
    k_blur = make_pose(tilt_deg=85.0, conf=0.12)
    _, ev = tr.process_detections(
        np.array([42], np.int64), bbox_from_kpts(k_blur)[None], k_blur[None], f / fps, 1700000000.0 + f / fps
    )
    events.extend(ev)
    # Frames 2..51 of ID #42: crisp keypoints flat on floor
    for _ in range(50):
        f += 1
        k = make_pose(tilt_deg=85.0, conf=0.92)
        _, ev = tr.process_detections(
            np.array([42], np.int64), bbox_from_kpts(k)[None], k[None], f / fps, 1700000000.0 + f / fps
        )
        events.extend(ev)

    assert len(events) == 1, (
        f"MISSED blur-recovery fall after 1 noisy reappearance frame (stub={use_stub})! "
        f"active_tracks={list(tr.tracks.keys())}, p42_canonical={tr.tracks[42].person_id}"
    )
    assert events[0].person_id == 1


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_bug_03_blur_recovery_disabled_when_legs_occluded_no_ref_standing_h(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    use_stub: bool,
) -> None:
    """
    [CRITICAL BUG - anti_adl.py:147-153, 688]
    When legs are occluded/cropped behind furniture (`leg_ok=False`), `_update_standing_reference`
    never sets `ref_standing_h_px` (`None`). Line 688 (`or cand_tr.ref_standing_h_px is None`)
    unconditionally disables Path B blur-recovery even when BiLSTM has already detected active
    fall onset (`p=0.70`, `consecutive_pos_windows >= 1`) prior to the 1.5s blur gap.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    fps = 30.0
    f = 0
    events: list[FallConfirmationEvent] = []

    for _ in range(44):
        f += 1
        k = make_pose(tilt_deg=0.0, body_height=240.0, ankle_y=480.0)
        k[13:17] = 0.0
        tr.process_detections(
            np.array([1], np.int64), _visible_bbox(k)[None], k[None], f / fps, 1700000000.0 + f / fps
        )
    assert tr.tracks[1].ref_standing_h_px is None

    # Advance fall until BiLSTM fires >= 1 positive window (before full confirmation)
    for j in range(1, 60):
        f += 1
        p = float(np.clip((j / 2.0) / 7.0, 0.0, 1.0) ** 1.3)
        k = make_pose(tilt_deg=85.0 * p, body_height=240.0, ankle_y=480.0)
        k[13:17] = 0.0
        _, ev = tr.process_detections(
            np.array([1], np.int64), _visible_bbox(k)[None], k[None], f / fps, 1700000000.0 + f / fps
        )
        events.extend(ev)
        if tr.tracks[1].consecutive_pos_windows >= 1 and len(events) == 0:
            break

    assert tr.tracks[1].consecutive_pos_windows >= 1 and len(events) == 0

    for _ in range(45):  # 1.5s blur gap
        f += 1
        tr.process_detections(
            np.empty((0,), np.int64),
            np.empty((0, 4), np.float32),
            np.empty((0, 17, 3), np.float32),
            f / fps,
            1700000000.0 + f / fps,
        )
    for _ in range(50):
        f += 1
        k = make_pose(tilt_deg=85.0, body_height=240.0, ankle_y=480.0)
        k[13:17] = 0.0
        _, ev = tr.process_detections(
            np.array([42], np.int64), _visible_bbox(k)[None], k[None], f / fps, 1700000000.0 + f / fps
        )
        events.extend(ev)

    assert len(events) == 1, (
        f"MISSED legs-occluded blur-recovery fall due to ref_standing_h_px=None "
        f"(stub={use_stub}): p42_canonical={tr.tracks[42].person_id}"
    )
    assert events[0].person_id == 1


@pytest.mark.parametrize("gap_sec", [0.85, 1.2, 1.8], ids=["gap_0.85s", "gap_1.2s", "gap_1.8s"])
@pytest.mark.parametrize("gap_mode", ["same_id_missing", "same_id_occluded_blur"])
def test_bug_04a_same_id_blur_gap_during_fall_confirmed_when_bilstm_fires_stub(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    gap_sec: float,
    gap_mode: str,
) -> None:
    """
    [CRITICAL BUG - features.py:504-509, anti_adl.py:831-885]
    Person stands upright and falls during a 0.85-1.8s motion-blur/occlusion gap while
    ByteTrack retains the SAME ID #1 (`track_buffer=45` = 1.5s, or occluded frames with
    `conf < 0.20`). Previously `self.tracks.get(1)` bypassed Path B and `dt > max_gap_seconds`
    zeroed velocity -> `ADL_SUPPRESSED`. Under `StubBiLSTMClassifier(0.95)`, all 6 same-ID
    gap modes must confirm cleanly. (See `test_bug_04b_*` for end-to-end real BiLSTM with
    brief 4-frame onset, and `test_ood_zero_onset_step_function_blackout_real_bilstm` for
    the frozen BiLSTM 0-onset step-function OOD limit.)
    """
    tr = _make_tracker(classifier, system_config, use_stub=True, stub_prob=0.95)
    fps = 30.0
    f = 0
    events: list[FallConfirmationEvent] = []

    for _ in range(44):
        f += 1
        k = make_pose(tilt_deg=0.0)
        tr.process_detections(
            np.array([1], np.int64), bbox_from_kpts(k)[None], k[None], f / fps, 1700000000.0 + f / fps
        )
    for _ in range(int(round(gap_sec * fps))):
        f += 1
        if gap_mode == "same_id_occluded_blur":
            k = make_pose(tilt_deg=70.0, conf=0.10)
            tr.process_detections(
                np.array([1], np.int64), bbox_from_kpts(k)[None], k[None], f / fps, 1700000000.0 + f / fps
            )
        else:
            tr.process_detections(
                np.empty((0,), np.int64),
                np.empty((0, 4), np.float32),
                np.empty((0, 17, 3), np.float32),
                f / fps,
                1700000000.0 + f / fps,
            )
    for _ in range(90):
        f += 1
        k = make_pose(tilt_deg=85.0)
        _, ev = tr.process_detections(
            np.array([1], np.int64), bbox_from_kpts(k)[None], k[None], f / fps, 1700000000.0 + f / fps
        )
        events.extend(ev)

    assert len(events) == 1, (
        f"MISSED fall across {gap_sec}s {gap_mode} gap with preserved ID #1 (stub=True): "
        f"end_status={tr.tracks[1].status.value}, note={tr.tracks[1].detail_note!r}"
    )


@pytest.mark.parametrize("gap_sec", [0.85, 1.2, 1.8], ids=["gap_0.85s", "gap_1.2s", "gap_1.8s"])
@pytest.mark.parametrize("gap_mode", ["same_id_missing", "same_id_occluded_blur"])
def test_bug_04b_same_id_blur_gap_brief_onset_confirmed_real_bilstm(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    gap_sec: float,
    gap_mode: str,
) -> None:
    """
    [CRITICAL BUG - features.py:504-509, anti_adl.py:831-885]
    End-to-end REAL `fall_bilstm_v2.pt` verification of same-ID motion-blur/occlusion gaps
    (0.85-1.8s) with only a brief 4-frame (~0.13s, 2 strided ticks) pre-gap fall onset
    (pre-gap BiLSTM prob < 0.05, `consecutive_pos_windows == 0`, NOT yet verifying).
    All 6 cases must confirm cleanly when reappearing flat on the floor under ID #1.
    """
    tr = _make_tracker(classifier, system_config, use_stub=False)
    fps = 30.0
    f = 0
    events: list[FallConfirmationEvent] = []

    for _ in range(44):
        f += 1
        k = make_pose(tilt_deg=0.0)
        tr.process_detections(
            np.array([1], np.int64), bbox_from_kpts(k)[None], k[None], f / fps, 1700000000.0 + f / fps
        )
    # Brief 4-frame (0.13s) trip onset before blur; real BiLSTM has not fired yet
    for j in range(1, 5):
        f += 1
        k = make_pose(tilt_deg=50.0 * (j / 4.0))
        _, ev = tr.process_detections(
            np.array([1], np.int64), bbox_from_kpts(k)[None], k[None], f / fps, 1700000000.0 + f / fps
        )
        events.extend(ev)

    assert tr.tracks[1].consecutive_pos_windows == 0 and not tr.tracks[1].verifying_post_impact

    for _ in range(int(round(gap_sec * fps))):
        f += 1
        if gap_mode == "same_id_occluded_blur":
            k = make_pose(tilt_deg=70.0, conf=0.10)
            tr.process_detections(
                np.array([1], np.int64), bbox_from_kpts(k)[None], k[None], f / fps, 1700000000.0 + f / fps
            )
        else:
            tr.process_detections(
                np.empty((0,), np.int64),
                np.empty((0, 4), np.float32),
                np.empty((0, 17, 3), np.float32),
                f / fps,
                1700000000.0 + f / fps,
            )
    for _ in range(90):
        f += 1
        k = make_pose(tilt_deg=85.0)
        _, ev = tr.process_detections(
            np.array([1], np.int64), bbox_from_kpts(k)[None], k[None], f / fps, 1700000000.0 + f / fps
        )
        events.extend(ev)

    assert len(events) == 1, (
        f"MISSED real-BiLSTM fall across {gap_sec}s {gap_mode} gap after 4-frame onset: "
        f"end_status={tr.tracks[1].status.value}, note={tr.tracks[1].detail_note!r}"
    )


@pytest.mark.parametrize("wait_sec", [2.2, 3.0], ids=["bent_2.2s", "bent_3.0s"])
@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_bug_05_bent_over_over_2s_then_collapse_blocked_by_had_non_horizontal_prior(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    wait_sec: float,
    use_stub: bool,
) -> None:
    """
    [HIGH BUG - features.py:456-467, anti_adl.py:335-336]
    Person bends over at the waist (`waist_bend_deg=72 deg`, standing on upright legs, e.g.
    tying shoes / picking up laundry) for >2.0s, then loses balance and collapses flat onto
    the floor. Real BiLSTM fires p=1.00, but `had_non_horizontal_prior` only checks
    `torso_angle < 0.95` and ignores upright legs -> `had_non_horizontal_prior=False` -> missed fall.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq: list[np.ndarray] = []
    for f in range(1, 260):
        t = f / 30.0
        if t < 1.0:
            seq.append(make_pose(waist_bend_deg=0.0))
        elif t < 1.6:
            p = (t - 1.0) / 0.6
            seq.append(make_pose(waist_bend_deg=72.0 * p, knee_bend=0.2 * p))
        elif t < 1.6 + wait_sec:
            seq.append(make_pose(waist_bend_deg=72.0, knee_bend=0.2))
        else:
            p = float(np.clip((t - (1.6 + wait_sec)) / 0.45, 0.0, 1.0) ** 1.3)
            seq.append(
                make_pose(
                    tilt_deg=85.0 * p,
                    waist_bend_deg=72.0 * (1.0 - p),
                    knee_bend=0.2 * (1.0 - p),
                )
            )
    res = run_single_person_sequence(tr, seq, person_id=105)
    assert len(res["events"]) == 1, (
        f"MISSED collapse after bending over {wait_sec}s (stub={use_stub}): "
        f"max_prob={res['max_prob']:.3f}, end_status={res['statuses'][-1].value}"
    )


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_bug_06_two_stage_stumble_then_collapse_expires_verifying_and_wipes_impulse(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    use_stub: bool,
) -> None:
    """
    [HIGH BUG - anti_adl.py:436-448]
    Realistic two-stage fall: person stumbles rapidly forward (legs upright, grabbing table
    at 25 deg tilt + 55 deg waist bend), holds grip for 0.65s, then loses grip and collapses
    flat onto floor over 0.70s. BiLSTM enters `verifying_post_impact` during the stumble;
    `post_impact_window_steps=6` expires WHILE `is_horizontal=True` and `p=0.774`, wiping
    `last_impulse_time = -1e9`. Subsequent flat-on-floor frames hit real BiLSTM `p=0.992`
    but are permanently rejected as `ADL_SUPPRESSED ("Slow transition")`.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq: list[np.ndarray] = []
    for f in range(1, 220):
        t = f / 30.0
        if t < 1.5:
            k = make_pose(tilt_deg=0.0)
        elif t < 1.85:
            p = (t - 1.5) / 0.35
            k = make_pose(tilt_deg=25.0 * p, waist_bend_deg=55.0 * p, knee_bend=0.15 * p)
        elif t < 2.50:
            k = make_pose(tilt_deg=25.0, waist_bend_deg=55.0, knee_bend=0.15)
        else:
            p = float(np.clip((t - 2.50) / 0.70, 0.0, 1.0))
            k = make_pose(
                tilt_deg=25.0 + 60.0 * p,
                waist_bend_deg=55.0 * (1.0 - p),
                knee_bend=0.15 * (1.0 - p),
            )
        seq.append(k)
    res = run_single_person_sequence(tr, seq, person_id=106)
    assert len(res["events"]) == 1, (
        f"MISSED two-stage stumble->collapse fall (stub={use_stub}): "
        f"max_prob={res['max_prob']:.3f}, end_status={res['statuses'][-1].value}, "
        f"note={res['track'].detail_note!r}"
    )


@pytest.mark.parametrize(
    "gap_frames,use_stub",
    [
        (0, True),   # gap=0f: false self-anti-hijack (`new_is_upright=True` & `scale_ratio=0.68 < 0.75`)
        (1, False),  # gap=1f: Path A (`scale_ratio=0.58<0.60`, `asp=0.96<1.0`) & Path B (`dt=0.067<0.20`) dead zone
        (1, True),
    ],
    ids=["gap0f_self_antihijack_stub", "gap1f_deadzone_real_bilstm", "gap1f_deadzone_stub"],
)
def test_bug_07_mid_axial_fall_short_id_switch_blocked_by_antihijack_and_deadzone(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    gap_frames: int,
    use_stub: bool,
) -> None:
    """
    [HIGH BUG - anti_adl.py:296-304, 603-619, 683]
    A 3D axial fall away from camera (`yaw=15 deg`) experiences a ByteTrack ID switch mid-fall
    with 0 or 1 dropped frame:
      - At `gap=0f` (`dt=0.033s`, `cdist=0.06`, `mdist=0.07`): `_is_upright_posture` mislabels
        the foreshortened mid-fall pose (`aspect=0.79 < 0.80`, `torso_angle < 0.55`) as upright,
        triggering the bystander anti-hijack guard (`line 607-612`) on the falling person!
      - At `gap=1f` (`dt=0.067s`, `cdist=0.13`, `mdist=0.16`): `scale_ratio=0.58 < 0.60` with
        `new_aspect=0.96 < 1.0` fails Path A (`line 617`), while `dt < 0.20` fails Path B (`line 683`).
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    fps = 30.0
    events: list[FallConfirmationEvent] = []
    for f in range(1, 165):
        t = f / fps
        if 52 <= f < 52 + gap_frames:
            tr.process_detections(
                np.empty((0,), np.int64),
                np.empty((0, 4), np.float32),
                np.empty((0, 17, 3), np.float32),
                t,
                1700000000.0 + t,
            )
            continue
        p = float(np.clip((f / 2.0 - 22.0) / 5.0, 0.0, 1.0) ** 1.3)
        k = _make_3d_eye_level_axial_pose(p, yaw_deg=15.0, toward=False)
        raw_id = 1 if f < 52 else 42
        _, ev = tr.process_detections(
            np.array([raw_id], np.int64), bbox_from_kpts(k)[None], k[None], t, 1700000000.0 + t
        )
        events.extend(ev)

    assert len(events) == 1, (
        f"MISSED 3D axial fall under short ID switch (gap={gap_frames}f, stub={use_stub}): "
        f"p42_canonical={tr.tracks[42].person_id if 42 in tr.tracks else None}"
    )
    assert events[0].person_id == 1


def test_bug_08_topdown_inverted_fall_id_switch_blocked_by_new_aspect_guard(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
) -> None:
    """
    [HIGH BUG - anti_adl.py:595-598]
    During a top-down radial downward inverted fall (`dir=180 deg`, head below hips,
    `torso_angle=3.14 rad`, `torso_dy=-0.40`, `aspect=0.25..0.41`), a ByteTrack ID switch
    while `verifying_post_impact=True` is unconditionally blocked by `new_aspect < 0.65`
    (line 596), which treats the inverted fallen person as an upright bystander.
    """
    tr = _make_tracker(classifier, system_config, use_stub=True, stub_prob=0.95)
    events: list[FallConfirmationEvent] = []
    for f in range(1, 165):
        t = f / 30.0
        p = float(np.clip((f / 2.0 - 22.0) / 7.0, 0.0, 1.0) ** 1.3)
        k = _make_topdown_pose(p, dir_angle_deg=180.0)
        if f == 58:
            assert tr.tracks[1].verifying_post_impact is True
            assert len(events) == 0
        raw_id = 1 if f < 58 else 42
        _, ev = tr.process_detections(
            np.array([raw_id], np.int64), _visible_bbox(k)[None], k[None], t, 1700000000.0 + t
        )
        events.extend(ev)

    assert len(events) == 1, (
        f"MISSED top-down inverted fall on ID switch during VERIFYING! "
        f"p42_canonical={tr.tracks[42].person_id if 42 in tr.tracks else None}"
    )
    assert events[0].person_id == 1


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_bug_09a_blur_recovery_verifying_spatial_paradox_rejects_elevated_drop(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    use_stub: bool,
) -> None:
    """
    [HIGH BUG - anti_adl.py:742-746]
    Path B spatial paradox: if `cand_tr.verifying_post_impact` is already True mid-fall
    (stronger evidence than `consecutive_pos_windows == 1`), line 742-746 shrinks allowed
    displacement from `dy_down <= 1.25*H, dx_abs <= 0.85*H` down to `|dy_down| <= 0.35*H,
    dx_abs <= 0.45*H`. A person triggering VERIFYING while tumbling off a bed/step who
    blurs for 1.2s and lands `dy=80px, dx=50px` below is rejected strictly because they had
    STRONGER pre-blur fall evidence.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    fps = 30.0
    f = 0
    events: list[FallConfirmationEvent] = []

    for _ in range(44):
        f += 1
        k = make_pose(tilt_deg=0.0, body_height=200.0, cx=260.0, ankle_y=340.0)
        tr.process_detections(
            np.array([1], np.int64), bbox_from_kpts(k)[None], k[None], f / fps, 1700000000.0 + f / fps
        )
    # Rapid mid-descent onset until verifying_post_impact turns True (still non-confirmed)
    for j in range(1, 22):
        f += 1
        p = min(1.0, j / 12.0)
        k = make_pose(
            tilt_deg=55.0 * p,
            waist_bend_deg=25.0 * p,
            knee_bend=0.15 * p,
            body_height=200.0,
            cx=260.0 + 20.0 * p,
            ankle_y=340.0,
        )
        _, ev = tr.process_detections(
            np.array([1], np.int64), bbox_from_kpts(k)[None], k[None], f / fps, 1700000000.0 + f / fps
        )
        events.extend(ev)
        if tr.tracks[1].verifying_post_impact:
            break

    assert tr.tracks[1].verifying_post_impact and len(events) == 0

    for _ in range(36):  # 1.2s blur while dropping onto floor below
        f += 1
        tr.process_detections(
            np.empty((0,), np.int64),
            np.empty((0, 4), np.float32),
            np.empty((0, 17, 3), np.float32),
            f / fps,
            1700000000.0 + f / fps,
        )
    for _ in range(50):
        f += 1
        k = make_pose(tilt_deg=85.0, body_height=200.0, cx=330.0, ankle_y=420.0)
        _, ev = tr.process_detections(
            np.array([42], np.int64), bbox_from_kpts(k)[None], k[None], f / fps, 1700000000.0 + f / fps
        )
        events.extend(ev)

    assert len(events) == 1, (
        f"MISSED Path B blur-recovery fall due to verifying_post_impact tight spatial paradox "
        f"(stub={use_stub}): p42_canonical={tr.tracks[42].person_id}"
    )
    assert events[0].person_id == 1


def test_bug_09b_blur_recovery_fails_to_reset_post_impact_steps_elapsed(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
) -> None:
    """
    [HIGH BUG - anti_adl.py:779-783]
    When a track enters a 1.2s blur gap with `verifying_post_impact=True` and
    `post_impact_steps_elapsed == 5` (0 hits so far), Path B relinks Track #1 -> #42
    (`person_id == 1`), but line 779 (`if not inherited.verifying_post_impact:`) does NOT
    reset `post_impact_steps_elapsed`. On frame 1 after reappearing flat on the floor,
    `post_impact_steps_elapsed` hits `6 >= 6`, cancels verification, wipes `last_impulse_time`,
    and permanently misses the fall on the real BiLSTM.
    """
    tr = _make_tracker(classifier, system_config, use_stub=False)
    fps = 30.0
    f = 0
    events: list[FallConfirmationEvent] = []

    for _ in range(44):
        f += 1
        k = make_pose(tilt_deg=0.0)
        tr.process_detections(
            np.array([1], np.int64), bbox_from_kpts(k)[None], k[None], f / fps, 1700000000.0 + f / fps
        )
    for j in range(1, 11):
        f += 1
        p = j / 10.0
        k = make_pose(tilt_deg=25.0 * p, waist_bend_deg=55.0 * p, knee_bend=0.15 * p)
        _, ev = tr.process_detections(
            np.array([1], np.int64), bbox_from_kpts(k)[None], k[None], f / fps, 1700000000.0 + f / fps
        )
        events.extend(ev)
    for _ in range(40):
        t1 = tr.tracks[1]
        if t1.verifying_post_impact and t1.post_impact_steps_elapsed == 5:
            break
        f += 1
        k = make_pose(tilt_deg=25.0, waist_bend_deg=55.0, knee_bend=0.15)
        _, ev = tr.process_detections(
            np.array([1], np.int64), bbox_from_kpts(k)[None], k[None], f / fps, 1700000000.0 + f / fps
        )
        events.extend(ev)

    assert tr.tracks[1].verifying_post_impact and tr.tracks[1].post_impact_steps_elapsed == 5
    assert len(events) == 0

    for _ in range(36):  # 1.2s blur gap
        f += 1
        tr.process_detections(
            np.empty((0,), np.int64),
            np.empty((0, 4), np.float32),
            np.empty((0, 17, 3), np.float32),
            f / fps,
            1700000000.0 + f / fps,
        )
    for _ in range(50):
        f += 1
        k = make_pose(tilt_deg=85.0)
        _, ev = tr.process_detections(
            np.array([42], np.int64), bbox_from_kpts(k)[None], k[None], f / fps, 1700000000.0 + f / fps
        )
        events.extend(ev)

    assert tr.tracks[42].person_id == 1, "Expected Path B relink to preserve canonical ID #1"
    assert len(events) == 1, (
        f"MISSED fall even though Path B relinked (#1->#42), because post_impact_steps_elapsed=5 "
        f"was never reset! end_status={tr.tracks[42].status.value}"
    )


@pytest.mark.parametrize(
    "rec_mode",
    [
        "wide_seated_legs_vis",
        "front_walker_arms_wide",
        "chest_up_recovery",
        "hunched_elderly_35deg",
    ],
)
@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_bug_10_recovery_permanently_stuck_in_fall_confirmed_misses_second_fall(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    rec_mode: str,
    use_stub: bool,
) -> None:
    """
    [HIGH BUG - anti_adl.py:296-314]
    `_is_upright_posture` requires `aspect < 0.80` whenever `leg_ok=True` or `not torso_ok`,
    and requires `torso_angle < 0.55` (31.5 deg). After confirming Fall #1, recovering for
    6.5s (> `min_alert_display_seconds=4.0s`) into any of four normal upright postures:
      - seated upright with arms on armrests (`aspect=0.93`, `leg_ok=True`)
      - standing upright holding walker/arms wide (`aspect=0.87`, `leg_ok=True`)
      - chest-up webcam upright (`not torso_ok`, `aspect=1.01`)
      - standing stooped elderly kyphosis (`35 deg` -> `torso_angle=0.61 > 0.55`)
    leaves the track PERMANENTLY stuck in `FALL_CONFIRMED`, so Fall #2 is completely missed.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    fps = 30.0
    f_box = [0]
    events: list[FallConfirmationEvent] = []

    def push(kpts: np.ndarray) -> PersonStatus:
        f_box[0] += 1
        t = f_box[0] / fps
        ui, ev = tr.process_detections(
            np.array([1], np.int64), _visible_bbox(kpts)[None], kpts[None], t, 1700000000.0 + t
        )
        events.extend(ev)
        return ui[0].status

    # Fall #1
    for _ in range(44):
        push(make_pose(tilt_deg=0.0))
    for i in range(1, 15):
        push(make_pose(tilt_deg=85.0 * (i / 14.0) ** 1.3))
    for _ in range(35):
        push(make_pose(tilt_deg=85.0))
    assert len(events) == 1

    # Recover into realistic upright posture for 6.5s (> 4.0s display hold + 8 steps)
    if rec_mode == "wide_seated_legs_vis":
        k_rec = make_pose(tilt_deg=0.0, knee_bend=0.85)
        k_rec[7, 0] -= 65.0
        k_rec[9, 0] -= 80.0
        k_rec[8, 0] += 65.0
        k_rec[10, 0] += 80.0
    elif rec_mode == "front_walker_arms_wide":
        k_rec = make_pose(tilt_deg=0.0, knee_bend=0.0)
        k_rec[7, 0] -= 80.0
        k_rec[9, 0] -= 95.0
        k_rec[8, 0] += 80.0
        k_rec[10, 0] += 95.0
    elif rec_mode == "chest_up_recovery":
        k_rec = _make_webcam_upper_body(cx=320.0, hip_y=440.0, torso_tilt_deg=0.0, include_hips=False)
    else:  # hunched_elderly_35deg
        k_rec = make_pose(tilt_deg=0.0, waist_bend_deg=35.0, knee_bend=0.15)

    st_rec = PersonStatus.FALL_CONFIRMED
    for _ in range(195):
        st_rec = push(k_rec)

    assert st_rec == PersonStatus.NORMAL, (
        f"Track stuck in {st_rec.value} after 6.5s upright recovery ({rec_mode}, stub={use_stub})!"
    )

    # Fall #2
    for i in range(1, 15):
        push(make_pose(tilt_deg=85.0 * (i / 14.0) ** 1.3))
    for _ in range(45):
        push(make_pose(tilt_deg=85.0))
    assert len(events) == 2, f"MISSED 2nd fall after {rec_mode} recovery (stub={use_stub})!"


@pytest.mark.parametrize("fps", [18.0, 19.0], ids=["18fps", "19fps"])
def test_bug_11_18_to_19_fps_decimation_cliff_expires_impulse_memory(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    fps: float,
) -> None:
    """
    [MEDIUM BUG - anti_adl.py:896-897]
    `min_sample_dt = (frame_stride / 30.0) * 0.85 = 0.05667s` (17.65 Hz). Streams at
    18-19 FPS (`dt=0.0526..0.0556s < 0.05667s`) drop every other frame down to 9.0-9.5 Hz
    (slower than 15 FPS -> 15 Hz!). That expands the 30-sample BiLSTM window from 2.0s to
    3.16-3.33s, delaying real BiLSTM's peak (`p=0.969..0.979`) past `impulse_memory_seconds=2.0s`.
    The exact same physical fall succeeds at 15 FPS, 20 FPS, and 30 FPS.
    """
    tr = _make_tracker(classifier, system_config, use_stub=False)
    n_frames = int(round(6.0 * fps))
    seq = [
        _make_3d_eye_level_axial_pose(
            float(np.clip((f / fps - 2.0) / 0.45, 0.0, 1.0) ** 1.3),
            yaw_deg=15.0,
            toward=False,
        )
        for f in range(1, n_frames + 1)
    ]
    res = run_single_person_sequence(tr, seq, person_id=111, fps=fps)
    assert len(res["events"]) == 1, (
        f"MISSED 0.45s axial fall at {fps:.0f} FPS despite max_prob={res['max_prob']:.3f} "
        f"(half-rate decimation to {fps / 2:.1f} Hz expired impulse_memory_seconds=2.0s)!"
    )


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_bug_12_seated_axial_fall_poisoned_by_shorter_seated_ref_standing_h(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    use_stub: bool,
) -> None:
    """
    [MEDIUM BUG - anti_adl.py:147-155, 276-292]
    `_update_standing_reference` sets `ref_standing_h_px` on a seated person (`aspect < 0.65`,
    `torso_angle < 0.40`, `torso_dy > 0.25`) to their ~28% shorter seated pixel height.
    When that seated person falls axially away from camera (`yaw=15 deg`), real BiLSTM fires
    `p=0.92`, yet `h_px / ref_standing_h_px` inflates from 0.41 to 0.53 (> 0.45) while
    `torso_dy=0.254 > 0.25`, failing both Rule 1 and Rule 3.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq: list[np.ndarray] = []
    for f in range(1, 175):
        p = float(np.clip((f / 2.0 - 22.0) / 7.0, 0.0, 1.0) ** 1.3)
        k = _make_3d_eye_level_axial_pose(p, yaw_deg=15.0, toward=False).copy()
        ank_y = 0.5 * (k[15, 1] + k[16, 1])
        k[:13, 1] += 0.28 * (1.0 - p) * (ank_y - k[0, 1])
        seq.append(k)
    res = run_single_person_sequence(tr, seq, person_id=112)
    s_end = extract_frame_sample(seq[-1])
    ref_h = res["track"].ref_standing_h_px if res["track"] else None
    assert len(res["events"]) == 1, (
        f"MISSED seated axial fall (stub={use_stub}): max_prob={res['max_prob']:.3f}, "
        f"h={s_end.h_px:.1f}, seated_ref_h={ref_h}, ratio={s_end.h_px / (ref_h or 1):.2f}, "
        f"asp={s_end.aspect:.2f}, tdy={s_end.torso_dy:.3f}"
    )


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_bug_13_chest_up_webcam_forward_head_below_shoulders_collapse_rejected(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    use_stub: bool,
) -> None:
    """
    [MEDIUM BUG - anti_adl.py:234, 240; features.py:555-568]
    On a chest-up webcam (`hips cropped`, `torso_ok=False`), when a person collapses forward
    so their head drops completely below shoulder level (`head_sh_angle=3.07 rad`, `aspect=2.26`),
    real BiLSTM fires `p=0.99`. Anti-ADL caps `head_sh_angle <= 2.35` (135 deg) at lines 234/240
    and `compute_window_kinematics` gates `da` on `min(d_head_sh, d_sh_line)` (which stays ~0
    when shoulders stay level), rejecting the collapse.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq: list[np.ndarray] = []
    for f in range(1, 165):
        p = float(np.clip((f / 2.0 - 22.0) / 7.0, 0.0, 1.0) ** 1.3)
        k = _make_webcam_upper_body(
            cx=320.0,
            hip_y=440.0 + 80.0 * p,
            torso_h=150.0 * (1.0 - 0.65 * p),
            torso_tilt_deg=10.0 * p,
            include_hips=False,
        )
        k[0:5, 1] += 80.0 * p
        seq.append(k)
    res = _run_visible_seq(tr, seq, person_id=113)
    s_end = extract_frame_sample(seq[-1])
    assert len(res["events"]) == 1, (
        f"MISSED chest-up forward collapse with head below shoulders (stub={use_stub}): "
        f"max_prob={res['max_prob']:.3f}, end(asp={s_end.aspect:.2f}, "
        f"head_sh_angle={s_end.head_sh_angle:.2f}, sh_line={s_end.sh_line_angle:.2f})"
    )


# ==============================================================================
# SECTION B: MODEL-WEIGHT OOD LIMITATIONS & ANTI-ADL TRADE-OFF BOUNDARIES
# (Passing characterization tests separating OOD weights / FP-FN trade-offs from bugs)
# ==============================================================================


def test_ood_zero_onset_step_function_blackout_real_bilstm(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
) -> None:
    """
    Document frozen `fall_bilstm_v2.pt` model-weight OOD boundary on a zero-onset discontinuous
    step-function blackout (`0 deg` upright x44 -> 1.2s total blackout -> `85 deg` flat x90):
      - Directly evaluating `fall_bilstm_v2.pt` across all 29 possible step windows
        `[0 deg x (30-k), 85 deg x k]` yields `max_prob ≈ 0.0068 << threshold (0.4581)`.
      - Bypassing BiLSTM entirely on a 0-onset 0.85-1.8s blackout would introduce severe false
        positives (slow lie-down behind occlusion or standing person exiting to reveal a sleeper).
      - By contrast, just 4 frames (0.13s) of visible pre-gap onset lifts real BiLSTM to
        `p ≈ 0.983` and confirms all 6 same-ID gap scenarios (`test_bug_04b_*`).
    """
    r0 = normalize_frame(make_pose(tilt_deg=0.0))
    r85 = normalize_frame(make_pose(tilt_deg=85.0))
    step_windows = np.stack(
        [
            np.vstack([np.repeat(r0[None], 30 - k, axis=0), np.repeat(r85[None], k, axis=0)])
            for k in range(1, 30)
        ],
        axis=0,
    )
    feats = build_features(step_windows, min_conf=system_config.pose.min_keypoint_conf)
    std_x = standardize_features(feats, classifier.meta.mean, classifier.meta.std)
    probs = classifier.predict_standardized_batch(std_x)
    assert float(probs.max()) < 0.05, f"Expected frozen BiLSTM step-OOD < 0.05, got {probs.max():.4f}"
    assert float(probs.max()) < classifier.meta.threshold


def test_ood_real_bilstm_limitations_vs_anti_adl_stub(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
) -> None:
    """
    Document pure BiLSTM model-weight OOD limitations (where Anti-ADL + Stub(0.95) succeeds,
    or where training distribution lacks coverage):
      1. Top-down radial UPWARD fall (`dir=0 deg`): real BiLSTM max_prob < 0.05.
      2. Very low 5 FPS stream on 0.50s fall: Stub(0.95) confirms, real BiLSTM max_prob < threshold.
      3. Ultra-tiny 16px distant subject: Stub(0.95) confirms, real BiLSTM max_prob < threshold.
    """
    # 1. Top-down radial upward (dir=0 deg): real BiLSTM OOD
    seq_td0 = [
        _make_topdown_pose(float(np.clip((f / 2.0 - 22.0) / 7.0, 0.0, 1.0) ** 1.3), dir_angle_deg=0.0)
        for f in range(1, 165)
    ]
    r_td0_real = run_single_person_sequence(_make_tracker(classifier, system_config, False), seq_td0)
    assert r_td0_real["max_prob"] < 0.10

    # 2. 5 FPS stream: Anti-ADL + stub confirms, real BiLSTM is below threshold due to 3x temporal stretch
    fps = 5.0
    seq_5fps = [
        make_pose(tilt_deg=85.0 * float(np.clip((f / fps - 2.0) / 0.50, 0.0, 1.0) ** 1.35))
        for f in range(1, int(6.0 * fps) + 1)
    ]
    r_5_stub = run_single_person_sequence(_make_tracker(classifier, system_config, True), seq_5fps, fps=fps)
    r_5_real = run_single_person_sequence(_make_tracker(classifier, system_config, False), seq_5fps, fps=fps)
    assert len(r_5_stub["events"]) == 1
    assert r_5_real["max_prob"] < classifier.meta.threshold

    # 3. Ultra-tiny 16px subject: Anti-ADL + stub confirms, real BiLSTM drops below threshold
    seq_16px = [
        make_pose(
            tilt_deg=85.0 * float(np.clip((f / 2.0 - 22.0) / 7.0, 0.0, 1.0) ** 1.3),
            body_height=16.0,
            cx=320.0,
            ankle_y=200.0,
        )
        for f in range(1, 165)
    ]
    r_16_stub = run_single_person_sequence(_make_tracker(classifier, system_config, True), seq_16px)
    r_16_real = run_single_person_sequence(_make_tracker(classifier, system_config, False), seq_16px)
    assert len(r_16_stub["events"]) == 1
    assert r_16_real["max_prob"] < classifier.meta.threshold


def test_tradeoff_boundaries_gradual_collapse_bed_height_and_strapped_wheelchair(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
) -> None:
    """
    Document calibrated Anti-ADL FP/FN trade-off boundaries (NOT unintentional code crashes):
      1. Gradual collapse: <= 1.50s confirms on real BiLSTM; >= 1.70s is gated by `min_core_velocity=0.085`
         to keep 2.5s slow controlled lie-downs at 0 FP.
      2. Normal-height 55cm bed roll-off (65px = 0.325*H): below `rapid_vertical_plunge` (0.14/0.11)
         AND real BiLSTM OOD (`p < 0.40`), whereas high 100px drop confirms under Stub(0.95).
      3. Wheelchair strapped-hip slump (hip shift=0..12px -> hip_vel < 0.015) is gated by
         `min_hip_velocity=0.015` (required to block stationary-hip office-chair recline & desk duck),
         whereas >= 20px hip slide off seat confirms on real BiLSTM.
    """
    # 1. Gradual collapse boundary: 1.50s confirms, 1.70s suppressed
    seq_150 = [
        make_pose(tilt_deg=85.0 * float(np.clip((f / 30.0 - 1.5) / 1.50, 0.0, 1.0) ** 1.3))
        for f in range(1, 220)
    ]
    seq_170 = [
        make_pose(tilt_deg=85.0 * float(np.clip((f / 30.0 - 1.5) / 1.70, 0.0, 1.0) ** 1.3))
        for f in range(1, 220)
    ]
    r_150 = run_single_person_sequence(_make_tracker(classifier, system_config, False), seq_150)
    r_170 = run_single_person_sequence(_make_tracker(classifier, system_config, False), seq_170)
    assert len(r_150["events"]) == 1
    assert len(r_170["events"]) == 0 and r_170["max_prob"] > 0.90

    # 2. Normal-height bed roll-off (65px drop in 0.50s) vs high bed (100px drop)
    def _bed_roll(drop_px: float) -> list[np.ndarray]:
        out = []
        for f in range(1, 180):
            p = float(np.clip((f / 30.0 - 1.5) / 0.50, 0.0, 1.0))
            out.append(
                make_pose(
                    tilt_deg=85.0 - 20.0 * float(np.sin(np.pi * p)),
                    cx=260.0 + 40.0 * p,
                    ankle_y=300.0 + drop_px * (p ** 1.5),
                )
            )
        return out

    r_bed_low_real = run_single_person_sequence(_make_tracker(classifier, system_config, False), _bed_roll(65.0))
    r_bed_low_stub = run_single_person_sequence(_make_tracker(classifier, system_config, True), _bed_roll(65.0))
    r_bed_hi_stub = run_single_person_sequence(_make_tracker(classifier, system_config, True), _bed_roll(100.0))
    assert r_bed_low_real["max_prob"] < classifier.meta.threshold
    assert len(r_bed_low_stub["events"]) == 0
    assert len(r_bed_hi_stub["events"]) == 1

    # 3. Wheelchair slump hip-shift boundary: 0px blocked by min_hip_velocity=0.015; 20px confirms
    def _wc_slump(hip_shift: float) -> list[np.ndarray]:
        out = []
        for f in range(1, 170):
            p = float(np.clip((f / 2.0 - 22.0) / 6.0, 0.0, 1.0) ** 1.3)
            hip = (320.0 + hip_shift * p, 360.0 + 0.5 * hip_shift * p)
            ang = np.deg2rad(82.0 * p)
            sh = (hip[0] + 66.0 * float(np.sin(ang)), hip[1] - 66.0 * float(np.cos(ang)))
            hd = (sh[0] + 28.0 * float(np.sin(ang)), sh[1] - 28.0 * float(np.cos(ang)))
            out.append(
                _make_articulated_pose((305.0, 420.0), (335.0, 420.0), (305.0, 385.0), (335.0, 385.0), hip, sh, hd)
            )
        return out

    r_wc0 = run_single_person_sequence(_make_tracker(classifier, system_config, False), _wc_slump(0.0))
    r_wc20 = run_single_person_sequence(_make_tracker(classifier, system_config, False), _wc_slump(20.0))
    assert len(r_wc0["events"]) == 0 and r_wc0["max_prob"] > 0.90
    assert len(r_wc20["events"]) == 1


# ==============================================================================
# SECTION C: VERIFIED HEALTHY REGRESSION GUARDS ACROSS ALL 9 MATRIX CATEGORIES
# ==============================================================================


@pytest.mark.parametrize(
    "mode",
    ["roll_jitter_15deg", "push_up_elbow_brief", "seizure_twitch", "curl_uncurl"],
)
def test_regression_post_fall_twitching_rolling_and_struggling_still_confirm(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    mode: str,
) -> None:
    """Post-fall movement/twitching/rolling/brief elbow prop-up on floor must still confirm."""
    tr = _make_tracker(classifier, system_config, use_stub=False)
    seq: list[np.ndarray] = []
    for f in range(1, 175):
        s = f / 2.0
        p = float(np.clip((s - 22.0) / 7.0, 0.0, 1.0) ** 1.3)
        if p < 1.0:
            k = make_pose(tilt_deg=85.0 * p, cx=320.0)
        else:
            dt_s = s - 29.0
            if mode == "roll_jitter_15deg":
                k = make_pose(tilt_deg=85.0 - 15.0 * abs(np.sin(dt_s * 1.2)), cx=320.0 + 10.0 * np.sin(dt_s))
            elif mode == "push_up_elbow_brief":
                prop = float(np.sin(np.pi * np.clip((dt_s - 0.5) / 4.0, 0.0, 1.0)))
                k = make_pose(tilt_deg=85.0 - 45.0 * prop, knee_bend=0.3 * prop, cx=320.0)
            elif mode == "seizure_twitch":
                rng = np.random.default_rng(1000 + f)
                k = make_pose(
                    tilt_deg=82.0 + 5.0 * np.sin(f * 1.5),
                    knee_bend=0.35 * abs(np.sin(f * 0.8)),
                    cx=320.0,
                    jitter=rng.normal(0.0, 8.0, size=(17, 2)),
                )
            else:
                c = abs(np.sin(dt_s * 0.9))
                k = make_pose(tilt_deg=85.0 - 20.0 * c, knee_bend=0.9 * c, waist_bend_deg=25.0 * c, cx=320.0)
        seq.append(k)
    res = run_single_person_sequence(tr, seq, person_id=201)
    assert len(res["events"]) == 1, f"Post-fall {mode} missed: max_prob={res['max_prob']:.3f}"


@pytest.mark.parametrize(
    "case_name,left_seq_fn,right_seq_fn",
    [
        (
            "chair_fall",
            lambda f: make_pose(
                tilt_deg=-84.0 * float(np.clip((f / 2.0 - 22.0) / 7.5, 0, 1) ** 1.3),
                knee_bend=0.85 * (1.0 - 0.5 * float(np.clip((f / 2.0 - 22.0) / 7.5, 0, 1) ** 1.3)),
                cx=320.0 - 30.0 * float(np.clip((f / 2.0 - 22.0) / 7.5, 0, 1) ** 1.3),
            ),
            lambda f: make_pose(
                tilt_deg=84.0 * float(np.clip((f / 2.0 - 22.0) / 7.5, 0, 1) ** 1.3),
                knee_bend=0.85 * (1.0 - 0.5 * float(np.clip((f / 2.0 - 22.0) / 7.5, 0, 1) ** 1.3)),
                cx=320.0 + 30.0 * float(np.clip((f / 2.0 - 22.0) / 7.5, 0, 1) ** 1.3),
            ),
        ),
        (
            "webcam_waist_up",
            lambda f: _make_webcam_upper_body(
                cx=320.0 - 40.0 * float(np.clip((f / 2.0 - 22.0) / 7.0, 0, 1) ** 1.3),
                hip_y=420.0 + 30.0 * float(np.clip((f / 2.0 - 22.0) / 7.0, 0, 1) ** 1.3),
                torso_tilt_deg=-82.0 * float(np.clip((f / 2.0 - 22.0) / 7.0, 0, 1) ** 1.3),
                include_hips=True,
            ),
            lambda f: _make_webcam_upper_body(
                cx=320.0 + 40.0 * float(np.clip((f / 2.0 - 22.0) / 7.0, 0, 1) ** 1.3),
                hip_y=420.0 + 30.0 * float(np.clip((f / 2.0 - 22.0) / 7.0, 0, 1) ** 1.3),
                torso_tilt_deg=82.0 * float(np.clip((f / 2.0 - 22.0) / 7.0, 0, 1) ** 1.3),
                include_hips=True,
            ),
        ),
        (
            "axial_yaw15",
            lambda f: _make_3d_eye_level_axial_pose(
                float(np.clip((f / 2.0 - 22.0) / 7.0, 0, 1) ** 1.3), yaw_deg=-15.0, toward=False
            ),
            lambda f: _make_3d_eye_level_axial_pose(
                float(np.clip((f / 2.0 - 22.0) / 7.0, 0, 1) ** 1.3), yaw_deg=15.0, toward=False
            ),
        ),
        (
            "topdown_145_vs_215",
            lambda f: _make_topdown_pose(
                float(np.clip((f / 2.0 - 22.0) / 7.0, 0, 1) ** 1.3), dir_angle_deg=215.0
            ),
            lambda f: _make_topdown_pose(
                float(np.clip((f / 2.0 - 22.0) / 7.0, 0, 1) ** 1.3), dir_angle_deg=145.0
            ),
        ),
    ],
    ids=["chair", "webcam_waist", "axial_yaw15", "topdown_diag"],
)
def test_regression_left_vs_right_fall_symmetry_real_bilstm(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    case_name: str,
    left_seq_fn,
    right_seq_fn,
) -> None:
    """Both left and right mirror-symmetric falls must confirm on the real BiLSTM."""
    r_left = _run_visible_seq(
        _make_tracker(classifier, system_config, False), [left_seq_fn(f) for f in range(1, 170)]
    )
    r_right = _run_visible_seq(
        _make_tracker(classifier, system_config, False), [right_seq_fn(f) for f in range(1, 170)]
    )
    assert len(r_left["events"]) == 1, f"{case_name} LEFT missed: max_p={r_left['max_prob']:.3f}"
    assert len(r_right["events"]) == 1, f"{case_name} RIGHT missed: max_p={r_right['max_prob']:.3f}"


@pytest.mark.parametrize("start_step", [0.0, 2.0], ids=["immediate_step0", "warmup_step2"])
def test_regression_fall_immediately_upon_entering_frame_during_warmup(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    start_step: float,
) -> None:
    """A person falling immediately on frame 1 (before min_warmup_steps=8) must still confirm."""
    tr = _make_tracker(classifier, system_config, use_stub=False)
    seq = [
        make_pose(tilt_deg=85.0 * float(np.clip((f / 2.0 - start_step) / 5.0, 0.0, 1.0) ** 1.3))
        for f in range(1, 120)
    ]
    res = run_single_person_sequence(tr, seq, person_id=203)
    assert len(res["events"]) == 1, f"Immediate entry fall (start={start_step}) missed!"


@pytest.mark.parametrize(
    "mode",
    [
        "sudden_midfall_legs_occluded",
        "sudden_midfall_hips_and_legs_occluded",
        "bottom_edge_crop",
        "one_side_4kpts",
        "only_knees_ankles_post_impact_4kpts",
    ],
)
def test_regression_midfall_occlusion_and_extreme_4kpt_partial_body_falls(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    mode: str,
) -> None:
    """Sudden mid-fall lower-body occlusion and extreme 4-keypoint partial crops must confirm."""
    tr = _make_tracker(classifier, system_config, use_stub=False)
    seq: list[np.ndarray] = []
    for f in range(1, 165):
        p = float(np.clip((f / 2.0 - 22.0) / 7.0, 0.0, 1.0) ** 1.3)
        k = make_pose(tilt_deg=85.0 * p, body_height=240.0, cx=320.0, ankle_y=420.0)
        if mode == "sudden_midfall_legs_occluded" and p >= 0.4:
            k[13:17] = 0.0
        elif mode == "sudden_midfall_hips_and_legs_occluded" and p >= 0.4:
            k[11:17] = 0.0
        elif mode == "bottom_edge_crop":
            k[k[:, 1] > 412.0] = 0.0
        elif mode == "one_side_4kpts":
            keep = np.zeros(17, dtype=bool)
            keep[[5, 11, 13, 15]] = True
            k[~keep] = 0.0
        elif mode == "only_knees_ankles_post_impact_4kpts" and p >= 0.4:
            keep = np.zeros(17, dtype=bool)
            keep[[13, 14, 15, 16]] = True
            k[~keep] = 0.0
        seq.append(k)
    res = _run_visible_seq(tr, seq, person_id=204)
    assert len(res["events"]) == 1, f"Partial/occluded mode {mode} missed: max_p={res['max_prob']:.3f}"


@pytest.mark.parametrize("fps", [8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0, 60.0, 120.0])
def test_regression_standard_fall_across_wide_fps_range_real_bilstm(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    fps: float,
) -> None:
    """Standard 0.50s lateral fall must confirm cleanly across 8..120 FPS."""
    tr = _make_tracker(classifier, system_config, use_stub=False)
    n_frames = int(round(6.0 * fps))
    seq = [
        make_pose(tilt_deg=85.0 * float(np.clip((f / fps - 2.0) / 0.50, 0.0, 1.0) ** 1.35))
        for f in range(1, n_frames + 1)
    ]
    res = run_single_person_sequence(tr, seq, person_id=205, fps=fps)
    assert len(res["events"]) == 1, f"Standard fall missed at {fps} FPS (max_p={res['max_prob']:.3f})"


@pytest.mark.parametrize("body_height", [24.0, 450.0, 800.0], ids=["distant_24px", "close_450px", "4k_800px"])
def test_regression_extreme_scale_distant_and_closeup_falls(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    body_height: float,
) -> None:
    """Scale-invariant fall detection must work from 24px distant to 800px close-up subjects."""
    tr = _make_tracker(classifier, system_config, use_stub=False)
    seq = [
        make_pose(
            tilt_deg=85.0 * float(np.clip((f / 2.0 - 22.0) / 7.0, 0.0, 1.0) ** 1.3),
            body_height=body_height,
            cx=1000.0,
            ankle_y=1000.0,
        )
        for f in range(1, 165)
    ]
    res = run_single_person_sequence(tr, seq, person_id=206)
    assert len(res["events"]) == 1, f"Scale bh={body_height}px missed!"


def test_regression_multiperson_overlapping_switch_bystander_occlusion_and_5_simultaneous(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
) -> None:
    """
    Multi-person stress checks:
      1. Five people falling simultaneously all confirm.
      2. Two closely spaced people (30px apart) falling with reversed-order simultaneous ID switch.
      3. Standing bystander walking directly across a falling person causing 1.2s occlusion + new ID.
    """
    # 1. Five simultaneous falls
    tr5 = _make_tracker(classifier, system_config, use_stub=False)
    ev5: list[FallConfirmationEvent] = []
    for f in range(1, 170):
        t = f / 30.0
        p = float(np.clip((f / 2.0 - 24.0) / 8.0, 0.0, 1.0) ** 1.35)
        ks = [make_pose(tilt_deg=(85.0 if i % 2 == 0 else -85.0) * p, cx=120.0 + i * 140.0) for i in range(5)]
        _, ev = tr5.process_detections(
            np.arange(1, 6, dtype=np.int64),
            np.stack([bbox_from_kpts(x) for x in ks]),
            np.stack(ks),
            t,
            1700000000.0 + t,
        )
        ev5.extend(ev)
    assert sorted(e.person_id for e in ev5) == [1, 2, 3, 4, 5]

    # 2. Overlapping two-person fall (30px apart) with reversed-order ID switch
    tr2 = _make_tracker(classifier, system_config, use_stub=False)
    ev2: list[FallConfirmationEvent] = []
    for f in range(1, 165):
        t = f / 30.0
        p = float(np.clip((f / 2.0 - 24.0) / 8.0, 0.0, 1.0) ** 1.35)
        k1 = make_pose(tilt_deg=85.0 * p, cx=260.0)
        k2 = make_pose(tilt_deg=85.0 * p, cx=290.0)
        ids, ks = ([1, 2], [k1, k2]) if f < 62 else ([102, 101], [k2, k1])
        _, ev = tr2.process_detections(
            np.array(ids, np.int64),
            np.stack([bbox_from_kpts(x) for x in ks]),
            np.stack(ks),
            t,
            1700000000.0 + t,
        )
        ev2.extend(ev)
    assert sorted(e.person_id for e in ev2) == [1, 2]

    # 3. Bystander crosses in front causing 1.2s occlusion + new ID for fallen person
    tr_by = _make_tracker(classifier, system_config, use_stub=False)
    ev_by: list[FallConfirmationEvent] = []
    for f in range(1, 200):
        t = f / 30.0
        k_by = make_pose(tilt_deg=0.0, cx=100.0 + (f / 200.0) * 450.0)
        if f < 44:
            ids, ks = [1, 2], [make_pose(tilt_deg=0.0, cx=320.0), k_by]
        elif f < 56:
            ids, ks = [1, 2], [make_pose(tilt_deg=65.0 * ((f - 44) / 12.0), cx=320.0), k_by]
        elif f < 92:
            ids, ks = [2], [k_by]
        else:
            ids, ks = [42, 2], [make_pose(tilt_deg=85.0, cx=320.0), k_by]
        _, ev = tr_by.process_detections(
            np.array(ids, np.int64),
            np.stack([bbox_from_kpts(x) for x in ks]),
            np.stack(ks),
            t,
            1700000000.0 + t,
        )
        ev_by.extend(ev)
    assert [e.person_id for e in ev_by] == [1]
