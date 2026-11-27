"""
Comprehensive Half-Body / Partial-Body & Occlusion test suite.

Evaluates BOTH:
  1. True half-body / partial-body falls (MUST detect -> exposes false negatives):
     - Upper-body-only visible (hips/shoulders/head/arms visible; knees & ankles cropped x=0,y=0,conf=0)
       falling rapidly sideways, backward (side-view), backward/axial (foreshortened), and front-webcam.
     - Legs occluded behind desk/bed (keypoints 13..16 conf=0.05) during rapid fall.
     - Wheelchair / chair slump falls (seated person falling sideways or forward out of chair,
       both with legs visible and with legs cropped).
     - Extreme partial-body falls with only head + shoulders + 1 hip visible (6–8 valid keypoints)
       across high and moderate per-keypoint confidences to probe `min_frame_mean_conf=0.20`.
  2. Half-body / upper-body-only ADL false-positive traps (MUST NOT trigger false alarms):
     - Person sitting at desk in front of webcam (legs off-screen conf=0, with hips visible OR cropped)
       leaning forward closely to screen, ducking to grab something off desk, leaning back / reclining
       in chair, or stretching arms sideways.
     - Person standing close to webcam (cropped at waist) turning sideways or nodding down quickly.
     - Tested against BOTH the real trained `FallBiLSTMClassifier` (`fall_bilstm_v2.pt`) AND
       `StubBiLSTMClassifier` (p=0.95) to isolate neural-model vs Anti-ADL filter behavior.
"""

from __future__ import annotations

import numpy as np
import pytest

from anti_adl import FallConfirmationEvent, MultiPersonFallTracker, PersonStatus
from config import SystemConfig
from features import FramePoseSample, build_features, extract_frame_sample
from model import FallBiLSTMClassifier

from conftest import StubBiLSTMClassifier, make_pose


# ==============================================================================
# Helpers: Realistic Partial-Body Generators & Diagnostic Sequence Runner
# ==============================================================================


def _visible_bbox_from_kpts(kpts: np.ndarray, pad: float = 10.0) -> np.ndarray:
    """Compute tight person bounding box from visible keypoints only (mimics YOLO det bbox)."""
    vis = (kpts[:, 2] >= 0.20) & (kpts[:, 0] > 0) & (kpts[:, 1] > 0)
    if not np.any(vis):
        return np.array([100.0, 100.0, 220.0, 260.0], dtype=np.float32)
    x = kpts[vis, 0]
    y = kpts[vis, 1]
    return np.array(
        [float(x.min()) - pad, float(y.min()) - pad, float(x.max()) + pad, float(y.max()) + pad],
        dtype=np.float32,
    )


def _crop_lower_body(kpts: np.ndarray, mode: str = "zero") -> np.ndarray:
    """
    Simulate legs cropped out of camera frame or occluded behind a desk/bed.
      - 'zero':     knees & ankles (13..16) set to (0, 0, 0) (cropped off frame edge)
      - 'occluded': knees & ankles (13..16) keep coords but conf=0.05 (occluded behind desk/bed)
    """
    out = kpts.copy()
    if mode == "zero":
        out[13:17] = 0.0
    elif mode == "occluded":
        out[13:17, 2] = 0.05
    else:
        raise ValueError(f"Unknown crop mode: {mode}")
    return out


def _make_front_webcam_upper_body(
    cx: float = 320.0,
    hip_y: float = 440.0,
    torso_h: float = 150.0,
    shoulder_half_w: float = 65.0,
    hip_half_w: float = 48.0,
    torso_tilt_deg: float = 0.0,
    forward_foreshorten: float = 1.0,
    head_nod_px: float = 0.0,
    arm_spread: float = 0.0,
    arm_reach_desk: float = 0.0,
    turn_yaw_deg: float = 0.0,
    include_hips: bool = True,
    conf: float = 0.90,
) -> np.ndarray:
    """
    Synthesize a realistic front-facing webcam upper-body COCO-17 skeleton.
    Legs (13..16) are always off-screen (x=0, y=0, conf=0).
    Set `include_hips=False` to simulate laptop-webcam chest-up framing (hips off-screen).
    """
    kpts = np.zeros((17, 3), dtype=np.float32)
    yaw_cos = float(np.cos(np.deg2rad(turn_yaw_deg)))
    th = float(np.deg2rad(torso_tilt_deg))
    u = np.array([np.sin(th), -np.cos(th)], dtype=np.float32)
    n = np.array([np.cos(th), np.sin(th)], dtype=np.float32)

    eff_torso_h = float(torso_h) * float(forward_foreshorten)
    hip_mid = np.array([cx, hip_y], dtype=np.float32)
    sh_mid = hip_mid + u * eff_torso_h
    head_mid = sh_mid + u * (0.42 * eff_torso_h) + np.array([0.0, head_nod_px], dtype=np.float32)

    sh_hw = max(shoulder_half_w * abs(yaw_cos), 12.0)
    hp_hw = max(hip_half_w * abs(yaw_cos), 10.0)
    hd_hw = max(18.0 * abs(yaw_cos), 6.0)

    sh_l = sh_mid - n * sh_hw
    sh_r = sh_mid + n * sh_hw
    hp_l = hip_mid - n * hp_hw
    hp_r = hip_mid + n * hp_hw

    arm_upper = 0.55 * float(torso_h)
    arm_fore = 0.50 * float(torso_h)
    elb_l = (
        sh_l
        + (-n * (15.0 + arm_spread * arm_upper))
        + np.array([0.0, (1.0 - arm_spread) * arm_upper * 0.75 + arm_reach_desk * 20.0], dtype=np.float32)
    )
    elb_r = (
        sh_r
        + (n * (15.0 + arm_spread * arm_upper))
        + np.array([0.0, (1.0 - arm_spread) * arm_upper * 0.75 + arm_reach_desk * 20.0], dtype=np.float32)
    )
    wri_l = (
        elb_l
        + (-n * (-10.0 + arm_spread * arm_fore))
        + np.array([0.0, (1.0 - arm_spread) * arm_fore * 0.35 + arm_reach_desk * 40.0], dtype=np.float32)
    )
    wri_r = (
        elb_r
        + (n * (-10.0 + arm_spread * arm_fore))
        + np.array([0.0, (1.0 - arm_spread) * arm_fore * 0.35 + arm_reach_desk * 40.0], dtype=np.float32)
    )

    pts = {
        0: head_mid,
        1: head_mid + np.array([-hd_hw * 0.5, -8.0], dtype=np.float32),
        2: head_mid + np.array([hd_hw * 0.5, -8.0], dtype=np.float32),
        3: head_mid + np.array([-hd_hw, -4.0], dtype=np.float32),
        4: head_mid + np.array([hd_hw, -4.0], dtype=np.float32),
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


def _run_sequence_with_metrics(
    tracker: MultiPersonFallTracker,
    kpts_seq: list[np.ndarray],
    person_id: int = 1,
    fps: float = 30.0,
) -> dict:
    """
    Run a keypoint sequence through `MultiPersonFallTracker` while recording exact
    per-frame sample geometry and peak window kinematics for diagnostic reporting.
    """
    events: list[FallConfirmationEvent] = []
    statuses: list[PersonStatus] = []
    probs: list[float] = []
    samples: list[FramePoseSample] = []

    peak_core_vel = 0.0
    peak_torso_rate = 0.0
    peak_damped_asp_rate = 0.0
    peak_raw_asp_rate = 0.0

    pose_cfg = tracker.pose_cfg
    for f_idx, kpts in enumerate(kpts_seq, start=1):
        t_sec = f_idx / fps
        sample = extract_frame_sample(
            kpts,
            min_kpt_conf=pose_cfg.min_keypoint_conf,
            min_frame_mean_conf=pose_cfg.min_frame_mean_conf,
            min_valid_keypoints=pose_cfg.min_valid_keypoints,
        )
        samples.append(sample)

        ui_items, frame_events = tracker.process_detections(
            track_ids=np.array([person_id], dtype=np.int64),
            bboxes_xyxy=_visible_bbox_from_kpts(kpts)[None, :],
            keypoints_batch=kpts[None, :, :],
            now_mono=t_sec,
            now_wall=1700000000.0 + t_sec,
        )
        events.extend(frame_events)
        if ui_items:
            statuses.append(ui_items[0].status)
            probs.append(ui_items[0].probability)

        tr = tracker.tracks.get(person_id)
        if tr is not None and tr.last_kinematics is not None:
            kin = tr.last_kinematics
            peak_core_vel = max(peak_core_vel, kin.max_core_velocity)
            peak_torso_rate = max(peak_torso_rate, kin.max_torso_angle_rate)
            peak_damped_asp_rate = max(peak_damped_asp_rate, kin.max_damped_aspect_rate)
            peak_raw_asp_rate = max(peak_raw_asp_rate, kin.max_raw_aspect_rate)

    valid_samples = [s for s in samples if not s.is_noisy_or_occluded]
    aspects = [s.aspect for s in valid_samples]
    torso_angles = [s.torso_angle for s in valid_samples]
    torso_dys = [s.torso_dy for s in valid_samples]
    mean_confs_all = [s.mean_conf_all for s in samples]
    mean_confs_valid = [s.mean_conf_valid for s in samples]
    valid_counts = [s.valid_count for s in samples]
    occluded_frames = sum(1 for s in samples if s.is_noisy_or_occluded)

    return {
        "events": events,
        "statuses": statuses,
        "probs": probs,
        "max_prob": max(probs) if probs else 0.0,
        "end_status": statuses[-1] if statuses else None,
        "track": tracker.tracks.get(person_id),
        "occluded_frames": occluded_frames,
        "total_frames": len(samples),
        "aspect_min": min(aspects) if aspects else 0.0,
        "aspect_max": max(aspects) if aspects else 0.0,
        "torso_angle_min": min(torso_angles) if torso_angles else 0.0,
        "torso_angle_max": max(torso_angles) if torso_angles else 0.0,
        "torso_dy_min": min(torso_dys) if torso_dys else 0.0,
        "torso_dy_max": max(torso_dys) if torso_dys else 0.0,
        "mean_conf_all_min": min(mean_confs_all) if mean_confs_all else 0.0,
        "mean_conf_all_max": max(mean_confs_all) if mean_confs_all else 0.0,
        "mean_conf_valid_min": min(mean_confs_valid) if mean_confs_valid else 0.0,
        "valid_count_min": min(valid_counts) if valid_counts else 0,
        "valid_count_max": max(valid_counts) if valid_counts else 0,
        "peak_core_vel": peak_core_vel,
        "peak_torso_rate": peak_torso_rate,
        "peak_damped_asp_rate": peak_damped_asp_rate,
        "peak_raw_asp_rate": peak_raw_asp_rate,
    }


def _fmt_metrics(res: dict) -> str:
    return (
        f"events={len(res['events'])}, end_status={res['end_status']}, "
        f"max_prob={res['max_prob']:.4f}, occluded={res['occluded_frames']}/{res['total_frames']}, "
        f"valid_count={res['valid_count_min']}..{res['valid_count_max']}, "
        f"mean_conf_all={res['mean_conf_all_min']:.3f}..{res['mean_conf_all_max']:.3f}, "
        f"mean_conf_valid={res['mean_conf_valid_min']:.3f}, "
        f"aspect={res['aspect_min']:.3f}..{res['aspect_max']:.3f}, "
        f"torso_angle={res['torso_angle_min']:.3f}..{res['torso_angle_max']:.3f} rad, "
        f"torso_dy={res['torso_dy_min']:.3f}..{res['torso_dy_max']:.3f}, "
        f"peak_cv={res['peak_core_vel']:.3f}, peak_tar={res['peak_torso_rate']:.3f}, "
        f"peak_dar={res['peak_damped_asp_rate']:.3f}, peak_rar={res['peak_raw_asp_rate']:.3f}"
    )


# ==============================================================================
# Group A: Direct Feature & Geometry Unit Tests for Partial-Body Edge Cases
# ==============================================================================


@pytest.mark.parametrize(
    "keep_indices,per_kpt_conf",
    [
        # 8 valid keypoints (head 0..4 + shoulders 5,6 + left hip 11) at high conf=0.85 -> mean_conf_all=0.400
        ([0, 1, 2, 3, 4, 5, 6, 11], 0.85),
        # 8 valid keypoints at moderate real-webcam conf=0.40 -> mean_conf_all=0.188 < 0.20 (BUG: dropped!)
        ([0, 1, 2, 3, 4, 5, 6, 11], 0.40),
        # 6 valid keypoints (nose + eyes + shoulders + 1 hip) at solid conf=0.50 -> mean_conf_all=0.176 < 0.20 (BUG!)
        ([0, 1, 2, 5, 6, 11], 0.50),
        # 4 valid keypoints (shoulders + hips = min_valid_keypoints) at high conf=0.75 -> mean_conf_all=0.176 < 0.20 (BUG!)
        ([5, 6, 11, 12], 0.75),
    ],
)
def test_unit_partial_body_valid_keypoints_not_dropped_by_mean_conf_all(
    system_config: SystemConfig,
    keep_indices: list[int],
    per_kpt_conf: float,
) -> None:
    """
    A clearly visible partial body (>= min_valid_keypoints=4 with per-keypoint conf >= 0.40)
    should NOT be rejected as `is_noisy_or_occluded=True` merely because off-screen keypoints
    have conf=0.0 dragging down the 17-keypoint average `mean_conf_all`.
    """
    kpts = make_pose(tilt_deg=0.0, body_height=260.0, conf=per_kpt_conf)
    mask_keep = np.zeros(17, dtype=bool)
    mask_keep[keep_indices] = True
    kpts[~mask_keep] = 0.0

    sample = extract_frame_sample(
        kpts,
        min_kpt_conf=system_config.pose.min_keypoint_conf,
        min_frame_mean_conf=system_config.pose.min_frame_mean_conf,
        min_valid_keypoints=system_config.pose.min_valid_keypoints,
    )
    assert not sample.is_noisy_or_occluded, (
        f"Valid partial-body frame dropped as OCCLUDED! "
        f"valid_count={sample.valid_count} (min={system_config.pose.min_valid_keypoints}), "
        f"mean_conf_valid={sample.mean_conf_valid:.3f}, "
        f"mean_conf_all={sample.mean_conf_all:.3f} < min_frame_mean_conf={system_config.pose.min_frame_mean_conf}"
    )


def test_unit_single_hip_visible_preserves_torso_geometry(
    system_config: SystemConfig,
) -> None:
    """
    When head + both shoulders + 1 hip are visible (8 keypoints, right hip occluded) during
    an 80-deg lateral fall, verify torso_ok / torso_angle behavior in `extract_frame_sample`
    and `build_features`.
    """
    kpts = make_pose(tilt_deg=80.0, body_height=260.0, conf=0.88)
    kpts[[7, 8, 9, 10, 12, 13, 14, 15, 16]] = 0.0  # keep 0..6 and 11 (8 kpts)

    sample = extract_frame_sample(
        kpts,
        min_kpt_conf=system_config.pose.min_keypoint_conf,
        min_frame_mean_conf=system_config.pose.min_frame_mean_conf,
        min_valid_keypoints=system_config.pose.min_valid_keypoints,
    )
    assert not sample.is_noisy_or_occluded
    assert sample.valid_count == 8

    # Check engineered features parity
    feat = build_features(np.repeat(sample.raw_52[None, :], 30, axis=0))
    assert feat.shape == (30, 108)
    # Document exact behavior: torso_ok requires ALL 4 joints [5,6,11,12], so 1 missing hip zeroes torso_angle
    assert sample.torso_ok is True, (
        f"Single-hip occlusion zeroes torso geometry: torso_ok={sample.torso_ok}, "
        f"torso_angle={sample.torso_angle:.3f} rad, aspect={sample.aspect:.3f}, "
        f"valid_count={sample.valid_count}, mean_conf_all={sample.mean_conf_all:.3f}"
    )


def test_unit_upright_laptop_webcam_without_hips_not_horizontal(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
) -> None:
    """
    A person sitting completely upright in front of a laptop webcam where hips are below the
    bottom frame edge (only head + shoulders + arms visible, 11 keypoints) must NOT be
    classified as horizontal (`_is_horizontal_posture == True`) while sitting upright.
    """
    tr = _make_tracker(classifier, system_config, use_stub=False)
    kpts = _make_front_webcam_upper_body(
        torso_h=150.0,
        shoulder_half_w=70.0,
        torso_tilt_deg=0.0,
        include_hips=False,
        conf=0.90,
    )
    sample = extract_frame_sample(kpts)
    # Create dummy track state
    tr.process_detections(
        track_ids=np.array([1], dtype=np.int64),
        bboxes_xyxy=_visible_bbox_from_kpts(kpts)[None, :],
        keypoints_batch=kpts[None, :, :],
        now_mono=0.1,
        now_wall=1700000000.1,
    )
    is_horiz = tr._is_horizontal_posture(sample, tr.tracks[1])
    assert not is_horiz, (
        f"Upright webcam user (hips off-screen) misclassified as HORIZONTAL! "
        f"aspect={sample.aspect:.3f}, torso_ok={sample.torso_ok}, torso_angle={sample.torso_angle:.3f}, "
        f"leg_ok={sample.leg_ok}, valid_count={sample.valid_count}, mean_conf_all={sample.mean_conf_all:.3f}"
    )


def test_unit_front_webcam_upper_body_can_recover_upright_after_fall(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
) -> None:
    """
    After a confirmed fall on a front-facing upper-body-only camera (hips visible, legs cropped),
    returning fully upright (torso_angle=0, torso_dy~0.68, natural upper-body aspect~0.86)
    must allow the state machine to recover from FALL_CONFIRMED back to NORMAL.
    """
    tr = _make_tracker(classifier, system_config, use_stub=True, stub_prob=0.95)
    seq: list[np.ndarray] = []
    for f_idx in range(1, 320):  # >10 seconds at 30 FPS
        st = f_idx / 2.0
        if st < 22.0:
            prog = 0.0
        elif st < 29.0:
            prog = (st - 22.0) / 7.0
        elif st < 55.0:
            prog = 1.0
        elif st < 65.0:
            prog = 1.0 - (st - 55.0) / 10.0
        else:
            prog = 0.0
        seq.append(
            _make_front_webcam_upper_body(
                cx=320.0 + 40.0 * prog,
                hip_y=420.0 + 30.0 * prog,
                torso_h=130.0,
                shoulder_half_w=75.0,
                torso_tilt_deg=82.0 * prog,
                include_hips=True,
            )
        )

    res = _run_sequence_with_metrics(tr, seq, person_id=99)
    assert len(res["events"]) == 1, f"Expected initial fall confirmation: {_fmt_metrics(res)}"
    assert res["end_status"] == PersonStatus.NORMAL, (
        f"Half-body track stuck in {res['end_status']} after sitting fully upright for >5s! "
        f"(_is_upright_posture requires aspect < 0.80, but upright upper-body aspect={res['aspect_min']:.3f}) | "
        f"{_fmt_metrics(res)}"
    )


# ==============================================================================
# Group B: Section 1 — True Half-Body / Partial-Body Falls (MUST DETECT!)
# ==============================================================================


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_true_fall_upper_body_only_sideways_legs_cropped(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    use_stub: bool,
) -> None:
    """
    True fall #1a: Upper-body-only visible (head/shoulders/arms/hips visible; knees & ankles
    cropped out of frame with x=0,y=0,conf=0) falling rapidly sideways (0 -> 85 deg in 0.47s).
    MUST detect fall.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub, stub_prob=0.95)
    seq: list[np.ndarray] = []
    for f_idx in range(1, 165):
        st = f_idx / 2.0
        prog = float(np.clip((st - 22.0) / 7.0, 0.0, 1.0) ** 1.3)
        kpts = _crop_lower_body(
            make_pose(tilt_deg=85.0 * prog, body_height=260.0, cx=320.0, ankle_y=520.0),
            mode="zero",
        )
        seq.append(kpts)

    res = _run_sequence_with_metrics(tr, seq, person_id=101)
    assert len(res["events"]) >= 1, (
        f"FALSE NEGATIVE on upper-body-only sideways fall (stub={use_stub}): {_fmt_metrics(res)}"
    )
    assert PersonStatus.FALL_CONFIRMED in res["statuses"]


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_true_fall_upper_body_only_backward_sideview_legs_cropped(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    use_stub: bool,
) -> None:
    """
    True fall #1b: Upper-body-only visible (legs cropped x=0,y=0,conf=0) falling rapidly
    backward in side view (0 -> -85 deg in 0.47s). MUST detect fall.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub, stub_prob=0.95)
    seq: list[np.ndarray] = []
    for f_idx in range(1, 165):
        st = f_idx / 2.0
        prog = float(np.clip((st - 22.0) / 7.0, 0.0, 1.0) ** 1.3)
        kpts = _crop_lower_body(
            make_pose(tilt_deg=-85.0 * prog, body_height=260.0, cx=360.0, ankle_y=520.0),
            mode="zero",
        )
        seq.append(kpts)

    res = _run_sequence_with_metrics(tr, seq, person_id=102)
    assert len(res["events"]) >= 1, (
        f"FALSE NEGATIVE on upper-body-only backward fall (stub={use_stub}): {_fmt_metrics(res)}"
    )


def _make_3d_backward_axial_fall_pose(
    prog: float,
    yaw_deg: float = 35.0,
    crop_legs: bool = True,
    conf: float = 0.92,
) -> np.ndarray:
    """
    Realistic 3D pinhole perspective projection of a person falling backward along
    the camera optical axis (pitch 0 -> 85 deg away from camera at given yaw).
    Unlike uniform 2D `axial_scale_y` (which cancels out inside `normalize_frame`),
    true 3D perspective shrinks head/shoulders farther in depth than hips.
    """
    pitch = float(np.deg2rad(85.0 * prog))
    yaw = float(np.deg2rad(yaw_deg))
    u = np.array(
        [np.sin(pitch) * np.sin(yaw), np.cos(pitch), np.sin(pitch) * np.cos(yaw)],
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
    arm_out = 0.20 + 0.18 * float(prog)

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
        if crop_legs and idx >= 13:
            continue
        rel = p3 - cam
        z = max(float(rel[2]), 0.3)
        kpts[idx] = [cx + fx * float(rel[0]) / z, cy - fy * float(rel[1]) / z, conf]
    return kpts


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_true_fall_upper_body_only_backward_axial_foreshortened(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    use_stub: bool,
) -> None:
    """
    True fall #1c: Upper-body-only visible (legs cropped x=0,y=0,conf=0) falling rapidly
    backward along camera optical axis (realistic 3D perspective projection, yaw=35 deg,
    pitch 0 -> 85 deg away from camera). MUST detect fall.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub, stub_prob=0.95)
    seq: list[np.ndarray] = []
    for f_idx in range(1, 165):
        st = f_idx / 2.0
        prog = float(np.clip((st - 22.0) / 7.0, 0.0, 1.0) ** 1.3)
        seq.append(_make_3d_backward_axial_fall_pose(prog, yaw_deg=35.0, crop_legs=True))

    res = _run_sequence_with_metrics(tr, seq, person_id=103)
    assert len(res["events"]) >= 1, (
        f"FALSE NEGATIVE on upper-body-only backward axial fall (stub={use_stub}): {_fmt_metrics(res)}"
    )


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_true_fall_front_webcam_upper_body_sideways(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    use_stub: bool,
) -> None:
    """
    True fall #1d: Realistic front-facing webcam upper-body (hips visible, legs off-screen,
    natural shoulder width) falling rapidly sideways (0 -> 82 deg). MUST detect fall.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub, stub_prob=0.95)
    seq: list[np.ndarray] = []
    for f_idx in range(1, 165):
        st = f_idx / 2.0
        prog = float(np.clip((st - 22.0) / 7.0, 0.0, 1.0) ** 1.3)
        seq.append(
            _make_front_webcam_upper_body(
                cx=320.0 + 40.0 * prog,
                hip_y=420.0 + 30.0 * prog,
                torso_tilt_deg=82.0 * prog,
                include_hips=True,
            )
        )

    res = _run_sequence_with_metrics(tr, seq, person_id=104)
    assert len(res["events"]) >= 1, (
        f"FALSE NEGATIVE on front-webcam upper-body sideways fall (stub={use_stub}): {_fmt_metrics(res)}"
    )


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_true_fall_legs_occluded_behind_desk_or_bed(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    use_stub: bool,
) -> None:
    """
    True fall #2: Legs occluded behind desk/bed (keypoints 13..16 have conf=0.05) during
    a rapid sideways fall (0 -> 85 deg). MUST detect fall.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub, stub_prob=0.95)
    seq: list[np.ndarray] = []
    for f_idx in range(1, 165):
        st = f_idx / 2.0
        prog = float(np.clip((st - 22.0) / 7.0, 0.0, 1.0) ** 1.3)
        kpts = _crop_lower_body(
            make_pose(tilt_deg=85.0 * prog, body_height=260.0, cx=320.0, ankle_y=520.0),
            mode="occluded",
        )
        seq.append(kpts)

    res = _run_sequence_with_metrics(tr, seq, person_id=105)
    assert len(res["events"]) >= 1, (
        f"FALSE NEGATIVE on legs-occluded (conf=0.05) fall (stub={use_stub}): {_fmt_metrics(res)}"
    )


@pytest.mark.parametrize("legs_mode", ["visible", "cropped"])
@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_true_fall_wheelchair_or_chair_slump_sideways(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    legs_mode: str,
    use_stub: bool,
) -> None:
    """
    True fall #3a: Wheelchair / chair slump fall sideways (person starts seated with
    knee_bend=0.85, then falls rapidly sideways out of chair to 82 deg).
    Tested with legs both visible and cropped/occluded. MUST detect fall.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub, stub_prob=0.95)
    seq: list[np.ndarray] = []
    for f_idx in range(1, 170):
        st = f_idx / 2.0
        slump = float(np.clip((st - 22.0) / 8.0, 0.0, 1.0) ** 1.3)
        kpts = make_pose(
            tilt_deg=82.0 * slump,
            knee_bend=0.85 * (1.0 - 0.65 * slump),
            waist_bend_deg=10.0 * (1.0 - slump),
            body_height=220.0,
            cx=320.0,
            ankle_y=420.0,
        )
        if legs_mode == "cropped":
            kpts = _crop_lower_body(kpts, mode="zero")
        seq.append(kpts)

    res = _run_sequence_with_metrics(tr, seq, person_id=106)
    assert len(res["events"]) >= 1, (
        f"FALSE NEGATIVE on wheelchair sideways fall (legs={legs_mode}, stub={use_stub}): "
        f"{_fmt_metrics(res)}"
    )


@pytest.mark.parametrize("legs_mode", ["visible", "cropped"])
@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_true_fall_wheelchair_or_chair_slump_forward(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    legs_mode: str,
    use_stub: bool,
) -> None:
    """
    True fall #3b: Wheelchair / chair slump fall forward (person starts seated with
    knee_bend=0.85, then pitches forward/out of chair to horizontal). MUST detect fall.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub, stub_prob=0.95)
    seq: list[np.ndarray] = []
    for f_idx in range(1, 170):
        st = f_idx / 2.0
        slump = float(np.clip((st - 22.0) / 8.0, 0.0, 1.0) ** 1.3)
        kpts = make_pose(
            tilt_deg=78.0 * slump,
            knee_bend=0.85 * (1.0 - 0.50 * slump),
            waist_bend_deg=15.0 * slump,
            body_height=220.0,
            cx=320.0,
            ankle_y=420.0,
        )
        if legs_mode == "cropped":
            kpts = _crop_lower_body(kpts, mode="zero")
        seq.append(kpts)

    res = _run_sequence_with_metrics(tr, seq, person_id=107)
    assert len(res["events"]) >= 1, (
        f"FALSE NEGATIVE on wheelchair forward fall (legs={legs_mode}, stub={use_stub}): "
        f"{_fmt_metrics(res)}"
    )


@pytest.mark.parametrize("per_kpt_conf", [0.85, 0.40], ids=["conf_0.85", "conf_0.40"])
@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_true_fall_partial_body_8_keypoints_head_shoulders_one_hip(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    per_kpt_conf: float,
    use_stub: bool,
) -> None:
    """
    True fall #4a: Only head (0..4) + shoulders (5,6) + 1 hip (11) visible (8 valid keypoints).
    At conf=0.85, mean_conf_all=0.400 passes; at realistic partial-occlusion conf=0.40,
    mean_conf_all=0.188 < 0.20 drops EVERY frame as OCCLUDED -> FALSE NEGATIVE!
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub, stub_prob=0.95)
    seq: list[np.ndarray] = []
    for f_idx in range(1, 165):
        st = f_idx / 2.0
        prog = float(np.clip((st - 22.0) / 7.0, 0.0, 1.0) ** 1.3)
        kpts = make_pose(
            tilt_deg=85.0 * prog,
            body_height=260.0,
            conf=per_kpt_conf,
            cx=320.0,
            ankle_y=520.0,
        )
        kpts[[7, 8, 9, 10, 12, 13, 14, 15, 16]] = 0.0
        seq.append(kpts)

    res = _run_sequence_with_metrics(tr, seq, person_id=108)
    assert len(res["events"]) >= 1, (
        f"FALSE NEGATIVE on 8-kpt partial-body fall (conf={per_kpt_conf}, stub={use_stub}): "
        f"{_fmt_metrics(res)}"
    )


@pytest.mark.parametrize("per_kpt_conf", [0.80, 0.50], ids=["conf_0.80", "conf_0.50"])
@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_true_fall_partial_body_6_keypoints_nose_eyes_shoulders_one_hip(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    per_kpt_conf: float,
    use_stub: bool,
) -> None:
    """
    True fall #4b: Only 6 valid keypoints visible (nose 0, eyes 1..2, shoulders 5..6, 1 hip 11).
    At conf=0.80, mean_conf_all=0.282 passes; at solid per-keypoint conf=0.50,
    mean_conf_all=0.176 < 0.20 drops EVERY frame as OCCLUDED -> FALSE NEGATIVE!
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub, stub_prob=0.95)
    seq: list[np.ndarray] = []
    for f_idx in range(1, 165):
        st = f_idx / 2.0
        prog = float(np.clip((st - 22.0) / 7.0, 0.0, 1.0) ** 1.3)
        kpts = make_pose(
            tilt_deg=85.0 * prog,
            body_height=260.0,
            conf=per_kpt_conf,
            cx=320.0,
            ankle_y=520.0,
        )
        kpts[[3, 4, 7, 8, 9, 10, 12, 13, 14, 15, 16]] = 0.0
        seq.append(kpts)

    res = _run_sequence_with_metrics(tr, seq, person_id=109)
    assert len(res["events"]) >= 1, (
        f"FALSE NEGATIVE on 6-kpt partial-body fall (conf={per_kpt_conf}, stub={use_stub}): "
        f"{_fmt_metrics(res)}"
    )


# ==============================================================================
# Group C: Section 2 — Half-Body / Webcam ADL False-Positive Traps (MUST NOT FIRE!)
# ==============================================================================


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fp_trap_desk_webcam_lean_forward_closely_hips_visible(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    use_stub: bool,
) -> None:
    """
    FP trap #1a: Sitting at desk in front of webcam (head/shoulders/arms/hips visible,
    legs off-screen conf=0), leaning forward closely toward screen. MUST NOT trigger alarm.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub, stub_prob=0.95)
    seq: list[np.ndarray] = []
    for f_idx in range(1, 170):
        st = f_idx / 2.0
        lean = float(np.clip((st - 22.0) / 5.0, 0.0, 1.0))
        seq.append(
            _make_front_webcam_upper_body(
                torso_h=150.0,
                shoulder_half_w=65.0 + 25.0 * lean,
                forward_foreshorten=1.0 - 0.55 * lean,
                head_nod_px=20.0 * lean,
                include_hips=True,
            )
        )

    res = _run_sequence_with_metrics(tr, seq, person_id=201)
    assert len(res["events"]) == 0, (
        f"FALSE POSITIVE on desk webcam lean-forward (hips visible, stub={use_stub}): "
        f"{_fmt_metrics(res)}"
    )
    assert PersonStatus.FALL_CONFIRMED not in res["statuses"]


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fp_trap_desk_webcam_lean_forward_closely_hips_cropped(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    use_stub: bool,
) -> None:
    """
    FP trap #1b: Sitting at desk in front of laptop webcam where hips & legs are cropped
    off-screen (only head/shoulders/arms visible, 11 kpts), leaning forward closely to screen
    in ~0.27s. Because `torso_ok=False` and `aspect >= 1.05`, this exposes a critical
    FALSE POSITIVE in BOTH the real BiLSTM AND Anti-ADL filter!
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub, stub_prob=0.95)
    seq: list[np.ndarray] = []
    for f_idx in range(1, 170):
        st = f_idx / 2.0
        lean = float(np.clip((st - 22.0) / 4.0, 0.0, 1.0))
        seq.append(
            _make_front_webcam_upper_body(
                torso_h=150.0,
                shoulder_half_w=65.0 + 30.0 * lean,
                forward_foreshorten=1.0 - 0.55 * lean,
                head_nod_px=25.0 * lean,
                include_hips=False,
            )
        )

    res = _run_sequence_with_metrics(tr, seq, person_id=202)
    assert len(res["events"]) == 0, (
        f"FALSE POSITIVE on desk webcam lean-forward (hips cropped, stub={use_stub}): "
        f"{_fmt_metrics(res)}"
    )
    assert PersonStatus.FALL_CONFIRMED not in res["statuses"]


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fp_trap_desk_webcam_duck_to_grab_item_front_view(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    use_stub: bool,
) -> None:
    """
    FP trap #2a: Sitting at desk in front of webcam (legs off-screen, hips visible),
    ducking forward quickly to grab an item off the desk and sitting back up. MUST NOT fire.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub, stub_prob=0.95)
    seq: list[np.ndarray] = []
    for f_idx in range(1, 170):
        st = f_idx / 2.0
        if st < 22.0:
            p = 0.0
        elif st < 28.0:
            p = (st - 22.0) / 6.0
        elif st < 36.0:
            p = 1.0
        elif st < 44.0:
            p = 1.0 - (st - 36.0) / 8.0
        else:
            p = 0.0
        seq.append(
            _make_front_webcam_upper_body(
                torso_tilt_deg=35.0 * p,
                forward_foreshorten=1.0 - 0.50 * p,
                head_nod_px=45.0 * p,
                arm_reach_desk=p,
                include_hips=True,
            )
        )

    res = _run_sequence_with_metrics(tr, seq, person_id=203)
    assert len(res["events"]) == 0, (
        f"FALSE POSITIVE on front-webcam desk duck/grab (stub={use_stub}): {_fmt_metrics(res)}"
    )


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fp_trap_desk_duck_to_grab_item_side_view_legs_cropped(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    use_stub: bool,
) -> None:
    """
    FP trap #2b: Side-view desk camera (legs cropped under desk, knees & ankles conf=0),
    seated person ducks forward 75 deg quickly to grab an item off desk and returns upright.
    With legs cropped, `leg_ok=False` disables `upright_leg_block_rad`, exposing Anti-ADL FP!
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub, stub_prob=0.95)
    seq: list[np.ndarray] = []
    for f_idx in range(1, 170):
        st = f_idx / 2.0
        if st < 22.0:
            p = 0.0
        elif st < 28.0:
            p = (st - 22.0) / 6.0
        elif st < 38.0:
            p = 1.0
        elif st < 46.0:
            p = 1.0 - (st - 38.0) / 8.0
        else:
            p = 0.0
        kpts = _crop_lower_body(
            make_pose(
                knee_bend=0.85,
                waist_bend_deg=75.0 * p,
                arm_reach_down=0.8 * p,
                body_height=240.0,
                cx=320.0,
                ankle_y=450.0,
            ),
            mode="zero",
        )
        seq.append(kpts)

    res = _run_sequence_with_metrics(tr, seq, person_id=204)
    assert len(res["events"]) == 0, (
        f"FALSE POSITIVE on side-view desk duck/grab (legs cropped, stub={use_stub}): "
        f"{_fmt_metrics(res)}"
    )


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fp_trap_desk_lean_back_in_chair_front_view(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    use_stub: bool,
) -> None:
    """
    FP trap #3a: Front-facing webcam user sitting at desk (legs off-screen) leaning back
    in their office chair. MUST NOT trigger false alarm.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub, stub_prob=0.95)
    seq: list[np.ndarray] = []
    for f_idx in range(1, 170):
        st = f_idx / 2.0
        p = float(np.clip((st - 22.0) / 6.0, 0.0, 1.0))
        seq.append(
            _make_front_webcam_upper_body(
                torso_h=145.0,
                shoulder_half_w=65.0 - 10.0 * p,
                forward_foreshorten=1.0 - 0.35 * p,
                torso_tilt_deg=10.0 * p,
                include_hips=True,
            )
        )

    res = _run_sequence_with_metrics(tr, seq, person_id=205)
    assert len(res["events"]) == 0, (
        f"FALSE POSITIVE on front-webcam chair lean-back (stub={use_stub}): {_fmt_metrics(res)}"
    )


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fp_trap_desk_recline_in_chair_side_view_legs_cropped(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    use_stub: bool,
) -> None:
    """
    FP trap #3b: Side-view office desk (legs cropped under desk), person leans back rapidly
    to 55 deg in a reclining chair and stays reclined. MUST NOT trigger false alarm.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub, stub_prob=0.95)
    seq: list[np.ndarray] = []
    for f_idx in range(1, 170):
        st = f_idx / 2.0
        p = float(np.clip((st - 22.0) / 6.0, 0.0, 1.0))
        kpts = _crop_lower_body(
            make_pose(
                knee_bend=0.85,
                waist_bend_deg=-55.0 * p,
                body_height=240.0,
                cx=360.0,
                ankle_y=450.0,
            ),
            mode="zero",
        )
        seq.append(kpts)

    res = _run_sequence_with_metrics(tr, seq, person_id=206)
    assert len(res["events"]) == 0, (
        f"FALSE POSITIVE on side-view chair recline -55deg (legs cropped, stub={use_stub}): "
        f"{_fmt_metrics(res)}"
    )


@pytest.mark.parametrize("include_hips", [True, False], ids=["hips_visible", "hips_cropped"])
@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fp_trap_desk_stretch_arms_sideways(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    include_hips: bool,
    use_stub: bool,
) -> None:
    """
    FP trap #4: Sitting at desk in front of webcam (legs off-screen), stretching both arms
    wide sideways (aspect jumps from ~0.72 -> 2.06 with hips, or ~1.0 -> 5.0 without hips).
    MUST NOT trigger false alarm.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub, stub_prob=0.95)
    seq: list[np.ndarray] = []
    for f_idx in range(1, 170):
        st = f_idx / 2.0
        if st < 22.0:
            p = 0.0
        elif st < 27.0:
            p = (st - 22.0) / 5.0
        elif st < 38.0:
            p = 1.0
        elif st < 45.0:
            p = 1.0 - (st - 38.0) / 7.0
        else:
            p = 0.0
        seq.append(
            _make_front_webcam_upper_body(
                arm_spread=p,
                include_hips=include_hips,
            )
        )

    res = _run_sequence_with_metrics(tr, seq, person_id=207)
    assert len(res["events"]) == 0, (
        f"FALSE POSITIVE on desk arm-stretch (hips={include_hips}, stub={use_stub}): "
        f"{_fmt_metrics(res)}"
    )


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fp_trap_standing_close_to_webcam_turn_sideways(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    use_stub: bool,
) -> None:
    """
    FP trap #5: Person standing close to webcam (cropped at waist, legs off-screen)
    turning sideways quickly (yaw 0 -> 85 deg + slight lateral shift). MUST NOT fire.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub, stub_prob=0.95)
    seq: list[np.ndarray] = []
    for f_idx in range(1, 170):
        st = f_idx / 2.0
        p = float(np.clip((st - 22.0) / 5.0, 0.0, 1.0))
        seq.append(
            _make_front_webcam_upper_body(
                cx=320.0 + 30.0 * p,
                torso_h=180.0,
                shoulder_half_w=75.0,
                turn_yaw_deg=85.0 * p,
                torso_tilt_deg=12.0 * p,
                include_hips=True,
            )
        )

    res = _run_sequence_with_metrics(tr, seq, person_id=208)
    assert len(res["events"]) == 0, (
        f"FALSE POSITIVE on standing cropped-waist turn sideways (stub={use_stub}): "
        f"{_fmt_metrics(res)}"
    )


@pytest.mark.parametrize("include_hips", [True, False], ids=["hips_visible", "hips_cropped"])
@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fp_trap_standing_close_to_webcam_nod_down_quickly(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    include_hips: bool,
    use_stub: bool,
) -> None:
    """
    FP trap #6: Person standing close to webcam (cropped at waist) nodding head down
    quickly (head drops 75-80px in 0.27s and returns). MUST NOT trigger false alarm.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub, stub_prob=0.95)
    seq: list[np.ndarray] = []
    for f_idx in range(1, 170):
        st = f_idx / 2.0
        if st < 22.0:
            p = 0.0
        elif st < 26.0:
            p = (st - 22.0) / 4.0
        elif st < 36.0:
            p = 1.0
        elif st < 44.0:
            p = 1.0 - (st - 36.0) / 8.0
        else:
            p = 0.0
        seq.append(
            _make_front_webcam_upper_body(
                torso_h=180.0,
                shoulder_half_w=75.0,
                head_nod_px=80.0 * p,
                forward_foreshorten=1.0 - 0.30 * p,
                include_hips=include_hips,
            )
        )

    res = _run_sequence_with_metrics(tr, seq, person_id=209)
    assert len(res["events"]) == 0, (
        f"FALSE POSITIVE on standing cropped-waist quick nod (hips={include_hips}, stub={use_stub}): "
        f"{_fmt_metrics(res)}"
    )
