"""
Swarm Missed-Fall (False Negative) Adversarial & Regression Test Suite.

Covers real fall scenarios across directions, camera geometries, occlusions, framerates,
early-stream warmup, ByteTrack ID switches, motion-blur detection gaps, multi-person scenes,
alert re-arm after recovery, and per-person Telegram cooldown isolation.

All tests assert CORRECT detection behavior (no xfail). Failures expose real missed-fall bugs.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from anti_adl import FallConfirmationEvent, MultiPersonFallTracker, PersonStatus
from config import SystemConfig, TelegramConfig
from features import WindowKinematics, extract_frame_sample
from main import FallDetectionEngine
from model import FallBiLSTMClassifier
from telegram_alert import TelegramAlertService

from conftest import (
    StubBiLSTMClassifier,
    bbox_from_kpts,
    make_pose,
    run_single_person_sequence,
)


# ==============================================================================
# Helpers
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
    x = kpts[vis, 0]
    y = kpts[vis, 1]
    return np.array(
        [float(x.min()) - pad, float(y.min()) - pad, float(x.max()) + pad, float(y.max()) + pad],
        dtype=np.float32,
    )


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
    """Build an articulated 17-keypoint COCO skeleton in pixel coordinates."""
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


def _make_3d_axial_pose(
    prog: float,
    yaw_deg: float = 0.0,
    toward: bool = False,
    conf: float = 0.92,
) -> np.ndarray:
    """3D pinhole projection of a person falling directly toward or away from camera."""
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


def _make_topdown_pose(prog: float, dir_angle_deg: float = 90.0) -> np.ndarray:
    """
    Physically continuous overhead CCTV projection (~70 deg camera pitch):
    standing body has slight -y foreshortening and pitches smoothly 0 -> 85 deg along
    azimuth `dir_angle_deg` without discontinuous antipodal vector flips at 180 deg.
    """
    az = np.deg2rad(dir_angle_deg)
    pitch = np.deg2rad(85.0 * prog)
    vec = np.array([0.0, -0.35], dtype=np.float32) * float(np.cos(pitch)) + np.array(
        [np.sin(az), -np.cos(az)], dtype=np.float32
    ) * float(np.sin(pitch))
    n = np.array([np.cos(az), np.sin(az)], dtype=np.float32)

    ank = np.array([320.0, 300.0], dtype=np.float32)
    hip = ank + vec * 72.0
    knee = ank + vec * 36.0
    sh = hip + vec * 68.0
    hd = sh + vec * 28.0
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
    """Front-facing webcam upper-body COCO-17 skeleton (legs always off-screen)."""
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


# ==============================================================================
# 1. Core Fall Directions (Forward, Backward, Sideways) & Slip / Fainting
# ==============================================================================


@pytest.mark.parametrize(
    "direction,tilt_sign,waist_add",
    [
        ("forward", 1.0, 12.0),
        ("backward", -1.0, 0.0),
        ("sideways_right", 1.0, 0.0),
        ("sideways_left", -1.0, 0.0),
    ],
)
@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fall_forward_backward_sideways(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    direction: str,
    tilt_sign: float,
    waist_add: float,
    use_stub: bool,
) -> None:
    """Rapid forward, backward, and sideways falls must all be confirmed."""
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = []
    for f_idx in range(1, 165):
        s = f_idx / 2.0
        prog = float(np.clip((s - 22.0) / 7.5, 0.0, 1.0) ** 1.35)
        seq.append(
            make_pose(
                tilt_deg=tilt_sign * 84.0 * prog,
                waist_bend_deg=tilt_sign * waist_add * prog,
                cx=320.0 + tilt_sign * 20.0 * prog,
            )
        )
    res = run_single_person_sequence(tr, seq, person_id=1)
    assert len(res["events"]) == 1, (
        f"Missed {direction} fall (stub={use_stub}): max_prob={res['max_prob']:.3f}"
    )


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_slip_and_fall_feet_shoot_forward(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    use_stub: bool,
) -> None:
    """Wet-floor slip: feet shoot forward, hips drop straight down, back hits floor."""
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = []
    for f_idx in range(1, 170):
        s = f_idx / 2.0
        p = float(np.clip((s - 22.0) / 6.0, 0.0, 1.0) ** 1.3)
        ank_l = (315.0 + 95.0 * p, 420.0 - 15.0 * float(np.sin(np.pi * p)))
        ank_r = (325.0 + 95.0 * p, 420.0 - 15.0 * float(np.sin(np.pi * p)))
        knee_l = (315.0 + 48.0 * p, 372.0 + 38.0 * p)
        knee_r = (325.0 + 48.0 * p, 372.0 + 38.0 * p)
        hip = (320.0 - 5.0 * p, 324.0 + 90.0 * p)
        ang = np.deg2rad(82.0 * p)
        sh = (hip[0] - 66.0 * float(np.sin(ang)), hip[1] - 66.0 * float(np.cos(ang)))
        hd = (sh[0] - 28.0 * float(np.sin(ang)), sh[1] - 28.0 * float(np.cos(ang)))
        seq.append(_make_articulated_pose(ank_l, ank_r, knee_l, knee_r, hip, sh, hd))
    res = run_single_person_sequence(tr, seq, person_id=2)
    assert len(res["events"]) == 1, f"Missed slip-and-fall (stub={use_stub}): max_prob={res['max_prob']:.3f}"


@pytest.mark.parametrize("duration_sec", [0.95, 1.15], ids=["faint_0.95s", "faint_1.15s"])
@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fainting_collapse_knees_buckle_slower_1s(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    duration_sec: float,
    use_stub: bool,
) -> None:
    """Syncope / fainting collapse (~1s): knees buckle first, then torso collapses to floor."""
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = []
    for f_idx in range(1, 200):
        t = f_idx / 30.0
        p = float(np.clip((t - 1.5) / duration_sec, 0.0, 1.0))
        kb = min(1.0, p * 1.6) * (1.0 - 0.5 * max(0.0, (p - 0.5) / 0.5))
        tilt = 84.0 * (max(0.0, (p - 0.15) / 0.85) ** 1.2)
        seq.append(make_pose(tilt_deg=tilt, knee_bend=kb, cx=320.0))
    res = run_single_person_sequence(tr, seq, person_id=3)
    assert len(res["events"]) == 1, (
        f"Missed fainting collapse ({duration_sec}s, stub={use_stub}): max_prob={res['max_prob']:.3f}"
    )


# ==============================================================================
# 2. 3D Axial / Foreshortened Falls (Toward & Away From Camera)
# ==============================================================================


@pytest.mark.parametrize(
    "toward,yaw_deg",
    [
        (True, 0.0),
        (True, 35.0),
        (False, 15.0),
        (False, 35.0),
    ],
    ids=["toward_yaw0", "toward_yaw35", "away_yaw15", "away_yaw35"],
)
@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_3d_axial_falls_toward_and_away_from_camera(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    toward: bool,
    yaw_deg: float,
    use_stub: bool,
) -> None:
    """3D pinhole foreshortened falls toward and away from camera must be confirmed."""
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = [
        _make_3d_axial_pose(
            float(np.clip((f / 2.0 - 22.0) / 7.0, 0.0, 1.0) ** 1.3),
            yaw_deg=yaw_deg,
            toward=toward,
        )
        for f in range(1, 165)
    ]
    res = run_single_person_sequence(tr, seq, person_id=4)
    assert len(res["events"]) == 1, (
        f"Missed 3D axial fall (toward={toward}, yaw={yaw_deg}, stub={use_stub}): "
        f"max_prob={res['max_prob']:.3f}"
    )


def test_3d_pure_axial_away_yaw0_not_rejected_by_horizontal_gate(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
) -> None:
    """
    Pure 3D axial fall directly away from camera (yaw=0 deg): standing height collapses to
    ~40.6% (h/ref_h=0.406 <= 0.55), aspect rises to ~1.29 (>= 1.05), rapid kinematics pass,
    and torso_dy * (h/ref_h) = 0.102 << 0.22. Anti-ADL horizontal posture gate must confirm it.
    """
    tr = _make_tracker(classifier, system_config, use_stub=True, stub_prob=0.95)
    seq = [
        _make_3d_axial_pose(
            float(np.clip((f / 2.0 - 22.0) / 7.0, 0.0, 1.0) ** 1.3),
            yaw_deg=0.0,
            toward=False,
        )
        for f in range(1, 165)
    ]
    res = run_single_person_sequence(tr, seq, person_id=5)
    end_s = extract_frame_sample(seq[-1])
    ref_h = res["track"].ref_standing_h_px if res["track"] else None
    assert len(res["events"]) == 1, (
        f"MISSED pure axial away (yaw=0) fall! end(asp={end_s.aspect:.2f}, "
        f"tdy={end_s.torso_dy:.3f}, h={end_s.h_px:.1f}, ref_h={ref_h})"
    )


# ==============================================================================
# 3. Fall From Chair & Fall From Bed
# ==============================================================================


@pytest.mark.parametrize("direction", ["forward", "backward", "sideways"])
@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fall_from_chair_articulated_seated(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    direction: str,
    use_stub: bool,
) -> None:
    """Seated person falling forward, backward, or sideways out of a chair onto the floor."""
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = []
    for f_idx in range(1, 175):
        s = f_idx / 2.0
        p = float(np.clip((s - 22.0) / 7.0, 0.0, 1.0) ** 1.3)
        if direction == "backward":
            ank_l = (370.0 - 10.0 * p, 420.0 - 20.0 * p)
            ank_r = (378.0 - 10.0 * p, 420.0 - 20.0 * p)
            knee_l = (365.0 - 20.0 * p, 365.0 + 35.0 * p)
            knee_r = (373.0 - 20.0 * p, 365.0 + 35.0 * p)
            hip = (320.0 - 25.0 * p, 360.0 + 50.0 * p)
            ang = np.deg2rad(82.0 * p)
            sh = (hip[0] - 66.0 * float(np.sin(ang)), hip[1] - 66.0 * float(np.cos(ang)))
            hd = (sh[0] - 28.0 * float(np.sin(ang)), sh[1] - 28.0 * float(np.cos(ang)))
            seq.append(_make_articulated_pose(ank_l, ank_r, knee_l, knee_r, hip, sh, hd))
        elif direction == "forward":
            ank_l = (340.0 - 15.0 * p, 420.0)
            ank_r = (348.0 - 15.0 * p, 420.0)
            knee_l = (360.0 + 15.0 * p, 365.0 + 48.0 * p)
            knee_r = (368.0 + 15.0 * p, 365.0 + 48.0 * p)
            hip = (320.0 + 40.0 * p, 360.0 + 48.0 * p)
            ang = np.deg2rad(84.0 * p)
            sh = (hip[0] + 66.0 * float(np.sin(ang)), hip[1] - 66.0 * float(np.cos(ang)))
            hd = (sh[0] + 28.0 * float(np.sin(ang)), sh[1] - 28.0 * float(np.cos(ang)))
            seq.append(_make_articulated_pose(ank_l, ank_r, knee_l, knee_r, hip, sh, hd))
        else:
            seq.append(
                make_pose(
                    tilt_deg=85.0 * p,
                    knee_bend=0.85 * (1.0 - 0.5 * p),
                    cx=320.0 + 30.0 * p,
                    ankle_y=420.0,
                )
            )
    res = run_single_person_sequence(tr, seq, person_id=6)
    assert len(res["events"]) == 1, (
        f"Missed chair {direction} fall (stub={use_stub}): max_prob={res['max_prob']:.3f}"
    )


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fall_from_bed_sitting_on_edge(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    use_stub: bool,
) -> None:
    """Person sitting on elevated edge of a bed falls off onto the floor below."""
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = []
    for f_idx in range(1, 180):
        t = f_idx / 30.0
        p = float(np.clip((t - 1.5) / 0.45, 0.0, 1.0) ** 1.3)
        seq.append(
            make_pose(
                tilt_deg=85.0 * p,
                knee_bend=0.85 * (1.0 - 0.7 * p),
                cx=300.0 + 40.0 * p,
                ankle_y=360.0 + 60.0 * p,
            )
        )
    res = run_single_person_sequence(tr, seq, person_id=7)
    assert len(res["events"]) == 1, (
        f"Missed fall from bed edge (sitting, stub={use_stub}): max_prob={res['max_prob']:.3f}"
    )


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fall_from_bed_lying_tumble_off_edge_to_floor(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    use_stub: bool,
) -> None:
    """
    Patient lying horizontally on an elevated bed (y=280) rolls off the edge and tumbles
    rapidly downward onto the floor (+140px drop in 0.50s, real BiLSTM fires ~0.955).
    Unlike rolling laterally IN bed (dy ~ 0), both upper body and pelvis plummet downward.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = []
    for f_idx in range(1, 180):
        t = f_idx / 30.0
        p = float(np.clip((t - 1.5) / 0.50, 0.0, 1.0))
        tumble_deg = 85.0 - 30.0 * float(np.sin(np.pi * p))
        seq.append(
            make_pose(
                tilt_deg=tumble_deg,
                cx=260.0 + 50.0 * p,
                ankle_y=280.0 + 140.0 * (p ** 1.5),
            )
        )
    res = run_single_person_sequence(tr, seq, person_id=8)
    assert len(res["events"]) == 1, (
        f"MISSED fall from bed (lying tumble off edge, stub={use_stub}): "
        f"max_prob={res['max_prob']:.3f}, end_status={res['statuses'][-1]}"
    )


# ==============================================================================
# 4. Occlusion, Half-Body / Webcam, Curled-Up, Sitting-Against-Wall, Partial-Frame, Small Person
# ==============================================================================


@pytest.mark.parametrize("occ_mode", ["conf_0.05", "zero_cropped"])
@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fall_with_legs_occluded_behind_furniture(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    occ_mode: str,
    use_stub: bool,
) -> None:
    """Fall where knees & ankles are hidden behind a table/sofa/bed must be confirmed."""
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = []
    for f_idx in range(1, 165):
        s = f_idx / 2.0
        p = float(np.clip((s - 22.0) / 7.0, 0.0, 1.0) ** 1.3)
        k = make_pose(tilt_deg=85.0 * p, body_height=240.0, cx=320.0, ankle_y=480.0)
        if occ_mode == "conf_0.05":
            k[13:17, 2] = 0.05
        else:
            k[13:17] = 0.0
        seq.append(k)
    res = _run_visible_seq(tr, seq, person_id=9)
    assert len(res["events"]) == 1, (
        f"Missed legs-occluded fall ({occ_mode}, stub={use_stub}): max_prob={res['max_prob']:.3f}"
    )


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_half_body_webcam_waist_up_sideways_fall(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    use_stub: bool,
) -> None:
    """Front webcam waist-up framing (hips visible, legs cropped) rapid sideways fall."""
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = []
    for f_idx in range(1, 165):
        s = f_idx / 2.0
        p = float(np.clip((s - 22.0) / 7.0, 0.0, 1.0) ** 1.3)
        seq.append(
            _make_webcam_upper_body(
                cx=320.0 + 40.0 * p,
                hip_y=420.0 + 30.0 * p,
                torso_tilt_deg=82.0 * p,
                include_hips=True,
            )
        )
    res = _run_visible_seq(tr, seq, person_id=10)
    assert len(res["events"]) == 1, (
        f"Missed waist-up webcam fall (stub={use_stub}): max_prob={res['max_prob']:.3f}"
    )


def test_half_body_webcam_chest_up_no_hips_sideways_fall(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
) -> None:
    """
    Laptop webcam chest-up framing (hips off-screen, `torso_ok=False`) rapid sideways fall
    (shoulders & head tilt 0 -> 82 deg rapidly, core_vel ~ 0.265).
    Anti-ADL must confirm when BiLSTM fires high (not reject due to aspect shrinking 1.0 -> 0.41).
    """
    tr = _make_tracker(classifier, system_config, use_stub=True, stub_prob=0.95)
    seq = []
    for f_idx in range(1, 170):
        s = f_idx / 2.0
        p = float(np.clip((s - 22.0) / 7.0, 0.0, 1.0) ** 1.3)
        seq.append(
            _make_webcam_upper_body(
                cx=320.0 + 50.0 * p,
                hip_y=440.0 + 40.0 * p,
                torso_tilt_deg=82.0 * p,
                include_hips=False,
            )
        )
    res = _run_visible_seq(tr, seq, person_id=11)
    end_s = extract_frame_sample(seq[-1])
    assert len(res["events"]) == 1, (
        f"MISSED chest-up webcam sideways fall (no hips)! "
        f"end(asp={end_s.aspect:.2f}, sh_ang={end_s.sh_line_angle:.2f}, "
        f"head_sh_ang={end_s.head_sh_angle:.2f}, status={res['end_status']})"
    )


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fall_ending_curled_up_fetal_position(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    use_stub: bool,
) -> None:
    """Person falls rapidly and ends curled up in fetal position on the floor."""
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = []
    for f_idx in range(1, 175):
        s = f_idx / 2.0
        p = float(np.clip((s - 22.0) / 7.0, 0.0, 1.0) ** 1.3)
        ank_l = (320.0 + 45.0 * p, 420.0)
        ank_r = (328.0 + 42.0 * p, 420.0 - 4.0 * p)
        knee_l = (318.0 + 78.0 * p, 372.0 + 28.0 * p)
        knee_r = (326.0 + 75.0 * p, 372.0 + 24.0 * p)
        hip = (320.0 + 20.0 * p, 324.0 + 82.0 * p)
        sh = (320.0 + 68.0 * p, 258.0 + 115.0 * p)
        hd = (320.0 + 90.0 * p, 230.0 + 150.0 * p)
        seq.append(_make_articulated_pose(ank_l, ank_r, knee_l, knee_r, hip, sh, hd))
    res = run_single_person_sequence(tr, seq, person_id=12)
    assert len(res["events"]) == 1, (
        f"Missed curled-up fetal fall (stub={use_stub}): max_prob={res['max_prob']:.3f}"
    )


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fall_ending_slumped_sitting_against_wall(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    use_stub: bool,
) -> None:
    """Person slips/falls backward and lands slumped on the floor sitting against a wall (~50 deg)."""
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = []
    for f_idx in range(1, 175):
        s = f_idx / 2.0
        p = float(np.clip((s - 22.0) / 7.0, 0.0, 1.0) ** 1.3)
        ank_l = (315.0 + 95.0 * p, 420.0)
        ank_r = (325.0 + 90.0 * p, 420.0)
        knee_l = (315.0 + 50.0 * p, 372.0 + 40.0 * p)
        knee_r = (325.0 + 48.0 * p, 372.0 + 40.0 * p)
        hip = (320.0 - 10.0 * p, 324.0 + 88.0 * p)
        ang = np.deg2rad(50.0 * p)
        sh = (hip[0] - 66.0 * float(np.sin(ang)), hip[1] - 66.0 * float(np.cos(ang)))
        hd = (sh[0] - 28.0 * float(np.sin(ang)), sh[1] - 28.0 * float(np.cos(ang)))
        seq.append(_make_articulated_pose(ank_l, ank_r, knee_l, knee_r, hip, sh, hd))
    res = run_single_person_sequence(tr, seq, person_id=13)
    assert len(res["events"]) == 1, (
        f"Missed fall ending slumped against wall (stub={use_stub}): max_prob={res['max_prob']:.3f}"
    )


@pytest.mark.parametrize("edge", ["right_edge", "left_edge"])
@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fall_partly_out_of_frame(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    edge: str,
    use_stub: bool,
) -> None:
    """Person falls near frame border so head/shoulders exit out of frame on impact."""
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = []
    for f_idx in range(1, 165):
        s = f_idx / 2.0
        p = float(np.clip((s - 22.0) / 7.0, 0.0, 1.0) ** 1.3)
        if edge == "right_edge":
            k = make_pose(tilt_deg=85.0 * p, body_height=220.0, cx=540.0, ankle_y=420.0)
            k[k[:, 0] > 640.0] = 0.0
        else:
            k = make_pose(tilt_deg=-85.0 * p, body_height=220.0, cx=90.0, ankle_y=420.0)
            k[k[:, 0] <= 0.0] = 0.0
        seq.append(k)
    res = _run_visible_seq(tr, seq, person_id=14)
    assert len(res["events"]) == 1, (
        f"Missed fall partly out of frame ({edge}, stub={use_stub}): max_prob={res['max_prob']:.3f}"
    )


@pytest.mark.parametrize("body_height", [45.0, 24.0], ids=["distant_45px", "very_distant_24px"])
@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fall_small_distant_person(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    body_height: float,
    use_stub: bool,
) -> None:
    """Small/distant person in wide CCTV view must still be detected when falling."""
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = [
        make_pose(
            tilt_deg=85.0 * float(np.clip((f / 2.0 - 22.0) / 7.0, 0.0, 1.0) ** 1.3),
            body_height=body_height,
            cx=320.0,
            ankle_y=200.0,
        )
        for f in range(1, 165)
    ]
    res = run_single_person_sequence(tr, seq, person_id=15)
    assert len(res["events"]) == 1, (
        f"Missed small/distant person fall (h={body_height}px, stub={use_stub}): "
        f"max_prob={res['max_prob']:.3f}"
    )


# ==============================================================================
# 5. Top-Down / Overhead CCTV Camera
# ==============================================================================


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_top_down_camera_lateral_fall(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    use_stub: bool,
) -> None:
    """Top-down CCTV camera fall stretching horizontally across image (dir=90 deg)."""
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = [
        _make_topdown_pose(
            float(np.clip((f / 2.0 - 22.0) / 7.0, 0.0, 1.0) ** 1.3),
            dir_angle_deg=90.0,
        )
        for f in range(1, 165)
    ]
    res = run_single_person_sequence(tr, seq, person_id=16)
    assert len(res["events"]) == 1, (
        f"Missed top-down lateral fall (stub={use_stub}): max_prob={res['max_prob']:.3f}"
    )


@pytest.mark.parametrize("dir_deg", [180.0, 145.0], ids=["downward_180deg", "diagonal_145deg"])
@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_top_down_camera_radial_downward_inverted_fall(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    dir_deg: float,
    use_stub: bool,
) -> None:
    """
    Top-down / high-angle CCTV fall directed toward the bottom of the image (head ends BELOW
    hips: torso_angle=2.53..3.14 rad, torso_dy=-0.40, legs inverted, real BiLSTM fires 0.974-0.998).
    Must NOT be rejected solely because image-plane aspect < 0.78 when torso is completely inverted.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = [
        _make_topdown_pose(
            float(np.clip((f / 2.0 - 22.0) / 7.0, 0.0, 1.0) ** 1.3),
            dir_angle_deg=dir_deg,
        )
        for f in range(1, 165)
    ]
    res = run_single_person_sequence(tr, seq, person_id=17)
    end_s = extract_frame_sample(seq[-1])
    assert len(res["events"]) == 1, (
        f"MISSED top-down radial fall dir={dir_deg}deg (stub={use_stub})! "
        f"max_prob={res['max_prob']:.3f}, end(asp={end_s.aspect:.2f}, "
        f"ta={end_s.torso_angle:.2f} rad, tdy={end_s.torso_dy:.2f}, leg_ang={end_s.leg_angle:.2f})"
    )


# ==============================================================================
# 6. Multi-FPS Timelines (10 / 15 / 24 / 60 FPS) & Very Early Stream Falls
# ==============================================================================


@pytest.mark.parametrize("fps", [15.0, 24.0, 60.0], ids=["15fps", "24fps", "60fps"])
@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fall_at_15_24_60_fps(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    fps: float,
    use_stub: bool,
) -> None:
    """Standard 0.50s physical fall must be confirmed at 15, 24, and 60 FPS."""
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    n_frames = int(5.5 * fps)
    seq = [
        make_pose(
            tilt_deg=85.0 * float(np.clip((f / fps - 1.5) / 0.50, 0.0, 1.0) ** 1.35),
            cx=320.0,
        )
        for f in range(1, n_frames + 1)
    ]
    res = run_single_person_sequence(tr, seq, person_id=18, fps=fps)
    assert len(res["events"]) == 1, (
        f"Missed fall at {fps:.0f} FPS (stub={use_stub}): max_prob={res['max_prob']:.3f}"
    )


@pytest.mark.parametrize(
    "scenario,dur_sec,knee_bend0",
    [
        ("rapid_0.50s", 0.50, 0.0),
        ("rapid_0.40s", 0.40, 0.0),
        ("chair_0.55s", 0.55, 0.85),
    ],
)
def test_fall_at_10_fps_real_bilstm(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    scenario: str,
    dur_sec: float,
    knee_bend0: float,
) -> None:
    """
    Low-framerate 10 FPS CCTV stream: a real 0.40-0.55s fall must still be detected by the
    real BiLSTM without losing half the already-scarce frames to hardcoded stride=2 (5 Hz).
    """
    tr = _make_tracker(classifier, system_config, use_stub=False)
    fps = 10.0
    seq = []
    for f in range(1, 70):
        t = f / fps
        p = float(np.clip((t - 2.0) / dur_sec, 0.0, 1.0) ** 1.3)
        seq.append(
            make_pose(
                tilt_deg=85.0 * p,
                knee_bend=knee_bend0 * (1.0 - 0.5 * p),
                cx=320.0,
            )
        )
    res = run_single_person_sequence(tr, seq, person_id=19, fps=fps)
    assert len(res["events"]) == 1, (
        f"MISSED 10 FPS fall ({scenario})! max_prob={res['max_prob']:.3f}, "
        f"end_status={res['statuses'][-1]}"
    )


@pytest.mark.parametrize("start_step", [8.0, 4.0], ids=["right_after_warmup_8", "during_warmup_4"])
@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fall_very_early_in_stream_after_warmup_8(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    start_step: float,
    use_stub: bool,
) -> None:
    """Falls starting right after warmup=8 steps (or even during warmup at step 4) must confirm."""
    assert system_config.bilstm.min_warmup_steps == 8
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = [
        make_pose(
            tilt_deg=85.0 * float(np.clip((f / 2.0 - start_step) / 7.0, 0.0, 1.0) ** 1.3),
            cx=320.0,
        )
        for f in range(1, 120)
    ]
    res = run_single_person_sequence(tr, seq, person_id=20)
    assert len(res["events"]) == 1, (
        f"Missed early fall (start_step={start_step}, stub={use_stub}): max_prob={res['max_prob']:.3f}"
    )


# ==============================================================================
# 7. ID Switch During Fall & Motion-Blur Detection Gaps (0.3s - 3.4s)
# ==============================================================================


@pytest.mark.parametrize(
    "switch_name,switch_f,gap_f,dx_shift",
    [
        ("mid_descent_no_gap", 54, 0, 0.0),
        ("mid_descent_lateral_lunge", 56, 4, 90.0),
        ("during_verifying_post_impact", 68, 0, 15.0),
        ("at_impact_with_0.4s_gap_lunge", 60, 12, 110.0),
    ],
)
@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_id_switch_during_fall_preserves_detection_and_canonical_id(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    switch_name: str,
    switch_f: int,
    gap_f: int,
    dx_shift: float,
    use_stub: bool,
) -> None:
    """ByteTrack ID switch mid-fall or during post-impact verification must relink cleanly."""
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    fps = 30.0
    events: list[FallConfirmationEvent] = []
    for f in range(1, 160):
        t = f / fps
        if switch_f <= f < switch_f + gap_f:
            tr.process_detections(
                np.empty((0,), dtype=np.int64),
                np.empty((0, 4), dtype=np.float32),
                np.empty((0, 17, 3), dtype=np.float32),
                now_mono=t,
                now_wall=1700000000.0 + t,
            )
            continue
        s = f / 2.0
        prog = float(np.clip((s - 24.0) / 8.0, 0.0, 1.0) ** 1.35)
        k = make_pose(tilt_deg=85.0 * prog, cx=320.0 + dx_shift * prog)
        raw_id = 7 if f < switch_f else 42
        _, ev = tr.process_detections(
            np.array([raw_id], dtype=np.int64),
            bbox_from_kpts(k)[None, :],
            k[None, :, :],
            now_mono=t,
            now_wall=1700000000.0 + t,
        )
        events.extend(ev)

    assert len(events) == 1, f"Missed fall under ID switch ({switch_name}, stub={use_stub})"
    assert events[0].person_id == 7, f"Expected canonical ID #7, got #{events[0].person_id}"


@pytest.mark.parametrize("gap_sec", [0.3, 0.6, 1.2, 2.5, 3.4])
@pytest.mark.parametrize("gap_mode", ["same_id_missing", "same_id_occluded_blur"])
def test_motion_blur_detection_gap_same_id_reappearance_on_floor(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    gap_sec: float,
    gap_mode: str,
) -> None:
    """0.3-3.4s motion-blur gap (missing dets or low-conf occluded frames) then floor reappearance."""
    tr = _make_tracker(classifier, system_config, use_stub=False)
    fps = 30.0
    f = 0
    events: list[FallConfirmationEvent] = []

    for _ in range(44):
        f += 1
        k = make_pose(tilt_deg=0.0, cx=320.0, ankle_y=420.0)
        tr.process_detections(
            np.array([1], dtype=np.int64),
            bbox_from_kpts(k)[None, :],
            k[None, :, :],
            now_mono=f / fps,
            now_wall=1700000000.0 + f / fps,
        )
    # 10 onset frames (0.33s) tilting 0 -> 60 deg
    for j in range(1, 11):
        f += 1
        k = make_pose(tilt_deg=60.0 * (j / 10.0), cx=320.0, ankle_y=420.0)
        _, ev = tr.process_detections(
            np.array([1], dtype=np.int64),
            bbox_from_kpts(k)[None, :],
            k[None, :, :],
            now_mono=f / fps,
            now_wall=1700000000.0 + f / fps,
        )
        events.extend(ev)
    # Blur gap
    for _ in range(int(round(gap_sec * fps))):
        f += 1
        if gap_mode == "same_id_occluded_blur":
            k = make_pose(tilt_deg=70.0, conf=0.10, cx=320.0, ankle_y=420.0)
            tr.process_detections(
                np.array([1], dtype=np.int64),
                bbox_from_kpts(k)[None, :],
                k[None, :, :],
                now_mono=f / fps,
                now_wall=1700000000.0 + f / fps,
            )
        else:
            tr.process_detections(
                np.empty((0,), dtype=np.int64),
                np.empty((0, 4), dtype=np.float32),
                np.empty((0, 17, 3), dtype=np.float32),
                now_mono=f / fps,
                now_wall=1700000000.0 + f / fps,
            )
    # Reappear collapsed flat on floor
    for _ in range(50):
        f += 1
        k = make_pose(tilt_deg=85.0, cx=320.0, ankle_y=420.0)
        _, ev = tr.process_detections(
            np.array([1], dtype=np.int64),
            bbox_from_kpts(k)[None, :],
            k[None, :, :],
            now_mono=f / fps,
            now_wall=1700000000.0 + f / fps,
        )
        events.extend(ev)

    assert len(events) == 1, f"Missed fall after {gap_sec}s {gap_mode} gap"


@pytest.mark.parametrize("gap_sec", [1.2, 2.5, 3.4], ids=["gap_1.2s", "gap_2.5s", "gap_3.4s"])
def test_motion_blur_switched_id_gap_when_already_tilted_65deg_before_vanishing(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    gap_sec: float,
) -> None:
    """
    Person actively falls to 65 deg (real BiLSTM p=0.83, consecutive_pos_windows=2, one tick
    before verifying_post_impact), vanishes into motion blur for 1.2-3.4s (<= blur_fall_relink_seconds=3.5),
    and reappears flat on the floor (85 deg) under a new ByteTrack ID (#42).
    Path B blur-fall recovery MUST relink and confirm (not reject because old_cy was already
    lowered so remaining dy_down < 0.18 * old_ref_scale).
    """
    tr = _make_tracker(classifier, system_config, use_stub=False)
    fps = 30.0
    f = 0
    events: list[FallConfirmationEvent] = []

    for _ in range(44):
        f += 1
        k = make_pose(tilt_deg=0.0, cx=320.0, ankle_y=420.0)
        tr.process_detections(
            np.array([1], dtype=np.int64),
            bbox_from_kpts(k)[None, :],
            k[None, :, :],
            now_mono=f / fps,
            now_wall=1700000000.0 + f / fps,
        )
    # 12 onset frames tilting 0 -> 65 deg (real BiLSTM reaches p~0.83, consec=2)
    for j in range(1, 13):
        f += 1
        k = make_pose(tilt_deg=65.0 * (j / 12.0), cx=320.0, ankle_y=420.0)
        _, ev = tr.process_detections(
            np.array([1], dtype=np.int64),
            bbox_from_kpts(k)[None, :],
            k[None, :, :],
            now_mono=f / fps,
            now_wall=1700000000.0 + f / fps,
        )
        events.extend(ev)

    pre = tr.tracks[1]
    assert pre.last_prob >= tr.threshold and pre.consecutive_pos_windows >= 1

    for _ in range(int(round(gap_sec * fps))):
        f += 1
        tr.process_detections(
            np.empty((0,), dtype=np.int64),
            np.empty((0, 4), dtype=np.float32),
            np.empty((0, 17, 3), dtype=np.float32),
            now_mono=f / fps,
            now_wall=1700000000.0 + f / fps,
        )
    # Reappear flat on floor under new tracker ID=42
    for _ in range(50):
        f += 1
        k = make_pose(tilt_deg=85.0, cx=320.0, ankle_y=420.0)
        _, ev = tr.process_detections(
            np.array([42], dtype=np.int64),
            bbox_from_kpts(k)[None, :],
            k[None, :, :],
            now_mono=f / fps,
            now_wall=1700000000.0 + f / fps,
        )
        events.extend(ev)

    assert len(events) == 1, (
        f"MISSED blur-recovery fall after {gap_sec}s switched-ID gap! "
        f"(pre prob={pre.last_prob:.2f}, consec={pre.consecutive_pos_windows}, "
        f"active_keys={list(tr.tracks.keys())})"
    )
    assert events[0].person_id == 1


# ==============================================================================
# 8. Multi-Person Scenes (Simultaneous Falls & Fall Next to Standing Bystander)
# ==============================================================================


@pytest.mark.parametrize("id_switch", [False, True], ids=["stable_ids", "simultaneous_id_switch"])
def test_two_people_falling_simultaneously(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    id_switch: bool,
) -> None:
    """Two people falling at the exact same time must BOTH produce confirmed fall events."""
    tr = _make_tracker(classifier, system_config, use_stub=False)
    fps = 30.0
    events: list[FallConfirmationEvent] = []
    for f in range(1, 160):
        t = f / fps
        s = f / 2.0
        prog = float(np.clip((s - 24.0) / 8.0, 0.0, 1.0) ** 1.35)
        k1 = make_pose(tilt_deg=85.0 * prog, cx=200.0)
        k2 = make_pose(tilt_deg=-85.0 * prog, cx=480.0)
        id1 = 1 if (not id_switch or f < 62) else 101
        id2 = 2 if (not id_switch or f < 62) else 102
        _, ev = tr.process_detections(
            np.array([id1, id2], dtype=np.int64),
            np.stack([bbox_from_kpts(k1), bbox_from_kpts(k2)], axis=0),
            np.stack([k1, k2], axis=0),
            now_mono=t,
            now_wall=1700000000.0 + t,
        )
        events.extend(ev)

    assert sorted(e.person_id for e in events) == [1, 2], (
        f"Expected both Person #1 and #2 confirmed (id_switch={id_switch}), got {events}"
    )


@pytest.mark.parametrize("dist_px", [120.0, 70.0], ids=["dist_120px", "dist_70px"])
@pytest.mark.parametrize("id_switch", [False, True], ids=["no_switch", "id_switch"])
def test_fall_right_next_to_standing_bystander(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    dist_px: float,
    id_switch: bool,
) -> None:
    """A fall right next to a standing bystander must confirm the fallen person (0 alarms on bystander)."""
    tr = _make_tracker(classifier, system_config, use_stub=False)
    fps = 30.0
    events: list[FallConfirmationEvent] = []
    for f in range(1, 160):
        t = f / fps
        s = f / 2.0
        prog = float(np.clip((s - 24.0) / 8.0, 0.0, 1.0) ** 1.35)
        k1 = make_pose(tilt_deg=85.0 * prog, cx=300.0)
        k2 = make_pose(tilt_deg=0.0, cx=300.0 + dist_px)
        id1 = 1 if (not id_switch or f < 62) else 99
        _, ev = tr.process_detections(
            np.array([id1, 2], dtype=np.int64),
            np.stack([bbox_from_kpts(k1), bbox_from_kpts(k2)], axis=0),
            np.stack([k1, k2], axis=0),
            now_mono=t,
            now_wall=1700000000.0 + t,
        )
        events.extend(ev)

    assert [e.person_id for e in events] == [1], (
        f"Expected exactly Person #1 confirmed next to bystander (dist={dist_px}, "
        f"id_switch={id_switch}), got {[e.person_id for e in events]}"
    )


# ==============================================================================
# 9. Second Fall After Recovery (Alert Re-Arm) & Per-Person Telegram Cooldown
# ==============================================================================


@pytest.mark.parametrize("recovery_mode", ["standing", "seated_upright"])
def test_second_fall_by_same_person_after_recovery_rearms(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    recovery_mode: str,
) -> None:
    """After recovering upright (>4s + 8 steps), a second fall by the same person must re-arm and fire."""
    tr = _make_tracker(classifier, system_config, use_stub=False)
    fps = 30.0
    events: list[FallConfirmationEvent] = []
    f_box = [0]

    def step(kpts: np.ndarray) -> PersonStatus:
        f_box[0] += 1
        t = f_box[0] / fps
        ui, ev = tr.process_detections(
            np.array([1], dtype=np.int64),
            bbox_from_kpts(kpts)[None, :],
            kpts[None, :, :],
            now_mono=t,
            now_wall=1700000000.0 + t,
        )
        events.extend(ev)
        return ui[0].status

    # Fall #1
    for _ in range(44):
        step(make_pose(tilt_deg=0.0))
    for i in range(1, 15):
        step(make_pose(tilt_deg=85.0 * (i / 14.0)))
    for _ in range(35):
        step(make_pose(tilt_deg=85.0))
    assert len(events) == 1

    # Recover for 6 seconds (> min_alert_display_seconds=4.0s)
    rec_pose = (
        make_pose(tilt_deg=0.0)
        if recovery_mode == "standing"
        else make_pose(tilt_deg=0.0, knee_bend=0.80)
    )
    st_rec = PersonStatus.FALL_CONFIRMED
    for _ in range(180):
        st_rec = step(rec_pose)
    assert st_rec == PersonStatus.NORMAL, f"Failed to recover in {recovery_mode} posture"

    # Fall #2
    for i in range(1, 15):
        step(make_pose(tilt_deg=85.0 * (i / 14.0)))
    for _ in range(40):
        step(make_pose(tilt_deg=85.0))
    assert len(events) == 2, f"Second fall after {recovery_mode} recovery missed (events={len(events)})"


def test_telegram_cooldown_does_not_suppress_different_persons_fall_alert(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    tmp_path,
) -> None:
    """
    Integrated tracker + TelegramAlertService: Person #1 falls and enters 60s cooldown;
    Person #2 falls ~1s later -> Person #2's alert MUST NOT be suppressed by Person #1's cooldown.
    """
    tr = _make_tracker(classifier, system_config, use_stub=False)
    sent_captions: list[str] = []

    def fake_post(url, data=None, files=None, timeout=None):
        sent_captions.append(data["caption"])
        resp = MagicMock()
        resp.status_code = 200
        resp.text = '{"ok":true}'
        return resp

    tg_cfg = TelegramConfig(
        bot_token="123456:MOCK_TOKEN",
        chat_id="999999",
        enabled=True,
        cooldown_seconds=60.0,
        save_snapshots_dir=str(tmp_path / "alerts"),
    )
    dummy_frame = np.full((240, 320, 3), 40, dtype=np.uint8)
    queued_pids: list[int] = []

    with patch("telegram_alert.requests.post", side_effect=fake_post):
        alerter = TelegramAlertService(tg_cfg)
        fps = 30.0
        for f in range(1, 210):
            t = f / fps
            s = f / 2.0
            # Person #1 falls around s=22..30 (t~1.5s), Person #2 falls ~1s later around s=37..45
            p1 = float(np.clip((s - 22.0) / 8.0, 0.0, 1.0) ** 1.35)
            p2 = float(np.clip((s - 37.0) / 8.0, 0.0, 1.0) ** 1.35)
            k1 = make_pose(tilt_deg=85.0 * p1, cx=200.0)
            k2 = make_pose(tilt_deg=-85.0 * p2, cx=460.0)
            _, evts = tr.process_detections(
                np.array([1, 2], dtype=np.int64),
                np.stack([bbox_from_kpts(k1), bbox_from_kpts(k2)], axis=0),
                np.stack([k1, k2], axis=0),
                now_mono=t,
                now_wall=1700000000.0 + t,
            )
            for ev in evts:
                ok = alerter.trigger_alert(
                    annotated_frame=dummy_frame,
                    person_id=ev.person_id,
                    confidence=ev.confidence,
                    source_label="TestCam",
                    torso_angle_rad=ev.kinematics.curr_torso_angle,
                    aspect_ratio=ev.kinematics.curr_aspect,
                    timestamp_wall=ev.timestamp_wall,
                    now_mono=t,
                )
                if ok:
                    queued_pids.append(ev.person_id)
        alerter.close(drain_timeout=5.0)

    assert queued_pids == [1, 2], f"Expected alerts queued for both #1 and #2, got {queued_pids}"
    assert len(sent_captions) == 2
    assert "#1" in sent_captions[0] and "#2" in sent_captions[1]


def test_local_video_second_fall_after_60s_stream_time_not_suppressed_by_wall_clock_cooldown(
    classifier: FallBiLSTMClassifier,
    tmp_path,
) -> None:
    """
    In FallDetectionEngine.run() on a local video file (stream.is_live=False) processed faster
    than real-time, two confirmed falls for Person #1 separated by 65s of video stream time
    (> 60s cooldown) must BOTH queue Telegram alerts rather than suppressing the 2nd alert
    because `trigger_alert` defaulted to wall `time.monotonic()` instead of `stream_clock`.
    """
    cfg = SystemConfig(source=str(tmp_path / "two_falls.mp4"), device="cpu")
    cfg.display.show_window = False
    cfg.telegram.enabled = True
    cfg.telegram.bot_token = "123456:MOCK_TOKEN"
    cfg.telegram.chat_id = "999999"
    cfg.telegram.cooldown_seconds = 60.0
    cfg.telegram.save_snapshots_dir = str(tmp_path / "snaps")

    dummy_frame = np.zeros((120, 160, 3), dtype=np.uint8)
    dummy_kin = WindowKinematics(
        max_core_velocity=0.20,
        max_downward_velocity=0.15,
        max_torso_angle_rate=0.20,
        max_raw_aspect_rate=0.50,
        max_damped_aspect_rate=0.20,
        curr_aspect=2.5,
        curr_torso_angle=1.45,
        curr_torso_dy=0.10,
        curr_torso_ok=True,
        curr_h_px=30.0,
    )

    class _FakeStream:
        def __init__(self, *args, **kwargs):
            self.width = 160
            self.height = 120
            self.fps = 30.0
            self.is_live = False
            self._n = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            # 2100 frames @ 30 FPS = 70.0s video timeline (processed in <0.1s wall time)
            if self._n >= 2100:
                return False, None
            self._n += 1
            return True, dummy_frame

    call_idx = [0]

    def fake_process_detections(track_ids, bboxes_xyxy, keypoints_batch, now_mono, now_wall):
        call_idx[0] += 1
        # Emit fall #1 at frame 60 (t=2.0s) and fall #2 at frame 2010 (t=67.0s, 65s > 60s later)
        if call_idx[0] in (60, 2010):
            return [], [
                FallConfirmationEvent(
                    person_id=1,
                    confidence=0.95,
                    peak_confidence=0.95,
                    timestamp_wall=now_wall,
                    kinematics=dummy_kin,
                )
            ]
        return [], []

    sent_count = [0]

    def fake_post(url, data=None, files=None, timeout=None):
        sent_count[0] += 1
        resp = MagicMock()
        resp.status_code = 200
        resp.text = '{"ok":true}'
        return resp

    with (
        patch("main.YOLO", return_value=MagicMock()),
        patch("main.VideoStreamReader", _FakeStream),
        patch("telegram_alert.requests.post", side_effect=fake_post),
    ):
        eng = FallDetectionEngine(cfg)
        eng._extract_tracked_poses = lambda _f: (
            np.empty((0,), dtype=np.int64),
            np.empty((0, 4), dtype=np.float32),
            np.empty((0, 17, 3), dtype=np.float32),
        )
        eng.fall_tracker.process_detections = fake_process_detections
        summary = eng.run()

    assert summary["falls_confirmed"] == 2
    assert summary["alerts_queued"] == 2, (
        f"2nd fall at t=67s (65s video time > 60s cooldown after 1st fall at t=2s) was "
        f"suppressed by wall-clock cooldown! summary={summary}"
    )
    assert sent_count[0] == 2
