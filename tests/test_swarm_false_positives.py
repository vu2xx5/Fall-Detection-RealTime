"""
Swarm Adversarial False-Positive (False-Alarm) Hunting Test Suite.

Systematically probes every ADL, multi-person, occlusion, jitter, camera-shake,
FPS-scaling, ID-switch, blur-fall-recovery, and visualizer edge case where the
fall detection system must NOT raise a false FALL DETECTED alarm.

Runs scenarios against BOTH the real `FallBiLSTMClassifier` (`fall_bilstm_v2.pt`,
threshold 0.4581) and an adversarial `StubBiLSTMClassifier` (high prob) to stress
every Anti-ADL kinematic and tracking gate independently.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pytest

from anti_adl import FallConfirmationEvent, MultiPersonFallTracker, PersonRenderInfo, PersonStatus
from config import SystemConfig
from features import extract_frame_sample
from main import FallDetectionEngine
from model import FallBiLSTMClassifier
from visualizer import render_frame_overlay

from conftest import (
    StubBiLSTMClassifier,
    bbox_from_kpts,
    build_real_pixel_video,
    make_pose,
    run_single_person_sequence,
)


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------


def _make_tracker(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    use_stub: bool,
    stub_prob: float | Callable[[int], float] = 0.95,
) -> MultiPersonFallTracker:
    clf = (
        StubBiLSTMClassifier(classifier, prob_fn=stub_prob)
        if use_stub
        else classifier
    )
    return MultiPersonFallTracker(
        classifier=clf,
        pose_cfg=system_config.pose,
        bilstm_cfg=system_config.bilstm,
        anti_adl_cfg=system_config.anti_adl,
    )


def _visible_bbox(kpts: np.ndarray, pad: float = 10.0) -> np.ndarray:
    vis = (
        (kpts[:, 2] >= 0.20)
        & (kpts[:, 0] > 0)
        & (kpts[:, 1] > 0)
        & np.isfinite(kpts[:, 0])
        & np.isfinite(kpts[:, 1])
    )
    if not np.any(vis):
        return np.array([100.0, 100.0, 200.0, 260.0], dtype=np.float32)
    x, y = kpts[vis, 0], kpts[vis, 1]
    return np.array(
        [float(x.min()) - pad, float(y.min()) - pad, float(x.max()) + pad, float(y.max()) + pad],
        dtype=np.float32,
    )


def _make_articulated(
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
        ui, evts = tracker.process_detections(
            track_ids=np.array([person_id], dtype=np.int64),
            bboxes_xyxy=_visible_bbox(kpts)[None, :],
            keypoints_batch=kpts[None, :, :],
            now_mono=t,
            now_wall=1700000000.0 + t,
        )
        events.extend(evts)
        if ui:
            statuses.append(ui[0].status)
            probs.append(ui[0].probability)
    return {
        "events": events,
        "statuses": statuses,
        "probs": probs,
        "max_prob": max(probs) if probs else 0.0,
        "track": tracker.tracks.get(person_id),
    }


def _diag(seq: list[np.ndarray], res: dict) -> str:
    valid = [extract_frame_sample(k) for k in seq]
    valid = [s for s in valid if not s.is_noisy_or_occluded]
    if valid:
        pk = max(valid, key=lambda s: s.torso_angle)
        geo = (
            f"pk_asp={pk.aspect:.2f}, pk_ta={np.degrees(pk.torso_angle):.1f}deg, "
            f"pk_tdy={pk.torso_dy:.2f}, leg_ok={pk.leg_ok}, "
            f"leg_ang={np.degrees(pk.leg_angle):.1f}deg, leg_dy={pk.leg_dy_ratio:.2f}, "
            f"leg_dy_sc={pk.leg_dy_scale_ratio:.2f}, h={pk.h_px:.1f}"
        )
    else:
        geo = "no_valid_samples"
    ev_s = ""
    if res["events"]:
        k = res["events"][0].kinematics
        ev_s = (
            f" | ev0(conf={res['events'][0].confidence:.3f}, "
            f"rec_cv={k.recent_core_velocity:.3f}, rec_hv={k.recent_hip_velocity:.3f}, "
            f"rec_da={k.recent_torso_angle_rate:.3f}, rec_dasp={k.recent_damped_aspect_rate:.3f}, "
            f"curr_asp={k.curr_aspect:.2f}, curr_ta={np.degrees(k.curr_torso_angle):.1f}deg)"
        )
    return f"events={len(res['events'])}, max_p={res['max_prob']:.3f}, {geo}{ev_s}"


# ===========================================================================
# 1. SITTING, SIT-TO-LIE, SLOW LIE-DOWN, ROLLING OVER, SITTING UP
# ===========================================================================


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fp_fast_sit_chair_sofa_and_floor(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """Fast sit onto chair (0.33s), sofa with extended legs & 35 deg lean, and cross-legged floor."""
    # (a) Chair with forward momentum then upright settle
    tr1 = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq1 = []
    for f in range(1, 160):
        s = f / 2.0
        p = float(np.clip((s - 20.0) / 5.0, 0.0, 1.0) ** 1.3)
        lean = 28.0 * float(np.sin(np.pi * np.clip((s - 20.0) / 8.0, 0.0, 1.0)))
        seq1.append(make_pose(knee_bend=0.88 * p, waist_bend_deg=lean + 5.0 * p, cx=320.0))
    res1 = run_single_person_sequence(tr1, seq1, person_id=1)
    assert len(res1["events"]) == 0, f"FP fast chair sit: {_diag(seq1, res1)}"

    # (b) Low sofa with legs propped forward and relaxed 35 deg recline
    tr2 = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq2 = []
    for f in range(1, 170):
        s = f / 2.0
        p = float(np.clip((s - 20.0) / 6.0, 0.0, 1.0))
        ank_r = (325.0 + 95.0 * p, 420.0 - 10.0 * p)
        ank_l = (315.0 + 90.0 * p, 420.0 - 10.0 * p)
        knee_r = (326.0 + 50.0 * p, 372.0 + 20.0 * p)
        knee_l = (314.0 + 46.0 * p, 372.0 + 20.0 * p)
        hip = (320.0 - 10.0 * p, 324.0 + 68.0 * p)
        ang = np.deg2rad(35.0 * p)
        sh = (hip[0] - 66.0 * float(np.sin(ang)), hip[1] - 66.0 * float(np.cos(ang)))
        hd = (sh[0] - 28.0 * float(np.sin(ang)), sh[1] - 28.0 * float(np.cos(ang)))
        seq2.append(_make_articulated(ank_l, ank_r, knee_l, knee_r, hip, sh, hd))
    res2 = run_single_person_sequence(tr2, seq2, person_id=2)
    assert len(res2["events"]) == 0, f"FP fast sofa sit 35deg lean: {_diag(seq2, res2)}"

    # (c) Fast cross-legged sit on floor (hips drop to floor, ankles tucked under knees, upright torso)
    tr3 = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq3 = []
    for f in range(1, 170):
        s = f / 2.0
        p = float(np.clip((s - 20.0) / 6.0, 0.0, 1.0))
        ank_l = (315.0 + 18.0 * p, 420.0)
        ank_r = (325.0 - 18.0 * p, 420.0)
        knee_l = (314.0 - 42.0 * p, 372.0 + 44.0 * p)
        knee_r = (326.0 + 42.0 * p, 372.0 + 44.0 * p)
        hip = (320.0, 324.0 + 88.0 * p)
        sh = (320.0 + 6.0 * p, 258.0 + 88.0 * p)
        hd = (320.0 + 8.0 * p, 230.0 + 88.0 * p)
        seq3.append(_make_articulated(ank_l, ank_r, knee_l, knee_r, hip, sh, hd))
    res3 = run_single_person_sequence(tr3, seq3, person_id=3)
    assert len(res3["events"]) == 0, f"FP fast cross-legged floor sit: {_diag(seq3, res3)}"


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fp_sit_to_lie_on_bed_controlled(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """Controlled sit-to-lie on bed (seated -> gently lowering torso onto bed over ~2.2s)."""
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = []
    for f in range(1, 220):
        s = f / 2.0
        # First 22 steps seated upright on bed edge, then 35 strided steps (~2.33s) lying down
        p = float(np.clip((s - 22.0) / 35.0, 0.0, 1.0))
        ank_l = (315.0 + 80.0 * p, 420.0 - 40.0 * p)
        ank_r = (325.0 + 82.0 * p, 420.0 - 40.0 * p)
        knee_l = (335.0 + 25.0 * p, 375.0 + 5.0 * p)
        knee_r = (342.0 + 25.0 * p, 375.0 + 5.0 * p)
        hip = (310.0, 375.0 + 5.0 * p)
        ang = np.deg2rad(85.0 * p)
        sh = (hip[0] - 66.0 * float(np.sin(ang)), hip[1] - 66.0 * float(np.cos(ang)))
        hd = (sh[0] - 28.0 * float(np.sin(ang)), sh[1] - 28.0 * float(np.cos(ang)))
        seq.append(_make_articulated(ank_l, ank_r, knee_l, knee_r, hip, sh, hd))

    res = run_single_person_sequence(tr, seq, person_id=4)
    assert len(res["events"]) == 0, f"FP controlled sit-to-lie on bed: {_diag(seq, res)}"


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fp_slow_kneel_then_lie_down_on_mat(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """Standing -> slowly kneeling (1.5s) -> slowly lying flat on exercise mat (2.0s)."""
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = []
    for f in range(1, 240):
        s = f / 2.0
        p1 = float(np.clip((s - 20.0) / 22.0, 0.0, 1.0))  # slow crouch/kneel
        p2 = float(np.clip((s - 45.0) / 30.0, 0.0, 1.0))  # slow lie flat
        seq.append(make_pose(tilt_deg=85.0 * p2, knee_bend=0.9 * p1 * (1.0 - p2), cx=320.0))

    res = run_single_person_sequence(tr, seq, person_id=5)
    assert len(res["events"]) == 0, f"FP slow kneel-then-lie on mat: {_diag(seq, res)}"


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fp_rolling_over_in_bed_repeated_and_single_glitch(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """
    Person already lying in bed who rolls vigorously side-to-side (including a brief
    single-frame YOLO torso glitch during the roll) must NOT trigger a fall alarm.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = []
    for f in range(1, 200):
        s = f / 2.0
        roll1 = float(np.sin(np.pi * np.clip((s - 25.0) / 7.0, 0.0, 1.0)))
        roll2 = float(np.sin(np.pi * np.clip((s - 55.0) / 7.0, 0.0, 1.0)))
        tilt = 87.0 - 25.0 * max(roll1, roll2)
        cx = 280.0 + 35.0 * float(np.clip((s - 25.0) / 7.0, 0.0, 1.0)) - 25.0 * float(
            np.clip((s - 55.0) / 7.0, 0.0, 1.0)
        )
        # Inject one 1-frame YOLO keypoint glitch mid-sleep (should NOT poison had_non_horizontal_prior!)
        if f == 51:
            seq.append(make_pose(tilt_deg=35.0, cx=cx, ankle_y=390.0))
        else:
            seq.append(make_pose(tilt_deg=tilt, knee_bend=0.2 * max(roll1, roll2), cx=cx, ankle_y=390.0))

    res = run_single_person_sequence(tr, seq, person_id=6)
    assert len(res["events"]) == 0, f"FP rolling over in bed with 1-frame glitch: {_diag(seq, res)}"


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fp_sitting_up_and_standing_up_from_lying(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """Rapidly sitting up / standing up from a lying posture must NOT trigger a fall."""
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = []
    for f in range(1, 170):
        s = f / 2.0
        # Lying flat for 25 steps, then rapidly sits/stands up in 6 steps (0.4s)
        up = float(np.clip((s - 25.0) / 6.0, 0.0, 1.0))
        seq.append(make_pose(tilt_deg=85.0 * (1.0 - up), knee_bend=0.5 * float(np.sin(np.pi * up)), cx=320.0))

    res = run_single_person_sequence(tr, seq, person_id=7)
    assert len(res["events"]) == 0, f"FP sitting/standing up from lying: {_diag(seq, res)}"


# ===========================================================================
# 2. BENDING, SQUATTING, KNEELING, PUSH-UPS, YOGA, STRETCHING, CHILD CRAWLING
# ===========================================================================


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fp_fast_deep_bend_pickup_and_side_reach(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """Fast 85 deg waist bend holding 1.0s to tie/pick up object on floor, then standing up."""
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = []
    for f in range(1, 180):
        s = f / 2.0
        if s < 20.0:
            p = 0.0
        elif s < 26.0:
            p = (s - 20.0) / 6.0
        elif s < 42.0:
            p = 1.0
        elif s < 50.0:
            p = 1.0 - (s - 42.0) / 8.0
        else:
            p = 0.0
        seq.append(make_pose(knee_bend=0.12 * p, waist_bend_deg=85.0 * p, arm_reach_down=p, cx=320.0))

    res = run_single_person_sequence(tr, seq, person_id=8)
    assert len(res["events"]) == 0, f"FP deep waist bend pickup: {_diag(seq, res)}"


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fp_deep_low_squat_crouch_and_exercise_squats(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """
    Deep Asian/floor squat (hips dropped near ankles, torso angled 42 deg forward,
    arms reaching forward) held for 1.5s, plus rapid exercise squat reps.
    """
    # (a) Deep held crouch/squat inspecting low shelf
    tr1 = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq1 = []
    for f in range(1, 180):
        s = f / 2.0
        if s < 20.0:
            p = 0.0
        elif s < 26.0:
            p = (s - 20.0) / 6.0
        elif s < 48.0:
            p = 1.0
        elif s < 56.0:
            p = 1.0 - (s - 48.0) / 8.0
        else:
            p = 0.0
        ank_l = (314.0, 420.0)
        ank_r = (326.0, 420.0)
        knee_l = (314.0 + 36.0 * p, 372.0 + 18.0 * p)
        knee_r = (326.0 + 36.0 * p, 372.0 + 18.0 * p)
        hip = (320.0 - 22.0 * p, 324.0 + 78.0 * p)
        ang = np.deg2rad(42.0 * p)
        sh = (hip[0] + 66.0 * float(np.sin(ang)), hip[1] - 66.0 * float(np.cos(ang)))
        hd = (sh[0] + 28.0 * float(np.sin(ang)), sh[1] - 28.0 * float(np.cos(ang)))
        wr_l = (sh[0] + 40.0 * p, sh[1] + 45.0 * p)
        wr_r = (sh[0] + 44.0 * p, sh[1] + 45.0 * p)
        seq1.append(_make_articulated(ank_l, ank_r, knee_l, knee_r, hip, sh, hd, wr_l=wr_l, wr_r=wr_r))
    res1 = run_single_person_sequence(tr1, seq1, person_id=9)
    assert len(res1["events"]) == 0, f"FP deep low crouch/squat: {_diag(seq1, res1)}"

    # (b) Repeated fast exercise squats (5 reps)
    tr2 = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq2 = []
    for f in range(1, 200):
        s = f / 2.0
        sq = 0.5 * (1.0 - float(np.cos(2.0 * np.pi * (s - 18.0) / 14.0))) if s >= 18.0 else 0.0
        seq2.append(make_pose(knee_bend=1.05 * sq, waist_bend_deg=35.0 * sq, cx=320.0))
    res2 = run_single_person_sequence(tr2, seq2, person_id=10)
    assert len(res2["events"]) == 0, f"FP repeated exercise squats: {_diag(seq2, res2)}"


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fp_kneeling_both_knees_reaching_forward(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """Fast kneeling onto both knees (e.g., gardening / picking up toys, leaning 45 deg forward)."""
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = []
    for f in range(1, 180):
        s = f / 2.0
        if s < 20.0:
            p = 0.0
        elif s < 27.0:
            p = (s - 20.0) / 7.0
        elif s < 50.0:
            p = 1.0
        elif s < 60.0:
            p = 1.0 - (s - 50.0) / 10.0
        else:
            p = 0.0
        ank_l = (314.0 - 45.0 * p, 420.0)
        ank_r = (326.0 - 42.0 * p, 420.0)
        knee_l = (314.0 + 4.0 * p, 372.0 + 48.0 * p)
        knee_r = (326.0 + 4.0 * p, 372.0 + 48.0 * p)
        hip = (320.0 - 6.0 * p, 324.0 + 50.0 * p)
        ang = np.deg2rad(45.0 * p)
        sh = (hip[0] + 66.0 * float(np.sin(ang)), hip[1] - 66.0 * float(np.cos(ang)))
        hd = (sh[0] + 28.0 * float(np.sin(ang)), sh[1] - 28.0 * float(np.cos(ang)))
        wr_l = (sh[0] + 20.0 * p, sh[1] + 55.0 * p)
        wr_r = (sh[0] + 26.0 * p, sh[1] + 55.0 * p)
        seq.append(_make_articulated(ank_l, ank_r, knee_l, knee_r, hip, sh, hd, wr_l=wr_l, wr_r=wr_r))

    res = run_single_person_sequence(tr, seq, person_id=11)
    assert len(res["events"]) == 0, f"FP kneeling on both knees: {_diag(seq, res)}"


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fp_pushups_and_yoga_floor_stretching(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """
    Exercise on floor:
      (a) Push-up reps (already in plank position: torso oscillating 68 deg <-> 88 deg)
      (b) Seated floor hamstring stretch (L-sit leaning forward 58 deg to touch toes)
    """
    # (a) Rhythmic push-ups (person already in plank on mat)
    tr1 = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq1 = []
    for f in range(1, 200):
        s = f / 2.0
        rep = 0.5 * (1.0 - float(np.cos(2.0 * np.pi * s / 16.0)))
        # Plank -> lowered pushup -> back to plank
        ank_l = (200.0, 420.0)
        ank_r = (206.0, 420.0)
        knee_l = (255.0, 412.0 - 8.0 * rep)
        knee_r = (260.0, 412.0 - 8.0 * rep)
        hip = (305.0, 398.0 - 18.0 * rep)
        sh = (370.0, 376.0 - 26.0 * rep)
        hd = (398.0, 366.0 - 26.0 * rep)
        wr_l = (372.0, 420.0)
        wr_r = (378.0, 420.0)
        el_l = (362.0, 398.0 - 12.0 * rep)
        el_r = (368.0, 398.0 - 12.0 * rep)
        seq1.append(_make_articulated(ank_l, ank_r, knee_l, knee_r, hip, sh, hd, el_l, el_r, wr_l, wr_r))
    res1 = run_single_person_sequence(tr1, seq1, person_id=12)
    assert len(res1["events"]) == 0, f"FP push-ups on floor: {_diag(seq1, res1)}"

    # (b) Seated floor hamstring stretch (hips stationary on floor, torso bends forward 58 deg)
    tr2 = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq2 = []
    for f in range(1, 180):
        s = f / 2.0
        stretch = float(np.sin(np.pi * np.clip((s - 22.0) / 36.0, 0.0, 1.0)))
        ank_l = (410.0, 420.0)
        ank_r = (414.0, 420.0)
        knee_l = (365.0, 415.0)
        knee_r = (368.0, 415.0)
        hip = (310.0, 412.0)
        ang = np.deg2rad(58.0 * stretch)
        sh = (hip[0] + 66.0 * float(np.sin(ang)), hip[1] - 66.0 * float(np.cos(ang)))
        hd = (sh[0] + 28.0 * float(np.sin(ang)), sh[1] - 28.0 * float(np.cos(ang)))
        wr_l = (sh[0] + 45.0 * stretch, sh[1] + 20.0 * stretch)
        wr_r = (sh[0] + 48.0 * stretch, sh[1] + 20.0 * stretch)
        seq2.append(_make_articulated(ank_l, ank_r, knee_l, knee_r, hip, sh, hd, wr_l=wr_l, wr_r=wr_r))
    res2 = run_single_person_sequence(tr2, seq2, person_id=13)
    assert len(res2["events"]) == 0, f"FP floor hamstring stretch: {_diag(seq2, res2)}"


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fp_child_crawling_and_playing_on_floor(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """
    Small child crawling continuously on hands and knees across the floor, and sitting
    on the floor leaning forward briefly to grab toys, must NOT trigger a fall.
    """
    # (a) Continuous crawling across the room
    tr1 = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq1 = []
    for f in range(1, 180):
        s = f / 2.0
        x_base = 160.0 + 3.0 * s
        bob = 4.0 * float(np.sin(s * 0.8))
        ank_l = (x_base - 38.0, 420.0)
        ank_r = (x_base - 32.0, 420.0)
        knee_l = (x_base - 15.0 + 6.0 * float(np.sin(s * 0.8)), 418.0)
        knee_r = (x_base - 15.0 - 6.0 * float(np.sin(s * 0.8)), 418.0)
        hip = (x_base - 12.0, 386.0 + bob)
        sh = (x_base + 24.0, 382.0 - bob)
        hd = (x_base + 40.0, 376.0 - bob)
        wr_l = (x_base + 26.0 + 6.0 * float(np.cos(s * 0.8)), 420.0)
        wr_r = (x_base + 26.0 - 6.0 * float(np.cos(s * 0.8)), 420.0)
        seq1.append(_make_articulated(ank_l, ank_r, knee_l, knee_r, hip, sh, hd, wr_l=wr_l, wr_r=wr_r))
    res1 = run_single_person_sequence(tr1, seq1, person_id=14)
    assert len(res1["events"]) == 0, f"FP child crawling on floor: {_diag(seq1, res1)}"

    # (b) Child seated on floor leaning forward 40 deg to pick up toy then sitting upright
    tr2 = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq2 = []
    for f in range(1, 160):
        s = f / 2.0
        reach = float(np.sin(np.pi * np.clip((s - 20.0) / 14.0, 0.0, 1.0)))
        ank_l = (355.0, 420.0)
        ank_r = (360.0, 420.0)
        knee_l = (335.0, 412.0)
        knee_r = (340.0, 412.0)
        hip = (315.0, 414.0)
        ang = np.deg2rad(40.0 * reach)
        sh = (hip[0] + 35.0 * float(np.sin(ang)), hip[1] - 35.0 * float(np.cos(ang)))
        hd = (sh[0] + 16.0 * float(np.sin(ang)), sh[1] - 16.0 * float(np.cos(ang)))
        seq2.append(_make_articulated(ank_l, ank_r, knee_l, knee_r, hip, sh, hd))
    res2 = run_single_person_sequence(tr2, seq2, person_id=15)
    assert len(res2["events"]) == 0, f"FP child playing on floor: {_diag(seq2, res2)}"


# ===========================================================================
# 3. DYNAMIC UPRIGHT MOTION: JUMPING, DANCING/SPINNING, RUNNING
# ===========================================================================


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fp_jumping_broad_jump_and_landing_squat(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """Broad jump forward with deep knee-bend landing absorption must NOT trigger a fall."""
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = []
    for f in range(1, 160):
        s = f / 2.0
        if s < 20.0:
            cx, ay, kb, wb = 200.0, 420.0, 0.0, 0.0
        elif s < 26.0:
            # Crouch takeoff
            p = (s - 20.0) / 6.0
            cx, ay, kb, wb = 200.0, 420.0, 0.85 * p, 25.0 * p
        elif s < 34.0:
            # Airborne arc forward
            p = (s - 26.0) / 8.0
            cx = 200.0 + 160.0 * p
            ay = 420.0 - 75.0 * float(np.sin(np.pi * p))
            kb = 0.5 * float(np.sin(np.pi * p))
            wb = 20.0
        elif s < 42.0:
            # Deep landing squat absorption then stand
            p = float(np.sin(np.pi * (s - 34.0) / 8.0))
            cx, ay, kb, wb = 360.0, 420.0, 0.95 * p, 30.0 * p
        else:
            cx, ay, kb, wb = 360.0, 420.0, 0.0, 0.0
        seq.append(make_pose(knee_bend=kb, waist_bend_deg=wb, cx=cx, ankle_y=ay))

    res = run_single_person_sequence(tr, seq, person_id=16)
    assert len(res["events"]) == 0, f"FP broad jump + landing: {_diag(seq, res)}"


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fp_dancing_and_spinning(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """Energetic dancing and spinning (torso sway +-30 deg, arm waves, hip bobbing)."""
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = []
    for f in range(1, 200):
        s = f / 2.0
        sway = 28.0 * float(np.sin(s * 0.55))
        bob = 15.0 * abs(float(np.sin(s * 0.7)))
        cx = 320.0 + 45.0 * float(np.sin(s * 0.35))
        spread = float(np.sin(s * 0.9))
        hip = (cx, 324.0 + bob)
        ang = np.deg2rad(sway)
        sh = (hip[0] + 66.0 * float(np.sin(ang)), hip[1] - 66.0 * float(np.cos(ang)))
        hd = (sh[0] + 28.0 * float(np.sin(ang)), sh[1] - 28.0 * float(np.cos(ang)))
        ank_l = (cx - 18.0 - 15.0 * abs(spread), 420.0)
        ank_r = (cx + 18.0 + 15.0 * abs(spread), 420.0)
        knee_l = (cx - 14.0, 372.0 + bob * 0.5)
        knee_r = (cx + 14.0, 372.0 + bob * 0.5)
        wr_l = (sh[0] - 65.0 * abs(spread), sh[1] - 35.0 * spread)
        wr_r = (sh[0] + 65.0 * abs(spread), sh[1] + 35.0 * spread)
        seq.append(_make_articulated(ank_l, ank_r, knee_l, knee_r, hip, sh, hd, wr_l=wr_l, wr_r=wr_r))

    res = run_single_person_sequence(tr, seq, person_id=17)
    assert len(res["events"]) == 0, f"FP dancing/spinning: {_diag(seq, res)}"


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fp_running_and_abrupt_stop_hands_on_knees(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """Fast running across the scene followed by stopping and leaning hands-on-knees."""
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = []
    for f in range(1, 180):
        s = f / 2.0
        if s < 42.0:
            # Sprinting left-to-right (~12px per frame = 360px/s)
            cx = 80.0 + 14.0 * s
            stride = float(np.sin(s * 1.4))
            ank_l = (cx + 42.0 * stride, 420.0 - 18.0 * max(0.0, -stride))
            ank_r = (cx - 42.0 * stride, 420.0 - 18.0 * max(0.0, stride))
            knee_l = (cx + 25.0 * stride, 372.0 - 12.0 * max(0.0, stride))
            knee_r = (cx - 25.0 * stride, 372.0 - 12.0 * max(0.0, -stride))
            hip = (cx, 326.0 + 6.0 * abs(stride))
            ang = np.deg2rad(24.0)
            sh = (hip[0] + 66.0 * float(np.sin(ang)), hip[1] - 66.0 * float(np.cos(ang)))
            hd = (sh[0] + 28.0 * float(np.sin(ang)), sh[1] - 28.0 * float(np.cos(ang)))
            wr_l = (sh[0] - 35.0 * stride, sh[1] + 28.0)
            wr_r = (sh[0] + 35.0 * stride, sh[1] + 28.0)
            seq.append(_make_articulated(ank_l, ank_r, knee_l, knee_r, hip, sh, hd, wr_l=wr_l, wr_r=wr_r))
        else:
            # Abrupt stop and bend forward hands-on-knees catching breath
            p = float(np.clip((s - 42.0) / 7.0, 0.0, 1.0))
            seq.append(make_pose(knee_bend=0.25 * p, waist_bend_deg=55.0 * p, arm_reach_down=0.4 * p, cx=668.0))

    res = run_single_person_sequence(tr, seq, person_id=18)
    assert len(res["events"]) == 0, f"FP running + stop hands-on-knees: {_diag(seq, res)}"


# ===========================================================================
# 4. ENTERING / LEAVING FRAME & WALKING AWAY FROM CAMERA (DEPTH CHANGE)
# ===========================================================================


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fp_person_entering_and_leaving_frame_edge_clipping(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """
    Standing person entering from left edge and later exiting off right/bottom edge
    (progressive keypoint clipping to (0,0,0)) must NOT trigger a false alarm.
    """
    W = 640.0
    # (a) Entering from left edge
    tr_in = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq_in = []
    for f in range(1, 140):
        cx = -25.0 + 4.0 * f
        k = make_pose(tilt_deg=0.0, cx=cx, ankle_y=420.0)
        oob = (k[:, 0] <= 2.0) | (k[:, 0] >= W - 2.0)
        k[oob] = 0.0
        seq_in.append(k)
    res_in = _run_visible_seq(tr_in, seq_in, person_id=19)
    assert len(res_in["events"]) == 0, f"FP person entering frame: {_diag(seq_in, res_in)}"

    # (b) Leaving off right edge
    tr_out = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq_out = []
    for f in range(1, 140):
        cx = 320.0 + 3.2 * f
        k = make_pose(tilt_deg=0.0, cx=cx, ankle_y=420.0)
        oob = (k[:, 0] <= 2.0) | (k[:, 0] >= W - 2.0)
        k[oob] = 0.0
        seq_out.append(k)
    res_out = _run_visible_seq(tr_out, seq_out, person_id=20)
    assert len(res_out["events"]) == 0, f"FP person leaving frame right: {_diag(seq_out, res_out)}"


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fp_person_walks_away_from_camera_then_bends_at_distance(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """
    Person starts close to camera (body_height=340px -> ref_standing_h_px~340), walks
    away behind furniture to back of room (body_height=135px), stands upright briefly,
    then bends forward rapidly at the waist with completely vertical legs (leg_angle~0 deg,
    leg_dy_scale_ratio~0.74) to pick up an item. Stale `ref_standing_h_px` must NOT
    bypass Branch 0's upright-leg block via `is_strongly_foreshortened` (h/ref_h <= 0.46)!
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = []
    for f in range(1, 180):
        s = f / 2.0
        if s < 20.0:
            # Standing close to camera
            seq.append(make_pose(tilt_deg=0.0, body_height=340.0, cx=320.0, ankle_y=450.0))
        elif s < 32.0:
            # Briefly occluded behind furniture while walking to back of room
            seq.append(make_pose(tilt_deg=0.0, body_height=200.0, conf=0.08, cx=330.0, ankle_y=390.0))
        elif s < 37.0:
            # Reappears standing upright at back of room (body_height=135px)
            seq.append(make_pose(tilt_deg=0.0, body_height=135.0, cx=340.0, ankle_y=340.0))
        elif s < 42.0:
            # Rapidly bends forward at the waist at the back of the room (legs remain vertical!)
            p = (s - 37.0) / 5.0
            seq.append(
                make_pose(
                    knee_bend=0.35 * p,
                    waist_bend_deg=78.0 * p,
                    arm_reach_down=p,
                    body_height=135.0,
                    cx=340.0,
                    ankle_y=340.0,
                )
            )
        elif s < 56.0:
            # Holds bend for ~0.9s picking up box
            seq.append(
                make_pose(
                    knee_bend=0.35,
                    waist_bend_deg=78.0,
                    arm_reach_down=1.0,
                    body_height=135.0,
                    cx=340.0,
                    ankle_y=340.0,
                )
            )
        else:
            seq.append(make_pose(tilt_deg=0.0, body_height=135.0, cx=340.0, ankle_y=340.0))

    res = run_single_person_sequence(tr, seq, person_id=21)
    assert len(res["events"]) == 0, (
        f"FP walking away from camera + distant upright-leg bend (stale ref_standing_h_px): {_diag(seq, res)}"
    )


# ===========================================================================
# 5. PARTIAL BODY (WEBCAM BUST SHOT, PROFILE, LEGS CROPPED, LIMB-ONLY)
# ===========================================================================


def _make_webcam_bust(
    cx: float = 320.0,
    sh_y: float = 340.0,
    sh_half_w: float = 65.0,
    sh_tilt_px: float = 0.0,
    head_dx: float = 0.0,
    head_dy: float = -65.0,
    arm_w: float = 95.0,
    arm_y: float = 410.0,
    conf: float = 0.90,
) -> np.ndarray:
    """Upper-body bust shot (hips & legs cropped at (0,0,0))."""
    kpts = np.zeros((17, 3), dtype=np.float32)
    pts = {
        0: (cx + head_dx, sh_y + head_dy),
        1: (cx + head_dx - 10.0, sh_y + head_dy - 8.0),
        2: (cx + head_dx + 10.0, sh_y + head_dy - 8.0),
        3: (cx + head_dx - 18.0, sh_y + head_dy - 4.0),
        4: (cx + head_dx + 18.0, sh_y + head_dy - 4.0),
        5: (cx - sh_half_w, sh_y - sh_tilt_px * 0.5),
        6: (cx + sh_half_w, sh_y + sh_tilt_px * 0.5),
        7: (cx - arm_w * 0.85, (sh_y + arm_y) * 0.5),
        8: (cx + arm_w * 0.85, (sh_y + arm_y) * 0.5),
        9: (cx - arm_w, arm_y),
        10: (cx + arm_w, arm_y),
    }
    for i, (x, y) in pts.items():
        kpts[i] = [x, y, conf]
    return kpts


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fp_webcam_bust_shot_turning_sideways_profile_upright(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """
    Person sitting 100% UPRIGHT (head_sh_angle ~ 2.5 deg) in a laptop webcam bust shot
    (hips/legs off-screen) who swivels/slides their chair sideways into side profile
    (shoulders overlap horizontally so sh_span_x ~ 4px while one shoulder is 8px higher)
    must NOT be classified as horizontal via `sh_line_angle >= 0.65` and trigger a fall!
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = []
    for f in range(1, 160):
        s = f / 2.0
        turn = float(np.clip((s - 20.0) / 4.0, 0.0, 1.0))
        sh_hw = 60.0 * (1.0 - turn) + 2.0 * turn
        kpts = _make_webcam_bust(
            cx=240.0 + 140.0 * turn,
            sh_y=340.0,
            sh_half_w=sh_hw,
            sh_tilt_px=8.0 * turn,  # tiny 8px vertical shoulder offset while completely upright!
            head_dx=3.0 * turn,
            head_dy=-68.0,
            arm_w=55.0 + 100.0 * turn,
            arm_y=415.0 - 20.0 * turn,
        )
        seq.append(kpts)

    res = _run_visible_seq(tr, seq, person_id=22)
    assert len(res["events"]) == 0, (
        f"FP webcam bust shot turning sideways upright (sh_line_angle / profile collapse): {_diag(seq, res)}"
    )


def test_fp_partial_body_four_limb_keypoints_only_not_horizontal(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig
) -> None:
    """
    Person rapidly bends/reaches behind a desk so torso & head are occluded, leaving only
    4 limb keypoints visible (both elbows + both wrists resting wide on desk, aspect ~ 3.4).
    With neither torso, head, nor shoulders visible, `_is_horizontal_posture` MUST NOT
    blindly classify the person as lying horizontally on the floor!
    """
    tr = _make_tracker(classifier, system_config, use_stub=True, stub_prob=0.95)
    seq = []
    for f in range(1, 140):
        s = f / 2.0
        if s < 20.0:
            seq.append(make_pose(tilt_deg=0.0, cx=320.0))
        elif s < 25.0:
            # Rapid crouch/bend behind desk (latches rapid impulse)
            p = (s - 20.0) / 5.0
            seq.append(make_pose(knee_bend=0.6 * p, waist_bend_deg=70.0 * p, arm_reach_down=p, cx=320.0))
        else:
            # Torso/head occluded behind desk; only 4 arm keypoints resting wide on desk visible
            k = np.zeros((17, 3), dtype=np.float32)
            k[7] = [250.0, 340.0, 0.85]
            k[8] = [400.0, 340.0, 0.85]
            k[9] = [230.0, 395.0, 0.85]
            k[10] = [420.0, 395.0, 0.85]
            seq.append(k)

    res = _run_visible_seq(tr, seq, person_id=23)
    assert len(res["events"]) == 0, (
        f"FP 4 limb-only keypoints (no torso/head/shoulders) classified horizontal: {_diag(seq, res)}"
    )


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fp_webcam_legs_cropped_reaching_across_desk(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """Waist-up (legs cropped) seated person quickly reaching sideways across desk then returning."""
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = []
    for f in range(1, 160):
        s = f / 2.0
        reach = float(np.sin(np.pi * np.clip((s - 20.0) / 14.0, 0.0, 1.0)))
        k = make_pose(tilt_deg=0.0, waist_bend_deg=35.0 * reach, cx=320.0)
        k[13:17] = 0.0  # legs cropped
        k[9, 0] += 80.0 * reach
        k[10, 0] += 60.0 * reach
        seq.append(k)

    res = _run_visible_seq(tr, seq, person_id=24)
    assert len(res["events"]) == 0, f"FP legs-cropped reaching across desk: {_diag(seq, res)}"


# ===========================================================================
# 6. HEAVY OCCLUSION FLICKER, YOLO KEYPOINT JITTER/NOISE, CAMERA SHAKE
# ===========================================================================


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fp_heavy_occlusion_flicker_during_standing_and_slow_lie(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """
    Intermittent heavy occlusion (frames randomly dropping to conf=0.08 or <4 valid kpts)
    while standing or slowly lying down (~2.6s) must NOT trigger a false fall.
    """
    rng = np.random.default_rng(42)
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = []
    for f in range(1, 220):
        s = f / 2.0
        slow_p = float(np.clip((s - 20.0) / 42.0, 0.0, 1.0))
        if rng.random() < 0.35:
            # Heavy occlusion frame (low conf)
            k = make_pose(tilt_deg=85.0 * slow_p, conf=0.08, cx=320.0)
        else:
            k = make_pose(tilt_deg=85.0 * slow_p, conf=0.88, cx=320.0)
        seq.append(k)

    res = run_single_person_sequence(tr, seq, person_id=25)
    assert len(res["events"]) == 0, f"FP occlusion flicker during slow lie: {_diag(seq, res)}"


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fp_yolo_keypoint_jitter_and_left_right_swap_noise(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """
    Continuous YOLO keypoint jitter (sigma=10px) + occasional L/R shoulder/hip swap
    while standing, sitting, and slowly lying down (~2.8s) must NOT trigger a fall.
    """
    rng = np.random.default_rng(123)
    # (a) Sitting with jitter + L/R swaps
    tr1 = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq1 = []
    for f in range(1, 170):
        s = f / 2.0
        p = float(np.clip((s - 20.0) / 8.0, 0.0, 1.0))
        k = make_pose(knee_bend=0.85 * p, waist_bend_deg=15.0 * p, cx=320.0, jitter=rng.normal(0.0, 10.0, (17, 2)))
        if f % 9 == 0:
            k[[5, 6]] = k[[6, 5]]
            k[[11, 12]] = k[[12, 11]]
        seq1.append(k)
    res1 = run_single_person_sequence(tr1, seq1, person_id=26)
    assert len(res1["events"]) == 0, f"FP YOLO jitter + L/R swap while sitting: {_diag(seq1, res1)}"

    # (b) Slow controlled lie-down (~2.8s) with moderate YOLO keypoint jitter (sigma=8px)
    tr2 = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq2 = []
    for f in range(1, 220):
        s = f / 2.0
        slow_p = float(np.clip((s - 20.0) / 42.0, 0.0, 1.0))
        k = make_pose(tilt_deg=85.0 * slow_p, cx=320.0, jitter=rng.normal(0.0, 8.0, (17, 2)))
        seq2.append(k)
    res2 = run_single_person_sequence(tr2, seq2, person_id=27)
    assert len(res2["events"]) == 0, f"FP YOLO jitter during slow lie-down: {_diag(seq2, res2)}"


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fp_camera_shake_global_shift(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """
    Sudden camera shake / tripod bump (global pixel shift +-30px) while a person is:
      (a) standing/sitting upright
      (b) slowly lying down on bed (~2.8s)
    must NOT turn a non-fall into a false alarm!
    """
    rng = np.random.default_rng(999)
    # (a) Standing/sitting with heavy camera shake
    tr1 = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq1 = []
    for f in range(1, 160):
        shift = rng.normal(0.0, 28.0, (1, 2)) if 40 <= f <= 90 else np.zeros((1, 2))
        k = make_pose(knee_bend=0.6, waist_bend_deg=15.0, cx=320.0)
        k[:, :2] += shift.astype(np.float32)
        seq1.append(k)
    res1 = run_single_person_sequence(tr1, seq1, person_id=28)
    assert len(res1["events"]) == 0, f"FP camera shake while seated: {_diag(seq1, res1)}"

    # (b) Slow controlled lie-down (~2.8s) with a sudden global camera bump/pan
    tr2 = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq2 = []
    for f in range(1, 220):
        s = f / 2.0
        slow_p = float(np.clip((s - 20.0) / 42.0, 0.0, 1.0))
        k = make_pose(tilt_deg=85.0 * slow_p, cx=320.0)
        if 70 <= f <= 115:
            # Global camera shake/pan (+/- 32 px sinusoidal vibration)
            dx = 32.0 * float(np.sin((f - 70) * 0.9))
            dy = 22.0 * float(np.cos((f - 70) * 1.1))
            k[:, 0] += dx
            k[:, 1] += dy
        seq2.append(k)
    res2 = run_single_person_sequence(tr2, seq2, person_id=29)
    assert len(res2["events"]) == 0, f"FP camera shake during slow lie-down: {_diag(seq2, res2)}"


# ===========================================================================
# 7. LOW-FPS (10-15 FPS) AND HIGH-FPS (60 FPS) TIMELINES
# ===========================================================================


@pytest.mark.parametrize("fps", [10.0, 15.0], ids=["10fps", "15fps"])
@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fp_low_fps_slow_lie_down_and_fast_sit(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, fps: float, use_stub: bool
) -> None:
    """At 10–15 FPS, a 2.8s slow controlled lie-down and fast sit must NOT trigger false alarms."""
    # (a) Slow controlled lie-down over 2.8 real seconds
    tr1 = _make_tracker(classifier, system_config, use_stub=use_stub)
    total_f = int(round(9.0 * fps))
    seq1 = []
    for f in range(1, total_f + 1):
        t = f / fps
        p = float(np.clip((t - 2.0) / 2.8, 0.0, 1.0))
        seq1.append(make_pose(tilt_deg=85.0 * p, cx=320.0))
    res1 = run_single_person_sequence(tr1, seq1, person_id=30, fps=fps)
    assert len(res1["events"]) == 0, f"FP low-FPS ({fps}) slow lie-down: {_diag(seq1, res1)}"

    # (b) Fast sit onto chair at low FPS
    tr2 = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq2 = []
    for f in range(1, int(round(7.0 * fps)) + 1):
        t = f / fps
        p = float(np.clip((t - 2.0) / 0.45, 0.0, 1.0))
        seq2.append(make_pose(knee_bend=0.9 * p, waist_bend_deg=20.0 * p, cx=320.0))
    res2 = run_single_person_sequence(tr2, seq2, person_id=31, fps=fps)
    assert len(res2["events"]) == 0, f"FP low-FPS ({fps}) fast sit: {_diag(seq2, res2)}"


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fp_high_fps_60_slow_lie_and_brief_0_18s_glitch(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """
    At 60 FPS:
      (a) Slow controlled lie-down over 2.8 real seconds must NOT trigger a fall.
      (b) A brief 0.18s horizontal pose glitch (11 frames at 60 FPS — equivalent to only
          ~5 frames at 30 FPS) followed immediately by standing upright must NOT confirm
          a fall just because step counters (3+2 strided steps) are frame-based rather than
          time-normalized!
    """
    fps = 60.0
    # (a) Slow lie-down over 2.8s at 60 FPS
    tr1 = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq1 = []
    for f in range(1, int(round(7.0 * fps)) + 1):
        t = f / fps
        p = float(np.clip((t - 1.5) / 2.8, 0.0, 1.0))
        seq1.append(make_pose(tilt_deg=85.0 * p, cx=320.0))
    res1 = run_single_person_sequence(tr1, seq1, person_id=32, fps=fps)
    assert len(res1["events"]) == 0, f"FP 60 FPS slow lie-down: {_diag(seq1, res1)}"

    # (b) Brief 0.18s horizontal dip/glitch at 60 FPS, immediately back upright
    tr2 = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq2 = []
    for f in range(1, int(round(4.5 * fps)) + 1):
        t = f / fps
        if 1.50 <= t < 1.60:
            # 0.10s rapid transition
            p = (t - 1.50) / 0.10
            seq2.append(make_pose(tilt_deg=85.0 * p, cx=320.0))
        elif 1.60 <= t <= 1.78:
            # 0.18s brief horizontal pose (too short to be a sustained post-impact fall!)
            seq2.append(make_pose(tilt_deg=85.0, cx=320.0))
        else:
            seq2.append(make_pose(tilt_deg=0.0, cx=320.0))
    res2 = run_single_person_sequence(tr2, seq2, person_id=33, fps=fps)
    assert len(res2["events"]) == 0, (
        f"FP 60 FPS brief 0.18s dip confirmed due to unscaled frame-count gates: {_diag(seq2, res2)}"
    )


# ===========================================================================
# 8. MULTI-PERSON INTERACTIONS: CROSSING, HUGGING, TRACK STEAL, BYSTANDER, ID STORM
# ===========================================================================


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fp_two_people_crossing_and_hugging(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """Two people walking past each other (full bbox overlap) and hugging must emit 0 falls."""
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    fps = 30.0
    events: list[FallConfirmationEvent] = []

    for f in range(1, 180):
        t = f / fps
        s = f / 2.0
        if s < 45.0:
            # Crossing paths left <-> right
            cx1 = 160.0 + 7.0 * s
            cx2 = 480.0 - 7.0 * s
            k1 = make_pose(tilt_deg=0.0, cx=cx1)
            k2 = make_pose(tilt_deg=0.0, cx=cx2)
        else:
            # Hugging closely (slight 15 deg mutual lean, overlapping bboxes) then separating
            hug = float(np.sin(np.pi * np.clip((s - 45.0) / 20.0, 0.0, 1.0)))
            k1 = make_pose(tilt_deg=0.0, waist_bend_deg=15.0 * hug, cx=310.0 + 8.0 * hug)
            k2 = make_pose(tilt_deg=0.0, waist_bend_deg=-15.0 * hug, cx=330.0 - 8.0 * hug)
        _, evts = tr.process_detections(
            track_ids=np.array([1, 2], dtype=np.int64),
            bboxes_xyxy=np.stack([bbox_from_kpts(k1), bbox_from_kpts(k2)], axis=0),
            keypoints_batch=np.stack([k1, k2], axis=0),
            now_mono=t,
            now_wall=1700000000.0 + t,
        )
        events.extend(evts)

    assert len(events) == 0, f"FP two people crossing/hugging: {events}"


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fp_person_standing_near_someone_already_lying_no_track_steal(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """
    Person A (ID=1) is ALREADY lying calmly on a bed/mat from frame 1 (no fall).
    Person B (ID=2) walks up and stands right next to Person A, then leaves (ID=2 lost).
    At the same moment, Person A suffers a ByteTrack ID switch (ID=1 -> ID=3).
    Person A (ID=3) MUST relink to ID=1 (the lying track), NOT steal standing Person B's
    track (ID=2), and MUST NOT trigger a false fall alarm!
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    fps = 30.0
    events: list[FallConfirmationEvent] = []

    k_lying = make_pose(tilt_deg=85.0, cx=300.0, ankle_y=420.0)
    k_stand = make_pose(tilt_deg=0.0, cx=350.0, ankle_y=420.0)

    # Phase 1: Both visible for 60 frames (Person A lying, Person B standing right next to A)
    for f in range(1, 61):
        t = f / fps
        _, evts = tr.process_detections(
            track_ids=np.array([1, 2], dtype=np.int64),
            bboxes_xyxy=np.stack([bbox_from_kpts(k_lying), bbox_from_kpts(k_stand)], axis=0),
            keypoints_batch=np.stack([k_lying, k_stand], axis=0),
            now_mono=t,
            now_wall=1700000000.0 + t,
        )
        events.extend(evts)

    # Phase 2: Person B disappears; Person A's ID switches from 1 -> 3
    for f in range(61, 130):
        t = f / fps
        ui, evts = tr.process_detections(
            track_ids=np.array([3], dtype=np.int64),
            bboxes_xyxy=bbox_from_kpts(k_lying)[None, :],
            keypoints_batch=k_lying[None, :, :],
            now_mono=t,
            now_wall=1700000000.0 + t,
        )
        events.extend(evts)
        assert ui[0].person_id == 1, f"Lying person stole standing Person B's ID: got {ui[0].person_id}"

    assert len(events) == 0, f"FP track steal near already-lying person: {events}"


def test_fp_bystander_walking_past_fallen_person_even_after_0_6s_occlusion(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig
) -> None:
    """
    Person A (ID=1) falls (axial/compact) and reaches FALL_CONFIRMED.
    Then Person A is occluded for 0.60s (> 0.50s, <= 1.0s id_switch_relink_seconds)
    while an upright walking bystander (aspect ~ 0.61, vertical torso) passes right
    past/in front of Person A's coordinates with a new tracker ID=3.
    The upright bystander MUST NOT steal Person A's FALL_CONFIRMED status or person_id=1!
    """
    tr = _make_tracker(classifier, system_config, use_stub=True, stub_prob=0.96)
    fps = 30.0
    t = 0.0
    confirmed = False

    for f in range(1, 100):
        t = f / fps
        s = f / 2.0
        prog = float(np.clip((s - 20.0) / 6.0, 0.0, 1.0))
        k_a = make_pose(tilt_deg=15.0 * prog, axial_scale_y=1.0 - 0.72 * prog, cx=320.0, ankle_y=420.0)
        _, evts = tr.process_detections(
            track_ids=np.array([1], dtype=np.int64),
            bboxes_xyxy=bbox_from_kpts(k_a)[None, :],
            keypoints_batch=k_a[None, :, :],
            now_mono=t,
            now_wall=1700000000.0 + t,
        )
        if evts:
            confirmed = True
            break
    assert confirmed, "Precondition: Person A must reach FALL_CONFIRMED"

    # Person A is occluded for 0.60s (> 0.50s); upright walking bystander passes right in front of A
    a_bbox = tr.tracks[1].last_bbox_xyxy
    assert a_bbox is not None
    a_cx = 0.5 * float(a_bbox[0] + a_bbox[2])
    a_cy = 0.5 * float(a_bbox[1] + a_bbox[3])

    t += 0.60
    k_b = _make_articulated(
        ank_l=(a_cx - 32.0, a_cy + 80.0),
        ank_r=(a_cx + 32.0, a_cy + 80.0),
        knee_l=(a_cx - 16.0, a_cy + 40.0),
        knee_r=(a_cx + 16.0, a_cy + 40.0),
        hip=(a_cx, a_cy),
        sh=(a_cx, a_cy - 54.0),
        hd=(a_cx, a_cy - 78.0),
        wr_l=(a_cx - 45.0, a_cy - 5.0),
        wr_r=(a_cx + 45.0, a_cy - 5.0),
    )
    ui_b, evts_b = tr.process_detections(
        track_ids=np.array([3], dtype=np.int64),
        bboxes_xyxy=bbox_from_kpts(k_b)[None, :],
        keypoints_batch=k_b[None, :, :],
        now_mono=t,
        now_wall=1700000000.0 + t,
    )
    assert len(evts_b) == 0
    assert ui_b[0].person_id == 3, (
        f"BYSTANDER STEAL BUG at dt=0.60s: upright walking bystander (raw_id=3) stole "
        f"fallen Person A's person_id={ui_b[0].person_id}, status={ui_b[0].status.name}!"
    )
    assert ui_b[0].status != PersonStatus.FALL_CONFIRMED, (
        f"BYSTANDER CONTAMINATION BUG: upright bystander inherited FALL_CONFIRMED at dt=0.60s!"
    )


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_fp_id_switch_storm_standing_walking_and_sitting(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """
    ID switch storm: tracker emits a brand-new raw ID every 3 frames (50 ID changes)
    while a person walks and sits down quickly. Must produce 0 false fall alarms.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    fps = 30.0
    events: list[FallConfirmationEvent] = []
    raw_id = 10

    for f in range(1, 160):
        t = f / fps
        if f % 3 == 0:
            raw_id += 1
        s = f / 2.0
        if s < 35.0:
            k = make_pose(tilt_deg=0.0, cx=200.0 + 3.0 * s)
        else:
            p = float(np.clip((s - 35.0) / 6.0, 0.0, 1.0))
            k = make_pose(knee_bend=0.85 * p, waist_bend_deg=15.0 * p, cx=305.0)
        _, evts = tr.process_detections(
            track_ids=np.array([raw_id], dtype=np.int64),
            bboxes_xyxy=bbox_from_kpts(k)[None, :],
            keypoints_batch=k[None, :, :],
            now_mono=t,
            now_wall=1700000000.0 + t,
        )
        events.extend(evts)

    assert len(events) == 0, f"FP during ID switch storm: {events}"


# ===========================================================================
# 9. BLUR-FALL RECOVERY PATH (Path B in `_try_relink_switched_track`) TRAPS
# ===========================================================================


def test_fp_blur_recovery_must_not_fire_after_slow_walk_or_adl_suppressed(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig
) -> None:
    """
    Blur-fall recovery trap #1:
    Person A walks gently across the room (horizontal velocity ~ 0.035 >= 0.025, NO rapid
    fall kinematics — even if BiLSTM emits one high-prob window it is ADL_SUPPRESSED!).
    Person A exits behind a sofa. 1.5s later, Person B (already resting on the sofa/floor
    below) appears as a new track ID=2 while BiLSTM outputs low prob (0.05).
    Path B MUST NOT promote a slow-walking / ADL_SUPPRESSED track into `verifying_post_impact`
    and fire a false FALL_CONFIRMED on Person B!
    """
    step_probs = {"phase": "walk"}

    def prob_fn(_step: int) -> float:
        return 0.72 if step_probs["phase"] == "walk" else 0.05

    tr = _make_tracker(classifier, system_config, use_stub=True, stub_prob=prob_fn)
    fps = 30.0
    t = 0.0

    # Person A walks gently upright (dx = 4px/frame = 8px/strided_step -> speed ~ 0.04/step)
    for f in range(1, 60):
        t = f / fps
        k_a = make_pose(tilt_deg=0.0, cx=200.0 + 4.0 * f, ankle_y=360.0)
        _, evts = tr.process_detections(
            track_ids=np.array([1], dtype=np.int64),
            bboxes_xyxy=bbox_from_kpts(k_a)[None, :],
            keypoints_batch=k_a[None, :, :],
            now_mono=t,
            now_wall=1700000000.0 + t,
        )
        assert len(evts) == 0

    assert tr.tracks[1].consecutive_pos_windows == 0, "Precondition: slow walk must not pass rapid kinematics"

    # Person A exits behind sofa; 1.5s later Person B appears lying peacefully below (prob=0.05)
    step_probs["phase"] = "lying_b"
    t_start = t + 1.5
    k_b = make_pose(tilt_deg=85.0, cx=420.0, ankle_y=360.0)  # cy ~ 355 vs A's cy ~ 260 (dy_down ~ 95 = 0.48*H)
    events_b: list[FallConfirmationEvent] = []
    for f in range(1, 30):
        t_cur = t_start + f / fps
        _, evts = tr.process_detections(
            track_ids=np.array([2], dtype=np.int64),
            bboxes_xyxy=bbox_from_kpts(k_b)[None, :],
            keypoints_batch=k_b[None, :, :],
            now_mono=t_cur,
            now_wall=1700000000.0 + t_cur,
        )
        events_b.extend(evts)

    assert len(events_b) == 0, (
        f"BLUR RECOVERY FALSE ALARM: slow-walking ADL_SUPPRESSED Person A was blur-relinked "
        f"onto lying Person B 1.5s later and confirmed FALL with post-relink prob=0.05!"
    )


def test_fp_blur_recovery_must_not_relink_different_sized_person_child_or_distant(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig
) -> None:
    """
    Blur-fall recovery trap #2:
    Tall adult Person A (body_height=260px) has a high-prob fall-onset window and vanishes.
    1.8s later, a DIFFERENT much smaller person (e.g., child or distant background person,
    body_height=85px -> scale_ratio ~ 0.33) appears lying/crawling in the floor zone below.
    Path B MUST check body-scale compatibility and MUST NOT relink a 260px adult onto an
    85px child/distant person!
    """
    phase = {"val": "onset"}
    tr = _make_tracker(
        classifier,
        system_config,
        use_stub=True,
        stub_prob=lambda _s: 0.90 if phase["val"] == "onset" else 0.05,
    )
    fps = 30.0
    t = 0.0

    # Adult A (260px) warms up upright, then initiates rapid lean/drop for 4 frames (onset) and vanishes
    for f in range(1, 45):
        t = f / fps
        k_a = make_pose(tilt_deg=0.0, body_height=260.0, cx=320.0, ankle_y=400.0)
        tr.process_detections(
            track_ids=np.array([1], dtype=np.int64),
            bboxes_xyxy=bbox_from_kpts(k_a)[None, :],
            keypoints_batch=k_a[None, :, :],
            now_mono=t,
            now_wall=1700000000.0 + t,
        )
    for i in range(1, 7):
        t += 1.0 / fps
        k_a = make_pose(tilt_deg=35.0 * (i / 6.0), body_height=260.0, cx=320.0, ankle_y=400.0)
        tr.process_detections(
            track_ids=np.array([1], dtype=np.int64),
            bboxes_xyxy=bbox_from_kpts(k_a)[None, :],
            keypoints_batch=k_a[None, :, :],
            now_mono=t,
            now_wall=1700000000.0 + t,
        )

    # 1.8s later, a tiny child / distant person (body_height=85px) appears lying on the floor below
    phase["val"] = "child"
    t_start = t + 1.8
    k_child = make_pose(tilt_deg=85.0, body_height=85.0, cx=330.0, ankle_y=390.0)
    events: list[FallConfirmationEvent] = []
    ui_last = None
    for f in range(1, 25):
        t_cur = t_start + f / fps
        ui, evts = tr.process_detections(
            track_ids=np.array([2], dtype=np.int64),
            bboxes_xyxy=bbox_from_kpts(k_child)[None, :],
            keypoints_batch=k_child[None, :, :],
            now_mono=t_cur,
            now_wall=1700000000.0 + t_cur,
        )
        ui_last = ui[0]
        events.extend(evts)

    assert len(events) == 0, (
        f"BLUR RECOVERY SCALE-MISMATCH BUG: 260px adult relinked onto 85px child/distant person "
        f"(person_id={ui_last.person_id if ui_last else None}) and fired false FALL!"
    )


def test_fp_blur_recovery_must_not_trigger_on_single_frame_teleport(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig
) -> None:
    """
    Blur-fall recovery trap #3:
    Person A (ID=1) has a high-prob window and disappears on frame N.
    On frame N+1 (dt = 0.033s = 1 frame — NOT a motion-blur gap!), a DIFFERENT person (ID=2)
    appears lying horizontally 0.75 * H sideways and 0.45 * H below (rejected by Path A as
    too far away!). Path B MUST NOT fire on a 33ms 1-frame teleport!
    """
    phase = {"val": "a"}
    tr = _make_tracker(
        classifier,
        system_config,
        use_stub=True,
        stub_prob=lambda _s: 0.90 if phase["val"] == "a" else 0.05,
    )
    fps = 30.0
    t = 0.0

    for f in range(1, 45):
        t = f / fps
        k_a = make_pose(tilt_deg=0.0, body_height=200.0, cx=200.0, ankle_y=360.0)
        tr.process_detections(
            track_ids=np.array([1], dtype=np.int64),
            bboxes_xyxy=bbox_from_kpts(k_a)[None, :],
            keypoints_batch=k_a[None, :, :],
            now_mono=t,
            now_wall=1700000000.0 + t,
        )
    for i in range(1, 7):
        t += 1.0 / fps
        k_a = make_pose(tilt_deg=35.0 * (i / 6.0), body_height=200.0, cx=200.0, ankle_y=360.0)
        tr.process_detections(
            track_ids=np.array([1], dtype=np.int64),
            bboxes_xyxy=bbox_from_kpts(k_a)[None, :],
            keypoints_batch=k_a[None, :, :],
            now_mono=t,
            now_wall=1700000000.0 + t,
        )

    # Just 1 frame later (dt = 0.033s), a different person is lying 150px sideways and 90px below
    phase["val"] = "b"
    k_b = make_pose(tilt_deg=85.0, body_height=200.0, cx=260.0, ankle_y=365.0)
    # Center of k_b is around x=350 (dx=150 = 0.75*H > Path A max 0.55*H), y=355 (dy_down=95 = 0.48*H)
    events: list[FallConfirmationEvent] = []
    for f in range(1, 25):
        t += 1.0 / fps
        _, evts = tr.process_detections(
            track_ids=np.array([2], dtype=np.int64),
            bboxes_xyxy=bbox_from_kpts(k_b)[None, :],
            keypoints_batch=k_b[None, :, :],
            now_mono=t,
            now_wall=1700000000.0 + t,
        )
        events.extend(evts)

    assert len(events) == 0, (
        "BLUR RECOVERY 1-FRAME TELEPORT BUG: Path B bypassed Path A's distance guard at dt=0.033s!"
    )


@pytest.mark.parametrize("reappear_posture", ["standing", "sitting_upright"])
def test_fp_blur_recovery_same_person_reappears_upright_or_sitting(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, reappear_posture: str
) -> None:
    """
    Blur-fall recovery trap #4:
    Person A vanishes after a high-prob onset window, then 1.5s later the same person
    reappears standing upright or sitting upright on the floor (L-sit). Must NOT confirm a fall!
    """
    tr = _make_tracker(classifier, system_config, use_stub=True, stub_prob=0.92)
    fps = 30.0
    t = 0.0

    for f in range(1, 45):
        t = f / fps
        k_a = make_pose(tilt_deg=0.0, body_height=200.0, cx=320.0, ankle_y=420.0)
        tr.process_detections(
            track_ids=np.array([1], dtype=np.int64),
            bboxes_xyxy=bbox_from_kpts(k_a)[None, :],
            keypoints_batch=k_a[None, :, :],
            now_mono=t,
            now_wall=1700000000.0 + t,
        )
    for i in range(1, 7):
        t += 1.0 / fps
        k_a = make_pose(tilt_deg=40.0 * (i / 6.0), body_height=200.0, cx=320.0, ankle_y=420.0)
        tr.process_detections(
            track_ids=np.array([1], dtype=np.int64),
            bboxes_xyxy=bbox_from_kpts(k_a)[None, :],
            keypoints_batch=k_a[None, :, :],
            now_mono=t,
            now_wall=1700000000.0 + t,
        )

    t_start = t + 1.5
    if reappear_posture == "standing":
        k_re = make_pose(tilt_deg=0.0, body_height=200.0, cx=330.0, ankle_y=420.0)
    else:
        # Upright L-sit on floor (aspect ~ 1.0, torso completely vertical)
        k_re = _make_articulated(
            ank_l=(400.0, 420.0),
            ank_r=(406.0, 420.0),
            knee_l=(360.0, 412.0),
            knee_r=(364.0, 412.0),
            hip=(315.0, 412.0),
            sh=(318.0, 346.0),
            hd=(320.0, 318.0),
        )

    events: list[FallConfirmationEvent] = []
    for f in range(1, 30):
        t_cur = t_start + f / fps
        _, evts = tr.process_detections(
            track_ids=np.array([2], dtype=np.int64),
            bboxes_xyxy=bbox_from_kpts(k_re)[None, :],
            keypoints_batch=k_re[None, :, :],
            now_mono=t_cur,
            now_wall=1700000000.0 + t_cur,
        )
        events.extend(evts)

    assert len(events) == 0, f"FP blur recovery when reappearing {reappear_posture}: {events}"


def test_fp_blur_recovery_expired_beyond_window(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig
) -> None:
    """
    After `blur_fall_relink_seconds` (3.5s) has elapsed (e.g., dt=3.6s), a newly detected
    lying person must NOT be blur-relinked to the vanished track and must NOT fire a fall.
    """
    phase = {"val": "onset"}
    tr = _make_tracker(
        classifier,
        system_config,
        use_stub=True,
        stub_prob=lambda _s: 0.90 if phase["val"] == "onset" else 0.05,
    )
    fps = 30.0
    t = 0.0

    for f in range(1, 45):
        t = f / fps
        k_a = make_pose(tilt_deg=0.0, body_height=200.0, cx=320.0, ankle_y=400.0)
        tr.process_detections(
            track_ids=np.array([1], dtype=np.int64),
            bboxes_xyxy=bbox_from_kpts(k_a)[None, :],
            keypoints_batch=k_a[None, :, :],
            now_mono=t,
            now_wall=1700000000.0 + t,
        )
    for i in range(1, 7):
        t += 1.0 / fps
        k_a = make_pose(tilt_deg=40.0 * (i / 6.0), body_height=200.0, cx=320.0, ankle_y=400.0)
        tr.process_detections(
            track_ids=np.array([1], dtype=np.int64),
            bboxes_xyxy=bbox_from_kpts(k_a)[None, :],
            keypoints_batch=k_a[None, :, :],
            now_mono=t,
            now_wall=1700000000.0 + t,
        )

    # 3.6s later (> blur_fall_relink_seconds=3.5s, still <= max_lost_seconds=4.0s)
    phase["val"] = "late"
    t_start = t + 3.6
    k_b = make_pose(tilt_deg=85.0, body_height=200.0, cx=320.0, ankle_y=400.0)
    events: list[FallConfirmationEvent] = []
    for f in range(1, 25):
        t_cur = t_start + f / fps
        ui, evts = tr.process_detections(
            track_ids=np.array([2], dtype=np.int64),
            bboxes_xyxy=bbox_from_kpts(k_b)[None, :],
            keypoints_batch=k_b[None, :, :],
            now_mono=t_cur,
            now_wall=1700000000.0 + t_cur,
        )
        events.extend(evts)
        assert ui[0].person_id == 2, "Expired blur track (>3.5s) must not be relinked"

    assert len(events) == 0, f"FP blur recovery beyond 3.5s window: {events}"


# ===========================================================================
# 10. VISUALIZER LABEL & EDGE CLIPPING
# ===========================================================================


def test_visualizer_right_edge_label_clamp_and_edge_clipping() -> None:
    """
    Verify visualizer status pill right-edge clamping, out-of-bounds bbox clamping,
    tiny/empty frames, non-finite inputs, and that non-fall statuses do NOT draw the
    top-right red ALERT banner.
    """
    W, H = 640, 480
    base = np.zeros((H, W, 3), dtype=np.uint8)
    kpts = make_pose(cx=615.0, ankle_y=450.0)

    # 1. Person right next to right edge with a very long status label
    p_right = PersonRenderInfo(
        person_id=99,
        bbox_xyxy=np.array([610.0, 220.0, 638.0, 460.0], dtype=np.float32),
        keypoints=kpts,
        status=PersonStatus.ADL_SUPPRESSED,
        probability=0.81,
        detail_note="Upright post-motion (sit/bend/crouch)",
    )
    out = render_frame_overlay(
        frame=base,
        persons=[p_right],
        fps=30.0,
        threshold=0.4581,
        source_label="test",
        device_label="cpu",
        telegram_status="OFF",
    )
    assert out.shape == base.shape
    # Status pill (cyan-amber BGR=(230,185,40)) must be shifted left and clearly drawn inside frame
    pill_band = out[195:222, 150:639]
    amber_mask = (pill_band[:, :, 0] == 230) & (pill_band[:, :, 1] == 185) & (pill_band[:, :, 2] == 40)
    assert int(amber_mask.sum()) > 500, "Right-edge status pill was clipped away instead of clamped left"
    # Non-fall status MUST NOT render top-right red alert banner BGR=(25, 25, 230)
    top_right = out[10:55, 300:635]
    red_banner = (top_right[:, :, 0] == 25) & (top_right[:, :, 1] == 25) & (top_right[:, :, 2] == 230)
    assert int(red_banner.sum()) == 0, "Red ALERT banner must not appear when no fall is confirmed"

    # 2. Extreme out-of-bounds, negative, inverted, NaN bboxes and tiny/empty canvases
    extreme_persons = [
        PersonRenderInfo(1, np.array([-40.0, -30.0, 15.0, 20.0], dtype=np.float32), kpts, PersonStatus.NORMAL, 0.1),
        PersonRenderInfo(2, np.array([700.0, 500.0, 620.0, 470.0], dtype=np.float32), kpts, PersonStatus.VERIFYING, 0.7, "Win 1/3"),
        PersonRenderInfo(3, np.array([np.nan, 10.0, 100.0, 200.0], dtype=np.float32), kpts, PersonStatus.OCCLUDED, np.inf, "kpts=2<4"),
    ]
    out2 = render_frame_overlay(base, extreme_persons, 30.0, 0.4581, "src", "cpu", "OFF")
    assert out2.shape == base.shape

    tiny = np.zeros((24, 24, 3), dtype=np.uint8)
    out_tiny = render_frame_overlay(tiny, [p_right], 30.0, 0.4581, "src", "cpu", "OFF")
    assert out_tiny.shape == tiny.shape

    empty = np.zeros((0, 0, 3), dtype=np.uint8)
    out_empty = render_frame_overlay(empty, [p_right], 30.0, 0.4581, "src", "cpu", "OFF")
    assert out_empty.shape == empty.shape


# ===========================================================================
# 11. REAL-PIXEL VIDEO WALKING (ZERO FALSE ALARMS END-TO-END)
# ===========================================================================


def test_fp_real_pixel_standing_walk_end_to_end(tmp_path: Path) -> None:
    """End-to-end FallDetectionEngine on real-pixel walking video must emit 0 false alarms."""
    walk_mp4 = build_real_pixel_video(tmp_path / "swarm_walk.mp4", mode="standing_walk")
    cfg = SystemConfig(source=str(walk_mp4), device="cpu")
    cfg.display.show_window = False
    cfg.telegram.enabled = False
    res = FallDetectionEngine(cfg).run()
    assert res["falls_confirmed"] == 0, f"End-to-end false alarm on walking video: {res}"
