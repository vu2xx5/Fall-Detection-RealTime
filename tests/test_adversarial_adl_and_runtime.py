"""
Adversarial ADL False-Positive Traps & Runtime / Edge-Case Stress Tests.

Covers:
  1. Tricky full-body & transitional ADL false-positive scenarios (both real
     FallBiLSTMClassifier and adversarial StubBiLSTMClassifier p=0.95):
       - Fast kneeling / tying shoelaces on one knee (then standing up)
       - Fast sitting onto a low floor / sofa (upright L-sit & mild slouch)
       - Rolling over while already lying down on a bed (horizontal -> horizontal)
       - Leaning back rapidly in a reclining chair (~45 deg & ~50 deg)
       - Jumping in place / jumping jacks / fast waving
       - Deep bend with bent knees (60 deg) + 75 deg waist bend (upright_leg_block_rad test)
  2. Multi-person & tracker runtime edge cases (`anti_adl.py`):
       - Two people crossing paths / one disappearing (`_try_relink_switched_track`)
       - Track garbage collection after `max_lost_seconds`
       - Rapid repeated falls, recovery state machine, and stale impulse latch
  3. `features.py` numerical & malformed-input edge cases (`+inf`, short windows)
  4. `stream_loader.py`, `config.py`, `main.py`, and `telegram_alert.py` edge cases
  5. `visualizer.py` (`render_frame_overlay` & `draw_person_skeleton`) edge cases
"""

from __future__ import annotations

import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from anti_adl import MultiPersonFallTracker, PersonRenderInfo, PersonStatus
from config import SystemConfig, TelegramConfig
from features import (
    FEATURE_DIM,
    RAW_DIM,
    build_features,
    compute_window_kinematics,
    extract_frame_sample,
    normalize_frame,
)
from main import parse_args
from model import FallBiLSTMClassifier
from stream_loader import VideoStreamReader, normalize_video_source
from telegram_alert import TelegramAlertService
from visualizer import draw_person_skeleton, render_frame_overlay

from conftest import (
    StubBiLSTMClassifier,
    bbox_from_kpts,
    make_pose,
    run_single_person_sequence,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_tracker(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    use_stub: bool,
    stub_prob: float = 0.95,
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
    """Build a biomechanically articulated 17-keypoint COCO skeleton in pixel space."""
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


def _format_diag(seq: list[np.ndarray], res: dict) -> str:
    """Summarize peak pose geometry and tracker kinematics for clear failure diagnostics."""
    samples = [extract_frame_sample(k) for k in seq]
    idx = int(np.argmax([s.torso_angle for s in samples]))
    s_pk = samples[idx]
    tr = res["track"]
    ref_h = tr.ref_standing_h_px if tr and tr.ref_standing_h_px else 0.0
    h_ratio = (s_pk.h_px / ref_h) if ref_h > 0 else 0.0
    evt_info = ""
    if res["events"]:
        ev = res["events"][0]
        k = ev.kinematics
        evt_info = (
            f" | event0(conf={ev.confidence:.3f}, vel={k.max_core_velocity:.3f}, "
            f"dangle={k.max_torso_angle_rate:.3f}, damped_dasp={k.max_damped_aspect_rate:.3f}, "
            f"curr_asp={k.curr_aspect:.2f}, curr_ta={np.degrees(k.curr_torso_angle):.1f}deg, "
            f"curr_tdy={k.curr_torso_dy:.2f})"
        )
    return (
        f"events={len(res['events'])}, max_prob={res['max_prob']:.3f}, "
        f"peak_frame={idx}(asp={s_pk.aspect:.2f}, ta={np.degrees(s_pk.torso_angle):.1f}deg, "
        f"tdy={s_pk.torso_dy:.2f}, leg_ang={np.degrees(s_pk.leg_angle):.1f}deg, "
        f"leg_dy_ratio={s_pk.leg_dy_ratio:.2f}, h_px={s_pk.h_px:.1f}, h/ref_h={h_ratio:.2f})"
        f"{evt_info}"
    )


# ===========================================================================
# 1. TRICKY FULL-BODY & TRANSITIONAL ADL FALSE-POSITIVE TRAPS
# ===========================================================================


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_adl_fast_kneeling_tying_shoelaces(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    use_stub: bool,
) -> None:
    """
    Fast kneeling onto one knee to tie shoelaces (0.47s drop, 1.7s hold reaching shoe,
    then standing back up) must NOT trigger a fall alarm.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub, stub_prob=0.95)
    seq: list[np.ndarray] = []
    for f_idx in range(1, 200):
        s = f_idx / 2.0
        if s < 22.0:
            p = 0.0
        elif s < 29.0:
            p = (s - 22.0) / 7.0
        elif s < 55.0:
            p = 1.0
        elif s < 67.0:
            p = 1.0 - (s - 55.0) / 12.0
        else:
            p = 0.0

        ank_r = (325.0 + 30.0 * p, 420.0)
        ank_l = (315.0 - 47.0 * p, 420.0 - 5.0 * p)
        knee_r = (326.0 + 29.0 * p, 372.0 + 3.0 * p)
        knee_l = (314.0 + 1.0 * p, 372.0 + 46.0 * p)
        hip = (320.0 - 8.0 * p, 324.0 + 44.0 * p)
        sh = (320.0 + 45.0 * p, 258.0 + 74.0 * p)
        hd = (320.0 + 68.0 * p, 230.0 + 88.0 * p)
        el_l = (326.0 + 34.0 * p, 291.0 + 78.0 * p)
        el_r = (314.0 + 44.0 * p, 291.0 + 78.0 * p)
        wr_l = (328.0 + 30.0 * p, 324.0 + 84.0 * p)
        wr_r = (312.0 + 46.0 * p, 324.0 + 84.0 * p)
        seq.append(
            _make_articulated_pose(ank_l, ank_r, knee_l, knee_r, hip, sh, hd, el_l, el_r, wr_l, wr_r)
        )

    res = run_single_person_sequence(tr, seq, person_id=101)
    assert len(res["events"]) == 0, f"FALSE POSITIVE on fast kneeling/shoelaces: {_format_diag(seq, res)}"
    assert PersonStatus.FALL_CONFIRMED not in res["statuses"]


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_adl_fast_sit_low_floor_upright_lsit(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    use_stub: bool,
) -> None:
    """
    Fast controlled sit-down onto a low bed/floor with legs extended forward (L-sit)
    and torso remaining upright must NOT trigger a fall alarm.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub, stub_prob=0.95)
    seq: list[np.ndarray] = []
    for f_idx in range(1, 180):
        s = f_idx / 2.0
        p = float(np.clip((s - 22.0) / 6.0, 0.0, 1.0) ** 1.2)
        ank_r = (325.0 + 88.0 * p, 420.0)
        ank_l = (315.0 + 82.0 * p, 420.0)
        knee_r = (326.0 + 44.0 * p, 372.0 + 42.0 * p)
        knee_l = (314.0 + 40.0 * p, 372.0 + 42.0 * p)
        hip = (320.0 - 5.0 * p, 324.0 + 88.0 * p)
        sh = (320.0 + 4.0 * p, 258.0 + 88.0 * p)
        hd = (320.0 + 6.0 * p, 230.0 + 88.0 * p)
        seq.append(_make_articulated_pose(ank_l, ank_r, knee_l, knee_r, hip, sh, hd))

    res = run_single_person_sequence(tr, seq, person_id=102)
    assert len(res["events"]) == 0, f"FALSE POSITIVE on fast low-floor L-sit: {_format_diag(seq, res)}"
    assert PersonStatus.FALL_CONFIRMED not in res["statuses"]


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_adl_fast_sit_low_sofa_casual_slouch(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    use_stub: bool,
) -> None:
    """
    Fast plopping onto a low sofa with a casual 25 deg relaxed torso lean must NOT trigger a fall.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub, stub_prob=0.95)
    seq: list[np.ndarray] = []
    for f_idx in range(1, 180):
        s = f_idx / 2.0
        p = float(np.clip((s - 22.0) / 6.0, 0.0, 1.0) ** 1.2)
        ank_r = (325.0 + 65.0 * p, 420.0)
        ank_l = (315.0 + 60.0 * p, 420.0)
        knee_r = (326.0 + 38.0 * p, 372.0 + 22.0 * p)
        knee_l = (314.0 + 34.0 * p, 372.0 + 22.0 * p)
        hip = (320.0 - 10.0 * p, 324.0 + 65.0 * p)
        sh = (hip[0] - 28.0 * p, hip[1] - 60.0)
        hd = (sh[0] - 12.0 * p, sh[1] - 25.0)
        seq.append(_make_articulated_pose(ank_l, ank_r, knee_l, knee_r, hip, sh, hd))

    res = run_single_person_sequence(tr, seq, person_id=103)
    assert len(res["events"]) == 0, f"FALSE POSITIVE on fast low-sofa slouch: {_format_diag(seq, res)}"
    assert PersonStatus.FALL_CONFIRMED not in res["statuses"]


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_adl_rolling_over_already_lying_in_bed(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    use_stub: bool,
) -> None:
    """
    Person ALREADY lying horizontally on a bed who quickly rolls over (horizontal -> horizontal
    with rapid lateral shift and brief torso angle fluctuation) must NOT trigger a fall alarm.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub, stub_prob=0.95)
    seq: list[np.ndarray] = []
    for f_idx in range(1, 180):
        s = f_idx / 2.0
        roll_phase = float(np.clip((s - 30.0) / 8.0, 0.0, 1.0))
        roll_bump = float(np.sin(np.pi * roll_phase))
        cx_shift = 45.0 * roll_phase
        tilt = 86.0 - 28.0 * roll_bump
        kb = 0.25 * roll_bump
        seq.append(make_pose(tilt_deg=tilt, knee_bend=kb, cx=280.0 + cx_shift, ankle_y=380.0))

    res = run_single_person_sequence(tr, seq, person_id=104)
    assert len(res["events"]) == 0, f"FALSE POSITIVE on rolling over in bed: {_format_diag(seq, res)}"
    assert PersonStatus.FALL_CONFIRMED not in res["statuses"]


@pytest.mark.parametrize(
    "recline_deg",
    [45.0, 50.0],
    ids=["recline_45deg", "recline_50deg"],
)
@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_adl_reclining_chair_rapid_lean_back(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    use_stub: bool,
    recline_deg: float,
) -> None:
    """
    Leaning back rapidly in a reclining chair (~45–50 deg with footrest slightly raised)
    and staying reclined must NOT trigger a fall alarm.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub, stub_prob=0.95)
    seq: list[np.ndarray] = []
    for f_idx in range(1, 180):
        s = f_idx / 2.0
        p = float(np.clip((s - 22.0) / 6.0, 0.0, 1.0))
        ank_r = (380.0 + 25.0 * p, 420.0 - 30.0 * p)
        ank_l = (372.0 + 25.0 * p, 420.0 - 30.0 * p)
        knee_r = (368.0 + 10.0 * p, 376.0 - 10.0 * p)
        knee_l = (360.0 + 10.0 * p, 376.0 - 10.0 * p)
        hip = (320.0, 380.0)
        ang = np.deg2rad(recline_deg * p)
        sh = (hip[0] - 66.0 * float(np.sin(ang)), hip[1] - 66.0 * float(np.cos(ang)))
        hd = (sh[0] - 28.0 * float(np.sin(ang)), sh[1] - 28.0 * float(np.cos(ang)))
        seq.append(_make_articulated_pose(ank_l, ank_r, knee_l, knee_r, hip, sh, hd))

    res = run_single_person_sequence(tr, seq, person_id=105)
    assert len(res["events"]) == 0, (
        f"FALSE POSITIVE on rapid recliner ({recline_deg} deg): {_format_diag(seq, res)}"
    )
    assert PersonStatus.FALL_CONFIRMED not in res["statuses"]


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_adl_jumping_in_place_and_fast_waving(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    use_stub: bool,
) -> None:
    """
    Vigorous exercise (jumping jacks / jumping in place with rapid wide arm waving)
    must NOT trigger a fall alarm.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub, stub_prob=0.95)
    seq: list[np.ndarray] = []
    for f_idx in range(1, 180):
        s = f_idx / 2.0
        if 20.0 <= s <= 65.0:
            phase = (s - 20.0) * 0.9
            jump_y = 55.0 * float(abs(np.sin(phase)))
            spread = float(abs(np.sin(phase)))
            ank_l = (310.0 - 25.0 * spread, 420.0 - jump_y)
            ank_r = (330.0 + 25.0 * spread, 420.0 - jump_y)
            knee_l = (312.0 - 12.0 * spread, 372.0 - jump_y)
            knee_r = (328.0 + 12.0 * spread, 372.0 - jump_y)
            hip = (320.0, 324.0 - jump_y)
            sh = (320.0, 258.0 - jump_y)
            hd = (320.0, 230.0 - jump_y)
            el_l = (310.0 - 45.0 * spread, 285.0 - 40.0 * spread - jump_y)
            el_r = (330.0 + 45.0 * spread, 285.0 - 40.0 * spread - jump_y)
            wr_l = (305.0 - 85.0 * spread, 315.0 - 95.0 * spread - jump_y)
            wr_r = (335.0 + 85.0 * spread, 315.0 - 95.0 * spread - jump_y)
            seq.append(
                _make_articulated_pose(ank_l, ank_r, knee_l, knee_r, hip, sh, hd, el_l, el_r, wr_l, wr_r)
            )
        else:
            seq.append(make_pose(tilt_deg=0.0, cx=320.0))

    res = run_single_person_sequence(tr, seq, person_id=106)
    assert len(res["events"]) == 0, f"FALSE POSITIVE on jumping/waving: {_format_diag(seq, res)}"
    assert PersonStatus.FALL_CONFIRMED not in res["statuses"]


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.95"])
def test_adl_deep_bend_bent_knees_60deg_waist_75deg(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    use_stub: bool,
) -> None:
    """
    Bending deeply / reaching low with knees bent 60 deg (vertical shins, hips shifted back)
    and 75 deg waist bend (proper lifting posture), then standing back up must NOT trigger a fall.
    Specifically probes whether `upright_leg_block_rad=0.52` (~29.8 deg) fails when knees bend.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub, stub_prob=0.95)
    seq: list[np.ndarray] = []
    for f_idx in range(1, 180):
        s = f_idx / 2.0
        if s < 22.0:
            p = 0.0
        elif s < 29.0:
            p = (s - 22.0) / 7.0
        elif s < 45.0:
            p = 1.0
        elif s < 55.0:
            p = 1.0 - (s - 45.0) / 10.0
        else:
            p = 0.0

        thigh_ang = np.deg2rad(60.0 * p)
        ank_l = (315.0, 420.0)
        ank_r = (325.0, 420.0)
        knee_l = (ank_l[0], ank_l[1] - 48.0)
        knee_r = (ank_r[0], ank_r[1] - 48.0)
        hip = (
            320.0 - 48.0 * float(np.sin(thigh_ang)),
            420.0 - 48.0 - 48.0 * float(np.cos(thigh_ang)),
        )
        wa = np.deg2rad(75.0 * p)
        sh = (hip[0] + 66.0 * float(np.sin(wa)), hip[1] - 66.0 * float(np.cos(wa)))
        hd = (sh[0] + 28.0 * float(np.sin(wa)), sh[1] - 28.0 * float(np.cos(wa)))
        el_l = (sh[0] + 10.0 * p, sh[1] + 28.0 * p)
        el_r = (sh[0] + 16.0 * p, sh[1] + 28.0 * p)
        wr_l = (sh[0] + 22.0 * p, sh[1] + 58.0 * p)
        wr_r = (sh[0] + 32.0 * p, sh[1] + 58.0 * p)
        seq.append(
            _make_articulated_pose(ank_l, ank_r, knee_l, knee_r, hip, sh, hd, el_l, el_r, wr_l, wr_r)
        )

    res = run_single_person_sequence(tr, seq, person_id=107)
    assert len(res["events"]) == 0, (
        f"FALSE POSITIVE on deep bend with 60deg knee bend + 75deg waist: {_format_diag(seq, res)}"
    )
    assert PersonStatus.FALL_CONFIRMED not in res["statuses"]


# ===========================================================================
# 2. MULTI-PERSON & TRACKER RUNTIME EDGE CASES
# ===========================================================================


def test_relink_does_not_steal_vanished_confirmed_fall_track(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
) -> None:
    """
    Person A (ID=1) falls and reaches FALL_CONFIRMED near x=320, then disappears.
    0.27s later (< id_switch_relink_seconds=1.0), a DIFFERENT upright standing Person B
    appears with a new tracker ID=2 at x=440 (120px away).
    `_try_relink_switched_track` MUST NOT reassign Person A's canonical ID or
    FALL_CONFIRMED state onto upright Person B.
    """
    tr = _make_tracker(classifier, system_config, use_stub=True, stub_prob=0.96)
    fps = 30.0
    t = 0.0
    fall_confirmed = False

    # Drive Person A (ID=1) through warmup -> rapid fall -> FALL_CONFIRMED
    for f_idx in range(1, 100):
        t = f_idx / fps
        s = f_idx / 2.0
        prog = float(np.clip((s - 20.0) / 6.0, 0.0, 1.0))
        kpts_a = make_pose(tilt_deg=85.0 * prog, cx=320.0, ankle_y=420.0)
        ui, evts = tr.process_detections(
            track_ids=np.array([1], dtype=np.int64),
            bboxes_xyxy=bbox_from_kpts(kpts_a)[None, :],
            keypoints_batch=kpts_a[None, :, :],
            now_mono=t,
            now_wall=1700000000.0 + t,
        )
        if evts:
            fall_confirmed = True
            break

    assert fall_confirmed, "Precondition failed: Person A did not reach FALL_CONFIRMED"

    # Person A vanishes for 0.27s (8 frames); then upright standing Person B enters at x=440
    t += 0.27
    kpts_b = make_pose(tilt_deg=0.0, cx=440.0, ankle_y=420.0)
    ui_b, _ = tr.process_detections(
        track_ids=np.array([2], dtype=np.int64),
        bboxes_xyxy=bbox_from_kpts(kpts_b)[None, :],
        keypoints_batch=kpts_b[None, :, :],
        now_mono=t,
        now_wall=1700000000.0 + t,
    )

    assert len(ui_b) == 1
    assert ui_b[0].person_id == 2, (
        f"TRACK STEAL BUG: Standing Person B (raw_id=2) stole vanished fallen Person A's "
        f"person_id={ui_b[0].person_id} and status={ui_b[0].status.name}!"
    )
    assert ui_b[0].status != PersonStatus.FALL_CONFIRMED, (
        f"STATE CONTAMINATION BUG: Upright Person B inherited FALL_CONFIRMED from vanished Person A!"
    )


def test_relink_crossing_paths_does_not_merge_distinct_standing_person(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
) -> None:
    """
    Two standing people walk past each other: Person A (ID=1) exits/disappears at x=300,
    and 0.20s later a new standing Person C (ID=3) enters at x=440 (140px away, different
    height/scale). Person C should get its own fresh track instead of inheriting Person A's
    history (which also induces a synthetic 140px teleport velocity spike!).
    """
    tr = _make_tracker(classifier, system_config, use_stub=False)
    fps = 30.0
    t = 0.0

    # Warm up Person A (ID=1, tall) and Person B (ID=2, staying on far right)
    for f_idx in range(1, 50):
        t = f_idx / fps
        kpts_a = make_pose(tilt_deg=0.0, body_height=210.0, cx=300.0, ankle_y=420.0)
        kpts_b = make_pose(tilt_deg=0.0, body_height=195.0, cx=540.0, ankle_y=420.0)
        tr.process_detections(
            track_ids=np.array([1, 2], dtype=np.int64),
            bboxes_xyxy=np.stack([bbox_from_kpts(kpts_a), bbox_from_kpts(kpts_b)], axis=0),
            keypoints_batch=np.stack([kpts_a, kpts_b], axis=0),
            now_mono=t,
            now_wall=1700000000.0 + t,
        )

    # Person A disappears; 0.20s later Person C (ID=3, shorter, 140px away) appears
    t += 0.20
    kpts_b = make_pose(tilt_deg=0.0, body_height=195.0, cx=540.0, ankle_y=420.0)
    kpts_c = make_pose(tilt_deg=0.0, body_height=150.0, cx=440.0, ankle_y=420.0)
    ui, _ = tr.process_detections(
        track_ids=np.array([2, 3], dtype=np.int64),
        bboxes_xyxy=np.stack([bbox_from_kpts(kpts_b), bbox_from_kpts(kpts_c)], axis=0),
        keypoints_batch=np.stack([kpts_b, kpts_c], axis=0),
        now_mono=t,
        now_wall=1700000000.0 + t,
    )

    by_idx = {i: item for i, item in enumerate(ui)}
    assert by_idx[1].person_id == 3, (
        f"TRACK STEAL BUG: New standing Person C (raw_id=3, 140px away, different height) "
        f"stole vanished Person A's track person_id={by_idx[1].person_id}!"
    )


def test_track_garbage_collection_after_max_lost_seconds(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
) -> None:
    """
    Tracks absent for <= max_lost_seconds remain in memory; tracks absent strictly
    longer than max_lost_seconds are garbage-collected even on frames with 0 detections.
    """
    system_config.pose.max_lost_seconds = 4.0
    tr = _make_tracker(classifier, system_config, use_stub=False)

    k1 = make_pose(cx=200.0)
    k2 = make_pose(cx=500.0)
    tr.process_detections(
        track_ids=np.array([10, 20], dtype=np.int64),
        bboxes_xyxy=np.stack([bbox_from_kpts(k1), bbox_from_kpts(k2)], axis=0),
        keypoints_batch=np.stack([k1, k2], axis=0),
        now_mono=10.0,
        now_wall=1700000010.0,
    )
    assert set(tr.tracks.keys()) == {10, 20}

    # At exact boundary dt == 4.0s (only ID=20 seen): ID=10 must still be kept
    tr.process_detections(
        track_ids=np.array([20], dtype=np.int64),
        bboxes_xyxy=bbox_from_kpts(k2)[None, :],
        keypoints_batch=k2[None, :, :],
        now_mono=14.0,
        now_wall=1700000014.0,
    )
    assert 10 in tr.tracks and 20 in tr.tracks

    # At dt == 4.05s > max_lost_seconds: ID=10 must be evicted, ID=20 remains
    tr.process_detections(
        track_ids=np.array([20], dtype=np.int64),
        bboxes_xyxy=bbox_from_kpts(k2)[None, :],
        keypoints_batch=k2[None, :, :],
        now_mono=14.05,
        now_wall=1700000014.05,
    )
    assert 10 not in tr.tracks and 20 in tr.tracks

    # Empty detection frame at dt == 4.10s after ID=20 was last seen (14.05 + 4.10 = 18.15)
    tr.process_detections(
        track_ids=np.empty((0,), dtype=np.int64),
        bboxes_xyxy=np.empty((0, 4), dtype=np.float32),
        keypoints_batch=np.empty((0, 17, 3), dtype=np.float32),
        now_mono=18.15,
        now_wall=1700000018.15,
    )
    assert len(tr.tracks) == 0


def test_recovery_and_rapid_repeated_falls_state_machine(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
) -> None:
    """
    Verify complete state machine lifecycle across repeated falls:
      1. First rapid fall -> FALL_CONFIRMED (event #1).
      2. Standing upright BEFORE `min_alert_display_seconds` (4.0s) keeps FALL_CONFIRMED.
      3. Interrupted upright streak (a brief bend at step 5/8) resets `recovery_upright_streak`.
      4. Sustained upright for 8 strided steps after 4.0s -> transitions to NORMAL ('Recovered').
      5. Second rapid fall -> emits event #2 cleanly.
    """
    tr = _make_tracker(classifier, system_config, use_stub=False)
    fps = 30.0
    events = []
    frame_no = 0

    def step_pose(kpts: np.ndarray) -> tuple[PersonStatus, str]:
        nonlocal frame_no
        frame_no += 1
        t = frame_no / fps
        ui, evts = tr.process_detections(
            track_ids=np.array([7], dtype=np.int64),
            bboxes_xyxy=bbox_from_kpts(kpts)[None, :],
            keypoints_batch=kpts[None, :, :],
            now_mono=t,
            now_wall=1700000000.0 + t,
        )
        events.extend(evts)
        return ui[0].status, ui[0].detail_note

    # Phase 1: Warmup standing (40 frames) + rapid fall #1 (14 frames) + stay down (36 frames)
    for _ in range(40):
        step_pose(make_pose(tilt_deg=0.0))
    for i in range(1, 15):
        step_pose(make_pose(tilt_deg=85.0 * (i / 14.0)))
    for _ in range(36):
        step_pose(make_pose(tilt_deg=85.0))

    assert len(events) == 1, f"Expected 1st fall confirmation, got {len(events)}"
    track = tr.tracks[7]
    assert track.fall_confirmed is True
    confirm_t = track.fall_confirmed_time

    # Phase 2: Stand upright immediately while elapsed < min_alert_display_seconds (4.0s)
    # Must NOT recover early!
    while (frame_no / fps) - confirm_t < (system_config.anti_adl.min_alert_display_seconds - 0.3):
        st, _ = step_pose(make_pose(tilt_deg=0.0))
        assert st == PersonStatus.FALL_CONFIRMED, "Recovered prematurely before min_alert_display_seconds"

    # Advance just past min_alert_display_seconds
    while (frame_no / fps) - confirm_t < system_config.anti_adl.min_alert_display_seconds:
        step_pose(make_pose(tilt_deg=0.0))

    # Phase 3: 5 upright strided steps (10 frames), then interrupt with a horizontal/bent pose
    for _ in range(10):
        step_pose(make_pose(tilt_deg=0.0))
    assert track.fall_confirmed is True
    assert 0 < track.recovery_upright_streak < system_config.anti_adl.recovery_upright_steps

    # Interrupt streak with 2 bent frames (1 strided tick)
    for _ in range(2):
        step_pose(make_pose(tilt_deg=60.0))
    assert track.recovery_upright_streak == 0, "Interrupted recovery did not reset upright streak"
    assert track.fall_confirmed is True

    # Phase 4: Complete full recovery (10 strided steps = 20 upright frames)
    recovered_note = ""
    for _ in range(20):
        st, note = step_pose(make_pose(tilt_deg=0.0))
        if note == "Recovered":
            recovered_note = note
    assert track.fall_confirmed is False
    assert recovered_note == "Recovered"

    # Wait 30 frames standing to flush window, then trigger rapid fall #2
    for _ in range(30):
        step_pose(make_pose(tilt_deg=0.0))
    for i in range(1, 15):
        step_pose(make_pose(tilt_deg=85.0 * (i / 14.0)))
    for _ in range(45):
        step_pose(make_pose(tilt_deg=85.0))

    assert len(events) == 2, f"Expected 2nd fall confirmation after recovery, got {len(events)}"


def test_recovery_fast_standup_does_not_leak_impulse_into_slow_lie_down(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
) -> None:
    """
    After recovering from a fall by standing up rapidly, `last_impulse_time` should NOT
    carry over stale rapid kinematics from the stand-up motion into a subsequent SLOW
    controlled lie-down and cause a false second alarm.
    """
    tr = _make_tracker(classifier, system_config, use_stub=True, stub_prob=0.96)
    fps = 30.0
    events = []
    frame_no = 0

    def step(kpts: np.ndarray) -> PersonStatus:
        nonlocal frame_no
        frame_no += 1
        t = frame_no / fps
        ui, evts = tr.process_detections(
            track_ids=np.array([8], dtype=np.int64),
            bboxes_xyxy=bbox_from_kpts(kpts)[None, :],
            keypoints_batch=kpts[None, :, :],
            now_mono=t,
            now_wall=1700000000.0 + t,
        )
        events.extend(evts)
        return ui[0].status

    # Fall #1
    for _ in range(40):
        step(make_pose(tilt_deg=0.0))
    for i in range(1, 13):
        step(make_pose(tilt_deg=85.0 * (i / 12.0)))
    for _ in range(25):
        step(make_pose(tilt_deg=85.0))
    assert len(events) == 1

    # Stay lying until 4.0s elapsed
    confirm_t = tr.tracks[8].fall_confirmed_time
    while (frame_no / fps) - confirm_t < 4.05:
        step(make_pose(tilt_deg=85.0))

    # Rapidly stand up (in 10 frames = 0.33s) and hold upright just enough to recover (16 frames)
    for i in range(1, 11):
        step(make_pose(tilt_deg=85.0 * (1.0 - i / 10.0)))
    for _ in range(16):
        step(make_pose(tilt_deg=0.0))
    assert tr.tracks[8].fall_confirmed is False, "Precondition failed: did not recover"

    # Immediately perform a VERY SLOW lie-down (80 frames = 2.67s, below rapid velocity threshold)
    for i in range(1, 81):
        step(make_pose(tilt_deg=85.0 * (i / 80.0)))
    for _ in range(20):
        step(make_pose(tilt_deg=85.0))

    assert len(events) == 1, (
        f"STALE IMPULSE BUG: Rapid stand-up during recovery latched last_impulse_time "
        f"and was not cleared on recovery, causing slow post-recovery lie-down to trigger "
        f"a 2nd false fall (total events={len(events)})!"
    )


# ===========================================================================
# 3. FEATURES.PY NUMERICAL & MALFORMED-INPUT EDGE CASES
# ===========================================================================


def test_features_inf_keypoint_does_not_produce_nan() -> None:
    """
    A corrupted keypoint with +inf coordinate must be excluded consistently by both
    `extract_frame_sample` and `normalize_frame` without emitting NaNs into `raw_52`.
    """
    kpts = make_pose(tilt_deg=0.0)
    kpts[0, 0] = np.inf  # nose x corrupted to +inf while conf=0.92

    sample = extract_frame_sample(kpts)
    assert np.all(np.isfinite(sample.raw_52)), (
        f"NaN/Inf BUG in normalize_frame/extract_frame_sample: raw_52 contains non-finite values "
        f"(nan_count={int(np.isnan(sample.raw_52).sum())}, inf_count={int(np.isinf(sample.raw_52).sum())})!"
    )

    raw_direct = normalize_frame(kpts)
    assert np.all(np.isfinite(raw_direct)), (
        f"NaN/Inf BUG in normalize_frame: non-finite output on +inf keypoint!"
    )


def test_features_malformed_inputs_and_short_windows() -> None:
    """Verify safe handling of short keypoint arrays, wrong dims, and single-frame windows."""
    # Fewer than 17 keypoints
    short_kpts = np.ones((10, 3), dtype=np.float32) * 100.0
    assert np.all(normalize_frame(short_kpts) == 0.0)
    s_short = extract_frame_sample(short_kpts)
    assert s_short.is_noisy_or_occluded is True
    assert s_short.valid_count == 0

    # Only 1 valid keypoint
    one_kpt = np.zeros((17, 3), dtype=np.float32)
    one_kpt[0] = [100.0, 100.0, 0.95]
    assert np.all(normalize_frame(one_kpt) == 0.0)

    # build_features 2D vs 3D shape consistency and invalid dim check
    raw_2d = np.stack([normalize_frame(make_pose(tilt_deg=float(i))) for i in range(10)], axis=0)
    feat_2d = build_features(raw_2d)
    feat_3d = build_features(raw_2d[None, ...])
    assert feat_2d.shape == (10, FEATURE_DIM)
    assert feat_3d.shape == (1, 10, FEATURE_DIM)
    np.testing.assert_allclose(feat_2d, feat_3d[0], atol=1e-6)

    with pytest.raises(ValueError, match="Expected raw feature dim"):
        build_features(np.zeros((2, 10, RAW_DIM - 1), dtype=np.float32))

    # compute_window_kinematics with n=1 sample returns zeros without crashing
    single_s = extract_frame_sample(make_pose(tilt_deg=0.0))
    kin1 = compute_window_kinematics([single_s], feat_2d)
    assert kin1.max_core_velocity == 0.0
    assert kin1.max_torso_angle_rate == 0.0
    assert kin1.max_damped_aspect_rate == 0.0


# ===========================================================================
# 4. STREAM_LOADER, CONFIG, MAIN, AND TELEGRAM_ALERT EDGE CASES
# ===========================================================================


def test_normalize_video_source_standard_cases() -> None:
    """Check integer webcams, whitespace-padded strings, network schemes, files, and negatives."""
    assert normalize_video_source(0) == (0, True)
    assert normalize_video_source(2) == (2, True)
    assert normalize_video_source("0") == (0, True)
    assert normalize_video_source("  1  ") == (1, True)
    assert normalize_video_source("RTSP://10.0.0.1:554/stream") == ("RTSP://10.0.0.1:554/stream", True)
    assert normalize_video_source("rtsps://cam/1") == ("rtsps://cam/1", True)
    assert normalize_video_source("http://cam/mjpeg") == ("http://cam/mjpeg", True)
    assert normalize_video_source("https://cam/live") == ("https://cam/live", True)
    assert normalize_video_source("rtmp://cam/live") == ("rtmp://cam/live", True)
    assert normalize_video_source("/tmp/clip.mp4") == ("/tmp/clip.mp4", False)
    assert normalize_video_source("-1") == ("-1", False)


def test_normalize_video_source_unicode_digit_does_not_crash() -> None:
    """Unicode superscript digit '²' satisfies str.isdigit() but crashes int('²') with ValueError."""
    parsed, is_live = normalize_video_source("²")
    assert parsed == "²" and is_live is False


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("rtsp://admin:pass123@192.168.1.10:554/stream1", "rtsp://***@192.168.1.10:554/stream1"),
        ("rtsp://admin:p@ssword@192.168.1.10:554/stream1", "rtsp://***@192.168.1.10:554/stream1"),
        ("rtmp://user:secret99@10.0.0.5:1935/live", "rtmp://***@10.0.0.5:1935/live"),
        ("https://cam.example.com/feed?email=foo@bar.com", "https://cam.example.com/feed?email=foo@bar.com"),
        (" 0 ", "Webcam #0"),
    ],
    ids=[
        "rtsp_standard",
        "rtsp_password_contains_at",
        "rtmp_credentials",
        "https_query_at_not_credentials",
        "whitespace_webcam_index",
    ],
)
def test_source_label_redaction_and_normalization(source: str, expected: str) -> None:
    """Verify SystemConfig.source_label redacts credentials safely and matches stream_loader."""
    actual = SystemConfig(source=source).source_label
    assert actual == expected, f"source_label({source!r}) = {actual!r}, expected {expected!r}"


def test_video_stream_reader_invalid_source_and_local_eof(tmp_path: Path) -> None:
    """Invalid paths raise RuntimeError; valid local video reads all frames then clean EOF."""
    with pytest.raises(RuntimeError, match="Unable to open video source"):
        VideoStreamReader("/nonexistent/definitely_missing_video_12345.mp4")

    with pytest.raises(RuntimeError, match="Unable to open video source"):
        VideoStreamReader("")

    # Write a tiny 5-frame local video and read sequentially to EOF
    vid_path = tmp_path / "tiny.mp4"
    vw = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (160, 120))
    assert vw.isOpened()
    for i in range(5):
        vw.write(np.full((120, 160, 3), i * 40, dtype=np.uint8))
    vw.release()

    frames_read = 0
    with VideoStreamReader(str(vid_path)) as reader:
        assert reader.is_live is False
        assert reader.is_network_stream is False
        assert reader.width == 160 and reader.height == 120
        while True:
            ok, frame = reader.read()
            if not ok:
                assert frame is None
                break
            assert frame is not None and frame.shape == (120, 160, 3)
            frames_read += 1
    assert frames_read == 5


def test_video_stream_reader_rtsp_error_does_not_leak_credentials() -> None:
    """
    When opening a failing RTSP URL with embedded credentials, the raised RuntimeError
    should NOT leak the plaintext password into logs/tracebacks.
    """
    fake_cap = MagicMock()
    fake_cap.isOpened.return_value = False
    secret_url = "rtsp://admin:SuperSecret99@127.0.0.1:554/stream1"

    with patch("stream_loader.cv2.VideoCapture", return_value=fake_cap):
        with pytest.raises(RuntimeError) as exc_info:
            VideoStreamReader(secret_url)

    assert "SuperSecret99" not in str(exc_info.value), (
        f"CREDENTIAL LEAK BUG in VideoStreamReader error message: {exc_info.value!r}"
    )


def test_video_stream_reader_rtsp_reconnect_exhaustion_terminates() -> None:
    """Mocked RTSP stream that drops frames exhausts reconnect attempts and ends cleanly."""
    cap = MagicMock()
    cap.isOpened.return_value = True
    cap.get.side_effect = lambda prop: {
        cv2.CAP_PROP_FPS: 25.0,
        cv2.CAP_PROP_FRAME_WIDTH: 320.0,
        cv2.CAP_PROP_FRAME_HEIGHT: 240.0,
    }.get(prop, 0.0)
    # Always fail reads so reconnect loop hits max_reconnect_attempts=2 quickly
    cap.read.return_value = (False, None)

    with patch("stream_loader.cv2.VideoCapture", return_value=cap):
        with VideoStreamReader(
            "rtsp://127.0.0.1:554/mock",
            reconnect_delay_seconds=0.01,
            max_reconnect_attempts=2,
        ) as reader:
            assert reader.is_network_stream is True
            ok, frame = reader.read()
            assert ok is False and frame is None


def test_main_parse_args_standard_overrides() -> None:
    """Verify CLI argument parsing including webcam index, RTSP, and overrides."""
    cfg = parse_args(
        [
            "--source", "0",
            "--device", "cpu",
            "--threshold", "0.52",
            "--no-telegram",
            "--no-display",
            "--save-output", "/tmp/out.mp4",
        ]
    )
    assert cfg.source == 0
    assert cfg.device == "cpu"
    assert cfg.bilstm.override_threshold == pytest.approx(0.52)
    assert cfg.telegram.enabled is False
    assert cfg.display.show_window is False
    assert cfg.display.save_output_path == "/tmp/out.mp4"


def test_main_parse_args_whitespace_source_consistency() -> None:
    """Whitespace-padded webcam index via CLI should normalize consistently to int 0."""
    cfg_ws = parse_args(["--source", " 0 "])
    assert cfg_ws.source == 0, (
        f"CLI INCONSISTENCY BUG: parse_args(['--source', ' 0 ']).source={cfg_ws.source!r} (expected 0)"
    )


def test_telegram_alert_queue_full_does_not_burn_cooldown() -> None:
    """
    If TelegramAlertService drops an alert due to queue backpressure (`queue.Full`),
    it returns False and MUST NOT consume the 60-second cooldown slot for that person.
    """
    block_worker = threading.Event()
    worker_entered = threading.Event()

    def slow_post(*args, **kwargs):
        worker_entered.set()
        block_worker.wait(timeout=3.0)
        resp = MagicMock()
        resp.status_code = 200
        return resp

    cfg = TelegramConfig(
        bot_token="TEST_TOKEN_DO_NOT_SEND",
        chat_id="TEST_CHAT_ID",
        enabled=True,
        cooldown_seconds=60.0,
        max_queue_size=1,
        save_snapshots_dir=None,
    )
    frame = np.zeros((120, 160, 3), dtype=np.uint8)

    with patch("telegram_alert.requests.post", side_effect=slow_post):
        svc = TelegramAlertService(cfg)
        try:
            # 1st alert (Person 1) gets picked up by worker and blocks inside slow_post
            assert svc.trigger_alert(frame, person_id=1, confidence=0.95, now_mono=100.0) is True
            assert worker_entered.wait(timeout=2.0)

            # 2nd alert (Person 2) fills the size-1 queue
            assert svc.trigger_alert(frame, person_id=2, confidence=0.95, now_mono=100.1) is True

            # 3rd alert (Person 3) MUST be rejected because queue is full
            queued_p3 = svc.trigger_alert(frame, person_id=3, confidence=0.95, now_mono=100.2)
            assert queued_p3 is False

            # Because Person 3's alert was NEVER queued, its cooldown MUST remain 0.0!
            rem_p3 = svc.cooldown_remaining(person_id=3, now_mono=100.3)
            assert rem_p3 == 0.0, (
                f"COOLDOWN LEAK BUG: Dropped alert for Person #3 still burned cooldown "
                f"({rem_p3:.1f}s remaining) because _last_alert_mono_by_person was set "
                f"before queue.put_nowait()!"
            )
        finally:
            block_worker.set()
            svc.close(drain_timeout=2.0)


# ===========================================================================
# 5. VISUALIZER.PY EDGE CASES
# ===========================================================================


def test_visualizer_empty_persons_and_frame_immutability() -> None:
    """render_frame_overlay with empty persons returns a copy with HUD and does not mutate input."""
    frame = np.full((480, 640, 3), 120, dtype=np.uint8)
    orig = frame.copy()

    out = render_frame_overlay(
        frame=frame,
        persons=[],
        fps=29.8,
        threshold=0.4581,
        source_label="Webcam #0",
        device_label="cpu",
        telegram_status="READY (sent=0)",
    )

    assert out.shape == frame.shape and out.dtype == frame.dtype
    assert np.array_equal(frame, orig), "Input frame was mutated in-place!"
    # Top-left HUD area must be modified compared to uniform gray input
    assert not np.array_equal(out[8:82, 8:418], orig[8:82, 8:418])
    # Top-right banner region (right of 418px HUD) must remain untouched gray when no fall is confirmed
    assert np.array_equal(out[10:50, 430:630], orig[10:50, 430:630])


def test_visualizer_all_person_statuses_and_fall_banner() -> None:
    """
    Verify all PersonStatus values render cleanly, and the top-right red alert banner
    appears ONLY for confirmed-fall statuses (FALL_CONFIRMED, PIT_FALL_CONFIRMED,
    OCCLUDED_FALL_CONFIRMED) and NEVER for non-fall statuses.
    """
    base = np.full((480, 640, 3), 100, dtype=np.uint8)
    kpts = make_pose(tilt_deg=0.0, cx=120.0, ankle_y=360.0)
    bbox = bbox_from_kpts(kpts)

    confirmed_fall_statuses = {
        PersonStatus.FALL_CONFIRMED,
        PersonStatus.PIT_FALL_CONFIRMED,
        PersonStatus.OCCLUDED_FALL_CONFIRMED,
    }

    # Render each status individually -> red alert banner ONLY on confirmed-fall statuses
    for status in PersonStatus:
        p = PersonRenderInfo(
            person_id=1,
            bbox_xyxy=bbox,
            keypoints=kpts,
            status=status,
            probability=0.88 if status in confirmed_fall_statuses else 0.35,
            detail_note=f"note_{status.name}",
        )
        out = render_frame_overlay(
            frame=base,
            persons=[p],
            fps=30.0,
            threshold=0.4581,
            source_label="test.mp4",
            device_label="cpu",
            telegram_status="DISABLED (sent=0)",
        )
        top_right = out[10:45, 340:630]
        red_pixels = int(np.sum((top_right[:, :, 2] > 200) & (top_right[:, :, 0] < 60)))
        if status in confirmed_fall_statuses:
            assert red_pixels > 500, (
                f"Expected red alert banner for {status.name}, got only {red_pixels} red px"
            )
        else:
            assert red_pixels == 0, f"Unexpected red banner pixels ({red_pixels}) for status {status.name}"

    # Render all 6 statuses simultaneously in one frame
    all_persons = [
        PersonRenderInfo(
            person_id=i + 1,
            bbox_xyxy=bbox_from_kpts(make_pose(cx=60.0 + i * 95.0, ankle_y=360.0)),
            keypoints=make_pose(cx=60.0 + i * 95.0, ankle_y=360.0),
            status=st,
            probability=i / 5.0,
            detail_note=st.name,
        )
        for i, st in enumerate(PersonStatus)
    ]
    out_all = render_frame_overlay(
        frame=base,
        persons=all_persons,
        fps=24.5,
        threshold=0.4581,
        source_label="multi.mp4",
        device_label="cpu",
        telegram_status="READY (sent=1)",
    )
    assert out_all.shape == base.shape


def test_visualizer_out_of_bounds_bboxes_tiny_frame_and_bad_keypoints() -> None:
    """
    Verify visualizer survives negative/oversized/off-screen bboxes, malformed keypoints,
    draw_skeleton=False, and tiny frames without crashing or drawing inverted off-screen boxes.
    """
    frame = np.full((480, 640, 3), 80, dtype=np.uint8)
    kpts_ok = make_pose(cx=320.0, ankle_y=400.0)
    kpts_short = np.zeros((5, 3), dtype=np.float32)
    kpts_lowconf = kpts_ok.copy()
    kpts_lowconf[:, 2] = 0.05

    persons = [
        PersonRenderInfo(1, np.array([-50, -50, 80, 80], np.float32), kpts_ok, PersonStatus.NORMAL, 0.1),
        PersonRenderInfo(2, np.array([500, 400, 9999, 9999], np.float32), kpts_short, PersonStatus.VERIFYING, 0.6),
        PersonRenderInfo(3, np.array([-200, -200, -10, -10], np.float32), kpts_lowconf, PersonStatus.OCCLUDED, 0.0),
        PersonRenderInfo(4, np.array([900, 900, 1200, 1200], np.float32), kpts_ok, PersonStatus.FALL_CONFIRMED, 1.5),
    ]

    out = render_frame_overlay(
        frame=frame,
        persons=persons,
        fps=15.0,
        threshold=0.4581,
        source_label="oob.mp4",
        device_label="cpu",
        telegram_status="READY (sent=0)",
        draw_skeleton=True,
    )
    assert out.shape == frame.shape

    out_noskel = render_frame_overlay(
        frame=frame,
        persons=persons,
        fps=15.0,
        threshold=0.4581,
        source_label="oob.mp4",
        device_label="cpu",
        telegram_status="READY (sent=0)",
        draw_skeleton=False,
    )
    assert out_noskel.shape == frame.shape

    # Tiny frame (24x24) should not crash HUD ROI slicing
    tiny = np.zeros((24, 24, 3), dtype=np.uint8)
    out_tiny = render_frame_overlay(
        frame=tiny,
        persons=[persons[0]],
        fps=10.0,
        threshold=0.4581,
        source_label="tiny",
        device_label="cpu",
        telegram_status="OFF",
    )
    assert out_tiny.shape == (24, 24, 3)

    # draw_person_skeleton with <17 keypoints is a clean no-op
    blank = np.zeros((100, 100, 3), dtype=np.uint8)
    draw_person_skeleton(blank, np.ones((10, 3), dtype=np.float32) * 50.0)
    assert int(blank.sum()) == 0


# ===========================================================================
# 6. PACKAGE 1 & PACKAGE 2 UPGRADES (WARMUP, CLI, BYSTANDER GUARD & BLUR RECOVERY)
# ===========================================================================


def test_main_parse_args_pose_and_warmup_overrides() -> None:
    """Verify new --imgsz, --det-conf, and --warmup-steps CLI flags and validation."""
    cfg = parse_args(
        [
            "--source", "0",
            "--imgsz", "960",
            "--det-conf", "0.18",
            "--warmup-steps", "6",
        ]
    )
    assert cfg.pose.imgsz == 960
    assert cfg.pose.det_conf == pytest.approx(0.18)
    assert cfg.bilstm.min_warmup_steps == 6

    for bad_argv in (["--imgsz", "32"], ["--det-conf", "1.2"], ["--warmup-steps", "1"]):
        with pytest.raises(SystemExit):
            parse_args(bad_argv)


def test_warmup_completes_at_default_8_steps_with_accurate_label(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
) -> None:
    """Default min_warmup_steps=3 starts AI scoring almost immediately (~0.13s) with no WARMUP badge."""
    assert system_config.bilstm.min_warmup_steps == 3
    tr = _make_tracker(classifier, system_config, use_stub=True, stub_prob=0.12)
    kpts = make_pose(tilt_deg=0.0, cx=320.0, ankle_y=420.0)
    bbox = bbox_from_kpts(kpts)

    first_scored_frame: int | None = None
    for f_idx in range(1, 20):
        t = f_idx / 30.0
        ui, _ = tr.process_detections(
            track_ids=np.array([1], dtype=np.int64),
            bboxes_xyxy=bbox[None, :],
            keypoints_batch=kpts[None, :, :],
            now_mono=t,
            now_wall=1700000000.0 + t,
        )
        assert ui[0].status != PersonStatus.WARMUP
        if ui[0].probability > 0.0 and first_scored_frame is None:
            first_scored_frame = f_idx

    # With stride=2, 3rd strided step arrives on frame 5 ((3 - 1) * 2 + 1 = 5)
    assert first_scored_frame == 5


def test_relink_blocks_upright_bystander_from_stealing_active_falling_track(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
) -> None:
    """
    Person A (ID=1, tall) begins falling (BiLSTM prob=0.92) and vanishes into motion blur.
    0.50s later, a shorter upright bystander walks nearby with tracker ID=30.
    The bystander MUST NOT steal Person A's canonical ID #1.
    """
    tr = _make_tracker(classifier, system_config, use_stub=True, stub_prob=0.92)
    t = 0.0
    for f_idx in range(1, 24):
        t = f_idx / 30.0
        drop_y = 260.0 + max(0.0, (f_idx - 16) * 14.0)
        kpts_a = make_pose(tilt_deg=0.0, body_height=320.0, cx=776.0, ankle_y=drop_y + 160.0)
        tr.process_detections(
            track_ids=np.array([1], dtype=np.int64),
            bboxes_xyxy=bbox_from_kpts(kpts_a)[None, :],
            keypoints_batch=kpts_a[None, :, :],
            now_mono=t,
            now_wall=1700000000.0 + t,
        )

    # 0.50s later, shorter upright bystander (height=200px) walks nearby as raw ID=30
    t += 0.50
    kpts_b = make_pose(tilt_deg=0.0, body_height=200.0, cx=726.0, ankle_y=412.0)
    ui_b, _ = tr.process_detections(
        track_ids=np.array([30], dtype=np.int64),
        bboxes_xyxy=bbox_from_kpts(kpts_b)[None, :],
        keypoints_batch=kpts_b[None, :, :],
        now_mono=t,
        now_wall=1700000000.0 + t,
    )
    assert ui_b[0].person_id == 30, (
        f"BYSTANDER STEAL BUG: Upright bystander stole active falling Person #1 (got P#{ui_b[0].person_id})"
    )


def test_blur_fall_recovery_relinks_collapsed_floor_reappearance_and_confirms(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
) -> None:
    """
    Person A (ID=1, tall elevated) begins dropping with high BiLSTM fall prob (0.93),
    vanishes for 2.2s due to motion blur/curling, and reappears collapsed horizontally on
    the floor below with a new tracker ID=41. The tracker MUST relink to canonical ID #1,
    enter post-impact verification, and confirm FALL_CONFIRMED after 3 horizontal steps.
    """
    phase = {"on_floor": False}

    tr = _make_tracker(
        classifier,
        system_config,
        use_stub=True,
        stub_prob=lambda _step: 0.02 if phase["on_floor"] else 0.93,
    )
    t = 0.0
    # Warm up upright standing at elevated height (e.g., on ball/bed), then start dropping
    for f_idx in range(1, 24):
        t = f_idx / 30.0
        drop_px = max(0.0, (f_idx - 16) * 14.0)
        kpts_a = make_pose(tilt_deg=4.0, body_height=320.0, cx=776.0, ankle_y=400.0 + drop_px)
        tr.process_detections(
            track_ids=np.array([1], dtype=np.int64),
            bboxes_xyxy=bbox_from_kpts(kpts_a)[None, :],
            keypoints_batch=kpts_a[None, :, :],
            now_mono=t,
            now_wall=1700000000.0 + t,
        )

    # Heavy motion blur gap (2.2s), then Person A reappears horizontal on the floor below as raw ID=41
    phase["on_floor"] = True
    t += 2.20
    events_all = []
    seen_pids = set()
    for step in range(10):
        t += 1.0 / 30.0
        kpts_floor = make_pose(tilt_deg=86.0, body_height=180.0, cx=840.0, ankle_y=520.0)
        ui, evts = tr.process_detections(
            track_ids=np.array([41], dtype=np.int64),
            bboxes_xyxy=bbox_from_kpts(kpts_floor)[None, :],
            keypoints_batch=kpts_floor[None, :, :],
            now_mono=t,
            now_wall=1700000000.0 + t,
        )
        seen_pids.add(ui[0].person_id)
        events_all.extend(evts)

    assert seen_pids == {1}, f"Expected blur-fall recovery to preserve canonical ID #1, got {seen_pids}"
    assert len(events_all) == 1, f"Expected 1 confirmed fall after 3 horizontal floor steps, got {len(events_all)}"
    assert events_all[0].person_id == 1
    assert events_all[0].confidence == pytest.approx(0.93)


def test_blur_fall_recovery_does_not_fire_after_calm_exit(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
) -> None:
    """
    If Person A stood calmly (low BiLSTM prob=0.04) and walked off-screen, a different
    person appearing horizontally 2.0s later MUST NOT trigger blur-fall recovery.
    """
    tr = _make_tracker(classifier, system_config, use_stub=True, stub_prob=0.04)
    t = 0.0
    for f_idx in range(1, 24):
        t = f_idx / 30.0
        kpts_a = make_pose(tilt_deg=0.0, body_height=320.0, cx=776.0, ankle_y=400.0)
        tr.process_detections(
            track_ids=np.array([1], dtype=np.int64),
            bboxes_xyxy=bbox_from_kpts(kpts_a)[None, :],
            keypoints_batch=kpts_a[None, :, :],
            now_mono=t,
            now_wall=1700000000.0 + t,
        )

    t += 2.0
    events_all = []
    for _ in range(12):
        t += 1.0 / 30.0
        kpts_floor = make_pose(tilt_deg=86.0, body_height=180.0, cx=840.0, ankle_y=520.0)
        ui, evts = tr.process_detections(
            track_ids=np.array([50], dtype=np.int64),
            bboxes_xyxy=bbox_from_kpts(kpts_floor)[None, :],
            keypoints_batch=kpts_floor[None, :, :],
            now_mono=t,
            now_wall=1700000000.0 + t,
        )
        events_all.extend(evts)
        assert ui[0].person_id == 50

    assert len(events_all) == 0
