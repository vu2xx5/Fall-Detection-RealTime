"""
Comprehensive False-Positive (Anti-ADL / Noise / Occlusion / Relink / Multi-Person)
Audit & Repro Test Suite.

Systematically audits `features.py`, `anti_adl.py`, `main.py`, `config.py`, and `model.py`
across all 10 adversarial non-fall attack categories using BOTH:
  - the real trained `FallBiLSTMClassifier` (`fall_bilstm_v2.pt`, threshold=0.4581)
  - adversarial `StubBiLSTMClassifier` probabilities (`p=0.92..0.95`, plus phased probs)
    simulating OOD neural overconfidence.

Strict anti-false-positive regression tests assert zero false alarms (`len(events) == 0`)
across all confirmed FP-1 through FP-11 code/logic/threshold bug fixes, verified-safe
regression guards, and controlled intentional S-curve lie-downs (`>= 2.1s`).

Clear distinction is noted in docstrings between:
  - Fixed code/logic/threshold bugs (e.g., stale impulse memory, dead-code conf gate,
    1-frame endpoint-differencing glitch leak, diagonal torso occlusion, 100%-upright
    false horizontals, Path A/B relink mis-attribution, burpee/plank/situp/yoga/lunge)
  - Documented physical kinematic trade-off boundary (`1.4s–1.7s` rigid straight-legged
    S-curve overlap vs required `1.15s` fainting / `1.50s` gradual collapse recall).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pytest

from anti_adl import FallConfirmationEvent, MultiPersonFallTracker, PersonStatus
from config import SystemConfig
from features import extract_frame_sample
from model import FallBiLSTMClassifier

from conftest import (
    StubBiLSTMClassifier,
    bbox_from_kpts,
    make_pose,
)


# ==============================================================================
# Shared Helpers & Biomechanical Generators
# ==============================================================================


def _make_tracker(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    use_stub: bool,
    stub_prob: float | Callable[[int], float] = 0.92,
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
    for idx, pt in pts.items():
        kpts[idx, :2] = pt
    return kpts


def _make_front_person(
    cx: float = 320.0,
    ankle_y: float = 450.0,
    body_height: float = 200.0,
    lean_deg: float = 0.0,
    conf: float = 0.92,
    crop_legs: bool = False,
) -> np.ndarray:
    """Realistic front-facing standing person (shoulder width ~0.28*H, hip width ~0.18*H)."""
    H = float(body_height)
    k = np.zeros((17, 3), dtype=np.float32)
    k[:, 2] = conf
    th = np.deg2rad(lean_deg)
    u = np.array([np.sin(th), -np.cos(th)], dtype=np.float32)
    r = np.array([np.cos(th), np.sin(th)], dtype=np.float32)

    ank = np.array([cx, ankle_y], dtype=np.float32)
    knee = ank + np.array([0.0, -0.25 * H], dtype=np.float32)
    hip = ank + np.array([0.0, -0.50 * H], dtype=np.float32)
    sh = hip + u * (0.31 * H)
    hd = sh + u * (0.14 * H)
    sh_hw = 0.14 * H
    hp_hw = 0.09 * H

    pts = {
        0: hd,
        1: hd - r * (0.02 * H) + u * (0.02 * H),
        2: hd + r * (0.02 * H) + u * (0.02 * H),
        3: hd - r * (0.04 * H),
        4: hd + r * (0.04 * H),
        5: sh - r * sh_hw,
        6: sh + r * sh_hw,
        7: sh - r * (sh_hw + 0.06 * H) - u * (0.15 * H),
        8: sh + r * (sh_hw + 0.06 * H) - u * (0.15 * H),
        9: sh - r * (sh_hw + 0.12 * H) - u * (0.28 * H),
        10: sh + r * (sh_hw + 0.12 * H) - u * (0.28 * H),
        11: hip - r * hp_hw,
        12: hip + r * hp_hw,
        13: knee - r * (0.07 * H),
        14: knee + r * (0.07 * H),
        15: ank - r * (0.06 * H),
        16: ank + r * (0.06 * H),
    }
    for i, pt in pts.items():
        k[i, :2] = pt
    if crop_legs:
        k[13:17] = 0.0
    return k


def _run_seq(
    tracker: MultiPersonFallTracker,
    kpts_seq: list[np.ndarray],
    person_id: int = 1,
    fps: float = 30.0,
    timestamps: list[float] | None = None,
) -> dict:
    events: list[FallConfirmationEvent] = []
    statuses: list[PersonStatus] = []
    probs: list[float] = []
    for f_idx, kpts in enumerate(kpts_seq, start=1):
        t = timestamps[f_idx - 1] if timestamps is not None else (f_idx / fps)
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
    geo = ""
    if valid:
        pk = max(valid, key=lambda s: s.torso_angle)
        geo = (
            f"pk_asp={pk.aspect:.2f}, pk_ta={np.degrees(pk.torso_angle):.1f}deg, "
            f"pk_tdy={pk.torso_dy:.2f}, leg_ok={pk.leg_ok}, "
            f"leg_ang={np.degrees(pk.leg_angle):.1f}deg, leg_dy={pk.leg_dy_ratio:.2f}, "
            f"leg_dy_sc={pk.leg_dy_scale_ratio:.2f}"
        )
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


# ==============================================================================
# 1. FAST / ABRUPT ADLs: SOFA PLOP, DEEP CROUCH (TIE SHOES), KNEELING / SCRUBBING
# ==============================================================================


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.92"])
def test_audit_fp_fast_sofa_plop_relaxed_50deg_recline(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """
    CONFIRMED BUG (FP-2b, real BiLSTM p=0.986 + stub):
    Plopping down fast (~0.40s) onto a sofa with legs propped forward and a relaxed
    50-deg back recline triggers FALL DETECTED because `horizontal_torso_angle_rad=0.82`
    (47 deg) + `aspect >= 1.05` passes Branch 1 while extended legs bypass
    `upright_leg_block_rad=0.65` (`anti_adl.py:204-211,254-260`).
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = []
    for f in range(1, 180):
        s = f / 2.0
        p = float(np.clip((s - 20.0) / 6.0, 0.0, 1.0))
        ank_r = (325.0 + 95.0 * p, 420.0)
        ank_l = (315.0 + 90.0 * p, 420.0)
        knee_r = (326.0 + 50.0 * p, 372.0 + 25.0 * p)
        knee_l = (314.0 + 46.0 * p, 372.0 + 25.0 * p)
        hip = (320.0 - 15.0 * p, 324.0 + 70.0 * p)
        ang = np.deg2rad(50.0 * p)
        sh = (hip[0] - 66.0 * float(np.sin(ang)), hip[1] - 66.0 * float(np.cos(ang)))
        hd = (sh[0] - 28.0 * float(np.sin(ang)), sh[1] - 28.0 * float(np.cos(ang)))
        seq.append(_make_articulated(ank_l, ank_r, knee_l, knee_r, hip, sh, hd))

    res = _run_seq(tr, seq, person_id=101)
    assert len(res["events"]) == 0, f"FP-2b fast sofa plop 50deg recline: {_diag(seq, res)}"


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.92"])
def test_audit_fp_quick_deep_crouch_tie_shoes_held_3s(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """
    CONFIRMED BUG (FP-2c, real BiLSTM p=0.980 + stub):
    Quickly dropping into a deep squat/crouch (0.40s) and leaning 48 deg forward to tie
    shoelaces or pick up dropped items for 3 seconds triggers FALL DETECTED: hips drop
    near ankles (`leg_dy_ratio < 0.42`, `leg_dy_scale_ratio < 0.38`) bypassing Branch 0,
    while `torso_angle=48deg >= 47deg` + `aspect >= 1.05` triggers Branch 1
    (`anti_adl.py:204-211,254-260`).
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = []
    for f in range(1, 200):
        s = f / 2.0
        if s < 20.0:
            p = 0.0
        elif s < 26.0:
            p = (s - 20.0) / 6.0
        elif s < 75.0:
            p = 1.0
        elif s < 83.0:
            p = 1.0 - (s - 75.0) / 8.0
        else:
            p = 0.0
        ank_l = (314.0, 420.0)
        ank_r = (326.0, 420.0)
        knee_l = (314.0 + 42.0 * p, 372.0 + 22.0 * p)
        knee_r = (326.0 + 42.0 * p, 372.0 + 22.0 * p)
        hip = (320.0 - 25.0 * p, 324.0 + 84.0 * p)
        ang = np.deg2rad(48.0 * p)
        sh = (hip[0] + 66.0 * float(np.sin(ang)), hip[1] - 66.0 * float(np.cos(ang)))
        hd = (sh[0] + 28.0 * float(np.sin(ang)), sh[1] - 28.0 * float(np.cos(ang)))
        wr_l = (sh[0] + 35.0 * p, sh[1] + 45.0 * p)
        wr_r = (sh[0] + 40.0 * p, sh[1] + 45.0 * p)
        seq.append(_make_articulated(ank_l, ank_r, knee_l, knee_r, hip, sh, hd, wr_l=wr_l, wr_r=wr_r))

    res = _run_seq(tr, seq, person_id=102)
    assert len(res["events"]) == 0, f"FP-2c deep crouch tying shoes (48deg, 3s): {_diag(seq, res)}"


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.92"])
def test_audit_fp_kneeling_praying_scrubbing_floor_62deg(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """
    CONFIRMED BUG (FP-2a, real BiLSTM p=0.993 + stub):
    Kneeling on both knees and leaning forward 62 deg (scrubbing floor / praying /
    looking under furniture) for ~3s triggers FALL DETECTED.
    Root cause (`features.py:309-326`): when ankles are visible behind the knees on the
    floor, `extract_frame_sample` computes ONLY `hip -> ankle` (~47 deg > 37.2 deg)
    and NEVER inspects vertical thighs (`hip -> knee` ~ 5 deg), bypassing Branch 0!
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = []
    for f in range(1, 200):
        s = f / 2.0
        if s < 20.0:
            p = 0.0
        elif s < 27.0:
            p = (s - 20.0) / 7.0
        elif s < 75.0:
            p = 1.0
        else:
            p = max(0.0, 1.0 - (s - 75.0) / 10.0)
        ank_l = (314.0 - 50.0 * p, 420.0)
        ank_r = (326.0 - 48.0 * p, 420.0)
        knee_l = (314.0 + 4.0 * p, 372.0 + 48.0 * p)
        knee_r = (326.0 + 4.0 * p, 372.0 + 48.0 * p)
        hip = (320.0 - 8.0 * p, 324.0 + 52.0 * p)
        ang = np.deg2rad(62.0 * p)
        sh = (hip[0] + 66.0 * float(np.sin(ang)), hip[1] - 66.0 * float(np.cos(ang)))
        hd = (sh[0] + 28.0 * float(np.sin(ang)), sh[1] - 28.0 * float(np.cos(ang)))
        wr_l = (sh[0] + 20.0 * p, 420.0 if p > 0.8 else sh[1] + 55.0 * p)
        wr_r = (sh[0] + 28.0 * p, 420.0 if p > 0.8 else sh[1] + 55.0 * p)
        seq.append(_make_articulated(ank_l, ank_r, knee_l, knee_r, hip, sh, hd, wr_l=wr_l, wr_r=wr_r))

    res = _run_seq(tr, seq, person_id=103)
    assert len(res["events"]) == 0, f"FP-2a kneeling/scrubbing floor 62deg: {_diag(seq, res)}"


# ==============================================================================
# 2. INTENTIONAL LYING DOWN, DESK SLUMP, RECLINER, ROLLING OVER, STALE IMPULSE
# ==============================================================================


@pytest.mark.parametrize("legs_cropped", [False, True], ids=["full_body_seated", "legs_cropped_under_desk"])
@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.92"])
def test_audit_fp_resting_head_on_desk_with_realistic_hip_shift(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    legs_cropped: bool,
    use_stub: bool,
) -> None:
    """
    CONFIRMED BUG (FP-2b, real BiLSTM p=0.971 full / p=0.762 cropped + stub):
    Resting head on desk (`ngủ gục trên bàn`) where the seated person naturally scoots
    their hips back by 18px (~9cm) while lowering their torso 70 deg onto the desk.
    Root cause:
      - `config.py:159`: `min_hip_velocity=0.015` is only ~12px/0.27s and ignores direction
        (horizontal chair scoot passes just like a vertical floor drop).
      - `features.py:309-317`: seated side-view `hip -> ankle` angle is ~40-48 deg >
        `upright_leg_block_rad=0.65` (37.2 deg) even when shins are completely vertical!
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = []
    for f in range(1, 200):
        s = f / 2.0
        p = float(np.clip((s - 22.0) / 6.0, 0.0, 1.0))
        ank_l = (370.0, 420.0)
        ank_r = (378.0, 420.0)
        knee_l = (368.0, 365.0)
        knee_r = (376.0, 365.0)
        hip = (320.0 - 18.0 * p, 365.0)
        ang = np.deg2rad(70.0 * p)
        sh = (hip[0] + 66.0 * float(np.sin(ang)), hip[1] - 66.0 * float(np.cos(ang)))
        hd = (sh[0] + 28.0 * float(np.sin(ang)), sh[1] - 28.0 * float(np.cos(ang)))
        wr_l = (sh[0] + 25.0 * p, sh[1] + 15.0 * p)
        wr_r = (sh[0] + 30.0 * p, sh[1] + 15.0 * p)
        k = _make_articulated(ank_l, ank_r, knee_l, knee_r, hip, sh, hd, wr_l=wr_l, wr_r=wr_r)
        if legs_cropped:
            k[13:17] = 0.0
        seq.append(k)

    res = _run_seq(tr, seq, person_id=201)
    assert len(res["events"]) == 0, (
        f"FP-2b resting head on desk (cropped={legs_cropped}): {_diag(seq, res)}"
    )


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.92"])
def test_audit_fp_reclining_fast_in_rolling_office_chair(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """
    CONFIRMED BUG (FP-2b, real BiLSTM p=0.960 + stub):
    Leaning back fast (50 deg) in a rolling office chair where the chair rolls backward
    22px (~10cm, hip_dy ~ 4px). Unlike the stationary-hip test in
    `test_adversarial_adl_and_runtime.py` (0.0px hip motion), realistic horizontal chair
    roll exceeds `min_hip_velocity=0.015` (`anti_adl.py:341`) and fires FALL DETECTED.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = []
    for f in range(1, 180):
        s = f / 2.0
        p = float(np.clip((s - 22.0) / 6.0, 0.0, 1.0))
        ank_r = (380.0 + 15.0 * p, 420.0 - 20.0 * p)
        ank_l = (372.0 + 15.0 * p, 420.0 - 20.0 * p)
        knee_r = (368.0 + 5.0 * p, 376.0 - 10.0 * p)
        knee_l = (360.0 + 5.0 * p, 376.0 - 10.0 * p)
        hip = (320.0 - 22.0 * p, 380.0 + 4.0 * p)
        ang = np.deg2rad(50.0 * p)
        sh = (hip[0] - 66.0 * float(np.sin(ang)), hip[1] - 66.0 * float(np.cos(ang)))
        hd = (sh[0] - 28.0 * float(np.sin(ang)), sh[1] - 28.0 * float(np.cos(ang)))
        seq.append(_make_articulated(ank_l, ank_r, knee_l, knee_r, hip, sh, hd))

    res = _run_seq(tr, seq, person_id=202)
    assert len(res["events"]) == 0, f"FP-2b rolling office chair recline 50deg: {_diag(seq, res)}"


@pytest.mark.parametrize("use_phased_stub", [False, True], ids=["real_bilstm", "phased_stub"])
def test_audit_fp_stale_impulse_fast_sit_on_bed_then_slow_lie_down(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_phased_stub: bool
) -> None:
    """
    CONFIRMED BUG (FP-1, real BiLSTM p=0.997 + phased stub 0.10->0.90):
    Person sits down briskly on bed edge (0.33s -> latches `last_impulse_time` while
    BiLSTM rightly stays < threshold), pauses upright briefly, then slowly and gently
    lies down over 1.6s (slow angular rate < 0.085).
    Root cause (`anti_adl.py:367-372,510-514`): `last_impulse_time` stays latched for
    2.0s even when `prob < threshold` and the person has settled upright!
    """
    tr = _make_tracker(
        classifier,
        system_config,
        use_stub=use_phased_stub,
        stub_prob=(lambda step: 0.10 if step < 30 else 0.90),
    )
    seq = []
    for f in range(1, 240):
        s = f / 2.0
        if s < 20.0:
            seq.append(make_pose(tilt_deg=0.0, knee_bend=0.0, cx=320.0))
        elif s < 25.0:
            p = (s - 20.0) / 5.0
            seq.append(make_pose(tilt_deg=0.0, knee_bend=0.85 * p, waist_bend_deg=35.0 * p, cx=320.0))
        elif s < 28.0:
            seq.append(
                make_pose(
                    tilt_deg=0.0,
                    knee_bend=0.85,
                    waist_bend_deg=35.0 * (1.0 - (s - 25.0) / 3.0),
                    cx=320.0,
                )
            )
        else:
            p = float(np.clip((s - 28.0) / 24.0, 0.0, 1.0))
            seq.append(make_pose(tilt_deg=85.0 * p, knee_bend=0.85 * (1.0 - p), cx=320.0))

    res = _run_seq(tr, seq, person_id=203)
    assert len(res["events"]) == 0, (
        f"FP-1 stale last_impulse_time leaked from fast sit into slow lie-down: {_diag(seq, res)}"
    )


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.92"])
def test_audit_fp_rolling_over_in_bed_brief_46deg_shoulder_lift(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """
    CONFIRMED BUG (FP-5, real BiLSTM p=0.995 + stub):
    Person already lying flat in bed rolls over, briefly lifting their torso to ~46 deg
    (< 54.4 deg = 0.95 rad) for ~0.2s before settling back flat to 86 deg.
    Root cause (`features.py:452-457`): just 2 strided steps with `torso_angle < 0.95`
    flip `had_non_horizontal_prior = True` for the entire 2s window, allowing the roll-back
    onto the mattress to fire FALL DETECTED.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = []
    for f in range(1, 200):
        s = f / 2.0
        roll = float(np.sin(np.pi * np.clip((s - 30.0) / 10.0, 0.0, 1.0)))
        tilt = 86.0 - 40.0 * roll
        cx = 280.0 + 40.0 * float(np.clip((s - 30.0) / 10.0, 0.0, 1.0))
        seq.append(make_pose(tilt_deg=tilt, cx=cx, ankle_y=390.0))

    res = _run_seq(tr, seq, person_id=204)
    assert len(res["events"]) == 0, f"FP-5 rolling over in bed (46deg prop): {_diag(seq, res)}"


@pytest.mark.parametrize("dur_sec", [2.1, 2.5], ids=["scurve_2.1s", "scurve_2.5s"])
@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.92"])
def test_audit_fp_controlled_intentional_lie_down_scurve(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    dur_sec: float,
    use_stub: bool,
) -> None:
    """
    STRICT 0-FP GUARD just outside the real-fall speed envelope:
    Smooth ease-in-out S-curve intentional lie-downs over 2.1s–2.5s (even when the real
    BiLSTM outputs p~0.997–0.998) must produce 0 confirmed falls on both real BiLSTM and
    adversarial stub (`scurve_2.1s`: peak_cv=0.087, peak_da=0.073, peak_dasp=0.067 < 0.070).
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = []
    for f in range(1, 260):
        t = f / 30.0
        u = float(np.clip((t - 1.5) / dur_sec, 0.0, 1.0))
        p = 0.5 * (1.0 - float(np.cos(np.pi * u)))
        seq.append(make_pose(tilt_deg=85.0 * p, cx=320.0))

    res = _run_seq(tr, seq, person_id=205)
    assert len(res["events"]) == 0, (
        f"FP on controlled S-curve lie-down ({dur_sec:.1f}s): {_diag(seq, res)}"
    )


@pytest.mark.parametrize(
    "dur_sec,min_cv,min_da",
    [
        (1.4, 0.115, 0.100),  # 15->75 deg in 0.73s: peak_cv=0.122 >= faint_1.15s (0.120)
        (1.7, 0.095, 0.085),  # 15->75 deg in 0.80s: peak_cv=0.105, peak_da=0.090 > gradual_1.50s (0.087/0.081)
    ],
    ids=["scurve_1.4s_overlap", "scurve_1.7s_overlap"],
)
@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.92"])
def test_audit_tradeoff_boundary_scurve_lie_down_1_4s_to_1_7s_overlap(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    dur_sec: float,
    min_cv: float,
    min_da: float,
    use_stub: bool,
) -> None:
    """
    DOCUMENTED KINEMATIC TRADE-OFF BOUNDARY (FP-12 overlap zone, NOT a code bug):
    A rigid straight-legged body tipping 0->85 deg along an ease-in-out S-curve over
    1.4s–1.7s traverses 15->75 deg in just 0.73–0.80s (peak velocity pi/2 * mean),
    strictly matching or exceeding required true-fall recall speeds:
      - `faint_1.15s` (`test_swarm_missed_falls.py`): peak_cv=0.120, peak_da=0.116
      - `gradual_1.50s` (`test_audit_missed_falls.py`): peak_cv=0.087, peak_da=0.081
    Landing-deceleration heuristics cannot safely separate this zone without hurting
    protective-arm or knee-buckle-first collapses (`faint_0.95s` has lower angular speed
    at 75 deg than an S-curve) and noise-sensitive 2nd derivatives at 10–15 FPS.
    This test locks in and documents the exact physical operating boundary:
      - 1.4s–1.7s rigid S-curve falls inside the confirmed fall kinematics envelope
      - >= 2.1s S-curve (tested strictly above) and sit-to-lie transitions yield 0 FP.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = []
    for f in range(1, 240):
        t = f / 30.0
        u = float(np.clip((t - 1.5) / dur_sec, 0.0, 1.0))
        p = 0.5 * (1.0 - float(np.cos(np.pi * u)))
        seq.append(make_pose(tilt_deg=85.0 * p, cx=320.0))

    res = _run_seq(tr, seq, person_id=206)
    assert len(res["events"]) == 1, (
        f"Expected documented overlap-zone confirmation at {dur_sec:.1f}s: {_diag(seq, res)}"
    )
    kin = res["events"][0].kinematics
    assert kin.max_core_velocity >= min_cv
    assert kin.max_torso_angle_rate >= min_da


# ==============================================================================
# 3. GETTING UP TRANSITIONS (STAND-UP SAFETY GUARDS & PARTIAL GET-UP LEAKS)
# ==============================================================================


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.92"])
def test_audit_safe_rapid_get_up_from_crouch_lsit_and_half_body_lying(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """
    VERIFIED SAFE REGRESSION GUARD:
    Rapidly standing up from deep crouch (0.33s), floor L-sit via forward pitch, and
    half-body lying (legs cropped) must produce 0 false alarms (`features.py:533-570`
    positive-only dangle/daspect).
    """
    # (a) Explosive stand-up from deep crouch
    tr1 = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq1 = [
        make_pose(
            knee_bend=1.1 * (1.0 - float(np.clip((f / 2.0 - 25.0) / 5.0, 0.0, 1.0))),
            waist_bend_deg=45.0 * (1.0 - float(np.clip((f / 2.0 - 25.0) / 5.0, 0.0, 1.0))),
            cx=320.0,
        )
        for f in range(1, 160)
    ]
    res1 = _run_seq(tr1, seq1, person_id=301)
    assert len(res1["events"]) == 0, f"Stand-up from crouch FP: {_diag(seq1, res1)}"

    # (b) Half-body (legs cropped) rapid get-up from lying
    tr2 = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq2 = []
    for f in range(1, 160):
        p = float(np.clip((f / 2.0 - 22.0) / 6.0, 0.0, 1.0))
        k = make_pose(tilt_deg=85.0 * (1.0 - p), cx=320.0)
        k[13:17] = 0.0
        seq2.append(k)
    res2 = _run_seq(tr2, seq2, person_id=302)
    assert len(res2["events"]) == 0, f"Half-body get-up from lying FP: {_diag(seq2, res2)}"


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.92"])
def test_audit_fp_half_get_up_from_bed_then_flop_back_on_pillow(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """
    CONFIRMED BUG (FP-5, real BiLSTM p=0.969 + stub):
    Person lying in bed pushes halfway up to 30 deg (e.g. checking alarm/phone) and
    flops back down onto the pillow (~0.33s) before getting up later. Triggers FALL DETECTED.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = []
    for f in range(1, 200):
        s = f / 2.0
        if s < 22.0:
            tilt = 85.0
        elif s < 28.0:
            tilt = 85.0 - 55.0 * ((s - 22.0) / 6.0)
        elif s < 33.0:
            tilt = 30.0 + 55.0 * ((s - 28.0) / 5.0)
        elif s < 55.0:
            tilt = 85.0
        else:
            tilt = max(0.0, 85.0 - 85.0 * ((s - 55.0) / 10.0))
        seq.append(make_pose(tilt_deg=tilt, cx=320.0))

    res = _run_seq(tr, seq, person_id=303)
    assert len(res["events"]) == 0, f"FP-5 half get-up -> flop back on pillow: {_diag(seq, res)}"


def test_audit_fp_standup_nose_over_toes_lunge_behind_table_stub(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig
) -> None:
    """
    CONFIRMED BUG (FP-12, adversarial stub p=0.92; real BiLSTM safely outputs p=0.001):
    Elderly nose-over-toes stand-up lunge from a chair behind a table (legs occluded,
    hips rise +25px UPWARD while torso pitches forward 55 deg and pauses leaning on table).
    Because `min_hip_velocity` checks speed magnitude rather than downward drop (`anti_adl.py:341`),
    upward hip lift passes rapid fall kinematics and triggers FALL DETECTED under high prob.
    """
    tr = _make_tracker(classifier, system_config, use_stub=True, stub_prob=0.92)
    seq = []
    for f in range(1, 200):
        s = f / 2.0
        if s < 22.0:
            p = 0.0
        elif s < 27.0:
            p = (s - 22.0) / 5.0
        elif s < 40.0:
            p = 1.0
        else:
            p = max(0.0, 1.0 - (s - 40.0) / 10.0)
        hip = (320.0 + 25.0 * p, 375.0 - 25.0 * p)  # hips moving UPWARD!
        ang = np.deg2rad(55.0 * p)
        sh = (hip[0] + 66.0 * float(np.sin(ang)), hip[1] - 66.0 * float(np.cos(ang)))
        hd = (sh[0] + 28.0 * float(np.sin(ang)), sh[1] - 28.0 * float(np.cos(ang)))
        k = _make_articulated((365, 420), (373, 420), (365, 370), (373, 370), hip, sh, hd)
        k[13:17] = 0.0
        seq.append(k)

    res = _run_seq(tr, seq, person_id=304)
    assert len(res["events"]) == 0, f"FP-12 stand-up lunge behind table (stub): {_diag(seq, res)}"


# ==============================================================================
# 4. EXERCISE & DYNAMIC MOTION: PLANK ENTRY, BURPEE, SIT-UPS, YOGA, Y-POSE STRETCH
# ==============================================================================


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.92"])
def test_audit_fp_standing_into_plank_and_burpee_exercise(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """
    CONFIRMED LEAK (FP-12, real BiLSTM p=0.931..0.995 + stub):
    Dropping from standing into a plank/push-up (0.73s) or performing a burpee (0.47s
    drop, brief 0.53s plank hold, jumping right back up) triggers FALL DETECTED because
    `post_impact_min_horizontal_steps=3` (~0.20s) confirms before the athlete jumps up!
    """
    # (a) Burpee (0.53s plank hold then jumps back upright)
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = []
    for f in range(1, 210):
        s = f / 2.0
        if s < 20.0:
            p = 0.0
        elif s < 27.0:
            p = (s - 20.0) / 7.0
        elif s < 35.0:
            p = 1.0
        elif s < 42.0:
            p = 1.0 - (s - 35.0) / 7.0
        else:
            p = 0.0
        ank_l = (200.0 * p + 314.0 * (1.0 - p), 420.0)
        ank_r = (206.0 * p + 326.0 * (1.0 - p), 420.0)
        knee_l = (255.0 * p + 314.0 * (1.0 - p), 412.0 * p + 372.0 * (1.0 - p))
        knee_r = (260.0 * p + 326.0 * (1.0 - p), 412.0 * p + 372.0 * (1.0 - p))
        hip = (305.0 * p + 320.0 * (1.0 - p), 392.0 * p + 324.0 * (1.0 - p))
        sh = (370.0 * p + 320.0 * (1.0 - p), 368.0 * p + 258.0 * (1.0 - p))
        hd = (398.0 * p + 320.0 * (1.0 - p), 358.0 * p + 230.0 * (1.0 - p))
        wr_l = (372.0 * p + 305.0 * (1.0 - p), 420.0 * p + 324.0 * (1.0 - p))
        wr_r = (378.0 * p + 335.0 * (1.0 - p), 420.0 * p + 324.0 * (1.0 - p))
        seq.append(_make_articulated(ank_l, ank_r, knee_l, knee_r, hip, sh, hd, wr_l=wr_l, wr_r=wr_r))

    res = _run_seq(tr, seq, person_id=401)
    assert len(res["events"]) == 0, f"FP-12 burpee exercise (0.53s plank): {_diag(seq, res)}"


def test_audit_fp_situps_on_mat_with_hip_rock_stub(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig
) -> None:
    """
    CONFIRMED LEAK (FP-12, adversarial stub p=0.92; real BiLSTM peaks at p=0.540):
    Fast sit-up reps on an exercise mat where the pelvis naturally shifts/rocks 22px
    passes `had_non_horizontal_prior` (sitting up < 54 deg) and `min_hip_velocity=0.015`.
    """
    tr = _make_tracker(classifier, system_config, use_stub=True, stub_prob=0.92)
    seq = []
    for f in range(1, 220):
        s = f / 2.0
        rep = 0.5 * (1.0 - float(np.cos(2.0 * np.pi * max(0.0, s - 20.0) / 14.0)))
        ank_l = (420.0, 420.0)
        ank_r = (426.0, 420.0)
        knee_l = (375.0, 380.0)
        knee_r = (381.0, 380.0)
        hip = (320.0 + 22.0 * rep, 412.0 - 8.0 * rep)
        ang = np.deg2rad(85.0 - 55.0 * rep)
        sh = (hip[0] - 66.0 * float(np.sin(ang)), hip[1] - 66.0 * float(np.cos(ang)))
        hd = (sh[0] - 28.0 * float(np.sin(ang)), sh[1] - 28.0 * float(np.cos(ang)))
        seq.append(_make_articulated(ank_l, ank_r, knee_l, knee_r, hip, sh, hd))

    res = _run_seq(tr, seq, person_id=402)
    assert len(res["events"]) == 0, f"FP-12 sit-ups on mat (stub): {_diag(seq, res)}"


def test_audit_fp_deep_yoga_forward_fold_head_below_hips_stub(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig
) -> None:
    """
    CONFIRMED BUG (FP-12, adversarial stub p=0.92):
    Standing deep yoga forward fold touching toes (`waist=115 deg`, head below hips)
    with natural counter-balance hip shift backward (-58px) makes `hip->ankle` angle
    exceed `0.65 rad`, and `torso_angle=115deg >= 1.85 rad, torso_dy <= -0.15` triggers
    Branch 2 inverted-torso acceptance (`anti_adl.py:268-273`).
    """
    tr = _make_tracker(classifier, system_config, use_stub=True, stub_prob=0.92)
    seq = []
    for f in range(1, 200):
        s = f / 2.0
        if s < 20.0:
            p = 0.0
        elif s < 27.0:
            p = (s - 20.0) / 7.0
        elif s < 60.0:
            p = 1.0
        else:
            p = max(0.0, 1.0 - (s - 60.0) / 10.0)
        ank_l = (315.0, 420.0)
        ank_r = (325.0, 420.0)
        knee_l = (315.0 + 18.0 * p, 372.0 + 8.0 * p)
        knee_r = (325.0 + 18.0 * p, 372.0 + 8.0 * p)
        hip = (320.0 - 58.0 * p, 324.0 + 25.0 * p)
        ang = np.deg2rad(115.0 * p)
        sh = (hip[0] + 66.0 * float(np.sin(ang)), hip[1] - 66.0 * float(np.cos(ang)))
        hd = (sh[0] + 28.0 * float(np.sin(ang)), sh[1] - 28.0 * float(np.cos(ang)))
        wr_l = (325.0, 415.0 * p + 324.0 * (1.0 - p))
        wr_r = (335.0, 415.0 * p + 324.0 * (1.0 - p))
        seq.append(_make_articulated(ank_l, ank_r, knee_l, knee_r, hip, sh, hd, wr_l=wr_l, wr_r=wr_r))

    res = _run_seq(tr, seq, person_id=403)
    assert len(res["events"]) == 0, f"FP-12 deep yoga forward fold (stub): {_diag(seq, res)}"


def test_audit_fp_100pct_upright_ypose_arm_stretch_behind_desk_torso_dy_bug(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig
) -> None:
    """
    CONFIRMED CODE BUG (FP-7b, adversarial stub p=0.92):
    A 100% VERTICAL, COMPLETELY UPRIGHT person (`torso_angle == 0.00 deg` on EVERY frame!)
    behind a desk/counter who raises both arms wide & high (Y-pose yawn/stretch/celebration)
    while stepping briskly sideways triggers FALL DETECTED!
    Root cause (`features.py:268` + `anti_adl.py:258`): `torso_dy = (hip_y - sh_y) / h_px`
    divides by full-keypoint `h_px` (including raised wrists), shrinking `torso_dy <= 0.25`
    while wide arms push `aspect >= 1.05`, causing Branch 1's `or sample.torso_dy <= 0.25`
    to classify a strictly vertical torso as HORIZONTAL!
    """
    tr = _make_tracker(classifier, system_config, use_stub=True, stub_prob=0.92)
    seq = []
    for f in range(1, 180):
        s = f / 2.0
        p = float(np.clip((s - 22.0) / 4.0, 0.0, 1.0))
        cx = 220.0 + 135.0 * p
        hip = (cx, 410.0)
        sh = (cx, 355.0)
        hd = (cx, 325.0)
        el_l = (cx - 15.0 - 70.0 * p, 380.0 - 110.0 * p)
        el_r = (cx + 15.0 + 70.0 * p, 380.0 - 110.0 * p)
        wr_l = (cx - 20.0 - 150.0 * p, 405.0 - 250.0 * p)
        wr_r = (cx + 20.0 + 150.0 * p, 405.0 - 250.0 * p)
        k = _make_articulated(
            (cx - 10, 500), (cx + 10, 500), (cx - 10, 455), (cx + 10, 455),
            hip, sh, hd, el_l, el_r, wr_l, wr_r,
        )
        k[13:17] = 0.0
        seq.append(k)

    # Sanity check: torso is literally 0.0 degrees upright on every single frame!
    assert max(extract_frame_sample(k).torso_angle for k in seq) < 1e-3

    res = _run_seq(tr, seq, person_id=404)
    assert len(res["events"]) == 0, (
        f"FP-7b 100%-upright (0.0deg) Y-pose stretch misclassified horizontal: {_diag(seq, res)}"
    )


# ==============================================================================
# 5. YOLO POSE NOISE, KEYPOINT GLITCHES, LOW-CONF HALLUCINATIONS, CONF FLICKER
# ==============================================================================


def test_audit_fp_sleeping_person_two_isolated_single_frame_glitches(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig
) -> None:
    """
    CONFIRMED CODE BUG (FP-5, adversarial stub p=0.92):
    A completely motionless sleeping person suffers TWO isolated 1-frame YOLO pose glitches
    1.47s apart (frames 51 and 95).
    Root cause (`features.py:444-457` + `features.py:484-570`):
      1. `had_non_horizontal_prior` counts ANY 2 non-horizontal frames anywhere in the
         30-step window (non-consecutive!).
      2. Endpoint differencing `samples[i] - samples[i - 4]` creates a massive fake
         velocity/dangle/daspect spike 4 strided steps AFTER a single-frame glitch!
    """
    tr = _make_tracker(classifier, system_config, use_stub=True, stub_prob=0.92)
    seq = [
        make_pose(tilt_deg=10.0, cx=320.0, ankle_y=400.0)
        if f in (51, 95)
        else make_pose(tilt_deg=85.0, cx=320.0, ankle_y=400.0)
        for f in range(1, 200)
    ]
    res = _run_seq(tr, seq, person_id=501)
    assert len(res["events"]) == 0, (
        f"FP-5 motionless sleeper + 2 isolated 1-frame glitches: {_diag(seq, res)}"
    )


def test_audit_fp_slow_lie_down_with_single_frame_pose_glitch(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig
) -> None:
    """
    CONFIRMED CODE BUG (FP-5, adversarial stub p=0.92):
    During a completely slow 2.8-second controlled lie-down, a SINGLE 1-frame YOLO pose
    glitch (frame 121) causes endpoint differencing `samples[i] - samples[i - 4]`
    (`features.py:484-570`) to latch `last_impulse_time` for 2.0s and fire FALL DETECTED!
    """
    tr = _make_tracker(classifier, system_config, use_stub=True, stub_prob=0.92)
    seq = []
    for f in range(1, 220):
        s = f / 2.0
        p = float(np.clip((s - 20.0) / 42.0, 0.0, 1.0))
        if f == 121:
            seq.append(make_pose(tilt_deg=5.0, cx=320.0))
        else:
            seq.append(make_pose(tilt_deg=85.0 * p, cx=320.0))

    res = _run_seq(tr, seq, person_id=502)
    assert len(res["events"]) == 0, (
        f"FP-5 slow 2.8s lie-down + single 1-frame glitch: {_diag(seq, res)}"
    )


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.92"])
def test_audit_fp_slow_lie_down_with_3frame_head_teleport_outlier(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """
    CONFIRMED CODE BUG (FP-5, real BiLSTM p=0.775 + stub):
    A brief 3-frame (0.10s) YOLO head-keypoint teleport to the top-left corner (30, 30)
    during a completely slow 2.8s controlled lie-down triggers FALL DETECTED on BOTH the
    real trained BiLSTM AND the Anti-ADL kinematic filter (`features.py:484-570`).
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = []
    for f in range(1, 220):
        s = f / 2.0
        p = float(np.clip((s - 20.0) / 42.0, 0.0, 1.0))
        k = make_pose(tilt_deg=85.0 * p, cx=320.0)
        if f in (121, 122, 123):
            k[0:5, 0] = 30.0
            k[0:5, 1] = 30.0
        seq.append(k)

    res = _run_seq(tr, seq, person_id=503)
    assert len(res["events"]) == 0, (
        f"FP-5 slow 2.8s lie-down + 3-frame head teleport: {_diag(seq, res)}"
    )


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.92"])
def test_audit_fp_four_low_conf_hallucinated_keypoints_pass_dead_conf_gate(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """
    CONFIRMED CODE BUG (FP-8, real BiLSTM p=0.738 + stub):
    Four hallucinated keypoints at `conf=0.21` (e.g. background couch/laundry false
    detection unlocked by `det_conf=0.15` & `bytetrack_fall.yaml` `new_track_thresh=0.18`)
    pass as 100% valid frames and confirm FALL DETECTED on the REAL BiLSTM!
    Root cause (`features.py:214-216` + `config.py:90-91`): because `valid_mask` already
    filters `c >= min_keypoint_conf (0.20)`, the `mean_conf_valid < min_frame_mean_conf
    (0.20)` gate is mathematically dead code whenever `valid_count >= 4`.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = []
    for f in range(1, 140):
        k = np.zeros((17, 3), dtype=np.float32)
        if f < 45:
            k[5] = [310.0, 260.0, 0.22]
            k[6] = [330.0, 260.0, 0.22]
            k[11] = [310.0, 340.0, 0.22]
            k[12] = [330.0, 340.0, 0.22]
        else:
            p = float(np.clip((f - 45) / 10.0, 0.0, 1.0))
            k[5] = [310.0 + 70.0 * p, 260.0 + 80.0 * p, 0.21]
            k[6] = [330.0 + 70.0 * p, 260.0 + 85.0 * p, 0.21]
            k[11] = [310.0 - 20.0 * p, 340.0 + 10.0 * p, 0.21]
            k[12] = [330.0 - 20.0 * p, 340.0 + 15.0 * p, 0.21]
        seq.append(k)

    res = _run_seq(tr, seq, person_id=504)
    assert len(res["events"]) == 0, (
        f"FP-8 4 low-conf (0.21) hallucinated keypoints triggered FALL: {_diag(seq, res)}"
    )


def test_audit_fp_confidence_flickering_around_020_on_motionless_seated_person(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig
) -> None:
    """
    CONFIRMED CODE BUG (FP-7c, adversarial stub p=0.92):
    A 100% MOTIONLESS seated upright person whose keypoint confidences flicker across
    `min_keypoint_conf=0.20` (`0.18 <-> 0.22` on legs and R-shoulder/L-hip) triggers
    FALL DETECTED with ZERO actual body movement!
    Root cause: `features.py:262-264` computes diagonal `(L-sh, R-hip)` torso angle
    AND `features.py:468-478` teleports shoulder/hip midpoints when 1 side drops < 0.20.
    """
    tr = _make_tracker(classifier, system_config, use_stub=True, stub_prob=0.92)
    seq = []
    for f in range(1, 180):
        k = make_pose(tilt_deg=0.0, body_height=220.0, cx=320.0, ankle_y=450.0)
        k[5, :2] = [245.0, 260.0]
        k[6, :2] = [395.0, 260.0]
        k[11, :2] = [265.0, 355.0]
        k[12, :2] = [375.0, 355.0]
        k[9, :2] = [210.0, 345.0]
        k[10, :2] = [430.0, 345.0]
        if f >= 45:
            k[13:17, 2] = 0.18 if (f % 4 != 0) else 0.22
            k[6, 2] = 0.18
            k[11, 2] = 0.18
        seq.append(k)

    res = _run_seq(tr, seq, person_id=505)
    assert len(res["events"]) == 0, (
        f"FP-7c motionless person + conf flicker around 0.20: {_diag(seq, res)}"
    )


def test_audit_safe_sudden_detector_bbox_resize_ignored(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig
) -> None:
    """
    VERIFIED SAFE REGRESSION GUARD:
    Sudden huge horizontal detector `bbox_xyxy` resize while standing keypoints remain
    normal must not trigger any false alarm.
    """
    tr = _make_tracker(classifier, system_config, use_stub=True, stub_prob=0.95)
    events: list[FallConfirmationEvent] = []
    for f in range(1, 120):
        k = make_pose(tilt_deg=0.0, cx=320.0)
        b = bbox_from_kpts(k)
        if f >= 45:
            b = np.array([b[0] - 200.0, b[1] + 50.0, b[2] + 200.0, b[3]], dtype=np.float32)
        _, ev = tr.process_detections(
            np.array([506], dtype=np.int64),
            b[None, :],
            k[None, :, :],
            now_mono=f / 30.0,
            now_wall=1700000000.0 + f / 30.0,
        )
        events.extend(ev)
    assert len(events) == 0


# ==============================================================================
# 6. OCCLUSION & FRAME BOUNDARY ARTIFACTS
# ==============================================================================


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.92"])
def test_audit_fp_standing_person_walking_to_bottom_frame_edge(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """
    CONFIRMED CODE BUG (FP-6, real BiLSTM p=0.887 + stub):
    Standing person walking toward the bottom edge of the CCTV frame (looking slightly
    down/sideways at phone or doorway) loses legs & hips off `y >= H`, leaving only
    head + shoulders + arms (`torso_ok=False`). Aspect spikes to ~4.0 and Branch 0b
    (`anti_adl.py:238-251`) classifies the frame as HORIZONTAL even with level shoulders,
    firing FALL DETECTED on BOTH real BiLSTM and stub!
    """
    H_img = 480.0
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = []
    for f in range(1, 160):
        ankle_y = 420.0 + 4.0 * min(f, 51)
        k = make_pose(tilt_deg=0.0, waist_bend_deg=25.0, body_height=220.0, cx=320.0, ankle_y=ankle_y)
        k[:5, 1] += 35.0
        k[:5, 0] += 25.0
        k[k[:, 1] >= H_img - 2.0] = 0.0
        seq.append(k)

    res = _run_seq(tr, seq, person_id=601)
    assert len(res["events"]) == 0, (
        f"FP-6 walking to bottom frame edge (head/shoulders left): {_diag(seq, res)}"
    )


def test_audit_fp_100pct_upright_walks_behind_counter_stale_ref_standing_h(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig
) -> None:
    """
    CONFIRMED CODE BUG (FP-7a, adversarial stub p=0.92):
    A 100% VERTICAL, COMPLETELY UPRIGHT person (`torso_angle == 0.00 deg` on EVERY frame!)
    starts close to camera (`ref_standing_h_px ~ 310px`), then walks briskly behind a
    long counter deeper into the room (`leg_ok=False`, `H=170px`, upper `h_px ~ 85px`).
    Root cause (`anti_adl.py:147` + `anti_adl.py:276-292`): `_update_standing_reference`
    stops updating when `leg_ok=False`, leaving stale `ref_standing_h_px=310px`. Branch 3
    then evaluates `h_px/ref_h <= 0.45`, `aspect >= 0.90`, `torso_dy * h_px / ref_h <= 0.22`
    and classifies a 0.0-degree upright person as HORIZONTAL -> FALL DETECTED!
    """
    tr = _make_tracker(classifier, system_config, use_stub=True, stub_prob=0.92)
    seq = []
    for f in range(1, 190):
        s = f / 2.0
        if s < 20.0:
            seq.append(_make_front_person(cx=240.0, ankle_y=460.0, body_height=320.0))
        elif s < 28.0:
            p = (s - 20.0) / 8.0
            seq.append(
                _make_front_person(
                    cx=240.0 + 180.0 * p,
                    ankle_y=460.0 - 60.0 * p,
                    body_height=320.0 - 150.0 * p,
                    crop_legs=True,
                )
            )
        else:
            seq.append(
                _make_front_person(cx=420.0, ankle_y=400.0, body_height=170.0, crop_legs=True)
            )

    assert max(extract_frame_sample(k).torso_angle for k in seq) < 1e-3

    res = _run_seq(tr, seq, person_id=602)
    assert len(res["events"]) == 0, (
        f"FP-7a 100%-upright walking behind counter (stale ref_standing_h_px): {_diag(seq, res)}"
    )


def test_audit_fp_motionless_seated_diagonal_torso_occlusion(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig
) -> None:
    """
    CONFIRMED CODE BUG (FP-7c, adversarial stub p=0.92):
    A 100% MOTIONLESS upright seated person (zero pixel velocity!) whose right shoulder
    (kpt 6) and left hip (kpt 11) are occluded by a foreground object triggers FALL DETECTED!
    Root cause:
      - `features.py:262-264`: diagonal fallback `(L-sh, R-hip)` invents a >47 deg tilt.
      - `features.py:468-478`: anchor midpoint teleports from center to remaining side
        keypoint, fabricating `core_vel >= 0.085` and `hip_vel >= 0.015` from zero motion.
    """
    tr = _make_tracker(classifier, system_config, use_stub=True, stub_prob=0.92)
    seq = []
    for f in range(1, 170):
        k = make_pose(tilt_deg=0.0, body_height=220.0, cx=320.0, ankle_y=450.0)
        k[13:17] = 0.0
        k[5, :2] = [245.0, 260.0]
        k[6, :2] = [395.0, 260.0]
        k[11, :2] = [265.0, 355.0]
        k[12, :2] = [375.0, 355.0]
        k[9, :2] = [210.0, 345.0]
        k[10, :2] = [430.0, 345.0]
        if f >= 45:
            k[6] = 0.0
            k[11] = 0.0
        seq.append(k)

    res = _run_seq(tr, seq, person_id=603)
    assert len(res["events"]) == 0, (
        f"FP-7c motionless seated diagonal torso occlusion: {_diag(seq, res)}"
    )


def test_audit_fp_webcam_bust_head_tilted_onto_hand_level_shoulders(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig
) -> None:
    """
    CONFIRMED CODE BUG (FP-6, adversarial stub p=0.92):
    In a laptop webcam bust shot (hips cropped, `torso_ok=False`), tilting one's head
    sideways onto a hand while shoulders stay 100% LEVEL (`sh_line_angle == 0.0`) passes
    `head_laterally_horizontal` (`anti_adl.py:238-251`) and fires FALL DETECTED.
    """
    tr = _make_tracker(classifier, system_config, use_stub=True, stub_prob=0.92)
    seq = []
    for f in range(1, 170):
        s = f / 2.0
        p = float(np.clip((s - 22.0) / 4.0, 0.0, 1.0))
        cx, sh_y = 320.0, 340.0
        hx = cx + 72.0 * p
        hy = sh_y - 72.0 + 55.0 * p
        k = np.zeros((17, 3), dtype=np.float32)
        pts = {
            0: (hx, hy),
            1: (hx - 8.0, hy - 6.0),
            2: (hx + 8.0, hy - 6.0),
            3: (hx - 15.0, hy - 2.0),
            4: (hx + 15.0, hy - 2.0),
            5: (cx - 60.0, sh_y),
            6: (cx + 60.0, sh_y),
            7: (cx - 75.0, sh_y + 45.0 - 20.0 * p),
            8: (cx + 75.0, sh_y + 45.0 - 20.0 * p),
            9: (cx - 80.0, sh_y + 65.0 - 35.0 * p),
            10: (cx + 75.0, sh_y + 65.0 - 65.0 * p),
        }
        for i, (x, y) in pts.items():
            k[i] = [x, y, 0.90]
        seq.append(k)

    res = _run_seq(tr, seq, person_id=604)
    assert len(res["events"]) == 0, (
        f"FP-6 webcam bust head tilted onto hand (level shoulders): {_diag(seq, res)}"
    )


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.92"])
def test_audit_safe_entering_frame_already_lying_down(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """
    VERIFIED SAFE REGRESSION GUARD:
    Person already lying flat entering frame from the right edge (e.g. camera pan at
    18px/frame) must produce 0 false alarms.
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = []
    for f in range(1, 160):
        cx = 640.0 - 18.0 * min(f, 22)
        k = make_pose(tilt_deg=85.0, cx=cx, ankle_y=400.0)
        k[k[:, 0] > 640.0] = 0.0
        seq.append(k)

    res = _run_seq(tr, seq, person_id=605)
    assert len(res["events"]) == 0, f"Entering frame already lying FP: {_diag(seq, res)}"


# ==============================================================================
# 7. BLUR-RELINK (PATH B) & ID-RELINK (PATH A) FALSE TRIGGERS
# ==============================================================================


def test_audit_fp_blur_relink_real_bilstm_crouch_behind_sofa_fires_on_sleeper(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig
) -> None:
    """
    CONFIRMED BUG (FP-3, REAL BiLSTM `fall_bilstm_v2.pt`):
    Person A quickly crouches (42 deg lean, NOT a fall) behind a sofa and disappears
    from view. 1.8s later (<= `blur_fall_relink_seconds=3.5s`), Person B lying peacefully
    on the couch nearby appears as tracker ID=2.
    Path B (`anti_adl.py:711-784`) relinks Person B onto Person A (`person_id=1`), forces
    `verifying_post_impact=True`, and fires a false FALL DETECTED!
    """
    tr = _make_tracker(classifier, system_config, use_stub=False)
    fps = 30.0
    t = 0.0
    for f in range(1, 45):
        t = f / fps
        k_a = make_pose(tilt_deg=0.0, body_height=200.0, cx=320.0, ankle_y=360.0)
        tr.process_detections(
            np.array([1], dtype=np.int64),
            bbox_from_kpts(k_a)[None, :],
            k_a[None, :, :],
            t,
            1700000000.0 + t,
        )
    # Person A crouches down to pick up shoes behind sofa (42 deg) then vanishes
    for i in range(1, 13):
        t += 1.0 / fps
        p = i / 12.0
        k_a = _make_articulated(
            ank_l=(314.0, 360.0),
            ank_r=(326.0, 360.0),
            knee_l=(314.0 + 42.0 * p, 312.0 + 22.0 * p),
            knee_r=(326.0 + 42.0 * p, 312.0 + 22.0 * p),
            hip=(320.0 - 25.0 * p, 264.0 + 84.0 * p),
            sh=(
                320.0 - 25.0 * p + 66.0 * float(np.sin(np.deg2rad(42.0 * p))),
                264.0 + 84.0 * p - 66.0 * float(np.cos(np.deg2rad(42.0 * p))),
            ),
            hd=(
                320.0 - 25.0 * p + 94.0 * float(np.sin(np.deg2rad(42.0 * p))),
                264.0 + 84.0 * p - 94.0 * float(np.cos(np.deg2rad(42.0 * p))),
            ),
        )
        tr.process_detections(
            np.array([1], dtype=np.int64),
            bbox_from_kpts(k_a)[None, :],
            k_a[None, :, :],
            t,
            1700000000.0 + t,
        )

    # 1.8s later, Person B lying peacefully nearby appears as ID=2
    t_start = t + 1.8
    k_b = make_pose(tilt_deg=85.0, body_height=200.0, cx=300.0, ankle_y=450.0)
    events: list[FallConfirmationEvent] = []
    for f in range(1, 30):
        tc = t_start + f / fps
        _, ev = tr.process_detections(
            np.array([2], dtype=np.int64),
            bbox_from_kpts(k_b)[None, :],
            k_b[None, :, :],
            tc,
            1700000000.0 + tc,
        )
        events.extend(ev)

    assert len(events) == 0, (
        f"FP-3 Path B blur-relink (REAL BiLSTM): Person A crouching behind sofa relinked "
        f"onto sleeper B 1.8s later and fired FALL: {events}"
    )


def test_audit_fp_blur_relink_real_bilstm_overrides_adl_suppressed(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig
) -> None:
    """
    CONFIRMED BUG (FP-3, REAL BiLSTM `fall_bilstm_v2.pt`):
    Person A slowly stoops/sits (explicitly rejected as `ADL_SUPPRESSED`, `consec=0`)
    and vanishes behind furniture. 1.8s later Person B lying nearby appears as ID=2.
    Root cause (`anti_adl.py:714-728`): Path B checks `last_prob >= threshold` and
    `recent_downward_velocity >= 0.025`, completely ignoring that Person A was
    `ADL_SUPPRESSED`, forcing `verifying_post_impact=True` -> false FALL DETECTED!
    """
    tr = _make_tracker(classifier, system_config, use_stub=False)
    fps = 30.0
    t = 0.0
    for f in range(1, 45):
        t = f / fps
        k_a = make_pose(tilt_deg=0.0, body_height=200.0, cx=320.0, ankle_y=360.0)
        tr.process_detections(
            np.array([1], dtype=np.int64),
            bbox_from_kpts(k_a)[None, :],
            k_a[None, :, :],
            t,
            1700000000.0 + t,
        )
    for i in range(1, 35):
        t += 1.0 / fps
        p = i / 34.0
        k_a = make_pose(tilt_deg=50.0 * p, knee_bend=0.6 * p, body_height=200.0, cx=320.0, ankle_y=360.0)
        tr.process_detections(
            np.array([1], dtype=np.int64),
            bbox_from_kpts(k_a)[None, :],
            k_a[None, :, :],
            t,
            1700000000.0 + t,
        )
    assert tr.tracks[1].status == PersonStatus.ADL_SUPPRESSED
    assert tr.tracks[1].consecutive_pos_windows == 0

    t_start = t + 1.8
    k_b = make_pose(tilt_deg=85.0, body_height=200.0, cx=300.0, ankle_y=440.0)
    events: list[FallConfirmationEvent] = []
    for f in range(1, 30):
        tc = t_start + f / fps
        _, ev = tr.process_detections(
            np.array([2], dtype=np.int64),
            bbox_from_kpts(k_b)[None, :],
            k_b[None, :, :],
            tc,
            1700000000.0 + tc,
        )
        events.extend(ev)

    assert len(events) == 0, (
        f"FP-3 Path B blur-relink (REAL BiLSTM) overrode ADL_SUPPRESSED track and fired FALL: {events}"
    )


def test_audit_fp_blur_relink_slow_walk_toward_camera_fires_even_when_sleeper_prob_002(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig
) -> None:
    """
    CONFIRMED BUG (FP-3, stub `0.70` on A -> `0.02` on B):
    Person A walks slowly toward camera (`+3px/frame` downward in image -> `down_v=0.031 >= 0.025`,
    `ADL_SUPPRESSED`, `consec=0`) and exits. 1.5s later Person B appears lying calmly with
    BiLSTM `prob=0.02`. Path B promotes A onto B, forces `verifying_post_impact=True`,
    and State 2 ignores `prob=0.02` -> false FALL DETECTED!
    """
    phase = {"p": "a"}
    tr = _make_tracker(
        classifier,
        system_config,
        use_stub=True,
        stub_prob=(lambda _s: 0.70 if phase["p"] == "a" else 0.02),
    )
    fps = 30.0
    t = 0.0
    for f in range(1, 55):
        t = f / fps
        k_a = make_pose(tilt_deg=0.0, body_height=200.0, cx=320.0, ankle_y=300.0 + 3.0 * f)
        tr.process_detections(
            np.array([1], dtype=np.int64),
            bbox_from_kpts(k_a)[None, :],
            k_a[None, :, :],
            t,
            1700000000.0 + t,
        )
    assert tr.tracks[1].status == PersonStatus.ADL_SUPPRESSED
    assert tr.tracks[1].consecutive_pos_windows == 0

    phase["p"] = "b"
    t_start = t + 1.5
    k_b = make_pose(tilt_deg=85.0, body_height=200.0, cx=300.0, ankle_y=520.0)
    events: list[FallConfirmationEvent] = []
    for f in range(1, 25):
        tc = t_start + f / fps
        _, ev = tr.process_detections(
            np.array([2], dtype=np.int64),
            bbox_from_kpts(k_b)[None, :],
            k_b[None, :, :],
            tc,
            1700000000.0 + tc,
        )
        events.extend(ev)

    assert len(events) == 0, (
        f"FP-3 Path B blur-relink fired on slow-walking ADL_SUPPRESSED track with prob_B=0.02: {events}"
    )


def test_audit_fp_path_a_relink_standing_exits_revealing_sleeper_real_bilstm(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig
) -> None:
    """
    CONFIRMED BUG (FP-4, REAL BiLSTM `fall_bilstm_v2.pt`, p=0.995):
    Caregiver (ID=2) stands in front of a sleeping person (occluding them), leans down
    slightly (35 deg over 0.2s, e.g. tucking blanket), and steps out of view, revealing
    the already-sleeping person 2 frames later as new tracker ID=3.
    Path A (`anti_adl.py:647-671`) widens `max_center=0.55` / `max_joint=0.50` for
    `old_aspect < 0.85 -> new_aspect >= 0.85` and grafts the revealed sleeper onto
    caregiver ID=2, synthesizing an instant standing->lying fall that fools REAL BiLSTM!
    """
    tr = _make_tracker(classifier, system_config, use_stub=False)
    fps = 30.0
    k_sleep = make_pose(tilt_deg=85.0, body_height=200.0, cx=300.0, ankle_y=420.0)
    for f in range(1, 45):
        t = f / fps
        k_b = make_pose(tilt_deg=0.0, body_height=200.0, cx=395.0, ankle_y=420.0)
        tr.process_detections(
            np.array([2], dtype=np.int64),
            bbox_from_kpts(k_b)[None, :],
            k_b[None, :, :],
            t,
            1700000000.0 + t,
        )
    for i in range(1, 7):
        t = (44 + i) / fps
        k_b = make_pose(tilt_deg=35.0 * (i / 6.0), body_height=200.0, cx=395.0, ankle_y=420.0)
        tr.process_detections(
            np.array([2], dtype=np.int64),
            bbox_from_kpts(k_b)[None, :],
            k_b[None, :, :],
            t,
            1700000000.0 + t,
        )

    events: list[FallConfirmationEvent] = []
    for f in range(53, 110):
        t = f / fps
        _, ev = tr.process_detections(
            np.array([3], dtype=np.int64),
            bbox_from_kpts(k_sleep)[None, :],
            k_sleep[None, :, :],
            t,
            1700000000.0 + t,
        )
        events.extend(ev)

    assert len(events) == 0, (
        f"FP-4 Path A relink grafted revealed sleeper onto departed caregiver (REAL BiLSTM): {events}"
    )


def test_audit_fp_path_a_relink_calm_standing_instant_snap_to_sleeper_stub(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig
) -> None:
    """
    CONFIRMED BUG (FP-4, adversarial stub p=0.92):
    A 100% calm, upright, zero-velocity standing person (ID=2) disappears on frame 50;
    just 0.067s (2 frames) later an already-flat sleeping person appears nearby as ID=3.
    Path A (`anti_adl.py:647-671`) relinks ID=3 onto calm standing ID=2 despite it being
    physically impossible to fall from 0 deg to 85 deg in 67ms!
    """
    tr = _make_tracker(classifier, system_config, use_stub=True, stub_prob=0.92)
    fps = 30.0
    k_stand = make_pose(tilt_deg=0.0, body_height=200.0, cx=395.0, ankle_y=420.0)
    k_sleep = make_pose(tilt_deg=85.0, body_height=200.0, cx=300.0, ankle_y=420.0)
    for f in range(1, 50):
        t = f / fps
        tr.process_detections(
            np.array([2], dtype=np.int64),
            bbox_from_kpts(k_stand)[None, :],
            k_stand[None, :, :],
            t,
            1700000000.0 + t,
        )
    events: list[FallConfirmationEvent] = []
    last_pid = None
    for f in range(51, 100):
        t = f / fps
        ui, ev = tr.process_detections(
            np.array([3], dtype=np.int64),
            bbox_from_kpts(k_sleep)[None, :],
            k_sleep[None, :, :],
            t,
            1700000000.0 + t,
        )
        last_pid = ui[0].person_id
        events.extend(ev)

    assert len(events) == 0, (
        f"FP-4 Path A unphysically relinked calm standing ID=2 onto flat sleeper (pid={last_pid}): {events}"
    )


# ==============================================================================
# 8. MULTI-PERSON INTERACTIONS: WALKING PAST SLEEPER CAUSING OVERLAP / ID SWAP
# ==============================================================================


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.92"])
def test_audit_fp_multiperson_crossing_in_front_of_sleeper_id_swap(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """
    CONFIRMED BUG (FP-4, REAL BiLSTM p=0.995 + stub):
    Person #1 is peacefully lying on a couch/mat; Person #2 walks directly in front of
    Person #1, causing an 8-frame overlapping pose blend and ByteTrack ID swap (`1 <-> 2`).
    Track #2 inherits standing history followed by lying posture with a fake velocity
    spike -> BOTH real BiLSTM (`p=0.995`) AND Anti-ADL confirm a false FALL DETECTED!
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    fps = 30.0
    k_sleep = make_pose(tilt_deg=85.0, cx=260.0, ankle_y=420.0)
    events: list[FallConfirmationEvent] = []

    for f in range(1, 150):
        t = f / fps
        cx_walk = 120.0 + 6.0 * f
        k_walk = make_pose(tilt_deg=0.0, cx=cx_walk, ankle_y=420.0)
        if f < 40:
            ids = np.array([1, 2], dtype=np.int64)
            kpts_b = np.stack([k_sleep, k_walk], axis=0)
        elif f < 48:
            alpha = (f - 39) / 8.0
            k_blend = (1.0 - alpha) * k_walk + alpha * k_sleep
            ids = np.array([1, 2], dtype=np.int64)
            kpts_b = np.stack([k_walk, k_blend], axis=0)
        else:
            ids = np.array([2, 1], dtype=np.int64)
            kpts_b = np.stack([k_sleep, k_walk], axis=0)
        _, ev = tr.process_detections(
            ids,
            np.stack([bbox_from_kpts(kpts_b[0]), bbox_from_kpts(kpts_b[1])], axis=0),
            kpts_b,
            t,
            1700000000.0 + t,
        )
        events.extend(ev)

    assert len(events) == 0, (
        f"FP-4 multi-person crossing overlap + ID swap caused false FALL (stub={use_stub}): {events}"
    )


# ==============================================================================
# 9. CAMERA BUMP / TILT, LIVE-STREAM BUFFER BURST, FPS DROP, LIGHTING FLICKER
# ==============================================================================


def test_audit_fp_camera_bump_tilt_while_sleeping_rapid_plunge_bypass(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig
) -> None:
    """
    CONFIRMED CODE BUG (FP-9, adversarial stub p=0.92):
    A tripod bump or PTZ camera tilt upward shifts the entire frame downward (+130px in y
    over 0.27s) while a person is motionless and sleeping on a bed/couch.
    Root cause (`anti_adl.py:327-333`): `rapid_vertical_plunge` (`down_v >= 0.14` and
    `hip_down_v >= 0.11`) bypasses `had_non_horizontal_prior`, `dangle`, and `daspect`
    even on a 100% rigid translation (`da=0.0, dasp=0.0`)!
    """
    tr = _make_tracker(classifier, system_config, use_stub=True, stub_prob=0.92)
    seq = []
    for f in range(1, 180):
        s = f / 2.0
        shift_y = 130.0 * float(np.clip((s - 30.0) / 4.0, 0.0, 1.0))
        seq.append(make_pose(tilt_deg=85.0, cx=300.0, ankle_y=260.0 + shift_y))

    res = _run_seq(tr, seq, person_id=901)
    assert len(res["events"]) == 0, (
        f"FP-9 camera tilt/bump (+130px y) bypassed had_non_horizontal_prior: {_diag(seq, res)}"
    )


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.92"])
def test_audit_fp_live_stream_buffer_catchup_burst_doubles_slow_lie_velocity(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """
    CONFIRMED BUG (FP-10, REAL BiLSTM p=0.998 + stub):
    During a completely slow 2.6-second controlled lie-down on a live webcam/RTSP feed,
    buffered frames catching up at 2x rate (`dt = 1/60s` wall time per `1/30s` video
    frame via `main.py:198` `time.monotonic()`) halve `eff_lag` (`features.py:499`),
    doubling all computed velocities and turning a slow lie-down into FALL DETECTED!
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq: list[np.ndarray] = []
    ts: list[float] = []
    t = 0.0
    for _ in range(44):
        t += 1.0 / 30.0
        ts.append(t)
        seq.append(make_pose(tilt_deg=0.0, cx=320.0))
    for i in range(1, 130):
        video_t = i / 30.0
        p = float(np.clip(video_t / 2.6, 0.0, 1.0))
        t += (1.0 / 60.0) if i <= 78 else (1.0 / 30.0)
        ts.append(t)
        seq.append(make_pose(tilt_deg=85.0 * p, cx=320.0))

    res = _run_seq(tr, seq, person_id=902, timestamps=ts)
    assert len(res["events"]) == 0, (
        f"FP-10 live-stream 2x buffer catch-up burst turned slow 2.6s lie into FALL: {_diag(seq, res)}"
    )


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.92"])
def test_audit_safe_sudden_fps_drop_30_to_5fps_and_lighting_flicker_slow_lie(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """
    VERIFIED SAFE REGRESSION GUARD:
    (a) Sudden FPS drop from 30 FPS -> 5 FPS during a slow 2.5s controlled lie-down
        (even though real BiLSTM fires p=0.961 because `build_features` is unscaled!)
        is safely suppressed by `eff_lag = max(dt * 15.0, 1.0)` in `features.py:499`.
    (b) Periodic lighting blackout flicker (`conf=0.05` dark frames) during a slow 2.6s
        lie-down is safely suppressed.
    """
    # (a) Sudden FPS drop 30 -> 5 FPS
    tr1 = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq1: list[np.ndarray] = []
    ts1: list[float] = []
    t = 0.0
    for _ in range(45):
        t += 1.0 / 30.0
        ts1.append(t)
        seq1.append(make_pose(tilt_deg=0.0, cx=320.0))
    t0 = t
    for _ in range(25):
        t += 1.0 / 5.0
        ts1.append(t)
        p = float(np.clip((t - t0) / 2.5, 0.0, 1.0))
        seq1.append(make_pose(tilt_deg=85.0 * p, cx=320.0))
    res1 = _run_seq(tr1, seq1, person_id=903, timestamps=ts1)
    assert len(res1["events"]) == 0, f"30->5 FPS drop slow lie FP: {_diag(seq1, res1)}"

    # (b) Lighting blackout flicker during slow 2.6s lie-down
    tr2 = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq2 = []
    for f in range(1, 220):
        s = f / 2.0
        p = float(np.clip((s - 20.0) / 39.0, 0.0, 1.0))
        dark = (f % 11) in (0, 1, 2)
        seq2.append(make_pose(tilt_deg=85.0 * p, conf=(0.05 if dark else 0.90), cx=320.0))
    res2 = _run_seq(tr2, seq2, person_id=904)
    assert len(res2["events"]) == 0, f"Lighting blackout flicker slow lie FP: {_diag(seq2, res2)}"


# ==============================================================================
# 10. COOLDOWN / STATE OSCILLATION SPAM (COUCH TV WATCHING)
# ==============================================================================


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_bilstm", "stub_0.92"])
def test_audit_fp_couch_tv_watching_sit_up_recline_oscillation_spam(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig, use_stub: bool
) -> None:
    """
    CONFIRMED BUG (FP-11, REAL BiLSTM p=0.993 + stub -> emits 3 FALL DETECTED events in 23s!):
    Person watching TV on a couch sits upright with feet on floor for 1.8s (reaching for
    drink/remote -> clears `min_alert_display_seconds=4.0s` + `recovery_upright_steps=8`),
    then leans back onto couch pillows (60 deg, feet up). Repeating 3 cycles in 23s
    spams 3 separate `FallConfirmationEvent` triggers on the same person!
    """
    tr = _make_tracker(classifier, system_config, use_stub=use_stub)
    seq = []
    for f in range(1, 690):
        t = f / 30.0
        cycle = t % 7.5
        if cycle < 1.8 or cycle >= 6.5:
            k = make_pose(tilt_deg=0.0, knee_bend=0.80, waist_bend_deg=5.0, cx=320.0, ankle_y=420.0)
        elif cycle < 2.2:
            p = (cycle - 1.8) / 0.4
            ank_l = (315.0 + 100.0 * p, 420.0)
            ank_r = (325.0 + 100.0 * p, 420.0)
            knee_l = (335.0 + 40.0 * p, 390.0 + 15.0 * p)
            knee_r = (343.0 + 40.0 * p, 390.0 + 15.0 * p)
            hip = (320.0 - 20.0 * p, 370.0 + 30.0 * p)
            a = np.deg2rad(60.0 * p)
            sh = (hip[0] - 66.0 * float(np.sin(a)), hip[1] - 66.0 * float(np.cos(a)))
            hd = (sh[0] - 28.0 * float(np.sin(a)), sh[1] - 28.0 * float(np.cos(a)))
            k = _make_articulated(ank_l, ank_r, knee_l, knee_r, hip, sh, hd)
        else:
            ank_l = (415.0, 420.0)
            ank_r = (425.0, 420.0)
            knee_l = (375.0, 405.0)
            knee_r = (383.0, 405.0)
            hip = (300.0, 400.0)
            a = np.deg2rad(60.0)
            sh = (hip[0] - 66.0 * float(np.sin(a)), hip[1] - 66.0 * float(np.cos(a)))
            hd = (sh[0] - 28.0 * float(np.sin(a)), sh[1] - 28.0 * float(np.cos(a)))
            k = _make_articulated(ank_l, ank_r, knee_l, knee_r, hip, sh, hd)
        seq.append(k)

    res = _run_seq(tr, seq, person_id=1001)
    assert len(res["events"]) == 0, (
        f"FP-11 couch TV oscillation spammed {len(res['events'])} false falls in 23s: {_diag(seq, res)}"
    )
