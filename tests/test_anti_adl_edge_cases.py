"""
2. Edge-case false-positive suppression (Anti-ADL) tests:
   - Fast sit-down onto a chair (ngồi xuống nhanh)
   - Bending down quickly to pick up an object (cúi nhặt đồ)
   - Deep crouch / squat (ngồi xổm)
   - Slow controlled lie-down (nằm xuống chậm) — both keypoint & real-pixel video
   - Heavy occlusion (<0.20 confidence) and single-frame YOLO pose jitter spike
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from anti_adl import MultiPersonFallTracker, PersonStatus
from config import SystemConfig
from main import FallDetectionEngine
from model import FallBiLSTMClassifier

from conftest import (
    StubBiLSTMClassifier,
    build_real_pixel_video,
    make_pose,
    run_single_person_sequence,
)


def _make_stub_tracker(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    prob: float = 0.96,
) -> MultiPersonFallTracker:
    return MultiPersonFallTracker(
        classifier=StubBiLSTMClassifier(classifier, prob_fn=prob),
        pose_cfg=system_config.pose,
        bilstm_cfg=system_config.bilstm,
        anti_adl_cfg=system_config.anti_adl,
    )


def test_edge_fast_sit_down_no_false_alarm_real_model(tracker: MultiPersonFallTracker) -> None:
    """
    Ngồi xuống ghế nhanh (0.4s abrupt knee/hip drop + 22 deg forward lean while sitting,
    then remaining seated upright) must NOT trigger a fall.
    """
    seq: list[np.ndarray] = []
    for f_idx in range(1, 170):
        s_step = f_idx / 2.0
        # Rapid drop over 6 strided steps (~0.40s at 30 FPS)
        sit_prog = float(np.clip((s_step - 22.0) / 6.0, 0.0, 1.0) ** 1.3)
        # Brief forward torso lean during descent, settling upright on chair
        lean_pulse = 22.0 * float(np.sin(np.pi * np.clip((s_step - 22.0) / 10.0, 0.0, 1.0)))
        kpts = make_pose(
            knee_bend=0.85 * sit_prog,
            waist_bend_deg=lean_pulse + 8.0 * sit_prog,
            cx=280.0,
        )
        seq.append(kpts)

    res = run_single_person_sequence(tracker, seq, person_id=1)
    assert len(res["events"]) == 0, f"False alarm on fast sit-down: {res['events']}"
    assert PersonStatus.FALL_CONFIRMED not in res["statuses"]


def test_edge_fast_sit_down_blocked_even_under_adversarial_bilstm(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
) -> None:
    """
    Even if BiLSTM erroneously fires p=0.96 during a very fast sit-down, the post-impact
    horizontal posture verification gate must suppress it (0 confirmed falls).
    """
    stub_tracker = _make_stub_tracker(classifier, system_config, prob=0.96)
    seq: list[np.ndarray] = []
    for f_idx in range(1, 160):
        s_step = f_idx / 2.0
        sit_prog = float(np.clip((s_step - 22.0) / 5.0, 0.0, 1.0))
        kpts = make_pose(
            knee_bend=0.90 * sit_prog,
            waist_bend_deg=18.0 * sit_prog,
            cx=280.0,
        )
        seq.append(kpts)

    res = run_single_person_sequence(stub_tracker, seq, person_id=1)
    assert len(res["events"]) == 0, "Adversarial fast sit-down should be suppressed by Anti-ADL"
    assert PersonStatus.ADL_SUPPRESSED in res["statuses"]


@pytest.mark.parametrize("use_adversarial_stub", [False, True])
def test_edge_bend_down_pick_up_object_no_false_alarm(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    use_adversarial_stub: bool,
) -> None:
    """
    Cúi nhặt đồ nhanh (fast deep waist bend up to 80 deg with arms reaching down,
    brief pause at floor, then standing back upright) must NOT trigger a fall.
    """
    tr = (
        _make_stub_tracker(classifier, system_config, prob=0.95)
        if use_adversarial_stub
        else MultiPersonFallTracker(
            classifier, system_config.pose, system_config.bilstm, system_config.anti_adl
        )
    )

    seq: list[np.ndarray] = []
    for f_idx in range(1, 180):
        s_step = f_idx / 2.0
        if s_step < 22.0:
            bend = 0.0
        elif s_step < 29.0:
            # Fast downward waist bend (~0.47s)
            bend = (s_step - 22.0) / 7.0
        elif s_step < 34.0:
            # Brief 0.33s pause grabbing item on floor
            bend = 1.0
        elif s_step < 44.0:
            # Stand back up
            bend = 1.0 - (s_step - 34.0) / 10.0
        else:
            bend = 0.0

        kpts = make_pose(
            knee_bend=0.15 * bend,
            waist_bend_deg=80.0 * bend,
            arm_reach_down=bend,
            cx=340.0,
        )
        seq.append(kpts)

    res = run_single_person_sequence(tr, seq, person_id=2)
    assert len(res["events"]) == 0, (
        f"False alarm on bend-down pickup (adversarial={use_adversarial_stub}): {res['events']}"
    )
    assert PersonStatus.FALL_CONFIRMED not in res["statuses"]


def test_edge_deep_crouch_squat_no_false_alarm(tracker: MultiPersonFallTracker) -> None:
    """Ngồi xổm nhanh buộc dây giày rồi đứng lên must NOT trigger a fall."""
    seq: list[np.ndarray] = []
    for f_idx in range(1, 170):
        s_step = f_idx / 2.0
        squat = float(np.sin(np.pi * np.clip((s_step - 20.0) / 28.0, 0.0, 1.0)))
        kpts = make_pose(
            knee_bend=1.10 * squat,
            waist_bend_deg=35.0 * squat,
            arm_reach_down=0.6 * squat,
            cx=320.0,
        )
        seq.append(kpts)

    res = run_single_person_sequence(tracker, seq, person_id=3)
    assert len(res["events"]) == 0, f"False alarm on deep squat/crouch: {res['events']}"


@pytest.mark.parametrize("use_adversarial_stub", [False, True])
def test_edge_slow_controlled_lie_down_suppressed(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    use_adversarial_stub: bool,
) -> None:
    """
    Nằm xuống chậm có kiểm soát (~2.5s transition to full 85-deg horizontal posture)
    must be caught by the rapid-kinematics gate (ADL_SUPPRESSED) with 0 confirmed falls.
    """
    tr = (
        _make_stub_tracker(classifier, system_config, prob=0.99)
        if use_adversarial_stub
        else MultiPersonFallTracker(
            classifier, system_config.pose, system_config.bilstm, system_config.anti_adl
        )
    )

    seq: list[np.ndarray] = []
    for f_idx in range(1, 210):
        s_step = f_idx / 2.0
        # Gradual 38-strided-step (~2.53s) controlled transition to horizontal
        slow_prog = float(np.clip((s_step - 15.0) / 38.0, 0.0, 1.0))
        kpts = make_pose(tilt_deg=85.0 * slow_prog, cx=400.0)
        seq.append(kpts)

    res = run_single_person_sequence(tr, seq, person_id=4)
    assert len(res["events"]) == 0, (
        f"False alarm on slow lie-down (adversarial={use_adversarial_stub}): {res['events']}"
    )
    assert PersonStatus.ADL_SUPPRESSED in res["statuses"], (
        "Expected slow lie-down to be explicitly marked ADL_SUPPRESSED"
    )


def test_edge_real_pixel_video_slow_lie_down_suppressed(tmp_path: Path) -> None:
    """Full FallDetectionEngine on real-pixel slow controlled lie-down video must yield 0 falls."""
    slow_mp4 = build_real_pixel_video(tmp_path / "slow_lie_down.mp4", mode="slow_lie_down")
    cfg = SystemConfig(source=str(slow_mp4), device="cpu")
    cfg.display.show_window = False
    cfg.telegram.enabled = False

    res = FallDetectionEngine(cfg).run()
    assert res["falls_confirmed"] == 0, f"False positive on slow_lie_down.mp4: {res}"


def test_edge_heavy_occlusion_ignored_and_no_false_alarm(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
) -> None:
    """
    Frames with mean keypoint confidence < 0.20 (heavy occlusion) must be marked OCCLUDED,
    excluded from the sliding window, and never trigger false alarms.
    """
    stub_tracker = _make_stub_tracker(classifier, system_config, prob=0.98)
    seq: list[np.ndarray] = []
    for f_idx in range(1, 140):
        s_step = f_idx / 2.0
        if 22.0 <= s_step <= 45.0:
            # Sudden horizontal pose with occluded confidence (< 0.20)
            kpts = make_pose(tilt_deg=85.0, conf=0.10, cx=320.0)
        else:
            kpts = make_pose(tilt_deg=0.0, conf=0.92, cx=320.0)
        seq.append(kpts)

    res = run_single_person_sequence(stub_tracker, seq, person_id=5)
    assert len(res["events"]) == 0, f"False alarm during heavy occlusion: {res['events']}"
    assert PersonStatus.OCCLUDED in res["statuses"]


def test_edge_single_frame_yolo_jitter_spike_no_false_alarm(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
) -> None:
    """
    A single-frame pose glitch (e.g. sudden keypoint teleport while standing) must NOT
    trigger a fall due to multi-step sustained kinematics lag and 3-window persistence.
    """
    stub_tracker = _make_stub_tracker(classifier, system_config, prob=0.95)
    seq: list[np.ndarray] = []
    for f_idx in range(1, 130):
        if f_idx == 61:  # single strided frame glitch
            kpts = make_pose(tilt_deg=85.0, cx=320.0)
        else:
            kpts = make_pose(tilt_deg=0.0, cx=320.0)
        seq.append(kpts)

    res = run_single_person_sequence(stub_tracker, seq, person_id=6)
    assert len(res["events"]) == 0, f"Single-frame jitter caused false alarm: {res['events']}"
