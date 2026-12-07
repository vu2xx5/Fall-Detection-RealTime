"""
Comprehensive 13-scenario test suite for Universal Indoor & Hanoi Outdoor Traffic Protection:
  - Branch 2 (PIT_FALL): Vertical free-fall into open sewer/manhole (<8 warmup frames!)
    and bottom-up sink (ankles -> knees -> hips vanish while head drops to initial hip level)
  - Branch 3 (OCCLUDED_FALL): Severe collapse vanishing beneath STATIC parked car or table
  - HeavySceneGuard (YOLOE-11L-Seg / YOLOv11-Seg / RT-DETR pixel masks):
      * MOVING vehicle passing in front of pedestrian -> 0 FP
      * Boarding STATIC parked car upper cabin -> 0 FP
      * Hanoi MOVING motorcycle/scooter rider -> 0 FP, while motorbike crash -> FALL DETECTED
      * Dynamic Hazard Zone ("open manhole") -> accelerated confirmation + marker
  - Safety Guards: Frame border walk-out, ROI safe_exit_zones, 42 deg crouch behind sofa,
                   outdoor clutter filter (tiny <24px, ignore_zones, animals, tree phantoms)
  - Rescue Alerting & UI: PreEventFrameBuffer side-by-side composite, visualizer markers/ROIs,
                          Telegram PIT_FALL caption, and `--scene outdoor` CLI flags.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from anti_adl import MultiPersonFallTracker, PersonRenderInfo, PersonStatus
from config import SystemConfig
from conftest import StubBiLSTMClassifier, bbox_from_kpts, make_pose
from main import parse_args
from model import FallBiLSTMClassifier
from outdoor_guard import (
    HeavySceneGuard,
    PreEventFrameBuffer,
    ROIZoneManager,
    filter_outdoor_clutter_detections,
)
from telegram_alert import TelegramAlertService
from visualizer import render_frame_overlay


FRAME_SHAPE = (480, 640)
DT = 1.0 / 30.0


def _step_empty(
    tracker: MultiPersonFallTracker,
    n_frames: int,
    t_start: float,
    scene_guard: HeavySceneGuard | None = None,
    roi_manager: ROIZoneManager | None = None,
    frame_shape: tuple[int, int] | None = FRAME_SHAPE,
    on_frame=None,
) -> tuple[list, float]:
    """Advance tracker for `n_frames` with zero detected persons and return all emitted events."""
    events = []
    t = t_start
    for i in range(n_frames):
        t += DT
        if on_frame is not None:
            on_frame(i, t)
        _, evts = tracker.process_detections(
            np.empty((0,), dtype=np.int64),
            np.empty((0, 4), dtype=np.float32),
            np.empty((0, 17, 3), dtype=np.float32),
            now_mono=t,
            now_wall=1_700_000_000.0 + t,
            frame_shape=frame_shape,
            scene_guard=scene_guard,
            roi_manager=roi_manager,
        )
        events.extend(evts)
    return events, t


def _step_single(
    tracker: MultiPersonFallTracker,
    pid: int,
    kpts: np.ndarray,
    t: float,
    bbox: np.ndarray | None = None,
    scene_guard: HeavySceneGuard | None = None,
    roi_manager: ROIZoneManager | None = None,
    frame_shape: tuple[int, int] | None = FRAME_SHAPE,
):
    bb = bbox_from_kpts(kpts) if bbox is None else np.asarray(bbox, dtype=np.float32)
    return tracker.process_detections(
        np.array([pid], dtype=np.int64),
        bb[None, :],
        kpts[None, :, :],
        now_mono=t,
        now_wall=1_700_000_000.0 + t,
        frame_shape=frame_shape,
        scene_guard=scene_guard,
        roi_manager=roi_manager,
    )


def _rect_poly(x1: float, y1: float, x2: float, y2: float) -> np.ndarray:
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)


# ==============================================================================
# Case 1 & 2: Branch 2 — PIT_FALL (Vertical Free-Fall & Bottom-Up Sink)
# ==============================================================================

def test_case1_pit_fall_driver_steps_out_vertical_drop_before_warmup(
    classifier: FallBiLSTMClassifier,
) -> None:
    """Driver appears for only 7 frames (~0.23s < 8-step warmup), drops into open sewer & vanishes."""
    cfg = SystemConfig()
    tracker = MultiPersonFallTracker(
        StubBiLSTMClassifier(classifier, prob_fn=0.05),
        cfg.pose,
        cfg.bilstm,
        cfg.anti_adl,
        pit_fall_cfg=cfg.pit_fall,
    )
    t = 10.0
    events = []
    # Only 7 frames total! Starts standing at ankle_y=320 (H=160), plunges +95px downward in 0.2s
    for i in range(7):
        t += DT
        drop_px = (i / 6.0) * 95.0
        kpts = make_pose(tilt_deg=5.0, body_height=160.0, cx=320.0, ankle_y=320.0 + drop_px)
        _, evts = _step_single(tracker, pid=7, kpts=kpts, t=t)
        events.extend(evts)
    assert len(events) == 0  # Still visible during plunge

    # Person completely vanishes into the pit for 1.5 seconds (45 frames)
    vanish_evts, t = _step_empty(tracker, n_frames=45, t_start=t)
    assert len(vanish_evts) == 1
    ev = vanish_evts[0]
    assert ev.event_type == "PIT_FALL"
    assert ev.person_id == 7
    assert ev.vanish_point_xy is not None
    assert abs(ev.vanish_point_xy[0] - 320.0) < 30.0
    assert ev.onset_mono is not None and ev.onset_mono < t
    assert len(tracker.active_vanished_markers) == 1
    assert tracker.active_vanished_markers[0].event_type == "PIT_FALL"


def test_case2_pit_fall_bottom_up_sink_ankles_knees_hips_vanish(
    classifier: FallBiLSTMClassifier,
) -> None:
    """Person sinks bottom-up into sewer: legs disappear first while head drops to initial hip level."""
    cfg = SystemConfig()
    tracker = MultiPersonFallTracker(
        StubBiLSTMClassifier(classifier, prob_fn=0.05),
        cfg.pose,
        cfg.bilstm,
        cfg.anti_adl,
        pit_fall_cfg=cfg.pit_fall,
    )
    t = 20.0
    # 10 frames of bottom-up sink: standing -> ankles gone -> knees+ankles gone -> lower body gone, head dropped
    for i in range(10):
        t += DT
        drop_px = (i / 9.0) * 92.0
        kpts = make_pose(tilt_deg=3.0, body_height=160.0, cx=300.0, ankle_y=340.0 + drop_px)
        if i >= 4:
            kpts[[15, 16], 2] = 0.0  # Ankles sunk below road lip
        if i >= 7:
            kpts[[13, 14, 15, 16], 2] = 0.0  # Knees + ankles gone -> valid_lower_count == 0
        _, _ = _step_single(tracker, pid=11, kpts=kpts, t=t)

    vanish_evts, _ = _step_empty(tracker, n_frames=45, t_start=t)
    assert len(vanish_evts) == 1
    assert vanish_evts[0].event_type == "PIT_FALL"
    assert "bottom-up sink" in vanish_evts[0].reason.lower()


# ==============================================================================
# Case 3 & 4: Branch 3 — OCCLUDED_FALL (Static Parked Car & Static Table Masks)
# ==============================================================================

def _simulate_violent_fall_and_vanish(
    classifier: FallBiLSTMClassifier,
    scene_guard: HeavySceneGuard,
    static_det: dict,
    pid: int = 3,
) -> list:
    cfg = SystemConfig()
    tracker = MultiPersonFallTracker(
        StubBiLSTMClassifier(classifier, prob_fn=0.92),
        cfg.pose,
        cfg.bilstm,
        cfg.anti_adl,
        pit_fall_cfg=cfg.pit_fall,
    )
    t = 30.0
    events = []
    # 20 frames upright standing (complete 8-step warmup)
    for _ in range(20):
        t += DT
        scene_guard.update_obstacles([static_det], t)
        kpts = make_pose(tilt_deg=0.0, body_height=180.0, cx=320.0, ankle_y=410.0)
        _, evts = _step_single(tracker, pid=pid, kpts=kpts, t=t, scene_guard=scene_guard)
        events.extend(evts)
    assert len(events) == 0

    # 10 frames rapid violent fall (tilt 0 -> 82 deg) right next to / into static obstacle,
    # disappearing BEFORE 3 post-impact horizontal steps complete!
    for i in range(10):
        t += DT
        scene_guard.update_obstacles([static_det], t)
        frac = (i + 1) / 10.0
        kpts = make_pose(tilt_deg=82.0 * frac, body_height=180.0, cx=320.0, ankle_y=410.0)
        _, evts = _step_single(tracker, pid=pid, kpts=kpts, t=t, scene_guard=scene_guard)
        events.extend(evts)

    # Disappear beneath obstacle for 1.8s (54 frames) while obstacle remains stationary
    vanish_evts, _ = _step_empty(
        tracker,
        n_frames=54,
        t_start=t,
        scene_guard=scene_guard,
        on_frame=lambda _idx, cur_t: scene_guard.update_obstacles([static_det], cur_t),
    )
    events.extend(vanish_evts)
    return events


def test_case3_occluded_fall_under_static_parked_car_pixel_mask(
    classifier: FallBiLSTMClassifier,
) -> None:
    guard = HeavySceneGuard(load_model=False)
    parked_car = {
        "category": "vehicle",
        "label": "car",
        "bbox_xyxy": np.array([220.0, 240.0, 520.0, 430.0], dtype=np.float32),
        "confidence": 0.91,
        "mask_polygon": _rect_poly(220.0, 240.0, 520.0, 430.0),
    }
    events = _simulate_violent_fall_and_vanish(classifier, guard, parked_car, pid=3)
    assert len(events) >= 1
    assert any(ev.event_type in ("OCCLUDED_FALL", "FALL") for ev in events)
    occ = [ev for ev in events if ev.event_type == "OCCLUDED_FALL"]
    if occ:
        assert "car" in occ[0].reason.lower()


def test_case4_occluded_fall_behind_static_table_indoor(
    classifier: FallBiLSTMClassifier,
) -> None:
    guard = HeavySceneGuard(load_model=False)
    static_table = {
        "category": "static_furniture",
        "label": "table",
        "bbox_xyxy": np.array([230.0, 280.0, 510.0, 430.0], dtype=np.float32),
        "confidence": 0.88,
        "mask_polygon": _rect_poly(230.0, 280.0, 510.0, 430.0),
    }
    events = _simulate_violent_fall_and_vanish(classifier, guard, static_table, pid=4)
    assert len(events) >= 1
    occ = [ev for ev in events if ev.event_type == "OCCLUDED_FALL"]
    assert len(occ) == 1
    assert "table" in occ[0].reason.lower()


# ==============================================================================
# Case 5: Dynamic Hazard Zone (YOLOE Open Manhole) Faster Confirmation
# ==============================================================================

def test_case5_dynamic_hazard_zone_open_manhole_accelerates_confirmation(
    classifier: FallBiLSTMClassifier,
) -> None:
    guard = HeavySceneGuard(load_model=False)
    manhole_det = {
        "category": "hazard",
        "label": "open manhole",
        "bbox_xyxy": np.array([275.0, 315.0, 365.0, 415.0], dtype=np.float32),
        "confidence": 0.78,
        "mask_polygon": _rect_poly(275.0, 315.0, 365.0, 415.0),
    }
    # Seen >= 2 times -> debounced dynamic hazard active
    guard.update_obstacles([manhole_det], 9.0)
    guard.update_obstacles([manhole_det], 9.5)
    assert guard.is_in_dynamic_hazard((320.0, 365.0)) == "open manhole"

    cfg = SystemConfig()
    tracker = MultiPersonFallTracker(
        StubBiLSTMClassifier(classifier, prob_fn=0.05),
        cfg.pose,
        cfg.bilstm,
        cfg.anti_adl,
        pit_fall_cfg=cfg.pit_fall,
    )
    t = 10.0
    for i in range(7):
        t += DT
        drop_px = (i / 6.0) * 75.0
        kpts = make_pose(tilt_deg=4.0, body_height=160.0, cx=320.0, ankle_y=330.0 + drop_px)
        _step_single(tracker, pid=19, kpts=kpts, t=t, scene_guard=guard)

    # Confirm after ONLY 0.90s (27 frames) — strictly faster than normal 1.25s threshold!
    vanish_evts, _ = _step_empty(tracker, n_frames=27, t_start=t, scene_guard=guard)
    assert len(vanish_evts) == 1
    assert vanish_evts[0].event_type == "PIT_FALL"
    assert "open manhole" in vanish_evts[0].reason.lower()


# ==============================================================================
# Case 6, 7, 8: Hanoi Urban Traffic Anti-FP Guards (Moving Bus, Parked Car, Moto)
# ==============================================================================

def test_case6_moving_bus_passing_in_front_of_pedestrian_zero_fp(
    classifier: FallBiLSTMClassifier,
) -> None:
    guard = HeavySceneGuard(load_model=False)
    cfg = SystemConfig()
    tracker = MultiPersonFallTracker(
        StubBiLSTMClassifier(classifier, prob_fn=0.95),
        cfg.pose,
        cfg.bilstm,
        cfg.anti_adl,
        pit_fall_cfg=cfg.pit_fall,
    )
    t = 40.0
    # Establish moving bus sweeping left -> right at +360 px/s
    for k in range(5):
        t += 0.10
        bx = 40.0 + k * 36.0
        guard.update_obstacles(
            [
                {
                    "category": "vehicle",
                    "label": "bus",
                    "bbox_xyxy": np.array([bx, 120.0, bx + 200.0, 440.0], dtype=np.float32),
                    "confidence": 0.94,
                    "mask_polygon": _rect_poly(bx, 120.0, bx + 200.0, 440.0),
                }
            ],
            t,
        )
    assert any(obs.is_moving for obs in guard.obstacles.values())

    # Pedestrian gets downward pose noise right as bus sweeps across x=320 and occludes them
    for i in range(7):
        t += DT
        bx = 220.0 + i * 15.0
        guard.update_obstacles(
            [
                {
                    "category": "vehicle",
                    "label": "bus",
                    "bbox_xyxy": np.array([bx, 120.0, bx + 220.0, 440.0], dtype=np.float32),
                    "confidence": 0.94,
                    "mask_polygon": _rect_poly(bx, 120.0, bx + 220.0, 440.0),
                }
            ],
            t,
        )
        kpts = make_pose(tilt_deg=5.0, body_height=160.0, cx=320.0, ankle_y=320.0 + i * 16.0)
        _step_single(tracker, pid=21, kpts=kpts, t=t, scene_guard=guard)

    vanish_evts, _ = _step_empty(tracker, n_frames=60, t_start=t, scene_guard=guard)
    assert len(vanish_evts) == 0


def test_case7_boarding_static_parked_car_upper_cabin_zero_fp(
    classifier: FallBiLSTMClassifier,
) -> None:
    guard = HeavySceneGuard(load_model=False)
    car_det = {
        "category": "vehicle",
        "label": "car",
        "bbox_xyxy": np.array([240.0, 180.0, 520.0, 420.0], dtype=np.float32),
        "confidence": 0.92,
        "mask_polygon": _rect_poly(240.0, 180.0, 520.0, 420.0),
    }
    guard.update_obstacles([car_det], 50.0)
    guard.update_obstacles([car_det], 50.2)

    cfg = SystemConfig()
    tracker = MultiPersonFallTracker(
        StubBiLSTMClassifier(classifier, prob_fn=0.80),
        cfg.pose,
        cfg.bilstm,
        cfg.anti_adl,
        pit_fall_cfg=cfg.pit_fall,
    )
    t = 50.3
    # Person ducks slightly and steps HORIZONTALLY into upper cabin door (head_y <= 324)
    for i in range(10):
        t += DT
        guard.update_obstacles([car_det], t)
        cx = 230.0 + i * 14.0  # strong horizontal motion into car
        kpts = make_pose(
            tilt_deg=12.0,
            knee_bend=0.35 * (i / 9.0),
            body_height=170.0,
            cx=cx,
            ankle_y=395.0,
        )
        _step_single(tracker, pid=22, kpts=kpts, t=t, scene_guard=guard)

    vanish_evts, _ = _step_empty(
        tracker,
        n_frames=60,
        t_start=t,
        scene_guard=guard,
        on_frame=lambda _i, cur_t: guard.update_obstacles([car_det], cur_t),
    )
    assert len(vanish_evts) == 0


def test_case8_hanoi_two_wheeler_rider_suppressed_but_crash_detected(
    classifier: FallBiLSTMClassifier,
) -> None:
    guard = HeavySceneGuard(load_model=False)
    cfg = SystemConfig()
    tracker = MultiPersonFallTracker(
        StubBiLSTMClassifier(classifier, prob_fn=0.95),
        cfg.pose,
        cfg.bilstm,
        cfg.anti_adl,
        pit_fall_cfg=cfg.pit_fall,
    )
    t = 60.0
    # 1. Establish moving motorcycle cruising horizontally in Hanoi traffic
    for k in range(5):
        t += 0.10
        mx = 100.0 + k * 25.0
        guard.update_obstacles(
            [
                {
                    "category": "two_wheeler",
                    "label": "motorcycle",
                    "bbox_xyxy": np.array([mx, 260.0, mx + 120.0, 420.0], dtype=np.float32),
                    "confidence": 0.90,
                }
            ],
            t,
        )

    # Rider sits upright on moving scooter for 30 frames with high BiLSTM noise -> MUST stay NORMAL ("Rider"), 0 FP!
    rider_events = []
    for i in range(30):
        t += DT
        mx = 225.0 + i * 8.0
        guard.update_obstacles(
            [
                {
                    "category": "two_wheeler",
                    "label": "motorcycle",
                    "bbox_xyxy": np.array([mx, 260.0, mx + 120.0, 420.0], dtype=np.float32),
                    "confidence": 0.90,
                }
            ],
            t,
        )
        kpts = make_pose(tilt_deg=15.0, knee_bend=0.65, body_height=165.0, cx=mx + 60.0, ankle_y=390.0)
        renders, evts = _step_single(tracker, pid=30, kpts=kpts, t=t, scene_guard=guard)
        rider_events.extend(evts)
        assert renders[0].status == PersonStatus.NORMAL
        assert renders[0].detail_note == "Rider"
    assert len(rider_events) == 0

    # 2. Motorbike accident! Rider loses bike and collapses violently onto asphalt -> MUST STILL DETECT FALL!
    crash_events = []
    # First 16 upright pre-crash frames (off/stopping bike) to populate window
    for i in range(16):
        t += DT
        kpts = make_pose(tilt_deg=5.0, body_height=175.0, cx=420.0, ankle_y=410.0)
        _, evts = _step_single(tracker, pid=31, kpts=kpts, t=t, scene_guard=guard)
        crash_events.extend(evts)
    # Rapid violent collapse to 85 deg horizontal on road + lie flat
    for i in range(45):
        t += DT
        frac = min(1.0, (i + 1) / 10.0)
        kpts = make_pose(tilt_deg=85.0 * frac, body_height=175.0, cx=420.0, ankle_y=410.0)
        _, evts = _step_single(tracker, pid=31, kpts=kpts, t=t, scene_guard=guard)
        crash_events.extend(evts)
    assert len(crash_events) == 1
    assert crash_events[0].event_type == "FALL"


# ==============================================================================
# Case 9, 10, 11: Border Walkout, Safe-Exit ROI, Sofa Crouch & Clutter Filter
# ==============================================================================

def test_case9_border_walkout_left_right_bottom_zero_fp(
    classifier: FallBiLSTMClassifier,
) -> None:
    cfg = SystemConfig()
    tracker = MultiPersonFallTracker(
        StubBiLSTMClassifier(classifier, prob_fn=0.10),
        cfg.pose,
        cfg.bilstm,
        cfg.anti_adl,
        pit_fall_cfg=cfg.pit_fall,
    )
    t = 70.0
    # Person walks smoothly off the RIGHT edge of 640x480 frame
    for i in range(12):
        t += DT
        kpts = make_pose(tilt_deg=0.0, body_height=170.0, cx=560.0 + i * 6.0, ankle_y=410.0)
        _step_single(tracker, pid=40, kpts=kpts, t=t)

    # Person walks smoothly off the BOTTOM edge (towards camera)
    for i in range(12):
        t += DT
        kpts = make_pose(tilt_deg=0.0, body_height=170.0, cx=320.0, ankle_y=410.0 + i * 6.0)
        _step_single(tracker, pid=41, kpts=kpts, t=t)

    vanish_evts, _ = _step_empty(tracker, n_frames=60, t_start=t)
    assert len(vanish_evts) == 0


def test_case10_safe_exit_roi_stairwell_zero_fp(
    classifier: FallBiLSTMClassifier, tmp_path: Path
) -> None:
    roi_json = tmp_path / "hanoi_roi.json"
    roi_json.write_text(
        json.dumps(
            {
                "safe_exit_zones": [
                    {"name": "basement_stairs", "polygon": [[0.35, 0.30], [0.65, 0.30], [0.65, 0.95], [0.35, 0.95]]}
                ],
                "hazard_zones": [],
                "ignore_zones": [],
            }
        ),
        encoding="utf-8",
    )
    roi_mgr = ROIZoneManager.from_json_file(roi_json)
    cfg = SystemConfig()
    tracker = MultiPersonFallTracker(
        StubBiLSTMClassifier(classifier, prob_fn=0.10),
        cfg.pose,
        cfg.bilstm,
        cfg.anti_adl,
        pit_fall_cfg=cfg.pit_fall,
    )
    t = 80.0
    # Rapid vertical descent inside basement_stairs ROI -> MUST NOT trigger PIT_FALL!
    for i in range(8):
        t += DT
        kpts = make_pose(tilt_deg=4.0, body_height=160.0, cx=320.0, ankle_y=320.0 + i * 14.0)
        _step_single(tracker, pid=50, kpts=kpts, t=t, roi_manager=roi_mgr)

    vanish_evts, _ = _step_empty(tracker, n_frames=50, t_start=t, roi_manager=roi_mgr)
    assert len(vanish_evts) == 0


def test_case11_sofa_crouch_and_outdoor_clutter_filter_zero_fp(
    classifier: FallBiLSTMClassifier,
) -> None:
    # Part A: Fast 42 deg crouch behind sofa (ankles stay anchored!) then vanish -> 0 FP
    cfg = SystemConfig()
    tracker = MultiPersonFallTracker(
        StubBiLSTMClassifier(classifier, prob_fn=0.90),
        cfg.pose,
        cfg.bilstm,
        cfg.anti_adl,
        pit_fall_cfg=cfg.pit_fall,
    )
    t = 90.0
    for _ in range(18):
        t += DT
        _step_single(tracker, pid=60, kpts=make_pose(tilt_deg=0.0, cx=320.0, ankle_y=420.0), t=t)
    for i in range(8):
        t += DT
        f = (i + 1) / 8.0
        _step_single(
            tracker,
            pid=60,
            kpts=make_pose(tilt_deg=0.0, knee_bend=0.95 * f, waist_bend_deg=42.0 * f, cx=320.0, ankle_y=420.0),
            t=t,
        )
    vanish_evts, _ = _step_empty(tracker, n_frames=55, t_start=t)
    assert len(vanish_evts) == 0

    # Part B: Outdoor clutter filter rejects tiny noise, ignore ROI, dog overlap, and degenerate phantom
    roi_mgr = ROIZoneManager.from_dict(
        {"ignore_zones": [{"name": "distant_road", "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 0.25], [0.0, 0.25]]}]}
    )
    guard = HeavySceneGuard(load_model=False)
    guard.update_obstacles(
        [{"category": "animal", "label": "dog", "bbox_xyxy": np.array([100.0, 300.0, 180.0, 380.0]), "confidence": 0.9}],
        100.0,
    )

    k_valid = make_pose(cx=400.0, ankle_y=420.0)
    k_tiny = make_pose(body_height=18.0, cx=200.0, ankle_y=350.0)
    k_ignored = make_pose(body_height=60.0, cx=320.0, ankle_y=80.0)
    k_dog = make_pose(body_height=80.0, cx=140.0, ankle_y=380.0, conf=0.40)
    k_phantom = np.full((17, 3), [250.0, 250.0, 0.9], dtype=np.float32)  # 0px span tree/sign phantom

    ids = np.array([1, 2, 3, 4, 5], dtype=np.int64)
    bbs = np.stack(
        [
            bbox_from_kpts(k_valid),
            np.array([195.0, 330.0, 210.0, 350.0], dtype=np.float32),  # 20px < 24px
            np.array([300.0, 20.0, 340.0, 80.0], dtype=np.float32),    # inside top ignore_zone
            np.array([102.0, 302.0, 178.0, 378.0], dtype=np.float32),  # overlaps dog
            np.array([230.0, 200.0, 280.0, 300.0], dtype=np.float32),  # degenerate kpt phantom
        ],
        axis=0,
    )
    kbatch = np.stack([k_valid, k_tiny, k_ignored, k_dog, k_phantom], axis=0)

    f_ids, f_bbs, f_kpts = filter_outdoor_clutter_detections(
        ids, bbs, kbatch, frame_shape=FRAME_SHAPE, roi_manager=roi_mgr, scene_guard=guard
    )
    assert list(f_ids) == [1]
    assert f_bbs.shape == (1, 4) and f_kpts.shape == (1, 17, 3)


# ==============================================================================
# Case 12 & 13: Pre-Event Rescue Snapshot, HUD Markers, Telegram & Outdoor CLI
# ==============================================================================

def test_case12_rescue_snapshot_visualizer_and_telegram_pit_fall_alert(tmp_path: Path) -> None:
    # 1. Pre-Event Frame Ring Buffer & Side-by-Side Rescue Composite
    buf = PreEventFrameBuffer(max_seconds=3.5, sample_hz=5.0)
    base_frame = np.full((360, 640, 3), 50, dtype=np.uint8)
    for k in range(10):
        f = base_frame.copy()
        f[:, :, 1] = min(255, 50 + k * 15)
        buf.record(f, now_mono=1.0 + k * 0.25)

    comp = buf.compose_rescue_snapshot(
        current_frame=base_frame,
        vanish_pt_xy=(320.0, 240.0),
        pre_fall_mono=1.5,
        pre_fall_bbox=np.array([280.0, 120.0, 360.0, 280.0], dtype=np.float32),
        person_id=7,
        event_title="SUDDEN DROP / PIT FALL",
    )
    assert comp.shape == (360 + 36, 640 * 2 + 4, 3)
    assert comp.dtype == np.uint8

    # 2. Visualizer with VanishedAlertMarker + ROIZoneManager + HeavySceneGuard obstacles
    from anti_adl import VanishedAlertMarker

    roi_mgr = ROIZoneManager.from_dict(
        {"hazard_zones": [{"name": "sewer_01", "polygon": [[0.4, 0.6], [0.6, 0.6], [0.6, 0.85], [0.4, 0.85]]}]}
    )
    guard = HeavySceneGuard(load_model=False)
    guard.update_obstacles(
        [
            {
                "category": "hazard",
                "label": "open manhole",
                "bbox_xyxy": np.array([270.0, 220.0, 350.0, 290.0]),
                "confidence": 0.85,
                "mask_polygon": _rect_poly(270.0, 220.0, 350.0, 290.0),
            }
        ],
        5.0,
    )
    marker = VanishedAlertMarker(
        person_id=7,
        cx=320.0,
        cy=250.0,
        bbox_xyxy=np.array([280.0, 180.0, 360.0, 300.0], dtype=np.float32),
        timestamp_mono=5.0,
        confidence=0.91,
        event_type="PIT_FALL",
        reason="Sudden vertical free-fall in open manhole",
    )
    out_plain = render_frame_overlay(
        base_frame, [], fps=30.0, threshold=0.45, source_label="street", device_label="cpu", telegram_status="READY"
    )
    out_rich = render_frame_overlay(
        base_frame,
        [],
        fps=30.0,
        threshold=0.45,
        source_label="street",
        device_label="cpu",
        telegram_status="READY",
        vanished_markers=[marker],
        roi_manager=roi_mgr,
        scene_obstacles=list(guard.obstacles.values()),
    )
    assert out_rich.shape == base_frame.shape
    assert not np.array_equal(out_plain, out_rich)

    # 3. Telegram Alert Service PIT_FALL caption & async delivery
    cfg = SystemConfig()
    cfg.telegram.enabled = True
    cfg.telegram.bot_token = "123456:FAKE_TOKEN"
    cfg.telegram.chat_id = "99999"
    cfg.telegram.save_snapshots_dir = str(tmp_path / "snaps")

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"ok": True}

    posted_captions: list[str] = []

    def _fake_post(url, data=None, files=None, timeout=None):
        if isinstance(data, dict) and "caption" in data:
            posted_captions.append(str(data["caption"]))
        return mock_resp

    with patch("telegram_alert.requests.post", side_effect=_fake_post):
        svc = TelegramAlertService(cfg.telegram)
        try:
            ok = svc.trigger_alert(
                person_id=7,
                confidence=0.91,
                annotated_frame=comp,
                source_label="Hanoi_Cam_01",
                torso_angle_rad=0.20,
                aspect_ratio=0.55,
                event_type="PIT_FALL",
                extra_note="Sudden vertical free-fall in open manhole",
            )
            assert ok is True
            deadline = time.monotonic() + 3.0
            while not posted_captions and time.monotonic() < deadline:
                time.sleep(0.02)
        finally:
            svc.close()

    assert len(posted_captions) == 1
    assert "FALL DETECTED" in posted_captions[0]
    assert "PIT FALL" in posted_captions[0]
    assert "open manhole" in posted_captions[0]


def test_case13_outdoor_cli_flags_and_auto_upgrades(tmp_path: Path) -> None:
    roi_path = tmp_path / "roi.json"
    roi_path.write_text("{}", encoding="utf-8")

    # 1. Default `--scene outdoor` auto-upgrades pose model, imgsz=960, det_conf=0.22
    cfg_out = parse_args(["--scene", "outdoor", "--roi-config", str(roi_path)])
    assert cfg_out.outdoor.scene_mode == "outdoor"
    assert cfg_out.outdoor.env_model_weights == "yoloe-11l-seg.pt"
    assert cfg_out.outdoor.enable_env_model is True
    assert cfg_out.outdoor.roi_config_path == str(roi_path)
    assert cfg_out.pit_fall.enabled is True
    assert cfg_out.pose.imgsz == 960
    assert cfg_out.pose.det_conf == pytest.approx(0.22)
    assert "yolo11m-pose.pt" in cfg_out.pose.yolo_weights

    # 2. Explicit CLI overrides must take precedence over outdoor auto-upgrades
    cfg_ovr = parse_args(
        [
            "--scene",
            "outdoor",
            "--yolo-weights",
            "yolo11n-pose.pt",
            "--imgsz",
            "640",
            "--det-conf",
            "0.15",
            "--env-model",
            "rtdetr-l.pt",
            "--no-env-model",
            "--disable-pit-fall",
        ]
    )
    assert cfg_ovr.pose.yolo_weights == "yolo11n-pose.pt"
    assert cfg_ovr.pose.imgsz == 640
    assert cfg_ovr.pose.det_conf == pytest.approx(0.15)
    assert cfg_ovr.outdoor.env_model_weights == "rtdetr-l.pt"
    assert cfg_ovr.outdoor.enable_env_model is False
    assert cfg_ovr.pit_fall.enabled is False
