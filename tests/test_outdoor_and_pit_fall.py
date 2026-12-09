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

from anti_adl import MultiPersonFallTracker, PersonRenderInfo, PersonStatus, PersonTrackState
from config import SystemConfig
from conftest import StubBiLSTMClassifier, bbox_from_kpts, make_pose
from features import extract_frame_sample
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


# ==============================================================================
# Case 14–19: Sub-Branch 3B — High-Speed Occluded Impact Behind Static Vehicle
#             (1 Positive Crash Test + 5 Mandatory Adversarial Anti-FP Tests)
# ==============================================================================

HD_FRAME_SHAPE = (720, 1280)


def _visible_bbox_from_kpts(kpts: np.ndarray, pad: float = 10.0) -> np.ndarray:
    """Compute bbox from visible keypoints (conf >= 0.20) to mimic real YOLO-Pose leg clipping."""
    vis = kpts[:, 2] >= 0.20
    pts = kpts[vis] if np.any(vis) else kpts
    x, y = pts[:, 0], pts[:, 1]
    return np.array(
        [x.min() - pad, y.min() - pad, x.max() + pad, y.max() + pad],
        dtype=np.float32,
    )


def _make_static_parked_car(x1: float = 560.0, y1: float = 280.0, x2: float = 1060.0, y2: float = 560.0) -> dict:
    return {
        "category": "vehicle",
        "label": "car",
        "bbox_xyxy": np.array([x1, y1, x2, y2], dtype=np.float32),
        "confidence": 0.93,
        "mask_polygon": _rect_poly(x1, y1, x2, y2),
    }


def _drive_high_speed_approach(
    tracker: MultiPersonFallTracker,
    guard: HeavySceneGuard,
    obstacle_det: dict,
    *,
    pid: int,
    t_start: float,
    cx_start: float = 405.0,
    dx_per_frame: float = 14.1,
    n_frames: int = 12,
    body_height: float = 150.0,
    ankle_y: float = 530.0,
    tilt_deg: float = 5.0,
    occlude_lower_tail: bool = True,
) -> tuple[list, float]:
    """Drive a constant-speed upright approach (~2.6 H/s at dx=14.1, H=150) into `obstacle_det`."""
    events = []
    t = t_start
    # Seed static obstacle before rider enters so HeavySceneGuard confirms is_moving=False
    guard.update_obstacles([obstacle_det], t - 0.20)
    guard.update_obstacles([obstacle_det], t - 0.10)

    for i in range(n_frames):
        t += DT
        guard.update_obstacles([obstacle_det], t)
        cx = cx_start + i * dx_per_frame
        kpts = make_pose(
            tilt_deg=tilt_deg,
            body_height=body_height,
            cx=cx,
            ankle_y=ankle_y,
        )
        if occlude_lower_tail:
            if i >= n_frames - 4:
                kpts[[15, 16], 2] = 0.0  # ankles occluded behind bumper (valid_lower: 4 -> 2)
            if i >= n_frames - 2:
                kpts[[13, 14, 15, 16], 2] = 0.0  # knees + ankles occluded (valid_lower: 2 -> 0)
        bb = _visible_bbox_from_kpts(kpts)
        _, evts = _step_single(
            tracker,
            pid=pid,
            kpts=kpts,
            bbox=bb,
            t=t,
            scene_guard=guard,
            frame_shape=HD_FRAME_SHAPE,
        )
        events.extend(evts)
    return events, t


def test_case14_high_speed_occluded_impact_behind_static_vehicle_positive(
    classifier: FallBiLSTMClassifier,
) -> None:
    """
    Positive Sub-Branch 3B test:
    Rider approaches a STATIC parked vehicle at ~2.6 H/s with no deceleration, lower limbs
    progressively get occluded (valid_lower_count 4 -> 0), vanishes behind the parked car,
    and stays vanished past max(1.4s, transit * 1.4) -> asserts 1 OCCLUDED_FALL + VanishedAlertMarker.
    """
    guard = HeavySceneGuard(load_model=False)
    # 560px-wide car at ~423 px/s -> transit ≈ 1.32s -> transit * 1.4 ≈ 1.85s (> 1.40s floor)
    parked_car = _make_static_parked_car(x1=550.0, y1=280.0, x2=1110.0, y2=560.0)

    cfg = SystemConfig()
    tracker = MultiPersonFallTracker(
        StubBiLSTMClassifier(classifier, prob_fn=0.10),
        cfg.pose,
        cfg.bilstm,
        cfg.anti_adl,
        pit_fall_cfg=cfg.pit_fall,
    )
    events, t = _drive_high_speed_approach(
        tracker,
        guard,
        parked_car,
        pid=101,
        t_start=100.0,
        cx_start=405.0,
        dx_per_frame=14.1,  # 423 px/s / ~162.5px ref_h ≈ 2.60 H/s
        n_frames=12,
        body_height=150.0,
        ankle_y=530.0,
        occlude_lower_tail=True,
    )
    assert len(events) == 0
    assert all(not obs.is_moving for obs in guard.obstacles.values())

    # Vanished for 1.45s (44 frames): past 1.40s floor, but STILL < transit * 1.4 (~1.85s) -> must wait!
    early_evts, t = _step_empty(
        tracker,
        n_frames=44,
        t_start=t,
        scene_guard=guard,
        frame_shape=HD_FRAME_SHAPE,
        on_frame=lambda _i, cur_t: guard.update_obstacles([parked_car], cur_t),
    )
    assert len(early_evts) == 0, (
        f"Should wait past transit*1.4 (~1.85s) before confirming, got {early_evts}"
    )

    # Stay vanished past max(1.4s, transit * 1.4) -> 22 more frames (~2.20s total) -> MUST fire!
    late_evts, _ = _step_empty(
        tracker,
        n_frames=22,
        t_start=t,
        scene_guard=guard,
        frame_shape=HD_FRAME_SHAPE,
        on_frame=lambda _i, cur_t: guard.update_obstacles([parked_car], cur_t),
    )
    assert len(late_evts) == 1
    ev = late_evts[0]
    assert ev.event_type == "OCCLUDED_FALL"
    assert ev.person_id == 101
    assert ev.vanish_point_xy is not None
    assert "parked car" in ev.reason.lower()
    assert ev.confidence >= 0.78

    assert len(tracker.active_vanished_markers) == 1
    marker = tracker.active_vanished_markers[0]
    assert marker.event_type == "OCCLUDED_FALL"
    assert marker.person_id == 101


def test_case15_anti_fp_fast_rider_passing_behind_parked_car_reemerges_zero_fp(
    classifier: FallBiLSTMClassifier,
) -> None:
    """
    Mandatory Anti-FP #1:
    Fast scooter/person rides PAST behind a static parked car at 2.6 H/s, gets occluded,
    and re-emerges upright on the far side after 0.7s (under a new ByteTrack ID) -> 0 alerts!
    """
    guard = HeavySceneGuard(load_model=False)
    parked_car = _make_static_parked_car(x1=550.0, y1=280.0, x2=890.0, y2=560.0)

    cfg = SystemConfig()
    tracker = MultiPersonFallTracker(
        StubBiLSTMClassifier(classifier, prob_fn=0.10),
        cfg.pose,
        cfg.bilstm,
        cfg.anti_adl,
        pit_fall_cfg=cfg.pit_fall,
    )
    events, t = _drive_high_speed_approach(
        tracker,
        guard,
        parked_car,
        pid=201,
        t_start=110.0,
        cx_start=405.0,
        dx_per_frame=14.1,  # 2.6 H/s
        n_frames=12,
        body_height=150.0,
        ankle_y=530.0,
        occlude_lower_tail=True,
    )

    # Hidden behind parked car for 0.70s (21 frames)
    ev_hide, t = _step_empty(
        tracker,
        n_frames=21,
        t_start=t,
        scene_guard=guard,
        frame_shape=HD_FRAME_SHAPE,
        on_frame=lambda _i, cur_t: guard.update_obstacles([parked_car], cur_t),
    )
    events.extend(ev_hide)

    # Re-emerges upright on the far side (cx=920 -> 1088, new ID=202) and rides away!
    for i in range(12):
        t += DT
        guard.update_obstacles([parked_car], t)
        kpts_far = make_pose(
            tilt_deg=8.0,
            knee_bend=0.30,
            body_height=150.0,
            cx=920.0 + i * 14.0,
            ankle_y=530.0,
        )
        _, ev_re = _step_single(
            tracker,
            pid=202,
            kpts=kpts_far,
            t=t,
            scene_guard=guard,
            frame_shape=HD_FRAME_SHAPE,
        )
        events.extend(ev_re)

    # Even after far-side rider leaves frame and original track is vanished > 3.0s -> STILL 0 alerts!
    ev_after, _ = _step_empty(
        tracker,
        n_frames=90,
        t_start=t,
        scene_guard=guard,
        frame_shape=HD_FRAME_SHAPE,
        on_frame=lambda _i, cur_t: guard.update_obstacles([parked_car], cur_t),
    )
    events.extend(ev_after)
    assert len(events) == 0, f"Expected 0 alerts on far-side pass-behind re-emergence, got {events}"
    assert len(tracker.active_vanished_markers) == 0


def test_case16_anti_fp_slow_walking_driver_boarding_parked_car_zero_fp(
    classifier: FallBiLSTMClassifier,
) -> None:
    """
    Mandatory Anti-FP #2:
    Slow walking driver (0.6 H/s) walks into upper cabin of static parked car (legs occluded
    by door) and vanishes for 3.0s -> 0 alerts!
    """
    guard = HeavySceneGuard(load_model=False)
    parked_car = _make_static_parked_car(x1=550.0, y1=280.0, x2=950.0, y2=560.0)

    cfg = SystemConfig()
    tracker = MultiPersonFallTracker(
        StubBiLSTMClassifier(classifier, prob_fn=0.80),
        cfg.pose,
        cfg.bilstm,
        cfg.anti_adl,
        pit_fall_cfg=cfg.pit_fall,
    )
    # 0.6 H/s at H=150 (bbox h ≈ 162.5px) -> ~97.5 px/s -> 3.25 px/frame
    events, t = _drive_high_speed_approach(
        tracker,
        guard,
        parked_car,
        pid=203,
        t_start=120.0,
        cx_start=515.0,
        dx_per_frame=3.25,
        n_frames=18,
        body_height=150.0,
        ankle_y=520.0,  # head_y ≈ 377 <= vy1 + 0.60 * vh (448) -> upper cabin!
        tilt_deg=10.0,
        occlude_lower_tail=True,
    )

    ev_vanish, _ = _step_empty(
        tracker,
        n_frames=90,  # 3.0s
        t_start=t,
        scene_guard=guard,
        frame_shape=HD_FRAME_SHAPE,
        on_frame=lambda _i, cur_t: guard.update_obstacles([parked_car], cur_t),
    )
    events.extend(ev_vanish)
    assert len(events) == 0, f"Expected 0 alerts for slow boarding driver (0.6 H/s), got {events}"


def test_case17_anti_fp_controlled_braking_and_parking_behind_car_zero_fp(
    classifier: FallBiLSTMClassifier,
) -> None:
    """
    Mandatory Anti-FP #3:
    Scooter approaches at 2.4 H/s then brakes/decelerates smoothly down to 0.3 H/s before
    vanishing behind the parked car (average approach_speed remains >= 1.4 H/s so this
    specifically validates the tail-speed braking ratio gate) -> 0 alerts!
    """
    guard = HeavySceneGuard(load_model=False)
    parked_car = _make_static_parked_car(x1=550.0, y1=280.0, x2=950.0, y2=560.0)
    guard.update_obstacles([parked_car], 129.8)
    guard.update_obstacles([parked_car], 129.9)

    cfg = SystemConfig()
    tracker = MultiPersonFallTracker(
        StubBiLSTMClassifier(classifier, prob_fn=0.10),
        cfg.pose,
        cfg.bilstm,
        cfg.anti_adl,
        pit_fall_cfg=cfg.pit_fall,
    )
    t = 130.0
    events = []
    # Step sizes in px/frame: 2.4 H/s (~13 px/f) -> decelerates smoothly to 0.3 H/s (~1.6 px/f)
    step_dxs = [13.2, 13.2, 13.2, 13.2, 13.2, 13.0, 9.0, 5.0, 2.5, 1.6, 1.6, 1.6]
    cx = 460.0
    for i, dx in enumerate(step_dxs):
        t += DT
        guard.update_obstacles([parked_car], t)
        cx += dx
        kpts = make_pose(tilt_deg=6.0, body_height=150.0, cx=cx, ankle_y=530.0)
        if i >= len(step_dxs) - 4:
            kpts[[15, 16], 2] = 0.0
        if i >= len(step_dxs) - 2:
            kpts[[13, 14, 15, 16], 2] = 0.0
        bb = _visible_bbox_from_kpts(kpts)
        _, evts = _step_single(
            tracker,
            pid=204,
            kpts=kpts,
            bbox=bb,
            t=t,
            scene_guard=guard,
            frame_shape=HD_FRAME_SHAPE,
        )
        events.extend(evts)

    ev_vanish, _ = _step_empty(
        tracker,
        n_frames=90,  # 3.0s
        t_start=t,
        scene_guard=guard,
        frame_shape=HD_FRAME_SHAPE,
        on_frame=lambda _i, cur_t: guard.update_obstacles([parked_car], cur_t),
    )
    events.extend(ev_vanish)
    assert len(events) == 0, f"Expected 0 alerts on controlled braking/parking, got {events}"


def test_case18_anti_fp_moving_vehicle_occlusion_of_fast_rider_zero_fp(
    classifier: FallBiLSTMClassifier,
) -> None:
    """
    Mandatory Anti-FP #4:
    A MOVING bus/car passes in front of a fast-moving rider (2.6 H/s) who gets occluded
    and vanishes for 3.0s -> 0 alerts!
    """
    guard = HeavySceneGuard(load_model=False)
    cfg = SystemConfig()
    tracker = MultiPersonFallTracker(
        StubBiLSTMClassifier(classifier, prob_fn=0.10),
        cfg.pose,
        cfg.bilstm,
        cfg.anti_adl,
        pit_fall_cfg=cfg.pit_fall,
    )
    t = 140.0
    # Establish MOVING bus sweeping right -> left across x=550 at -480 px/s
    for k in range(5):
        t += 0.08
        bx = 820.0 - k * 38.4
        guard.update_obstacles(
            [
                {
                    "category": "vehicle",
                    "label": "bus",
                    "bbox_xyxy": np.array([bx, 220.0, bx + 340.0, 560.0], dtype=np.float32),
                    "confidence": 0.94,
                    "mask_polygon": _rect_poly(bx, 220.0, bx + 340.0, 560.0),
                }
            ],
            t,
        )
    assert any(obs.is_moving for obs in guard.obstacles.values())

    events = []
    bx_base = 630.0
    for i in range(12):
        t += DT
        bx = bx_base - i * 16.0
        guard.update_obstacles(
            [
                {
                    "category": "vehicle",
                    "label": "bus",
                    "bbox_xyxy": np.array([bx, 220.0, bx + 340.0, 560.0], dtype=np.float32),
                    "confidence": 0.94,
                    "mask_polygon": _rect_poly(bx, 220.0, bx + 340.0, 560.0),
                }
            ],
            t,
        )
        cx = 405.0 + i * 14.1  # 2.6 H/s toward moving bus
        kpts = make_pose(tilt_deg=5.0, body_height=150.0, cx=cx, ankle_y=530.0)
        if i >= 8:
            kpts[[15, 16], 2] = 0.0
        if i >= 10:
            kpts[[13, 14, 15, 16], 2] = 0.0
        bb = _visible_bbox_from_kpts(kpts)
        _, evts = _step_single(
            tracker,
            pid=205,
            kpts=kpts,
            bbox=bb,
            t=t,
            scene_guard=guard,
            frame_shape=HD_FRAME_SHAPE,
        )
        events.extend(evts)

    def _keep_bus_moving(idx: int, cur_t: float) -> None:
        bx_m = bx_base - (12 + idx) * 16.0
        if bx_m + 340.0 > 0.0:
            guard.update_obstacles(
                [
                    {
                        "category": "vehicle",
                        "label": "bus",
                        "bbox_xyxy": np.array([bx_m, 220.0, bx_m + 340.0, 560.0], dtype=np.float32),
                        "confidence": 0.94,
                        "mask_polygon": _rect_poly(bx_m, 220.0, bx_m + 340.0, 560.0),
                    }
                ],
                cur_t,
            )

    ev_vanish, _ = _step_empty(
        tracker,
        n_frames=90,  # 3.0s
        t_start=t,
        scene_guard=guard,
        frame_shape=HD_FRAME_SHAPE,
        on_frame=_keep_bus_moving,
    )
    events.extend(ev_vanish)
    assert len(events) == 0, f"Expected 0 alerts on moving vehicle occlusion, got {events}"


def test_case19_anti_fp_indoor_fast_run_behind_static_furniture_zero_fp(
    classifier: FallBiLSTMClassifier,
) -> None:
    """
    Mandatory Anti-FP #5:
    Fast person runs at 2.6 H/s upright (without collapsing) behind an indoor `static_furniture`
    sofa/table, loses lower limbs behind the sofa, and vanishes for 3.0s -> 0 alerts!
    """
    guard = HeavySceneGuard(load_model=False)
    indoor_sofa = {
        "category": "static_furniture",
        "label": "sofa",
        "bbox_xyxy": np.array([550.0, 320.0, 950.0, 560.0], dtype=np.float32),
        "confidence": 0.91,
        "mask_polygon": _rect_poly(550.0, 320.0, 950.0, 560.0),
    }

    cfg = SystemConfig()
    tracker = MultiPersonFallTracker(
        StubBiLSTMClassifier(classifier, prob_fn=0.92),
        cfg.pose,
        cfg.bilstm,
        cfg.anti_adl,
        pit_fall_cfg=cfg.pit_fall,
    )
    events, t = _drive_high_speed_approach(
        tracker,
        guard,
        indoor_sofa,
        pid=206,
        t_start=150.0,
        cx_start=405.0,
        dx_per_frame=14.1,  # 2.6 H/s
        n_frames=12,
        body_height=150.0,
        ankle_y=530.0,
        tilt_deg=5.0,  # upright, NOT collapsing
        occlude_lower_tail=True,
    )

    ev_vanish, _ = _step_empty(
        tracker,
        n_frames=90,  # 3.0s
        t_start=t,
        scene_guard=guard,
        frame_shape=HD_FRAME_SHAPE,
        on_frame=lambda _i, cur_t: guard.update_obstacles([indoor_sofa], cur_t),
    )
    events.extend(ev_vanish)
    assert len(events) == 0, f"Expected 0 alerts for fast upright run behind indoor sofa, got {events}"


# ==============================================================================
# Case 20–27: Branch 4A — Multi-Angle High-Energy Crash-to-Ground Collapse
#             (2 Positive Crash Tests + Rider History + 6 Mandatory Anti-FP Tests)
# ==============================================================================


def _make_scooter_det(mx: float, my1: float = 410.0, mw: float = 160.0, mh: float = 140.0) -> dict:
    return {
        "category": "two_wheeler",
        "label": "motorcycle",
        "bbox_xyxy": np.array([mx, my1, mx + mw, my1 + mh], dtype=np.float32),
        "confidence": 0.91,
    }


def _make_ground_collapse_pose(
    *,
    cx: float,
    ankle_y: float = 535.0,
    body_height: float = 180.0,
    torso_deg: float = 65.0,
    leg_deg: float = 72.0,
    axial_scale_y: float = 0.95,
) -> np.ndarray:
    """
    Build a realistic ground-collapsed crash pose (~0.40H height, ~65 deg torso, ~72 deg legs,
    aspect ~1.9-2.2, head clearly dropped to asphalt level).
    """
    return make_pose(
        tilt_deg=leg_deg,
        waist_bend_deg=torso_deg - leg_deg,
        knee_bend=0.18,
        body_height=body_height,
        axial_scale_y=axial_scale_y,
        cx=cx,
        ankle_y=ankle_y,
    )


def _drive_moving_scooter_rider(
    tracker: MultiPersonFallTracker,
    guard: HeavySceneGuard,
    *,
    pid: int,
    t_start: float,
    cx_start: float = 220.0,
    dx_per_frame: float = 18.0,  # ~540 px/s -> ~3.0 H/s at H=180
    n_frames: int = 18,
    body_height: float = 180.0,
    ankle_y: float = 535.0,
    tilt_deg: float = 14.0,
    knee_bend: float = 0.55,
) -> tuple[list, list, float, float]:
    """Seed a moving two-wheeler in HeavySceneGuard and ride upright across the road."""
    t = t_start
    # Seed moving two-wheeler history so guard.is_moving == True from frame 0
    for k in range(4):
        t += 0.08
        mx_seed = (cx_start - 180.0) + k * 42.0
        guard.update_obstacles([_make_scooter_det(mx_seed)], t)
    assert any(obs.category == "two_wheeler" and obs.is_moving for obs in guard.obstacles.values())

    events = []
    renders_all = []
    cx = cx_start
    for i in range(n_frames):
        t += DT
        cx = cx_start + i * dx_per_frame
        guard.update_obstacles([_make_scooter_det(cx - 80.0)], t)
        kpts = make_pose(
            tilt_deg=tilt_deg,
            knee_bend=knee_bend,
            body_height=body_height,
            cx=cx,
            ankle_y=ankle_y,
        )
        renders, evts = _step_single(
            tracker,
            pid=pid,
            kpts=kpts,
            t=t,
            scene_guard=guard,
            frame_shape=HD_FRAME_SHAPE,
        )
        renders_all.append(renders[0])
        events.extend(evts)
    return renders_all, events, t, cx


def test_case20_branch4a_scooter_crash_dropout_and_sustained_ground_collapse_positive(
    classifier: FallBiLSTMClassifier,
) -> None:
    """
    Positive Branch 4A test (direct-view scooter crash like test2.mp4):
      1. Rider cruises at ~3.0 H/s with HeavySceneGuard reporting moving `two_wheeler`.
         Verify Rider guard keeps NORMAL ("Rider") while PRESERVING `track.samples`,
         `ref_standing_h_px`, and high-speed approach kinematics intact!
      2. Verify `is_active_two_wheeler_rider()` releases immediately on torso >= 0.72 rad
         or height_ratio <= 0.72.
      3. Abrupt crash arrest + 0.35s YOLO blur dropout + ground collapse (`h~0.40H`,
         `torso~65 deg`, `leg~72 deg`, `asp~1.95`) sustained >= 0.75s (even with low
         BiLSTM prob=0.01 mimicking v4 domain gap!) -> asserts EXACT 1 `FALL` confirmed!
    """
    guard = HeavySceneGuard(load_model=False)
    cfg = SystemConfig()
    tracker = MultiPersonFallTracker(
        StubBiLSTMClassifier(classifier, prob_fn=0.01),  # Forces Branch 4A (BiLSTM misses!)
        cfg.pose,
        cfg.bilstm,
        cfg.anti_adl,
        pit_fall_cfg=cfg.pit_fall,
    )

    renders, ride_evts, t, end_cx = _drive_moving_scooter_rider(
        tracker,
        guard,
        pid=301,
        t_start=200.0,
        cx_start=220.0,
        dx_per_frame=18.0,
        n_frames=18,
        tilt_deg=10.0,
        knee_bend=0.30,
    )
    assert len(ride_evts) == 0
    assert all(r.status == PersonStatus.NORMAL and r.detail_note == "Rider" for r in renders)

    # Non-destructive Rider guard check: track history & reference height MUST be preserved!
    track = tracker.tracks[301]
    assert len(track.samples) >= 5, f"Rider guard wiped track.samples ({len(track.samples)})"
    assert track.ref_standing_h_px is not None and track.ref_standing_h_px >= 100.0
    assert track.pre_crash_ref_h_px is not None and track.pre_crash_ref_h_px >= 100.0
    assert track.peak_approach_speed_h_s >= 1.40

    # HeavySceneGuard.is_active_two_wheeler_rider immediate release gates
    rider_bb = track.last_bbox_xyxy
    assert rider_bb is not None
    assert guard.is_active_two_wheeler_rider(rider_bb, torso_angle_rad=0.25, is_horizontal=False, height_ratio=1.0) is True
    assert guard.is_active_two_wheeler_rider(rider_bb, torso_angle_rad=0.72, is_horizontal=False, height_ratio=1.0) is False
    assert guard.is_active_two_wheeler_rider(rider_bb, torso_angle_rad=0.20, is_horizontal=False, height_ratio=0.72) is False
    assert guard.is_active_two_wheeler_rider(rider_bb, torso_angle_rad=0.20, is_horizontal=True, height_ratio=1.0) is False

    # Abrupt crash arrest + slight rebound before motion-blur dropout
    crash_events = []
    for k in range(3):
        t += DT
        # Stopped/tipped bike -> not moving
        guard.update_obstacles([_make_scooter_det(end_cx - 75.0)], t)
        kpts_imp = make_pose(
            tilt_deg=44.0 + k * 8.0,
            knee_bend=0.35,
            body_height=180.0,
            cx=end_cx - k * 4.0,  # slight rebound
            ankle_y=535.0,
        )
        _, evts = _step_single(
            tracker, pid=301, kpts=kpts_imp, t=t, scene_guard=guard, frame_shape=HD_FRAME_SHAPE
        )
        crash_events.extend(evts)

    # 0.35s YOLO motion-blur dropout (11 frames)
    drop_evts, t = _step_empty(
        tracker,
        n_frames=11,
        t_start=t,
        scene_guard=guard,
        frame_shape=HD_FRAME_SHAPE,
    )
    crash_events.extend(drop_evts)
    assert len(crash_events) == 0

    # Victim reappears collapsed on asphalt (h~0.40H, torso~65 deg, leg~72 deg, asp~1.95)
    # and stays collapsed >= 0.75s (30 frames = 1.0s) under a switched ByteTrack ID (302)!
    saw_verifying = False
    for i in range(30):
        t += DT
        kpts_down = _make_ground_collapse_pose(
            cx=end_cx - 8.0,
            ankle_y=535.0,
            body_height=180.0,
            torso_deg=65.0,
            leg_deg=72.0,
            axial_scale_y=0.95,
        )
        r_down, evts = _step_single(
            tracker,
            pid=302,  # switched ID after blur dropout -> relinked!
            kpts=kpts_down,
            t=t,
            scene_guard=guard,
            frame_shape=HD_FRAME_SHAPE,
        )
        if r_down and r_down[0].status == PersonStatus.VERIFYING:
            saw_verifying = True
        crash_events.extend(evts)

    assert saw_verifying is True
    assert len(crash_events) == 1, f"Expected exact 1 FALL from Branch 4A, got {crash_events}"
    ev = crash_events[0]
    assert ev.event_type == "FALL"
    assert ev.person_id == 301  # canonical ID preserved across relink!
    assert ev.confidence >= 0.78
    assert "crash collapse" in ev.reason.lower()


def test_case21_branch4a_scooter_crash_then_vanish_on_spot_positive(
    classifier: FallBiLSTMClassifier,
) -> None:
    """
    Positive Branch 4A (vanished on-spot):
    High-speed scooter crash -> brief ground collapse (latches `crash_collapse_onset_mono`)
    -> victim vanishes on-spot under fallen scooter for >= 1.0s with no upright reappearance
    -> asserts EXACT 1 `FALL` confirmed + `VanishedAlertMarker`!
    """
    guard = HeavySceneGuard(load_model=False)
    cfg = SystemConfig()
    tracker = MultiPersonFallTracker(
        StubBiLSTMClassifier(classifier, prob_fn=0.01),
        cfg.pose,
        cfg.bilstm,
        cfg.anti_adl,
        pit_fall_cfg=cfg.pit_fall,
    )

    _, ride_evts, t, end_cx = _drive_moving_scooter_rider(
        tracker,
        guard,
        pid=310,
        t_start=230.0,
        cx_start=200.0,
        dx_per_frame=18.0,
        n_frames=18,
    )
    assert len(ride_evts) == 0

    # Brief 0.20s (6 frames) ground collapse right after impact (latches onset < 0.75s sustain)
    events = []
    for _ in range(6):
        t += DT
        kpts_down = _make_ground_collapse_pose(
            cx=end_cx,
            ankle_y=535.0,
            body_height=180.0,
            torso_deg=65.0,
            leg_deg=72.0,
        )
        _, evts = _step_single(
            tracker, pid=310, kpts=kpts_down, t=t, scene_guard=guard, frame_shape=HD_FRAME_SHAPE
        )
        events.extend(evts)
    assert len(events) == 0
    assert tracker.tracks[310].crash_collapse_onset_mono is not None

    # Victim vanishes on-spot under fallen bike for 1.3s (39 frames >= 1.0s confirm)
    vanish_evts, _ = _step_empty(
        tracker,
        n_frames=39,
        t_start=t,
        scene_guard=guard,
        frame_shape=HD_FRAME_SHAPE,
    )
    events.extend(vanish_evts)
    assert len(events) == 1, f"Expected exact 1 vanished Branch 4A FALL, got {events}"
    assert events[0].event_type == "FALL"
    assert events[0].person_id == 310
    assert "vanished on-spot" in events[0].reason.lower()
    assert len(tracker.active_vanished_markers) == 1
    assert tracker.active_vanished_markers[0].event_type == "FALL"


def test_case22_anti_fp_park_scooter_pause_then_crouch_behind_wheel_occluded_legs_zero_fp(
    classifier: FallBiLSTMClassifier,
) -> None:
    """
    Mandatory Real-World Anti-FP #1:
    Part A: Rider rides scooter fast, parks cleanly, pauses upright for 0.6s (>= 0.45s
            Calm Upright Reset Lock!), then crouches behind front wheel (wheel occludes
            legs -> `leg_ok=False`!) to inspect a flat tire -> 0 alerts!
    Part B: Even WITHOUT a 0.6s pause, rapid stop + bottom-up wheel occlusion clipping
            bbox bottom upward (legs occluded, head stays relatively high) -> 0 alerts!
    """
    guard = HeavySceneGuard(load_model=False)
    cfg = SystemConfig()
    tracker = MultiPersonFallTracker(
        StubBiLSTMClassifier(classifier, prob_fn=0.05),
        cfg.pose,
        cfg.bilstm,
        cfg.anti_adl,
        pit_fall_cfg=cfg.pit_fall,
    )

    # Part A: Fast ride -> park & pause upright 0.60s (18 frames) -> crouch behind wheel (leg_ok=False)
    _, ev_ride, t, end_cx = _drive_moving_scooter_rider(
        tracker,
        guard,
        pid=320,
        t_start=260.0,
        cx_start=200.0,
        dx_per_frame=17.0,
        n_frames=16,
    )
    events = list(ev_ride)

    # Park & pause upright stationary for 0.60s (18 frames)
    for _ in range(18):
        t += DT
        kpts_stand = make_pose(tilt_deg=4.0, body_height=180.0, cx=end_cx, ankle_y=535.0)
        _, evts = _step_single(
            tracker, pid=320, kpts=kpts_stand, t=t, scene_guard=guard, frame_shape=HD_FRAME_SHAPE
        )
        events.extend(evts)
    # Calm upright lock MUST have wiped high-speed approach memory!
    assert tracker.tracks[320].peak_approach_speed_h_s == 0.0

    # Crouch deeply behind front wheel to check flat tire (front wheel occludes legs -> leg_ok=False!)
    for _ in range(45):
        t += DT
        kpts_crouch = _make_ground_collapse_pose(
            cx=end_cx, ankle_y=535.0, body_height=180.0, torso_deg=65.0, leg_deg=72.0
        )
        kpts_crouch[[13, 14, 15, 16], 2] = 0.0  # wheel occludes knees + ankles -> leg_ok=False
        bb = _visible_bbox_from_kpts(kpts_crouch)
        _, evts = _step_single(
            tracker, pid=320, kpts=kpts_crouch, bbox=bb, t=t, scene_guard=guard, frame_shape=HD_FRAME_SHAPE
        )
        events.extend(evts)
    assert len(events) == 0, f"Part A (park + 0.6s pause + wheel crouch) triggered FP: {events}"

    # Part B: No calm pause — rider dismounts & leans behind high hood/wheel where lower body
    # is clipped off (bot_y clipped upward by > 0.25H, head stays high) -> Gate 5 blocks!
    _, ev_ride2, t, end_cx2 = _drive_moving_scooter_rider(
        tracker,
        guard,
        pid=321,
        t_start=t + 2.0,
        cx_start=200.0,
        dx_per_frame=17.0,
        n_frames=16,
    )
    events.extend(ev_ride2)
    for _ in range(45):
        t += DT
        # Bending over handlebars/wheel: upper body tilted ~55 deg, legs occluded behind wheel
        kpts_lean = make_pose(
            tilt_deg=0.0, waist_bend_deg=55.0, knee_bend=0.25, body_height=180.0, cx=end_cx2, ankle_y=535.0
        )
        kpts_lean[[13, 14, 15, 16], 2] = 0.0  # legs hidden behind wheel/front fairing
        bb_clip = _visible_bbox_from_kpts(kpts_lean)
        _, evts = _step_single(
            tracker, pid=321, kpts=kpts_lean, bbox=bb_clip, t=t, scene_guard=guard, frame_shape=HD_FRAME_SHAPE
        )
        events.extend(evts)
    assert len(events) == 0, f"Part B (wheel-occluded lean without pause) triggered FP: {events}"


def test_case23_anti_fp_bystander_jogs_to_help_and_bends_down_zero_fp(
    classifier: FallBiLSTMClassifier,
) -> None:
    """
    Mandatory Real-World Anti-FP #2 (models real bystanders in test2.mp4 f=636..955):
    Bystander jogs over at 1.8 H/s to help a fallen person and bends down over them
    (torso=60 deg, legs standing or kneeling) for 1.5s -> 0 alerts!
    """
    cfg = SystemConfig()
    tracker = MultiPersonFallTracker(
        StubBiLSTMClassifier(classifier, prob_fn=0.90),  # even with hostile BiLSTM!
        cfg.pose,
        cfg.bilstm,
        cfg.anti_adl,
        pit_fall_cfg=cfg.pit_fall,
    )
    t = 300.0
    events = []
    body_h = 180.0
    # 1.8 H/s at H=180 -> 324 px/s -> 10.8 px/frame for 18 frames (0.60s)
    cx = 220.0
    for i in range(18):
        t += DT
        cx = 220.0 + i * 10.8
        kpts = make_pose(tilt_deg=8.0, knee_bend=0.15, body_height=body_h, cx=cx, ankle_y=540.0)
        _, evts = _step_single(tracker, pid=330, kpts=kpts, t=t, frame_shape=HD_FRAME_SHAPE)
        events.extend(evts)

    # Stops beside victim and bends torso to 60 deg over them (standing legs -> then kneeling)
    for i in range(45):
        t += DT
        kb = 0.20 if i < 22 else 0.70  # standing bend then deep kneeling bend
        kpts_help = make_pose(
            tilt_deg=0.0,
            waist_bend_deg=60.0,
            knee_bend=kb,
            arm_reach_down=0.85,
            body_height=body_h,
            cx=cx,
            ankle_y=540.0,
        )
        _, evts = _step_single(tracker, pid=330, kpts=kpts_help, t=t, frame_shape=HD_FRAME_SHAPE)
        events.extend(evts)
    assert len(events) == 0, f"Bystander jogging & bending to help triggered FP: {events}"


def test_case24_anti_fp_fast_scooter_cruising_with_lean_jitter_zero_fp(
    classifier: FallBiLSTMClassifier,
) -> None:
    """
    Mandatory Real-World Anti-FP #3:
    Fast scooter cruising normally across screen (~2.8 H/s) with 25-35 deg lean/jitter
    for 2.5s -> 0 alerts!
    """
    guard = HeavySceneGuard(load_model=False)
    cfg = SystemConfig()
    tracker = MultiPersonFallTracker(
        StubBiLSTMClassifier(classifier, prob_fn=0.92),
        cfg.pose,
        cfg.bilstm,
        cfg.anti_adl,
        pit_fall_cfg=cfg.pit_fall,
    )
    t = 340.0
    for k in range(4):
        t += 0.08
        guard.update_obstacles([_make_scooter_det(60.0 + k * 40.0)], t)

    events = []
    for i in range(75):
        t += DT
        cx = 220.0 + i * 16.5  # ~2.8 H/s cruising across screen
        guard.update_obstacles([_make_scooter_det(cx - 80.0)], t)
        lean = 30.0 + 5.0 * float(np.sin(i * 0.45))  # 25..35 deg cornering lean / jitter
        kpts = make_pose(
            tilt_deg=lean,
            knee_bend=0.55,
            body_height=180.0,
            cx=cx,
            ankle_y=535.0,
        )
        _, evts = _step_single(
            tracker, pid=340, kpts=kpts, t=t, scene_guard=guard, frame_shape=HD_FRAME_SHAPE
        )
        events.extend(evts)
    assert len(events) == 0, f"Fast cruising scooter with 25-35 deg lean triggered FP: {events}"


def test_case25_anti_fp_sprint_abrupt_stop_hands_on_knees_zero_fp(
    classifier: FallBiLSTMClassifier,
) -> None:
    """
    Mandatory Real-World Anti-FP #4:
    Runner sprints at 2.0 H/s and stops abruptly with hands on knees (torso=58 deg,
    leg=20 deg) catching breath for 1.5s -> 0 alerts!
    """
    cfg = SystemConfig()
    tracker = MultiPersonFallTracker(
        StubBiLSTMClassifier(classifier, prob_fn=0.92),
        cfg.pose,
        cfg.bilstm,
        cfg.anti_adl,
        pit_fall_cfg=cfg.pit_fall,
    )
    t = 380.0
    events = []
    body_h = 180.0
    cx = 180.0
    # Sprint at 2.0 H/s (~360 px/s = 12 px/frame) for 0.6s
    for i in range(18):
        t += DT
        cx = 180.0 + i * 12.0
        kpts = make_pose(tilt_deg=10.0, knee_bend=0.15, body_height=body_h, cx=cx, ankle_y=540.0)
        _, evts = _step_single(tracker, pid=350, kpts=kpts, t=t, frame_shape=HD_FRAME_SHAPE)
        events.extend(evts)
    assert tracker.tracks[350].peak_approach_speed_h_s >= 1.40

    # Abrupt stop with hands on knees: leg ~20 deg, torso ~58 deg (waist_bend=38 deg)
    for _ in range(45):
        t += DT
        kpts_hok = make_pose(
            tilt_deg=20.0,
            waist_bend_deg=38.0,
            knee_bend=0.35,
            arm_reach_down=0.65,
            body_height=body_h,
            cx=cx,
            ankle_y=540.0,
        )
        _, evts = _step_single(tracker, pid=350, kpts=kpts_hok, t=t, frame_shape=HD_FRAME_SHAPE)
        events.extend(evts)
    assert len(events) == 0, f"Sprint + abrupt hands-on-knees stop triggered FP: {events}"


def test_case26_anti_fp_fast_runner_trip_and_quick_recovery_zero_fp(
    classifier: FallBiLSTMClassifier,
) -> None:
    """
    Mandatory Real-World Anti-FP #5:
    Fast runner (2.2 H/s) trips/dives onto ground for 0.40s (< 0.75s sustain threshold)
    and bounces right back upright -> 0 alerts and pending onset resets cleanly!
    """
    cfg = SystemConfig()
    tracker = MultiPersonFallTracker(
        StubBiLSTMClassifier(classifier, prob_fn=0.05),
        cfg.pose,
        cfg.bilstm,
        cfg.anti_adl,
        pit_fall_cfg=cfg.pit_fall,
    )
    t = 420.0
    events = []
    body_h = 180.0
    cx = 180.0
    # Sprint at ~2.2 H/s (~13.2 px/frame)
    for i in range(18):
        t += DT
        cx = 180.0 + i * 13.2
        kpts = make_pose(tilt_deg=10.0, body_height=body_h, cx=cx, ankle_y=540.0)
        _, evts = _step_single(tracker, pid=360, kpts=kpts, t=t, frame_shape=HD_FRAME_SHAPE)
        events.extend(evts)
    assert tracker.tracks[360].peak_approach_speed_h_s >= 1.40

    # Brief 0.40s (12 frames < 0.75s) trip/dive on ground -> latches onset
    for _ in range(12):
        t += DT
        kpts_dive = _make_ground_collapse_pose(
            cx=cx, ankle_y=540.0, body_height=body_h, torso_deg=66.0, leg_deg=72.0
        )
        _, evts = _step_single(tracker, pid=360, kpts=kpts_dive, t=t, frame_shape=HD_FRAME_SHAPE)
        events.extend(evts)
    assert tracker.tracks[360].crash_collapse_onset_mono is not None

    # Bounces right back upright and keeps jogging -> onset MUST reset to None & 0 alerts!
    for i in range(30):
        t += DT
        kpts_up = make_pose(tilt_deg=5.0, body_height=body_h, cx=cx + i * 4.0, ankle_y=540.0)
        _, evts = _step_single(tracker, pid=360, kpts=kpts_up, t=t, frame_shape=HD_FRAME_SHAPE)
        events.extend(evts)
    assert tracker.tracks[360].crash_collapse_onset_mono is None
    assert len(events) == 0, f"Brief 0.4s trip + quick upright bounce triggered FP: {events}"


def test_case27_anti_fp_slow_controlled_lie_down_burpee_plank_zero_fp(
    classifier: FallBiLSTMClassifier,
) -> None:
    """
    Mandatory Real-World Anti-FP #6:
    Slow controlled walk (< 1.4 H/s) into lie-down on bed AND slow controlled burpee /
    arm-propped plank -> 0 alerts!
    """
    cfg = SystemConfig()
    tracker = MultiPersonFallTracker(
        StubBiLSTMClassifier(classifier, prob_fn=0.92),
        cfg.pose,
        cfg.bilstm,
        cfg.anti_adl,
        pit_fall_cfg=cfg.pit_fall,
    )
    t = 460.0
    events = []
    body_h = 180.0

    # Part A: Slow walk (~0.6 H/s = 3.6 px/frame) -> slow 2.5s controlled lie-down on bed
    cx = 260.0
    for i in range(18):
        t += DT
        cx = 260.0 + i * 3.6
        kpts = make_pose(tilt_deg=2.0, body_height=body_h, cx=cx, ankle_y=540.0)
        _, evts = _step_single(tracker, pid=370, kpts=kpts, t=t, frame_shape=HD_FRAME_SHAPE)
        events.extend(evts)
    for i in range(75):
        t += DT
        frac = min(1.0, (i + 1) / 75.0)
        kpts = make_pose(tilt_deg=82.0 * frac, body_height=body_h, cx=cx, ankle_y=540.0)
        _, evts = _step_single(tracker, pid=370, kpts=kpts, t=t, frame_shape=HD_FRAME_SHAPE)
        events.extend(evts)
    for _ in range(36):
        t += DT
        kpts = make_pose(tilt_deg=82.0, body_height=body_h, cx=cx, ankle_y=540.0)
        _, evts = _step_single(tracker, pid=370, kpts=kpts, t=t, frame_shape=HD_FRAME_SHAPE)
        events.extend(evts)
    assert len(events) == 0, f"Slow controlled lie-down triggered FP: {events}"

    # Part B: Slow burpee / arm-propped plank (approach_speed < 1.4 H/s + arms vertically supporting shoulders)
    t += 2.0
    for i in range(15):
        t += DT
        kpts = make_pose(tilt_deg=0.0, body_height=body_h, cx=420.0 + i * 2.0, ankle_y=540.0)
        _, evts = _step_single(tracker, pid=371, kpts=kpts, t=t, frame_shape=HD_FRAME_SHAPE)
        events.extend(evts)
    for i in range(45):
        t += DT
        frac = min(1.0, (i + 1) / 18.0)
        kpts_plank = make_pose(
            tilt_deg=70.0 * frac,
            body_height=body_h,
            cx=450.0,
            ankle_y=540.0,
        )
        # Authentic high-plank support: elbows & wrists stacked directly underneath shoulders on floor
        sh_xy = kpts_plank[[5, 6], :2]
        wr_xy = np.stack([sh_xy[:, 0], np.full(2, 540.0, dtype=np.float32)], axis=-1)
        el_xy = 0.5 * (sh_xy + wr_xy)
        kpts_plank[[7, 8], :2] = (1.0 - frac) * kpts_plank[[7, 8], :2] + frac * el_xy
        kpts_plank[[9, 10], :2] = (1.0 - frac) * kpts_plank[[9, 10], :2] + frac * wr_xy
        _, evts = _step_single(tracker, pid=371, kpts=kpts_plank, t=t, frame_shape=HD_FRAME_SHAPE)
        events.extend(evts)
    assert tracker.tracks[371].peak_approach_speed_h_s < 1.40
    assert len(events) == 0, f"Slow burpee/plank triggered FP: {events}"


def test_case28_pit_fall_walking_away_and_rim_clipped_sewer_sink_positive(
    classifier: FallBiLSTMClassifier,
) -> None:
    """
    Positive Branch 2 (Sub-Mode 2C Rim-Clipped Sewer/Manhole Sink):
    Pedestrian walks AWAY from camera (perspective height shrinks 260 -> 200px while head
    rises slightly in image coords), then steps onto an open manhole: head & crown plunge
    vertically (~0.30 local H), body height shrinks ~28% while bbox bottom stays pinned at
    the manhole rim AND YOLO still hallucinates all 4 lower-body keypoints at the rim,
    followed by complete disappearance >= 1.2s -> MUST confirm 1 PIT_FALL!
    """
    cfg = SystemConfig()
    tracker = MultiPersonFallTracker(
        StubBiLSTMClassifier(classifier, prob_fn=0.05),
        cfg.pose,
        cfg.bilstm,
        cfg.anti_adl,
        pit_fall_cfg=cfg.pit_fall,
    )
    t = 500.0
    events = []

    # 1. Walk away from camera for 1.0s (30 frames): height shrinks 260 -> 200, ankle_y moves up 620 -> 540
    for i in range(30):
        t += DT
        frac = i / 29.0
        h_cur = 260.0 - 60.0 * frac
        cx_cur = 680.0 - 40.0 * frac
        ank_cur = 620.0 - 80.0 * frac
        kpts = make_pose(tilt_deg=1.0, body_height=h_cur, cx=cx_cur, ankle_y=ank_cur)
        _, evts = _step_single(tracker, pid=401, kpts=kpts, t=t, frame_shape=HD_FRAME_SHAPE)
        events.extend(evts)
    assert len(events) == 0

    # 2. Step onto manhole lid -> gravity-accelerated bottom-up sink over 0.37s (11 frames):
    #    head/crown plunge ~0.32 * 200px with accelerating tail velocity > 1.6 H/s,
    #    h shrinks 200 -> 136px (-32%), bot_y stays pinned at rim ~545px, AND YOLO still
    #    hallucinates all 4 knees/ankles at the rim!
    rim_y = 545.0
    for i in range(11):
        t += DT
        frac = (i + 1) / 11.0
        accel = frac ** 2.0  # true quadratic gravitational free-fall (0.5 * g * t^2)
        h_cur = 200.0 - 68.0 * accel  # 200 -> 132 px (-34% shrink, peak_vy ~1.7 H/s)
        cx_cur = 640.0 - 14.0 * frac  # tiny lateral drift (~0.07 H)
        kpts = make_pose(tilt_deg=1.0, body_height=h_cur, cx=cx_cur, ankle_y=rim_y)
        # Keep all 4 lower-body keypoints visible right on the manhole rim (simulating real YOLO11-Pose)
        kpts[[13, 14, 15, 16], 2] = 0.75
        bb = _visible_bbox_from_kpts(kpts)
        _, evts = _step_single(tracker, pid=401, kpts=kpts, bbox=bb, t=t, frame_shape=HD_FRAME_SHAPE)
        events.extend(evts)
    assert len(events) == 0

    # 3. Complete disappearance into open sewer for 1.30s (40 empty frames) -> MUST fire 1 PIT_FALL!
    vanish_evts, _ = _step_empty(
        tracker, n_frames=40, t_start=t, frame_shape=HD_FRAME_SHAPE
    )
    assert len(vanish_evts) == 1, f"Expected 1 PIT_FALL on rim-clipped sewer sink, got {vanish_evts}"
    ev = vanish_evts[0]
    assert ev.event_type == "PIT_FALL"
    assert ev.person_id == 401
    assert "rim-clipped sink" in ev.reason.lower()
    assert len(tracker.active_vanished_markers) == 1
    assert tracker.active_vanished_markers[0].event_type == "PIT_FALL"


def test_case29_anti_fp_rim_clipped_sink_sideways_wall_crouch_and_walk_away_zero_fp(
    classifier: FallBiLSTMClassifier,
) -> None:
    """
    Anti-FP guards for Sub-Mode 2C (`rim_clipped_sink`):
      A. Walking sideways behind a wall/bush (large horizontal dx) & vanishing -> 0 alerts.
      B. Walking steadily away from camera (head rises) & fading out -> 0 alerts.
      C. Fast vertical crouch in place followed by reappearance upright after 0.35s -> 0 alerts.
    """
    cfg = SystemConfig()
    tracker = MultiPersonFallTracker(
        StubBiLSTMClassifier(classifier, prob_fn=0.05),
        cfg.pose,
        cfg.bilstm,
        cfg.anti_adl,
        pit_fall_cfg=cfg.pit_fall,
    )
    events = []
    t = 550.0

    # Part A: Sideways walk behind low bush/wall (dx=120px >> dy=50px -> vert_dom fails)
    for i in range(15):
        t += DT
        frac = i / 14.0
        h_cur = 200.0 - 50.0 * frac
        cx_cur = 500.0 + 130.0 * frac
        kpts = make_pose(tilt_deg=2.0, body_height=h_cur, cx=cx_cur, ankle_y=540.0)
        _, evts = _step_single(tracker, pid=410, kpts=kpts, t=t, frame_shape=HD_FRAME_SHAPE)
        events.extend(evts)
    vanish_a, t = _step_empty(tracker, n_frames=45, t_start=t, frame_shape=HD_FRAME_SHAPE)
    events.extend(vanish_a)
    assert len(events) == 0, f"Sideways walk behind wall triggered FP: {events}"

    # Part B: Steady walk away from camera (head rises in image, never plunges) & fades out
    t += 1.0
    for i in range(25):
        t += DT
        frac = i / 24.0
        h_cur = 240.0 - 80.0 * frac
        kpts = make_pose(tilt_deg=0.0, body_height=h_cur, cx=640.0, ankle_y=620.0 - 120.0 * frac)
        _, evts = _step_single(tracker, pid=411, kpts=kpts, t=t, frame_shape=HD_FRAME_SHAPE)
        events.extend(evts)
    vanish_b, t = _step_empty(tracker, n_frames=45, t_start=t, frame_shape=HD_FRAME_SHAPE)
    events.extend(vanish_b)
    assert len(events) == 0, f"Walking away from camera triggered FP: {events}"

    # Part C: Fast vertical drop/crouch + 0.35s dropout + upright person stands right back up -> 0 alerts
    t += 1.0
    for i in range(12):
        t += DT
        frac = (i + 1) / 12.0
        h_cur = 200.0 - 58.0 * frac
        kpts = make_pose(tilt_deg=1.0, body_height=h_cur, cx=640.0, ankle_y=545.0)
        _, evts = _step_single(tracker, pid=412, kpts=kpts, t=t, frame_shape=HD_FRAME_SHAPE)
        events.extend(evts)
    # Brief 0.35s dropout (10 frames < 1.2s) then upright reappearance with new ByteTrack ID 413
    _, t = _step_empty(tracker, n_frames=10, t_start=t, frame_shape=HD_FRAME_SHAPE)
    for _ in range(45):
        t += DT
        kpts_up = make_pose(tilt_deg=2.0, body_height=200.0, cx=642.0, ankle_y=545.0)
        _, evts = _step_single(tracker, pid=413, kpts=kpts_up, t=t, frame_shape=HD_FRAME_SHAPE)
        events.extend(evts)
    assert len(events) == 0, f"Crouch with upright reappearance triggered FP: {events}"

    # Part D: Slow constant-speed descent (~0.65 H/s, e.g. walking down stairs) & vanishing -> 0 alerts
    t += 1.0
    for i in range(15):
        t += DT
        frac = (i + 1) / 15.0
        h_cur = 200.0 - 58.0 * frac  # constant ~0.58 H/s < 1.35 H/s threshold
        kpts = make_pose(tilt_deg=1.0, body_height=h_cur, cx=640.0, ankle_y=545.0)
        _, evts = _step_single(tracker, pid=414, kpts=kpts, t=t, frame_shape=HD_FRAME_SHAPE)
        events.extend(evts)
    vanish_d, _ = _step_empty(tracker, n_frames=45, t_start=t, frame_shape=HD_FRAME_SHAPE)
    assert len(vanish_d) == 0, f"Slow stair-like descent triggered FP: {vanish_d}"


# ==============================================================================
# Anti-ADL / Tracking / Multi-Branch Audit Regression Tests (Cases 30-38)
# ==============================================================================


def test_case30_rtsp_burst_clock_sync_moving_bus_guard_and_rescue_snapshot(
    classifier: FallBiLSTMClassifier,
) -> None:
    """
    Finding #1a: After a live RTSP catch-up burst drifts `_eff_mono` ahead of raw
    `now_mono`, external timestamps passed to `scene_guard.is_occluded_by_moving_vehicle`
    and emitted in `FallConfirmationEvent.onset_mono` MUST stay synchronized with raw
    `now_mono` so moving-vehicle occlusion stays active and PreEventFrameBuffer fetches
    the true pre-fall onset frame.
    """
    cfg = SystemConfig()
    # Part A: Moving-bus occlusion AFTER a 1.0s RTSP catch-up burst -> 0 FP!
    tr_bus = MultiPersonFallTracker(
        StubBiLSTMClassifier(classifier, prob_fn=0.10),
        cfg.pose,
        cfg.bilstm,
        cfg.anti_adl,
        pit_fall_cfg=cfg.pit_fall,
    )
    sg = HeavySceneGuard(load_model=False)
    t = 0.0
    for _ in range(30):
        t += DT
        tr_bus.process_detections(
            np.empty((0,), dtype=np.int64),
            np.empty((0, 4), dtype=np.float32),
            np.empty((0, 17, 3), dtype=np.float32),
            t,
            1700000000.0 + t,
            frame_shape=HD_FRAME_SHAPE,
            scene_guard=sg,
        )
    # 1.0s RTSP burst (60 frames at 1/60s -> _eff_mono leads raw t by +1.0s)
    for _ in range(60):
        t += 1.0 / 60.0
        tr_bus.process_detections(
            np.empty((0,), dtype=np.int64),
            np.empty((0, 4), dtype=np.float32),
            np.empty((0, 17, 3), dtype=np.float32),
            t,
            1700000000.0 + t,
            frame_shape=HD_FRAME_SHAPE,
            scene_guard=sg,
        )
    assert (tr_bus._eff_mono - t) >= 0.90

    ev_bus = []
    for f in range(1, 70):
        t += DT
        bx1 = 50.0 + 18.0 * f
        sg.update_obstacles(
            [
                {
                    "category": "vehicle",
                    "label": "bus",
                    "bbox_xyxy": np.array([bx1, 200.0, bx1 + 220.0, 480.0], np.float32),
                    "confidence": 0.90,
                }
            ],
            t,
        )
        if f <= 15:
            drop = max(0.0, (f - 9) * 18.0)
            k = make_pose(tilt_deg=0.0, body_height=140.0, cx=320.0, ankle_y=400.0 + drop)
            _, ev = _step_single(tr_bus, pid=501, kpts=k, t=t, scene_guard=sg, frame_shape=HD_FRAME_SHAPE)
        else:
            _, ev = tr_bus.process_detections(
                np.empty((0,), dtype=np.int64),
                np.empty((0, 4), dtype=np.float32),
                np.empty((0, 17, 3), dtype=np.float32),
                t,
                1700000000.0 + t,
                frame_shape=HD_FRAME_SHAPE,
                scene_guard=sg,
            )
        ev_bus.extend(ev)
    assert len(ev_bus) == 0, f"Post-burst clock drift broke moving-bus guard: {ev_bus}"

    # Part B: Genuine PIT_FALL after a 1.0s RTSP burst -> `onset_mono` maps to pre-fall frame in PreEventFrameBuffer
    tr_pit = MultiPersonFallTracker(
        StubBiLSTMClassifier(classifier, prob_fn=0.10),
        cfg.pose,
        cfg.bilstm,
        cfg.anti_adl,
        pit_fall_cfg=cfg.pit_fall,
    )
    pbuf = PreEventFrameBuffer(max_seconds=3.5, sample_hz=15.0)
    t = 0.0
    for _ in range(30):
        t += DT
        tr_pit.process_detections(
            np.empty((0,), dtype=np.int64),
            np.empty((0, 4), dtype=np.float32),
            np.empty((0, 17, 3), dtype=np.float32),
            t,
            1700000000.0 + t,
            frame_shape=HD_FRAME_SHAPE,
        )
    for _ in range(60):
        t += 1.0 / 60.0
        tr_pit.process_detections(
            np.empty((0,), dtype=np.int64),
            np.empty((0, 4), dtype=np.float32),
            np.empty((0, 17, 3), dtype=np.float32),
            t,
            1700000000.0 + t,
            frame_shape=HD_FRAME_SHAPE,
        )
    ev_pit = []
    t_plunge_start = None
    for f in range(1, 70):
        t += DT
        frame = np.full((64, 64, 3), min(255, f), dtype=np.uint8)
        pbuf.record(frame, t)
        if f <= 15:
            if f == 9:
                t_plunge_start = t
            drop = max(0.0, (f - 9) * 18.0)
            k = make_pose(tilt_deg=0.0, body_height=140.0, cx=320.0, ankle_y=400.0 + drop)
            _, ev = _step_single(tr_pit, pid=502, kpts=k, t=t, frame_shape=HD_FRAME_SHAPE)
        else:
            _, ev = tr_pit.process_detections(
                np.empty((0,), dtype=np.int64),
                np.empty((0, 4), dtype=np.float32),
                np.empty((0, 17, 3), dtype=np.float32),
                t,
                1700000000.0 + t,
                frame_shape=HD_FRAME_SHAPE,
            )
        ev_pit.extend(ev)
    assert len(ev_pit) == 1 and ev_pit[0].event_type == "PIT_FALL"
    assert ev_pit[0].onset_mono is not None and t_plunge_start is not None
    assert abs(ev_pit[0].onset_mono - t_plunge_start) <= 0.15
    fetched = pbuf.get_frame_near(ev_pit[0].onset_mono)
    assert fetched is not None and 7 <= int(fetched[0, 0, 0]) <= 12


def test_case31_upward_fps_switch_15_to_30_relocks_clock_and_catches_fall(
    classifier: FallBiLSTMClassifier,
) -> None:
    """
    Finding #1b: A sustained steady upward FPS switch (e.g. 15 FPS low-light -> 30 FPS
    daylight) MUST re-lock `_nominal_frame_dt` instead of staying stuck at 2.0x speed
    forever, so real falls after the FPS increase are detected at full kinematic speed.
    """
    cfg = SystemConfig()
    tracker = MultiPersonFallTracker(
        StubBiLSTMClassifier(classifier, prob_fn=0.92),
        cfg.pose,
        cfg.bilstm,
        cfg.anti_adl,
    )
    t = 0.0
    # 2s @ 15 FPS -> locks nominal_dt = 1/15
    for _ in range(30):
        t += 1.0 / 15.0
        k = make_pose(tilt_deg=0.0, body_height=180.0, cx=320.0, ankle_y=420.0)
        _step_single(tracker, pid=510, kpts=k, t=t)
    assert tracker._nominal_frame_dt == pytest.approx(1.0 / 15.0, rel=0.05)

    # 5s @ 30 FPS (150 steady frames) -> must re-lock nominal_dt to ~1/30
    for _ in range(150):
        t += 1.0 / 30.0
        k = make_pose(tilt_deg=0.0, body_height=180.0, cx=320.0, ankle_y=420.0)
        _step_single(tracker, pid=510, kpts=k, t=t)
    assert tracker._nominal_frame_dt == pytest.approx(1.0 / 30.0, rel=0.10)

    # Real 0.85s fall at 30 FPS -> MUST confirm FALL!
    events = []
    for f in range(1, 56):
        t += 1.0 / 30.0
        p = min(1.0, f / 25.0)
        k = make_pose(tilt_deg=85.0 * p, body_height=180.0, cx=320.0, ankle_y=420.0)
        _, ev = _step_single(tracker, pid=510, kpts=k, t=t)
        events.extend(ev)
    assert len(events) == 1 and events[0].event_type == "FALL"


def test_case32_branch4a_leaning_rider_and_pole_occlusion_depth_anchor_refresh(
    classifier: FallBiLSTMClassifier,
) -> None:
    """
    Finding #2: Branch 4A depth anchors (`pre_crash_ref_h_px`, `pre_crash_upper_y`) MUST
    adapt continuously for leaning riders (`torso_angle ~30 deg`) moving toward/away from
    camera AND for upright riders receding >25% behind a brief pole/tree occlusion.
    """
    cfg = SystemConfig()
    # Parts A & B: 30-deg leaning rider approaching & receding before hard crash
    for direction in ("toward_camera", "away_from_camera"):
        tracker = MultiPersonFallTracker(
            StubBiLSTMClassifier(classifier, prob_fn=0.10),
            cfg.pose,
            cfg.bilstm,
            cfg.anti_adl,
            pit_fall_cfg=cfg.pit_fall,
        )
        events = []
        t = 0.0
        for f in range(45):
            t += DT
            frac = f / 44.0
            if direction == "toward_camera":
                h, cx, ank_y = 70.0 + 90.0 * frac, 200.0 + 260.0 * frac, 270.0 + 280.0 * frac
            else:
                h, cx, ank_y = 160.0 - 90.0 * frac, 200.0 + 260.0 * frac, 550.0 - 280.0 * frac
            k = make_pose(tilt_deg=30.0, body_height=h, cx=cx, ankle_y=ank_y)
            _, ev = _step_single(tracker, pid=520, kpts=k, t=t, frame_shape=HD_FRAME_SHAPE)
            events.extend(ev)
        for _ in range(45):
            t += DT
            k = make_pose(tilt_deg=85.0, body_height=h, cx=cx, ankle_y=ank_y)
            _, ev = _step_single(tracker, pid=520, kpts=k, t=t, frame_shape=HD_FRAME_SHAPE)
            events.extend(ev)
        assert len(events) == 1 and events[0].event_type == "FALL", (
            f"Leaning rider crash ({direction}) missed: {events}"
        )

    # Part C: 100% upright rider receding >25% behind a 0.6s pole occlusion before crash
    tracker_c = MultiPersonFallTracker(
        StubBiLSTMClassifier(classifier, prob_fn=0.10),
        cfg.pose,
        cfg.bilstm,
        cfg.anti_adl,
        pit_fall_cfg=cfg.pit_fall,
    )
    events_c = []
    t = 0.0
    for f in range(15):
        t += DT
        k = make_pose(tilt_deg=5.0, body_height=200.0, cx=200.0 + 14.0 * f, ankle_y=550.0)
        _, ev = _step_single(tracker_c, pid=521, kpts=k, t=t, frame_shape=HD_FRAME_SHAPE)
        events_c.extend(ev)
    t += 0.60  # brief pole occlusion while receding from h=200 -> h=130
    for f in range(30):
        t += DT
        frac = f / 29.0
        h, cx, ank_y = 130.0 - 40.0 * frac, 460.0 + 12.0 * f, 380.0 - 90.0 * frac
        k = make_pose(tilt_deg=5.0, body_height=h, cx=cx, ankle_y=ank_y)
        _, ev = _step_single(tracker_c, pid=521, kpts=k, t=t, frame_shape=HD_FRAME_SHAPE)
        events_c.extend(ev)
    for _ in range(45):
        t += DT
        k = make_pose(tilt_deg=85.0, body_height=h, cx=cx, ankle_y=ank_y)
        _, ev = _step_single(tracker_c, pid=521, kpts=k, t=t, frame_shape=HD_FRAME_SHAPE)
        events_c.extend(ev)
    assert len(events_c) == 1 and events_c[0].event_type == "FALL"


def test_case33_motion_blur_relink_uses_valid_dt_without_false_unphysical_snap(
    classifier: FallBiLSTMClassifier,
) -> None:
    """
    Finding #3: Real fall undergoing 0.30s of low-confidence motion blur under ID 1
    followed by a floor ByteTrack ID switch to ID 2 MUST NOT falsely trip `unphysical_snap`
    due to noisy-frame-bumped `last_seen_time`, and MUST relink & confirm FALL.
    """
    cfg = SystemConfig()
    tracker = MultiPersonFallTracker(
        StubBiLSTMClassifier(classifier, prob_fn=0.92),
        cfg.pose,
        cfg.bilstm,
        cfg.anti_adl,
    )
    events = []
    t = 0.0
    for _ in range(30):
        t += DT
        k = make_pose(tilt_deg=0.0, body_height=180.0, cx=320.0, ankle_y=420.0)
        _, ev = _step_single(tracker, pid=530, kpts=k, t=t)
        events.extend(ev)
    for f in range(1, 7):
        t += DT
        k = make_pose(tilt_deg=35.0 * f / 6.0, body_height=180.0, cx=320.0, ankle_y=420.0)
        _, ev = _step_single(tracker, pid=530, kpts=k, t=t)
        events.extend(ev)
    # 0.30s (9 frames) of low-conf blurred frames under old ID 530
    for f in range(1, 10):
        t += DT
        ang = 35.0 + 45.0 * f / 9.0
        k_vis = make_pose(tilt_deg=ang, body_height=180.0, cx=320.0, ankle_y=420.0)
        k_blur = k_vis.copy()
        k_blur[:, 2] = 0.10
        _, ev = _step_single(tracker, pid=530, kpts=k_blur, bbox=bbox_from_kpts(k_vis), t=t)
        events.extend(ev)
    # Clean horizontal floor impact with switched ByteTrack ID 531
    for _ in range(45):
        t += DT
        k = make_pose(tilt_deg=85.0, body_height=180.0, cx=320.0, ankle_y=420.0)
        _, ev = _step_single(tracker, pid=531, kpts=k, t=t)
        events.extend(ev)
    assert tracker.tracks[531].person_id == 530
    assert len(events) == 1 and events[0].person_id == 530


def test_case34_occluded_horizontal_legs_and_sideways_shoulders_never_marked_upright(
    classifier: FallBiLSTMClassifier,
) -> None:
    """
    Finding #4: `_is_upright_posture` Rule 1 MUST NOT classify `not torso_ok` poses with
    horizontal legs (~90 deg) or vertical sideways shoulders (~87 deg) as UPRIGHT, and a
    1-frame sideways-shoulder occlusion MUST NOT wipe Branch 4A `crash_collapse_onset_mono`.
    """
    cfg = SystemConfig()
    tracker = MultiPersonFallTracker(
        StubBiLSTMClassifier(classifier, prob_fn=0.10),
        cfg.pose,
        cfg.bilstm,
        cfg.anti_adl,
        pit_fall_cfg=cfg.pit_fall,
    )
    dummy_tr = PersonTrackState(person_id=1, seq_len=30, frame_stride=2, ref_standing_h_px=180.0)

    k_horz_legs = np.zeros((17, 3), dtype=np.float32)
    k_horz_legs[11] = [300, 400, 0.9]
    k_horz_legs[13] = [340, 400, 0.9]
    k_horz_legs[15] = [380, 400, 0.9]
    k_horz_legs[9] = [320, 280, 0.9]
    s_hl = extract_frame_sample(k_horz_legs, timestamp_mono=1.0)
    assert not tracker._is_upright_posture(s_hl, dummy_tr)

    k_side_sh = np.zeros((17, 3), dtype=np.float32)
    k_side_sh[5] = [300, 320, 0.9]
    k_side_sh[6] = [306, 400, 0.9]
    k_side_sh[7] = [350, 340, 0.9]
    k_side_sh[8] = [345, 390, 0.9]
    s_sh = extract_frame_sample(k_side_sh, timestamp_mono=1.0)
    assert not tracker._is_upright_posture(s_sh, dummy_tr)

    # Branch 4A onset survives 1 occluded sideways-shoulder frame and still confirms!
    t = 0.0
    events = []
    for f in range(20):
        t += DT
        cx = 150.0 + 16.0 * f
        k = make_pose(tilt_deg=10.0, body_height=150.0, cx=cx, ankle_y=420.0)
        _, ev = _step_single(tracker, pid=540, kpts=k, t=t, frame_shape=HD_FRAME_SHAPE)
        events.extend(ev)
    for _ in range(15):
        t += DT
        k = make_pose(tilt_deg=85.0, body_height=150.0, cx=cx, ankle_y=420.0)
        _, ev = _step_single(tracker, pid=540, kpts=k, t=t, frame_shape=HD_FRAME_SHAPE)
        events.extend(ev)
    assert tracker.tracks[540].crash_collapse_onset_mono is not None

    t += DT
    k_occ = np.zeros((17, 3), dtype=np.float32)
    k_occ[5] = [cx, 350, 0.9]
    k_occ[6] = [cx + 4, 420, 0.9]
    k_occ[7] = [cx + 40, 365, 0.9]
    k_occ[8] = [cx + 38, 410, 0.9]
    _step_single(tracker, pid=540, kpts=k_occ, bbox=_visible_bbox_from_kpts(k_occ), t=t, frame_shape=HD_FRAME_SHAPE)
    assert tracker.tracks[540].crash_collapse_onset_mono is not None

    for _ in range(20):
        t += DT
        k = make_pose(tilt_deg=85.0, body_height=150.0, cx=cx, ankle_y=420.0)
        _, ev = _step_single(tracker, pid=540, kpts=k, t=t, frame_shape=HD_FRAME_SHAPE)
        events.extend(ev)
    assert len(events) == 1 and events[0].event_type == "FALL"


def test_case35_pit_fall_lateral_walk_in_and_walk_away_bottom_up_sink(
    classifier: FallBiLSTMClassifier,
) -> None:
    """
    Finding #5a & #5b: Branch 2 (`PIT_FALL`) MUST detect both:
      A. Lateral walk-in across a flat sidewalk followed by a straight vertical manhole plunge.
      B. Walking away from the camera followed by a bottom-up manhole sink where `sm_upper_y`
         drops below `apex_p.hip_y` while remaining above the closer-to-camera `first_hip_y`.
    """
    cfg = SystemConfig()
    # Part A: Lateral walk-in -> straight vertical plunge
    tr_a = MultiPersonFallTracker(
        StubBiLSTMClassifier(classifier, prob_fn=0.10),
        cfg.pose,
        cfg.bilstm,
        cfg.anti_adl,
        pit_fall_cfg=cfg.pit_fall,
    )
    t = 0.0
    for f in range(18):
        t += DT
        cx = 200.0 + 6.0 * f
        k = make_pose(tilt_deg=0.0, body_height=150.0, cx=cx, ankle_y=400.0)
        _step_single(tr_a, pid=550, kpts=k, t=t, frame_shape=HD_FRAME_SHAPE)
    for f in range(1, 7):
        t += DT
        k = make_pose(tilt_deg=0.0, body_height=150.0, cx=cx, ankle_y=400.0 + 15.0 * f)
        _step_single(tr_a, pid=550, kpts=k, t=t, frame_shape=HD_FRAME_SHAPE)
    ev_a, _ = _step_empty(tr_a, n_frames=45, t_start=t, frame_shape=HD_FRAME_SHAPE)
    assert len(ev_a) == 1 and ev_a[0].event_type == "PIT_FALL"

    # Part B: Walk away -> bottom-up manhole sink (lower limbs clipped below pavement rim)
    tr_b = MultiPersonFallTracker(
        StubBiLSTMClassifier(classifier, prob_fn=0.10),
        cfg.pose,
        cfg.bilstm,
        cfg.anti_adl,
        pit_fall_cfg=cfg.pit_fall,
    )
    t = 0.0
    for f in range(15):
        t += DT
        frac = f / 14.0
        k = make_pose(
            tilt_deg=0.0,
            body_height=220.0 - 60.0 * frac,
            cx=320.0,
            ankle_y=420.0 - 120.0 * frac,
        )
        _step_single(tr_b, pid=551, kpts=k, t=t, frame_shape=HD_FRAME_SHAPE)
    for f in range(1, 8):
        t += DT
        k = make_pose(tilt_deg=0.0, body_height=160.0, cx=320.0, ankle_y=300.0 + 12.8 * f)
        for j in range(17):
            if k[j, 1] > 295.0:
                k[j, 2] = 0.0
        _step_single(
            tr_b,
            pid=551,
            kpts=k,
            bbox=_visible_bbox_from_kpts(k),
            t=t,
            frame_shape=HD_FRAME_SHAPE,
        )
    ev_b, _ = _step_empty(tr_b, n_frames=45, t_start=t, frame_shape=HD_FRAME_SHAPE)
    assert len(ev_b) == 1 and ev_b[0].event_type == "PIT_FALL"
    assert "bottom-up sink" in ev_b[0].reason.lower()


@pytest.mark.parametrize("use_stub", [False, True], ids=["real_clf", "stub_0.92"])
def test_case36_calm_sleeper_dropped_and_absorbed_by_walker_zero_fp(
    classifier: FallBiLSTMClassifier, use_stub: bool
) -> None:
    """
    Finding #6: When an upright walker overlaps an established calm sleeper and NMS/ByteTrack
    drops the sleeper track (ID 1) while snapping the walker track (ID 2) onto the sleeper's
    exact horizontal body, the displaced calm-sleeper guard MUST suppress false FALL alerts.
    """
    cfg = SystemConfig()
    clf = StubBiLSTMClassifier(classifier, prob_fn=0.92) if use_stub else classifier
    tracker = MultiPersonFallTracker(clf, cfg.pose, cfg.bilstm, cfg.anti_adl)
    k_sleep = make_pose(tilt_deg=85.0, body_height=180.0, cx=260.0, ankle_y=420.0)
    events = []
    for f in range(1, 120):
        t = f * DT
        k_walk = make_pose(tilt_deg=0.0, body_height=180.0, cx=140.0 + 4.0 * f, ankle_y=420.0)
        if f < 40:
            ids = np.array([1, 2], dtype=np.int64)
            kpts_b = np.stack([k_sleep, k_walk], axis=0)
            bbs = np.stack([bbox_from_kpts(k_sleep), bbox_from_kpts(k_walk)], axis=0)
        else:
            ids = np.array([2], dtype=np.int64)
            kpts_b = k_sleep[None]
            bbs = bbox_from_kpts(k_sleep)[None]
        _, ev = tracker.process_detections(ids, bbs, kpts_b, t, 1700000000.0 + t)
        events.extend(ev)
    assert len(events) == 0, f"Dropped calm sleeper absorbed by walker fired FP (stub={use_stub}): {events}"


def test_case37_vanished_track_delayed_fp_blocked_after_upright_reappearance_walks_away(
    classifier: FallBiLSTMClassifier,
) -> None:
    """
    Finding #7: If a person drops off a step (ID 1 vanishes), reappears upright under a new
    ID (ID 2) on the vanish spot for 1.2s, and then walks away, the vanished track MUST NOT
    fire a delayed false-positive PIT_FALL once ID 2 leaves the immediate spot.
    """
    cfg = SystemConfig()
    tracker = MultiPersonFallTracker(
        StubBiLSTMClassifier(classifier, prob_fn=0.10),
        cfg.pose,
        cfg.bilstm,
        cfg.anti_adl,
        pit_fall_cfg=cfg.pit_fall,
    )
    events = []
    t = 0.0
    for f in range(1, 10):
        t += DT
        drop = 0.0 if f <= 3 else (f - 3) * 16.0
        k = make_pose(tilt_deg=0.0, body_height=150.0, cx=320.0, ankle_y=360.0 + drop)
        _, ev = _step_single(tracker, pid=570, kpts=k, t=t, frame_shape=HD_FRAME_SHAPE)
        events.extend(ev)
    _, t = _step_empty(tracker, n_frames=9, t_start=t, frame_shape=HD_FRAME_SHAPE)
    for f in range(1, 75):
        t += DT
        cx = 385.0 if f <= 36 else (385.0 + 12.0 * (f - 36))
        k = make_pose(tilt_deg=0.0, body_height=150.0, cx=cx, ankle_y=456.0)
        _, ev = _step_single(tracker, pid=571, kpts=k, t=t, frame_shape=HD_FRAME_SHAPE)
        events.extend(ev)
    assert len(events) == 0, f"Delayed FP fired after upright reappearance walked away: {events}"


def test_case38_vanished_branch4a_no_self_cancel_and_stage2_jitter_tolerance(
    classifier: FallBiLSTMClassifier,
) -> None:
    """
    Finding #8 & #9:
      A. Vanished Branch 4A MUST NOT self-cancel when the victim's own track produces a
         collapsed non-horizontal tumble frame (`h=0.60H, aspect=1.67, torso=35 deg`)
         between impact onset and disappearance.
      B. Stage 2 `verifying_post_impact` MUST NOT snap `max_verif_steps` back from 9 to 6
         and abort on a single non-horizontal/non-upright jitter step when already holding
         2/3 floor hits.
    """
    cfg = SystemConfig()
    # Part A: Vanished Branch 4A survives victim's own collapsed tumble frame
    tr_a = MultiPersonFallTracker(
        StubBiLSTMClassifier(classifier, prob_fn=0.10),
        cfg.pose,
        cfg.bilstm,
        cfg.anti_adl,
        pit_fall_cfg=cfg.pit_fall,
    )
    events_a = []
    t = 0.0
    for f in range(20):
        t += DT
        cx = 150.0 + 16.0 * f
        k = make_pose(tilt_deg=10.0, body_height=150.0, cx=cx, ankle_y=420.0)
        _, ev = _step_single(tr_a, pid=580, kpts=k, t=t, frame_shape=HD_FRAME_SHAPE)
        events_a.extend(ev)
    for _ in range(10):
        t += DT
        k = make_pose(tilt_deg=85.0, body_height=150.0, cx=cx, ankle_y=420.0)
        _, ev = _step_single(tr_a, pid=580, kpts=k, t=t, frame_shape=HD_FRAME_SHAPE)
        events_a.extend(ev)
    # 1 collapsed tumble frame (`h=0.60H`, `aspect=1.67`, `torso_angle=35 deg`)
    t += DT
    k_tumble = np.zeros((17, 3), dtype=np.float32)
    k_tumble[15] = [cx + 10, 420, 0.9]
    k_tumble[16] = [cx + 10, 418, 0.9]
    k_tumble[13] = [cx + 50, 418, 0.9]
    k_tumble[14] = [cx + 50, 416, 0.9]
    k_tumble[11] = [cx + 90, 415, 0.9]
    k_tumble[12] = [cx + 92, 415, 0.9]
    k_tumble[5] = [cx + 118, 375, 0.9]
    k_tumble[6] = [cx + 120, 375, 0.9]
    k_tumble[7] = [cx + 138, 392, 0.9]
    k_tumble[8] = [cx + 140, 392, 0.9]
    k_tumble[9] = [cx + 158, 412, 0.9]
    k_tumble[10] = [cx + 160, 412, 0.9]
    k_tumble[0] = [cx + 128, 330, 0.9]
    k_tumble[1] = [cx + 126, 330, 0.9]
    k_tumble[2] = [cx + 130, 330, 0.9]
    k_tumble[3] = [cx + 124, 334, 0.9]
    k_tumble[4] = [cx + 132, 334, 0.9]
    _, ev = _step_single(
        tr_a, pid=580, kpts=k_tumble, bbox=_visible_bbox_from_kpts(k_tumble), t=t, frame_shape=HD_FRAME_SHAPE
    )
    events_a.extend(ev)
    for _ in range(2):
        t += DT
        k = make_pose(tilt_deg=85.0, body_height=150.0, cx=cx, ankle_y=420.0)
        _, ev = _step_single(tr_a, pid=580, kpts=k, t=t, frame_shape=HD_FRAME_SHAPE)
        events_a.extend(ev)
    ev_van, _ = _step_empty(tr_a, n_frames=45, t_start=t, frame_shape=HD_FRAME_SHAPE)
    events_a.extend(ev_van)
    assert len(events_a) == 1 and events_a[0].event_type == "FALL"

    # Part B: Stage 2 verification tolerates 1 non-horizontal/non-upright jitter step at step 8 with 2/3 hits
    tr_b = MultiPersonFallTracker(
        StubBiLSTMClassifier(classifier, prob_fn=0.92),
        cfg.pose,
        cfg.bilstm,
        cfg.anti_adl,
    )
    events_b = []
    t = 0.0
    for _ in range(30):
        t += DT
        k = make_pose(tilt_deg=0.0, body_height=180.0, cx=320.0, ankle_y=420.0)
        _, ev = _step_single(tr_b, pid=581, kpts=k, t=t)
        events_b.extend(ev)
    for f in range(1, 20):
        t += DT
        k = make_pose(tilt_deg=min(45.0, 45.0 * f / 6.0), body_height=180.0, cx=320.0, ankle_y=420.0)
        _, ev = _step_single(tr_b, pid=581, kpts=k, t=t)
        events_b.extend(ev)
        if tr_b.tracks[581].verifying_post_impact and tr_b.tracks[581].post_impact_steps_elapsed == 5:
            break
    assert tr_b.tracks[581].verifying_post_impact and tr_b.tracks[581].post_impact_steps_elapsed == 5
    # 2 horizontal floor steps (hits = 2/3, steps = 7)
    for _ in range(4):
        t += DT
        k = make_pose(tilt_deg=85.0, body_height=180.0, cx=320.0, ankle_y=420.0)
        _, ev = _step_single(tr_b, pid=581, kpts=k, t=t)
        events_b.extend(ev)
    assert tr_b.tracks[581].verifying_post_impact and tr_b.tracks[581].post_impact_horizontal_hits == 2
    # 1 non-horizontal, non-upright jitter step at step 8 -> MUST NOT abort!
    for _ in range(2):
        t += DT
        k = make_pose(tilt_deg=46.0, body_height=180.0, cx=320.0, ankle_y=420.0)
        _, ev = _step_single(tr_b, pid=581, kpts=k, t=t)
        events_b.extend(ev)
    assert tr_b.tracks[581].verifying_post_impact
    # Step 9 horizontal -> confirms FALL!
    for _ in range(2):
        t += DT
        k = make_pose(tilt_deg=85.0, body_height=180.0, cx=320.0, ankle_y=420.0)
        _, ev = _step_single(tr_b, pid=581, kpts=k, t=t)
        events_b.extend(ev)
    assert len(events_b) == 1 and events_b[0].event_type == "FALL"
