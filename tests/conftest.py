"""Shared pytest fixtures and biomechanical skeleton / video generators for Fall Detection tests."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from anti_adl import FallConfirmationEvent, MultiPersonFallTracker, PersonStatus
from config import SystemConfig
from model import FallBiLSTMClassifier


class StubBiLSTMClassifier:
    """
    Deterministic classifier double that shares real checkpoint metadata but returns
    a controlled probability function for stress-testing Anti-ADL filter gates.
    """

    def __init__(
        self,
        real_clf: FallBiLSTMClassifier,
        prob_fn: Callable[[int], float] | float = 0.95,
    ) -> None:
        self.meta = real_clf.meta
        self._prob_fn = (
            prob_fn if callable(prob_fn) else (lambda _step, p=float(prob_fn): p)
        )
        self._step = 0

    def predict_standardized_batch(self, x_standardized: np.ndarray) -> np.ndarray:
        n = len(x_standardized)
        if n == 0:
            return np.empty((0,), dtype=np.float32)
        p = float(self._prob_fn(self._step))
        self._step += 1
        return np.full((n,), p, dtype=np.float32)


def make_pose(
    tilt_deg: float = 0.0,
    knee_bend: float = 0.0,
    waist_bend_deg: float = 0.0,
    body_height: float = 200.0,
    axial_scale_y: float = 1.0,
    arm_reach_down: float = 0.0,
    conf: float = 0.92,
    cx: float = 320.0,
    ankle_y: float = 420.0,
    jitter: np.ndarray | None = None,
) -> np.ndarray:
    """
    Synthesize a realistic 17-keypoint COCO skeleton in pixel coordinates.

    Args:
        tilt_deg:       Whole-body lean from vertical (0 = standing, 85 = lying on floor).
        knee_bend:      Knee/hip flexion in [0, 1.2] (0 = straight legs, 0.8 = seated, 1.1 = crouch).
        waist_bend_deg: Additional upper-torso bend at the hip (e.g., 80 deg for bending to floor).
        body_height:    Standing person height in pixels.
        axial_scale_y:  Vertical foreshortening multiplier (< 0.55 simulates falling along camera axis).
        arm_reach_down: Fraction [0, 1] extending wrists downward (picking up an object).
        conf:           Uniform keypoint confidence score.
        cx, ankle_y:    Ankle pivot pixel coordinates.
        jitter:         Optional (17, 2) pixel offset noise.
    """
    H = float(body_height)
    th = np.deg2rad(tilt_deg)
    wb = np.deg2rad(waist_bend_deg)
    ank = np.array([cx, ankle_y], dtype=np.float32)

    leg_len = 0.48 * H * (1.0 - 0.55 * knee_bend)
    u_leg = np.array([np.sin(th), -np.cos(th)], dtype=np.float32)
    n_leg = np.array([np.cos(th), np.sin(th)], dtype=np.float32)
    hip = ank + u_leg * leg_len
    knee = ank + 0.5 * u_leg * leg_len + n_leg * (knee_bend * 22.0)

    u_tor = np.array([np.sin(th + wb), -np.cos(th + wb)], dtype=np.float32)
    n_tor = np.array([np.cos(th + wb), np.sin(th + wb)], dtype=np.float32)
    sh = hip + u_tor * (0.33 * H)
    hd = sh + u_tor * (0.14 * H)

    wrist_drop = np.array([0.0, arm_reach_down * 0.35 * H], dtype=np.float32)

    kpts = np.zeros((17, 3), dtype=np.float32)
    kpts[:, 2] = conf
    pts = {
        0: hd + n_tor * 4,
        1: hd + u_tor * 3 + n_tor * 5,
        2: hd + u_tor * 3 + n_tor * 3,
        3: hd - n_tor * 2,
        4: hd - n_tor * 3,
        5: sh + n_tor * 10,
        6: sh - n_tor * 10,
        7: 0.5 * (sh + hip) + n_tor * 12 + 0.5 * wrist_drop,
        8: 0.5 * (sh + hip) - n_tor * 12 + 0.5 * wrist_drop,
        9: hip + n_tor * 12 + wrist_drop,
        10: hip - n_tor * 10 + wrist_drop,
        11: hip + n_tor * 8,
        12: hip - n_tor * 8,
        13: knee + n_leg * 6,
        14: knee - n_leg * 6,
        15: ank + n_leg * 5,
        16: ank - n_leg * 5,
    }
    for i, p in pts.items():
        kpts[i, :2] = p

    if axial_scale_y != 1.0:
        # Foreshorten vertical extent toward ground plane (ankle_y)
        kpts[:, 1] = ankle_y - (ankle_y - kpts[:, 1]) * float(axial_scale_y)

    if jitter is not None:
        kpts[:, :2] += jitter.astype(np.float32)

    return kpts


def bbox_from_kpts(kpts: np.ndarray, pad: float = 10.0) -> np.ndarray:
    x, y = kpts[:, 0], kpts[:, 1]
    return np.array(
        [x.min() - pad, y.min() - pad, x.max() + pad, y.max() + pad],
        dtype=np.float32,
    )


def run_single_person_sequence(
    tracker: MultiPersonFallTracker,
    kpts_seq: list[np.ndarray],
    person_id: int = 1,
    fps: float = 30.0,
) -> dict:
    """Feed a per-frame keypoint sequence through `MultiPersonFallTracker`."""
    events: list[FallConfirmationEvent] = []
    statuses: list[PersonStatus] = []
    probs: list[float] = []

    for f_idx, kpts in enumerate(kpts_seq, start=1):
        t_sec = f_idx / fps
        ui_items, frame_events = tracker.process_detections(
            track_ids=np.array([person_id], dtype=np.int64),
            bboxes_xyxy=bbox_from_kpts(kpts)[None, :],
            keypoints_batch=kpts[None, :, :],
            now_mono=t_sec,
            now_wall=1700000000.0 + t_sec,
        )
        events.extend(frame_events)
        if ui_items:
            statuses.append(ui_items[0].status)
            probs.append(ui_items[0].probability)

    return {
        "events": events,
        "statuses": statuses,
        "probs": probs,
        "max_prob": max(probs) if probs else 0.0,
        "track": tracker.tracks.get(person_id),
    }


def build_real_pixel_video(
    out_path: Path,
    mode: str,
    fps: float = 30.0,
) -> Path:
    """
    Build a deterministic real-pixel synthetic video using Ultralytics' bundled person crop
    so `FallDetectionEngine` executes real YOLOv11n-Pose + ByteTrack + ImprovedBiLSTM.

    Modes:
      - 'rapid_fall':    Standing -> rapid 0.53s fall to horizontal -> remains down
      - 'standing_walk': Person walks gently left-to-right upright (no fall)
      - 'slow_lie_down': Standing -> slow controlled 2.83s lie-down to horizontal
    """
    import ultralytics

    bus_path = Path(ultralytics.__file__).resolve().parent / "assets" / "bus.jpg"
    bus = cv2.imread(str(bus_path))
    assert bus is not None, f"Missing Ultralytics asset: {bus_path}"

    person_crop = bus[360:930, 195:430].copy()
    ph, pw = person_crop.shape[:2]
    W, H = 960, 720
    bg_val = (185, 185, 185)

    vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    assert vw.isOpened(), f"Failed to open VideoWriter at {out_path}"

    if mode in ("rapid_fall", "slow_lie_down"):
        base = np.full((H, W, 3), bg_val[0], dtype=np.uint8)
        x0, y0 = 180, 110
        base[y0 : y0 + ph, x0 : x0 + pw] = person_crop
        pivot = (float(x0 + pw // 2), float(y0 + ph - 25))

        if mode == "rapid_fall":
            total_frames, start_f, dur_f, exp = 110, 45.0, 16.0, 1.35
        else:
            total_frames, start_f, dur_f, exp = 155, 40.0, 85.0, 1.0

        for f in range(total_frames):
            prog = float(np.clip((f - start_f) / dur_f, 0.0, 1.0) ** exp)
            M = cv2.getRotationMatrix2D(pivot, -84.0 * prog, 1.0)
            vw.write(cv2.warpAffine(base, M, (W, H), borderValue=bg_val))
    elif mode == "standing_walk":
        total_frames = 100
        y0 = 110
        for f in range(total_frames):
            canvas = np.full((H, W, 3), bg_val[0], dtype=np.uint8)
            x0 = int(120 + (f / total_frames) * 320)
            bob = int(round(4.0 * np.sin(f * 0.35)))
            canvas[y0 + bob : y0 + bob + ph, x0 : x0 + pw] = person_crop
            vw.write(canvas)
    else:
        vw.release()
        raise ValueError(f"Unsupported video mode: {mode}")

    vw.release()
    return out_path


@pytest.fixture(scope="session")
def classifier() -> FallBiLSTMClassifier:
    """Load the trained ImprovedBiLSTM v2 checkpoint once per pytest session."""
    return FallBiLSTMClassifier(ROOT_DIR / "fall_bilstm_v2.pt", device="cpu")


@pytest.fixture
def system_config() -> SystemConfig:
    """Fresh SystemConfig instance per test."""
    return SystemConfig()


@pytest.fixture
def tracker(
    classifier: FallBiLSTMClassifier, system_config: SystemConfig
) -> MultiPersonFallTracker:
    """Fresh MultiPersonFallTracker backed by the real trained BiLSTM."""
    return MultiPersonFallTracker(
        classifier=classifier,
        pose_cfg=system_config.pose,
        bilstm_cfg=system_config.bilstm,
        anti_adl_cfg=system_config.anti_adl,
    )
