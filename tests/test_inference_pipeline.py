"""
1. End-to-end inference tests on sample keypoint sequences and real-pixel videos
   (covering true fall and no-fall scenarios, multi-person isolation, and ID-switch relinking).
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from anti_adl import MultiPersonFallTracker, PersonStatus
from config import SystemConfig
from features import build_features, normalize_frame, standardize_features
from main import FallDetectionEngine
from model import EXPECTED_FEATURE_SCHEMA, FallBiLSTMClassifier

from conftest import (
    StubBiLSTMClassifier,
    bbox_from_kpts,
    build_real_pixel_video,
    make_pose,
    run_single_person_sequence,
)


def test_checkpoint_metadata_and_model_parameters(classifier: FallBiLSTMClassifier) -> None:
    meta = classifier.meta
    assert meta.seq_len == 30
    assert meta.frame_stride == 2
    assert meta.raw_dim == 52
    assert meta.feature_dim == 108
    assert meta.pose_model == "yolo11n-pose.pt"
    assert meta.feature_schema == EXPECTED_FEATURE_SCHEMA
    assert abs(meta.threshold - 0.458114) < 1e-4
    assert meta.mean.shape == (108,)
    assert meta.std.shape == (108,)
    assert np.all(meta.std > 0)
    assert sum(p.numel() for p in classifier.model.parameters()) == 432034


def test_feature_engineering_invariance_and_bounds(classifier: FallBiLSTMClassifier) -> None:
    # Empty / too few valid keypoints -> zero 52-dim vector
    invalid_kpts = np.zeros((17, 3), dtype=np.float32)
    invalid_kpts[0] = [100.0, 100.0, 0.90]  # only 1 valid keypoint (< 2)
    assert np.all(normalize_frame(invalid_kpts) == 0.0)

    # Translation & uniform scale invariance of normalize_frame
    base = make_pose(tilt_deg=10.0, cx=250.0, ankle_y=400.0)
    shifted = base.copy()
    shifted[:, 0] += 180.0
    shifted[:, 1] -= 45.0
    np.testing.assert_allclose(normalize_frame(base), normalize_frame(shifted), atol=1e-5)

    # build_features outputs exact (N, 30, 108) and bounded probabilities
    seq = np.stack([normalize_frame(make_pose(tilt_deg=i * 2.5)) for i in range(30)], axis=0)
    feats = build_features(seq[None, ...])
    assert feats.shape == (1, 30, 108)
    assert np.all(np.isfinite(feats))

    std_x = standardize_features(feats, classifier.meta.mean, classifier.meta.std)
    probs = classifier.predict_standardized_batch(std_x)
    assert probs.shape == (1,)
    assert 0.0 <= float(probs[0]) <= 1.0

    # Empty batch edge case
    empty_probs = classifier.predict_standardized_batch(np.empty((0, 30, 108), dtype=np.float32))
    assert empty_probs.shape == (0,)


@pytest.mark.parametrize("fall_duration_steps,fall_dir", [(9.0, 1.0), (11.0, -1.0)])
def test_keypoint_true_rapid_fall_confirmed_and_recovers(
    tracker: MultiPersonFallTracker,
    fall_duration_steps: float,
    fall_dir: float,
) -> None:
    """A rapid fall (left or right) must trigger exactly 1 confirmed fall and reset upon standing up."""
    seq: list[np.ndarray] = []
    for f_idx in range(1, 250):
        s_step = f_idx / 2.0
        if s_step < 105.0:
            prog = float(np.clip((s_step - 25.0) / fall_duration_steps, 0.0, 1.0) ** 1.4)
            kpts = make_pose(tilt_deg=fall_dir * 85.0 * prog, cx=320.0)
        else:
            # Person stands back up cleanly after staying down > 4s
            kpts = make_pose(tilt_deg=0.0, cx=320.0)
        seq.append(kpts)

    res = run_single_person_sequence(tracker, seq, person_id=1)
    assert len(res["events"]) == 1, f"Expected exactly 1 fall confirmation, got {len(res['events'])}"
    evt = res["events"][0]
    assert evt.person_id == 1
    assert evt.confidence >= tracker.threshold
    assert PersonStatus.FALL_CONFIRMED in res["statuses"]
    assert res["track"] is not None
    assert res["track"].status == PersonStatus.NORMAL


def test_keypoint_true_axial_foreshortened_fall(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
) -> None:
    """
    A rapid axial fall directly toward/away from the camera foreshortens standing height
    to <= 55% while aspect rises >= 0.75; Anti-ADL foreshortened horizontal rule must confirm it.
    """
    stub_clf = StubBiLSTMClassifier(classifier, prob_fn=lambda step: 0.90 if step >= 22 else 0.05)
    tracker = MultiPersonFallTracker(
        classifier=stub_clf,
        pose_cfg=system_config.pose,
        bilstm_cfg=system_config.bilstm,
        anti_adl_cfg=system_config.anti_adl,
    )

    seq: list[np.ndarray] = []
    for f_idx in range(1, 140):
        s_step = f_idx / 2.0
        prog = float(np.clip((s_step - 24.0) / 8.0, 0.0, 1.0) ** 1.4)
        # Rapid height collapse + moderate torso tilt
        kpts = make_pose(
            tilt_deg=50.0 * prog,
            axial_scale_y=1.0 - 0.55 * prog,  # collapses to 45% standing height
            cx=320.0,
        )
        seq.append(kpts)

    res = run_single_person_sequence(tracker, seq, person_id=5)
    assert len(res["events"]) == 1, f"Expected axial foreshortened fall confirmed once, got {len(res['events'])}"


def test_keypoint_no_fall_standing_and_walking(tracker: MultiPersonFallTracker) -> None:
    """Normal standing and walking across camera view must produce zero fall alerts."""
    rng = np.random.default_rng(7)
    seq: list[np.ndarray] = []
    for f_idx in range(1, 180):
        cx = 160.0 + f_idx * 1.6
        sway = float(4.0 * np.sin(f_idx * 0.20))
        jitter = rng.normal(0.0, 0.8, size=(17, 2))
        kpts = make_pose(tilt_deg=sway, knee_bend=0.05 * abs(np.sin(f_idx * 0.25)), cx=cx, jitter=jitter)
        seq.append(kpts)

    res = run_single_person_sequence(tracker, seq, person_id=2)
    assert len(res["events"]) == 0, f"Unexpected false positive while walking: {res['events']}"
    assert PersonStatus.FALL_CONFIRMED not in res["statuses"]
    assert res["track"] is not None
    assert res["track"].status == PersonStatus.NORMAL


def test_multiperson_concurrent_inference_isolation(tracker: MultiPersonFallTracker) -> None:
    """
    Three people tracked simultaneously:
      - Person #1: walking upright (no fall)
      - Person #2: rapid fall (true fall)
      - Person #3: standing with mild sway (no fall)
    Only Person #2 must emit a FallConfirmationEvent.
    """
    confirmed_counts = {1: 0, 2: 0, 3: 0}
    for f_idx in range(1, 160):
        t_sec = f_idx / 30.0
        s_step = f_idx / 2.0

        k1 = make_pose(tilt_deg=3.0 * np.sin(f_idx * 0.15), cx=130.0 + f_idx * 0.8)
        prog2 = float(np.clip((s_step - 24.0) / 9.0, 0.0, 1.0) ** 1.4)
        k2 = make_pose(tilt_deg=85.0 * prog2, cx=360.0)
        k3 = make_pose(tilt_deg=2.0 * np.cos(f_idx * 0.10), cx=560.0)

        kpts_batch = np.stack([k1, k2, k3], axis=0)
        bboxes = np.stack([bbox_from_kpts(k) for k in kpts_batch], axis=0)
        _, events = tracker.process_detections(
            track_ids=np.array([1, 2, 3], dtype=np.int64),
            bboxes_xyxy=bboxes,
            keypoints_batch=kpts_batch,
            now_mono=t_sec,
            now_wall=1700000000.0 + t_sec,
        )
        for ev in events:
            confirmed_counts[ev.person_id] += 1

    assert confirmed_counts == {1: 0, 2: 1, 3: 0}


def test_bytetrack_id_switch_relink_preserves_fall_detection(tracker: MultiPersonFallTracker) -> None:
    """
    When ByteTrack switches a person's raw ID mid-fall (ID #7 -> ID #42) due to sudden bbox
    aspect inversion, MultiPersonFallTracker must relink the track and keep canonical person_id=7.
    """
    events_all = []
    for f_idx in range(1, 150):
        t_sec = f_idx / 30.0
        s_step = f_idx / 2.0
        prog = float(np.clip((s_step - 24.0) / 9.0, 0.0, 1.0) ** 1.4)
        kpts = make_pose(tilt_deg=85.0 * prog, cx=320.0)

        # Simulate tracker ID switch right after impact (frame 64 onward)
        raw_id = 7 if f_idx < 64 else 42
        _, events = tracker.process_detections(
            track_ids=np.array([raw_id], dtype=np.int64),
            bboxes_xyxy=bbox_from_kpts(kpts)[None, :],
            keypoints_batch=kpts[None, :, :],
            now_mono=t_sec,
            now_wall=1700000000.0 + t_sec,
        )
        events_all.extend(events)

    assert len(events_all) == 1, f"Expected 1 fall confirmed despite ID switch, got {len(events_all)}"
    assert events_all[0].person_id == 7, f"Expected canonical ID #7 after relink, got #{events_all[0].person_id}"


def test_end_to_end_video_true_fall_and_no_fall(tmp_path: Path) -> None:
    """Full FallDetectionEngine test (real YOLOv11n-Pose + ByteTrack + ImprovedBiLSTM + Anti-ADL)."""
    fall_video = build_real_pixel_video(tmp_path / "rapid_fall.mp4", mode="rapid_fall")
    walk_video = build_real_pixel_video(tmp_path / "standing_walk.mp4", mode="standing_walk")
    annotated_out = tmp_path / "fall_annotated.mp4"

    sent_captions: list[str] = []

    def fake_post(url, data=None, files=None, timeout=None):
        sent_captions.append(data["caption"])
        resp = MagicMock()
        resp.status_code = 200
        resp.text = '{"ok":true}'
        return resp

    # 1. True rapid fall video -> must confirm 1 fall and dispatch 1 Telegram alert
    cfg_fall = SystemConfig(source=str(fall_video), device="cpu")
    cfg_fall.display.show_window = False
    cfg_fall.display.save_output_path = str(annotated_out)
    cfg_fall.telegram.enabled = True
    cfg_fall.telegram.bot_token = "111111:MOCK_TOKEN"
    cfg_fall.telegram.chat_id = "999999"
    cfg_fall.telegram.save_snapshots_dir = str(tmp_path / "snaps")

    with patch("telegram_alert.requests.post", side_effect=fake_post):
        res_fall = FallDetectionEngine(cfg_fall).run()

    assert res_fall["falls_confirmed"] == 1, f"Expected 1 fall on rapid_fall.mp4, got {res_fall}"
    assert res_fall["alerts_queued"] == 1
    assert len(sent_captions) == 1
    assert "FALL DETECTED" in sent_captions[0]
    assert annotated_out.exists() and annotated_out.stat().st_size > 10_000

    # 2. Upright walking video -> must trigger 0 falls and 0 alerts
    cfg_walk = SystemConfig(source=str(walk_video), device="cpu")
    cfg_walk.display.show_window = False
    cfg_walk.telegram.enabled = False
    res_walk = FallDetectionEngine(cfg_walk).run()

    assert res_walk["falls_confirmed"] == 0, f"Unexpected false positive on standing_walk.mp4: {res_walk}"
    assert res_walk["alerts_queued"] == 0
