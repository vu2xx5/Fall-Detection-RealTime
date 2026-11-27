"""
Automated end-to-end verification suite for the Real-Time Fall Detection System.

Verifies:
  1. Exact metadata & state_dict reconstruction from `fall_bilstm_v2.pt`.
  2. Bit-exact parity of `normalize_frame` (52-dim) and `build_features` (108-dim)
     against the original Colab training notebook implementation.
  3. Multi-person independent strided windows & Anti-ADL kinematic false-positive
     suppression (true rapid fall vs slow lying down, sitting, bending, crouching,
     and <0.20 confidence heavy occlusion).
  4. Asynchronous background-thread Telegram dispatching, JPEG snapshot encoding,
     and strict 60-second per-person cooldown.
  5. Full `FallDetectionEngine` video file pipeline with `yolo11n-pose.pt` + OpenCV overlay.
"""

from __future__ import annotations

import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from anti_adl import MultiPersonFallTracker, PersonStatus
from config import SystemConfig, TelegramConfig
from features import build_features, normalize_frame, standardize_features
from main import FallDetectionEngine
from model import EXPECTED_FEATURE_SCHEMA, FallBiLSTMClassifier
from telegram_alert import TelegramAlertService


# --- Verbatim notebook reference implementations for parity testing ---
def _notebook_normalize_frame(kpts: np.ndarray) -> np.ndarray:
    out = np.zeros(52, dtype=np.float32)
    kpts = np.asarray(kpts, dtype=np.float32).reshape(-1, 3)[:17]
    if len(kpts) != 17:
        return out
    x, y, c = kpts.T
    valid = (c >= 0.20) & (x > 0) & (y > 0)
    if valid.sum() < 2:
        return out
    xmin, xmax = x[valid].min(), x[valid].max()
    ymin, ymax = y[valid].min(), y[valid].max()
    w, h = max(xmax - xmin, 1e-5), max(ymax - ymin, 1e-5)
    xy = np.stack(
        [
            np.where(valid, np.clip((x - xmin) / w, 0, 1), 0),
            np.where(valid, np.clip((y - ymin) / h, 0, 1), 0),
        ],
        axis=1,
    )
    out[:51] = np.stack([xy[:, 0], xy[:, 1], np.where(valid, c, 0)], axis=1).ravel()
    out[51] = np.clip(w / h, 0, 5)
    return out


def _notebook_build_features(raw: np.ndarray) -> np.ndarray:
    raw = np.asarray(raw, np.float32)
    n, t, _ = raw.shape
    a = raw[..., :51].reshape(n, t, 17, 3)
    xy, conf = a[..., :2], a[..., 2]
    mask = (conf >= 0.20).astype(np.float32)
    vel = np.diff(xy, axis=1, prepend=xy[:, :1]).reshape(n, t, 34)
    shoulder = (xy[:, :, 5] + xy[:, :, 6]) / 2
    aspect = raw[..., 51:52]
    hip = (xy[:, :, 11] + xy[:, :, 12]) / 2
    dx = (shoulder[..., 0] - hip[..., 0]) * aspect[..., 0]
    dy = hip[..., 1] - shoulder[..., 1]
    ok = mask[:, :, [5, 6, 11, 12]].min(axis=2)
    torso_angle = np.arctan2(np.abs(dx), dy) * ok
    visible = mask.mean(axis=2, keepdims=True)
    mean_conf = (conf * mask).sum(axis=2, keepdims=True) / np.maximum(
        mask.sum(axis=2, keepdims=True), 1
    )
    dangle = np.diff(torso_angle, axis=1, prepend=torso_angle[:, :1])[..., None]
    daspect = np.diff(aspect[..., 0], axis=1, prepend=aspect[:, :1, 0])[..., None]
    return np.concatenate(
        [
            xy.reshape(n, t, 34),
            conf,
            mask,
            aspect,
            vel,
            visible,
            mean_conf,
            torso_angle[..., None],
            dangle,
            daspect,
        ],
        axis=-1,
    ).astype(np.float32)


def make_side_pose(
    tilt_deg: float = 0.0,
    knee_bend: float = 0.0,
    waist_bend_deg: float = 0.0,
    conf: float = 0.92,
    cx: float = 300.0,
) -> np.ndarray:
    """Generate realistic 17-keypoint COCO skeleton in pixel space."""
    H = 200.0
    th = np.deg2rad(tilt_deg)
    wb = np.deg2rad(waist_bend_deg)
    ank = np.array([cx, 400.0], dtype=np.float32)

    leg_len = 0.48 * H * (1.0 - 0.55 * knee_bend)
    u_leg = np.array([np.sin(th), -np.cos(th)], dtype=np.float32)
    n_leg = np.array([np.cos(th), np.sin(th)], dtype=np.float32)
    hip = ank + u_leg * leg_len
    knee = ank + 0.5 * u_leg * leg_len + n_leg * (knee_bend * 18.0)

    u_tor = np.array([np.sin(th + wb), -np.cos(th + wb)], dtype=np.float32)
    n_tor = np.array([np.cos(th + wb), np.sin(th + wb)], dtype=np.float32)
    sh = hip + u_tor * (0.33 * H)
    hd = sh + u_tor * (0.14 * H)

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
        7: 0.5 * (sh + hip) + n_tor * 12,
        8: 0.5 * (sh + hip) - n_tor * 12,
        9: hip + n_tor * 12,
        10: hip - n_tor * 10,
        11: hip + n_tor * 8,
        12: hip - n_tor * 8,
        13: knee + n_leg * 6,
        14: knee - n_leg * 6,
        15: ank + n_leg * 5,
        16: ank - n_leg * 5,
    }
    for i, p in pts.items():
        kpts[i, :2] = p
    return kpts


def bbox_from_kpts(kpts: np.ndarray) -> np.ndarray:
    x, y = kpts[:, 0], kpts[:, 1]
    return np.array([x.min() - 10, y.min() - 10, x.max() + 10, y.max() + 10], dtype=np.float32)


def test_1_checkpoint_metadata() -> FallBiLSTMClassifier:
    print("[1/5] Testing checkpoint loading & metadata extraction...")
    clf = FallBiLSTMClassifier(ROOT_DIR / "fall_bilstm_v2.pt", device="auto")
    m = clf.meta
    assert m.seq_len == 30, f"Expected seq_len=30, got {m.seq_len}"
    assert m.frame_stride == 2, f"Expected frame_stride=2, got {m.frame_stride}"
    assert m.raw_dim == 52, f"Expected raw_dim=52, got {m.raw_dim}"
    assert m.feature_dim == 108, f"Expected feature_dim=108, got {m.feature_dim}"
    assert abs(m.threshold - 0.458114) < 1e-4, f"Unexpected threshold {m.threshold}"
    assert m.pose_model == "yolo11n-pose.pt", f"Unexpected pose_model {m.pose_model}"
    assert m.feature_schema == EXPECTED_FEATURE_SCHEMA
    assert m.cfg["hidden"] == 96 and abs(m.cfg["dropout"] - 0.35) < 1e-6
    assert m.mean.shape == (108,) and m.std.shape == (108,)
    print(
        f"      OK | threshold={m.threshold:.4f}, seq_len={m.seq_len}, "
        f"stride={m.frame_stride}, device={clf.device}"
    )
    return clf


def test_2_notebook_feature_parity(clf: FallBiLSTMClassifier) -> None:
    print("[2/5] Testing bit-for-bit parity of normalize_frame & build_features...")
    rng = np.random.default_rng(42)
    raw_ref_batches, raw_our_batches = [], []
    for _ in range(25):
        seq_ref, seq_our = [], []
        for _t in range(30):
            kpts = np.column_stack(
                [
                    rng.uniform(50, 580, size=17),
                    rng.uniform(40, 440, size=17),
                    rng.uniform(0.0, 1.0, size=17),  # includes <0.20 occlusion keypoints
                ]
            ).astype(np.float32)
            r_ref = _notebook_normalize_frame(kpts)
            r_our = normalize_frame(kpts)
            np.testing.assert_allclose(r_our, r_ref, rtol=1e-6, atol=1e-6)
            seq_ref.append(r_ref)
            seq_our.append(r_our)
        raw_ref_batches.append(np.stack(seq_ref))
        raw_our_batches.append(np.stack(seq_our))

    raw_ref_np = np.stack(raw_ref_batches)
    raw_our_np = np.stack(raw_our_batches)
    feat_ref = _notebook_build_features(raw_ref_np)
    feat_our = build_features(raw_our_np)
    max_diff = float(np.max(np.abs(feat_our - feat_ref)))
    assert max_diff < 1e-6, f"Feature mismatch max_diff={max_diff}"

    std_x = standardize_features(feat_our[:4], clf.meta.mean, clf.meta.std)
    probs = clf.predict_standardized_batch(std_x)
    assert probs.shape == (4,) and np.all((probs >= 0.0) & (probs <= 1.0))
    print(f"      OK | max_abs_diff={max_diff:.2e} across (25, 30, 108) windows")


def test_3_anti_adl_and_multiperson(clf: FallBiLSTMClassifier) -> None:
    print("[3/5] Testing Multi-Person Tracking & Kinematic Anti-ADL Filter...")
    cfg = SystemConfig()
    tracker = MultiPersonFallTracker(clf, cfg.pose, cfg.bilstm, cfg.anti_adl)

    # Simulate 160 raw frames at 30 FPS (80 strided steps = 5.3s):
    # - Person #1: sits down on a chair, then crouches (ADL -> MUST NOT trigger)
    # - Person #2: stands, experiences a rapid fall at raw frames 50..68, stays horizontal,
    #              then recovers upright after 4.5s (TRUE FALL -> MUST confirm once & recover)
    # - Person #3: lies down SLOWLY over 66 raw frames (~2.2s, raw BiLSTM=0.99 -> MUST BE SUPPRESSED)
    # - Person #4: bends over deeply to touch floor & stands up, plus heavy occlusion (<0.20 conf)
    confirmed_by_id: dict[int, int] = {1: 0, 2: 0, 3: 0, 4: 0}
    occluded_seen_p4 = False
    slow_suppressed_seen_p3 = False

    for f_idx in range(1, 240):
        t_sec = f_idx / 30.0
        s_step = f_idx / 2.0

        # Person 1: Sit on chair -> crouch
        kb1 = float(np.clip((s_step - 15.0) / 10.0, 0.0, 1.1))
        k1 = make_side_pose(knee_bend=kb1, waist_bend_deg=15.0 * min(kb1, 1.0), cx=120.0)

        # Person 2: Rapid fall at s_step 25..34 (0.6s), lies horizontal until s_step=105, then stands up
        if s_step < 105:
            fall_prog = float(np.clip((s_step - 25.0) / 9.0, 0.0, 1.0) ** 1.4)
            k2 = make_side_pose(tilt_deg=85.0 * fall_prog, cx=320.0)
        else:
            k2 = make_side_pose(tilt_deg=0.0, cx=320.0)

        # Person 3: Slow controlled lie-down over 34 strided steps (~2.27s)
        slow_prog = float(np.clip((s_step - 15.0) / 34.0, 0.0, 1.0))
        k3 = make_side_pose(tilt_deg=85.0 * slow_prog, cx=480.0)

        # Person 4: Waist bend (s_step 20..42), then heavy camera occlusion (conf=0.10 < 0.20) at s_step 45..60
        if 45.0 <= s_step <= 60.0:
            k4 = make_side_pose(tilt_deg=45.0, conf=0.10, cx=560.0)
        else:
            bend_p = float(np.sin(np.pi * np.clip((s_step - 20.0) / 22.0, 0.0, 1.0)))
            k4 = make_side_pose(waist_bend_deg=80.0 * bend_p, cx=560.0)

        ids = np.array([1, 2, 3, 4], dtype=np.int64)
        kpts_batch = np.stack([k1, k2, k3, k4], axis=0)
        bboxes = np.stack([bbox_from_kpts(k) for k in kpts_batch], axis=0)

        ui_items, events = tracker.process_detections(
            track_ids=ids,
            bboxes_xyxy=bboxes,
            keypoints_batch=kpts_batch,
            now_mono=t_sec,
            now_wall=1700000000.0 + t_sec,
        )
        for ev in events:
            confirmed_by_id[ev.person_id] += 1

        st_map = {u.person_id: u.status for u in ui_items}
        if st_map[4] == PersonStatus.OCCLUDED:
            occluded_seen_p4 = True
        if st_map[3] == PersonStatus.ADL_SUPPRESSED:
            slow_suppressed_seen_p3 = True

    assert confirmed_by_id[2] == 1, f"Expected Person #2 rapid fall confirmed once, got {confirmed_by_id[2]}"
    assert confirmed_by_id[1] == 0, f"False positive on sitting/crouching Person #1: {confirmed_by_id[1]}"
    assert confirmed_by_id[3] == 0, f"False positive on slow lie-down Person #3: {confirmed_by_id[3]}"
    assert confirmed_by_id[4] == 0, f"False positive on bending/occluded Person #4: {confirmed_by_id[4]}"
    assert slow_suppressed_seen_p3, "Expected Person #3 slow lie-down to be caught by ADL_SUPPRESSED"
    assert occluded_seen_p4, "Expected Person #4 <0.20 conf frames to be marked OCCLUDED"
    assert tracker.tracks[2].status == PersonStatus.NORMAL, "Expected Person #2 to reset to NORMAL after recovery"
    print(
        "      OK | Rapid fall confirmed=1 | Sit/Crouch FP=0 | Slow-lie FP=0 "
        "(ADL_SUPPRESSED verified) | Bend/Occluded FP=0 | Recovery verified"
    )


def test_4_telegram_async_and_cooldown() -> None:
    print("[4/5] Testing Async Background Telegram Alerts & 60s Per-Person Cooldown...")
    captured_calls: list[dict] = []

    def fake_post(url, data=None, files=None, timeout=None):
        captured_calls.append(
            {
                "thread": threading.current_thread().name,
                "url": url,
                "data": data,
                "photo_bytes": files["photo"][1],
                "timeout": timeout,
            }
        )
        resp = MagicMock()
        resp.status_code = 200
        resp.text = '{"ok":true}'
        return resp

    with tempfile.TemporaryDirectory() as tmpdir:
        t_cfg = TelegramConfig(
            bot_token="123456:TEST_BOT_TOKEN",
            chat_id="-100987654321",
            enabled=True,
            cooldown_seconds=60.0,
            save_snapshots_dir=tmpdir,
        )
        dummy_img = np.full((360, 640, 3), 40, dtype=np.uint8)
        cv2.putText(dummy_img, "FALL SNAPSHOT", (40, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

        with patch("telegram_alert.requests.post", side_effect=fake_post):
            svc = TelegramAlertService(t_cfg)
            # 1. Person #10 at t=100s -> should send
            assert svc.trigger_alert(dummy_img, person_id=10, confidence=0.912, now_mono=100.0) is True
            # 2. Person #10 at t=125s (+25s < 60s) -> must be suppressed by cooldown
            assert svc.trigger_alert(dummy_img, person_id=10, confidence=0.940, now_mono=125.0) is False
            # 3. Person #11 at t=125s -> independent cooldown, should send immediately!
            assert svc.trigger_alert(dummy_img, person_id=11, confidence=0.875, now_mono=125.0) is True
            # 4. Person #10 at t=160.5s (+60.5s >= 60s) -> cooldown expired, should send!
            assert svc.trigger_alert(dummy_img, person_id=10, confidence=0.955, now_mono=160.5) is True

            svc.close(drain_timeout=5.0)

        assert len(captured_calls) == 3, f"Expected 3 delivered HTTP alerts, got {len(captured_calls)}"
        for call in captured_calls:
            assert call["thread"] == "TelegramAlertWorker", f"Ran on wrong thread: {call['thread']}"
            decoded = cv2.imdecode(np.frombuffer(call["photo_bytes"], np.uint8), cv2.IMREAD_COLOR)
            assert decoded is not None and decoded.shape == (360, 640, 3)
            assert "FALL DETECTED" in call["data"]["caption"]
            assert "Person ID:" in call["data"]["caption"]
            assert "Confidence:" in call["data"]["caption"]
            assert "Timestamp:" in call["data"]["caption"]

    print("      OK | Background worker thread, JPEG snapshot, & 60s per-person cooldown verified")


def test_5_full_engine_smoke() -> None:
    print("[5/5] Testing Full End-to-End Video Engine (Real-Pixel YOLOv11n-Pose + BiLSTM + Anti-ADL)...")
    import ultralytics

    assets_dir = Path(ultralytics.__file__).resolve().parent / "assets"
    bus = cv2.imread(str(assets_dir / "bus.jpg"))
    assert bus is not None, "Could not load ultralytics asset bus.jpg"
    person_crop = bus[360:930, 195:430].copy()
    ph, pw = person_crop.shape[:2]
    W, H = 960, 720
    base = np.full((H, W, 3), 185, dtype=np.uint8)
    x0, y0 = 180, 110
    base[y0 : y0 + ph, x0 : x0 + pw] = person_crop
    pivot = (float(x0 + pw // 2), float(y0 + ph - 25))

    def _build_rot_video(path: Path, total_frames: int, start_f: float, dur_f: float, exp: float = 1.0) -> None:
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (W, H))
        for f in range(total_frames):
            prog = float(np.clip((f - start_f) / dur_f, 0.0, 1.0) ** exp)
            M = cv2.getRotationMatrix2D(pivot, -84.0 * prog, 1.0)
            vw.write(cv2.warpAffine(base, M, (W, H), borderValue=(185, 185, 185)))
        vw.release()

    with tempfile.TemporaryDirectory() as tmpdir:
        fast_mp4 = Path(tmpdir) / "real_fast_fall.mp4"
        slow_mp4 = Path(tmpdir) / "real_slow_liedown.mp4"
        out_mp4 = Path(tmpdir) / "annotated_output.mp4"

        # A) Rapid fall (16 frames = 0.53s) -> MUST confirm 1 fall and queue 1 Telegram alert
        _build_rot_video(fast_mp4, total_frames=110, start_f=45.0, dur_f=16.0, exp=1.35)
        sent = []

        def mock_post(url, data=None, files=None, timeout=None):
            sent.append(data["caption"])
            r = MagicMock()
            r.status_code = 200
            r.text = '{"ok":true}'
            return r

        cfg_fast = SystemConfig(source=str(fast_mp4))
        cfg_fast.display.show_window = False
        cfg_fast.display.save_output_path = str(out_mp4)
        cfg_fast.telegram.enabled = True
        cfg_fast.telegram.bot_token = "999999:E2E_TEST"
        cfg_fast.telegram.chat_id = "123456"
        cfg_fast.telegram.save_snapshots_dir = str(Path(tmpdir) / "snaps")

        with patch("telegram_alert.requests.post", side_effect=mock_post):
            res_fast = FallDetectionEngine(cfg_fast).run()

        assert res_fast["falls_confirmed"] == 1, f"Expected 1 real-pixel fall, got {res_fast}"
        assert len(sent) == 1, f"Expected 1 Telegram alert, got {len(sent)}"
        assert out_mp4.exists() and out_mp4.stat().st_size > 10000

        # B) Slow controlled lying down (85 frames = 2.83s) -> MUST be suppressed (0 falls)
        _build_rot_video(slow_mp4, total_frames=155, start_f=40.0, dur_f=85.0, exp=1.0)
        cfg_slow = SystemConfig(source=str(slow_mp4))
        cfg_slow.display.show_window = False
        cfg_slow.telegram.enabled = False
        res_slow = FallDetectionEngine(cfg_slow).run()
        assert res_slow["falls_confirmed"] == 0, f"Expected 0 falls on slow lie-down, got {res_slow}"

    print(
        f"      OK | Real-pixel rapid fall confirmed={res_fast['falls_confirmed']} "
        f"(Telegram=1) | Real-pixel slow lie-down FP={res_slow['falls_confirmed']}"
    )


if __name__ == "__main__":
    clf_instance = test_1_checkpoint_metadata()
    test_2_notebook_feature_parity(clf_instance)
    test_3_anti_adl_and_multiperson(clf_instance)
    test_4_telegram_async_and_cooldown()
    test_5_full_engine_smoke()
    print("\nALL 5 VERIFICATION SUITES PASSED SUCCESSFULLY!")
