"""
Comprehensive Pipeline, Runtime, Stream, Tracking, Telegram, Visualizer & Model Audit Suite.

Audit coverage:
  1. `stream_loader.py` & `config.py`: URL credential redaction (special chars, query secrets,
     rtmps), reconnect lifecycle/exceptions, clean stop without hang, corrupt/0-size frames,
     OpenCV FPS/dimension anomalies (0/NaN/Inf/negative), local EOF vs live webcam drops,
     and `.env` loader edge cases.
  2. `telegram_alert.py` (and tracker ID relink interaction): 60s cooldown preservation across
     track ID relinking (both directions) & cross-person canonical ID reuse after GC,
     malformed credentials / token redaction / caption limits / HTTP 200 ok:false,
     HTTP 429 rate limits & cooldown rollback on transient failure, background worker survival,
     shutdown race safety, 5-person burst alerts, disk/path resilience, and invalid frame encoding.
  3. `main.py` & `bytetrack_fall.yaml`: YOLO model selection & `--yolo-weights` resolution,
     CLI validation, `_extract_tracked_poses` malformed/mismatched/NaN inputs, 0 detections,
     25-person batch stress, duplicate raw track IDs, 24/7 memory pruning, frame timing
     (offline video wall-clock independence at 5/30/42/60 FPS + 60s video-time cooldown +
     <4 FPS kinematics cliff), headless GUI error cleanup (`alerter.close()`), and alert JPEG HUD.
  4. `visualizer.py`: zero/negative/inverted/off-screen bboxes, NaN/Inf/int32-overflow/bad-shape
     keypoints, long/empty labels, NaN threshold, all PersonStatus values, 0-size & 1x1 frames.
  5. `model.py` & `config.py`: `fall_bilstm_v2.pt` metadata parity, CPU/MPS consistency,
     all-zero/NaN/Inf/2D single-window inference, `torch.load` pickle RCE safety, and
     corrupt checkpoint / override validation.
"""

from __future__ import annotations

import logging
import os
import pickle
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
import requests
import torch
import yaml

import config as config_mod
from anti_adl import MultiPersonFallTracker, PersonRenderInfo, PersonStatus
from config import (
    DEFAULT_MODEL_PROFILE,
    LEGACY_V2_CHECKPOINT_PATH,
    PROJECT_DIR,
    SystemConfig,
    TelegramConfig,
    _load_dotenv,
    resolve_default_checkpoint,
)
from main import FallDetectionEngine, parse_args
from model import FallBiLSTMClassifier, resolve_device
from stream_loader import VideoStreamReader, redact_url_credentials
from telegram_alert import TelegramAlertService
from visualizer import draw_person_skeleton, render_frame_overlay

from conftest import (
    StubBiLSTMClassifier,
    bbox_from_kpts,
    make_pose,
    run_single_person_sequence,
)


# ---------------------------------------------------------------------------
# Helpers & Safe Pickle Probe
# ---------------------------------------------------------------------------

_PICKLE_PROBE_EXECUTED: list[bool] = []


def _record_pickle_execution() -> dict:
    _PICKLE_PROBE_EXECUTED.append(True)
    return {}


class _BenignPickleExploit:
    """Harmless pickle payload that records whether arbitrary code ran during torch.load."""

    def __reduce__(self):
        return (_record_pickle_execution, ())


def _dummy_bgr(h: int = 240, w: int = 320, val: int = 40) -> np.ndarray:
    return np.full((h, w, 3), val, dtype=np.uint8)


def _mock_cap(
    fps: float = 30.0,
    width: float = 640.0,
    height: float = 480.0,
    is_opened: bool = True,
) -> MagicMock:
    cap = MagicMock()
    cap.isOpened.return_value = is_opened
    cap.get.side_effect = lambda prop: {
        cv2.CAP_PROP_FPS: fps,
        cv2.CAP_PROP_FRAME_WIDTH: width,
        cv2.CAP_PROP_FRAME_HEIGHT: height,
    }.get(prop, 0.0)
    return cap


def _make_tg_cfg(tmp_path: Path | None = None, **overrides) -> TelegramConfig:
    defaults = dict(
        bot_token="123456789:ABCDEF_mock_token_12345",
        chat_id="987654321",
        enabled=True,
        cooldown_seconds=60.0,
        request_timeout_seconds=5.0,
        max_queue_size=32,
        jpeg_quality=90,
        save_snapshots_dir=str(tmp_path / "alerts") if tmp_path is not None else None,
    )
    defaults.update(overrides)
    return TelegramConfig(**defaults)


def _make_engine_stub(
    cfg: SystemConfig,
    classifier: FallBiLSTMClassifier | StubBiLSTMClassifier,
    yolo_mock: MagicMock | None = None,
) -> FallDetectionEngine:
    """Construct FallDetectionEngine without loading real YOLO weights on disk."""
    mock_yolo_cls = MagicMock(return_value=yolo_mock or MagicMock())
    with (
        patch("main.FallBiLSTMClassifier", return_value=classifier),
        patch("main.YOLO", mock_yolo_cls),
    ):
        return FallDetectionEngine(cfg)


# ===========================================================================
# 1. STREAM_LOADER.PY & CONFIG.PY AUDIT
# ===========================================================================


@pytest.mark.parametrize(
    ("raw_url", "secret"),
    [
        ("rtsp://admin:pass?123@192.168.1.10:554/stream1", "pass?123"),
        ("rtsp://admin:pass#123@192.168.1.10:554/stream1", "pass#123"),
        ("rtsp://admin:pass/123@192.168.1.10:554/stream1", "pass/123"),
        ("rtsp://192.168.1.10:554/stream1?user=admin&password=SecretQuery99", "SecretQuery99"),
        ("http://cam.local/live?token=TopSecretToken42", "TopSecretToken42"),
        ("https://cam.local/mjpeg?auth=BasicSecret77&fps=15", "BasicSecret77"),
        ("rtmps://streamuser:RtmpsSecret88@live.example.com/app", "RtmpsSecret88"),
    ],
    ids=[
        "password_with_question_mark",
        "password_with_hash",
        "password_with_slash",
        "rtsp_query_password",
        "http_query_token",
        "https_query_auth",
        "rtmps_userinfo",
    ],
)
def test_stream_url_redaction_covers_special_chars_query_secrets_and_rtmps(
    raw_url: str, secret: str
) -> None:
    """
    BUG-01 REPRO: Passwords with unencoded '?', '#', '/', query-string secrets, and rtmps://
    credentials leak in plaintext from redact_url_credentials() and SystemConfig.source_label.
    """
    redacted = str(redact_url_credentials(raw_url))
    label = SystemConfig(source=raw_url).source_label
    assert secret not in redacted, (
        f"CREDENTIAL LEAK in redact_url_credentials({raw_url!r}) -> {redacted!r}"
    )
    assert secret not in label, (
        f"CREDENTIAL LEAK in SystemConfig.source_label({raw_url!r}) -> {label!r}"
    )


def test_stream_url_redaction_safe_cases_pass() -> None:
    """Verify valid URLs with ':', '@', IPv6, and non-secret query params redact properly."""
    cases = [
        (
            "rtsp://admin:p:a:s:s@192.168.1.10:554/stream1",
            "rtsp://***@192.168.1.10:554/stream1",
        ),
        (
            "rtsp://admin:p@ss@192.168.1.10:554/stream1",
            "rtsp://***@192.168.1.10:554/stream1",
        ),
        (
            "rtsp://admin:pass@[fe80::1]:554/stream1",
            "rtsp://***@[fe80::1]:554/stream1",
        ),
        (
            "http://user:pw@cam.local:8080/video?channel=1",
            "http://***@cam.local:8080/video?channel=1",
        ),
        (
            "https://cam.local/live?email=ops@example.com",
            "https://cam.local/live?email=ops@example.com",
        ),
    ]
    for raw, expected in cases:
        assert redact_url_credentials(raw) == expected
        assert SystemConfig(source=raw).source_label == expected


@pytest.mark.parametrize("bad_fps", [0.0, -5.0, float("nan"), float("inf"), 1000.0])
def test_stream_loader_sanitizes_bad_fps_values(bad_fps: float) -> None:
    """OpenCV returning 0, negative, NaN, Inf, or >240 FPS falls back cleanly to 30.0."""
    cap = _mock_cap(fps=bad_fps, width=640.0, height=480.0)
    cap.read.return_value = (False, None)
    with patch("stream_loader.cv2.VideoCapture", return_value=cap):
        with VideoStreamReader("/tmp/mock.mp4") as reader:
            assert reader.fps == pytest.approx(30.0)


@pytest.mark.parametrize(
    ("bad_w", "bad_h"),
    [
        (float("nan"), 480.0),
        (640.0, float("inf")),
        (-1.0, -10.0),
    ],
    ids=["nan_width", "inf_height", "negative_dims"],
)
def test_stream_loader_sanitizes_nan_inf_negative_dimensions(
    bad_w: float, bad_h: float
) -> None:
    """
    BUG-02a REPRO: CAP_PROP_FRAME_WIDTH/HEIGHT returning NaN/Inf crashes __init__ (and leaks
    self._cap without release()), while negative values leave reader.width/height negative.
    """
    cap = _mock_cap(fps=30.0, width=bad_w, height=bad_h)
    cap.read.return_value = (False, None)
    with patch("stream_loader.cv2.VideoCapture", return_value=cap):
        with VideoStreamReader("/tmp/mock.mp4") as reader:
            assert reader.width > 0 and reader.height > 0, (
                f"Invalid stream dimensions accepted: {reader.width}x{reader.height}"
            )


def test_stream_loader_rejects_corrupt_zero_size_frame_local() -> None:
    """
    BUG-02b REPRO (local): OpenCV returning (True, empty_0x0_frame) must NOT be returned as a
    valid frame (which crashes YOLO/OpenCV downstream).
    """
    empty_frame = np.empty((0, 0, 3), dtype=np.uint8)
    cap_local = _mock_cap()
    cap_local.read.side_effect = [(True, empty_frame), (False, None)]
    with patch("stream_loader.cv2.VideoCapture", return_value=cap_local):
        with VideoStreamReader("/tmp/corrupt.mp4") as reader:
            ok, frame = reader.read()
            assert not (ok and frame is not None and frame.size == 0), (
                "CORRUPT FRAME BUG: VideoStreamReader.read() returned a 0-size local frame as valid!"
            )


def test_stream_loader_rejects_corrupt_zero_size_frame_rtsp() -> None:
    """
    BUG-02c REPRO (RTSP): RTSP grabber receiving 0-size corrupt frames must treat them as read
    failures and reconnect/terminate rather than publishing an empty array.
    """
    empty_frame = np.empty((0, 0, 3), dtype=np.uint8)
    cap_rtsp = _mock_cap()
    cap_rtsp.read.return_value = (True, empty_frame)
    with patch("stream_loader.cv2.VideoCapture", return_value=cap_rtsp):
        with VideoStreamReader(
            "rtsp://127.0.0.1:554/corrupt",
            reconnect_delay_seconds=0.005,
            max_reconnect_attempts=2,
        ) as reader:
            ok, frame = reader.read()
            assert ok is False and frame is None, (
                f"RTSP CORRUPT FRAME BUG: empty 0-size frame published as valid "
                f"(ok={ok}, shape={None if frame is None else frame.shape})!"
            )


def test_stream_loader_rtsp_survives_transient_cap_read_exception_and_recovers() -> None:
    """
    BUG-03 REPRO: A transient cv2.error raised by cap.read() in _rtsp_reader_loop kills the
    RTSPFrameGrabber thread on the first error instead of reconnecting up to max_reconnect_attempts.
    """
    good_frame = _dummy_bgr(120, 160, 99)
    cap1 = _mock_cap()
    cap1.read.side_effect = cv2.error("simulated transient ffmpeg decode error")
    cap2 = _mock_cap()
    cap2.read.return_value = (True, good_frame)

    caps = iter([cap1, cap2])
    with patch("stream_loader.cv2.VideoCapture", side_effect=lambda *a, **kw: next(caps, cap2)):
        with VideoStreamReader(
            "rtsp://127.0.0.1:554/flaky",
            reconnect_delay_seconds=0.01,
            max_reconnect_attempts=3,
        ) as reader:
            ok, frame = reader.read()
            assert ok is True and frame is not None and frame.shape == (120, 160, 3), (
                "RTSP THREAD CRASH BUG: transient cap.read() exception killed grabber instead of reconnecting!"
            )


def test_stream_loader_rtsp_clean_stop_without_hang_when_read_blocks() -> None:
    """release() must return promptly without hanging even if cap.read() is blocked on I/O."""
    unblock = threading.Event()
    entered_read = threading.Event()

    def blocking_read():
        entered_read.set()
        unblock.wait(timeout=10.0)
        return (False, None)

    cap = _mock_cap()
    cap.read.side_effect = blocking_read

    with patch("stream_loader.cv2.VideoCapture", return_value=cap):
        reader = VideoStreamReader(
            "rtsp://127.0.0.1:554/stalled",
            reconnect_delay_seconds=0.05,
            max_reconnect_attempts=2,
        )
        assert entered_read.wait(timeout=2.0)
        t0 = time.monotonic()
        reader.release()
        elapsed = time.monotonic() - t0
        reader.release()
        assert reader.read() == (False, None)
        unblock.set()
        if reader._thread is not None:
            reader._thread.join(timeout=2.0)

    assert elapsed < 3.5, f"release() hung for {elapsed:.2f}s"


def test_stream_loader_live_webcam_survives_single_dropped_frame() -> None:
    """
    BUG-04 REPRO: A live USB/AVFoundation webcam (source=0, is_live=True) dropping a single
    frame causes VideoStreamReader.read() to return (False, None) and exit the 24/7 app.
    """
    good_frame = _dummy_bgr(240, 320, 77)
    cap = _mock_cap()
    cap.read.side_effect = [
        (True, good_frame),
        (False, None),  # single transient camera glitch
        (True, good_frame),
    ]
    with patch("stream_loader.cv2.VideoCapture", return_value=cap):
        with VideoStreamReader(0, reconnect_delay_seconds=0.005, max_reconnect_attempts=3) as reader:
            assert reader.is_live is True
            ok1, f1 = reader.read()
            assert ok1 is True and f1 is not None
            ok2, f2 = reader.read()
            assert ok2 is True and f2 is not None, (
                "LIVE WEBCAM DROP BUG: single dropped webcam frame terminated 24/7 stream without retry!"
            )


def test_stream_loader_sanitizes_negative_and_nan_reconnect_delay() -> None:
    """
    BUG-05 REPRO: Passing negative or NaN reconnect_delay_seconds must be sanitized instead of
    storing NaN/negative values that busy-spin Event.wait().
    """
    cap = _mock_cap()
    cap.read.return_value = (False, None)
    with patch("stream_loader.cv2.VideoCapture", return_value=cap):
        with VideoStreamReader(
            "/tmp/mock.mp4", reconnect_delay_seconds=float("nan"), max_reconnect_attempts=1
        ) as r_nan:
            assert np.isfinite(r_nan.reconnect_delay) and r_nan.reconnect_delay >= 0.0, (
                f"Invalid NaN reconnect_delay stored: {r_nan.reconnect_delay}"
            )
        with VideoStreamReader(
            "/tmp/mock.mp4", reconnect_delay_seconds=-5.0, max_reconnect_attempts=1
        ) as r_neg:
            assert r_neg.reconnect_delay >= 0.0, (
                f"Negative reconnect_delay stored: {r_neg.reconnect_delay}"
            )


def test_config_load_dotenv_survives_non_utf8_bytes(tmp_path: Path) -> None:
    """
    BUG-17a REPRO: `_load_dotenv` crashes with uncaught UnicodeDecodeError on non-UTF8 `.env`.
    """
    bad_env = tmp_path / "bad.env"
    bad_env.write_bytes(b"\xff\xfeT\x00E\x00S\x00T\x00=\x001\x00")
    _load_dotenv(bad_env)


def test_config_load_dotenv_strips_export_and_inline_comments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    BUG-17b REPRO: `_load_dotenv` fails to strip `export ` prefixes and unquoted `# comments`.
    """
    good_env = tmp_path / "good.env"
    good_env.write_text(
        "export AUDIT_TEST_KEY_A=hello_world # inline comment\n"
        "AUDIT_TEST_KEY_B='quoted # not comment'\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("AUDIT_TEST_KEY_A", raising=False)
    monkeypatch.delenv("AUDIT_TEST_KEY_B", raising=False)
    _load_dotenv(good_env)
    assert os.environ.get("AUDIT_TEST_KEY_A") == "hello_world", (
        f"_load_dotenv failed to parse export/inline comment: got {os.environ.get('AUDIT_TEST_KEY_A')!r}"
    )
    assert os.environ.get("AUDIT_TEST_KEY_B") == "quoted # not comment"


# ===========================================================================
# 2. TELEGRAM_ALERT.PY & RELINK COOLDOWN AUDIT
# ===========================================================================


@pytest.mark.parametrize(
    ("initial_raw_id", "switched_raw_id"),
    [(1, 2), (2, 1)],
    ids=["id1_to_id2", "id2_to_id1"],
)
def test_telegram_cooldown_no_spam_across_track_id_relink_both_directions(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    tmp_path: Path,
    initial_raw_id: int,
    switched_raw_id: int,
) -> None:
    """
    Verify 60s Telegram cooldown does NOT spam duplicate alerts when Person #1 is relinked to
    raw ID #2 (or #2 -> #1) both while lying on floor and upon recovering & falling again < 60s.
    """
    tracker = MultiPersonFallTracker(
        classifier=classifier,
        pose_cfg=system_config.pose,
        bilstm_cfg=system_config.bilstm,
        anti_adl_cfg=system_config.anti_adl,
    )
    sent_calls: list[dict] = []

    def fake_post(url, data=None, files=None, timeout=None):
        sent_calls.append(data)
        resp = MagicMock()
        resp.status_code = 200
        resp.text = '{"ok":true}'
        resp.json.return_value = {"ok": True}
        return resp

    frame = _dummy_bgr(120, 160)
    with patch("telegram_alert.requests.post", side_effect=fake_post):
        svc = TelegramAlertService(_make_tg_cfg(tmp_path, cooldown_seconds=60.0))
        try:
            fps = 30.0
            f_no = 0
            falls_emitted = 0

            def feed(kpts: np.ndarray, raw_id: int) -> None:
                nonlocal f_no, falls_emitted
                f_no += 1
                t = f_no / fps
                _, evts = tracker.process_detections(
                    track_ids=np.array([raw_id], dtype=np.int64),
                    bboxes_xyxy=bbox_from_kpts(kpts)[None, :],
                    keypoints_batch=kpts[None, :, :],
                    now_mono=t,
                    now_wall=1700000000.0 + t,
                )
                for ev in evts:
                    falls_emitted += 1
                    svc.trigger_alert(frame, person_id=ev.person_id, confidence=ev.confidence, now_mono=t)

            for _ in range(40):
                feed(make_pose(tilt_deg=0.0), initial_raw_id)
            for i in range(1, 15):
                feed(make_pose(tilt_deg=85.0 * (i / 14.0)), initial_raw_id)
            for i in range(150):
                rid = initial_raw_id if i < 10 else switched_raw_id
                feed(make_pose(tilt_deg=85.0), rid)

            assert falls_emitted == 1
            for _ in range(45):
                feed(make_pose(tilt_deg=0.0), switched_raw_id)
            for i in range(1, 15):
                feed(make_pose(tilt_deg=85.0 * (i / 14.0)), switched_raw_id)
            for _ in range(45):
                feed(make_pose(tilt_deg=85.0), switched_raw_id)
        finally:
            svc.close(drain_timeout=5.0)

    assert falls_emitted == 2
    assert len(sent_calls) == 1, (
        f"TELEGRAM COOLDOWN BYPASS: Expected 1 alert within 60s across relink "
        f"{initial_raw_id}->{switched_raw_id}, sent {len(sent_calls)}!"
    )


def test_canonical_id_reuse_after_gc_must_not_suppress_different_person_alert(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
    tmp_path: Path,
) -> None:
    """
    BUG-09 REPRO:
      1. Person A (raw=1 -> canonical=1) switches to raw=3 (`tracks={3: P#1}`).
      2. Person B enters with raw=1 -> collision fallback assigns `canonical_pid=2`.
      3. Person B falls -> Telegram sends alert for P#2 (60s cooldown on ID #2).
      4. Person B leaves camera for > max_lost_seconds (4.0s) and is GC'd from `tracker.tracks`.
      5. Brand-new Person C enters with raw=1 -> `max({1}) + 1 = 2`, REUSING Person B's ID #2!
      6. Person C genuinely falls -> Telegram SILENTLY SUPPRESSES Person C's alert!
    """
    tracker = MultiPersonFallTracker(
        classifier=classifier,
        pose_cfg=system_config.pose,
        bilstm_cfg=system_config.bilstm,
        anti_adl_cfg=system_config.anti_adl,
    )
    sent_calls: list[str] = []

    def fake_post(url, data=None, files=None, timeout=None):
        sent_calls.append(data["caption"])
        resp = MagicMock()
        resp.status_code = 200
        resp.text = '{"ok":true}'
        resp.json.return_value = {"ok": True}
        return resp

    frame = _dummy_bgr(120, 160)
    with patch("telegram_alert.requests.post", side_effect=fake_post):
        svc = TelegramAlertService(_make_tg_cfg(tmp_path, cooldown_seconds=60.0))
        try:
            fps = 30.0
            f_no = 0

            def step(items: list[tuple[int, np.ndarray]]) -> list:
                nonlocal f_no
                f_no += 1
                t = f_no / fps
                ids = np.array([it[0] for it in items], dtype=np.int64)
                kpts = np.stack([it[1] for it in items], axis=0)
                bboxes = np.stack([bbox_from_kpts(it[1]) for it in items], axis=0)
                ui, evts = tracker.process_detections(ids, bboxes, kpts, t, 1700000000.0 + t)
                for ev in evts:
                    svc.trigger_alert(frame, person_id=ev.person_id, confidence=ev.confidence, now_mono=t)
                return ui

            k_a = make_pose(tilt_deg=0.0, cx=120.0)
            for _ in range(10):
                step([(1, k_a)])
            for _ in range(5):
                step([(3, k_a)])
            assert tracker.tracks[3].person_id == 1

            for _ in range(40):
                step([(3, k_a), (1, make_pose(tilt_deg=0.0, cx=500.0))])
            person_b_pid = tracker.tracks[1].person_id
            for i in range(1, 15):
                step([(3, k_a), (1, make_pose(tilt_deg=85.0 * (i / 14.0), cx=500.0))])
            for _ in range(40):
                step([(3, k_a), (1, make_pose(tilt_deg=85.0, cx=500.0))])

            for _ in range(135):
                step([(3, k_a)])
            assert 1 not in tracker.tracks

            for _ in range(40):
                step([(3, k_a), (1, make_pose(tilt_deg=0.0, cx=500.0))])
            person_c_pid = tracker.tracks[1].person_id
            for i in range(1, 15):
                step([(3, k_a), (1, make_pose(tilt_deg=85.0 * (i / 14.0), cx=500.0))])
            for _ in range(40):
                step([(3, k_a), (1, make_pose(tilt_deg=85.0, cx=500.0))])
        finally:
            svc.close(drain_timeout=5.0)

    assert person_c_pid != person_b_pid, (
        f"CANONICAL ID REUSE BUG: New Person C reused evicted Person B's canonical ID #{person_b_pid}!"
    )
    assert len(sent_calls) == 2, (
        f"CROSS-PERSON COOLDOWN SUPPRESSION BUG: Person C's genuine fall was suppressed by "
        f"evicted Person B's cooldown (expected 2 Telegram alerts, sent {len(sent_calls)})!"
    )


def test_telegram_429_rate_limit_retries_or_rolls_back_cooldown(tmp_path: Path) -> None:
    """
    BUG-06 REPRO: On HTTP 429 Too Many Requests (or transient timeout), TelegramAlertService
    neither retries (respecting retry_after) nor rolls back the 60s cooldown, permanently
    dropping a confirmed fall alert and blocking that person for 60 seconds.
    """
    attempts = {"n": 0}

    def rate_limited_post(url, data=None, files=None, timeout=None):
        attempts["n"] += 1
        resp = MagicMock()
        if attempts["n"] == 1:
            resp.status_code = 429
            resp.headers = {"Retry-After": "0"}
            resp.text = '{"ok":false,"error_code":429,"parameters":{"retry_after":0}}'
            resp.json.return_value = {"ok": False, "error_code": 429, "parameters": {"retry_after": 0}}
        else:
            resp.status_code = 200
            resp.text = '{"ok":true}'
            resp.json.return_value = {"ok": True}
        return resp

    frame = _dummy_bgr()
    with patch("telegram_alert.requests.post", side_effect=rate_limited_post):
        svc = TelegramAlertService(_make_tg_cfg(tmp_path, cooldown_seconds=60.0))
        try:
            assert svc.trigger_alert(frame, person_id=1, confidence=0.95, now_mono=100.0) is True
            svc._queue.join()
            rem = svc.cooldown_remaining(1, now_mono=101.0)
            delivered = svc._total_delivered
        finally:
            svc.close(drain_timeout=5.0)

    assert delivered == 1 or rem == 0.0, (
        f"ALERT LOSS + COOLDOWN BURN BUG on HTTP 429: delivered={delivered}, "
        f"attempts={attempts['n']}, cooldown_remaining={rem:.1f}s!"
    )


def test_telegram_worker_survives_unexpected_non_request_exception(tmp_path: Path) -> None:
    """
    BUG-07 REPRO: A non-RequestException (e.g. ValueError) inside _send_telegram_photo
    permanently kills TelegramAlertWorker, silently stranding all future alerts in the queue.
    """
    call_idx = {"n": 0}

    def exploding_once(url, data=None, files=None, timeout=None):
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            raise ValueError("simulated unexpected urllib3/decoder error")
        resp = MagicMock()
        resp.status_code = 200
        resp.text = '{"ok":true}'
        resp.json.return_value = {"ok": True}
        return resp

    frame = _dummy_bgr()
    with patch("telegram_alert.requests.post", side_effect=exploding_once):
        svc = TelegramAlertService(_make_tg_cfg(tmp_path))
        try:
            assert svc.trigger_alert(frame, person_id=1, confidence=0.95, now_mono=10.0) is True
            deadline = time.monotonic() + 2.0
            while call_idx["n"] < 1 and time.monotonic() < deadline:
                time.sleep(0.01)
            time.sleep(0.05)

            assert svc._worker.is_alive(), (
                "WORKER DEATH BUG: Unexpected ValueError permanently killed TelegramAlertWorker!"
            )
            assert svc.trigger_alert(frame, person_id=2, confidence=0.95, now_mono=11.0) is True
        finally:
            svc.close(drain_timeout=3.0)

    assert svc._total_delivered == 1, (
        f"Subsequent alert after worker exception was never delivered (sent={svc._total_delivered})!"
    )


def test_telegram_shutdown_race_between_trigger_alert_and_close(tmp_path: Path) -> None:
    """
    BUG-08 REPRO: If close() runs while trigger_alert() is JPEG-encoding a frame, close() puts
    sentinel None and stops the worker; trigger_alert() then enqueues payload AFTER None and
    returns True, silently losing an alert that was reported as dispatched.
    """
    encoding_entered = threading.Event()
    allow_encode_finish = threading.Event()
    delivered: list[int] = []

    real_imencode = cv2.imencode

    def delayed_imencode(*args, **kwargs):
        encoding_entered.set()
        allow_encode_finish.wait(timeout=3.0)
        return real_imencode(*args, **kwargs)

    def ok_post(url, data=None, files=None, timeout=None):
        delivered.append(1)
        resp = MagicMock()
        resp.status_code = 200
        resp.text = '{"ok":true}'
        resp.json.return_value = {"ok": True}
        return resp

    frame = _dummy_bgr()
    result_box: dict[str, bool] = {}

    with (
        patch("telegram_alert.requests.post", side_effect=ok_post),
        patch("telegram_alert.cv2.imencode", side_effect=delayed_imencode),
    ):
        svc = TelegramAlertService(_make_tg_cfg(tmp_path))

        def caller():
            result_box["queued"] = svc.trigger_alert(
                frame, person_id=1, confidence=0.95, now_mono=10.0
            )

        t = threading.Thread(target=caller)
        t.start()
        assert encoding_entered.wait(timeout=2.0)

        svc.close(drain_timeout=2.0)
        allow_encode_finish.set()
        t.join(timeout=2.0)

    queued = result_box.get("queued", False)
    assert (not queued) or len(delivered) == 1, (
        f"SHUTDOWN RACE BUG: trigger_alert() returned True after worker already exited on close(), "
        f"silently losing alert (delivered={len(delivered)})!"
    )


def test_telegram_burst_five_people_falling_simultaneously_all_delivered(tmp_path: Path) -> None:
    """Five different people falling at the exact same timestamp must all be queued & delivered."""
    delivered_ids: list[str] = []
    lock = threading.Lock()

    def ok_post(url, data=None, files=None, timeout=None):
        with lock:
            delivered_ids.append(data["caption"])
        resp = MagicMock()
        resp.status_code = 200
        resp.text = '{"ok":true}'
        resp.json.return_value = {"ok": True}
        return resp

    frame = _dummy_bgr()
    with patch("telegram_alert.requests.post", side_effect=ok_post):
        svc = TelegramAlertService(_make_tg_cfg(tmp_path))
        for pid in range(1, 6):
            assert svc.trigger_alert(frame, person_id=pid, confidence=0.90, now_mono=50.0) is True
        svc.close(drain_timeout=5.0)

    assert len(delivered_ids) == 5
    for pid in range(1, 6):
        assert any(f"`#{pid}`" in cap for cap in delivered_ids)


def test_telegram_integer_chat_id_does_not_crash_init(tmp_path: Path) -> None:
    """BUG-10a REPRO: Passing integer chat_id crashes __init__ with AttributeError."""
    cfg_int = _make_tg_cfg(tmp_path, chat_id=6423072793)  # type: ignore[arg-type]
    svc_int = TelegramAlertService(cfg_int)
    try:
        assert svc_int.is_configured is True
    finally:
        svc_int.close(drain_timeout=2.0)


def test_telegram_redacts_url_encoded_bot_token_in_error_logs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """BUG-10b REPRO: URL-encoded bot_token leaks in error logs via literal _redact_token."""
    token_with_space = "123456:SECRET TOKEN"

    def err_post(url, data=None, files=None, timeout=None):
        raise requests.ConnectionError(
            "HTTPSConnectionPool: Failed for https://api.telegram.org/bot123456:SECRET%20TOKEN/sendPhoto"
        )

    with caplog.at_level(logging.ERROR), patch("telegram_alert.requests.post", side_effect=err_post):
        svc = TelegramAlertService(_make_tg_cfg(tmp_path, bot_token=token_with_space))
        svc.trigger_alert(_dummy_bgr(), person_id=1, confidence=0.9, now_mono=1.0)
        svc.close(drain_timeout=3.0)
    assert "SECRET%20TOKEN" not in caplog.text, (
        f"TOKEN LEAK BUG: URL-encoded bot token leaked in logs: {caplog.text}"
    )


def test_telegram_truncates_caption_to_1024_char_api_limit(tmp_path: Path) -> None:
    """BUG-10c REPRO: Long source_label creates >1024-char caption (rejected by Telegram HTTP 400)."""
    sent_captions: list[str] = []

    def cap_post(url, data=None, files=None, timeout=None):
        sent_captions.append(data["caption"])
        resp = MagicMock()
        resp.status_code = 200
        resp.text = '{"ok":true}'
        resp.json.return_value = {"ok": True}
        return resp

    with patch("telegram_alert.requests.post", side_effect=cap_post):
        svc = TelegramAlertService(_make_tg_cfg(tmp_path))
        svc.trigger_alert(
            _dummy_bgr(),
            person_id=1,
            confidence=0.9,
            source_label="rtsp://cam.local/" + "a" * 1500,
            now_mono=1.0,
        )
        svc.close(drain_timeout=3.0)
    assert len(sent_captions) == 1 and len(sent_captions[0]) <= 1024, (
        f"CAPTION OVERFLOW BUG: Telegram caption length {len(sent_captions[0])} exceeds 1024-char API limit!"
    )


def test_telegram_http200_html_or_ok_false_not_counted_as_delivered(tmp_path: Path) -> None:
    """BUG-10d REPRO: HTTP 200 captive-portal HTML or {'ok': false} falsely increments _total_delivered."""
    def html_200_post(url, data=None, files=None, timeout=None):
        resp = MagicMock()
        resp.status_code = 200
        resp.text = "<html><body>Captive Portal Login</body></html>"
        resp.json.side_effect = ValueError("No JSON")
        return resp

    with patch("telegram_alert.requests.post", side_effect=html_200_post):
        svc = TelegramAlertService(_make_tg_cfg(tmp_path))
        svc.trigger_alert(_dummy_bgr(), person_id=1, confidence=0.9, now_mono=1.0)
        svc.close(drain_timeout=3.0)
    assert svc._total_delivered == 0, (
        "FALSE DELIVERY BUG: HTTP 200 HTML captive portal response counted as delivered!"
    )


def test_telegram_unwritable_snapshot_dir_file_degrades_gracefully(tmp_path: Path) -> None:
    """BUG-11a REPRO: save_snapshots_dir pointing to an existing regular file crashes __init__."""
    blocker_file = tmp_path / "not_a_dir"
    blocker_file.write_text("file", encoding="utf-8")
    svc = TelegramAlertService(_make_tg_cfg(save_snapshots_dir=str(blocker_file)))
    svc.close(drain_timeout=1.0)


def test_telegram_queue_full_does_not_leave_orphan_snapshot_on_disk(tmp_path: Path) -> None:
    """BUG-11b REPRO: When queue is full, dropped alert still writes an orphaned JPEG to disk."""
    snaps_dir = tmp_path / "orphan_snaps"
    block_evt = threading.Event()
    entered_evt = threading.Event()

    def slow_post(url, data=None, files=None, timeout=None):
        entered_evt.set()
        block_evt.wait(timeout=3.0)
        resp = MagicMock()
        resp.status_code = 200
        resp.text = '{"ok":true}'
        resp.json.return_value = {"ok": True}
        return resp

    frame = _dummy_bgr()
    with patch("telegram_alert.requests.post", side_effect=slow_post):
        svc = TelegramAlertService(
            _make_tg_cfg(save_snapshots_dir=str(snaps_dir), max_queue_size=1)
        )
        try:
            assert svc.trigger_alert(frame, person_id=1, confidence=0.9, now_mono=1.0) is True
            assert entered_evt.wait(timeout=2.0)
            assert svc.trigger_alert(frame, person_id=2, confidence=0.9, now_mono=1.0) is True
            assert svc.trigger_alert(frame, person_id=3, confidence=0.9, now_mono=1.0) is False
        finally:
            block_evt.set()
            svc.close(drain_timeout=3.0)
    assert len(list(snaps_dir.glob("fall_person3_*.jpg"))) == 0, (
        "ORPHAN SNAPSHOT BUG: Dropped alert (queue.Full) still wrote JPEG file to disk!"
    )


def test_telegram_invalid_frame_type_and_nan_timestamp_rollback_cooldown() -> None:
    """BUG-11c REPRO: Non-cv2 frame TypeError or NaN timestamp_wall crashes & burns cooldown."""
    svc = TelegramAlertService(_make_tg_cfg(save_snapshots_dir=None))
    try:
        ok_bad_frame = svc.trigger_alert(
            [["not", "an", "image"]],  # type: ignore[arg-type]
            person_id=7,
            confidence=0.9,
            now_mono=10.0,
        )
        assert ok_bad_frame is False
        assert svc.cooldown_remaining(7, now_mono=10.5) == 0.0

        ok_bad_ts = svc.trigger_alert(
            _dummy_bgr(),
            person_id=8,
            confidence=0.9,
            timestamp_wall=float("nan"),
            now_mono=10.0,
        )
        assert ok_bad_ts is False
        assert svc.cooldown_remaining(8, now_mono=10.5) == 0.0
    finally:
        svc.close(drain_timeout=2.0)


def test_telegram_nan_now_mono_does_not_poison_cooldown_dict() -> None:
    """BUG-11d REPRO: NaN now_mono poisons _last_alert_mono_by_person permanently (never evicted)."""
    svc = TelegramAlertService(_make_tg_cfg(save_snapshots_dir=None))
    try:
        svc.trigger_alert(_dummy_bgr(), person_id=9, confidence=0.9, now_mono=float("nan"))
        assert all(np.isfinite(ts) for ts in svc._last_alert_mono_by_person.values()), (
            "COOLDOWN NAN POISON BUG: NaN stored permanently in _last_alert_mono_by_person!"
        )
    finally:
        svc.close(drain_timeout=2.0)


def test_telegram_encoding_invalid_none_empty_and_4k_frames(tmp_path: Path) -> None:
    """None/0-size frames fail encoding cleanly with cooldown rollback; 4K frames encode cleanly."""
    with patch("telegram_alert.requests.post") as mock_post:
        mock_post.return_value = MagicMock(status_code=200, text='{"ok":true}')
        svc = TelegramAlertService(_make_tg_cfg(tmp_path))
        try:
            assert svc.trigger_alert(None, person_id=1, confidence=0.9, now_mono=10.0) is False  # type: ignore[arg-type]
            assert svc.cooldown_remaining(1, now_mono=11.0) == 0.0

            empty = np.empty((0, 0, 3), dtype=np.uint8)
            assert svc.trigger_alert(empty, person_id=2, confidence=0.9, now_mono=10.0) is False
            assert svc.cooldown_remaining(2, now_mono=11.0) == 0.0

            frame_4k = np.zeros((2160, 3840, 3), dtype=np.uint8)
            assert svc.trigger_alert(frame_4k, person_id=3, confidence=0.9, now_mono=10.0) is True
        finally:
            svc.close(drain_timeout=5.0)
    assert mock_post.call_count == 1


# ===========================================================================
# 3. MAIN.PY, BYTETRACK_FALL.YAML & TRACK LIFECYCLE / TIMING AUDIT
# ===========================================================================


def test_config_yolo_model_selection_priority_and_bytetrack_yaml() -> None:
    """Verify default YOLO weight preference (yolo11s -> yolo11n) and valid bytetrack_fall.yaml."""
    if (PROJECT_DIR / "yolo11s-pose.pt").exists():
        assert Path(config_mod.YOLO_POSE_WEIGHTS).name == "yolo11s-pose.pt"
    else:
        assert Path(config_mod.YOLO_POSE_WEIGHTS).name == "yolo11n-pose.pt"

    bt_path = PROJECT_DIR / "bytetrack_fall.yaml"
    assert bt_path.is_file()
    bt_cfg = yaml.safe_load(bt_path.read_text(encoding="utf-8"))
    assert bt_cfg["tracker_type"] == "bytetrack"
    assert bt_cfg["track_buffer"] == 45
    assert bt_cfg["new_track_thresh"] == pytest.approx(0.18)


def test_main_explicit_yolo_weights_not_silently_ignored_from_other_cwd(
    classifier: FallBiLSTMClassifier,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    BUG-14 REPRO: Passing `--yolo-weights yolo11m-pose.pt` from a different working directory
    (or an Ultralytics hub name like `yolo11l-pose.pt`) is SILENTLY overridden to `yolo11n-pose.pt`
    by `main.py:63-66` because `Path(config.pose.yolo_weights).exists()` only checks CWD.
    """
    monkeypatch.chdir(tmp_path)
    loaded_targets: list[str] = []

    def capture_yolo(target):
        loaded_targets.append(str(target))
        return MagicMock()

    cfg = parse_args(["--yolo-weights", "yolo11m-pose.pt", "--no-telegram", "--no-display"])
    with (
        patch("main.FallBiLSTMClassifier", return_value=classifier),
        patch("main.YOLO", side_effect=capture_yolo),
    ):
        engine = FallDetectionEngine(cfg)
        engine.alerter.close()

    assert len(loaded_targets) == 1
    assert "yolo11m-pose.pt" in loaded_targets[0], (
        f"SILENT MODEL OVERRIDE BUG: Explicit --yolo-weights yolo11m-pose.pt from CWD={tmp_path} "
        f"was silently replaced with {loaded_targets[0]!r}!"
    )


def test_main_extract_tracked_poses_empty_none_id_and_mismatched_lengths(
    classifier: FallBiLSTMClassifier,
) -> None:
    """Verify _extract_tracked_poses handles empty results, boxes.id=None, and mismatched lengths."""
    cfg = SystemConfig(device="cpu")
    cfg.telegram.enabled = False
    cfg.display.show_window = False
    yolo = MagicMock()
    engine = _make_engine_stub(cfg, classifier, yolo_mock=yolo)
    try:
        frame = _dummy_bgr()

        yolo.track.return_value = []
        ids, bbs, kpts = engine._extract_tracked_poses(frame)
        assert ids.shape == (0,) and bbs.shape == (0, 4) and kpts.shape == (0, 17, 3)

        res_no_id = SimpleNamespace(
            boxes=SimpleNamespace(id=None, xyxy=torch.zeros((2, 4))),
            keypoints=SimpleNamespace(data=torch.zeros((2, 17, 3))),
        )
        yolo.track.return_value = [res_no_id]
        ids, bbs, kpts = engine._extract_tracked_poses(frame)
        assert len(ids) == 0 and len(bbs) == 0 and len(kpts) == 0

        res_mismatch = SimpleNamespace(
            boxes=SimpleNamespace(
                id=torch.tensor([1.0, 2.0]),
                xyxy=torch.ones((3, 4)) * 50.0,
            ),
            keypoints=SimpleNamespace(data=torch.ones((4, 17, 3)) * 50.0),
        )
        yolo.track.return_value = [res_mismatch]
        ids, bbs, kpts = engine._extract_tracked_poses(frame)
        assert len(ids) == 2 and bbs.shape == (2, 4) and kpts.shape == (2, 17, 3)
    finally:
        engine.alerter.close()


def test_main_extract_tracked_poses_filters_non_finite_track_ids_and_bad_bboxes(
    classifier: FallBiLSTMClassifier,
) -> None:
    """BUG-15a REPRO: NaN/Inf in res.boxes.id is cast via .int() to garbage IDs instead of filtered."""
    cfg = SystemConfig(device="cpu")
    cfg.telegram.enabled = False
    cfg.display.show_window = False
    yolo = MagicMock()
    engine = _make_engine_stub(cfg, classifier, yolo_mock=yolo)
    try:
        res_nan_id = SimpleNamespace(
            boxes=SimpleNamespace(
                id=torch.tensor([1.0, float("nan")]),
                xyxy=torch.tensor([[10.0, 10.0, 100.0, 200.0], [20.0, 20.0, 120.0, 220.0]]),
            ),
            keypoints=SimpleNamespace(data=torch.ones((2, 17, 3)) * 50.0),
        )
        yolo.track.return_value = [res_nan_id]
        ids, bbs, kpts = engine._extract_tracked_poses(_dummy_bgr())
        assert list(ids) == [1], (
            f"NON-FINITE TRACK ID BUG: NaN boxes.id was cast to garbage int IDs {ids.tolist()}!"
        )
    finally:
        engine.alerter.close()


def test_tracker_duplicate_raw_id_in_same_frame_not_double_sampled(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
) -> None:
    """
    BUG-15b REPRO: If `track_ids` contains a duplicate raw ID in the same frame (e.g. [5, 5]),
    `now_mono > track.last_sample_time` is False on the 2nd entry and falls through to the
    frame-counter fallback, pushing TWO samples at the same timestamp!
    """
    tracker = MultiPersonFallTracker(
        classifier=classifier,
        pose_cfg=system_config.pose,
        bilstm_cfg=system_config.bilstm,
        anti_adl_cfg=system_config.anti_adl,
    )
    kpts = make_pose(tilt_deg=0.0, cx=320.0)
    bbox = bbox_from_kpts(kpts)

    tracker.process_detections(
        np.array([5], dtype=np.int64), bbox[None, :], kpts[None, :, :], 0.10, 1700000000.10
    )
    tracker.process_detections(
        np.array([5, 5], dtype=np.int64),
        np.stack([bbox, bbox]),
        np.stack([kpts, kpts]),
        0.20,
        1700000000.20,
    )
    tracker.process_detections(
        np.array([5, 5], dtype=np.int64),
        np.stack([bbox, bbox]),
        np.stack([kpts, kpts]),
        0.30,
        1700000000.30,
    )
    assert len(tracker.tracks[5].samples) <= 3, (
        f"DUPLICATE TRACK ID BUG: Duplicate raw_id in same frame double-pushed samples "
        f"(got {len(tracker.tracks[5].samples)} samples for 3 timestamps)!"
    )


def test_multiperson_25_simultaneous_and_24_7_stale_pruning_memory_bound(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
) -> None:
    """
    Stress test:
      1. 25 simultaneous people tracked cleanly (only Person #13 falls -> exactly 1 event).
      2. 1,000 transient people entering & leaving over simulated hours + 200 alerts stay bounded.
    """
    tracker = MultiPersonFallTracker(
        classifier=classifier,
        pose_cfg=system_config.pose,
        bilstm_cfg=system_config.bilstm,
        anti_adl_cfg=system_config.anti_adl,
    )
    n_people = 25
    confirmed_ids: list[int] = []
    for f_idx in range(1, 130):
        t = f_idx / 30.0
        s_step = f_idx / 2.0
        k_list = []
        for p in range(1, n_people + 1):
            cx = 40.0 + (p - 1) * 35.0
            if p == 13:
                prog = float(np.clip((s_step - 20.0) / 8.0, 0.0, 1.0) ** 1.4)
                k_list.append(make_pose(tilt_deg=85.0 * prog, cx=cx))
            else:
                k_list.append(make_pose(tilt_deg=3.0 * np.sin(f_idx * 0.1 + p), cx=cx))
        kpts_b = np.stack(k_list, axis=0)
        bbs_b = np.stack([bbox_from_kpts(k) for k in kpts_b], axis=0)
        ui, evts = tracker.process_detections(
            np.arange(1, n_people + 1, dtype=np.int64), bbs_b, kpts_b, t, 1700000000.0 + t
        )
        assert len(ui) == n_people
        confirmed_ids.extend(ev.person_id for ev in evts)

    assert confirmed_ids == [13]

    base_k = make_pose(tilt_deg=0.0, cx=320.0)
    base_bb = bbox_from_kpts(base_k)
    t = 100.0
    for pid in range(1000, 2000):
        t += 1.0
        tracker.process_detections(
            np.array([pid], dtype=np.int64),
            base_bb[None, :],
            base_k[None, :, :],
            t,
            1700000000.0 + t,
        )
        assert len(tracker.tracks) <= 6

    with patch("telegram_alert.requests.post") as mock_post:
        mock_post.return_value = MagicMock(status_code=200, text='{"ok":true}')
        svc = TelegramAlertService(_make_tg_cfg(save_snapshots_dir=None, cooldown_seconds=60.0))
        try:
            img = _dummy_bgr(64, 64)
            for i in range(200):
                svc.trigger_alert(img, person_id=i + 1, confidence=0.9, now_mono=float(i * 15.0))
            assert len(svc._last_alert_mono_by_person) <= 10
        finally:
            svc.close(drain_timeout=3.0)


@pytest.mark.parametrize("video_fps", [5.0, 30.0, 42.0, 60.0])
def test_offline_video_timing_uses_stream_clock_independent_of_wall_clock(
    classifier: FallBiLSTMClassifier,
    video_fps: float,
) -> None:
    """
    Offline video processing uses stream timeline (`frames / fps`), NOT wall-clock time,
    so rapid falls at 5, 30, 42, and 60 FPS confirm identically regardless of processing speed.
    """
    n_frames = int(round(8.0 * video_fps))
    frame_idx = {"i": 0}
    dummy_frame = _dummy_bgr(480, 640)

    cap = _mock_cap(fps=video_fps, width=640.0, height=480.0)

    def read_seq():
        if frame_idx["i"] >= n_frames:
            return (False, None)
        frame_idx["i"] += 1
        return (True, dummy_frame)

    cap.read.side_effect = read_seq

    yolo = MagicMock()

    def track_seq(**kwargs):
        t = frame_idx["i"] / video_fps
        prog = float(np.clip((t - 2.5) / 0.6, 0.0, 1.0) ** 1.4)
        k = make_pose(tilt_deg=85.0 * prog, cx=320.0)
        bb = bbox_from_kpts(k)
        return [
            SimpleNamespace(
                boxes=SimpleNamespace(
                    id=torch.tensor([1.0]),
                    xyxy=torch.from_numpy(bb[None, :]),
                ),
                keypoints=SimpleNamespace(data=torch.from_numpy(k[None, :, :])),
            )
        ]

    yolo.track.side_effect = track_seq

    cfg = SystemConfig(source="/tmp/offline_test.mp4", device="cpu")
    cfg.display.show_window = False
    cfg.telegram.enabled = False

    with patch("stream_loader.cv2.VideoCapture", return_value=cap):
        engine = _make_engine_stub(cfg, classifier, yolo_mock=yolo)
        summary = engine.run()

    assert summary["frames"] == n_frames
    assert summary["falls_confirmed"] == 1, (
        f"Offline {video_fps} FPS video failed to confirm 1 fall: {summary}"
    )


def test_offline_video_telegram_cooldown_follows_video_clock_not_wall_clock(
    classifier: FallBiLSTMClassifier,
    tmp_path: Path,
) -> None:
    """
    A 75-second offline video processed in <1s wall time must honor Telegram's 60s cooldown in
    VIDEO time (fall #1 at t=2.5s -> sent; fall #2 at t=68.5s -> cooldown expired -> sent!).
    """
    video_fps = 15.0
    n_frames = int(75.0 * video_fps)
    idx = {"i": 0}
    dummy_frame = _dummy_bgr(240, 320)
    cap = _mock_cap(fps=video_fps, width=320.0, height=240.0)

    def read_seq():
        if idx["i"] >= n_frames:
            return (False, None)
        idx["i"] += 1
        return (True, dummy_frame)

    cap.read.side_effect = read_seq
    yolo = MagicMock()

    def track_seq(**kwargs):
        t = idx["i"] / video_fps
        if 2.5 <= t < 8.5:
            prog = float(np.clip((t - 2.5) / 0.6, 0.0, 1.0) ** 1.4)
            tilt = 85.0 * prog
        elif 68.5 <= t < 74.5:
            prog = float(np.clip((t - 68.5) / 0.6, 0.0, 1.0) ** 1.4)
            tilt = 85.0 * prog
        else:
            tilt = 0.0
        k = make_pose(tilt_deg=tilt, cx=160.0, ankle_y=210.0, body_height=140.0)
        bb = bbox_from_kpts(k)
        return [
            SimpleNamespace(
                boxes=SimpleNamespace(id=torch.tensor([1.0]), xyxy=torch.from_numpy(bb[None, :])),
                keypoints=SimpleNamespace(data=torch.from_numpy(k[None, :, :])),
            )
        ]

    yolo.track.side_effect = track_seq
    stub_clf = StubBiLSTMClassifier(classifier, prob_fn=0.95)
    cfg = SystemConfig(source="/tmp/long_video.mp4", device="cpu")
    cfg.display.show_window = False
    cfg.telegram.enabled = True
    cfg.telegram.bot_token = "123456:MOCK"
    cfg.telegram.chat_id = "999"
    cfg.telegram.cooldown_seconds = 60.0
    cfg.telegram.save_snapshots_dir = None

    sent: list[dict] = []

    def fake_post(url, data=None, files=None, timeout=None):
        sent.append(data)
        return MagicMock(status_code=200, text='{"ok":true}')

    with (
        patch("stream_loader.cv2.VideoCapture", return_value=cap),
        patch("telegram_alert.requests.post", side_effect=fake_post),
    ):
        engine = _make_engine_stub(cfg, stub_clf, yolo_mock=yolo)
        summary = engine.run()

    assert summary["falls_confirmed"] == 2
    assert summary["alerts_queued"] == 2
    assert len(sent) == 2


def test_low_fps_below_4fps_must_not_drop_all_kinematics_and_miss_falls(
    classifier: FallBiLSTMClassifier,
    system_config: SystemConfig,
) -> None:
    """
    BUG-12 REPRO: At < 4.0 FPS (e.g. 3.5 FPS on CPU-bound live webcam/RTSP with yolo11s-pose),
    `compute_window_kinematics` (`sustained_lag_steps=4`, `max_gap_seconds=1.0`) skips EVERY
    frame pair because `dt = 4 / 3.5 = 1.14s > 1.0s`, returning all-zero kinematics and causing
    100% of genuine falls to be silently suppressed as `ADL_SUPPRESSED` even at p=0.95!
    """
    stub_clf = StubBiLSTMClassifier(classifier, prob_fn=0.95)
    tracker = MultiPersonFallTracker(
        classifier=stub_clf,
        pose_cfg=system_config.pose,
        bilstm_cfg=system_config.bilstm,
        anti_adl_cfg=system_config.anti_adl,
    )
    fps = 3.5
    n_frames = int(round(9.0 * fps))
    seq = []
    for f in range(1, n_frames + 1):
        t = f / fps
        prog = float(np.clip((t - 3.0) / 0.6, 0.0, 1.0) ** 1.4)
        seq.append(make_pose(tilt_deg=85.0 * prog, cx=320.0))

    res = run_single_person_sequence(tracker, seq, person_id=1, fps=fps)
    assert len(res["events"]) == 1, (
        f"LOW-FPS KINEMATICS CLIFF BUG: True rapid fall at {fps} FPS produced 0 events "
        f"(final_status={res['statuses'][-1].name if res['statuses'] else None}) because "
        f"lag=4 spans {4.0/fps:.2f}s > max_gap_seconds=1.0s!"
    )


def test_main_headless_cv2_gui_error_must_not_skip_alerter_close(
    classifier: FallBiLSTMClassifier,
) -> None:
    """
    BUG-13 REPRO: When `show_window=True` on a headless server (no DISPLAY / opencv-headless),
    `cv2.imshow` raises `cv2.error` AND `cv2.destroyAllWindows()` in `finally:` ALSO raises
    `cv2.error` BEFORE `self.alerter.close()` is reached, leaving alerts undrained!
    """
    dummy_frame = _dummy_bgr(480, 640)
    idx = {"i": 0}
    cap = _mock_cap(fps=30.0, width=640.0, height=480.0)

    def read_seq():
        if idx["i"] >= 10:
            return (False, None)
        idx["i"] += 1
        return (True, dummy_frame)

    cap.read.side_effect = read_seq
    yolo = MagicMock()
    yolo.track.return_value = []

    cfg = SystemConfig(source="/tmp/headless_test.mp4", device="cpu")
    cfg.display.show_window = True
    cfg.telegram.enabled = False

    with (
        patch("stream_loader.cv2.VideoCapture", return_value=cap),
        patch("main.cv2.imshow", side_effect=cv2.error("No GUI backend")),
        patch("main.cv2.destroyAllWindows", side_effect=cv2.error("No GUI backend")),
    ):
        engine = _make_engine_stub(cfg, classifier, yolo_mock=yolo)
        with patch.object(engine.alerter, "close", wraps=engine.alerter.close) as spy_close:
            try:
                engine.run(max_frames=3)
            except cv2.error:
                pass
            finally:
                called = spy_close.called
                if not called:
                    engine.alerter.close()

    assert called, (
        "HEADLESS CLEANUP BUG: cv2.destroyAllWindows() raised cv2.error in finally: "
        "before self.alerter.close() was called!"
    )


def test_main_alert_snapshot_jpeg_has_hud_and_fall_banner_drawn(
    classifier: FallBiLSTMClassifier,
    tmp_path: Path,
) -> None:
    """Verify saved alert JPEG contains the red FALL CONFIRMED banner and HUD overlay cleanly."""
    dummy_frame = _dummy_bgr(480, 640, val=110)
    n_frames = 110
    idx = {"i": 0}
    cap = _mock_cap(fps=30.0, width=640.0, height=480.0)

    def read_seq():
        if idx["i"] >= n_frames:
            return (False, None)
        idx["i"] += 1
        return (True, dummy_frame)

    cap.read.side_effect = read_seq
    yolo = MagicMock()

    def track_seq(**kwargs):
        s_step = idx["i"] / 2.0
        prog = float(np.clip((s_step - 20.0) / 8.0, 0.0, 1.0) ** 1.4)
        k = make_pose(tilt_deg=85.0 * prog, cx=320.0)
        bb = bbox_from_kpts(k)
        return [
            SimpleNamespace(
                boxes=SimpleNamespace(id=torch.tensor([1.0]), xyxy=torch.from_numpy(bb[None, :])),
                keypoints=SimpleNamespace(data=torch.from_numpy(k[None, :, :])),
            )
        ]

    yolo.track.side_effect = track_seq

    snaps_dir = tmp_path / "hud_snaps"
    cfg = SystemConfig(source="/tmp/hud_test.mp4", device="cpu")
    cfg.display.show_window = False
    cfg.telegram.enabled = True
    cfg.telegram.bot_token = "123456:MOCK"
    cfg.telegram.chat_id = "999"
    cfg.telegram.save_snapshots_dir = str(snaps_dir)

    with (
        patch("stream_loader.cv2.VideoCapture", return_value=cap),
        patch("telegram_alert.requests.post", return_value=MagicMock(status_code=200, text='{"ok":true}')),
    ):
        engine = _make_engine_stub(cfg, classifier, yolo_mock=yolo)
        summary = engine.run()

    assert summary["falls_confirmed"] == 1 and summary["alerts_queued"] == 1
    snaps = list(snaps_dir.glob("fall_person1_*.jpg"))
    assert len(snaps) == 1
    img = cv2.imread(str(snaps[0]))
    assert img is not None and img.shape == (480, 640, 3)
    top_right = img[10:45, 340:630]
    red_px = int(np.sum((top_right[:, :, 2] > 190) & (top_right[:, :, 0] < 70)))
    assert red_px > 500
    assert float(img[15:70, 15:200].mean()) < 90.0


def test_main_parse_args_comprehensive_validation() -> None:
    """Verify all CLI flags and invalid argument rejections."""
    cfg = parse_args(
        [
            "--source", "rtsp://u:p@10.0.0.1:554/ch1",
            "--checkpoint", "/tmp/ckpt.pt",
            "--yolo-weights", "yolo11m-pose.pt",
            "--imgsz", "960",
            "--det-conf", "0.20",
            "--tracker", "bytetrack_fall.yaml",
            "--warmup-steps", "10",
            "--device", "cpu",
            "--threshold", "0.50",
            "--telegram-token", "111:AAA",
            "--telegram-chat-id", "222",
            "--no-display",
            "--save-output", "/tmp/out.mp4",
        ]
    )
    assert cfg.source == "rtsp://u:p@10.0.0.1:554/ch1"
    assert cfg.bilstm.checkpoint_path == "/tmp/ckpt.pt"
    assert cfg.pose.yolo_weights == "yolo11m-pose.pt"
    assert cfg.pose.imgsz == 960
    assert cfg.pose.det_conf == pytest.approx(0.20)
    assert cfg.pose.tracker_config == "bytetrack_fall.yaml"
    assert cfg.bilstm.min_warmup_steps == 10
    assert cfg.device == "cpu"
    assert cfg.bilstm.override_threshold == pytest.approx(0.50)
    assert cfg.telegram.bot_token == "111:AAA"
    assert cfg.telegram.chat_id == "222"
    assert cfg.display.show_window is False
    assert cfg.display.save_output_path == "/tmp/out.mp4"

    for bad_argv in (
        ["--source", "   "],
        ["--imgsz", "0"],
        ["--det-conf", "0.0"],
        ["--det-conf", "1.0"],
        ["--det-conf", "nan"],
        ["--threshold", "0.0"],
        ["--threshold", "inf"],
        ["--warmup-steps", "0"],
    ):
        with pytest.raises(SystemExit):
            parse_args(bad_argv)


# ===========================================================================
# 4. VISUALIZER.PY AUDIT
# ===========================================================================


def test_visualizer_zero_inverted_oob_bboxes_empty_long_labels_and_tiny_frames() -> None:
    """Verify zero/inverted/negative/NaN bboxes, empty/long notes, 0-size & 1x1 frames, and all states."""
    zero_frame = np.empty((0, 0, 3), dtype=np.uint8)
    out0 = render_frame_overlay(zero_frame, [], 30.0, 0.4581, "src", "cpu", "OK")
    assert out0.shape == (0, 0, 3)

    for sz in (1, 5):
        tiny = np.zeros((sz, sz, 3), dtype=np.uint8)
        p_fall = PersonRenderInfo(
            1, np.array([0, 0, sz, sz], np.float32), np.zeros((17, 3), np.float32),
            PersonStatus.FALL_CONFIRMED, 0.99, "Post-impact blur relink",
        )
        out_tiny = render_frame_overlay(tiny, [p_fall], 15.0, 0.4581, "", "cpu", "")
        assert out_tiny.shape == (sz, sz, 3)

    frame = _dummy_bgr(360, 480, val=90)
    kpts_nan = np.full((17, 3), np.nan, dtype=np.float32)
    persons = [
        PersonRenderInfo(1, np.array([0, 0, 0, 0], np.float32), kpts_nan, PersonStatus.WARMUP, 0.0, ""),
        PersonRenderInfo(2, np.array([300, 250, 100, 50], np.float32), kpts_nan, PersonStatus.NORMAL, float("nan"), "A" * 200),
        PersonRenderInfo(3, np.array([-50, -30, 60, 80], np.float32), kpts_nan, PersonStatus.OCCLUDED, -0.5, "kpts=0<4"),
        PersonRenderInfo(4, np.array([np.nan, 10, 50, 50], np.float32), kpts_nan, PersonStatus.ADL_SUPPRESSED, 0.8, "Slow transition"),
        PersonRenderInfo(5, np.array([400, 300, 900, 900], np.float32), kpts_nan, PersonStatus.VERIFYING, 0.7, "Post-impact 2/3"),
        PersonRenderInfo(6, np.array([50, 50, 200, 150], np.float32), make_pose(85.0), PersonStatus.FALL_CONFIRMED, 0.97, "conf=0.97"),
    ]
    out = render_frame_overlay(frame, persons, 29.9, 0.4581, "rtsp://***@cam/1", "cpu", "READY (sent=0)")
    assert out.shape == frame.shape


def test_visualizer_draw_person_skeleton_huge_coords_int32_overflow() -> None:
    """
    BUG-18 REPRO: Finite keypoint coordinates > INT32_MAX (e.g. 1e12) pass `np.isfinite()`
    and crash cv2.line / cv2.circle with cv2.error!
    """
    canvas = _dummy_bgr(200, 200)
    kpts_huge = np.ones((17, 3), dtype=np.float32)
    kpts_huge[:, :2] = 1e12
    kpts_huge[:, 2] = 0.95
    draw_person_skeleton(canvas, kpts_huge)


def test_visualizer_draw_person_skeleton_non_multiple_of_3_shape() -> None:
    """
    BUG-19 REPRO: Keypoints with size >= 51 not divisible by 3 (e.g. shape (17, 4)) crash
    draw_person_skeleton() with ValueError on reshape(-1, 3).
    """
    canvas = _dummy_bgr(200, 200)
    kpts_17x4 = np.ones((17, 4), dtype=np.float32) * 50.0
    draw_person_skeleton(canvas, kpts_17x4)


def test_visualizer_render_frame_overlay_nan_threshold() -> None:
    """
    BUG-20 REPRO: Passing `threshold=float('nan')` to render_frame_overlay() crashes on
    `int(round(... * np.clip(nan, 0, 1)))` with ValueError!
    """
    frame = _dummy_bgr(240, 320)
    p = PersonRenderInfo(
        1, np.array([20, 20, 120, 200], np.float32), make_pose(0.0), PersonStatus.NORMAL, 0.25
    )
    out = render_frame_overlay(
        frame, [p], fps=float("nan"), threshold=float("nan"),
        source_label="test", device_label="cpu", telegram_status="OK",
    )
    assert out.shape == frame.shape


# ===========================================================================
# 5. MODEL.PY & CONFIG.PY AUDIT
# ===========================================================================


def test_model_checkpoint_metadata_vs_config_and_device_parity(
    classifier: FallBiLSTMClassifier,
) -> None:
    """Verify fall_bilstm_v2.pt metadata, all-zero input finiteness, and CPU/MPS parity."""
    cfg = SystemConfig()
    assert cfg.bilstm.model_profile == DEFAULT_MODEL_PROFILE == "auto"
    assert cfg.outdoor.scene_mode == "auto"
    resolved_default = Path(resolve_default_checkpoint(DEFAULT_MODEL_PROFILE)).name
    assert Path(cfg.bilstm.checkpoint_path).name == resolved_default
    assert resolved_default in {
        "fall_v4_hetero_ensemble.onnx",
        "fall_v4_hetero_ensemble.pt",
        "fall_bilstm_v2.pt",
    }
    assert Path(LEGACY_V2_CHECKPOINT_PATH).name == "fall_bilstm_v2.pt"
    assert cfg.bilstm.override_threshold is None
    assert cfg.bilstm.override_seq_len is None
    assert cfg.bilstm.override_frame_stride is None
    assert classifier.meta.seq_len == 30
    assert classifier.meta.frame_stride == 2
    assert classifier.meta.feature_dim == 108

    p_zero = classifier.predict_standardized_batch(np.zeros((1, 30, 108), dtype=np.float32))
    assert p_zero.shape == (1,) and np.isfinite(p_zero[0]) and 0.0 <= float(p_zero[0]) <= 1.0

    rng = np.random.default_rng(123)
    batch = rng.normal(0.0, 1.0, size=(6, 30, 108)).astype(np.float32)
    p_batch = classifier.predict_standardized_batch(batch)
    p_singles = np.concatenate(
        [classifier.predict_standardized_batch(batch[i : i + 1]) for i in range(len(batch))]
    )
    np.testing.assert_allclose(p_batch, p_singles, atol=1e-5)

    auto_dev = resolve_device("auto")
    if auto_dev.type in ("mps", "cuda"):
        clf_accel = FallBiLSTMClassifier(PROJECT_DIR / "fall_bilstm_v2.pt", device=auto_dev)
        p_accel = clf_accel.predict_standardized_batch(batch)
        np.testing.assert_allclose(p_batch, p_accel, atol=1e-4)


def test_model_torch_load_blocks_untrusted_pickle_rce(tmp_path: Path) -> None:
    """
    BUG-21 REPRO (SECURITY): `model.py:129-131` loads checkpoints with `weights_only=False`,
    allowing arbitrary pickle code execution from untrusted `.pt` files even though
    `fall_bilstm_v2.pt` loads cleanly under `weights_only=True` with numpy `safe_globals`.
    """
    evil_pt = tmp_path / "evil_ckpt.pt"
    torch.save({"payload": _BenignPickleExploit()}, evil_pt)

    _PICKLE_PROBE_EXECUTED.clear()
    with pytest.raises((pickle.UnpicklingError, RuntimeError, ValueError)):
        FallBiLSTMClassifier(evil_pt, device="cpu")

    assert not _PICKLE_PROBE_EXECUTED, (
        "ARBITRARY CODE EXECUTION BUG: torch.load(..., weights_only=False) executed untrusted "
        "pickle __reduce__ payload inside FallBiLSTMClassifier!"
    )


@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf], ids=["nan", "pos_inf", "neg_inf"])
def test_model_predict_sanitizes_nan_and_inf_inputs(
    classifier: FallBiLSTMClassifier, bad_val: float
) -> None:
    """
    BUG-22 REPRO: A single NaN or Inf entry in standardized input causes
    `predict_standardized_batch` to return `NaN`, silently breaking `prob >= threshold`.
    """
    x = np.zeros((2, 30, 108), dtype=np.float32)
    x[0, 5, 10] = bad_val
    probs = classifier.predict_standardized_batch(x)
    assert probs.shape == (2,)
    assert np.all(np.isfinite(probs)), (
        f"NAN PROPAGATION BUG: predict_standardized_batch returned non-finite probs {probs} "
        f"for input containing {bad_val}!"
    )
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_model_predict_handles_2d_single_window_without_index_error(
    classifier: FallBiLSTMClassifier,
) -> None:
    """
    BUG-23 REPRO: Passing a 2D single-window array (30, 108) to predict_standardized_batch
    crashes deep inside ImprovedBiLSTM.forward with a cryptic IndexError instead of either
    promoting to (1, 30, 108) or raising a clear ValueError.
    """
    x_2d = np.zeros((30, 108), dtype=np.float32)
    try:
        probs = classifier.predict_standardized_batch(x_2d)
    except ValueError:
        return
    assert probs.shape == (1,) and np.isfinite(probs[0])


def test_model_missing_mean_std_raises_value_error_not_key_error(tmp_path: Path) -> None:
    """BUG-24a REPRO: Missing 'mean'/'std' raises raw KeyError instead of ValueError."""
    missing_stats_pt = tmp_path / "missing_stats.pt"
    torch.save({"state_dict": {}}, missing_stats_pt)
    with pytest.raises(ValueError):
        FallBiLSTMClassifier(missing_stats_pt, device="cpu")


def test_model_rejects_nan_checkpoint_stats(tmp_path: Path) -> None:
    """BUG-24b REPRO: NaN in checkpoint mean/std is not rejected (poisons all predictions)."""
    real_ckpt = torch.load(PROJECT_DIR / "fall_bilstm_v2.pt", map_location="cpu", weights_only=False)
    nan_ckpt = dict(real_ckpt)
    nan_std = np.array(real_ckpt["std"], dtype=np.float32).copy()
    nan_std[0] = np.nan
    nan_ckpt["std"] = nan_std
    nan_pt = tmp_path / "nan_stats.pt"
    torch.save(nan_ckpt, nan_pt)
    with pytest.raises(ValueError):
        FallBiLSTMClassifier(nan_pt, device="cpu")


@pytest.mark.parametrize(
    "bad_override",
    [
        {"override_seq_len": 0},
        {"override_frame_stride": 0},
        {"override_threshold": float("nan")},
        {"override_threshold": 1.5},
    ],
    ids=["seq_len_0", "stride_0", "threshold_nan", "threshold_gt_1"],
)
def test_model_rejects_invalid_override_seq_len_stride_and_threshold(
    bad_override: dict,
) -> None:
    """BUG-24c REPRO: Invalid override_seq_len/stride/threshold accepted silently without ValueError."""
    with pytest.raises(ValueError):
        FallBiLSTMClassifier(PROJECT_DIR / "fall_bilstm_v2.pt", device="cpu", **bad_override)
