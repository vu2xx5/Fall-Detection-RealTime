"""
3. Mocked HTTP API tests for TelegramAlertService:
   - Async background delivery, JPEG snapshot encoding, Markdown payload fields
   - Strict 60s per-person cooldown (suppresses duplicates, resets on expiry)
   - Independent cooldown across multiple tracked person IDs
   - Disabled & dry-run (unconfigured credentials) modes make 0 HTTP calls
   - Graceful handling of HTTP 4xx/5xx errors, network timeouts, queue backpressure, and thread safety
"""

from __future__ import annotations

import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
import requests

from config import TelegramConfig
from telegram_alert import TelegramAlertService


def _dummy_frame(h: int = 360, w: int = 640) -> np.ndarray:
    frame = np.full((h, w, 3), 35, dtype=np.uint8)
    cv2.putText(frame, "FALL TEST", (30, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    return frame


def _make_cfg(tmp_path: Path, **overrides) -> TelegramConfig:
    defaults = dict(
        bot_token="123456:MOCK_BOT_TOKEN",
        chat_id="6423072793",
        enabled=True,
        cooldown_seconds=60.0,
        request_timeout_seconds=5.0,
        max_queue_size=16,
        jpeg_quality=90,
        save_snapshots_dir=str(tmp_path / "alerts"),
    )
    defaults.update(overrides)
    return TelegramConfig(**defaults)


def test_send_photo_payload_snapshot_and_background_thread(tmp_path: Path) -> None:
    calls: list[dict] = []

    def fake_post(url, data=None, files=None, timeout=None):
        calls.append(
            {
                "thread": threading.current_thread().name,
                "url": url,
                "data": data,
                "filename": files["photo"][0],
                "photo_bytes": files["photo"][1],
                "mime": files["photo"][2],
                "timeout": timeout,
            }
        )
        resp = MagicMock()
        resp.status_code = 200
        resp.text = '{"ok":true}'
        return resp

    frame = _dummy_frame(360, 640)
    with patch("telegram_alert.requests.post", side_effect=fake_post):
        svc = TelegramAlertService(_make_cfg(tmp_path))
        queued = svc.trigger_alert(
            annotated_frame=frame,
            person_id=7,
            confidence=0.9134,
            source_label="Webcam #0",
            torso_angle_rad=np.deg2rad(78.0),
            aspect_ratio=1.85,
            timestamp_wall=1700000000.0,
            now_mono=100.0,
        )
        svc.close(drain_timeout=5.0)

    assert queued is True
    assert len(calls) == 1

    c = calls[0]
    assert c["thread"] == "TelegramAlertWorker"
    assert c["url"] == "https://api.telegram.org/bot123456:MOCK_BOT_TOKEN/sendPhoto"
    assert c["data"]["chat_id"] == "6423072793"
    assert c["data"]["parse_mode"] == "Markdown"
    assert c["mime"] == "image/jpeg"
    assert c["timeout"] == 5.0

    caption = c["data"]["caption"]
    for expected in ("FALL DETECTED", "#7", "91.3%", "0.9134", "Webcam #0", "78°", "1.85"):
        assert expected in caption, f"Missing {expected!r} in caption: {caption}"

    decoded = cv2.imdecode(np.frombuffer(c["photo_bytes"], np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None and decoded.shape == (360, 640, 3)

    saved_snaps = list((tmp_path / "alerts").glob("fall_person7_*.jpg"))
    assert len(saved_snaps) == 1
    assert "SENT P#7 (sent=1)" in svc.status_summary


def test_per_person_cooldown_suppresses_duplicates_and_resets(tmp_path: Path) -> None:
    calls: list[dict] = []

    def fake_post(url, data=None, files=None, timeout=None):
        calls.append(data)
        resp = MagicMock()
        resp.status_code = 200
        resp.text = '{"ok":true}'
        return resp

    frame = _dummy_frame()
    with patch("telegram_alert.requests.post", side_effect=fake_post):
        svc = TelegramAlertService(_make_cfg(tmp_path, cooldown_seconds=60.0))

        assert svc.cooldown_remaining(1, now_mono=100.0) == 0.0
        # 1st alert at t=100.0 -> allowed
        assert svc.trigger_alert(frame, person_id=1, confidence=0.88, now_mono=100.0) is True
        # Within 60s window -> all suppressed
        assert svc.cooldown_remaining(1, now_mono=125.0) == pytest.approx(35.0)
        assert svc.trigger_alert(frame, person_id=1, confidence=0.92, now_mono=100.5) is False
        assert svc.trigger_alert(frame, person_id=1, confidence=0.95, now_mono=130.0) is False
        assert svc.trigger_alert(frame, person_id=1, confidence=0.97, now_mono=159.99) is False
        # Exactly at 60.0s boundary -> cooldown expired, allowed again
        assert svc.cooldown_remaining(1, now_mono=160.0) == 0.0
        assert svc.trigger_alert(frame, person_id=1, confidence=0.91, now_mono=160.0) is True
        # Immediately blocked again for the next 60s
        assert svc.trigger_alert(frame, person_id=1, confidence=0.93, now_mono=180.0) is False

        svc.close(drain_timeout=5.0)

    assert len(calls) == 2
    assert "sent=2" in svc.status_summary


def test_cooldown_is_independent_per_person(tmp_path: Path) -> None:
    calls: list[str] = []

    def fake_post(url, data=None, files=None, timeout=None):
        calls.append(data["caption"])
        resp = MagicMock()
        resp.status_code = 200
        resp.text = '{"ok":true}'
        return resp

    frame = _dummy_frame()
    with patch("telegram_alert.requests.post", side_effect=fake_post):
        svc = TelegramAlertService(_make_cfg(tmp_path, cooldown_seconds=60.0))

        assert svc.trigger_alert(frame, person_id=10, confidence=0.90, now_mono=10.0) is True
        # Person #11 must NOT be blocked by Person #10's active cooldown
        assert svc.trigger_alert(frame, person_id=11, confidence=0.87, now_mono=12.0) is True
        # Both are now independently cooling down
        assert svc.trigger_alert(frame, person_id=10, confidence=0.92, now_mono=20.0) is False
        assert svc.trigger_alert(frame, person_id=11, confidence=0.92, now_mono=20.0) is False

        svc.close(drain_timeout=5.0)

    assert len(calls) == 2
    assert "#10" in calls[0] and "#11" in calls[1]


def test_disabled_and_unconfigured_modes_make_zero_http_calls(tmp_path: Path) -> None:
    frame = _dummy_frame()
    with patch("telegram_alert.requests.post") as mock_post:
        # 1. Disabled mode
        svc_dis = TelegramAlertService(_make_cfg(tmp_path, enabled=False))
        assert svc_dis.is_configured is False
        assert svc_dis.trigger_alert(frame, person_id=1, confidence=0.95, now_mono=1.0) is False
        svc_dis.close(drain_timeout=5.0)
        assert svc_dis.status_summary.startswith("DISABLED")

        # 2. Unconfigured placeholder credentials -> dry-run saves snapshot locally, 0 HTTP calls
        svc_dry = TelegramAlertService(
            _make_cfg(
                tmp_path,
                bot_token="YOUR_TELEGRAM_BOT_TOKEN",
                chat_id="YOUR_TELEGRAM_CHAT_ID",
                save_snapshots_dir=str(tmp_path / "dry_snaps"),
            )
        )
        assert svc_dry.is_configured is False
        assert svc_dry.trigger_alert(frame, person_id=2, confidence=0.95, now_mono=10.0) is True
        # Cooldown still applies in dry-run mode
        assert svc_dry.trigger_alert(frame, person_id=2, confidence=0.95, now_mono=20.0) is False
        svc_dry.close(drain_timeout=5.0)
        assert "DRY-RUN P#2 (sent=0)" in svc_dry.status_summary
        assert len(list((tmp_path / "dry_snaps").glob("fall_person2_*.jpg"))) == 1

    mock_post.assert_not_called()


def test_http_error_and_network_exception_handled_gracefully(tmp_path: Path) -> None:
    frame = _dummy_frame()
    responses = [
        MagicMock(status_code=403, text='{"ok":false,"description":"Forbidden: bot was blocked"}'),
        requests.ConnectionError("Network unreachable"),
        MagicMock(status_code=200, text='{"ok":true}'),
    ]
    call_idx = {"i": 0}

    def flaky_post(url, data=None, files=None, timeout=None):
        item = responses[call_idx["i"]]
        call_idx["i"] += 1
        if isinstance(item, Exception):
            raise item
        return item

    with patch("telegram_alert.requests.post", side_effect=flaky_post):
        svc = TelegramAlertService(_make_cfg(tmp_path, cooldown_seconds=10.0))

        # 1. HTTP 403 -> worker survives
        assert svc.trigger_alert(frame, person_id=1, confidence=0.90, now_mono=0.0) is True
        # 2. ConnectionError -> worker survives
        assert svc.trigger_alert(frame, person_id=2, confidence=0.91, now_mono=1.0) is True
        # 3. Recovery -> 200 OK delivered
        assert svc.trigger_alert(frame, person_id=3, confidence=0.92, now_mono=2.0) is True

        svc.close(drain_timeout=5.0)

    assert call_idx["i"] == 3
    assert "SENT P#3 (sent=1)" in svc.status_summary


def test_queue_full_backpressure_and_thread_safe_cooldown(tmp_path: Path) -> None:
    frame = _dummy_frame()

    # Part A: Thread-safe cooldown under concurrent triggers for same person_id
    sent_count = {"n": 0}
    count_lock = threading.Lock()

    def ok_post(url, data=None, files=None, timeout=None):
        with count_lock:
            sent_count["n"] += 1
        resp = MagicMock()
        resp.status_code = 200
        resp.text = '{"ok":true}'
        return resp

    with patch("telegram_alert.requests.post", side_effect=ok_post):
        svc = TelegramAlertService(_make_cfg(tmp_path, cooldown_seconds=60.0))
        barrier = threading.Barrier(10)
        results: list[bool] = []
        res_lock = threading.Lock()

        def worker():
            barrier.wait()
            ok = svc.trigger_alert(frame, person_id=99, confidence=0.93, now_mono=500.0)
            with res_lock:
                results.append(ok)

        threads = [threading.Thread(target=worker) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        svc.close(drain_timeout=5.0)

    assert results.count(True) == 1
    assert results.count(False) == 9
    assert sent_count["n"] == 1

    # Part B: Queue backpressure drops gracefully without blocking when worker is stalled
    release_evt = threading.Event()
    entered_evt = threading.Event()

    def slow_post(url, data=None, files=None, timeout=None):
        entered_evt.set()
        release_evt.wait(timeout=3.0)
        resp = MagicMock()
        resp.status_code = 200
        resp.text = '{"ok":true}'
        return resp

    with patch("telegram_alert.requests.post", side_effect=slow_post):
        svc_bp = TelegramAlertService(_make_cfg(tmp_path, max_queue_size=1))
        # First alert enters slow_post immediately
        assert svc_bp.trigger_alert(frame, person_id=1, confidence=0.90, now_mono=1.0) is True
        assert entered_evt.wait(timeout=2.0)
        # Second alert fills the single queue slot
        assert svc_bp.trigger_alert(frame, person_id=2, confidence=0.90, now_mono=1.0) is True
        # Third alert overflows queue -> dropped cleanly (returns False)
        assert svc_bp.trigger_alert(frame, person_id=3, confidence=0.90, now_mono=1.0) is False
        release_evt.set()
        svc_bp.close(drain_timeout=5.0)
