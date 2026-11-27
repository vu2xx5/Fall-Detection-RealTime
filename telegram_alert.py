"""
Asynchronous Telegram Alert Service with 60-second per-person cooldown.

Dispatches annotated snapshot images, human-readable timestamps, person IDs,
and fall confidence scores in a non-blocking background worker thread.
"""

from __future__ import annotations

import datetime as dt
import logging
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import requests

from config import TelegramConfig

logger = logging.getLogger(__name__)

PLACEHOLDER_TOKENS = {
    "",
    "YOUR_TELEGRAM_BOT_TOKEN",
    "YOUR_BOT_TOKEN",
    "INSERT_BOT_TOKEN_HERE",
}
PLACEHOLDER_CHATS = {
    "",
    "YOUR_TELEGRAM_CHAT_ID",
    "YOUR_CHAT_ID",
    "INSERT_CHAT_ID_HERE",
}


@dataclass(frozen=True)
class AlertPayload:
    """Immutable alert job queued for background HTTP delivery to Telegram."""

    person_id: int
    confidence: float
    timestamp_str: str
    source_label: str
    jpeg_bytes: bytes
    torso_angle_deg: float
    aspect_ratio: float
    saved_path: str | None = None


class TelegramAlertService:
    """
    Non-blocking Telegram alert dispatcher.

    - Enforces a strict per-person cooldown (default: 60 seconds) using monotonic time.
    - Encodes the annotated OpenCV frame immediately on the caller thread (<1 ms) to
      prevent race conditions on shared frame buffers, then dispatches network I/O
      on a dedicated background thread.
    """

    def __init__(self, cfg: TelegramConfig) -> None:
        self.cfg = cfg
        self._lock = threading.Lock()
        self._last_alert_mono_by_person: dict[int, float] = {}
        self._last_prune_mono: float = -1e9
        self._snapshot_seq: int = 0
        self._queue: queue.Queue[AlertPayload | None] = queue.Queue(
            maxsize=max(1, cfg.max_queue_size)
        )
        self._closing = threading.Event()
        self._stop_event = threading.Event()
        self._total_dispatched = 0
        self._total_delivered = 0
        self._last_status_text = "READY" if self.is_configured else "CREDENTIALS UNSET"

        if cfg.save_snapshots_dir:
            Path(cfg.save_snapshots_dir).mkdir(parents=True, exist_ok=True)

        self._worker = threading.Thread(
            target=self._worker_loop,
            name="TelegramAlertWorker",
            daemon=True,
        )
        self._worker.start()

        if not cfg.enabled:
            self._last_status_text = "DISABLED"
            logger.info("Telegram alerts are disabled in configuration.")
        elif not self.is_configured:
            logger.warning(
                "Telegram credentials not configured yet (set TELEGRAM_BOT_TOKEN and "
                "TELEGRAM_CHAT_ID in config.py or environment variables). "
                "Local snapshots and cooldown tracking remain active."
            )

    @property
    def is_configured(self) -> bool:
        token = (self.cfg.bot_token or "").strip()
        chat_id = (self.cfg.chat_id or "").strip()
        return (
            self.cfg.enabled
            and token not in PLACEHOLDER_TOKENS
            and chat_id not in PLACEHOLDER_CHATS
        )

    @property
    def status_summary(self) -> str:
        with self._lock:
            return f"{self._last_status_text} (sent={self._total_delivered})"

    def cooldown_remaining(self, person_id: int, now_mono: float | None = None) -> float:
        """Return remaining cooldown in seconds for `person_id` (0.0 if ready)."""
        now = time.monotonic() if now_mono is None else now_mono
        with self._lock:
            last = self._last_alert_mono_by_person.get(person_id)
            if last is None:
                return 0.0
            rem = self.cfg.cooldown_seconds - (now - last)
            return max(0.0, rem)

    def _prune_expired_cooldowns_locked(self, mono_now: float) -> None:
        """Evict expired per-person cooldown entries periodically to bound memory."""
        interval = max(self.cfg.cooldown_seconds, 60.0)
        if len(self._last_alert_mono_by_person) < 64 and abs(
            mono_now - self._last_prune_mono
        ) < interval:
            return
        cutoff = mono_now - self.cfg.cooldown_seconds
        expired = [
            pid
            for pid, ts in self._last_alert_mono_by_person.items()
            if ts <= cutoff
        ]
        for pid in expired:
            del self._last_alert_mono_by_person[pid]
        self._last_prune_mono = mono_now

    def _rollback_cooldown(
        self, person_id: int, reserved_mono: float, prev_mono: float | None
    ) -> None:
        """Restore prior cooldown state if an alert fails to encode or enqueue."""
        with self._lock:
            if self._last_alert_mono_by_person.get(person_id) == reserved_mono:
                if prev_mono is None:
                    self._last_alert_mono_by_person.pop(person_id, None)
                else:
                    self._last_alert_mono_by_person[person_id] = prev_mono

    def _redact_token(self, text: str) -> str:
        """Mask the configured Telegram bot token in error/log strings."""
        token = (self.cfg.bot_token or "").strip()
        if token:
            text = text.replace(token, "***")
        return text

    @staticmethod
    def _sanitize_md_code(value: str) -> str:
        """Strip/replace backticks and newlines so Markdown code spans remain valid."""
        return str(value).replace("`", "'").replace("\r", " ").replace("\n", " ")

    def trigger_alert(
        self,
        annotated_frame: np.ndarray,
        person_id: int,
        confidence: float,
        source_label: str = "Camera",
        torso_angle_rad: float = 0.0,
        aspect_ratio: float = 0.0,
        timestamp_wall: float | None = None,
        now_mono: float | None = None,
    ) -> bool:
        """
        Check the 60s per-person cooldown and asynchronously enqueue a Telegram alert.

        Returns:
            True if the alert passed cooldown and was queued for delivery;
            False if suppressed by cooldown or queue backpressure.
        """
        if not self.cfg.enabled or self._closing.is_set() or self._stop_event.is_set():
            return False

        mono_now = time.monotonic() if now_mono is None else now_mono
        wall_now = time.time() if timestamp_wall is None else timestamp_wall

        with self._lock:
            self._prune_expired_cooldowns_locked(mono_now)
            prev_mono = self._last_alert_mono_by_person.get(person_id)
            if (
                prev_mono is not None
                and (mono_now - prev_mono) < self.cfg.cooldown_seconds
            ):
                remaining = self.cfg.cooldown_seconds - (mono_now - prev_mono)
                logger.debug(
                    "Telegram cooldown active for Person #%d (%.1fs remaining).",
                    person_id,
                    remaining,
                )
                return False
            # Reserve cooldown slot immediately to block duplicate triggers on next frames
            self._last_alert_mono_by_person[person_id] = mono_now
            self._snapshot_seq += 1
            snap_seq = self._snapshot_seq

        dt_local = dt.datetime.fromtimestamp(wall_now).astimezone()
        ts_human = dt_local.strftime("%Y-%m-%d %H:%M:%S %Z")
        ts_file = f"{dt_local.strftime('%Y%m%d_%H%M%S')}_{dt_local.microsecond // 1000:03d}_{snap_seq:04d}"

        try:
            ok, enc = cv2.imencode(
                ".jpg",
                annotated_frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), int(self.cfg.jpeg_quality)],
            )
        except cv2.error as exc:
            logger.error("Failed to JPEG-encode snapshot for Person #%d: %s", person_id, exc)
            self._rollback_cooldown(person_id, mono_now, prev_mono)
            return False
        if not ok:
            logger.error("Failed to JPEG-encode snapshot for Person #%d", person_id)
            self._rollback_cooldown(person_id, mono_now, prev_mono)
            return False
        jpeg_bytes = enc.tobytes()

        saved_path: str | None = None
        if self.cfg.save_snapshots_dir:
            out_file = (
                Path(self.cfg.save_snapshots_dir)
                / f"fall_person{person_id}_{ts_file}.jpg"
            )
            try:
                out_file.write_bytes(jpeg_bytes)
                saved_path = str(out_file)
            except OSError as exc:
                logger.warning("Could not save local alert snapshot: %s", exc)

        payload = AlertPayload(
            person_id=person_id,
            confidence=float(confidence),
            timestamp_str=ts_human,
            source_label=source_label,
            jpeg_bytes=jpeg_bytes,
            torso_angle_deg=float(np.degrees(torso_angle_rad)),
            aspect_ratio=float(aspect_ratio),
            saved_path=saved_path,
        )

        try:
            self._queue.put_nowait(payload)
            with self._lock:
                self._total_dispatched += 1
            return True
        except queue.Full:
            self._rollback_cooldown(person_id, mono_now, prev_mono)
            logger.warning(
                "Telegram alert queue full; dropping alert for Person #%d", person_id
            )
            return False

    def _send_telegram_photo(self, payload: AlertPayload) -> bool:
        """Execute blocking HTTP POST to Telegram Bot API inside worker thread."""
        if not self.is_configured:
            logger.info(
                "[DRY-RUN ALERT] Person #%d | conf=%.2f%% | time=%s | snapshot=%s",
                payload.person_id,
                payload.confidence * 100.0,
                payload.timestamp_str,
                payload.saved_path or "in-memory",
            )
            with self._lock:
                self._last_status_text = f"DRY-RUN P#{payload.person_id}"
            return False

        url = f"https://api.telegram.org/bot{self.cfg.bot_token.strip()}/sendPhoto"
        safe_ts = self._sanitize_md_code(payload.timestamp_str)
        safe_src = self._sanitize_md_code(payload.source_label)
        caption = (
            "🚨 *FALL DETECTED*\n"
            f"• *Person ID:* `#{payload.person_id}`\n"
            f"• *Confidence:* `{payload.confidence * 100.0:.1f}%` (`{payload.confidence:.4f}`)\n"
            f"• *Timestamp:* `{safe_ts}`\n"
            f"• *Source:* `{safe_src}`\n"
            f"• *Posture:* `tilt={payload.torso_angle_deg:.0f}°, aspect={payload.aspect_ratio:.2f}`"
        )
        data = {
            "chat_id": self.cfg.chat_id.strip(),
            "caption": caption,
            "parse_mode": "Markdown",
        }
        files = {
            "photo": (
                f"fall_person_{payload.person_id}.jpg",
                payload.jpeg_bytes,
                "image/jpeg",
            )
        }

        try:
            resp = requests.post(
                url,
                data=data,
                files=files,
                timeout=self.cfg.request_timeout_seconds,
            )
            if resp.status_code == 200:
                with self._lock:
                    self._total_delivered += 1
                    self._last_status_text = f"SENT P#{payload.person_id}"
                logger.info(
                    "Telegram fall alert delivered for Person #%d (conf=%.3f)",
                    payload.person_id,
                    payload.confidence,
                )
                return True

            logger.error(
                "Telegram API error (HTTP %d): %s",
                resp.status_code,
                self._redact_token(resp.text[:300]),
            )
            with self._lock:
                self._last_status_text = f"HTTP {resp.status_code} ERR"
            return False
        except requests.RequestException as exc:
            logger.error(
                "Telegram network error for Person #%d: %s",
                payload.person_id,
                self._redact_token(str(exc)),
            )
            with self._lock:
                self._last_status_text = "NET ERR"
            return False

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                if self._closing.is_set():
                    item = self._queue.get_nowait()
                else:
                    item = self._queue.get(timeout=0.1)
            except queue.Empty:
                if self._closing.is_set():
                    break
                continue

            if item is None:
                self._queue.task_done()
                break

            try:
                self._send_telegram_photo(item)
            finally:
                self._queue.task_done()

    def close(self, drain_timeout: float = 5.0) -> None:
        """Flush queued alerts on graceful shutdown."""
        if self._stop_event.is_set():
            return
        self._closing.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            # Queue is full; worker will drain all pending items and exit on Empty
            # once _closing is set without dropping queued alerts.
            pass
        self._worker.join(timeout=drain_timeout)
        self._stop_event.set()
