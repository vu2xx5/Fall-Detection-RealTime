"""
Asynchronous Telegram Alert Service with 60-second per-person cooldown.

Dispatches annotated snapshot images, human-readable timestamps, person IDs,
and fall confidence scores in a non-blocking background worker thread.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import math
import queue
import re
import threading
import time
import traceback
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np
import requests

from config import TelegramConfig

logger = logging.getLogger(__name__)

_MAX_CAPTION_LEN = 1024
_MAX_RETRY_AFTER_SECONDS = 5.0
_DEFAULT_MAX_SAVED_SNAPSHOTS = 1000
_BOT_URL_TOKEN_RE = re.compile(r"(/bot)[^/\s]+(/)")
_MAX_EXTRA_NOTE_LEN = 400


class _BotTokenRedactingFilter(logging.Filter):
    """Mask `/bot<TOKEN>/` URL segments in third-party (urllib3) DEBUG request logs."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:
            return True
        redacted = _BOT_URL_TOKEN_RE.sub(r"\1***\2", msg)
        if redacted != msg:
            record.msg = redacted
            record.args = None
        return True


_URLLIB3_TOKEN_FILTER = _BotTokenRedactingFilter()
_URLLIB3_LOGGER_NAMES = ("urllib3.connectionpool", "urllib3.connection", "urllib3.util.retry")


def _install_urllib3_token_filter() -> None:
    """Idempotently attach the token-redacting filter to urllib3 loggers.

    urllib3 logs the full request line (`POST /bot<TOKEN>/sendPhoto`) at DEBUG level, which
    would leak the bot token whenever the root logger runs at DEBUG.
    """
    for name in _URLLIB3_LOGGER_NAMES:
        lg = logging.getLogger(name)
        if _URLLIB3_TOKEN_FILTER not in lg.filters:
            lg.addFilter(_URLLIB3_TOKEN_FILTER)


def _finite_float(value: object, default: float = 0.0) -> float:
    """Coerce `value` to a finite float, returning `default` on None/NaN/Inf/non-numeric input."""
    try:
        out = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return default
    return out if math.isfinite(out) else default


def _clean_credential(value: object) -> str:
    """Coerce configured credential (str/int/None) safely to a trimmed string."""
    if value is None:
        return ""
    return str(value).strip()


def _is_telegram_ok_response(resp: object) -> bool:
    """Validate Telegram HTTP 200 JSON `{"ok": true}` while staying compatible with unit mocks."""
    if getattr(resp, "status_code", None) != 200:
        return False
    try:
        body = resp.json()  # type: ignore[attr-defined]
    except (ValueError, TypeError):
        return False
    except Exception:
        body = None
    if isinstance(body, dict):
        return body.get("ok") is True
    raw_text = getattr(resp, "text", None)
    if isinstance(raw_text, str):
        try:
            parsed = json.loads(raw_text)
            return isinstance(parsed, dict) and parsed.get("ok") is True
        except (ValueError, TypeError):
            return False
    return True


def _extract_retry_after(resp: object) -> float:
    """Parse Telegram HTTP 429 retry_after delay from JSON body or Retry-After header."""
    delay: float | None = None
    try:
        body = resp.json()  # type: ignore[attr-defined]
        if isinstance(body, dict):
            params = body.get("parameters")
            if isinstance(params, dict) and "retry_after" in params:
                delay = float(params["retry_after"])
    except Exception:
        pass
    if delay is None:
        raw_text = getattr(resp, "text", None)
        if isinstance(raw_text, str):
            try:
                parsed = json.loads(raw_text)
                if isinstance(parsed, dict):
                    params = parsed.get("parameters")
                    if isinstance(params, dict) and "retry_after" in params:
                        delay = float(params["retry_after"])
            except Exception:
                pass
    if delay is None:
        headers = getattr(resp, "headers", None)
        # requests returns CaseInsensitiveDict (a Mapping, NOT a dict subclass)
        if isinstance(headers, Mapping):
            ra = headers.get("Retry-After") or headers.get("retry-after")
            if ra is not None:
                try:
                    delay = float(ra)
                except (TypeError, ValueError):
                    pass
    if delay is None or not math.isfinite(delay):
        return 1.0
    return max(0.0, min(delay, _MAX_RETRY_AFTER_SECONDS))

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
    reserved_mono: float | None = None
    prev_mono: float | None = None
    event_type: str = "FALL"
    extra_note: str = ""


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
        self._max_saved_snapshots: int = _DEFAULT_MAX_SAVED_SNAPSHOTS
        self._queue: queue.Queue[AlertPayload | None] = queue.Queue(
            maxsize=max(1, cfg.max_queue_size)
        )
        self._closing = threading.Event()
        self._stop_event = threading.Event()
        self._total_dispatched = 0
        self._total_delivered = 0
        self._last_status_text = "READY" if self.is_configured else "CREDENTIALS UNSET"
        _install_urllib3_token_filter()

        self._snapshots_dir: Path | None = None
        if cfg.save_snapshots_dir:
            snap_dir = Path(cfg.save_snapshots_dir)
            try:
                snap_dir.mkdir(parents=True, exist_ok=True)
                self._snapshots_dir = snap_dir
            except OSError as exc:
                logger.warning(
                    "Could not create snapshot directory %r (%s); continuing in-memory only.",
                    cfg.save_snapshots_dir,
                    exc,
                )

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
        token = _clean_credential(self.cfg.bot_token)
        chat_id = _clean_credential(self.cfg.chat_id)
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
        if now_mono is None:
            now = time.monotonic()
        else:
            try:
                now = float(now_mono)
            except (TypeError, ValueError):
                now = time.monotonic()
            if not math.isfinite(now):
                now = time.monotonic()
        with self._lock:
            last = self._last_alert_mono_by_person.get(person_id)
            if last is None or not math.isfinite(last):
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
            if (not math.isfinite(ts)) or ts <= cutoff
        ]
        for pid in expired:
            del self._last_alert_mono_by_person[pid]
        self._last_prune_mono = mono_now

    def _rollback_cooldown_locked(
        self, person_id: int, reserved_mono: float, prev_mono: float | None
    ) -> None:
        """Restore prior cooldown state (caller must hold self._lock)."""
        if self._last_alert_mono_by_person.get(person_id) == reserved_mono:
            if prev_mono is None:
                self._last_alert_mono_by_person.pop(person_id, None)
            else:
                self._last_alert_mono_by_person[person_id] = prev_mono

    def _rollback_cooldown(
        self, person_id: int, reserved_mono: float, prev_mono: float | None
    ) -> None:
        """Restore prior cooldown state if an alert fails to encode, enqueue, or deliver."""
        with self._lock:
            self._rollback_cooldown_locked(person_id, reserved_mono, prev_mono)

    def _redact_token(self, text: str) -> str:
        """Mask the configured Telegram bot token (raw or URL-encoded) in error/log strings."""
        token = _clean_credential(self.cfg.bot_token)
        if token:
            text = text.replace(token, "***")
            for safe_chars in ("", ":"):
                encoded = quote(token, safe=safe_chars)
                if encoded and encoded != token:
                    text = text.replace(encoded, "***")
        return _BOT_URL_TOKEN_RE.sub(r"\1***\2", text)

    @staticmethod
    def _sanitize_md_code(value: str) -> str:
        """Strip/replace backticks and newlines so Markdown code spans remain valid."""
        return str(value).replace("`", "'").replace("\r", " ").replace("\n", " ")

    def _prune_old_snapshots_if_needed(self) -> None:
        """Cap local snapshot directory size during 24/7 operation."""
        snap_dir = self._snapshots_dir
        limit = self._max_saved_snapshots
        if snap_dir is None or limit <= 0:
            return
        try:
            files = sorted(
                snap_dir.glob("fall_person*.jpg"),
                key=lambda p: p.stat().st_mtime,
            )
            excess = len(files) - limit
            for old_file in files[: max(0, excess)]:
                old_file.unlink(missing_ok=True)
        except OSError:
            pass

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
        event_type: str = "FALL",
        extra_note: str = "",
    ) -> bool:
        """
        Check the 60s per-person cooldown and asynchronously enqueue a Telegram alert.

        Returns:
            True if the alert passed cooldown and was queued for delivery;
            False if suppressed by cooldown, invalid input, shutdown, or queue backpressure.
        """
        if not self.cfg.enabled or self._closing.is_set() or self._stop_event.is_set():
            return False

        try:
            person_id = int(person_id)
        except (TypeError, ValueError, OverflowError):
            logger.error("Invalid person_id %r; skipping alert.", person_id)
            return False

        # Sanitize numeric payload fields BEFORE reserving cooldown, so malformed values
        # (None/str/NaN) can never raise after the reservation and leak a stuck cooldown.
        safe_conf = _finite_float(confidence)
        safe_angle = _finite_float(torso_angle_rad)
        safe_aspect = _finite_float(aspect_ratio)

        # Validate timestamps before touching cooldown state
        if now_mono is None:
            mono_now = time.monotonic()
        else:
            try:
                mono_now = float(now_mono)
            except (TypeError, ValueError):
                mono_now = time.monotonic()
            if not math.isfinite(mono_now):
                mono_now = time.monotonic()

        try:
            wall_now = time.time() if timestamp_wall is None else float(timestamp_wall)
            if not math.isfinite(wall_now):
                logger.error("Non-finite timestamp_wall for Person #%d; skipping alert.", person_id)
                return False
            dt_local = dt.datetime.fromtimestamp(wall_now).astimezone()
        except (OSError, OverflowError, TypeError, ValueError) as exc:
            logger.error("Invalid timestamp_wall for Person #%d: %s", person_id, exc)
            return False

        with self._lock:
            if self._closing.is_set() or self._stop_event.is_set():
                return False
            self._prune_expired_cooldowns_locked(mono_now)
            prev_mono = self._last_alert_mono_by_person.get(person_id)
            if (
                prev_mono is not None
                and math.isfinite(prev_mono)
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

        ts_human = dt_local.strftime("%Y-%m-%d %H:%M:%S %Z")
        ts_file = f"{dt_local.strftime('%Y%m%d_%H%M%S')}_{dt_local.microsecond // 1000:03d}_{snap_seq:04d}"

        if not isinstance(annotated_frame, np.ndarray) or annotated_frame.size == 0:
            logger.error("Failed to JPEG-encode snapshot for Person #%d: invalid/empty frame", person_id)
            self._rollback_cooldown(person_id, mono_now, prev_mono)
            return False

        try:
            ok, enc = cv2.imencode(
                ".jpg",
                annotated_frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), int(self.cfg.jpeg_quality)],
            )
        except (cv2.error, TypeError, ValueError) as exc:
            logger.error("Failed to JPEG-encode snapshot for Person #%d: %s", person_id, exc)
            self._rollback_cooldown(person_id, mono_now, prev_mono)
            return False
        if not ok:
            logger.error("Failed to JPEG-encode snapshot for Person #%d", person_id)
            self._rollback_cooldown(person_id, mono_now, prev_mono)
            return False
        jpeg_bytes = enc.tobytes()

        saved_path: str | None = None
        out_file: Path | None = None
        if self._snapshots_dir is not None:
            out_file = self._snapshots_dir / f"fall_person{person_id}_{ts_file}.jpg"
            saved_path = str(out_file)

        payload = AlertPayload(
            person_id=person_id,
            confidence=safe_conf,
            timestamp_str=ts_human,
            source_label=source_label,
            jpeg_bytes=jpeg_bytes,
            torso_angle_deg=float(np.degrees(safe_angle)),
            aspect_ratio=safe_aspect,
            saved_path=saved_path,
            reserved_mono=mono_now,
            prev_mono=prev_mono,
            event_type=str(event_type or "FALL"),
            extra_note=str(extra_note or ""),
        )

        # Atomically check shutdown state and enqueue under self._lock so close() cannot
        # race ahead with sentinel None and strand an alert that returned True.
        with self._lock:
            if (
                self._closing.is_set()
                or self._stop_event.is_set()
                or not self._worker.is_alive()
            ):
                self._rollback_cooldown_locked(person_id, mono_now, prev_mono)
                return False
            try:
                self._queue.put_nowait(payload)
                self._total_dispatched += 1
            except queue.Full:
                self._rollback_cooldown_locked(person_id, mono_now, prev_mono)
                logger.warning(
                    "Telegram alert queue full; dropping alert for Person #%d", person_id
                )
                return False

        # Only persist snapshot to disk AFTER enqueue succeeds (prevents orphan JPEGs on queue.Full)
        if out_file is not None:
            try:
                self._snapshots_dir.mkdir(parents=True, exist_ok=True)
                out_file.write_bytes(jpeg_bytes)
                if snap_seq % 50 == 0:
                    self._prune_old_snapshots_if_needed()
            except OSError as exc:
                logger.warning("Could not save local alert snapshot: %s", exc)

        return True

    def _build_caption(self, payload: AlertPayload) -> str:
        """Format Telegram Markdown caption strictly within the 1024-character API limit."""
        safe_ts = self._sanitize_md_code(payload.timestamp_str)
        safe_src = self._sanitize_md_code(payload.source_label)

        def _render(src_text: str) -> str:
            if payload.event_type == "PIT_FALL":
                header = "🚨 *FALL DETECTED — SUDDEN DROP / PIT FALL!*"
            elif payload.event_type == "OCCLUDED_FALL":
                header = "🚨 *FALL DETECTED — OCCLUDED COLLAPSE!*"
            else:
                header = "🚨 *FALL DETECTED*"
            lines = [
                header,
                f"• *Person ID:* `#{payload.person_id}`",
                f"• *Confidence:* `{payload.confidence * 100.0:.1f}%` (`{payload.confidence:.4f}`)",
                f"• *Timestamp:* `{safe_ts}`",
                f"• *Source:* `{src_text}`",
                f"• *Posture:* `tilt={payload.torso_angle_deg:.0f}°, aspect={payload.aspect_ratio:.2f}`",
            ]
            if payload.extra_note:
                safe_note = self._sanitize_md_code(payload.extra_note)
                if len(safe_note) > _MAX_EXTRA_NOTE_LEN:
                    # Hard caption slicing could cut through a `code span` and make
                    # Telegram reject the whole alert with HTTP 400 (can't parse entities).
                    safe_note = safe_note[: _MAX_EXTRA_NOTE_LEN - 3] + "..."
                lines.append(f"• *Details:* `{safe_note}`")
            return "\n".join(lines)

        caption = _render(safe_src)
        if len(caption) <= _MAX_CAPTION_LEN:
            return caption

        overhead = len(_render(""))
        avail = _MAX_CAPTION_LEN - overhead
        if avail >= 4:
            truncated_src = safe_src[: avail - 3] + "..."
            caption = _render(truncated_src)
        return caption[:_MAX_CAPTION_LEN]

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

        token = _clean_credential(self.cfg.bot_token)
        chat_id = _clean_credential(self.cfg.chat_id)
        url = f"https://api.telegram.org/bot{token}/sendPhoto"
        caption = self._build_caption(payload)
        data = {
            "chat_id": chat_id,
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

        max_attempts = 2  # Allow 1 automatic retry for HTTP 429 rate limits
        for attempt in range(max_attempts):
            try:
                resp = requests.post(
                    url,
                    data=data,
                    files=files,
                    timeout=self.cfg.request_timeout_seconds,
                )
            except requests.RequestException as exc:
                logger.error(
                    "Telegram network error for Person #%d: %s",
                    payload.person_id,
                    self._redact_token(str(exc)),
                )
                with self._lock:
                    self._last_status_text = "NET ERR"
                if payload.reserved_mono is not None:
                    self._rollback_cooldown(
                        payload.person_id, payload.reserved_mono, payload.prev_mono
                    )
                return False

            if resp.status_code == 200 and _is_telegram_ok_response(resp):
                with self._lock:
                    self._total_delivered += 1
                    self._last_status_text = f"SENT P#{payload.person_id}"
                logger.info(
                    "Telegram fall alert delivered for Person #%d (conf=%.3f)",
                    payload.person_id,
                    payload.confidence,
                )
                return True

            if resp.status_code == 429 and attempt + 1 < max_attempts:
                retry_after = _extract_retry_after(resp)
                logger.warning(
                    "Telegram rate limited (HTTP 429) for Person #%d; retrying after %.2fs.",
                    payload.person_id,
                    retry_after,
                )
                if retry_after > 0.0 and self._stop_event.wait(retry_after):
                    break
                continue

            if 500 <= resp.status_code < 600 and attempt + 1 < max_attempts:
                logger.warning(
                    "Telegram server error (HTTP %d) for Person #%d; retrying once...",
                    resp.status_code,
                    payload.person_id,
                )
                if self._stop_event.wait(0.25):
                    break
                continue

            raw_text = resp.text if isinstance(getattr(resp, "text", None), str) else str(resp)
            logger.error(
                "Telegram API error (HTTP %d): %s",
                resp.status_code,
                self._redact_token(raw_text[:300]),
            )
            with self._lock:
                self._last_status_text = (
                    "INVALID RESP" if resp.status_code == 200 else f"HTTP {resp.status_code} ERR"
                )
            if payload.reserved_mono is not None:
                self._rollback_cooldown(
                    payload.person_id, payload.reserved_mono, payload.prev_mono
                )
            return False

        if payload.reserved_mono is not None:
            self._rollback_cooldown(payload.person_id, payload.reserved_mono, payload.prev_mono)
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
            except Exception as exc:
                # NOTE: never use logger.exception()/exc_info here — the raw traceback embeds
                # str(exc), which may contain https://api.telegram.org/bot<TOKEN>/sendPhoto.
                tb_text = "".join(
                    traceback.format_exception(type(exc), exc, exc.__traceback__)
                )
                logger.error(
                    "Unexpected error in TelegramAlertWorker for Person #%d: %s\n%s",
                    item.person_id,
                    self._redact_token(f"{type(exc).__name__}: {exc}"),
                    self._redact_token(tb_text),
                )
                if self.is_configured and item.reserved_mono is not None:
                    self._rollback_cooldown(
                        item.person_id, item.reserved_mono, item.prev_mono
                    )
                with self._lock:
                    self._last_status_text = "WORKER ERR"
            finally:
                self._queue.task_done()

    def close(self, drain_timeout: float = 5.0) -> None:
        """Flush queued alerts on graceful shutdown."""
        with self._lock:
            if self._closing.is_set() or self._stop_event.is_set():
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
