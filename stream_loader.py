"""
Unified video input reader supporting Webcams, RTSP/HTTP network streams,
and local video files.

- Local video files are decoded sequentially so every frame is evaluated without loss.
- Live RTSP/HTTP streams use a low-latency background grabber with automatic
  reconnection to prevent OpenCV decoder buffer lag during 24/7 operation.
"""

from __future__ import annotations

import logging
import math
import os
import re
import threading
from typing import Union
from urllib.parse import unquote, urlsplit, urlunsplit

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_NETWORK_SCHEMES: tuple[str, ...] = ("rtsp", "rtsps", "http", "https", "rtmp", "rtmps")
_SENSITIVE_QUERY_KEYS: frozenset[str] = frozenset(
    {
        "password",
        "passwd",
        "pwd",
        "pass",
        "token",
        "access_token",
        "auth",
        "apikey",
        "api_key",
        "key",
        "secret",
        "sig",
        "signature",
    }
)
_HOST_PORT_RE = re.compile(r"^(?:\[[0-9a-fA-F:]+\]|[^:\[\]/\?#]+)(?::\d+)?$")
_AFTER_AT_HOST_RE = re.compile(r"^(?:\[[0-9a-fA-F:]+\]|[A-Za-z0-9._-]+)(?::\d+)?(?=$|[/?#])")


# Substring markers catch vendor-prefixed secrets (e.g. `X-Amz-Signature`, `X-Amz-Credential`,
# `X-Amz-Security-Token`, `client_secret`, `user_password`, `auth_token`).
_SENSITIVE_QUERY_SUBSTRINGS: tuple[str, ...] = (
    "password",
    "passwd",
    "token",
    "secret",
    "signature",
    "credential",
    "apikey",
    "api_key",
    "access_key",
)


def _is_sensitive_query_key(raw_key: str) -> bool:
    key = unquote(raw_key).strip().lower()
    if key in _SENSITIVE_QUERY_KEYS:
        return True
    return any(marker in key for marker in _SENSITIVE_QUERY_SUBSTRINGS)


def _redact_query_secrets(query: str) -> str:
    """Mask sensitive query parameter values without re-encoding unrelated params.

    Handles both `&` and legacy `;` parameter separators.
    """
    if not query:
        return query
    parts: list[str] = []
    for item in re.split(r"([&;])", query):
        if item not in ("&", ";") and "=" in item:
            raw_k, _ = item.split("=", 1)
            if _is_sensitive_query_key(raw_k):
                parts.append(f"{raw_k}=***")
                continue
        parts.append(item)
    return "".join(parts)


def _is_valid_frame(frame: object) -> bool:
    """Return True only for non-empty 2D/3D numpy image frames."""
    return (
        isinstance(frame, np.ndarray)
        and frame.size > 0
        and frame.ndim >= 2
        and frame.shape[0] > 0
        and frame.shape[1] > 0
    )


def _safe_positive_int(raw_val: object, default: int) -> int:
    """Convert OpenCV capture property to positive int, falling back safely on NaN/Inf/<=0."""
    try:
        val = float(raw_val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    if not math.isfinite(val) or val < 1.0:
        return default
    return int(round(val))


def redact_url_credentials(source: Union[int, str]) -> Union[int, str]:
    """Redact embedded user:password credentials and sensitive query params from network URLs."""
    if isinstance(source, int):
        return source
    src_str = str(source).strip()
    if "://" not in src_str:
        return src_str

    scheme, rest = src_str.split("://", 1)
    if scheme.lower() not in _NETWORK_SCHEMES:
        return src_str

    # Locate authority boundary before path/query/fragment
    auth_end = len(rest)
    for sep in ("/", "?", "#"):
        idx = rest.find(sep)
        if idx != -1:
            auth_end = min(auth_end, idx)
    authority = rest[:auth_end]
    tail = rest[auth_end:]

    # Handle embedded userinfo, including unencoded '?', '#', or '/' inside passwords
    redacted_rest = rest
    if "@" in authority:
        # Check whether an unencoded '?'/'#'/'/' after an '@' inside password caused a later '@host'
        has_later_host_at = False
        if tail and "@" in tail and not _HOST_PORT_RE.match(authority.rsplit("@", 1)[1]):
            for m in re.finditer("@", rest):
                if m.start() >= auth_end and _AFTER_AT_HOST_RE.match(rest[m.end() :]):
                    redacted_rest = f"***@{rest[m.end() :]}"
                    has_later_host_at = True
                    break
        if not has_later_host_at:
            host_part = authority.rsplit("@", 1)[1]
            redacted_rest = f"***@{host_part}{tail}"
    elif "@" in rest:
        # Authority has no '@', but could be `user:pass` truncated by unencoded '/', '?', or '#'
        path_before_q = tail.split("?", 1)[0].split("#", 1)[0]
        looks_like_userinfo = ":" in authority and (
            not _HOST_PORT_RE.match(authority) or "@" in path_before_q
        )
        if looks_like_userinfo:
            for m in re.finditer("@", rest):
                if _AFTER_AT_HOST_RE.match(rest[m.end() :]):
                    redacted_rest = f"***@{rest[m.end() :]}"
                    break

    candidate = f"{scheme}://{redacted_rest}"

    # Redact sensitive query-string secrets while preserving URL structure
    try:
        parts = urlsplit(candidate)
    except ValueError:
        if "?" not in candidate:
            return candidate
        before_q, after_q = candidate.split("?", 1)
        if "#" in after_q:
            q_part, frag = after_q.split("#", 1)
            return f"{before_q}?{_redact_query_secrets(q_part)}#{frag}"
        return f"{before_q}?{_redact_query_secrets(after_q)}"

    new_query = _redact_query_secrets(parts.query)
    if new_query != parts.query:
        return urlunsplit((parts.scheme, parts.netloc, parts.path, new_query, parts.fragment))
    return candidate


def normalize_video_source(source: Union[int, str]) -> tuple[Union[int, str], bool]:
    """
    Parse user source specification.

    Returns:
        (parsed_source, is_live_stream)
    """
    if isinstance(source, bool):
        raise ValueError("Video source must be an int camera index or non-empty str, not bool.")
    if isinstance(source, int):
        if source < 0:
            raise ValueError(f"Camera index must be non-negative, got {source}.")
        return source, True
    src_str = str(source).strip()
    if not src_str:
        raise ValueError("Video source cannot be empty.")
    if src_str.isascii() and src_str.isdigit():
        return int(src_str), True
    is_network = src_str.lower().startswith(
        tuple(f"{scheme}://" for scheme in _NETWORK_SCHEMES)
    )
    return src_str, is_network


class VideoStreamReader:
    """Unified context-managed frame reader for Webcam, RTSP, and local video files."""

    def __init__(
        self,
        source: Union[int, str],
        reconnect_delay_seconds: float = 2.0,
        max_reconnect_attempts: int = 30,
    ) -> None:
        try:
            self.parsed_source, self.is_live = normalize_video_source(source)
        except ValueError as exc:
            safe_src = redact_url_credentials(source) if isinstance(source, str) else source
            raise RuntimeError(
                f"Unable to open video source: {safe_src!r} ({exc})"
            ) from exc

        self._safe_source = redact_url_credentials(self.parsed_source)
        self.is_network_stream = isinstance(self.parsed_source, str) and self.is_live
        try:
            delay_val = float(reconnect_delay_seconds)
        except (TypeError, ValueError):
            delay_val = 2.0
        self.reconnect_delay = (
            delay_val if (math.isfinite(delay_val) and delay_val >= 0.0) else 2.0
        )
        try:
            attempts_val = int(max_reconnect_attempts)
        except (TypeError, ValueError):
            attempts_val = 30
        self.max_reconnect_attempts = max(0, attempts_val)

        if self.is_network_stream:
            os.environ.setdefault(
                "OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;5000000"
            )

        self._cap_lock = threading.Lock()
        self._cap: cv2.VideoCapture | None = self._open_capture()
        if not self._cap.isOpened():
            try:
                self._cap.release()
            finally:
                self._cap = None
            raise RuntimeError(f"Unable to open video source: {self._safe_source!r}")

        try:
            try:
                raw_fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
            except (TypeError, ValueError):
                raw_fps = 0.0
            self.fps: float = (
                raw_fps if (math.isfinite(raw_fps) and 1.0 <= raw_fps <= 240.0) else 30.0
            )
            self.width: int = _safe_positive_int(
                self._cap.get(cv2.CAP_PROP_FRAME_WIDTH), 640
            )
            self.height: int = _safe_positive_int(
                self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT), 480
            )
        except Exception:
            try:
                self._cap.release()
            finally:
                self._cap = None
            raise

        # Background latest-frame grabber only for network RTSP/HTTP streams
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._latest_frame: np.ndarray | None = None
        self._latest_seq: int = 0
        self._last_read_seq: int = 0
        self._stopped = threading.Event()
        self._stream_ended = False
        self._thread: threading.Thread | None = None

        if self.is_network_stream:
            self._thread = threading.Thread(
                target=self._rtsp_reader_loop,
                name="RTSPFrameGrabber",
                daemon=True,
            )
            self._thread.start()

    def _open_capture(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(self.parsed_source)
        if self.is_live:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _rtsp_reader_loop(self) -> None:
        failures = 0
        try:
            while not self._stopped.is_set():
                with self._cap_lock:
                    cap = self._cap

                if cap is not None and cap.isOpened():
                    try:
                        ok, frame = cap.read()
                    except Exception as exc:
                        logger.warning(
                            "RTSP stream %r read raised %s: %s",
                            self._safe_source,
                            type(exc).__name__,
                            exc,
                        )
                        ok, frame = False, None
                else:
                    ok, frame = False, None

                if ok and _is_valid_frame(frame):
                    failures = 0
                    with self._cond:
                        self._latest_frame = frame
                        self._latest_seq += 1
                        self._cond.notify_all()
                    continue

                if self._stopped.is_set():
                    break

                failures += 1
                if failures > self.max_reconnect_attempts:
                    logger.error(
                        "RTSP stream %r exceeded max reconnect attempts (%d).",
                        self._safe_source,
                        self.max_reconnect_attempts,
                    )
                    break

                logger.warning(
                    "Stream read failed (attempt %d/%d); reconnecting in %.1fs...",
                    failures,
                    self.max_reconnect_attempts,
                    self.reconnect_delay,
                )
                with self._cap_lock:
                    old_cap = self._cap
                    self._cap = None
                if old_cap is not None:
                    try:
                        old_cap.release()
                    except Exception:
                        pass

                if self._stopped.wait(self.reconnect_delay):
                    break

                try:
                    new_cap = self._open_capture()
                except Exception as exc:
                    logger.warning(
                        "RTSP stream %r reopen raised %s: %s",
                        self._safe_source,
                        type(exc).__name__,
                        exc,
                    )
                    new_cap = None
                if self._stopped.is_set():
                    if new_cap is not None:
                        new_cap.release()
                    break
                with self._cap_lock:
                    self._cap = new_cap
        finally:
            with self._cap_lock:
                cap = self._cap
                self._cap = None
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            with self._cond:
                self._stream_ended = True
                self._cond.notify_all()

    def grab(self) -> bool:
        """Advance a local video file by one frame without BGR decoding (no-op on live streams)."""
        if self.is_live or self.is_network_stream or self._stopped.is_set():
            return False
        with self._cap_lock:
            cap = self._cap
            if cap is None or self._stopped.is_set():
                return False
            try:
                return bool(cap.grab())
            except Exception:
                return False

    def skip_frames(self, count: int) -> int:
        """Skip up to `count` local video frames via `grab()` and return the count skipped."""
        if self.is_live or self.is_network_stream or self._stopped.is_set():
            return 0
        try:
            n = int(count)
        except (TypeError, ValueError):
            return 0
        if n <= 0:
            return 0
        skipped = 0
        for _ in range(n):
            if not self.grab():
                break
            skipped += 1
        return skipped

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Read next video frame (sequential for files/webcam, latest-frame for RTSP)."""
        if not self.is_network_stream:
            if not self.is_live:
                # Local video file: decode sequentially, skipping isolated corrupt 0-size frames
                corrupt_streak = 0
                while not self._stopped.is_set():
                    with self._cap_lock:
                        cap = self._cap
                        if cap is None or self._stopped.is_set():
                            return False, None
                        try:
                            ok, frame = cap.read()
                        except Exception:
                            return False, None
                    if not ok or frame is None:
                        return False, None
                    if _is_valid_frame(frame):
                        return True, frame
                    corrupt_streak += 1
                    if corrupt_streak >= 32:
                        logger.warning(
                            "Local video %r returned %d consecutive invalid frames; stopping.",
                            self._safe_source,
                            corrupt_streak,
                        )
                        return False, None
                return False, None

            # Live local webcam: survive transient dropped frames and reopen on sustained stalls
            failures = 0
            max_retries = max(1, self.max_reconnect_attempts)
            while not self._stopped.is_set():
                with self._cap_lock:
                    cap = self._cap
                    if self._stopped.is_set():
                        return False, None
                    if cap is None:
                        # A previous reopen attempt raised; keep counting toward
                        # max_retries instead of silently ending the live session.
                        ok, frame = False, None
                    else:
                        try:
                            ok, frame = cap.read()
                        except Exception as exc:
                            logger.warning(
                                "Webcam %r read raised %s: %s",
                                self._safe_source,
                                type(exc).__name__,
                                exc,
                            )
                            ok, frame = False, None

                if ok and _is_valid_frame(frame):
                    return True, frame

                if self._stopped.is_set():
                    return False, None

                failures += 1
                if failures > max_retries:
                    logger.error(
                        "Webcam %r exceeded max consecutive drop retries (%d).",
                        self._safe_source,
                        max_retries,
                    )
                    return False, None

                if failures < 3:
                    # Brief retry on existing handle for single-frame USB/AVFoundation glitches
                    if self._stopped.wait(min(self.reconnect_delay, 0.05)):
                        return False, None
                    continue

                logger.warning(
                    "Webcam %r stalled (attempt %d/%d); reopening...",
                    self._safe_source,
                    failures,
                    max_retries,
                )
                with self._cap_lock:
                    old_cap = self._cap
                    self._cap = None
                if old_cap is not None:
                    try:
                        old_cap.release()
                    except Exception:
                        pass
                if self._stopped.wait(self.reconnect_delay):
                    return False, None
                try:
                    new_cap = self._open_capture()
                except Exception:
                    new_cap = None
                if self._stopped.is_set():
                    if new_cap is not None:
                        new_cap.release()
                    return False, None
                with self._cap_lock:
                    self._cap = new_cap
            return False, None

        # Wait for a fresh frame from the RTSP background grabber without prematurely
        # terminating while active reconnect attempts are still in progress.
        while not self._stopped.is_set():
            with self._cond:
                if self._latest_frame is not None and self._latest_seq > self._last_read_seq:
                    self._last_read_seq = self._latest_seq
                    return True, self._latest_frame.copy()
                if self._stream_ended or self._stopped.is_set():
                    return False, None
                self._cond.wait(timeout=0.05)

        return False, None

    def release(self) -> None:
        self._stopped.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            if self._thread.is_alive():
                self._thread.join(timeout=2.0)
            # Only release _cap from caller thread if worker has exited, avoiding
            # a native C++ data race with an in-flight cap.read().
            if not self._thread.is_alive():
                with self._cap_lock:
                    cap = self._cap
                    self._cap = None
                if cap is not None:
                    cap.release()
        else:
            with self._cap_lock:
                cap = self._cap
                self._cap = None
            if cap is not None:
                cap.release()

    def __enter__(self) -> "VideoStreamReader":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()
