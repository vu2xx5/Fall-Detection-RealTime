"""
Unified video input reader supporting Webcams, RTSP/HTTP network streams,
and local video files.

- Local video files are decoded sequentially so every frame is evaluated without loss.
- Live RTSP/HTTP streams use a low-latency background grabber with automatic
  reconnection to prevent OpenCV decoder buffer lag during 24/7 operation.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Union
from urllib.parse import urlsplit, urlunsplit

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_NETWORK_SCHEMES: tuple[str, ...] = ("rtsp", "rtsps", "http", "https", "rtmp")


def redact_url_credentials(source: Union[int, str]) -> Union[int, str]:
    """Redact embedded user:password credentials from network stream URLs."""
    if isinstance(source, int):
        return source
    src_str = str(source).strip()
    if "://" not in src_str:
        return src_str
    try:
        parts = urlsplit(src_str)
    except ValueError:
        scheme, rest = src_str.split("://", 1)
        if scheme.lower() not in _NETWORK_SCHEMES:
            return src_str
        auth_end = len(rest)
        for sep in ("/", "?", "#"):
            idx = rest.find(sep)
            if idx != -1:
                auth_end = min(auth_end, idx)
        authority = rest[:auth_end]
        if "@" not in authority:
            return src_str
        host_part = authority.rsplit("@", 1)[1]
        return f"{scheme}://***@{host_part}{rest[auth_end:]}"

    if parts.scheme.lower() in _NETWORK_SCHEMES and "@" in parts.netloc:
        _, host_part = parts.netloc.rsplit("@", 1)
        return urlunsplit(
            (parts.scheme, f"***@{host_part}", parts.path, parts.query, parts.fragment)
        )
    return src_str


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
        self.reconnect_delay = reconnect_delay_seconds
        self.max_reconnect_attempts = max_reconnect_attempts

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

        fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.fps: float = fps if 1.0 <= fps <= 240.0 else 30.0
        self.width: int = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        self.height: int = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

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
                    ok, frame = cap.read()
                else:
                    ok, frame = False, None

                if ok and frame is not None:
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
                    old_cap.release()

                if self._stopped.wait(self.reconnect_delay):
                    break

                new_cap = self._open_capture()
                if self._stopped.is_set():
                    new_cap.release()
                    break
                with self._cap_lock:
                    self._cap = new_cap
        finally:
            with self._cap_lock:
                cap = self._cap
                self._cap = None
            if cap is not None:
                cap.release()
            with self._cond:
                self._stream_ended = True
                self._cond.notify_all()

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Read next video frame (sequential for files/webcam, latest-frame for RTSP)."""
        if not self.is_network_stream:
            with self._cap_lock:
                cap = self._cap
                if cap is None or self._stopped.is_set():
                    return False, None
                ok, frame = cap.read()
            if not ok or frame is None:
                return False, None
            return True, frame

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
