"""
Central configuration module for the Real-Time Fall Detection System.

Edit the USER QUICK CONFIGURATION block below to set your Telegram credentials,
model checkpoint paths, and default video input source.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Union
from urllib.parse import urlsplit, urlunsplit

PROJECT_DIR = Path(__file__).resolve().parent


def _load_dotenv(env_path: Path) -> None:
    """Populate os.environ from a local .env file without overriding existing env vars."""
    if not env_path.is_file():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key:
                os.environ.setdefault(key, val)
    except OSError:
        pass


_load_dotenv(PROJECT_DIR / ".env")

# ==============================================================================
# USER QUICK CONFIGURATION BLOCK
# Configure Telegram credentials in `.env` (see `.env.example`) or environment variables.
# ==============================================================================

# 1. Telegram Bot Credentials (loaded from `.env` or environment variables)
TELEGRAM_BOT_TOKEN: str = os.getenv("TELEGRAM_BOT_TOKEN", "YOUR_TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID: str = os.getenv("TELEGRAM_CHAT_ID", "YOUR_TELEGRAM_CHAT_ID")

# 2. Model Checkpoint Paths
BILSTM_CHECKPOINT_PATH: str = str(PROJECT_DIR / "fall_bilstm_v2.pt")
YOLO_POSE_WEIGHTS: str = str(PROJECT_DIR / "yolo11n-pose.pt")

# 3. Input Video Source:
#    - Webcam index: 0, 1, ...
#    - RTSP stream:  "rtsp://username:password@192.168.1.100:554/stream1"
#    - Local video:  "/path/to/input_video.mp4"
VIDEO_SOURCE: Union[int, str] = 0

# 4. Runtime Device ("auto" selects cuda -> mps -> cpu)
INFERENCE_DEVICE: str = "auto"

# ==============================================================================
# DETAILED SYSTEM & KINEMATIC FILTER PARAMETERS
# ==============================================================================


@dataclass
class PoseTrackingConfig:
    """YOLOv11-Pose & multi-person tracker settings."""

    yolo_weights: str = YOLO_POSE_WEIGHTS
    tracker_config: str = "bytetrack.yaml"
    det_conf: float = 0.25
    det_iou: float = 0.50
    imgsz: int = 640
    # Keypoint & frame occlusion filtering (must match training threshold 0.20)
    min_keypoint_conf: float = 0.20
    min_frame_mean_conf: float = 0.20
    min_valid_keypoints: int = 4
    # Memory cleanup for tracks that leave the camera view
    max_lost_seconds: float = 4.0
    # Re-link window when ByteTrack switches ID due to rapid standing->horizontal bbox IoU drop
    id_switch_relink_seconds: float = 1.0


@dataclass
class BiLSTMConfig:
    """BiLSTM checkpoint & sliding-window inference settings."""

    checkpoint_path: str = BILSTM_CHECKPOINT_PATH
    # None = automatically use metadata stored inside fall_bilstm_v2.pt
    # (threshold=0.4581, seq_len=30, frame_stride=2, in_dim=108, hidden=96, dropout=0.35)
    override_threshold: float | None = None
    override_seq_len: int | None = None
    override_frame_stride: int | None = None
    # Minimum strided frames buffered before running inference (left-padded with first frame
    # until full 30-frame window is filled, enabling detection on short clips too)
    min_warmup_steps: int = 15


@dataclass
class AntiADLConfig:
    """
    Kinematic False-Positive Suppression (Anti-ADL Filter) rules.

    Eliminates false alarms from sitting, lying down slowly, bending, or crouching
    by requiring rapid core-body transition dynamics, consecutive positive BiLSTM
    windows, and a sustained post-impact horizontal posture.
    """

    # 1. Rapid posture transition gates (rejects slow lying down / gentle sitting)
    # Scale-normalized core keypoint speed (head/shoulders/hips, body-lengths per strided step)
    min_core_velocity: float = 0.085
    # Torso angular rate |dangle| in radians per strided step (from feature idx 106)
    min_torso_angle_rate: float = 0.085
    # Damped aspect ratio expansion rate daspect / (1 + prev_aspect^2) (from feature idx 107)
    min_damped_aspect_rate: float = 0.070
    # Raw aspect ratio expansion rate floor (from feature idx 107)
    min_raw_aspect_rate: float = 0.100
    # How long (seconds) a detected rapid impact impulse stays latched while verifying
    impulse_memory_seconds: float = 2.0

    # 2. Temporal persistence gate
    # Consecutive strided windows with model probability >= threshold (0.4581) required
    consecutive_positive_windows: int = 3

    # 3. Post-impact horizontal posture verification gate
    # Number of strided steps inspected after consecutive positive windows are met
    post_impact_window_steps: int = 6
    # Minimum strided steps inside that post-impact window that must be horizontal
    post_impact_min_horizontal_steps: int = 3

    # Horizontal posture geometric criteria
    horizontal_aspect_ratio: float = 1.05
    horizontal_torso_angle_rad: float = 0.82      # ~47 deg from vertical (catches 3D axial falls)
    strong_horizontal_torso_rad: float = 1.00     # ~57 deg from vertical
    min_aspect_for_strong_torso: float = 0.78     # blocks upright-legged waist bends
    upright_leg_block_rad: float = 0.65           # ~37 deg: vertical/bent-knee legs & kneeling -> ADL
    upright_leg_min_dy_ratio: float = 0.42        # min (ankle_y - hip_y) / h_px for upright/kneeling legs
    max_horizontal_torso_dy: float = 0.25         # max normalized (hip_y - shoulder_y)
    foreshortened_height_ratio: float = 0.55      # h_px / standing_ref_h_px for axial falls
    # Minimum recent pelvis/hip speed (body-lengths/step) to reject stationary-seat recliners & desk ducks
    min_hip_velocity: float = 0.015

    # 4. Recovery / reset criteria once a fall has been confirmed
    recovery_upright_steps: int = 8
    min_alert_display_seconds: float = 4.0


@dataclass
class TelegramConfig:
    """Asynchronous Telegram notification & per-person cooldown settings."""

    bot_token: str = TELEGRAM_BOT_TOKEN
    chat_id: str = TELEGRAM_CHAT_ID
    enabled: bool = True
    cooldown_seconds: float = 60.0
    request_timeout_seconds: float = 10.0
    max_queue_size: int = 32
    jpeg_quality: int = 90
    save_snapshots_dir: str | None = str(PROJECT_DIR / "alerts")


@dataclass
class DisplayConfig:
    """OpenCV real-time overlay and video recording settings."""

    show_window: bool = True
    window_name: str = "Real-Time Fall Detection (YOLOv11-Pose + ImprovedBiLSTM v2)"
    save_output_path: str | None = None
    draw_skeleton: bool = True
    rtsp_reconnect_delay_seconds: float = 2.0
    rtsp_max_reconnect_attempts: int = 30


@dataclass
class SystemConfig:
    """Top-level configuration container for the entire fall detection pipeline."""

    source: Union[int, str] = VIDEO_SOURCE
    device: str = INFERENCE_DEVICE
    pose: PoseTrackingConfig = field(default_factory=PoseTrackingConfig)
    bilstm: BiLSTMConfig = field(default_factory=BiLSTMConfig)
    anti_adl: AntiADLConfig = field(default_factory=AntiADLConfig)
    telegram: TelegramConfig = field(default_factory=TelegramConfig)
    display: DisplayConfig = field(default_factory=DisplayConfig)

    @property
    def source_label(self) -> str:
        if isinstance(self.source, int) and not isinstance(self.source, bool):
            return f"Webcam #{self.source}"
        src_str = str(self.source).strip()
        if src_str.isascii() and src_str.isdigit():
            return f"Webcam #{int(src_str)}"
        if src_str.lower().startswith(
            ("rtsp://", "rtsps://", "http://", "https://", "rtmp://")
        ):
            # Redact embedded userinfo credentials safely (supports '@' in password,
            # ignores '@' in query/path, and survives malformed IPv6 brackets).
            try:
                parts = urlsplit(src_str)
            except ValueError:
                scheme, rest = src_str.split("://", 1)
                auth_end = len(rest)
                for sep in ("/", "?", "#"):
                    idx = rest.find(sep)
                    if idx != -1:
                        auth_end = min(auth_end, idx)
                authority = rest[:auth_end]
                if "@" in authority:
                    host_part = authority.rsplit("@", 1)[1]
                    return f"{scheme}://***@{host_part}{rest[auth_end:]}"
                return src_str
            if "@" in parts.netloc:
                host_part = parts.netloc.rsplit("@", 1)[1]
                return urlunsplit(
                    (parts.scheme, f"***@{host_part}", parts.path, parts.query, parts.fragment)
                )
            return src_str
        return Path(src_str).name
