"""
Central configuration module for the Real-Time Fall Detection System.

Edit the USER QUICK CONFIGURATION block below to set your Telegram credentials,
model checkpoint paths, and default video input source.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Union

PROJECT_DIR = Path(__file__).resolve().parent


def _parse_dotenv_value(raw_val: str) -> str:
    """Parse a .env value, preserving '#' inside quotes and stripping unquoted inline comments."""
    val = raw_val.strip()
    if not val:
        return ""
    if val[0] in ('"', "'"):
        quote = val[0]
        end_idx = val.find(quote, 1)
        if end_idx != -1:
            return val[1:end_idx]
        return val[1:]
    if val.startswith("#"):
        return ""
    return re.split(r"\s+#", val, maxsplit=1)[0].strip()


def _load_dotenv(env_path: Path) -> None:
    """Populate os.environ from a local .env file without overriding existing env vars."""
    if not env_path.is_file():
        return
    try:
        content = env_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export") and len(line) > 6 and line[6] in (" ", "\t"):
            line = line[6:].strip()
        if "=" not in line:
            continue
        key, raw_val = line.split("=", 1)
        key = key.strip()
        val = _parse_dotenv_value(raw_val)
        if key:
            os.environ.setdefault(key, val)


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
# Prefer stronger yolo11s-pose.pt if available locally; fall back cleanly to base yolo11n-pose.pt
_PREFERRED_YOLO_WEIGHTS = PROJECT_DIR / "yolo11s-pose.pt"
YOLO_POSE_WEIGHTS: str = str(
    _PREFERRED_YOLO_WEIGHTS
    if _PREFERRED_YOLO_WEIGHTS.exists()
    else (PROJECT_DIR / "yolo11n-pose.pt")
)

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


_CUSTOM_TRACKER_CFG = PROJECT_DIR / "bytetrack_fall.yaml"
TRACKER_CONFIG_PATH: str = (
    str(_CUSTOM_TRACKER_CFG) if _CUSTOM_TRACKER_CFG.exists() else "bytetrack.yaml"
)


@dataclass
class PoseTrackingConfig:
    """YOLOv11-Pose & multi-person tracker settings."""

    yolo_weights: str = YOLO_POSE_WEIGHTS
    tracker_config: str = TRACKER_CONFIG_PATH
    # 0.15 aligns with bytetrack_fall.yaml track_low_thresh=0.15 for 2nd-stage track
    # recovery during occluded/horizontal falls while keeping new_track_thresh=0.18.
    det_conf: float = 0.15
    det_iou: float = 0.50
    imgsz: int = 640
    # Keypoint & frame occlusion filtering (`min_keypoint_conf=0.20` matches training;
    # `min_frame_mean_conf=0.32` rejects low-confidence clutter hallucinations while
    # preserving genuine partial-body detections with conf >= 0.40)
    min_keypoint_conf: float = 0.20
    min_frame_mean_conf: float = 0.32
    min_valid_keypoints: int = 4
    # Memory cleanup for tracks that leave the camera view
    max_lost_seconds: float = 4.0
    # Re-link window when ByteTrack switches ID due to rapid standing->horizontal bbox IoU drop
    id_switch_relink_seconds: float = 1.0
    # Extended recovery window when a person with active fall onset vanishes into heavy
    # motion blur / occlusion and reappears collapsed horizontally on the floor below
    blur_fall_relink_seconds: float = 3.5


@dataclass
class BiLSTMConfig:
    """BiLSTM checkpoint & sliding-window inference settings."""

    checkpoint_path: str = BILSTM_CHECKPOINT_PATH
    # Runtime inference backend: "auto" (by extension), "pytorch", "onnx", or "tensorrt"
    backend: str = "auto"
    # None = automatically use metadata stored inside fall_bilstm_v2.pt
    # (threshold=0.4581, seq_len=30, frame_stride=2, in_dim=108, hidden=96, dropout=0.35)
    override_threshold: float | None = None
    override_seq_len: int | None = None
    override_frame_stride: int | None = None
    # Minimum strided frames buffered before running AI inference (left-padded with first frame
    # until full 30-frame window is filled: 3 strided steps = ~0.13s at 30 FPS — just enough
    # for non-zero velocity & 2nd-order acceleration without showing a sluggish WARMUP phase)
    min_warmup_steps: int = 3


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
    # Minimum recent pelvis/hip speed & downward drop (body-lengths/step) to reject
    # stationary-seat recliners, rolling-chair scoots, desk slumps, and upward stand-up lunges
    min_hip_velocity: float = 0.015
    min_hip_downward_velocity: float = 0.0085

    # 4. Recovery / reset criteria once a fall has been confirmed
    recovery_upright_steps: int = 8
    min_alert_display_seconds: float = 4.0


@dataclass
class PitFallConfig:
    """
    Early-Plunge Vertical Drop (`PIT_FALL`) & Post-Collapse Static Occlusion (`OCCLUDED_FALL`)
    detector settings — enabled by default for both indoor rooms and outdoor streets.

    Runs at native camera FPS from the 3rd valid frame (~0.10-0.20s, bypassing the 8-step
    BiLSTM warmup barrier) to catch drivers stepping out of vehicles into open sewers/pits
    and violent falls disappearing beneath parked cars or stationary tables.
    """

    enabled: bool = True
    min_samples_for_plunge: int = 3
    plunge_window_seconds: float = 0.80
    # Whole-body vertical drop / bottom-up sink thresholds (in body-height ratios)
    min_head_drop_ratio: float = 0.42
    min_hip_drop_ratio: float = 0.30
    min_ankle_drop_ratio: float = 0.18
    min_downward_speed_body_per_sec: float = 1.35
    min_vertical_dominance: float = 1.25
    # Disappearance persistence windows before firing emergency alert
    vanish_confirm_seconds: float = 1.20
    hazard_vanish_confirm_seconds: float = 0.80
    hazard_head_drop_ratio: float = 0.34
    # Branch 3: Violent collapse disappearing behind/under static car or table
    occluded_collapse_confirm_seconds: float = 1.40
    occluded_collapse_min_torso_rad: float = 0.92  # ~53 deg (safely blocks 42 deg crouch traps)
    occluded_collapse_min_hip_drop_ratio: float = 0.25
    # Border exit guard margin (fraction of frame width/height)
    border_exit_margin_ratio: float = 0.04
    # How long to keep the red target marker visible on HUD after disappearance
    marker_display_seconds: float = 8.0


@dataclass
class OutdoorConfig:
    """
    Hanoi Urban Traffic & Outdoor Environment Protection settings (`--scene outdoor`).

    Uses Open-Vocabulary Pixel Segmentation (`YOLOE-11L-Seg` by default; pluggable with
    `yolo11l-seg.pt`, `rtdetr-l.pt`, `yolov8l-worldv2.pt`) to separate moving vs static
    vehicles, filter Hanoi motorcycles/scooters, filter animals/trees, and auto-detect
    open manholes / road pits as Dynamic Hazard Zones.
    """

    scene_mode: str = "indoor"                  # "indoor" | "outdoor"
    enable_env_model: bool = True               # Activated when scene_mode == "outdoor"
    env_model_weights: str = "yoloe-11l-seg.pt"
    env_fallback_weights: str = "yolo11l-seg.pt"
    env_detect_stride: int = 3
    env_imgsz: int = 640
    env_conf: float = 0.25
    min_person_height_px: float = 24.0
    roi_config_path: str | None = None
    pre_event_buffer_seconds: float = 3.5
    pre_event_sample_hz: float = 5.0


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
    # Optional realtime explainability overlay (Temporal Attention sparkline + Joint heatmap)
    explain_hud: bool = False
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
    pit_fall: PitFallConfig = field(default_factory=PitFallConfig)
    outdoor: OutdoorConfig = field(default_factory=OutdoorConfig)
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
            ("rtsp://", "rtsps://", "http://", "https://", "rtmp://", "rtmps://")
        ):
            from stream_loader import redact_url_credentials

            return str(redact_url_credentials(src_str))
        return Path(src_str).name
