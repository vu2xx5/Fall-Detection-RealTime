"""
Production Real-Time Fall Detection System — Main Entrypoint.

Pipeline:
  1. Load `fall_bilstm_v2.pt` checkpoint metadata & rebuild `ImprovedBiLSTM` (108->96, 2L BiLSTM,
     Attention + Max Pooling, dropout=0.35, threshold=0.4581, seq_len=30, stride=2).
  2. Run `yolo11n-pose.pt` multi-person tracking (`persist=True`) on Webcam, RTSP, or local video.
  3. Maintain per-person strided sliding windows, ignoring noisy/occluded frames (conf < 0.20),
     computing exact 52-dim `normalize_frame` + 108-dim `build_features` standardized by (x - mean)/std.
  4. Apply Kinematic Anti-ADL Filter (core velocity, torso angle rate `dangle`, aspect change `daspect`,
     consecutive positive windows, and post-impact horizontal posture check).
  5. Dispatch instant asynchronous Telegram photo alerts with 60s per-person cooldown.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from anti_adl import MultiPersonFallTracker
from config import PROJECT_DIR, SystemConfig
from edge_runtime import load_fall_classifier
from model import FallBiLSTMClassifier, resolve_device
from outdoor_guard import (
    HeavySceneGuard,
    PreEventFrameBuffer,
    ROIZoneManager,
    filter_outdoor_clutter_detections,
)
from stream_loader import VideoStreamReader
from telegram_alert import TelegramAlertService
from visualizer import render_frame_overlay


def _resolve_yolo_weights(weights_spec: str, fallback_model: str) -> str:
    """Resolve YOLO weights against CWD and PROJECT_DIR without silently overriding explicit names."""
    spec = str(weights_spec or "").strip()
    proj_fallback = PROJECT_DIR / fallback_model
    resolved_fallback = str(proj_fallback) if proj_fallback.exists() else fallback_model
    if not spec:
        return resolved_fallback

    candidate = Path(spec)
    if candidate.exists():
        return str(candidate)

    proj_candidate = PROJECT_DIR / spec
    if proj_candidate.exists():
        return str(proj_candidate)

    # Preserve bare Ultralytics hub model names (e.g. 'yolo11m-pose.pt', 'yolo11l-pose.pt')
    if candidate.parent == Path("."):
        return spec

    logging.getLogger("FallDetectionEngine").warning(
        "Requested YOLO weights not found at %r; falling back to %r.",
        spec,
        resolved_fallback,
    )
    return resolved_fallback


def _resolve_tracker_config(tracker_spec: str) -> str:
    """Resolve tracker YAML path against CWD and PROJECT_DIR."""
    spec = str(tracker_spec or "").strip()
    if not spec:
        return "bytetrack.yaml"
    candidate = Path(spec)
    if candidate.exists():
        return str(candidate)
    proj_candidate = PROJECT_DIR / spec
    if proj_candidate.exists():
        return str(proj_candidate)
    return spec


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


class FallDetectionEngine:
    """End-to-end real-time multi-person fall detection orchestrator."""

    def __init__(self, config: SystemConfig) -> None:
        self.cfg = config
        self.logger = logging.getLogger(self.__class__.__name__)

        self.device = resolve_device(config.device)
        self.device_str = str(self.device)

        # 1. Load classifier checkpoint (PyTorch single/ensemble .pt, ONNX .onnx, or TensorRT .engine)
        self.classifier = load_fall_classifier(
            checkpoint_path=config.bilstm.checkpoint_path,
            device=self.device,
            backend=config.bilstm.backend,
            override_threshold=config.bilstm.override_threshold,
            override_seq_len=config.bilstm.override_seq_len,
            override_frame_stride=config.bilstm.override_frame_stride,
        )
        self.backend_name = getattr(self.classifier, "backend_name", "pytorch")

        # 2. Load YOLOv11-Pose model (supports .pt, .onnx, and TensorRT .engine)
        yolo_target = _resolve_yolo_weights(
            config.pose.yolo_weights, self.classifier.meta.pose_model
        )
        self._tracker_config = _resolve_tracker_config(config.pose.tracker_config)
        self.logger.info(
            "Loading YOLO pose model: %s on %s (classifier backend=%s)",
            yolo_target,
            self.device_str,
            self.backend_name,
        )
        if str(yolo_target).lower().endswith((".onnx", ".engine", ".trt")):
            self.pose_model = YOLO(yolo_target, task="pose")
        else:
            self.pose_model = YOLO(yolo_target)

        # 3. Initialize per-person sliding window, Anti-ADL & Early-Plunge PIT_FALL / OCCLUDED_FALL tracker
        self.fall_tracker = MultiPersonFallTracker(
            classifier=self.classifier,
            pose_cfg=config.pose,
            bilstm_cfg=config.bilstm,
            anti_adl_cfg=config.anti_adl,
            collect_explanations=config.display.explain_hud,
            pit_fall_cfg=config.pit_fall,
        )

        # 3b. Initialize Pre-Event frame buffer, optional ROI zones, and Outdoor HeavySceneGuard (YOLOE-11L-Seg)
        self.pre_event_buffer = PreEventFrameBuffer(
            max_seconds=config.outdoor.pre_event_buffer_seconds,
            sample_hz=config.outdoor.pre_event_sample_hz,
        )
        self.roi_manager: ROIZoneManager | None = (
            ROIZoneManager.from_json_file(config.outdoor.roi_config_path)
            if config.outdoor.roi_config_path
            else None
        )
        self.scene_guard: HeavySceneGuard | None = None
        if config.outdoor.scene_mode.strip().lower() == "outdoor" and config.outdoor.enable_env_model:
            self.scene_guard = HeavySceneGuard(
                weights=config.outdoor.env_model_weights,
                fallback_weights=config.outdoor.env_fallback_weights,
                device=self.device_str,
                imgsz=config.outdoor.env_imgsz,
                conf=config.outdoor.env_conf,
                detect_stride=config.outdoor.env_detect_stride,
                load_model=True,
            )

        # 4. Initialize asynchronous Telegram alert service (60s per-person cooldown)
        self.alerter = TelegramAlertService(config.telegram)

        # 5. Pre-compile GPU/MPS/YOLO kernels once before reading frame 1 (avoids ~1s first-frame stall)
        self._pre_warmup_models()

    def _pre_warmup_models(self) -> None:
        """Run a lightweight dummy pass on YOLO (predict, not track) and BiLSTM to warm shaders."""
        try:
            dummy_img = np.zeros((320, 320, 3), dtype=np.uint8)
            self.pose_model.predict(
                source=dummy_img,
                imgsz=self.cfg.pose.imgsz,
                conf=self.cfg.pose.det_conf,
                device=self.device_str,
                verbose=False,
            )
            dummy_seq = np.zeros(
                (1, self.classifier.meta.seq_len, self.classifier.meta.feature_dim),
                dtype=np.float32,
            )
            self.classifier.predict_standardized_batch(dummy_seq)
        except Exception as exc:
            self.logger.debug("Optional model pre-warmup skipped: %s", exc)

    def _extract_tracked_poses(
        self, frame: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run YOLOv11-Pose tracking and unpack (track_ids, bboxes_xyxy, keypoints_17x3)."""
        results = self.pose_model.track(
            source=frame,
            persist=True,
            tracker=self._tracker_config,
            conf=self.cfg.pose.det_conf,
            iou=self.cfg.pose.det_iou,
            imgsz=self.cfg.pose.imgsz,
            device=self.device_str,
            verbose=False,
        )
        if not results:
            return (
                np.empty((0,), dtype=np.int64),
                np.empty((0, 4), dtype=np.float32),
                np.empty((0, 17, 3), dtype=np.float32),
            )

        res = results[0]
        if (
            res.boxes is None
            or res.boxes.id is None
            or res.boxes.xyxy is None
            or res.keypoints is None
            or res.keypoints.data is None
        ):
            return (
                np.empty((0,), dtype=np.int64),
                np.empty((0, 4), dtype=np.float32),
                np.empty((0, 17, 3), dtype=np.float32),
            )

        raw_ids = res.boxes.id.detach().cpu().numpy().reshape(-1).astype(np.float64)
        bboxes = res.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
        kpts = res.keypoints.data.detach().cpu().numpy().astype(np.float32)

        if (
            len(kpts) == 0
            or kpts.ndim != 3
            or kpts.shape[1] < 17
            or kpts.shape[2] < 3
            or bboxes.ndim != 2
            or bboxes.shape[1] < 4
        ):
            return (
                np.empty((0,), dtype=np.int64),
                np.empty((0, 4), dtype=np.float32),
                np.empty((0, 17, 3), dtype=np.float32),
            )

        n = min(len(raw_ids), len(bboxes), len(kpts))
        if n == 0:
            return (
                np.empty((0,), dtype=np.int64),
                np.empty((0, 4), dtype=np.float32),
                np.empty((0, 17, 3), dtype=np.float32),
            )

        raw_ids = raw_ids[:n]
        bboxes = bboxes[:n, :4]
        kpts = kpts[:n, :17, :3]

        valid_det = np.isfinite(raw_ids) & np.all(np.isfinite(bboxes), axis=1)
        if not np.all(valid_det):
            raw_ids = raw_ids[valid_det]
            bboxes = bboxes[valid_det]
            kpts = kpts[valid_det]

        track_ids = np.rint(raw_ids).astype(np.int64)
        return track_ids, bboxes, kpts

    def run(self, max_frames: int | None = None) -> dict[str, int]:
        """
        Execute the real-time inference loop on the configured video source.

        Args:
            max_frames: Optional frame cap (useful for testing/benchmarking).
        Returns:
            Summary counters dictionary (`frames`, `falls_confirmed`, `alerts_queued`).
        """
        writer: cv2.VideoWriter | None = None
        frames_processed = 0
        total_falls_confirmed = 0
        total_alerts_queued = 0
        ema_fps = 0.0

        try:
            with VideoStreamReader(
                source=self.cfg.source,
                reconnect_delay_seconds=self.cfg.display.rtsp_reconnect_delay_seconds,
                max_reconnect_attempts=self.cfg.display.rtsp_max_reconnect_attempts,
            ) as stream:
                self.logger.info(
                    "Started stream %s (%dx%d @ %.1f FPS)",
                    self.cfg.source_label,
                    stream.width,
                    stream.height,
                    stream.fps,
                )

                writer_initialized = False
                writer_size: tuple[int, int] | None = None
                show_window = self.cfg.display.show_window
                last_live_clock: float | None = None

                while True:
                    if max_frames is not None and frames_processed >= max_frames:
                        break

                    t_frame_start = time.perf_counter()
                    ok, frame = stream.read()
                    if not ok or frame is None:
                        self.logger.info("End of video stream reached.")
                        break
                    if (
                        not isinstance(frame, np.ndarray)
                        or frame.size == 0
                        or frame.ndim < 2
                        or frame.shape[0] == 0
                        or frame.shape[1] == 0
                    ):
                        self.logger.warning("Skipping invalid/empty video frame.")
                        continue

                    frames_processed += 1
                    now_wall = time.time()
                    # Use stream timeline clock for local files so kinematic timers stay
                    # FPS-accurate regardless of GPU/CPU playback speed; for live streams
                    # guard monotonic timestamps against buffer catch-up bursts compressing dt.
                    if stream.is_live:
                        now_mono = time.monotonic()
                        if last_live_clock is None:
                            stream_clock = now_mono
                        else:
                            min_live_dt = 0.80 / max(stream.fps, 1.0)
                            stream_clock = min(
                                max(now_mono, last_live_clock + min_live_dt),
                                now_mono + 0.75,
                            )
                        last_live_clock = stream_clock
                    else:
                        stream_clock = frames_processed / max(stream.fps, 1.0)

                    # 0. Record pre-event frame for PIT_FALL / OCCLUDED_FALL rescue snapshots & run outdoor scene guard
                    frame_shape = (int(frame.shape[0]), int(frame.shape[1]))
                    self.pre_event_buffer.record(frame, stream_clock)
                    scene_obstacles = (
                        self.scene_guard.update_from_frame(frame, stream_clock)
                        if self.scene_guard is not None
                        else None
                    )

                    # 1. Pose detection + multi-person ByteTrack (+ outdoor clutter / ignore ROI filter)
                    track_ids, bboxes, kpts = self._extract_tracked_poses(frame)
                    if (
                        self.cfg.outdoor.scene_mode.strip().lower() == "outdoor"
                        or self.roi_manager is not None
                    ):
                        track_ids, bboxes, kpts = filter_outdoor_clutter_detections(
                            track_ids=track_ids,
                            bboxes_xyxy=bboxes,
                            keypoints_batch=kpts,
                            frame_shape=frame_shape,
                            min_person_height_px=self.cfg.outdoor.min_person_height_px,
                            min_kpt_conf=self.cfg.pose.min_keypoint_conf,
                            roi_manager=self.roi_manager,
                            scene_guard=self.scene_guard,
                        )

                    # 2. Per-person strided windowing + Classifier + Anti-ADL + PIT_FALL / OCCLUDED_FALL
                    proc_fn = self.fall_tracker.process_detections
                    if isinstance(getattr(proc_fn, "__self__", None), MultiPersonFallTracker):
                        persons_ui, fall_events = proc_fn(
                            track_ids=track_ids,
                            bboxes_xyxy=bboxes,
                            keypoints_batch=kpts,
                            now_mono=stream_clock,
                            now_wall=now_wall,
                            frame_shape=frame_shape,
                            scene_guard=self.scene_guard,
                            roi_manager=self.roi_manager,
                        )
                    else:
                        persons_ui, fall_events = proc_fn(
                            track_ids, bboxes, kpts, stream_clock, now_wall
                        )

                    # 3. Update smoothed FPS & draw OpenCV overlay BEFORE snapshot capture
                    inst_fps = 1.0 / max(time.perf_counter() - t_frame_start, 1e-4)
                    ema_fps = (
                        inst_fps
                        if ema_fps == 0.0
                        else (0.90 * ema_fps + 0.10 * inst_fps)
                    )

                    annotated = render_frame_overlay(
                        frame=frame,
                        persons=persons_ui,
                        fps=ema_fps,
                        threshold=self.classifier.meta.threshold,
                        source_label=self.cfg.source_label,
                        device_label=f"{self.device_str}/{self.backend_name}",
                        telegram_status=self.alerter.status_summary,
                        min_kpt_conf=self.cfg.pose.min_keypoint_conf,
                        draw_skeleton=self.cfg.display.draw_skeleton,
                        show_explain_hud=self.cfg.display.explain_hud,
                        vanished_markers=self.fall_tracker.active_vanished_markers,
                        roi_manager=self.roi_manager,
                        scene_obstacles=scene_obstacles,
                    )

                    # Lazily initialize VideoWriter on the first frame using actual frame dimensions
                    if self.cfg.display.save_output_path and not writer_initialized:
                        writer_initialized = True
                        out_path = Path(self.cfg.display.save_output_path)
                        out_w, out_h = int(frame.shape[1]), int(frame.shape[0])
                        try:
                            out_path.parent.mkdir(parents=True, exist_ok=True)
                            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                            candidate_writer = cv2.VideoWriter(
                                str(out_path),
                                fourcc,
                                stream.fps,
                                (out_w, out_h),
                            )
                        except (OSError, cv2.error) as exc:
                            self.logger.error(
                                "Failed to initialize VideoWriter for %s: %s", out_path, exc
                            )
                            candidate_writer = None
                        if candidate_writer is not None and candidate_writer.isOpened():
                            writer = candidate_writer
                            writer_size = (out_w, out_h)
                            self.logger.info(
                                "Recording annotated video (%dx%d @ %.1f FPS) to: %s",
                                out_w,
                                out_h,
                                stream.fps,
                                out_path,
                            )
                        else:
                            if candidate_writer is not None:
                                candidate_writer.release()
                            self.logger.error(
                                "Failed to open VideoWriter for output path: %s (%dx%d)",
                                out_path,
                                out_w,
                                out_h,
                            )

                    # 4. Dispatch instant background Telegram alerts for newly confirmed falls
                    for evt in fall_events:
                        total_falls_confirmed += 1
                        self.logger.warning(
                            "%s CONFIRMED | Person #%d | conf=%.4f | %s",
                            evt.event_type,
                            evt.person_id,
                            evt.confidence,
                            evt.reason
                            or (
                                f"vel={evt.kinematics.max_core_velocity:.3f} "
                                f"dangle={evt.kinematics.max_torso_angle_rate:.3f} "
                                f"daspect={evt.kinematics.max_damped_aspect_rate:.3f}"
                            ),
                        )
                        alert_img = annotated
                        if evt.event_type in ("PIT_FALL", "OCCLUDED_FALL"):
                            alert_img = self.pre_event_buffer.compose_rescue_snapshot(
                                current_frame=annotated,
                                vanish_pt_xy=evt.vanish_point_xy,
                                pre_fall_mono=evt.onset_mono,
                                pre_fall_bbox=evt.last_bbox_xyxy,
                                person_id=evt.person_id,
                                event_title=evt.event_type.replace("_", " "),
                            )
                        queued = self.alerter.trigger_alert(
                            annotated_frame=alert_img,
                            person_id=evt.person_id,
                            confidence=evt.confidence,
                            source_label=self.cfg.source_label,
                            torso_angle_rad=evt.kinematics.curr_torso_angle,
                            aspect_ratio=evt.kinematics.curr_aspect,
                            timestamp_wall=evt.timestamp_wall,
                            now_mono=stream_clock,
                            event_type=evt.event_type,
                            extra_note=evt.reason,
                        )
                        if queued:
                            total_alerts_queued += 1

                    if writer is not None:
                        if writer_size is not None and (
                            annotated.shape[1],
                            annotated.shape[0],
                        ) != writer_size:
                            writer.write(cv2.resize(annotated, writer_size))
                        else:
                            writer.write(annotated)

                    if show_window:
                        try:
                            cv2.imshow(self.cfg.display.window_name, annotated)
                            key = cv2.waitKey(1) & 0xFF
                        except cv2.error as exc:
                            self.logger.warning(
                                "OpenCV GUI display unavailable (%s); continuing in headless mode.",
                                exc,
                            )
                            show_window = False
                            continue
                        if key in (ord("q"), 27):  # 'q' or ESC
                            self.logger.info("Stop requested by user keypress.")
                            break
                        try:
                            if (
                                cv2.getWindowProperty(
                                    self.cfg.display.window_name,
                                    cv2.WND_PROP_VISIBLE,
                                )
                                < 1
                            ):
                                self.logger.info("Stop requested: display window closed.")
                                break
                        except cv2.error:
                            self.logger.info("Stop requested: display window closed.")
                            break

        finally:
            if writer is not None:
                try:
                    writer.release()
                except Exception as exc:
                    self.logger.warning("Error releasing VideoWriter: %s", exc)
            if self.cfg.display.show_window:
                try:
                    cv2.destroyAllWindows()
                    cv2.waitKey(1)
                except cv2.error:
                    pass
            self.alerter.close()

        return {
            "frames": frames_processed,
            "falls_confirmed": total_falls_confirmed,
            "alerts_queued": total_alerts_queued,
        }


def parse_args(argv: list[str] | None = None) -> SystemConfig:
    cfg = SystemConfig()
    parser = argparse.ArgumentParser(
        description="Real-Time Fall Detection System (YOLOv11n-Pose + ImprovedBiLSTM v2)"
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Video source: webcam index (e.g. '0'), RTSP URL, or path to local video file.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to fall_bilstm_v2.pt checkpoint.",
    )
    parser.add_argument(
        "--yolo-weights",
        type=str,
        default=None,
        help="Path or model name for YOLOv11 pose weights (e.g. yolo11s-pose.pt, yolo11m-pose.pt).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=None,
        help="YOLO inference resolution in pixels (default: 640; try 960 for wide/distant scenes).",
    )
    parser.add_argument(
        "--det-conf",
        type=float,
        default=None,
        help="YOLO person detection confidence floor (default: 0.15 for ByteTrack 2nd-stage recovery).",
    )
    parser.add_argument(
        "--tracker",
        type=str,
        default=None,
        help="Tracker YAML config path (default: bytetrack_fall.yaml).",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=None,
        help="Minimum strided frames before BiLSTM inference starts (default: 8 ≈ 0.5s at 30 FPS).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Inference device: 'auto', 'cuda', 'mps', or 'cpu'.",
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=["auto", "pytorch", "onnx", "tensorrt"],
        default=None,
        help="Classifier inference backend: 'auto' (by file extension), 'pytorch', 'onnx', or 'tensorrt'.",
    )
    parser.add_argument(
        "--explain-hud",
        action="store_true",
        help="Enable realtime Temporal Attention sparkline and COCO-17 joint saliency overlay on HUD.",
    )
    parser.add_argument(
        "--scene",
        type=str,
        choices=["indoor", "outdoor"],
        default=None,
        help="Operating environment profile ('indoor' default, or 'outdoor' for Hanoi traffic guard + YOLOE-11L-Seg).",
    )
    parser.add_argument(
        "--env-model",
        type=str,
        default=None,
        help="Heavy outdoor scene model weights (default: yoloe-11l-seg.pt; supports yolo11l-seg.pt, rtdetr-l.pt).",
    )
    parser.add_argument(
        "--no-env-model",
        action="store_true",
        help="Disable heavy scene segmentation model even when --scene outdoor is set.",
    )
    parser.add_argument(
        "--roi-config",
        type=str,
        default=None,
        help="Optional JSON path defining hazard_zones, safe_exit_zones, and ignore_zones.",
    )
    parser.add_argument(
        "--disable-pit-fall",
        action="store_true",
        help="Disable default-on Early-Plunge PIT_FALL & OCCLUDED_FALL sudden-disappearance detection.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional override for BiLSTM decision threshold (checkpoint default: 0.4581).",
    )
    parser.add_argument(
        "--telegram-token",
        type=str,
        default=None,
        help="Telegram Bot API token (overrides config.py / env var).",
    )
    parser.add_argument(
        "--telegram-chat-id",
        type=str,
        default=None,
        help="Telegram destination chat ID (overrides config.py / env var).",
    )
    parser.add_argument(
        "--no-telegram",
        action="store_true",
        help="Disable Telegram alert dispatching.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run headless without opening an OpenCV GUI window.",
    )
    parser.add_argument(
        "--save-output",
        type=str,
        default=None,
        help="Optional output .mp4 path to save the annotated video stream.",
    )

    args = parser.parse_args(argv)

    if args.source is not None:
        src = args.source.strip()
        if not src:
            parser.error("--source cannot be empty.")
        cfg.source = int(src) if (src.isascii() and src.isdigit()) else src
    if args.checkpoint is not None:
        cfg.bilstm.checkpoint_path = args.checkpoint
    if args.yolo_weights is not None:
        cfg.pose.yolo_weights = args.yolo_weights
    if args.imgsz is not None:
        if args.imgsz < 64:
            parser.error(f"--imgsz must be >= 64 (got {args.imgsz}).")
        cfg.pose.imgsz = int(args.imgsz)
    if args.det_conf is not None:
        if not np.isfinite(args.det_conf) or not (0.0 < args.det_conf < 1.0):
            parser.error(
                f"--det-conf must be strictly between 0.0 and 1.0 (got {args.det_conf})."
            )
        cfg.pose.det_conf = float(args.det_conf)
    if args.tracker is not None:
        cfg.pose.tracker_config = args.tracker
    if args.warmup_steps is not None:
        if args.warmup_steps < 2:
            parser.error(f"--warmup-steps must be >= 2 (got {args.warmup_steps}).")
        cfg.bilstm.min_warmup_steps = int(args.warmup_steps)
    if args.device is not None:
        cfg.device = args.device
    if args.backend is not None:
        cfg.bilstm.backend = args.backend
    if args.explain_hud:
        cfg.display.explain_hud = True
    if args.scene is not None:
        cfg.outdoor.scene_mode = args.scene
        if args.scene == "outdoor":
            # Auto-upgrade outdoor defaults unless explicitly overridden on CLI
            if args.yolo_weights is None:
                local_m = PROJECT_DIR / "yolo11m-pose.pt"
                cfg.pose.yolo_weights = str(local_m) if local_m.exists() else "yolo11m-pose.pt"
            if args.imgsz is None:
                cfg.pose.imgsz = 960
            if args.det_conf is None:
                cfg.pose.det_conf = 0.22
    if args.env_model is not None:
        cfg.outdoor.env_model_weights = args.env_model
    if args.no_env_model:
        cfg.outdoor.enable_env_model = False
    if args.roi_config is not None:
        cfg.outdoor.roi_config_path = args.roi_config
    if args.disable_pit_fall:
        cfg.pit_fall.enabled = False
    if args.threshold is not None:
        if not np.isfinite(args.threshold) or not (0.0 < args.threshold < 1.0):
            parser.error(
                f"--threshold must be strictly between 0.0 and 1.0 (got {args.threshold})."
            )
        cfg.bilstm.override_threshold = float(args.threshold)
    if args.telegram_token is not None:
        cfg.telegram.bot_token = args.telegram_token
    if args.telegram_chat_id is not None:
        cfg.telegram.chat_id = args.telegram_chat_id
    if args.no_telegram:
        cfg.telegram.enabled = False
    if args.no_display:
        cfg.display.show_window = False
    if args.save_output is not None:
        cfg.display.save_output_path = args.save_output

    return cfg


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    config = parse_args(argv)
    engine = FallDetectionEngine(config)
    summary = engine.run()
    logging.getLogger("main").info("Session finished: %s", summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
