"""
Production Real-Time Fall Detection System — Main Entrypoint.

Pipeline:
  1. Load the fall classifier for the selected `--model-profile` (default `auto` All-in-One:
     2-stage Adaptive Cascade `ST-GCN v4` gate -> `9-member Heterogeneous Ensemble` + lazy
     Apple MPS acceleration for >=3 people, thr=0.5582) via `edge_runtime` (PyTorch `.pt`,
     ONNX `.onnx`, TensorRT `.engine`). Falls back to legacy `fall_bilstm_v2.pt` when
     `models/v4/` is not present.
  2. Run `yolo11n-pose.pt` multi-person tracking (`persist=True`) on Webcam, RTSP, or local video,
     with adaptive `--scene auto|indoor|outdoor` guard + `PIT_FALL`/`OCCLUDED_FALL` protection.
  3. Maintain per-person strided sliding windows, ignoring noisy/occluded frames (conf < 0.20),
     computing exact 52-dim `normalize_frame` + 108-dim `build_features` standardized by (x - mean)/std.
  4. Apply Kinematic Anti-ADL Filter (core velocity, torso angle rate `dangle`, aspect change `daspect`,
     consecutive positive windows, and post-impact horizontal posture check).
  5. Dispatch instant asynchronous Telegram photo alerts with 60s per-person cooldown.
"""

from __future__ import annotations

import argparse
import logging
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

from anti_adl import MultiPersonFallTracker
from config import (
    DEFAULT_MODEL_PROFILE,
    MODEL_PROFILE_ALIASES,
    MODEL_PROFILES,
    PROJECT_DIR,
    OutdoorConfig,
    PoseTrackingConfig,
    SystemConfig,
    resolve_default_checkpoint,
)
from edge_runtime import (
    AdaptiveCascadeFallClassifier,
    load_all_in_one_classifier,
    load_fall_classifier,
)
from model import FallBiLSTMClassifier, resolve_device
from outdoor_guard import (
    HeavySceneGuard,
    PreEventFrameBuffer,
    ROIZoneManager,
    compute_fps_normalized_stride,
    filter_outdoor_clutter_detections,
    find_local_env_weights,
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


def describe_classifier(classifier: object, model_profile: str | None = None) -> str:
    """
    Build a one-line human-readable summary of a loaded fall classifier, e.g.
    `profile=accurate | fall_v4_hetero_ensemble.onnx | v4 heterogeneous_ensemble
    (9 members, thr=0.5582, backend=onnx)`. Tolerates stubs / mocks missing attributes.
    """
    meta = getattr(classifier, "meta", None)
    ckpt = getattr(classifier, "checkpoint_path", None)
    file_name = Path(str(ckpt)).name if isinstance(ckpt, (str, Path)) else "<in-memory>"
    model_type = str(getattr(meta, "model_type", "improved_bilstm") or "improved_bilstm")
    try:
        members = int(getattr(meta, "num_members", 1))
    except (TypeError, ValueError):
        members = 1
    try:
        thr_str = f"{float(getattr(meta, 'threshold', float('nan'))):.4f}"
    except (TypeError, ValueError):
        thr_str = "n/a"
    backend = str(getattr(classifier, "backend_name", "pytorch"))
    lower_name = file_name.lower()
    if "_v4" in lower_name or "v4_" in lower_name:
        version = "v4"
    elif "_v3" in lower_name:
        version = "v3"
    elif "_v2" in lower_name:
        version = "v2"
    else:
        version = "custom"
    member_word = "member" if members == 1 else "members"
    extra = ""
    providers = getattr(classifier, "active_providers", None)
    if isinstance(providers, (list, tuple)) and providers:
        extra = f", providers={','.join(str(p) for p in providers)}"

    if isinstance(classifier, AdaptiveCascadeFallClassifier) or (
        hasattr(classifier, "fast_clf") and hasattr(classifier, "accurate_clf")
    ):
        fast_clf = getattr(classifier, "fast_clf", None)
        fast_meta = getattr(fast_clf, "meta", None)
        fast_type = str(getattr(fast_meta, "model_type", "stgcn") or "stgcn")
        stage1_label = "stgcn" if "stgcn" in fast_type.lower() else fast_type
        try:
            gate_thr = float(getattr(classifier, "gate_threshold", 0.20))
            gate_str = f"gate>={gate_thr:.2f}"
        except (TypeError, ValueError):
            gate_str = "gate"
        prof_label = (
            "auto (all-in-one)"
            if model_profile in (None, "auto", "all-in-one")
            else str(model_profile)
        )
        return (
            f"profile={prof_label} | {stage1_label}({gate_str}) -> {file_name} "
            f"({members} {member_word}, thr={thr_str}, backend={backend}{extra})"
        )

    return (
        f"profile={model_profile or 'custom'} | {file_name} | {version} {model_type} "
        f"({members} {member_word}, thr={thr_str}, backend={backend}{extra})"
    )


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

        # 1. Load classifier checkpoint (All-in-One 2-Stage Cascade or single/ensemble .pt/.onnx/.engine)
        raw_profile = str(getattr(config.bilstm, "model_profile", "") or "").strip().lower()
        canonical_profile = MODEL_PROFILE_ALIASES.get(raw_profile, raw_profile)
        req_backend = str(getattr(config.bilstm, "backend", "auto") or "auto").strip().lower()
        if (
            canonical_profile == "auto"
            and not self._is_manual_checkpoint_override(config)
            and req_backend in ("auto", "onnx")
        ):
            self.classifier = load_all_in_one_classifier(
                device=self.device,
                backend=config.bilstm.backend,
                gate_threshold=config.bilstm.cascade_gate_threshold,
                mps_batch_threshold=config.bilstm.mps_batch_threshold,
                override_threshold=config.bilstm.override_threshold,
                override_seq_len=config.bilstm.override_seq_len,
                override_frame_stride=config.bilstm.override_frame_stride,
            )
        else:
            self.classifier = load_fall_classifier(
                checkpoint_path=config.bilstm.checkpoint_path,
                device=self.device,
                backend=config.bilstm.backend,
                override_threshold=config.bilstm.override_threshold,
                override_seq_len=config.bilstm.override_seq_len,
                override_frame_stride=config.bilstm.override_frame_stride,
            )
        self.backend_name = getattr(self.classifier, "backend_name", "pytorch")
        self.model_profile = self._effective_model_profile(config, self.classifier)
        self.classifier_summary = describe_classifier(self.classifier, self.model_profile)
        self.logger.info("Fall classifier ready: %s", self.classifier_summary)

        # 2. Load YOLOv11-Pose model (supports .pt, .onnx, and TensorRT .engine)
        default_pose = PoseTrackingConfig()
        raw_pose_w = str(config.pose.yolo_weights or "").strip()
        is_default_pose_weights = raw_pose_w in (
            "",
            str(default_pose.yolo_weights),
            "yolo11n-pose.pt",
            str(PROJECT_DIR / "yolo11n-pose.pt"),
        )
        self._pose_weights_overridden: bool = (
            bool(getattr(config, "_explicit_yolo_weights", False))
            or not is_default_pose_weights
        )
        self._pose_imgsz_overridden: bool = (
            bool(getattr(config, "_explicit_imgsz", False))
            or int(config.pose.imgsz) != int(default_pose.imgsz)
        )
        self._pose_det_conf_overridden: bool = (
            bool(getattr(config, "_explicit_det_conf", False))
            or abs(float(config.pose.det_conf) - float(default_pose.det_conf)) > 1e-9
        )
        self._auto_hd_pose_upgraded: bool = False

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
        self.pose_model = self._instantiate_yolo_pose(yolo_target)

        # 3. Initialize per-person sliding window, Anti-ADL & Early-Plunge PIT_FALL / OCCLUDED_FALL tracker
        self.fall_tracker = MultiPersonFallTracker(
            classifier=self.classifier,
            pose_cfg=config.pose,
            bilstm_cfg=config.bilstm,
            anti_adl_cfg=config.anti_adl,
            collect_explanations=config.display.explain_hud,
            pit_fall_cfg=config.pit_fall,
        )

        # 3b. Initialize Pre-Event frame buffer, optional ROI zones, and Adaptive/Outdoor HeavySceneGuard
        self.pre_event_buffer = PreEventFrameBuffer(
            max_seconds=config.outdoor.pre_event_buffer_seconds,
            sample_hz=config.outdoor.pre_event_sample_hz,
        )
        self.roi_manager: ROIZoneManager | None = (
            ROIZoneManager.from_json_file(config.outdoor.roi_config_path)
            if config.outdoor.roi_config_path
            else None
        )
        default_outdoor = OutdoorConfig()
        self._env_detect_stride_overridden: bool = (
            int(config.outdoor.env_detect_stride) != int(default_outdoor.env_detect_stride)
        )
        self._env_probe_stride_overridden: bool = (
            int(config.outdoor.auto_env_probe_stride) != int(default_outdoor.auto_env_probe_stride)
        )
        self._eff_env_active_stride: int = max(1, int(config.outdoor.env_detect_stride))
        self._eff_env_probe_stride: int = max(1, int(config.outdoor.auto_env_probe_stride))
        scene_mode = str(config.outdoor.scene_mode or "auto").strip().lower()
        self.active_auto_scene: str = "outdoor" if scene_mode == "outdoor" else "indoor"
        self._last_outdoor_signal_clock: float | None = None
        self.scene_guard: HeavySceneGuard | None = None
        if scene_mode == "outdoor" and config.outdoor.enable_env_model:
            self.scene_guard = HeavySceneGuard(
                weights=config.outdoor.env_model_weights,
                fallback_weights=config.outdoor.env_fallback_weights,
                device=self.device_str,
                imgsz=config.outdoor.env_imgsz,
                conf=config.outdoor.env_conf,
                detect_stride=config.outdoor.env_detect_stride,
                load_model=True,
            )
        elif scene_mode == "auto" and config.outdoor.enable_env_model:
            local_env_path = find_local_env_weights(
                config.outdoor.env_model_weights,
                config.outdoor.env_fallback_weights,
                extra_candidates=(
                    getattr(config.outdoor, "auto_env_light_weights", "yolo11s-seg.pt"),
                    "yolo11n-seg.pt",
                ),
            )
            has_env_weights = local_env_path is not None
            if config.outdoor.roi_config_path or has_env_weights:
                if has_env_weights:
                    self.logger.info(
                        "Auto-scene: discovered local env weights %s (probe_stride=%d).",
                        Path(str(local_env_path)).name,
                        config.outdoor.auto_env_probe_stride,
                    )
                else:
                    self.logger.info(
                        "Auto-scene: local env weights (%s / %s) not found; running lightweight v4 + "
                        "PIT_FALL/OCCLUDED_FALL + ROI filter without downloading heavy scene model.",
                        config.outdoor.env_model_weights,
                        config.outdoor.env_fallback_weights,
                    )
                self.scene_guard = HeavySceneGuard(
                    weights=local_env_path or config.outdoor.env_model_weights,
                    fallback_weights=config.outdoor.env_fallback_weights,
                    device=self.device_str,
                    imgsz=config.outdoor.env_imgsz,
                    conf=config.outdoor.env_conf,
                    detect_stride=config.outdoor.auto_env_probe_stride,
                    load_model=has_env_weights,
                )
            else:
                self.logger.info(
                    "Auto-scene: local env weights (%s / %s) not found; running lightweight v4 + "
                    "PIT_FALL/OCCLUDED_FALL without downloading heavy scene model.",
                    config.outdoor.env_model_weights,
                    config.outdoor.env_fallback_weights,
                )

        # 4. Initialize asynchronous Telegram alert service (60s per-person cooldown)
        self.alerter = TelegramAlertService(config.telegram)

        # 5. Pre-compile GPU/MPS/YOLO kernels once before reading frame 1 (avoids ~1s first-frame stall)
        self._pre_warmup_models()

    @property
    def effective_scene_label(self) -> str:
        """Return HUD scene label: 'auto:indoor', 'auto:outdoor', 'indoor', or 'outdoor'."""
        mode = str(getattr(self.cfg.outdoor, "scene_mode", "auto") or "auto").strip().lower()
        if mode == "auto":
            return f"auto:{self.active_auto_scene}"
        return mode

    @staticmethod
    def _is_manual_checkpoint_override(config: SystemConfig) -> bool:
        """Return True when `config.bilstm.checkpoint_path` differs from the profile's default."""
        raw_profile = str(getattr(config.bilstm, "model_profile", "") or "").strip().lower()
        canonical_profile = MODEL_PROFILE_ALIASES.get(raw_profile, raw_profile)
        if canonical_profile not in MODEL_PROFILES:
            return True
        ckpt_path = str(getattr(config.bilstm, "checkpoint_path", "") or "").strip()
        if not ckpt_path:
            return False
        backend = str(getattr(config.bilstm, "backend", "auto") or "auto").strip().lower()
        try:
            resolved_ckpt = Path(ckpt_path).resolve()
            expected = resolve_default_checkpoint(canonical_profile, backend=backend)
            if resolved_ckpt == Path(expected).resolve():
                return False
            if backend != "auto":
                expected_auto = resolve_default_checkpoint(canonical_profile, backend="auto")
                if resolved_ckpt == Path(expected_auto).resolve():
                    return False
            return True
        except (OSError, ValueError):
            return True

    @staticmethod
    def _effective_model_profile(
        config: SystemConfig, classifier: object | None = None
    ) -> str:
        """Report the actual profile label (detecting cascade, custom overrides, and fallbacks)."""
        raw_profile = str(getattr(config.bilstm, "model_profile", None) or "custom").strip()
        canonical_profile = MODEL_PROFILE_ALIASES.get(raw_profile.lower(), raw_profile.lower())
        if canonical_profile not in MODEL_PROFILES:
            return raw_profile
        if FallDetectionEngine._is_manual_checkpoint_override(config):
            return "custom"
        if classifier is not None and (
            isinstance(classifier, AdaptiveCascadeFallClassifier)
            or (hasattr(classifier, "fast_clf") and hasattr(classifier, "accurate_clf"))
        ):
            return "auto (all-in-one)"
        ckpt_path = getattr(classifier, "checkpoint_path", None) or getattr(
            config.bilstm, "checkpoint_path", ""
        )
        if canonical_profile != "legacy-v2" and Path(str(ckpt_path)).name == "fall_bilstm_v2.pt":
            return f"{canonical_profile}(fallback:legacy-v2)"
        return canonical_profile

    def _update_auto_scene_state(
        self,
        scene_obstacles: list[Any] | None,
        stream_clock: float,
    ) -> bool:
        """Update adaptive indoor/outdoor state in `auto` scene mode; return True if outdoor guard active."""
        scene_mode = str(getattr(self.cfg.outdoor, "scene_mode", "auto") or "auto").strip().lower()
        if scene_mode == "outdoor":
            self.active_auto_scene = "outdoor"
            return True
        if scene_mode != "auto":
            self.active_auto_scene = "indoor"
            return False

        if self.scene_guard is not None:
            if self.scene_guard.has_outdoor_traffic_or_hazard(scene_obstacles):
                if self.active_auto_scene != "outdoor":
                    self.logger.info(
                        "Auto-scene promoted: indoor -> outdoor (traffic/hazard detected); "
                        "setting env detect_stride=%d.",
                        self._eff_env_active_stride,
                    )
                self.active_auto_scene = "outdoor"
                self._last_outdoor_signal_clock = float(stream_clock)
                if getattr(self.scene_guard, "detect_stride", None) != self._eff_env_active_stride:
                    self.scene_guard.set_detect_stride(self._eff_env_active_stride)
            elif self.active_auto_scene == "outdoor" and self._last_outdoor_signal_clock is not None:
                elapsed = float(stream_clock) - self._last_outdoor_signal_clock
                if elapsed >= float(self.cfg.outdoor.auto_outdoor_hold_seconds):
                    self.logger.info(
                        "Auto-scene relaxed: outdoor -> indoor (no traffic/hazard for %.1fs); "
                        "restoring env probe stride=%d.",
                        elapsed,
                        self._eff_env_probe_stride,
                    )
                    self.active_auto_scene = "indoor"
                    self._last_outdoor_signal_clock = None
                    if getattr(self.scene_guard, "detect_stride", None) != self._eff_env_probe_stride:
                        self.scene_guard.set_detect_stride(self._eff_env_probe_stride)

        return self.active_auto_scene == "outdoor"

    @staticmethod
    def _find_local_file(spec: str | Path | None) -> str | None:
        raw = str(spec or "").strip()
        if not raw:
            return None
        p = Path(raw).expanduser()
        if p.is_absolute():
            return str(p) if p.is_file() else None
        if p.is_file():
            return str(p.resolve())
        proj_cand = PROJECT_DIR / p
        return str(proj_cand) if proj_cand.is_file() else None

    @staticmethod
    def _instantiate_yolo_pose(yolo_target: str) -> YOLO:
        if str(yolo_target).lower().endswith((".onnx", ".engine", ".trt")):
            return YOLO(yolo_target, task="pose")
        return YOLO(yolo_target)

    def _warmup_pose_model(self) -> None:
        """Run a lightweight dummy pass on the active YOLO pose model to warm kernels."""
        dummy_img = np.zeros((320, 320, 3), dtype=np.uint8)
        self.pose_model.predict(
            source=dummy_img,
            imgsz=self.cfg.pose.imgsz,
            conf=self.cfg.pose.det_conf,
            device=self.device_str,
            verbose=False,
        )

    def _maybe_upgrade_auto_hd_pose(self, frame_w: int, frame_h: int) -> bool:
        """
        In `scene_mode="auto"`, lazily upgrade to local `yolo11m-pose.pt @ 960` on HD/4K
        streams (`>= auto_hd_pose_min_width`) unless pose settings were overridden.
        """
        if self._auto_hd_pose_upgraded:
            return False
        scene_mode = str(getattr(self.cfg.outdoor, "scene_mode", "auto") or "auto").strip().lower()
        if scene_mode != "auto":
            return False
        if self._pose_weights_overridden or self._pose_imgsz_overridden:
            return False

        min_w = int(getattr(self.cfg.outdoor, "auto_hd_pose_min_width", 1920))
        if int(frame_w) < min_w:
            return False

        hd_spec = str(
            getattr(self.cfg.outdoor, "auto_hd_pose_weights", "yolo11m-pose.pt") or ""
        ).strip()
        local_hd_pose = self._find_local_file(hd_spec)
        if not local_hd_pose:
            self.logger.debug(
                "Auto-scene HD CCTV (%dx%d >= %dpx): local %s not found; keeping %s.",
                frame_w,
                frame_h,
                min_w,
                hd_spec,
                self.cfg.pose.yolo_weights,
            )
            return False

        hd_imgsz = int(getattr(self.cfg.outdoor, "auto_hd_pose_imgsz", 960))
        hd_det_conf = (
            float(self.cfg.pose.det_conf)
            if self._pose_det_conf_overridden
            else float(getattr(self.cfg.outdoor, "auto_hd_pose_det_conf", 0.22))
        )

        prev_pose_model = self.pose_model
        prev_weights = self.cfg.pose.yolo_weights
        prev_imgsz = self.cfg.pose.imgsz
        prev_det_conf = self.cfg.pose.det_conf
        # Mark as attempted up-front so a corrupt/unloadable HD checkpoint is never retried
        # (run() calls this both before the loop and on frame #1).
        self._auto_hd_pose_upgraded = True
        try:
            self.pose_model = self._instantiate_yolo_pose(local_hd_pose)
            self.cfg.pose.yolo_weights = local_hd_pose
            self.cfg.pose.imgsz = hd_imgsz
            self.cfg.pose.det_conf = hd_det_conf
            self._warmup_pose_model()
        except Exception as exc:
            # Corrupt / incompatible yolo11m-pose.pt must never kill a running 24/7 session:
            # restore the already-warmed base pose model and its settings.
            self.pose_model = prev_pose_model
            self.cfg.pose.yolo_weights = prev_weights
            self.cfg.pose.imgsz = prev_imgsz
            self.cfg.pose.det_conf = prev_det_conf
            self.logger.warning(
                "Auto-scene HD CCTV pose upgrade to %s failed (%s: %s); keeping %s.",
                local_hd_pose,
                type(exc).__name__,
                exc,
                prev_weights,
            )
            return False

        self.logger.info(
            "Auto-scene HD CCTV (%dx%d >= %dpx): upgraded pose -> %s (imgsz=%d, det_conf=%.2f)",
            int(frame_w),
            int(frame_h),
            min_w,
            Path(local_hd_pose).name,
            hd_imgsz,
            hd_det_conf,
        )
        return True

    def _pre_warmup_models(self) -> None:
        """Run a lightweight dummy pass on YOLO (predict, not track) and BiLSTM to warm shaders."""
        try:
            self._warmup_pose_model()
            dummy_seq = np.zeros(
                (1, self.classifier.meta.seq_len, self.classifier.meta.feature_dim),
                dtype=np.float32,
            )
            self.classifier.predict_standardized_batch(dummy_seq)
        except Exception as exc:
            self.logger.debug("Optional model pre-warmup skipped: %s", exc)
        finally:
            if hasattr(self.classifier, "reset_cascade_stats"):
                self.classifier.reset_cascade_stats()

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

    def run(self, max_frames: int | None = None) -> dict[str, int | float]:
        """
        Execute the real-time inference loop on the configured video source.

        Args:
            max_frames: Optional frame cap (useful for testing/benchmarking).
        Returns:
            Summary counters dictionary (`frames`, `raw_frames`, `frame_step`,
            `effective_fps`, `falls_confirmed`, `alerts_queued`).
        """
        writer: cv2.VideoWriter | None = None
        frames_processed = 0
        raw_frame_idx = 0
        frame_step = 1
        effective_fps = 30.0
        total_falls_confirmed = 0
        total_alerts_queued = 0
        ema_fps = 0.0
        init_scene_mode = str(getattr(self.cfg.outdoor, "scene_mode", "auto") or "auto").strip().lower()
        self.active_auto_scene = "outdoor" if init_scene_mode == "outdoor" else "indoor"
        self._last_outdoor_signal_clock = None
        if hasattr(self.classifier, "reset_cascade_stats"):
            self.classifier.reset_cascade_stats()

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
                target_max_fps = float(
                    getattr(self.cfg.display, "target_file_max_fps", 32.0) or 0.0
                )
                min_cap_width = int(getattr(self.cfg.display, "min_fps_cap_width", 1280) or 0)
                disable_fps_cap = bool(getattr(self.cfg.display, "disable_fps_cap", False))
                if (
                    not stream.is_live
                    and not disable_fps_cap
                    and math.isfinite(target_max_fps)
                    and target_max_fps > 0.0
                    and stream.width >= min_cap_width
                    and stream.fps >= max(50.0, target_max_fps * 1.4)
                ):
                    frame_step = max(1, int(round(stream.fps / 30.0)))
                effective_fps = max(1.0, stream.fps / float(frame_step))

                if frame_step > 1:
                    self.logger.info(
                        "High-FPS local file decimation active: %dx%d @ %.1f FPS -> step=%d "
                        "(effective %.1f FPS; pass --no-fps-cap for full rate)",
                        stream.width,
                        stream.height,
                        stream.fps,
                        frame_step,
                        effective_fps,
                    )

                base_active = max(1, int(self.cfg.outdoor.env_detect_stride))
                base_probe = max(1, int(self.cfg.outdoor.auto_env_probe_stride))
                target_active_hz = float(
                    getattr(self.cfg.outdoor, "target_env_active_hz", 5.0) or 0.0
                )
                target_probe_hz = float(
                    getattr(self.cfg.outdoor, "target_env_probe_hz", 1.5) or 0.0
                )
                self._eff_env_active_stride = (
                    base_active
                    if self._env_detect_stride_overridden
                    else compute_fps_normalized_stride(base_active, effective_fps, target_active_hz)
                )
                self._eff_env_probe_stride = (
                    base_probe
                    if self._env_probe_stride_overridden
                    else compute_fps_normalized_stride(base_probe, effective_fps, target_probe_hz)
                )
                if self.scene_guard is not None:
                    init_stride = (
                        self._eff_env_active_stride
                        if init_scene_mode == "outdoor"
                        else self._eff_env_probe_stride
                    )
                    if getattr(self.scene_guard, "detect_stride", None) != init_stride:
                        self.scene_guard.set_detect_stride(init_stride)

                if max_frames is None or max_frames > 0:
                    self._maybe_upgrade_auto_hd_pose(stream.width, stream.height)

                writer_initialized = False
                writer_size: tuple[int, int] | None = None
                show_window = self.cfg.display.show_window
                last_live_clock: float | None = None

                while True:
                    if max_frames is not None and frames_processed >= max_frames:
                        break

                    if frame_step > 1 and frames_processed > 0:
                        if hasattr(stream, "skip_frames"):
                            skipped = int(stream.skip_frames(frame_step - 1))
                        else:
                            skipped = 0
                            for _ in range(frame_step - 1):
                                ok_skip, _ = stream.read()
                                if not ok_skip:
                                    break
                                skipped += 1
                        raw_frame_idx += skipped
                        if skipped < (frame_step - 1):
                            self.logger.info("End of video stream reached.")
                            break

                    t_frame_start = time.perf_counter()
                    ok, frame = stream.read()
                    if not ok or frame is None:
                        self.logger.info("End of video stream reached.")
                        break
                    raw_frame_idx += 1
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
                    if frames_processed == 1 and not self._auto_hd_pose_upgraded:
                        self._maybe_upgrade_auto_hd_pose(int(frame.shape[1]), int(frame.shape[0]))
                    now_wall = time.time()
                    # Use stream timeline clock (`raw_frame_idx / fps`) for local files so
                    # kinematic timers stay physically exact regardless of FPS decimation or
                    # GPU/CPU speed; for live streams guard against buffer catch-up bursts.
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
                        stream_clock = raw_frame_idx / max(stream.fps, 1.0)

                    # 0. Record pre-event frame for PIT_FALL / OCCLUDED_FALL rescue snapshots & run scene guard
                    frame_shape = (int(frame.shape[0]), int(frame.shape[1]))
                    self.pre_event_buffer.record(frame, stream_clock)
                    scene_obstacles = (
                        self.scene_guard.update_from_frame(frame, stream_clock)
                        if self.scene_guard is not None
                        else None
                    )
                    is_outdoor_active = self._update_auto_scene_state(
                        scene_obstacles=scene_obstacles,
                        stream_clock=stream_clock,
                    )

                    # 1. Pose detection + multi-person ByteTrack (+ outdoor clutter / ignore ROI filter)
                    track_ids, bboxes, kpts = self._extract_tracked_poses(frame)
                    if is_outdoor_active or self.roi_manager is not None:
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
                    self.backend_name = getattr(self.classifier, "backend_name", self.backend_name)

                    # 3. Update smoothed FPS & draw OpenCV overlay ONLY when displayed, recorded, or alerted
                    inst_fps = 1.0 / max(time.perf_counter() - t_frame_start, 1e-4)
                    ema_fps = (
                        inst_fps
                        if ema_fps == 0.0
                        else (0.90 * ema_fps + 0.10 * inst_fps)
                    )

                    annotated: np.ndarray | None = None
                    if show_window or self.cfg.display.save_output_path or fall_events:
                        annotated = render_frame_overlay(
                            frame=frame,
                            persons=persons_ui,
                            fps=ema_fps,
                            threshold=self.classifier.meta.threshold,
                            source_label=self.cfg.source_label,
                            device_label=f"{self.device_str}/{self.backend_name} [{self.effective_scene_label}]",
                            telegram_status=self.alerter.status_summary,
                            min_kpt_conf=self.cfg.pose.min_keypoint_conf,
                            draw_skeleton=self.cfg.display.draw_skeleton,
                            show_explain_hud=self.cfg.display.explain_hud,
                            vanished_markers=self.fall_tracker.active_vanished_markers,
                            roi_manager=self.roi_manager,
                            scene_obstacles=scene_obstacles,
                        )

                    # Lazily initialize VideoWriter on the first frame using actual frame dimensions
                    # and decimated `effective_fps` so saved MP4s always play at 1.0x real-time speed.
                    if self.cfg.display.save_output_path and not writer_initialized:
                        writer_initialized = True
                        out_path = Path(self.cfg.display.save_output_path)
                        out_w, out_h = int(frame.shape[1]), int(frame.shape[0])
                        writer_fps = effective_fps if not stream.is_live else max(1.0, float(stream.fps))
                        try:
                            out_path.parent.mkdir(parents=True, exist_ok=True)
                            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                            candidate_writer = cv2.VideoWriter(
                                str(out_path),
                                fourcc,
                                writer_fps,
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
                                writer_fps,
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
                        assert annotated is not None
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

                    if writer is not None and annotated is not None:
                        if writer_size is not None and (
                            annotated.shape[1],
                            annotated.shape[0],
                        ) != writer_size:
                            writer.write(cv2.resize(annotated, writer_size))
                        else:
                            writer.write(annotated)

                    if show_window and annotated is not None:
                        display_frame = annotated
                        max_disp_w = int(getattr(self.cfg.display, "max_display_width", 1280) or 0)
                        if max_disp_w > 0 and annotated.shape[1] > max_disp_w:
                            disp_h = max(
                                1,
                                int(round(annotated.shape[0] * (max_disp_w / float(annotated.shape[1])))),
                            )
                            display_frame = cv2.resize(
                                annotated,
                                (max_disp_w, disp_h),
                                interpolation=cv2.INTER_AREA,
                            )
                        try:
                            cv2.imshow(self.cfg.display.window_name, display_frame)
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

        if isinstance(self.classifier, AdaptiveCascadeFallClassifier):
            stats = self.classifier.cascade_stats()
            self.logger.info(
                "Cascade telemetry | total=%d | stage1_only=%d | stage2_escalated=%d | "
                "escalation_rate=%.1f%% | mps_batch_calls=%d (mps_loaded=%s)",
                stats["total_samples"],
                stats["stage1_only_samples"],
                stats["stage2_escalated_samples"],
                stats["escalation_rate"] * 100.0,
                stats["mps_batch_calls"],
                stats["mps_loaded"],
            )

        return {
            "frames": frames_processed,
            "raw_frames": raw_frame_idx,
            "frame_step": frame_step,
            "effective_fps": round(effective_fps, 2),
            "falls_confirmed": total_falls_confirmed,
            "alerts_queued": total_alerts_queued,
        }


def parse_args(argv: list[str] | None = None) -> SystemConfig:
    cfg = SystemConfig()
    parser = argparse.ArgumentParser(
        description=(
            "Real-Time Fall Detection System (YOLOv11-Pose + v4 fall classifier: "
            "heterogeneous ensemble / ST-GCN / Skeleton Transformer / legacy BiLSTM v2)"
        )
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
        help=(
            "Explicit classifier checkpoint (.pt / .onnx / .engine). "
            "Always overrides --model-profile."
        ),
    )
    parser.add_argument(
        "--model-profile",
        type=str,
        choices=list(MODEL_PROFILES.keys()) + list(MODEL_PROFILE_ALIASES.keys()),
        default=None,
        help=(
            f"Classifier deployment profile (default: '{DEFAULT_MODEL_PROFILE}'): "
            "'auto' (alias 'all-in-one') = 2-stage ST-GCN gate -> 9-member ensemble + Auto-MPS, "
            "'accurate' = v4 9-member heterogeneous ensemble (thr=0.5582), "
            "'fast' = v4 ST-GCN (thr=0.5863), 'ultra-fast' = v4 Skeleton Transformer "
            "(thr=0.4999), 'legacy-v2' = fall_bilstm_v2.pt (thr=0.4581). Picks .onnx/.pt per "
            "--backend and falls back to fall_bilstm_v2.pt if models/v4/ is missing."
        ),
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
        help="Minimum strided frames before AI inference starts (default: 3 ≈ 0.13s at 30 FPS).",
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
        choices=["auto", "indoor", "outdoor"],
        default=None,
        help=(
            "Operating environment profile (default: 'auto' adaptive indoor/outdoor guard with "
            "local env weights, 'indoor' lightweight indoor only, or 'outdoor' eager Hanoi traffic "
            "guard + YOLOE-11L-Seg + yolo11m-pose 960)."
        ),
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
        help=(
            "Optional override for the classifier decision threshold "
            "(default: calibrated value from checkpoint metadata, e.g. 0.5582 v4 accurate, 0.4581 v2)."
        ),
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
        "--no-fps-cap",
        action="store_true",
        help=(
            "Process every frame of high-FPS (>=50 FPS) HD/4K local video files without "
            "decimating to ~30 FPS."
        ),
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
    if args.yolo_weights is not None:
        cfg.pose.yolo_weights = args.yolo_weights
        setattr(cfg, "_explicit_yolo_weights", True)
    if args.imgsz is not None:
        if not (64 <= args.imgsz <= 4096):
            parser.error(f"--imgsz must be within [64, 4096] (got {args.imgsz}).")
        cfg.pose.imgsz = int(args.imgsz)
        setattr(cfg, "_explicit_imgsz", True)
    if args.det_conf is not None:
        if not np.isfinite(args.det_conf) or not (0.0 < args.det_conf < 1.0):
            parser.error(
                f"--det-conf must be strictly between 0.0 and 1.0 (got {args.det_conf})."
            )
        cfg.pose.det_conf = float(args.det_conf)
        setattr(cfg, "_explicit_det_conf", True)
    if args.tracker is not None:
        cfg.pose.tracker_config = args.tracker
    if args.warmup_steps is not None:
        if args.warmup_steps < 2:
            parser.error(f"--warmup-steps must be >= 2 (got {args.warmup_steps}).")
        cfg.bilstm.min_warmup_steps = int(args.warmup_steps)
    if args.device is not None:
        dev = args.device.strip().lower()
        if not re.fullmatch(r"auto|cpu|mps|cuda(:\d+)?", dev):
            parser.error(
                f"--device must be one of 'auto', 'cpu', 'cuda', 'cuda:N', 'mps' (got {args.device!r})."
            )
        cfg.device = dev
    if args.backend is not None:
        cfg.bilstm.backend = args.backend
    # Classifier checkpoint precedence: explicit --checkpoint > --model-profile > default ("auto")
    # respecting --backend.
    if args.checkpoint is not None:
        ckpt = args.checkpoint.strip()
        if not ckpt:
            parser.error("--checkpoint cannot be empty.")
        cfg.bilstm.checkpoint_path = ckpt
        cfg.bilstm.model_profile = "custom"
        if args.model_profile is not None:
            logging.getLogger("main").warning(
                "--checkpoint %s overrides --model-profile %s.", ckpt, args.model_profile
            )
    else:
        raw_profile = args.model_profile or DEFAULT_MODEL_PROFILE
        profile = MODEL_PROFILE_ALIASES.get(raw_profile, raw_profile)
        try:
            cfg.bilstm.checkpoint_path = resolve_default_checkpoint(
                profile, backend=cfg.bilstm.backend
            )
        except ValueError as exc:
            parser.error(str(exc))
        cfg.bilstm.model_profile = profile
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
        roi_spec = args.roi_config.strip()
        if not roi_spec:
            parser.error("--roi-config cannot be empty.")
        roi_path = Path(roi_spec).expanduser()
        if not roi_path.is_file() and not roi_path.is_absolute() and (PROJECT_DIR / roi_path).is_file():
            roi_path = PROJECT_DIR / roi_path
        if not roi_path.is_file():
            parser.error(f"--roi-config file not found: {roi_spec}")
        cfg.outdoor.roi_config_path = str(roi_path)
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
    if args.no_fps_cap:
        cfg.display.disable_fps_cap = True
    if args.save_output is not None:
        save_spec = args.save_output.strip()
        if not save_spec:
            parser.error("--save-output cannot be empty.")
        cfg.display.save_output_path = save_spec

    return cfg


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    config = parse_args(argv)
    log = logging.getLogger("main")
    try:
        engine = FallDetectionEngine(config)
        summary = engine.run()
    except KeyboardInterrupt:
        # run()'s finally block has already released the writer/windows/alerter.
        log.info("Interrupted by user (Ctrl+C); shutting down.")
        return 130
    except (RuntimeError, FileNotFoundError) as exc:
        # e.g. unreachable camera/RTSP (message already credential-redacted) or missing weights
        expected = isinstance(exc, FileNotFoundError) or str(exc).startswith(
            "Unable to open video source"
        )
        log.error("Fatal error: %s", exc, exc_info=not expected)
        return 1
    log.info("Session finished: %s", summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
