"""
Side-by-Side v2 vs v4 Fall Detection Benchmark & Demo CLI.

Runs multiple deployment profiles (e.g. `legacy-v2`, `auto`, `accurate`, `fast`, `ultra-fast`)
headlessly through `FallDetectionEngine` on the same video source, collects per-profile
wall-clock FPS, average inference latency, cascade Stage-2 escalation %, alert timings/types,
and max fall probability, prints a comparison table, and optionally writes JSON metrics +
side-by-side MP4 video.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import tempfile
import time
import types
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from anti_adl import MultiPersonFallTracker
from config import (
    MODEL_PROFILE_ALIASES,
    MODEL_PROFILES,
    PROJECT_DIR,
    SystemConfig,
    resolve_default_checkpoint,
)
from main import FallDetectionEngine

logger = logging.getLogger("compare_v2_vs_v4")

_STREAM_PREFIXES = ("rtsp://", "rtsps://", "http://", "https://", "rtmp://", "rtmps://")
_DEFAULT_PROFILES = "legacy-v2,auto,accurate,fast"


def parse_profile_list(raw_profiles: str) -> list[str]:
    """Parse comma-separated deployment profile names (or 'all') in order without duplicates."""
    token = str(raw_profiles or "").strip()
    if not token:
        raise ValueError("--profiles cannot be empty.")
    if token.lower() == "all":
        return list(MODEL_PROFILES.keys())

    profiles: list[str] = []
    for part in token.split(","):
        raw_name = part.strip().lower()
        if not raw_name:
            continue
        name = MODEL_PROFILE_ALIASES.get(raw_name, raw_name)
        if name not in MODEL_PROFILES:
            raise ValueError(
                f"Unknown profile {raw_name!r}. Valid profiles: {', '.join(MODEL_PROFILES.keys())}."
            )
        if name not in profiles:
            profiles.append(name)
    if not profiles:
        raise ValueError(
            f"No valid profiles parsed from {raw_profiles!r}. "
            f"Choose from: {', '.join(MODEL_PROFILES.keys())}."
        )
    return profiles


def resolve_profile_checkpoint_for_comparison(
    profile: str,
    backend: str = "auto",
    base_dir: Path | str | None = None,
) -> tuple[str | None, str | None]:
    """
    Resolve a profile's native checkpoint for comparison without silently aliasing missing
    v4 profiles onto `fall_bilstm_v2.pt`.

    Returns:
        `(checkpoint_path, skip_reason)` — one of the two is always None.
    """
    raw_prof = str(profile or "").strip().lower()
    canonical_prof = MODEL_PROFILE_ALIASES.get(raw_prof, raw_prof)
    resolved = Path(
        resolve_default_checkpoint(profile=canonical_prof, backend=backend, base_dir=base_dir)
    )
    if not resolved.is_file():
        return None, f"checkpoint file not found ({resolved})"

    if canonical_prof != "legacy-v2":
        v4_cands = [
            c for c in MODEL_PROFILES[canonical_prof] if Path(c).parts[:2] == ("models", "v4")
        ]
        if v4_cands and resolved.name == "fall_bilstm_v2.pt":
            return None, (
                f"v4 weights not found for profile {profile!r} (backend={backend!r}); "
                "download models/v4/ or switch backend"
            )
    if (
        str(backend or "auto").strip().lower() == "tensorrt"
        and resolved.suffix.lower() not in (".engine", ".trt", ".plan")
    ):
        return None, f"TensorRT .engine not found for profile {profile!r}"
    return str(resolved), None


def _parse_video_source(raw_video: str) -> int | str:
    src = str(raw_video or "").strip()
    if not src:
        raise ValueError("--video cannot be empty.")
    if src.isascii() and src.isdigit():
        return int(src)
    if src.lower().startswith(_STREAM_PREFIXES):
        return src
    vid_path = Path(src)
    if not vid_path.is_file():
        raise FileNotFoundError(f"Video file not found: {vid_path}")
    return str(vid_path)


def _build_engine_config(
    source: int | str,
    profile: str,
    checkpoint_path: str,
    scene: str,
    device: str,
    backend: str,
    roi_config: str | None,
    save_output_path: str | None,
    yolo_weights: str | None = None,
    imgsz: int | None = None,
    det_conf: float | None = None,
    explain_hud: bool = False,
    no_env_model: bool = False,
    no_fps_cap: bool = False,
) -> SystemConfig:
    cfg = SystemConfig()
    cfg.source = source
    cfg.device = device
    cfg.bilstm.checkpoint_path = checkpoint_path
    cfg.bilstm.model_profile = profile
    cfg.bilstm.backend = backend
    cfg.display.show_window = False
    cfg.display.disable_fps_cap = bool(no_fps_cap)
    cfg.display.save_output_path = save_output_path
    cfg.display.explain_hud = bool(explain_hud)
    cfg.telegram.enabled = False
    cfg.telegram.save_snapshots_dir = None

    cfg.outdoor.scene_mode = scene
    if scene == "outdoor":
        local_m = PROJECT_DIR / "yolo11m-pose.pt"
        cfg.pose.yolo_weights = str(local_m) if local_m.exists() else "yolo11m-pose.pt"
        cfg.pose.imgsz = 960
        cfg.pose.det_conf = 0.22
    if yolo_weights is not None:
        cfg.pose.yolo_weights = yolo_weights
        setattr(cfg, "_explicit_yolo_weights", True)
    if imgsz is not None:
        cfg.pose.imgsz = int(imgsz)
        setattr(cfg, "_explicit_imgsz", True)
    if det_conf is not None:
        cfg.pose.det_conf = float(det_conf)
        setattr(cfg, "_explicit_det_conf", True)
    if roi_config is not None:
        cfg.outdoor.roi_config_path = roi_config
    if no_env_model:
        cfg.outdoor.enable_env_model = False
    return cfg


def run_profile_benchmark(
    source: int | str,
    profile: str,
    checkpoint_path: str,
    scene: str = "indoor",
    device: str = "auto",
    backend: str = "auto",
    roi_config: str | None = None,
    save_output_path: str | None = None,
    max_frames: int | None = None,
    yolo_weights: str | None = None,
    imgsz: int | None = None,
    det_conf: float | None = None,
    explain_hud: bool = False,
    no_env_model: bool = False,
    no_fps_cap: bool = False,
) -> dict[str, Any]:
    """Run one deployment profile headlessly through `FallDetectionEngine` and collect metrics."""
    cfg = _build_engine_config(
        source=source,
        profile=profile,
        checkpoint_path=checkpoint_path,
        scene=scene,
        device=device,
        backend=backend,
        roi_config=roi_config,
        save_output_path=save_output_path,
        yolo_weights=yolo_weights,
        imgsz=imgsz,
        det_conf=det_conf,
        explain_hud=explain_hud,
        no_env_model=no_env_model,
        no_fps_cap=no_fps_cap,
    )
    engine = FallDetectionEngine(cfg)

    frame_counter = 0
    max_fall_prob = 0.0
    alert_records: list[dict[str, Any]] = []
    clf_calls = 0
    clf_time_s = 0.0
    in_clf_call = False

    def _wrap_clf(fn: Any) -> Any:
        def _timed(x: np.ndarray) -> Any:
            nonlocal clf_calls, clf_time_s, in_clf_call
            if in_clf_call:
                return fn(x)
            in_clf_call = True
            t0 = time.perf_counter()
            try:
                return fn(x)
            finally:
                clf_time_s += time.perf_counter() - t0
                clf_calls += 1
                in_clf_call = False

        return _timed

    engine.classifier.predict_standardized_batch = _wrap_clf(
        engine.classifier.predict_standardized_batch
    )
    if hasattr(engine.classifier, "predict_with_explanation"):
        engine.classifier.predict_with_explanation = _wrap_clf(
            engine.classifier.predict_with_explanation
        )

    orig_process = engine.fall_tracker.process_detections

    def _instrumented_process(_self_tracker: MultiPersonFallTracker, *args: Any, **kwargs: Any) -> Any:
        nonlocal frame_counter, max_fall_prob
        frame_counter += 1
        now_mono = kwargs.get("now_mono")
        if now_mono is None and len(args) >= 4:
            now_mono = args[3]
        persons_ui, fall_events = orig_process(*args, **kwargs)
        for p in persons_ui:
            prob = float(getattr(p, "probability", 0.0) or 0.0)
            if math.isfinite(prob) and prob > max_fall_prob:
                max_fall_prob = prob
        for ev in fall_events:
            alert_records.append(
                {
                    "frame": frame_counter,
                    "timestamp_sec": round(float(now_mono if now_mono is not None else 0.0), 3),
                    "event_type": str(getattr(ev, "event_type", "FALL")),
                    "person_id": int(getattr(ev, "person_id", -1)),
                    "confidence": round(float(getattr(ev, "confidence", 0.0)), 4),
                    "reason": str(getattr(ev, "reason", "") or ""),
                }
            )
        return persons_ui, fall_events

    engine.fall_tracker.process_detections = types.MethodType(
        _instrumented_process, engine.fall_tracker
    )

    t_start = time.perf_counter()
    summary = engine.run(max_frames=max_frames)
    elapsed_s = max(time.perf_counter() - t_start, 1e-6)

    frames = int(summary.get("frames", frame_counter))
    raw_frames = int(summary.get("raw_frames", frames))
    frame_step = int(summary.get("frame_step", 1))
    falls_confirmed = int(summary.get("falls_confirmed", len(alert_records)))
    wall_fps = float(frames / elapsed_s) if frames > 0 else 0.0
    effective_fps = float(raw_frames / elapsed_s) if raw_frames > 0 else wall_fps
    avg_inf_ms = float((elapsed_s * 1000.0) / frames) if frames > 0 else 0.0
    avg_clf_ms = float((clf_time_s * 1000.0) / clf_calls) if clf_calls > 0 else 0.0

    type_counts = dict(Counter(rec["event_type"] for rec in alert_records))
    alert_types = list(dict.fromkeys(rec["event_type"] for rec in alert_records))
    first_alert = alert_records[0] if alert_records else None

    meta = getattr(engine.classifier, "meta", None)
    cascade_stats: dict[str, Any] | None = None
    if hasattr(engine.classifier, "cascade_stats") and callable(engine.classifier.cascade_stats):
        cascade_stats = dict(engine.classifier.cascade_stats())

    sg = getattr(engine, "scene_guard", None)
    env_loaded = sg is not None and getattr(sg, "_model", None) is not None
    result: dict[str, Any] = {
        "profile": profile,
        "checkpoint": str(checkpoint_path),
        "checkpoint_name": Path(str(checkpoint_path)).name,
        "model_type": str(getattr(meta, "model_type", "unknown")),
        "num_members": int(getattr(meta, "num_members", 1)),
        "threshold": round(float(getattr(meta, "threshold", 0.0)), 4),
        "backend": str(getattr(engine, "backend_name", backend)),
        "device": str(getattr(engine, "device_str", device)),
        "scene": str(getattr(engine, "effective_scene_label", scene)),
        "pose_weights": Path(str(engine.cfg.pose.yolo_weights)).name,
        "pose_imgsz": int(engine.cfg.pose.imgsz),
        "env_model": Path(str(sg.weights)).name if env_loaded else None,
        "no_fps_cap": bool(no_fps_cap),
        "frame_step": frame_step,
        "frames": frames,
        "raw_frames": raw_frames,
        "stream_sample_fps": round(float(summary.get("effective_fps", 0.0)), 2),
        "elapsed_sec": round(elapsed_s, 4),
        "wall_fps": round(wall_fps, 2),
        "effective_fps": round(effective_fps, 2),
        "avg_inference_latency_ms": round(avg_inf_ms, 2),
        "avg_classifier_latency_ms": round(avg_clf_ms, 3),
        "classifier_calls": int(clf_calls),
        "total_alerts": len(alert_records),
        "falls_confirmed": falls_confirmed,
        "first_alert_frame": first_alert["frame"] if first_alert else None,
        "first_alert_timestamp_sec": first_alert["timestamp_sec"] if first_alert else None,
        "max_fall_probability": round(float(max_fall_prob), 4),
        "alert_types": alert_types,
        "alert_type_counts": type_counts,
        "alerts": alert_records,
    }
    if cascade_stats is not None:
        result["cascade_stats"] = cascade_stats
    return result


def _format_alert_breakdown(res: dict[str, Any]) -> str:
    """Format canonical alert type breakdown (`FALL`, `OCCLUDED_FALL`, `PIT_FALL`)."""
    counts = dict(res.get("alert_type_counts") or {})
    if not counts:
        types = res.get("alert_types") or []
        return ",".join(str(t) for t in types) if types else "-"
    ordered_keys = [k for k in ("FALL", "OCCLUDED_FALL", "PIT_FALL") if k in counts]
    ordered_keys.extend(k for k in counts if k not in ("FALL", "OCCLUDED_FALL", "PIT_FALL"))
    return ",".join(f"{k}:{int(counts[k])}" for k in ordered_keys)


def format_comparison_table(results: list[dict[str, Any]]) -> str:
    """Format a crisp fixed-width comparison table for stdout."""
    headers = [
        "Profile",
        "Model / Backend",
        "Time (s)",
        "FPS",
        "Eff FPS",
        "Lat (ms/f)",
        "Clf (ms)",
        "Cascade Esc%",
        "Alerts",
        "1st Frame (t)",
        "Max Prob",
        "Alert Breakdown",
    ]
    rows: list[list[str]] = []
    for r in results:
        first_str = (
            f"{r['first_alert_frame']} ({r['first_alert_timestamp_sec']:.2f}s)"
            if r["first_alert_frame"] is not None
            else "-"
        )
        types_str = _format_alert_breakdown(r)
        model_desc = f"{r['model_type']} ({r['backend']})"
        cs = r.get("cascade_stats")
        if isinstance(cs, dict):
            esc_pct = float(cs.get("escalation_rate", 0.0)) * 100.0
            s2 = int(cs.get("stage2_escalated_samples", 0))
            tot = int(cs.get("total_samples", 0))
            cascade_str = f"{esc_pct:.1f}% ({s2}/{tot})"
        else:
            cascade_str = "-"
        eff_fps = float(r.get("effective_fps", r["wall_fps"]))
        rows.append(
            [
                str(r["profile"]),
                model_desc,
                f"{float(r['elapsed_sec']):.2f}",
                f"{r['wall_fps']:.2f}",
                f"{eff_fps:.2f}",
                f"{r['avg_inference_latency_ms']:.2f}",
                f"{r['avg_classifier_latency_ms']:.2f}",
                cascade_str,
                str(r["total_alerts"]),
                first_str,
                f"{r['max_fall_probability']:.4f}",
                types_str,
            ]
        )

    widths = [
        max(len(headers[i]), *(len(row[i]) for row in rows)) if rows else len(headers[i])
        for i in range(len(headers))
    ]
    last_idx = len(headers) - 1
    fmt = " | ".join(
        f"{{:<{w}}}" if i in (0, 1, last_idx) else f"{{:>{w}}}" for i, w in enumerate(widths)
    )
    sep = "-+-".join("-" * w for w in widths)
    lines = [fmt.format(*headers), sep]
    for row in rows:
        lines.append(fmt.format(*row))
    return "\n".join(lines)


def _json_safe(obj: Any) -> Any:
    """Recursively convert NumPy/Path/non-finite values into strict JSON-serializable types."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    return obj


def _safe_video_dim(raw_val: Any, default: int) -> int:
    try:
        v = float(raw_val)
    except (TypeError, ValueError):
        return int(default)
    if not math.isfinite(v) or v <= 0.0:
        return int(default)
    return max(1, int(round(v)))


def _fit_tile_preserve_aspect(frame: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Convert any decoded frame to 3-channel BGR and fit `(target_h, target_w)` without distortion."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0 or frame.ndim < 2:
        return np.zeros((target_h, target_w, 3), dtype=np.uint8)
    if frame.ndim == 2:
        bgr = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    elif frame.shape[2] == 4:
        bgr = frame[:, :, :3]
    elif frame.shape[2] == 1:
        bgr = cv2.cvtColor(frame[:, :, 0], cv2.COLOR_GRAY2BGR)
    else:
        bgr = frame

    src_h, src_w = int(bgr.shape[0]), int(bgr.shape[1])
    if src_h <= 0 or src_w <= 0:
        return np.zeros((target_h, target_w, 3), dtype=np.uint8)
    if src_w == target_w and src_h == target_h:
        return bgr

    src_ar = float(src_w) / float(src_h)
    dst_ar = float(target_w) / float(target_h)
    if abs(src_ar - dst_ar) <= 0.02:
        interp = cv2.INTER_AREA if (src_w > target_w or src_h > target_h) else cv2.INTER_LINEAR
        return cv2.resize(bgr, (target_w, target_h), interpolation=interp)

    scale = min(float(target_w) / float(src_w), float(target_h) / float(src_h))
    new_w = max(1, min(target_w, int(round(src_w * scale))))
    new_h = max(1, min(target_h, int(round(src_h * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(bgr, (new_w, new_h), interpolation=interp)

    canvas = np.full((target_h, target_w, 3), (18, 18, 22), dtype=np.uint8)
    y0 = (target_h - new_h) // 2
    x0 = (target_w - new_w) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def _draw_tile_header(tile: np.ndarray, res: dict[str, Any]) -> np.ndarray:
    """Attach a dark summary header banner above a profile's rendered video frame."""
    header_h = 56
    _, w = tile.shape[:2]
    banner = np.full((header_h, w, 3), (24, 24, 28), dtype=np.uint8)
    cv2.line(banner, (0, header_h - 1), (w, header_h - 1), (75, 80, 95), 1)

    cs = res.get("cascade_stats")
    esc_suffix = (
        f", esc={float(cs.get('escalation_rate', 0.0)) * 100.0:.1f}%"
        if isinstance(cs, dict)
        else ""
    )
    thr_v = float(res.get("threshold", 0.0) or 0.0)
    fps_v = float(res.get("wall_fps", 0.0) or 0.0)
    lat_v = float(res.get("avg_inference_latency_ms", 0.0) or 0.0)
    maxp_v = float(res.get("max_fall_probability", 0.0) or 0.0)
    total_alerts = int(res.get("total_alerts", 0) or 0)
    line1 = (
        f"{str(res.get('profile', 'profile')).upper()} | {res.get('model_type', 'unknown')} "
        f"({res.get('backend', 'auto')}, thr={thr_v:.3f}{esc_suffix})"
    )
    alert_types = res.get("alert_types") or []
    types_str = ",".join(str(t) for t in alert_types) if alert_types else "NONE"
    first_f = res.get("first_alert_frame")
    first_str = f"@{first_f}" if first_f is not None else "-"
    line2 = (
        f"FPS: {fps_v:.1f} | {lat_v:.1f}ms | "
        f"Alerts: {total_alerts} ({first_str}) | MaxP: {maxp_v:.3f} | {types_str}"
    )
    base_scale = min(1.0, max(0.38, w / 640.0))
    font = cv2.FONT_HERSHEY_SIMPLEX
    s1 = 0.52 * base_scale
    s2 = 0.44 * base_scale
    w1 = cv2.getTextSize(line1, font, s1, 1)[0][0]
    w2 = cv2.getTextSize(line2, font, s2, 1)[0][0]
    max_text_w = max(w - 20, 40)
    if w1 > max_text_w:
        s1 *= max_text_w / float(w1)
    if w2 > max_text_w:
        s2 *= max_text_w / float(w2)

    accent = (60, 75, 250) if total_alerts > 0 else (70, 210, 90)
    cv2.putText(banner, line1, (10, 22), font, s1, (245, 245, 250), 1, cv2.LINE_AA)
    cv2.putText(banner, line2, (10, 44), font, s2, accent, 1, cv2.LINE_AA)
    return np.vstack([banner, tile])


def render_side_by_side_video(
    profile_videos: list[tuple[dict[str, Any], Path]],
    output_path: str | Path,
) -> Path:
    """Composite per-profile annotated MP4 videos into a single labeled side-by-side/grid MP4."""
    if not profile_videos:
        raise ValueError("No profile videos available to composite.")

    caps: list[cv2.VideoCapture] = []
    fps_vals: list[float] = []
    src_sizes: list[tuple[int, int]] = []
    try:
        for res, vpath in profile_videos:
            cap = cv2.VideoCapture(str(vpath))
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open rendered video for {res['profile']}: {vpath}")
            caps.append(cap)
            raw_fps = cap.get(cv2.CAP_PROP_FPS)
            fps = float(raw_fps) if raw_fps is not None else 30.0
            fps_vals.append(fps if math.isfinite(fps) and fps > 0.0 else 30.0)
            w = _safe_video_dim(cap.get(cv2.CAP_PROP_FRAME_WIDTH), 640)
            h = _safe_video_dim(cap.get(cv2.CAP_PROP_FRAME_HEIGHT), 480)
            src_sizes.append((w, h))

        n = len(caps)
        cols = n if n <= 3 else 2
        rows = math.ceil(n / cols)
        base_w, base_h = src_sizes[0]
        target_tile_w = base_w if n == 1 else min(base_w, 640)
        target_tile_w = max(320, target_tile_w - (target_tile_w % 2))
        target_tile_h = max(240, int(round(base_h * target_tile_w / max(base_w, 1))))
        target_tile_h -= target_tile_h % 2

        header_h = 56
        cell_w = target_tile_w
        cell_h = target_tile_h + header_h
        canvas_w = cols * cell_w
        canvas_h = rows * cell_h

        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_fps = fps_vals[0]
        writer = cv2.VideoWriter(
            str(out_p),
            cv2.VideoWriter_fourcc(*"mp4v"),
            out_fps,
            (canvas_w, canvas_h),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Failed to open side-by-side VideoWriter at: {out_p}")

        last_frames: list[np.ndarray | None] = [None] * n
        frames_written = 0
        try:
            while True:
                reads = [cap.read() for cap in caps]
                if not any(ok and frm is not None and getattr(frm, "size", 0) > 0 for ok, frm in reads):
                    break

                canvas = np.full((canvas_h, canvas_w, 3), (18, 18, 22), dtype=np.uint8)
                for idx, ((ok, frm), (res, _)) in enumerate(zip(reads, profile_videos)):
                    if ok and frm is not None and getattr(frm, "size", 0) > 0:
                        resized = _fit_tile_preserve_aspect(frm, target_tile_w, target_tile_h)
                        last_frames[idx] = resized
                    elif last_frames[idx] is not None:
                        resized = last_frames[idx]
                    else:
                        resized = np.zeros((target_tile_h, target_tile_w, 3), dtype=np.uint8)

                    assert resized is not None
                    tile = _draw_tile_header(resized, res)
                    r_idx = idx // cols
                    c_idx = idx % cols
                    y0, x0 = r_idx * cell_h, c_idx * cell_w
                    canvas[y0 : y0 + cell_h, x0 : x0 + cell_w] = tile
                writer.write(canvas)
                frames_written += 1
        finally:
            writer.release()

        if frames_written == 0:
            out_p.unlink(missing_ok=True)
            raise RuntimeError("No decoded frames available to render side-by-side comparison video.")

        return out_p
    finally:
        for cap in caps:
            cap.release()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare Fall Detection v2 vs v4 profiles side-by-side on a video."
    )
    parser.add_argument(
        "--video",
        type=str,
        required=True,
        help="Input video path (.mp4/.avi), RTSP URL, or webcam index (e.g. '0').",
    )
    parser.add_argument(
        "--profiles",
        type=str,
        default=_DEFAULT_PROFILES,
        help=(
            f"Comma-separated profiles to compare (default: {_DEFAULT_PROFILES}; "
            f"choices: {', '.join(MODEL_PROFILES.keys())}, or 'all')."
        ),
    )
    parser.add_argument(
        "--scene",
        type=str,
        choices=["auto", "indoor", "outdoor"],
        default="indoor",
        help="Scene mode ('indoor' default, 'auto' adaptive guard, or 'outdoor' for Hanoi Outdoor Guard).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Inference device ('auto', 'cuda', 'mps', 'cpu').",
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=["auto", "pytorch", "onnx", "tensorrt"],
        default="auto",
        help="Classifier runtime backend ('auto', 'pytorch', 'onnx', 'tensorrt').",
    )
    parser.add_argument(
        "--roi-config",
        type=str,
        default=None,
        help="Optional ROI JSON config path (hazard_zones, safe_exit_zones, ignore_zones).",
    )
    parser.add_argument(
        "--yolo-weights",
        type=str,
        default=None,
        help="Optional override for YOLOv11-Pose weights.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=None,
        help="Optional override for YOLO inference resolution.",
    )
    parser.add_argument(
        "--det-conf",
        type=float,
        default=None,
        help="Optional override for YOLO person detection confidence.",
    )
    parser.add_argument(
        "--explain-hud",
        action="store_true",
        help="Enable temporal attention sparkline & joint saliency overlay on saved tiles.",
    )
    parser.add_argument(
        "--no-env-model",
        action="store_true",
        help="Disable heavy scene segmentation model even when --scene outdoor is set.",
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
        "--max-frames",
        type=int,
        default=None,
        help="Optional cap on processed frames per profile.",
    )
    parser.add_argument(
        "--out-json",
        type=str,
        default=None,
        help="Optional output JSON report path.",
    )
    parser.add_argument(
        "--save-side-by-side",
        type=str,
        default=None,
        help="Optional output MP4 path rendering labeled side-by-side/grid comparison.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.max_frames is not None and args.max_frames < 1:
        parser.error(f"--max-frames must be >= 1 (got {args.max_frames}).")
    if args.imgsz is not None and args.imgsz < 64:
        parser.error(f"--imgsz must be >= 64 (got {args.imgsz}).")
    if args.det_conf is not None and (not math.isfinite(args.det_conf) or not (0.0 < args.det_conf < 1.0)):
        parser.error(f"--det-conf must be strictly between 0.0 and 1.0 (got {args.det_conf}).")
    if args.yolo_weights is not None and not args.yolo_weights.strip():
        parser.error("--yolo-weights cannot be empty.")
    if args.out_json is not None and not args.out_json.strip():
        parser.error("--out-json cannot be empty.")
    if args.save_side_by_side is not None and not args.save_side_by_side.strip():
        parser.error("--save-side-by-side cannot be empty.")
    if args.roi_config is not None and not Path(args.roi_config).is_file():
        parser.error(f"--roi-config file not found: {args.roi_config}")

    try:
        source = _parse_video_source(args.video)
        requested_profiles = parse_profile_list(args.profiles)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))

    resolved_runs: list[tuple[str, str]] = []
    skipped_profiles: list[dict[str, str]] = []
    for prof in requested_profiles:
        ckpt, skip_reason = resolve_profile_checkpoint_for_comparison(
            profile=prof, backend=args.backend
        )
        if ckpt is None:
            logger.warning("Skipping profile '%s': %s", prof, skip_reason)
            skipped_profiles.append({"profile": prof, "reason": str(skip_reason)})
        else:
            resolved_runs.append((prof, ckpt))

    if not resolved_runs:
        fallback_ckpt, fallback_err = resolve_profile_checkpoint_for_comparison(
            profile="legacy-v2", backend="auto"
        )
        if fallback_ckpt is not None:
            logger.warning(
                "No requested v4 profiles available locally; falling back to 'legacy-v2' (%s).",
                fallback_ckpt,
            )
            resolved_runs.append(("legacy-v2", fallback_ckpt))
        else:
            logger.error(
                "No runnable model checkpoints found for profiles=%s (%s).",
                requested_profiles,
                fallback_err,
            )
            return 1

    results: list[dict[str, Any]] = []
    temp_ctx = tempfile.TemporaryDirectory(prefix="fall_cmp_") if args.save_side_by_side else None
    profile_videos: list[tuple[dict[str, Any], Path]] = []

    try:
        for prof, ckpt in resolved_runs:
            tmp_mp4: Path | None = None
            if temp_ctx is not None:
                tmp_mp4 = Path(temp_ctx.name) / f"{prof}.mp4"
            logger.info("Running profile '%s' (%s)...", prof, Path(ckpt).name)
            res = run_profile_benchmark(
                source=source,
                profile=prof,
                checkpoint_path=ckpt,
                scene=args.scene,
                device=args.device,
                backend=args.backend,
                roi_config=args.roi_config,
                save_output_path=str(tmp_mp4) if tmp_mp4 is not None else None,
                max_frames=args.max_frames,
                yolo_weights=args.yolo_weights,
                imgsz=args.imgsz,
                det_conf=args.det_conf,
                explain_hud=args.explain_hud,
                no_env_model=args.no_env_model,
                no_fps_cap=args.no_fps_cap,
            )
            results.append(res)
            if tmp_mp4 is not None and tmp_mp4.is_file():
                profile_videos.append((res, tmp_mp4))

        print("\n=== Fall Detection Profile Comparison ===")
        print(
            f"Video: {args.video} | Scene: {args.scene} | Device: {args.device} | "
            f"Backend: {args.backend} | FPS Cap: {'OFF (--no-fps-cap)' if args.no_fps_cap else 'AUTO (~30 FPS HD)'}"
        )
        if skipped_profiles:
            skipped_str = ", ".join(f"{s['profile']} ({s['reason']})" for s in skipped_profiles)
            print(f"Skipped: {skipped_str}")
        print()
        print(format_comparison_table(results))
        print()

        side_by_side_out: str | None = None
        if args.save_side_by_side:
            if profile_videos:
                try:
                    rendered_path = render_side_by_side_video(profile_videos, args.save_side_by_side)
                    side_by_side_out = str(rendered_path)
                    logger.info("Saved side-by-side comparison video: %s", rendered_path)
                except RuntimeError as exc:
                    logger.warning("Skipped side-by-side render (%s).", exc)
            else:
                logger.warning("No per-profile video frames captured; skipped side-by-side render.")

        if args.out_json:
            out_json_path = Path(args.out_json)
            out_json_path.parent.mkdir(parents=True, exist_ok=True)
            payload = _json_safe(
                {
                    "video": str(args.video),
                    "scene": args.scene,
                    "device": args.device,
                    "backend": args.backend,
                    "roi_config": args.roi_config,
                    "no_fps_cap": bool(args.no_fps_cap),
                    "max_frames": args.max_frames,
                    "profiles_requested": requested_profiles,
                    "profiles_executed": [r["profile"] for r in results],
                    "skipped_profiles": skipped_profiles,
                    "side_by_side_video": side_by_side_out,
                    "results": results,
                }
            )
            out_json_path.write_text(
                json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8"
            )
            logger.info("Saved comparison JSON report: %s", out_json_path)
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()

    return 0


if __name__ == "__main__":
    sys.exit(main())
