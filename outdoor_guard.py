"""
Heavy Outdoor & Urban Traffic Scene Guard, ROI Zone Manager, Clutter Filter,
and Pre-Event Rescue Snapshot Buffer (Hanoi Street & Indoor Universal Protection).

Supports pluggable heavy scene architectures via `--env-model`:
  - `yoloe-11l-seg.pt` (default — Open-Vocabulary Pixel Segmentation: vehicles,
    Hanoi motorcycles/scooters, static furniture, animals, AND dynamic road hazards
    like open manholes / sewer holes / road pits)
  - `yolo11l-seg.pt` / `yolo11m-seg.pt` (COCO-80 Instance Segmentation masks)
  - `rtdetr-l.pt` / `rtdetr-x.pt` (Transformer detector for dense/night traffic)
  - `yolov8l-worldv2.pt` (Open-Vocabulary box detector)
"""

from __future__ import annotations

import json
import logging
import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Open-vocabulary prompts tailored for both Hanoi urban streets and indoor rooms
OUTDOOR_VEHICLE_PROMPTS: tuple[str, ...] = ("car", "bus", "truck", "van")
OUTDOOR_TWO_WHEELER_PROMPTS: tuple[str, ...] = ("motorcycle", "scooter", "motorbike", "bicycle")
OUTDOOR_FURNITURE_PROMPTS: tuple[str, ...] = ("table", "desk", "sofa", "couch", "chair", "bench", "counter")
OUTDOOR_ANIMAL_PROMPTS: tuple[str, ...] = ("dog", "cat")
OUTDOOR_HAZARD_PROMPTS: tuple[str, ...] = (
    "open manhole",
    "sewer hole",
    "road pit",
    "construction hole",
    "drain",
)

DEFAULT_OUTDOOR_PROMPTS: tuple[str, ...] = (
    OUTDOOR_VEHICLE_PROMPTS
    + OUTDOOR_TWO_WHEELER_PROMPTS
    + OUTDOOR_FURNITURE_PROMPTS
    + OUTDOOR_ANIMAL_PROMPTS
    + OUTDOOR_HAZARD_PROMPTS
)

# COCO-80 fallback mapping when running closed-set yolo11*-seg or rtdetr-*
_COCO_CLASS_MAP: dict[int, tuple[str, str]] = {
    1: ("two_wheeler", "bicycle"),
    2: ("vehicle", "car"),
    3: ("two_wheeler", "motorcycle"),
    5: ("vehicle", "bus"),
    7: ("vehicle", "truck"),
    13: ("static_furniture", "bench"),
    15: ("animal", "cat"),
    16: ("animal", "dog"),
    56: ("static_furniture", "chair"),
    57: ("static_furniture", "couch"),
    60: ("static_furniture", "table"),
}


def classify_prompt_category(label: str) -> str:
    """Map an open-vocabulary or COCO label string to its canonical guard category."""
    low = (label or "").strip().lower()
    if low in OUTDOOR_VEHICLE_PROMPTS:
        return "vehicle"
    if low in OUTDOOR_TWO_WHEELER_PROMPTS:
        return "two_wheeler"
    if low in OUTDOOR_FURNITURE_PROMPTS or "table" in low or "desk" in low:
        return "static_furniture"
    if low in OUTDOOR_ANIMAL_PROMPTS:
        return "animal"
    if low in OUTDOOR_HAZARD_PROMPTS or "manhole" in low or "sewer" in low or "pit" in low or "hole" in low:
        return "hazard"
    return "other"


_OUTDOOR_TRIGGER_CATEGORIES: frozenset[str] = frozenset(
    {"vehicle", "two_wheeler", "motorcycle", "hazard"}
)


def find_local_env_weights(
    weights: str | Path | None,
    fallback_weights: str | Path | None = None,
    extra_candidates: Sequence[str | Path] | None = ("yolo11s-seg.pt", "yolo11n-seg.pt"),
    base_dir: str | Path | None = None,
) -> str | None:
    """
    Pure disk lookup returning the first existing local scene-guard weight file path
    without triggering an Ultralytics hub download.

    Checks candidates in priority order `[weights, fallback_weights, *extra_candidates]`.
    When `base_dir` is provided, relative paths are checked strictly under `base_dir`;
    otherwise relative paths check CWD first and then `PROJECT_DIR`.
    """
    project_dir = Path(__file__).resolve().parent
    base_path = Path(base_dir).expanduser() if base_dir is not None else None
    candidates: list[str | Path | None] = [weights, fallback_weights]
    if extra_candidates:
        candidates.extend(extra_candidates)

    seen: set[str] = set()
    for spec in candidates:
        raw = str(spec or "").strip()
        if not raw or raw in seen:
            continue
        seen.add(raw)
        p = Path(raw).expanduser()
        if p.is_absolute():
            if p.is_file():
                return str(p)
        elif base_path is not None:
            cand = base_path / p
            if cand.is_file():
                return str(cand)
        else:
            if p.is_file():
                return str(p.resolve())
            proj_cand = project_dir / p
            if proj_cand.is_file():
                return str(proj_cand)
    return None


def has_local_env_weights(
    weights: str | Path | None,
    fallback_weights: str | Path | None = None,
    base_dir: str | Path | None = None,
) -> bool:
    """
    Check whether either scene-guard weight path already exists on disk without
    triggering an Ultralytics hub download.
    """
    return (
        find_local_env_weights(
            weights,
            fallback_weights=fallback_weights,
            extra_candidates=(),
            base_dir=base_dir,
        )
        is not None
    )


def has_outdoor_traffic_or_hazard(obstacles: Iterable[Any] | None) -> bool:
    """
    Return True when any detected obstacle belongs to outdoor traffic
    (`vehicle`, `two_wheeler`, `motorcycle`) or dynamic road `hazard` categories
    (excluding indoor furniture and animals).
    """
    if obstacles is None:
        return False
    for obs in obstacles:
        cat = obs.get("category") if isinstance(obs, dict) else getattr(obs, "category", None)
        if str(cat or "").strip().lower() in _OUTDOOR_TRIGGER_CATEGORIES:
            return True
    return False


def compute_fps_normalized_stride(
    base_stride: int,
    effective_fps: float,
    target_hz: float,
) -> int:
    """
    Scale a frame-based scene-guard stride upward for high-FPS streams so inference
    frequency stays bounded near `target_hz` without ever shrinking below `base_stride`.
    """
    try:
        if isinstance(base_stride, bool):
            floor_stride = 1
        else:
            b_val = float(base_stride)
            floor_stride = max(1, int(round(b_val))) if math.isfinite(b_val) else 1
    except (TypeError, ValueError):
        floor_stride = 1
    try:
        eff_fps = float(effective_fps)
        hz = float(target_hz)
    except (TypeError, ValueError):
        return floor_stride
    if not (math.isfinite(eff_fps) and math.isfinite(hz) and eff_fps > 0.0 and hz > 0.0):
        return floor_stride
    ratio = eff_fps / hz
    if not math.isfinite(ratio):
        return floor_stride
    return max(floor_stride, max(1, int(round(ratio))))


def _sanitize_bbox_xyxy(bbox: Any) -> np.ndarray | None:
    """Return a finite, ordered (4,) float32 [x1, y1, x2, y2] bbox or None if invalid."""
    if bbox is None:
        return None
    try:
        arr = np.asarray(bbox, dtype=np.float32).reshape(-1)
    except (TypeError, ValueError):
        return None
    if arr.size < 4 or not np.all(np.isfinite(arr[:4])):
        return None
    x1, y1, x2, y2 = float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3])
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def _sanitize_polygon(poly: Any) -> np.ndarray | None:
    """Return a finite (K, 2) float32 polygon with K >= 3, or None if invalid."""
    if poly is None:
        return None
    try:
        pts = np.asarray(poly, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] != 2 or not np.all(np.isfinite(pts)):
        return None
    return pts


@dataclass
class TrackedObstacle:
    """Tracked vehicle, two-wheeler, static obstacle, animal, or dynamic road hazard."""

    obs_id: int
    category: str                       # vehicle | two_wheeler | static_furniture | animal | hazard
    label: str
    bbox_xyxy: np.ndarray               # (4,) float32 [x1, y1, x2, y2]
    confidence: float
    last_seen_mono: float
    mask_polygon: np.ndarray | None = None  # Optional (K, 2) float32 pixel contour from *-seg
    vx_px_s: float = 0.0
    vy_px_s: float = 0.0
    speed_px_s: float = 0.0
    is_moving: bool = False
    moving_streak: int = 0
    seen_count: int = 1
    _center_history: deque[tuple[float, float, float]] = field(
        default_factory=lambda: deque(maxlen=4), repr=False, compare=False
    )

    @property
    def center(self) -> tuple[float, float]:
        return (
            0.5 * float(self.bbox_xyxy[0] + self.bbox_xyxy[2]),
            0.5 * float(self.bbox_xyxy[1] + self.bbox_xyxy[3]),
        )

    @property
    def scale_px(self) -> float:
        return max(
            float(self.bbox_xyxy[2] - self.bbox_xyxy[0]),
            float(self.bbox_xyxy[3] - self.bbox_xyxy[1]),
            1.0,
        )

    def contains_point(self, px: float, py: float, pad_px: float = 0.0) -> bool:
        """Pixel-accurate point-in-polygon check when segmentation mask exists, else bbox."""
        fpx, fpy, fpad = float(px), float(py), float(pad_px)
        if not (math.isfinite(fpx) and math.isfinite(fpy) and math.isfinite(fpad)):
            return False
        bb = _sanitize_bbox_xyxy(self.bbox_xyxy)
        if bb is None:
            return False
        x1, y1, x2, y2 = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
        if not (x1 - fpad <= fpx <= x2 + fpad and y1 - fpad <= fpy <= y2 + fpad):
            return False
        poly_pts = _sanitize_polygon(self.mask_polygon)
        if poly_pts is not None:
            poly = poly_pts.reshape(-1, 1, 2)
            dist = cv2.pointPolygonTest(poly, (fpx, fpy), True)
            return dist >= -fpad
        return True

    def overlap_fraction_with_bbox(
        self, target_bbox: np.ndarray, grid_n: int = 5
    ) -> float:
        """
        Compute fraction of `target_bbox` covered by this obstacle.
        Uses a fast `grid_n x grid_n` polygon sample grid when a pixel segmentation mask
        is available (solving diagonal parked-car bbox over-coverage!), or exact area overlap
        for bbox-only detectors (e.g. RT-DETR).
        """
        tbb = _sanitize_bbox_xyxy(target_bbox)
        obb = _sanitize_bbox_xyxy(self.bbox_xyxy)
        if tbb is None or obb is None:
            return 0.0
        tx1, ty1, tx2, ty2 = float(tbb[0]), float(tbb[1]), float(tbb[2]), float(tbb[3])
        tw = max(tx2 - tx1, 1.0)
        th = max(ty2 - ty1, 1.0)
        ox1, oy1, ox2, oy2 = float(obb[0]), float(obb[1]), float(obb[2]), float(obb[3])
        ix1, iy1 = max(tx1, ox1), max(ty1, oy1)
        ix2, iy2 = min(tx2, ox2), min(ty2, oy2)
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0

        poly_pts = _sanitize_polygon(self.mask_polygon)
        if poly_pts is not None:
            gn = max(1, int(grid_n))
            poly = poly_pts.reshape(-1, 1, 2)
            xs = np.linspace(tx1 + 0.1 * tw, tx2 - 0.1 * tw, gn)
            ys = np.linspace(ty1 + 0.1 * th, ty2 - 0.1 * th, gn)
            hits = 0
            total = gn * gn
            for gy in ys:
                for gx in xs:
                    if cv2.pointPolygonTest(poly, (float(gx), float(gy)), False) >= 0.0:
                        hits += 1
            return float(hits) / float(total)

        inter = (ix2 - ix1) * (iy2 - iy1)
        return float(inter / max(tw * th, 1.0))


def _bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
    ba = _sanitize_bbox_xyxy(a)
    bb = _sanitize_bbox_xyxy(b)
    if ba is None or bb is None:
        return 0.0
    ix1, iy1 = max(float(ba[0]), float(bb[0])), max(float(ba[1]), float(bb[1]))
    ix2, iy2 = min(float(ba[2]), float(bb[2])), min(float(ba[3]), float(bb[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(ba[2] - ba[0])) * max(0.0, float(ba[3] - ba[1]))
    area_b = max(0.0, float(bb[2] - bb[0])) * max(0.0, float(bb[3] - bb[1]))
    return float(inter / max(area_a + area_b - inter, 1e-6))


# ==============================================================================
# 1. Fixed Camera ROI Zone Manager (hazard_zones · safe_exit_zones · ignore_zones)
# ==============================================================================

@dataclass
class ROIPolygon:
    name: str
    points_norm: np.ndarray  # (K, 2) float32 in [0, 1]


class ROIZoneManager:
    """Manages fixed-camera normalized polygon zones loaded from JSON (`--roi-config`)."""

    def __init__(
        self,
        hazard_zones: Sequence[ROIPolygon] = (),
        safe_exit_zones: Sequence[ROIPolygon] = (),
        ignore_zones: Sequence[ROIPolygon] = (),
    ) -> None:
        self.hazard_zones: list[ROIPolygon] = list(hazard_zones)
        self.safe_exit_zones: list[ROIPolygon] = list(safe_exit_zones)
        self.ignore_zones: list[ROIPolygon] = list(ignore_zones)

    @classmethod
    def from_json_file(cls, path: str | Path) -> "ROIZoneManager":
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"ROI config JSON not found at: {p}")
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Invalid UTF-8 encoding in ROI config JSON {p}: {exc}") from exc
        data = json.loads(text)
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ROIZoneManager":
        if not isinstance(data, dict):
            raise ValueError(
                f"ROI config must be a JSON object (dict), got {type(data).__name__}."
            )

        def _parse(key: str) -> list[ROIPolygon]:
            raw_zones = data.get(key, [])
            if raw_zones is None:
                return []
            if not isinstance(raw_zones, (list, tuple)):
                raise ValueError(
                    f"ROI config field {key!r} must be a list of zone objects, got {type(raw_zones).__name__}."
                )
            out: list[ROIPolygon] = []
            for idx, entry in enumerate(raw_zones):
                if not isinstance(entry, dict):
                    logger.warning("Skipping malformed ROI entry %s[%d]: expected dict.", key, idx)
                    continue
                pts = _sanitize_polygon(entry.get("polygon", []))
                if pts is None:
                    logger.warning(
                        "Skipping malformed ROI polygon %s[%d] (%r).",
                        key,
                        idx,
                        entry.get("name", f"{key}_{idx}"),
                    )
                    continue
                out.append(ROIPolygon(name=str(entry.get("name", f"{key}_{idx}")), points_norm=pts))
            return out

        return cls(
            hazard_zones=_parse("hazard_zones"),
            safe_exit_zones=_parse("safe_exit_zones"),
            ignore_zones=_parse("ignore_zones"),
        )

    @staticmethod
    def _point_in_zones(
        zones: Sequence[ROIPolygon], pt_xy: tuple[float, float], frame_shape: tuple[int, int] | None
    ) -> str | None:
        if not zones or frame_shape is None:
            return None
        h, w = int(frame_shape[0]), int(frame_shape[1])
        if h <= 0 or w <= 0:
            return None
        px, py = float(pt_xy[0]), float(pt_xy[1])
        if not (math.isfinite(px) and math.isfinite(py)):
            return None
        for z in zones:
            pts_norm = _sanitize_polygon(getattr(z, "points_norm", None))
            if pts_norm is None:
                continue
            poly_px = np.column_stack([pts_norm[:, 0] * w, pts_norm[:, 1] * h]).astype(np.float32)
            if cv2.pointPolygonTest(poly_px.reshape(-1, 1, 2), (px, py), False) >= 0.0:
                return z.name
        return None

    def is_in_ignore_zone(self, bbox_xyxy: np.ndarray, frame_shape: tuple[int, int] | None) -> bool:
        bb = _sanitize_bbox_xyxy(bbox_xyxy)
        if bb is None:
            return False
        cx = 0.5 * float(bb[0] + bb[2])
        cy = 0.5 * float(bb[1] + bb[3])
        return self._point_in_zones(self.ignore_zones, (cx, cy), frame_shape) is not None

    def match_safe_exit(self, pt_xy: tuple[float, float], frame_shape: tuple[int, int] | None) -> str | None:
        return self._point_in_zones(self.safe_exit_zones, pt_xy, frame_shape)

    def match_hazard_zone(self, pt_xy: tuple[float, float], frame_shape: tuple[int, int] | None) -> str | None:
        return self._point_in_zones(self.hazard_zones, pt_xy, frame_shape)


# ==============================================================================
# 2. Heavy Scene Guard (YOLOE-11L-Seg · YOLOv11*-Seg · RT-DETR · YOLO-World)
# ==============================================================================

class HeavySceneGuard:
    """
    Pixel-exact outdoor & indoor obstacle tracker separating MOVING vehicles from STATIC
    parked cars / tables / dynamic road hazards (open manholes / sewer holes).
    """

    def __init__(
        self,
        weights: str = "yoloe-11l-seg.pt",
        fallback_weights: str = "yolo11l-seg.pt",
        device: str = "auto",
        imgsz: int = 640,
        conf: float = 0.25,
        detect_stride: int = 3,
        prompts: Sequence[str] = DEFAULT_OUTDOOR_PROMPTS,
        load_model: bool = True,
        obstacle_memory_seconds: float = 1.2,
        hazard_memory_seconds: float = 15.0,
    ) -> None:
        self.weights = str(weights)
        self.fallback_weights = str(fallback_weights)
        self.device = str(device)
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self._last_frame_mono: float | None = None
        self._last_detect_mono: float | None = None
        self._est_frame_dt: float = 0.0
        self._observed_detect_dt: float = 0.0
        self.detect_stride: int = 3
        self.set_detect_stride(detect_stride)
        self.prompts = tuple(prompts)
        self.obstacle_memory_seconds = (
            max(0.1, float(obstacle_memory_seconds))
            if math.isfinite(float(obstacle_memory_seconds))
            else 1.2
        )
        self.hazard_memory_seconds = (
            max(0.5, float(hazard_memory_seconds))
            if math.isfinite(float(hazard_memory_seconds))
            else 15.0
        )

        self._model: Any = None
        self._model_kind: str = "none"
        self._frame_counter: int = 0
        self._last_detect_frame: int | None = None
        self._next_obs_id: int = 1
        self.obstacles: dict[int, TrackedObstacle] = {}
        # Recent snapshot history of MOVING vehicle masks/boxes for occlusion checking around vanish time
        self._moving_vehicle_history: deque[tuple[float, list[TrackedObstacle]]] = deque(maxlen=60)

        if load_model:
            self._load_scene_model()

    def set_detect_stride(self, stride: int) -> int:
        """Dynamically adjust scene inference stride in frames (clamped >= 1)."""
        if isinstance(stride, bool):
            return self.detect_stride
        try:
            val = float(stride)
        except (TypeError, ValueError):
            return self.detect_stride
        if not math.isfinite(val):
            return self.detect_stride
        self.detect_stride = max(1, int(round(val)))
        if self._est_frame_dt > 0.0 and self._observed_detect_dt > 0.0:
            self._observed_detect_dt = min(
                self._observed_detect_dt, float(self.detect_stride) * self._est_frame_dt
            )
        return self.detect_stride

    def _effective_obstacle_memory(self) -> float:
        """
        Return obstacle retention/matching window in seconds.
        Matches `self.obstacle_memory_seconds` when called directly in unit tests,
        and adapts safely upward when `update_from_frame()` observes a low-FPS probe
        cadence whose inter-detect `dt` exceeds `obstacle_memory_seconds`.
        """
        stride_dt = (
            float(self.detect_stride) * self._est_frame_dt
            if self._est_frame_dt > 0.0
            else 0.0
        )
        cadence_dt = max(stride_dt, self._observed_detect_dt)
        if cadence_dt <= 0.0:
            return self.obstacle_memory_seconds
        return max(self.obstacle_memory_seconds, min(4.0, cadence_dt * 1.35 + 0.25))

    @staticmethod
    def has_outdoor_traffic_or_hazard(obstacles: Iterable[Any] | None) -> bool:
        """Return True if any obstacle indicates outdoor traffic or a road hazard."""
        return has_outdoor_traffic_or_hazard(obstacles)

    @staticmethod
    def compute_fps_normalized_stride(
        base_stride: int,
        effective_fps: float,
        target_hz: float,
    ) -> int:
        """Return an FPS-normalized scene-guard stride clamped >= `base_stride`."""
        return compute_fps_normalized_stride(base_stride, effective_fps, target_hz)

    def _init_single_model(self, weights_name: str) -> tuple[Any, str]:
        import ultralytics

        low = Path(weights_name).name.lower()
        if "yoloe" in low and hasattr(ultralytics, "YOLOE"):
            m = ultralytics.YOLOE(weights_name)
            try:
                pe = m.get_text_pe(list(self.prompts))
                m.set_classes(list(self.prompts), pe)
            except Exception as exc:
                logger.warning("YOLOE text prompt setup warning (%s); using default prompts.", exc)
            return m, "yoloe"
        if "rtdetr" in low and hasattr(ultralytics, "RTDETR"):
            return ultralytics.RTDETR(weights_name), "rtdetr"
        if "world" in low and hasattr(ultralytics, "YOLOWorld"):
            m = ultralytics.YOLOWorld(weights_name)
            m.set_classes(list(self.prompts))
            return m, "yoloworld"
        return ultralytics.YOLO(weights_name), "yolo"

    def _load_scene_model(self) -> None:
        from model import resolve_device

        self._resolved_device = str(resolve_device(self.device))
        project_dir = Path(__file__).resolve().parent
        for candidate in (self.weights, self.fallback_weights):
            spec = str(candidate or "").strip()
            if not spec:
                continue
            cand_path = Path(spec).expanduser()
            if not cand_path.is_file() and not cand_path.is_absolute():
                proj_cand = project_dir / cand_path
                if proj_cand.is_file():
                    spec = str(proj_cand)
            try:
                self._model, self._model_kind = self._init_single_model(spec)
                logger.info(
                    "Loaded HeavySceneGuard model: %s (kind=%s) on %s (stride=%d imgsz=%d)",
                    spec,
                    self._model_kind,
                    self._resolved_device,
                    self.detect_stride,
                    self.imgsz,
                )
                return
            except Exception as exc:
                logger.warning("Could not load scene model %r (%s); trying fallback.", spec, exc)
        logger.warning("HeavySceneGuard running without neural scene model (ROI & physics rules remain active).")

    def update_from_frame(self, frame: np.ndarray, now_mono: float) -> list[TrackedObstacle]:
        """Run scene segmentation/detection every `detect_stride` frames and update obstacle tracks."""
        if math.isfinite(float(now_mono)):
            t_now = float(now_mono)
            if self._last_frame_mono is not None:
                df = t_now - self._last_frame_mono
                if df < 0.0:
                    self._est_frame_dt = 0.0
                    self._observed_detect_dt = 0.0
                    self._last_detect_mono = None
                elif 0.0 < df <= 1.0:
                    self._est_frame_dt = (
                        df if self._est_frame_dt <= 0.0 else (0.7 * self._est_frame_dt + 0.3 * df)
                    )
            self._last_frame_mono = t_now
        self._frame_counter += 1
        should_run = (
            self._last_detect_frame is None
            or (self._frame_counter - self._last_detect_frame) >= self.detect_stride
        )
        if self._model is not None and should_run:
            self._last_detect_frame = self._frame_counter
            if math.isfinite(float(now_mono)):
                t_now = float(now_mono)
                if self._last_detect_mono is not None:
                    det_dt = t_now - self._last_detect_mono
                    if 0.0 < det_dt <= 5.0:
                        stride_dt = (
                            float(self.detect_stride) * self._est_frame_dt
                            if self._est_frame_dt > 0.0
                            else det_dt
                        )
                        self._observed_detect_dt = min(det_dt, max(stride_dt, det_dt))
                self._last_detect_mono = t_now
            try:
                dev = getattr(self, "_resolved_device", "cpu")
                results = self._model.predict(
                    source=frame, imgsz=self.imgsz, conf=self.conf, device=dev, verbose=False
                )
                detections = self._unpack_ultralytics_result(results[0] if results else None)
                self.update_obstacles(detections, now_mono)
            except Exception as exc:
                logger.debug("HeavySceneGuard frame inference skipped: %s", exc)
                self._prune_expired(now_mono)
        else:
            self._prune_expired(now_mono)
        return list(self.obstacles.values())

    def _unpack_ultralytics_result(self, res: Any) -> list[dict[str, Any]]:
        if res is None or res.boxes is None or len(res.boxes) == 0:
            return []
        xyxy = res.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
        confs = res.boxes.conf.detach().cpu().numpy().astype(np.float32)
        clss = res.boxes.cls.detach().cpu().numpy().astype(np.int64)
        names = getattr(res, "names", {}) or {}
        masks_xy = getattr(res.masks, "xy", None) if getattr(res, "masks", None) is not None else None

        out: list[dict[str, Any]] = []
        for i in range(len(xyxy)):
            bb = _sanitize_bbox_xyxy(xyxy[i, :4])
            conf_i = float(confs[i])
            if bb is None or not math.isfinite(conf_i):
                continue
            cls_id = int(clss[i])
            if self._model_kind in ("yolo", "rtdetr"):
                if cls_id not in _COCO_CLASS_MAP:
                    continue
                cat, lbl = _COCO_CLASS_MAP[cls_id]
            else:
                default_lbl = (
                    self.prompts[cls_id] if 0 <= cls_id < len(self.prompts) else "other"
                )
                lbl = str(names.get(cls_id, default_lbl))
                cat = classify_prompt_category(lbl)
                if cat == "other":
                    continue
            poly = (
                _sanitize_polygon(masks_xy[i])
                if (masks_xy is not None and i < len(masks_xy))
                else None
            )
            out.append(
                {
                    "category": cat,
                    "label": lbl,
                    "bbox_xyxy": bb,
                    "confidence": conf_i,
                    "mask_polygon": poly,
                }
            )
        return out

    def update_obstacles(
        self, detections: Sequence[dict[str, Any]], now_mono: float
    ) -> list[TrackedObstacle]:
        """
        Match new obstacle observations to tracked obstacles, compute per-obstacle pixel speed,
        and classify MOVING vehicles vs STATIC parked cars / tables / road hazards.
        """
        if not math.isfinite(float(now_mono)):
            return list(self.obstacles.values())
        t_now = float(now_mono)
        eff_obs_mem = self._effective_obstacle_memory()
        non_hazard_match_dt = max(1.0, eff_obs_mem)

        parsed_dets: list[
            tuple[str, str, np.ndarray, float, np.ndarray | None, float, float, float]
        ] = []
        for det in detections:
            if not isinstance(det, dict) or "category" not in det or "bbox_xyxy" not in det:
                continue
            cat = str(det["category"])
            lbl = str(det.get("label", cat))
            bbox = _sanitize_bbox_xyxy(det["bbox_xyxy"])
            if bbox is None:
                continue
            raw_conf = det.get("confidence", 0.8)
            try:
                conf = float(raw_conf)
            except (TypeError, ValueError):
                conf = 0.0
            if not math.isfinite(conf):
                conf = 0.0
            poly = _sanitize_polygon(det.get("mask_polygon"))
            cx = 0.5 * float(bbox[0] + bbox[2])
            cy = 0.5 * float(bbox[1] + bbox[3])
            scale = max(float(bbox[2] - bbox[0]), float(bbox[3] - bbox[1]), 1.0)
            parsed_dets.append((cat, lbl, bbox, conf, poly, cx, cy, scale))

        # Global best-score 1-to-1 pair assignment with velocity-predicted matching for
        # moving/newly-seen vehicles and two-wheelers so fast targets never lose tracks or
        # leave stale static ghosts, while adjacent parked cars never steal each other.
        candidate_pairs: list[tuple[float, int, int]] = []
        for d_idx, (cat, _lbl, bbox, _conf, _poly, cx, cy, scale) in enumerate(parsed_dets):
            is_veh = cat in ("vehicle", "two_wheeler")
            max_dt = self.hazard_memory_seconds if cat == "hazard" else non_hazard_match_dt
            for oid, tr in self.obstacles.items():
                if tr.category != cat:
                    continue
                dt = t_now - tr.last_seen_mono
                if dt < 0.0 or dt > max_dt:
                    continue
                iou = _bbox_iou(bbox, tr.bbox_xyxy)
                tcx, tcy = tr.center
                denom = max(scale, tr.scale_px, 1.0)
                cdist_raw = float(np.hypot(cx - tcx, cy - tcy)) / denom
                if is_veh and (tr.seen_count <= 2 or tr.is_moving or tr.moving_streak >= 1):
                    if tr.seen_count >= 2:
                        pred_x = tcx + tr.vx_px_s * dt
                        pred_y = tcy + tr.vy_px_s * dt
                        cdist_pred = float(np.hypot(cx - pred_x, cy - pred_y)) / denom
                        eff_cdist = min(cdist_raw, cdist_pred)
                    else:
                        eff_cdist = cdist_raw
                    scale_ratio = min(scale, tr.scale_px) / denom
                    gate_cdist = (
                        min(1.15, max(0.55, 0.45 + 2.5 * dt))
                        if dt <= 0.45
                        else 0.60
                    )
                    wide_ok = eff_cdist <= gate_cdist and (
                        cdist_raw <= 0.55 or scale_ratio >= 0.45
                    )
                    if iou >= 0.15 or wide_ok:
                        score = 1.5 * iou + max(0.0, 1.20 - eff_cdist)
                        candidate_pairs.append((score, d_idx, oid))
                else:
                    if iou >= 0.15 or cdist_raw <= 0.55:
                        score = 1.5 * iou + max(0.0, 0.55 - cdist_raw)
                        candidate_pairs.append((score, d_idx, oid))

        candidate_pairs.sort(key=lambda item: item[0], reverse=True)
        matched_det_indices: set[int] = set()
        matched_ids: set[int] = set()
        det_to_oid: dict[int, int] = {}
        for _score, d_idx, oid in candidate_pairs:
            if d_idx in matched_det_indices or oid in matched_ids:
                continue
            matched_det_indices.add(d_idx)
            matched_ids.add(oid)
            det_to_oid[d_idx] = oid

        for d_idx, (cat, lbl, bbox, conf, poly, cx, cy, scale) in enumerate(parsed_dets):
            best_id = det_to_oid.get(d_idx)
            if best_id is not None:
                tr = self.obstacles[best_id]
                dt = max(t_now - tr.last_seen_mono, 1e-3)
                tcx, tcy = tr.center
                if not tr._center_history:
                    tr._center_history.append((tr.last_seen_mono, tcx, tcy))
                vx = (cx - tcx) / dt
                vy = (cy - tcy) / dt
                tr.vx_px_s = 0.6 * vx + 0.4 * tr.vx_px_s
                tr.vy_px_s = 0.6 * vy + 0.4 * tr.vy_px_s
                tr.speed_px_s = float(np.hypot(tr.vx_px_s, tr.vy_px_s))
                tr.bbox_xyxy = bbox
                tr.confidence = conf
                tr.mask_polygon = poly
                tr.last_seen_mono = t_now
                tr.seen_count += 1
                tr._center_history.append((t_now, cx, cy))
                if cat in ("vehicle", "two_wheeler"):
                    scale_denom = max(tr.scale_px, 20.0)
                    norm_speed = tr.speed_px_s / scale_denom
                    inst_norm_speed = float(np.hypot(vx, vy)) / scale_denom
                    sustained_motion = (norm_speed >= 0.22) and (inst_norm_speed >= 0.15)
                    if len(tr._center_history) >= 3:
                        t0, x0, y0 = tr._center_history[0]
                        net_dt = t_now - t0
                        if net_dt > 1e-3:
                            net_norm_speed = (
                                float(np.hypot(cx - x0, cy - y0)) / net_dt
                            ) / scale_denom
                            # Block 1-frame mask-merge + snap-back oscillations around a parked car
                            sustained_motion = sustained_motion and (net_norm_speed >= 0.18)
                            if net_norm_speed < 0.15:
                                tr.vx_px_s *= 0.25
                                tr.vy_px_s *= 0.25
                                tr.speed_px_s = float(np.hypot(tr.vx_px_s, tr.vy_px_s))
                    if sustained_motion:
                        tr.moving_streak += 1
                    else:
                        tr.moving_streak = max(0, tr.moving_streak - 1)
                    tr.is_moving = tr.moving_streak >= 2
                else:
                    tr.is_moving = False
            else:
                oid = self._next_obs_id
                self._next_obs_id += 1
                matched_ids.add(oid)
                new_tr = TrackedObstacle(
                    obs_id=oid,
                    category=cat,
                    label=lbl,
                    bbox_xyxy=bbox,
                    confidence=conf,
                    last_seen_mono=t_now,
                    mask_polygon=poly,
                    is_moving=False,
                )
                new_tr._center_history.append((t_now, cx, cy))
                self.obstacles[oid] = new_tr

        self._prune_expired(t_now)
        moving_now = [
            TrackedObstacle(
                obs_id=tr.obs_id,
                category=tr.category,
                label=tr.label,
                bbox_xyxy=tr.bbox_xyxy.copy(),
                confidence=tr.confidence,
                last_seen_mono=tr.last_seen_mono,
                mask_polygon=tr.mask_polygon.copy() if tr.mask_polygon is not None else None,
                vx_px_s=tr.vx_px_s,
                vy_px_s=tr.vy_px_s,
                speed_px_s=tr.speed_px_s,
                is_moving=True,
                moving_streak=tr.moving_streak,
                seen_count=tr.seen_count,
            )
            for tr in self.obstacles.values()
            if tr.category == "vehicle" and tr.is_moving
        ]
        if moving_now:
            self._moving_vehicle_history.append((t_now, moving_now))
        return list(self.obstacles.values())

    def _prune_expired(self, now_mono: float) -> None:
        if not math.isfinite(float(now_mono)):
            return
        eff_obs_mem = self._effective_obstacle_memory()
        expired = [
            oid
            for oid, tr in self.obstacles.items()
            if (now_mono - tr.last_seen_mono) < 0.0
            or (now_mono - tr.last_seen_mono)
            > (self.hazard_memory_seconds if tr.category == "hazard" else eff_obs_mem)
        ]
        for oid in expired:
            del self.obstacles[oid]
        while self._moving_vehicle_history and (
            (now_mono - self._moving_vehicle_history[0][0]) > 3.0
            or (now_mono - self._moving_vehicle_history[0][0]) < 0.0
        ):
            self._moving_vehicle_history.popleft()

    def is_occluded_by_moving_vehicle(
        self, person_bbox: np.ndarray, vanish_mono: float, now_mono: float
    ) -> bool:
        """
        True ONLY when a MOVING car/bus/truck overlapped the person's vanish spot
        around the moment they vanished (`vanish_mono - 0.65s .. now_mono`).
        Parked cars and static tables NEVER trigger this guard!
        """
        pbb = _sanitize_bbox_xyxy(person_bbox)
        if pbb is None or not (math.isfinite(float(vanish_mono)) and math.isfinite(float(now_mono))):
            return False
        candidates: list[TrackedObstacle] = [
            tr
            for tr in self.obstacles.values()
            if tr.category == "vehicle"
            and tr.is_moving
            and (vanish_mono - 0.65) <= tr.last_seen_mono <= (now_mono + 0.1)
        ]
        for ts, hist_obs in self._moving_vehicle_history:
            if (vanish_mono - 0.65) <= ts <= (now_mono + 0.1):
                candidates.extend(hist_obs)

        for veh in candidates:
            if veh.overlap_fraction_with_bbox(pbb) >= 0.22:
                return True
        return False

    def is_boarding_parked_vehicle(
        self,
        person_bbox: np.ndarray,
        last_head_y: float | None,
        dy_down_norm: float,
        dx_abs_norm: float,
        approach_speed_norm: float = 0.0,
    ) -> bool:
        """
        True ONLY when a person moves slowly & horizontally into the UPPER CABIN DOOR region
        (`top 60%`) of a STATIC parked car with low downward plunge velocity.
        High-speed approaches (`approach_speed_norm >= 1.35` body-heights/s) and falls
        plunging into the LOWER `bottom 40%` underbody/ground are NEVER suppressed!
        """
        pbb = _sanitize_bbox_xyxy(person_bbox)
        if pbb is None:
            return False
        if not (math.isfinite(float(dy_down_norm)) and math.isfinite(float(dx_abs_norm))):
            return False
        if np.isfinite(approach_speed_norm) and float(approach_speed_norm) >= 1.35:
            return False
        if dy_down_norm >= 0.35 or dx_abs_norm < 0.80 * max(dy_down_norm, 0.01):
            return False

        px = 0.5 * float(pbb[0] + pbb[2])
        if last_head_y is not None and math.isfinite(float(last_head_y)):
            py_head = float(last_head_y)
        else:
            py_head = float(pbb[1])

        for obs in self.obstacles.values():
            if obs.category != "vehicle" or obs.is_moving:
                continue
            vx1, vy1, vx2, vy2 = [float(v) for v in obs.bbox_xyxy]
            vh = max(vy2 - vy1, 1.0)
            cabin_bottom_y = vy1 + 0.60 * vh
            if py_head <= cabin_bottom_y and (
                obs.contains_point(px, py_head, pad_px=0.12 * vh)
                or obs.overlap_fraction_with_bbox(pbb) >= 0.28
            ):
                return True
        return False

    def find_static_occluder(
        self,
        person_bbox: np.ndarray,
        velocity_xy: tuple[float, float] | None = None,
        categories: tuple[str, ...] = ("vehicle", "static_furniture"),
    ) -> TrackedObstacle | None:
        """
        Find an overlapping, adjacent, or forward-projected STATIC obstacle (e.g. parked
        vehicle or table/desk) matching `categories`.
        """
        pbb = _sanitize_bbox_xyxy(person_bbox)
        if pbb is None:
            return None
        allowed_cats = {str(c).strip().lower() for c in categories}
        if not allowed_cats:
            return None

        pcx = 0.5 * float(pbb[0] + pbb[2])
        pcy = 0.5 * float(pbb[1] + pbb[3])
        p_scale = max(float(pbb[2] - pbb[0]), float(pbb[3] - pbb[1]), 1.0)

        static_candidates = [
            obs
            for obs in self.obstacles.values()
            if not obs.is_moving and obs.category.lower() in allowed_cats
        ]
        if not static_candidates:
            return None

        best_direct: TrackedObstacle | None = None
        best_direct_score = -1.0
        for obs in static_candidates:
            overlap = obs.overlap_fraction_with_bbox(pbb)
            if overlap >= 0.12 or obs.contains_point(pcx, pcy, pad_px=0.35 * p_scale):
                if overlap > best_direct_score:
                    best_direct_score = overlap
                    best_direct = obs
        if best_direct is not None:
            return best_direct

        if velocity_xy is not None:
            vx, vy = float(velocity_xy[0]), float(velocity_xy[1])
            if np.isfinite(vx) and np.isfinite(vy):
                for dt in (0.12, 0.25):
                    proj_x = pcx + vx * dt
                    proj_y = pcy + vy * dt
                    for obs in static_candidates:
                        if obs.contains_point(proj_x, proj_y, pad_px=0.25 * p_scale):
                            return obs
        return None

    def is_active_two_wheeler_rider(
        self,
        person_bbox: np.ndarray,
        torso_angle_rad: float,
        is_horizontal: bool,
        height_ratio: float = 1.0,
    ) -> bool:
        """
        Hanoi traffic guard: suppress false positives on people normally riding a moving
        motorcycle/scooter/bicycle, while immediately releasing as soon as the rider
        collapses horizontally (`is_horizontal`), leans past `0.72 rad` (~41 deg), drops
        vertical height (`height_ratio <= 0.72`), or the two-wheeler stops (`not is_moving`).
        """
        pbb = _sanitize_bbox_xyxy(person_bbox)
        if pbb is None:
            return False
        try:
            ta = float(torso_angle_rad)
        except (TypeError, ValueError):
            return False
        if is_horizontal or not math.isfinite(ta) or ta >= 0.72:
            return False
        try:
            hr = float(height_ratio)
        except (TypeError, ValueError):
            hr = 1.0
        if math.isfinite(hr) and hr <= 0.72:
            return False
        for obs in self.obstacles.values():
            if obs.category != "two_wheeler":
                continue
            if not obs.is_moving:
                continue
            if obs.overlap_fraction_with_bbox(pbb) >= 0.18 or _bbox_iou(
                pbb, obs.bbox_xyxy
            ) >= 0.15:
                return True
        return False

    def is_in_dynamic_hazard(self, pt_xy: tuple[float, float]) -> str | None:
        """Check if point falls inside a debounced (`seen_count >= 2`) YOLOE open-manhole/pit mask."""
        px, py = float(pt_xy[0]), float(pt_xy[1])
        if not (math.isfinite(px) and math.isfinite(py)):
            return None
        for obs in self.obstacles.values():
            if obs.category == "hazard" and obs.seen_count >= 2:
                if obs.contains_point(px, py, pad_px=0.20 * obs.scale_px):
                    return obs.label
        return None


# ==============================================================================
# 3. Outdoor Clutter Filter (Trees · Animals · Distant Noise · Ignore ROI)
# ==============================================================================

def filter_outdoor_clutter_detections(
    track_ids: np.ndarray,
    bboxes_xyxy: np.ndarray,
    keypoints_batch: np.ndarray,
    frame_shape: tuple[int, int] | None,
    min_person_height_px: float = 24.0,
    min_kpt_conf: float = 0.20,
    roi_manager: ROIZoneManager | None = None,
    scene_guard: HeavySceneGuard | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Remove outdoor false-person hallucinations (tiny distant noise, ignore ROI zones,
    animals misdetected as person, and anatomically degenerate tree/sign phantoms).
    """
    n_det = min(len(track_ids), len(bboxes_xyxy), len(keypoints_batch))
    if n_det == 0:
        return track_ids[:0], bboxes_xyxy[:0], keypoints_batch[:0]

    track_ids = track_ids[:n_det]
    bboxes_xyxy = bboxes_xyxy[:n_det]
    keypoints_batch = keypoints_batch[:n_det]
    keep = np.ones(n_det, dtype=bool)
    for i in range(n_det):
        bb = bboxes_xyxy[i]
        if len(bb) < 4 or not np.all(np.isfinite(bb[:4])):
            keep[i] = False
            continue
        w = max(float(bb[2] - bb[0]), 0.0)
        h = max(float(bb[3] - bb[1]), 0.0)
        if max(w, h) < float(min_person_height_px):
            keep[i] = False
            continue
        if roi_manager is not None and roi_manager.is_in_ignore_zone(bb, frame_shape):
            keep[i] = False
            continue
        # Reject detections overlapping strongly with a detected animal (dog/cat) when kpt quality is weak
        kpts = keypoints_batch[i]
        k_valid = (
            np.isfinite(kpts[:, 0])
            & np.isfinite(kpts[:, 1])
            & np.isfinite(kpts[:, 2])
            & (kpts[:, 2] >= min_kpt_conf)
            & (kpts[:, 0] > 0)
            & (kpts[:, 1] > 0)
        )
        if scene_guard is not None:
            valid_c = kpts[k_valid, 2]
            mean_c = float(valid_c.mean()) if len(valid_c) > 0 else 0.0
            for obs in scene_guard.obstacles.values():
                if obs.category == "animal" and _bbox_iou(bb, obs.bbox_xyxy) >= 0.45 and mean_c < 0.65:
                    keep[i] = False
                    break
            if not keep[i]:
                continue
        # Degenerate skeleton phantom check (all valid joints collapsed to <4px span)
        if int(k_valid.sum()) >= 2:
            span = max(
                float(kpts[k_valid, 0].max() - kpts[k_valid, 0].min()),
                float(kpts[k_valid, 1].max() - kpts[k_valid, 1].min()),
            )
            if span < 4.0:
                keep[i] = False

    if np.all(keep):
        return track_ids, bboxes_xyxy, keypoints_batch
    return track_ids[keep], bboxes_xyxy[keep], keypoints_batch[keep]


# ==============================================================================
# 4. Pre-Event Frame Ring Buffer & Side-by-Side Rescue Snapshot Composer
# ==============================================================================

class PreEventFrameBuffer:
    """
    Lightweight ring buffer storing recent frames at `sample_hz` (default 5 Hz for 3.5s)
    so PIT_FALL & OCCLUDED_FALL Telegram alerts include a clear BEFORE/ONSET snapshot
    paired side-by-side with the marked disappearance location!
    """

    def __init__(self, max_seconds: float = 3.5, sample_hz: float = 5.0) -> None:
        raw_max_s = float(max_seconds)
        raw_hz = float(sample_hz)
        self.max_seconds = max(0.5, raw_max_s) if math.isfinite(raw_max_s) else 3.5
        eff_hz = max(1.0, raw_hz) if math.isfinite(raw_hz) else 5.0
        self.min_dt = 1.0 / eff_hz
        self._buf: deque[tuple[float, np.ndarray]] = deque(
            maxlen=max(4, int(round(self.max_seconds * eff_hz)) + 4)
        )
        self._last_saved_mono: float = -1e9

    def record(self, frame: np.ndarray, now_mono: float) -> None:
        if frame is None or frame.size == 0 or not math.isfinite(float(now_mono)):
            return
        t_mono = float(now_mono)
        if self._buf and t_mono < self._last_saved_mono:
            # Clock rollback (e.g., stream restart/seek): reset buffer so recording never freezes
            self._buf.clear()
            self._last_saved_mono = -1e9
        if (t_mono - self._last_saved_mono) >= self.min_dt or not self._buf:
            self._buf.append((t_mono, frame.copy()))
            self._last_saved_mono = t_mono
        while len(self._buf) > 2 and (t_mono - self._buf[0][0]) > self.max_seconds:
            self._buf.popleft()

    def get_frame_near(self, target_mono: float) -> np.ndarray | None:
        if not self._buf:
            return None
        t_target = float(target_mono)
        if not math.isfinite(t_target):
            return self._buf[-1][1].copy()
        best_frame = min(self._buf, key=lambda item: abs(item[0] - t_target))[1]
        return best_frame.copy()

    @staticmethod
    def _ensure_bgr_uint8(img: np.ndarray) -> np.ndarray:
        arr = np.asarray(img)
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3].copy()
        elif arr.ndim == 3 and arr.shape[2] == 1:
            arr = cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2BGR)
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return arr

    @staticmethod
    def _fit_header_text(
        text: str, max_px: int, font: int, font_scale: float, thickness: int
    ) -> str:
        if max_px <= 0 or not text:
            return ""
        (tw, _), _ = cv2.getTextSize(text, font, font_scale, thickness)
        if tw <= max_px:
            return text
        ellipsis = "..."
        (ew, _), _ = cv2.getTextSize(ellipsis, font, font_scale, thickness)
        if ew >= max_px:
            return ""
        lo, hi = 0, len(text)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            (w_t, _), _ = cv2.getTextSize(text[:mid] + ellipsis, font, font_scale, thickness)
            if w_t <= max_px:
                lo = mid
            else:
                hi = mid - 1
        return text[:lo] + ellipsis

    def compose_rescue_snapshot(
        self,
        current_frame: np.ndarray,
        vanish_pt_xy: tuple[float, float] | None,
        pre_fall_mono: float | None,
        pre_fall_bbox: np.ndarray | None,
        person_id: int,
        event_title: str = "SUDDEN DROP / PIT FALL",
    ) -> np.ndarray:
        """
        Build a side-by-side rescue composite image:
          LEFT:  Pre-event frame right before/during plunge (with red bbox & downward arrow)
          RIGHT: Current frame with pulsing red crosshair marking the exact vanish location
        """
        if current_frame is None or current_frame.size == 0 or current_frame.ndim < 2:
            return np.zeros((36, 4, 3), dtype=np.uint8)
        right = self._ensure_bgr_uint8(current_frame.copy())
        h, w = right.shape[:2]
        if h == 0 or w == 0:
            return np.zeros((36, 4, 3), dtype=np.uint8)

        scale = (
            1.0
            if (w <= 1280 and h <= 720)
            else float(np.clip(min(w / 1280.0, h / 720.0), 1.0, 2.5))
        )

        left = (
            self.get_frame_near(pre_fall_mono)
            if pre_fall_mono is not None
            else (self._buf[0][1].copy() if self._buf else right.copy())
        )
        if left is None or left.size == 0 or left.ndim < 2:
            left = right.copy()
        else:
            left = self._ensure_bgr_uint8(left)
        if left.shape[:2] != (h, w):
            left = cv2.resize(left, (w, h))

        # Annotate LEFT panel (before disappearance): bbox + side plunge arrow keeping skeleton unobstructed
        bb_clean = _sanitize_bbox_xyxy(pre_fall_bbox)
        if bb_clean is not None:
            x1, y1, x2, y2 = [int(round(float(v))) for v in bb_clean]
            x1, x2 = max(0, min(w - 1, x1)), max(0, min(w - 1, x2))
            y1, y2 = max(0, min(h - 1, y1)), max(0, min(h - 1, y2))
            box_thick = max(2, int(round(3 * scale)))
            cv2.rectangle(left, (x1, y1), (x2, y2), (0, 140, 255), box_thick, cv2.LINE_AA)
            arrow_off = int(round(16 * scale))
            arrow_pad = int(round(24 * scale))
            arrow_x = (x2 + arrow_off) if (x2 + arrow_pad < w) else max(4, x1 - arrow_off)
            arrow_x = max(0, min(w - 1, arrow_x))
            cv2.arrowedLine(
                left,
                (arrow_x, max(4, min(h - 1, y1 + int(round(8 * scale))))),
                (arrow_x, max(4, min(h - 6, y2 + int(round(18 * scale))))),
                (0, 60, 255),
                box_thick,
                tipLength=0.28,
            )

        # Annotate RIGHT panel (exact vanish location crosshair)
        if (
            vanish_pt_xy is not None
            and len(vanish_pt_xy) >= 2
            and math.isfinite(float(vanish_pt_xy[0]))
            and math.isfinite(float(vanish_pt_xy[1]))
        ):
            vx = max(0, min(w - 1, int(round(float(vanish_pt_xy[0])))))
            vy = max(0, min(h - 1, int(round(float(vanish_pt_xy[1])))))
            outer_r = min(max(6, int(round(26 * scale))), max(6, min(w, h) // 4))
            inner_r = max(2, int(round(8 * scale * (outer_r / max(26.0 * scale, 1.0)))))
            cross_len = min(max(8, int(round(36 * scale))), max(8, min(w, h) // 3))
            c_thick = max(2, int(round(3 * scale)))
            l_thick = max(1, int(round(2 * scale)))
            cv2.circle(right, (vx, vy), outer_r, (25, 25, 245), c_thick, cv2.LINE_AA)
            cv2.circle(right, (vx, vy), inner_r, (25, 25, 245), -1, cv2.LINE_AA)
            cv2.line(right, (max(0, vx - cross_len), vy), (min(w - 1, vx + cross_len), vy), (255, 255, 255), l_thick)
            cv2.line(right, (vx, max(0, vy - cross_len)), (vx, min(h - 1, vy + cross_len)), (255, 255, 255), l_thick)

        # Prepend dedicated header strips ABOVE both panels (exact 36px / 4px on <= 1280x720)
        header_h = int(round(36 * scale))
        divider_w = int(round(4 * scale))
        left_hdr = np.full((header_h, w, 3), (0, 110, 210), dtype=np.uint8)
        right_hdr = np.full((header_h, w, 3), (20, 20, 210), dtype=np.uint8)
        hdr_pad_x = max(4, int(round(12 * scale)))
        hdr_font = cv2.FONT_HERSHEY_SIMPLEX
        hdr_scale = (0.44 if w < 320 else 0.62) * scale
        hdr_thick = max(1, int(round((1 if w < 320 else 2) * scale)))
        hdr_y = int(round(24 * scale))
        max_hdr_px = max(0, w - 2 * hdr_pad_x)
        left_txt = self._fit_header_text(
            f"BEFORE / ONSET (ID #{person_id})", max_hdr_px, hdr_font, hdr_scale, hdr_thick
        )
        right_txt = self._fit_header_text(
            f"NOW: {event_title} (LOCATION MARKED)", max_hdr_px, hdr_font, hdr_scale, hdr_thick
        )
        if left_txt:
            cv2.putText(
                left_hdr,
                left_txt,
                (hdr_pad_x, hdr_y),
                hdr_font,
                hdr_scale,
                (255, 255, 255),
                hdr_thick,
                cv2.LINE_AA,
            )
        if right_txt:
            cv2.putText(
                right_hdr,
                right_txt,
                (hdr_pad_x, hdr_y),
                hdr_font,
                hdr_scale,
                (255, 255, 255),
                hdr_thick,
                cv2.LINE_AA,
            )
        left_full = np.vstack([left_hdr, left])
        right_full = np.vstack([right_hdr, right])
        divider = np.full((h + header_h, divider_w, 3), 255, dtype=np.uint8)
        return np.hstack([left_full, divider, right_full])
