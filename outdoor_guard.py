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
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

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
        x1, y1, x2, y2 = [float(v) for v in self.bbox_xyxy]
        if not (x1 - pad_px <= px <= x2 + pad_px and y1 - pad_px <= py <= y2 + pad_px):
            return False
        if self.mask_polygon is not None and len(self.mask_polygon) >= 3:
            poly = np.asarray(self.mask_polygon, dtype=np.float32).reshape(-1, 1, 2)
            dist = cv2.pointPolygonTest(poly, (float(px), float(py)), True)
            return dist >= -float(pad_px)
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
        tx1, ty1, tx2, ty2 = [float(v) for v in target_bbox[:4]]
        tw = max(tx2 - tx1, 1.0)
        th = max(ty2 - ty1, 1.0)
        ox1, oy1, ox2, oy2 = [float(v) for v in self.bbox_xyxy[:4]]
        ix1, iy1 = max(tx1, ox1), max(ty1, oy1)
        ix2, iy2 = min(tx2, ox2), min(ty2, oy2)
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0

        if self.mask_polygon is not None and len(self.mask_polygon) >= 3:
            poly = np.asarray(self.mask_polygon, dtype=np.float32).reshape(-1, 1, 2)
            xs = np.linspace(tx1 + 0.1 * tw, tx2 - 0.1 * tw, grid_n)
            ys = np.linspace(ty1 + 0.1 * th, ty2 - 0.1 * th, grid_n)
            hits = 0
            total = grid_n * grid_n
            for gy in ys:
                for gx in xs:
                    if cv2.pointPolygonTest(poly, (float(gx), float(gy)), False) >= 0.0:
                        hits += 1
            return float(hits) / float(total)

        inter = (ix2 - ix1) * (iy2 - iy1)
        return float(inter / max(tw * th, 1.0))


def _bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1, iy1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    ix2, iy2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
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
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ROIZoneManager":
        def _parse(key: str) -> list[ROIPolygon]:
            out: list[ROIPolygon] = []
            for idx, entry in enumerate(data.get(key, []) or []):
                pts = np.asarray(entry.get("polygon", []), dtype=np.float32)
                if pts.ndim == 2 and pts.shape[0] >= 3 and pts.shape[1] == 2:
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
        for z in zones:
            poly_px = np.column_stack([z.points_norm[:, 0] * w, z.points_norm[:, 1] * h]).astype(np.float32)
            if cv2.pointPolygonTest(poly_px.reshape(-1, 1, 2), (px, py), False) >= 0.0:
                return z.name
        return None

    def is_in_ignore_zone(self, bbox_xyxy: np.ndarray, frame_shape: tuple[int, int] | None) -> bool:
        cx = 0.5 * float(bbox_xyxy[0] + bbox_xyxy[2])
        cy = 0.5 * float(bbox_xyxy[1] + bbox_xyxy[3])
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
        self.detect_stride = max(1, int(detect_stride))
        self.prompts = tuple(prompts)
        self.obstacle_memory_seconds = float(obstacle_memory_seconds)
        self.hazard_memory_seconds = float(hazard_memory_seconds)

        self._model: Any = None
        self._model_kind: str = "none"
        self._frame_counter: int = 0
        self._next_obs_id: int = 1
        self.obstacles: dict[int, TrackedObstacle] = {}
        # Recent snapshot history of MOVING vehicle masks/boxes for occlusion checking around vanish time
        self._moving_vehicle_history: deque[tuple[float, list[TrackedObstacle]]] = deque(maxlen=60)

        if load_model:
            self._load_scene_model()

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
        for candidate in (self.weights, self.fallback_weights):
            if not candidate:
                continue
            try:
                self._model, self._model_kind = self._init_single_model(candidate)
                logger.info(
                    "Loaded HeavySceneGuard model: %s (kind=%s) on %s (stride=%d imgsz=%d)",
                    candidate,
                    self._model_kind,
                    self._resolved_device,
                    self.detect_stride,
                    self.imgsz,
                )
                return
            except Exception as exc:
                logger.warning("Could not load scene model %r (%s); trying fallback.", candidate, exc)
        logger.warning("HeavySceneGuard running without neural scene model (ROI & physics rules remain active).")

    def update_from_frame(self, frame: np.ndarray, now_mono: float) -> list[TrackedObstacle]:
        """Run scene segmentation/detection every `detect_stride` frames and update obstacle tracks."""
        self._frame_counter += 1
        if self._model is not None and ((self._frame_counter - 1) % self.detect_stride == 0):
            try:
                dev = getattr(self, "_resolved_device", "cpu")
                results = self._model.predict(
                    source=frame, imgsz=self.imgsz, conf=self.conf, device=dev, verbose=False
                )
                detections = self._unpack_ultralytics_result(results[0] if results else None)
                self.update_obstacles(detections, now_mono)
            except Exception as exc:
                logger.debug("HeavySceneGuard frame inference skipped: %s", exc)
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
            cls_id = int(clss[i])
            if self._model_kind in ("yolo", "rtdetr"):
                if cls_id not in _COCO_CLASS_MAP:
                    continue
                cat, lbl = _COCO_CLASS_MAP[cls_id]
            else:
                lbl = str(names.get(cls_id, self.prompts[cls_id] if cls_id < len(self.prompts) else "other"))
                cat = classify_prompt_category(lbl)
                if cat == "other":
                    continue
            poly = None
            if masks_xy is not None and i < len(masks_xy):
                pts = np.asarray(masks_xy[i], dtype=np.float32)
                if pts.ndim == 2 and pts.shape[0] >= 3 and pts.shape[1] == 2:
                    poly = pts
            out.append(
                {
                    "category": cat,
                    "label": lbl,
                    "bbox_xyxy": xyxy[i, :4],
                    "confidence": float(confs[i]),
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
        matched_ids: set[int] = set()
        for det in detections:
            cat = str(det["category"])
            lbl = str(det.get("label", cat))
            bbox = np.asarray(det["bbox_xyxy"], dtype=np.float32).reshape(4)
            conf = float(det.get("confidence", 0.8))
            poly = det.get("mask_polygon")
            if poly is not None:
                poly = np.asarray(poly, dtype=np.float32).reshape(-1, 2)

            cx = 0.5 * float(bbox[0] + bbox[2])
            cy = 0.5 * float(bbox[1] + bbox[3])
            scale = max(float(bbox[2] - bbox[0]), float(bbox[3] - bbox[1]), 1.0)

            best_id: int | None = None
            best_score = -1.0
            for oid, tr in self.obstacles.items():
                if oid in matched_ids or tr.category != cat:
                    continue
                dt = now_mono - tr.last_seen_mono
                if dt < 0.0 or dt > (self.hazard_memory_seconds if cat == "hazard" else 1.0):
                    continue
                iou = _bbox_iou(bbox, tr.bbox_xyxy)
                tcx, tcy = tr.center
                cdist = float(np.hypot(cx - tcx, cy - tcy)) / max(scale, tr.scale_px, 1.0)
                if iou >= 0.15 or cdist <= 0.55:
                    score = iou + max(0.0, 0.55 - cdist)
                    if score > best_score:
                        best_score = score
                        best_id = oid

            if best_id is not None:
                matched_ids.add(best_id)
                tr = self.obstacles[best_id]
                dt = max(now_mono - tr.last_seen_mono, 1e-3)
                tcx, tcy = tr.center
                vx = (cx - tcx) / dt
                vy = (cy - tcy) / dt
                tr.vx_px_s = 0.6 * vx + 0.4 * tr.vx_px_s
                tr.vy_px_s = 0.6 * vy + 0.4 * tr.vy_px_s
                tr.speed_px_s = float(np.hypot(tr.vx_px_s, tr.vy_px_s))
                tr.bbox_xyxy = bbox
                tr.confidence = conf
                tr.mask_polygon = poly
                tr.last_seen_mono = now_mono
                tr.seen_count += 1
                if cat in ("vehicle", "two_wheeler"):
                    norm_speed = tr.speed_px_s / max(tr.scale_px, 20.0)
                    if norm_speed >= 0.22:
                        tr.moving_streak += 1
                    else:
                        tr.moving_streak = max(0, tr.moving_streak - 1)
                    tr.is_moving = (tr.moving_streak >= 2) or (norm_speed >= 0.45)
                else:
                    tr.is_moving = False
            else:
                oid = self._next_obs_id
                self._next_obs_id += 1
                matched_ids.add(oid)
                self.obstacles[oid] = TrackedObstacle(
                    obs_id=oid,
                    category=cat,
                    label=lbl,
                    bbox_xyxy=bbox,
                    confidence=conf,
                    last_seen_mono=now_mono,
                    mask_polygon=poly,
                    is_moving=False,
                )

        self._prune_expired(now_mono)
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
            self._moving_vehicle_history.append((now_mono, moving_now))
        return list(self.obstacles.values())

    def _prune_expired(self, now_mono: float) -> None:
        expired = [
            oid
            for oid, tr in self.obstacles.items()
            if (now_mono - tr.last_seen_mono)
            > (self.hazard_memory_seconds if tr.category == "hazard" else self.obstacle_memory_seconds)
        ]
        for oid in expired:
            del self.obstacles[oid]
        while self._moving_vehicle_history and (now_mono - self._moving_vehicle_history[0][0]) > 3.0:
            self._moving_vehicle_history.popleft()

    def is_occluded_by_moving_vehicle(
        self, person_bbox: np.ndarray, vanish_mono: float, now_mono: float
    ) -> bool:
        """
        True ONLY when a MOVING car/bus/truck overlapped the person's vanish spot
        around the moment they vanished (`vanish_mono - 0.65s .. now_mono`).
        Parked cars and static tables NEVER trigger this guard!
        """
        candidates: list[TrackedObstacle] = [
            tr for tr in self.obstacles.values() if tr.category == "vehicle" and tr.is_moving
        ]
        for ts, hist_obs in self._moving_vehicle_history:
            if (vanish_mono - 0.65) <= ts <= (now_mono + 0.1):
                candidates.extend(hist_obs)

        for veh in candidates:
            if veh.overlap_fraction_with_bbox(person_bbox) >= 0.22:
                return True
        return False

    def is_boarding_parked_vehicle(
        self,
        person_bbox: np.ndarray,
        last_head_y: float | None,
        dy_down_norm: float,
        dx_abs_norm: float,
    ) -> bool:
        """
        True ONLY when a person moves horizontally into the UPPER CABIN DOOR region
        (`top 60%`) of a STATIC parked car with low downward plunge velocity.
        Falls plunging into the LOWER `bottom 40%` underbody/ground are NEVER suppressed!
        """
        if dy_down_norm >= 0.35 or dx_abs_norm < 0.80 * max(dy_down_norm, 0.01):
            return False

        px = 0.5 * float(person_bbox[0] + person_bbox[2])
        py_head = float(last_head_y) if last_head_y is not None else float(person_bbox[1])

        for obs in self.obstacles.values():
            if obs.category != "vehicle" or obs.is_moving:
                continue
            vx1, vy1, vx2, vy2 = [float(v) for v in obs.bbox_xyxy]
            vh = max(vy2 - vy1, 1.0)
            cabin_bottom_y = vy1 + 0.60 * vh
            if py_head <= cabin_bottom_y and (
                obs.contains_point(px, py_head, pad_px=0.12 * vh)
                or obs.overlap_fraction_with_bbox(person_bbox) >= 0.28
            ):
                return True
        return False

    def find_static_occluder(self, person_bbox: np.ndarray) -> TrackedObstacle | None:
        """Find an overlapping or adjacent STATIC parked car or table/desk for context tagging."""
        pcx = 0.5 * float(person_bbox[0] + person_bbox[2])
        pcy = 0.5 * float(person_bbox[1] + person_bbox[3])
        p_scale = max(float(person_bbox[2] - person_bbox[0]), float(person_bbox[3] - person_bbox[1]), 1.0)
        for obs in self.obstacles.values():
            if obs.is_moving:
                continue
            if obs.category not in ("vehicle", "static_furniture"):
                continue
            if obs.overlap_fraction_with_bbox(person_bbox) >= 0.12 or obs.contains_point(
                pcx, pcy, pad_px=0.25 * p_scale
            ):
                return obs
        return None

    def is_active_two_wheeler_rider(
        self,
        person_bbox: np.ndarray,
        torso_angle_rad: float,
        is_horizontal: bool,
    ) -> bool:
        """
        Hanoi traffic guard: suppress false positives on people normally riding a moving
        motorcycle/scooter/bicycle, while STILL detecting motorbike accidents where the
        rider collapses horizontally (`is_horizontal` or `torso_angle >= 0.95 rad`).
        """
        if is_horizontal or torso_angle_rad >= 0.95:
            return False
        for obs in self.obstacles.values():
            if obs.category != "two_wheeler":
                continue
            if not obs.is_moving:
                continue
            if obs.overlap_fraction_with_bbox(person_bbox) >= 0.18 or _bbox_iou(
                person_bbox, obs.bbox_xyxy
            ) >= 0.15:
                return True
        return False

    def is_in_dynamic_hazard(self, pt_xy: tuple[float, float]) -> str | None:
        """Check if point falls inside a debounced (`seen_count >= 2`) YOLOE open-manhole/pit mask."""
        px, py = float(pt_xy[0]), float(pt_xy[1])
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
    if len(track_ids) == 0:
        return track_ids, bboxes_xyxy, keypoints_batch

    keep = np.ones(len(track_ids), dtype=bool)
    for i in range(len(track_ids)):
        bb = bboxes_xyxy[i]
        w = max(float(bb[2] - bb[0]), 0.0)
        h = max(float(bb[3] - bb[1]), 0.0)
        if max(w, h) < float(min_person_height_px):
            keep[i] = False
            continue
        if roi_manager is not None and roi_manager.is_in_ignore_zone(bb, frame_shape):
            keep[i] = False
            continue
        # Reject detections overlapping strongly with a detected animal (dog/cat) when kpt quality is weak
        if scene_guard is not None:
            kpts = keypoints_batch[i]
            valid_c = kpts[(kpts[:, 2] >= min_kpt_conf) & (kpts[:, 0] > 0) & (kpts[:, 1] > 0), 2]
            mean_c = float(valid_c.mean()) if len(valid_c) > 0 else 0.0
            for obs in scene_guard.obstacles.values():
                if obs.category == "animal" and _bbox_iou(bb, obs.bbox_xyxy) >= 0.45 and mean_c < 0.65:
                    keep[i] = False
                    break
            if not keep[i]:
                continue
        # Degenerate skeleton phantom check (all valid joints collapsed to <3px span)
        kpts = keypoints_batch[i]
        v = (kpts[:, 2] >= min_kpt_conf) & (kpts[:, 0] > 0) & (kpts[:, 1] > 0)
        if int(v.sum()) >= 2:
            span = max(
                float(kpts[v, 0].max() - kpts[v, 0].min()),
                float(kpts[v, 1].max() - kpts[v, 1].min()),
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
        self.max_seconds = max(0.5, float(max_seconds))
        self.min_dt = 1.0 / max(float(sample_hz), 1.0)
        self._buf: deque[tuple[float, np.ndarray]] = deque(
            maxlen=max(4, int(round(self.max_seconds * sample_hz)) + 4)
        )
        self._last_saved_mono: float = -1e9

    def record(self, frame: np.ndarray, now_mono: float) -> None:
        if frame is None or frame.size == 0:
            return
        if (now_mono - self._last_saved_mono) >= self.min_dt or not self._buf:
            self._buf.append((float(now_mono), frame.copy()))
            self._last_saved_mono = float(now_mono)
        while len(self._buf) > 2 and (now_mono - self._buf[0][0]) > self.max_seconds:
            self._buf.popleft()

    def get_frame_near(self, target_mono: float) -> np.ndarray | None:
        if not self._buf:
            return None
        best_frame = min(self._buf, key=lambda item: abs(item[0] - float(target_mono)))[1]
        return best_frame.copy()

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
        right = current_frame.copy()
        h, w = right.shape[:2]

        left = (
            self.get_frame_near(pre_fall_mono)
            if pre_fall_mono is not None
            else (self._buf[0][1].copy() if self._buf else right.copy())
        )
        if left is None:
            left = right.copy()
        if left.shape[:2] != (h, w):
            left = cv2.resize(left, (w, h))

        # Annotate LEFT panel (before disappearance): bbox + side plunge arrow keeping skeleton unobstructed
        if pre_fall_bbox is not None and len(pre_fall_bbox) >= 4:
            x1, y1, x2, y2 = [int(round(float(v))) for v in pre_fall_bbox[:4]]
            x1, x2 = max(0, min(w - 1, x1)), max(0, min(w - 1, x2))
            y1, y2 = max(0, min(h - 1, y1)), max(0, min(h - 1, y2))
            cv2.rectangle(left, (x1, y1), (x2, y2), (0, 140, 255), 3, cv2.LINE_AA)
            arrow_x = (x2 + 16) if (x2 + 24 < w) else max(8, x1 - 16)
            cv2.arrowedLine(
                left,
                (arrow_x, max(4, y1 + 8)),
                (arrow_x, min(h - 6, y2 + 18)),
                (0, 60, 255),
                3,
                tipLength=0.28,
            )

        # Annotate RIGHT panel (exact vanish location crosshair)
        if vanish_pt_xy is not None:
            vx = max(0, min(w - 1, int(round(float(vanish_pt_xy[0])))))
            vy = max(0, min(h - 1, int(round(float(vanish_pt_xy[1])))))
            cv2.circle(right, (vx, vy), 26, (25, 25, 245), 3, cv2.LINE_AA)
            cv2.circle(right, (vx, vy), 8, (25, 25, 245), -1, cv2.LINE_AA)
            cv2.line(right, (max(0, vx - 36), vy), (min(w - 1, vx + 36), vy), (255, 255, 255), 2)
            cv2.line(right, (vx, max(0, vy - 36)), (vx, min(h - 1, vy + 36)), (255, 255, 255), 2)

        # Prepend dedicated 36px header strips ABOVE both panels so ZERO camera/HUD pixels are covered
        header_h = 36
        left_hdr = np.full((header_h, w, 3), (0, 110, 210), dtype=np.uint8)
        right_hdr = np.full((header_h, w, 3), (20, 20, 210), dtype=np.uint8)
        cv2.putText(
            left_hdr,
            f"BEFORE / ONSET (ID #{person_id})",
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            right_hdr,
            f"NOW: {event_title} (LOCATION MARKED)",
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        left_full = np.vstack([left_hdr, left])
        right_full = np.vstack([right_hdr, right])
        divider = np.full((h + header_h, 4, 3), 255, dtype=np.uint8)
        return np.hstack([left_full, divider, right_full])
