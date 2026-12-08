"""
Real-time OpenCV visualization overlay for bounding boxes, COCO-17 skeletons,
per-person fall probabilities, Anti-ADL status badges, and system telemetry HUD.
"""

from __future__ import annotations

from typing import Any, Sequence

import cv2
import numpy as np

from anti_adl import PersonRenderInfo, PersonStatus, VanishedAlertMarker

# Standard COCO-17 skeleton limb pairs (0-indexed)
COCO_SKELETON_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (0, 2), (1, 3), (2, 4),          # Head
    (5, 6),                                   # Shoulders
    (5, 7), (7, 9),                           # Left arm
    (6, 8), (8, 10),                          # Right arm
    (5, 11), (6, 12), (11, 12),               # Torso
    (11, 13), (13, 15),                       # Left leg
    (12, 14), (14, 16),                       # Right leg
)

# BGR color palette by PersonStatus
STATUS_COLORS: dict[PersonStatus, tuple[int, int, int]] = {
    PersonStatus.WARMUP: (70, 205, 70),            # Green (legacy alias -> TRACKING)
    PersonStatus.NORMAL: (70, 205, 70),            # Green
    PersonStatus.OCCLUDED: (130, 130, 130),        # Muted gray
    PersonStatus.ADL_SUPPRESSED: (230, 185, 40),   # Cyan-amber (filtered ADL)
    PersonStatus.VERIFYING: (0, 165, 255),         # Orange
    PersonStatus.FALL_CONFIRMED: (35, 35, 245),    # Bright red
    PersonStatus.PIT_FALL_CONFIRMED: (20, 20, 255),
    PersonStatus.OCCLUDED_FALL_CONFIRMED: (20, 45, 255),
}


def _importance_to_bgr(score: float) -> tuple[int, int, int]:
    """Map normalized importance score in [0, 1] to cool-cyan -> yellow -> hot-red BGR."""
    s = float(np.clip(score if np.isfinite(score) else 0.0, 0.0, 1.0))
    if s < 0.5:
        t = s * 2.0
        # Cyan (230, 220, 60) -> Yellow (40, 235, 250)
        b = int(round(230 * (1.0 - t) + 40 * t))
        g = int(round(220 * (1.0 - t) + 235 * t))
        r = int(round(60 * (1.0 - t) + 250 * t))
    else:
        t = (s - 0.5) * 2.0
        # Yellow (40, 235, 250) -> Bright Red (30, 35, 255)
        b = int(round(40 * (1.0 - t) + 30 * t))
        g = int(round(235 * (1.0 - t) + 35 * t))
        r = int(round(250 * (1.0 - t) + 255 * t))
    return (b, g, r)


def _compute_ui_scale(w_img: int, h_img: int) -> float:
    """
    Compute a responsive UI scale factor for overlays.
    Stays exactly 1.0 on <= 1280x720 frames (preserving legacy pixel-exact layouts)
    and scales smoothly up to 2.5x on Full-HD / 3.4K / 4K CCTV streams.
    """
    if w_img <= 1280 and h_img <= 720:
        return 1.0
    return float(np.clip(min(w_img / 1280.0, h_img / 720.0), 1.0, 2.5))


def draw_person_skeleton(
    canvas: np.ndarray,
    keypoints: np.ndarray,
    min_conf: float = 0.20,
    limb_color: tuple[int, int, int] = (255, 210, 60),
    joint_color: tuple[int, int, int] = (255, 255, 255),
    joint_importance: np.ndarray | None = None,
    ui_scale: float | None = None,
) -> None:
    """Draw 17-keypoint COCO skeleton, skipping noisy joints with conf < 0.20."""
    if keypoints is None or canvas.size == 0 or canvas.ndim < 2 or canvas.shape[0] == 0 or canvas.shape[1] == 0:
        return

    arr = np.asarray(keypoints, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[0] >= 17 and arr.shape[1] >= 3:
        kpts = arr[:17, :3]
    elif arr.size >= 17 * 3 and arr.size % 3 == 0:
        kpts = arr.reshape(-1, 3)[:17]
    else:
        return

    h_img, w_img = canvas.shape[:2]
    scale = (
        float(np.clip(float(ui_scale), 0.5, 4.0))
        if (ui_scale is not None and np.isfinite(ui_scale))
        else _compute_ui_scale(w_img, h_img)
    )
    limb_thick = max(2, int(round(2 * scale)))
    ring_thick = max(1, int(round(1.0 * scale)))
    ring_pad = max(1, int(round(1.0 * scale)))
    base_joint_r = max(3, int(round(3 * scale)))

    max_x = float(max(w_img * 4, 16384))
    max_y = float(max(h_img * 4, 16384))

    valid = (
        np.isfinite(kpts[:, 0])
        & np.isfinite(kpts[:, 1])
        & np.isfinite(kpts[:, 2])
        & (kpts[:, 2] >= min_conf)
        & (kpts[:, 0] > 0)
        & (kpts[:, 1] > 0)
        & (kpts[:, 0] <= max_x)
        & (kpts[:, 1] <= max_y)
    )

    for i, j in COCO_SKELETON_EDGES:
        if valid[i] and valid[j]:
            p1 = (int(round(float(kpts[i, 0]))), int(round(float(kpts[i, 1]))))
            p2 = (int(round(float(kpts[j, 0]))), int(round(float(kpts[j, 1]))))
            cv2.line(canvas, p1, p2, limb_color, limb_thick, cv2.LINE_AA)

    imp_arr = (
        np.asarray(joint_importance, dtype=np.float32).reshape(-1)
        if joint_importance is not None
        else None
    )
    use_imp = imp_arr is not None and len(imp_arr) >= 17

    for idx in range(17):
        if valid[idx]:
            pt = (int(round(float(kpts[idx, 0]))), int(round(float(kpts[idx, 1]))))
            if use_imp:
                s = float(np.clip(imp_arr[idx] if np.isfinite(imp_arr[idx]) else 0.0, 0.0, 1.0))
                radius = int(round((3 + 4 * s) * scale))
                j_col = _importance_to_bgr(s)
                cv2.circle(canvas, pt, radius, j_col, -1, cv2.LINE_AA)
                cv2.circle(canvas, pt, radius + ring_pad, (20, 20, 20), ring_thick, cv2.LINE_AA)
            else:
                cv2.circle(canvas, pt, base_joint_r, joint_color, -1, cv2.LINE_AA)
                cv2.circle(canvas, pt, base_joint_r + ring_pad, limb_color, ring_thick, cv2.LINE_AA)


def _draw_attention_sparkline(
    canvas: np.ndarray,
    attn_weights: np.ndarray,
    x1: int,
    y1: int,
    width: int,
    height: int = 16,
) -> None:
    """Draw a compact translucent 30-step temporal attention sparkline under a person's bbox."""
    h_img, w_img = canvas.shape[:2]
    att = np.asarray(attn_weights, dtype=np.float32).reshape(-1)
    if att.size == 0 or width < 20 or y1 + 4 >= h_img:
        return
    att = np.nan_to_num(att, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(att.max())
    if peak <= 1e-8:
        return

    rx1 = max(0, min(w_img - 1, x1))
    rx2 = max(rx1 + 1, min(w_img - 1, x1 + width))
    ry1 = max(0, min(h_img - 1, y1))
    ry2 = max(ry1 + 1, min(h_img - 1, y1 + height))
    if rx2 - rx1 < 8 or ry2 - ry1 < 4:
        return

    roi = canvas[ry1:ry2, rx1:rx2]
    if roi.size > 0:
        dark = np.zeros_like(roi)
        cv2.addWeighted(roi, 0.35, dark, 0.65, 0.0, dst=roi)
    cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), (90, 90, 90), 1)

    n = att.size
    inner_w = max(1, rx2 - rx1 - 2)
    inner_h = max(1, ry2 - ry1 - 2)
    peak_idx = int(np.argmax(att))
    for i in range(n):
        bx1 = rx1 + 1 + int(round(i * inner_w / n))
        bx2 = max(bx1, rx1 + 1 + int(round((i + 1) * inner_w / n)) - 1)
        norm_v = float(np.clip(att[i] / peak, 0.0, 1.0))
        bh = max(1, int(round(norm_v * inner_h)))
        by1 = max(ry1 + 1, ry2 - 1 - bh)
        bar_col = (35, 80, 255) if i == peak_idx else _importance_to_bgr(norm_v)
        cv2.rectangle(canvas, (bx1, by1), (min(rx2 - 1, bx2), ry2 - 1), bar_col, -1)


def _fit_text_to_width(
    text: str,
    max_px: int,
    font: int,
    font_scale: float,
    thickness: int,
) -> str:
    """Truncate text with '...' if needed so it fits cleanly inside `max_px`."""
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
        (w, _), _ = cv2.getTextSize(text[:mid] + ellipsis, font, font_scale, thickness)
        if w <= max_px:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo] + ellipsis


def _draw_roi_and_obstacles(
    canvas: np.ndarray,
    roi_manager: Any | None,
    scene_obstacles: Sequence[Any] | None,
    ui_scale: float = 1.0,
) -> None:
    """Draw optional ROI polygons and HeavySceneGuard obstacle masks onto canvas."""
    h_img, w_img = canvas.shape[:2]
    scale = float(np.clip(float(ui_scale), 0.5, 4.0)) if np.isfinite(ui_scale) else 1.0
    roi_thick = max(2, int(round(2 * scale)))
    roi_font_scale = 0.45 * scale
    roi_font_thick = max(1, int(round(1.0 * scale)))
    obs_haz_thick = max(2, int(round(2 * scale)))
    obs_norm_thick = max(1, int(round(1.0 * scale)))

    if roi_manager is not None:
        for zone_list, color in (
            (getattr(roi_manager, "hazard_zones", ()), (30, 80, 255)),
            (getattr(roi_manager, "safe_exit_zones", ()), (235, 175, 45)),
        ):
            for z in zone_list:
                raw_pts = getattr(z, "points_norm", None)
                if raw_pts is None:
                    continue
                pts_norm = np.asarray(raw_pts, dtype=np.float32)
                if (
                    pts_norm.ndim != 2
                    or pts_norm.shape[0] < 3
                    or pts_norm.shape[1] != 2
                    or not np.all(np.isfinite(pts_norm))
                ):
                    continue
                pts_f = np.column_stack(
                    [
                        np.clip(pts_norm[:, 0] * w_img, -w_img, 2 * w_img),
                        np.clip(pts_norm[:, 1] * h_img, -h_img, 2 * h_img),
                    ]
                )
                pts = np.rint(pts_f).astype(np.int32)
                cv2.polylines(canvas, [pts.reshape(-1, 1, 2)], True, color, roi_thick, cv2.LINE_AA)
                tx = max(2, min(w_img - 1, int(pts[0, 0])))
                ty = max(
                    min(h_img - 2, int(round(16 * scale))),
                    min(h_img - 2, int(pts[0, 1]) - int(round(6 * scale))),
                )
                z_label = _fit_text_to_width(
                    str(getattr(z, "name", "")),
                    max(0, w_img - tx - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    roi_font_scale,
                    roi_font_thick,
                )
                if z_label:
                    cv2.putText(
                        canvas,
                        z_label,
                        (tx, ty),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        roi_font_scale,
                        color,
                        roi_font_thick,
                        cv2.LINE_AA,
                    )

    if scene_obstacles:
        for obs in scene_obstacles:
            cat = getattr(obs, "category", "")
            is_mov = bool(getattr(obs, "is_moving", False))
            if cat == "hazard":
                col = (0, 110, 255)
            elif cat == "vehicle":
                col = (240, 180, 40) if is_mov else (150, 150, 150)
            elif cat == "two_wheeler":
                col = (200, 140, 60)
            else:
                col = (130, 130, 130)

            poly = getattr(obs, "mask_polygon", None)
            drawn_poly = False
            if poly is not None:
                poly_arr = np.asarray(poly, dtype=np.float32)
                if (
                    poly_arr.ndim == 2
                    and poly_arr.shape[0] >= 3
                    and poly_arr.shape[1] == 2
                    and np.all(np.isfinite(poly_arr))
                ):
                    poly_clamped = np.column_stack(
                        [
                            np.clip(poly_arr[:, 0], -w_img, 2 * w_img),
                            np.clip(poly_arr[:, 1], -h_img, 2 * h_img),
                        ]
                    )
                    pts = np.rint(poly_clamped).astype(np.int32).reshape(-1, 1, 2)
                    cv2.polylines(
                        canvas,
                        [pts],
                        True,
                        col,
                        obs_haz_thick if cat == "hazard" else obs_norm_thick,
                        cv2.LINE_AA,
                    )
                    drawn_poly = True
            if not drawn_poly:
                bb = getattr(obs, "bbox_xyxy", None)
                if bb is not None:
                    bb_arr = np.asarray(bb, dtype=np.float64).reshape(-1)
                    if bb_arr.size >= 4 and np.all(np.isfinite(bb_arr[:4])):
                        x1, y1, x2, y2 = [int(round(float(v))) for v in bb_arr[:4]]
                        x1 = max(0, min(w_img - 1, x1))
                        y1 = max(0, min(h_img - 1, y1))
                        x2 = max(0, min(w_img - 1, x2))
                        y2 = max(0, min(h_img - 1, y2))
                        cv2.rectangle(canvas, (x1, y1), (x2, y2), col, obs_norm_thick, cv2.LINE_AA)


def render_frame_overlay(
    frame: np.ndarray,
    persons: Sequence[PersonRenderInfo],
    fps: float,
    threshold: float,
    source_label: str,
    device_label: str,
    telegram_status: str,
    min_kpt_conf: float = 0.20,
    draw_skeleton: bool = True,
    show_explain_hud: bool = False,
    vanished_markers: Sequence[VanishedAlertMarker] | None = None,
    roi_manager: Any | None = None,
    scene_obstacles: Sequence[Any] | None = None,
) -> np.ndarray:
    """
    Render bounding boxes, skeletons, probability meters, status badges, and HUD
    onto a copy of `frame` and return the annotated image.
    """
    canvas = frame.copy()
    if canvas.size == 0 or canvas.ndim < 2:
        return canvas
    h_img, w_img = canvas.shape[:2]
    if h_img == 0 or w_img == 0:
        return canvas

    ui_scale = _compute_ui_scale(w_img, h_img)
    safe_thr = float(threshold) if np.isfinite(threshold) else 0.5
    safe_thr_clamped = float(np.clip(safe_thr, 0.0, 1.0))
    safe_fps = float(fps) if np.isfinite(fps) else 0.0
    any_fall_confirmed = False
    vanished_banner: str | None = None

    if roi_manager is not None or scene_obstacles:
        _draw_roi_and_obstacles(canvas, roi_manager, scene_obstacles, ui_scale=ui_scale)

    bar_h = int(round(5 * ui_scale))
    bar_gap = int(round(2 * ui_scale))
    bar_min_w = int(round(40 * ui_scale))
    thr_thick = max(1, int(round(1.0 * ui_scale)))
    spark_h = int(round(16 * ui_scale))
    spark_gap = int(round(3 * ui_scale))
    spark_min_w = int(round(60 * ui_scale))
    lbl_font_scale = 0.50 * ui_scale
    lbl_font_thick = max(1, int(round(1.0 * ui_scale)))
    lbl_pad_x = int(round(5 * ui_scale))
    lbl_pad_y = int(round(3 * ui_scale))

    for person in persons:
        color = STATUS_COLORS.get(person.status, (70, 205, 70))
        is_fall = person.status in (
            PersonStatus.FALL_CONFIRMED,
            PersonStatus.PIT_FALL_CONFIRMED,
            PersonStatus.OCCLUDED_FALL_CONFIRMED,
        )
        if is_fall:
            any_fall_confirmed = True
            if vanished_banner is None:
                if person.status == PersonStatus.PIT_FALL_CONFIRMED:
                    vanished_banner = "ALERT: PIT FALL"
                elif person.status == PersonStatus.OCCLUDED_FALL_CONFIRMED:
                    vanished_banner = "ALERT: OCCLUDED FALL"

        if draw_skeleton:
            limb_col = (40, 60, 255) if is_fall else (255, 210, 60)
            draw_person_skeleton(
                canvas,
                person.keypoints,
                min_conf=min_kpt_conf,
                limb_color=limb_col,
                joint_importance=person.joint_importance if show_explain_hud else None,
                ui_scale=ui_scale,
            )

        bbox_arr = np.asarray(person.bbox_xyxy, dtype=np.float64).reshape(-1)
        if bbox_arr.size < 4 or not np.all(np.isfinite(bbox_arr[:4])):
            continue

        x1, y1, x2, y2 = [int(round(float(v))) for v in bbox_arr[:4]]
        x1 = max(0, min(w_img - 1, x1))
        y1 = max(0, min(h_img - 1, y1))
        x2 = max(0, min(w_img - 1, x2))
        y2 = max(0, min(h_img - 1, y2))
        if x1 > x2:
            x1, x2 = x2, x1
        if y1 > y2:
            y1, y2 = y2, y1

        thickness = int(round((3 if is_fall else 2) * ui_scale))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)

        prob = float(person.probability) if np.isfinite(person.probability) else 0.0
        prob_clamped = float(np.clip(prob, 0.0, 1.0))

        # Probability bar at bottom of bounding box
        bar_w = max(x2 - x1, bar_min_w)
        bar_y1 = max(0, min(h_img - bar_h - 1, y2 + bar_gap))
        bar_y2 = max(bar_y1, min(h_img - 1, bar_y1 + bar_h))
        bar_x2 = min(w_img - 1, x1 + bar_w)
        cv2.rectangle(canvas, (x1, bar_y1), (bar_x2, bar_y2), (40, 40, 40), -1)
        fill_w = int(round((bar_x2 - x1) * prob_clamped))
        if fill_w > 0:
            cv2.rectangle(canvas, (x1, bar_y1), (x1 + fill_w, bar_y2), color, -1)
        thr_x = min(w_img - 1, x1 + int(round((bar_x2 - x1) * safe_thr_clamped)))
        cv2.line(
            canvas,
            (thr_x, max(0, bar_y1 - 1)),
            (thr_x, min(h_img - 1, bar_y2 + 1)),
            (255, 255, 255),
            thr_thick,
        )

        if show_explain_hud and person.attn_weights is not None:
            _draw_attention_sparkline(
                canvas,
                person.attn_weights,
                x1=x1,
                y1=bar_y2 + spark_gap,
                width=max(bar_x2 - x1, spark_min_w),
                height=spark_h,
            )

        # Status label pill above bounding box (truncated cleanly if wider than frame)
        label = f"ID #{person.person_id} | {person.status.value} | p={prob:.2f}"
        if person.detail_note:
            label += f" ({person.detail_note})"

        font = cv2.FONT_HERSHEY_SIMPLEX
        max_lbl_px = max(16, w_img - 2 * lbl_pad_x - 2)
        label = _fit_text_to_width(label, max_lbl_px, font, lbl_font_scale, lbl_font_thick)
        if label:
            (tw, th), baseline = cv2.getTextSize(label, font, lbl_font_scale, lbl_font_thick)
            lbl_y2 = max(th + baseline + 2 * lbl_pad_y, y1)
            lbl_y2 = min(h_img - 1, lbl_y2)
            lbl_y1 = max(0, lbl_y2 - th - baseline - 2 * lbl_pad_y)
            # Keep status pill inside right frame edge when person stands/lies near right border
            lbl_x1 = max(0, min(x1, max(0, w_img - tw - 2 * lbl_pad_x)))
            lbl_x2 = min(w_img - 1, lbl_x1 + tw + 2 * lbl_pad_x)

            cv2.rectangle(canvas, (lbl_x1, lbl_y1), (lbl_x2, lbl_y2), color, -1)
            text_col = (255, 255, 255) if is_fall or person.status == PersonStatus.OCCLUDED else (15, 15, 15)
            cv2.putText(
                canvas,
                label,
                (lbl_x1 + lbl_pad_x, max(th, lbl_y2 - baseline - lbl_pad_y)),
                font,
                lbl_font_scale,
                text_col,
                lbl_font_thick,
                cv2.LINE_AA,
            )

    # Render red target crosshairs for PIT_FALL / OCCLUDED_FALL vanished victims
    if vanished_markers:
        outer_r = min(int(round(24 * ui_scale)), max(6, min(w_img, h_img) // 4))
        outer_thick = max(2, int(round(3 * ui_scale)))
        inner_r = max(2, int(round(6 * ui_scale * (outer_r / max(24.0 * ui_scale, 1.0)))))
        cross_len = min(int(round(32 * ui_scale)), max(8, min(w_img, h_img) // 3))
        cross_thick = max(1, int(round(2 * ui_scale)))
        tag_scale = 0.50 * ui_scale
        tag_thick = max(1, int(round(1.0 * ui_scale)))
        tag_pad_x = int(round(5 * ui_scale))
        tag_pad_y = int(round(3 * ui_scale))
        pill_offset = min(int(round(44 * ui_scale)), max(outer_r + 6, min(w_img, h_img) // 3))
        pill_border = max(1, int(round(1.0 * ui_scale)))
        for mk in vanished_markers:
            any_fall_confirmed = True
            if mk.event_type == "PIT_FALL":
                vanished_banner = "ALERT: PIT FALL"
            elif mk.event_type == "OCCLUDED_FALL":
                vanished_banner = "ALERT: OCCLUDED FALL"
            else:
                vanished_banner = "ALERT: FALL CONFIRMED"
            if not (np.isfinite(mk.cx) and np.isfinite(mk.cy)):
                continue
            vx = max(0, min(w_img - 1, int(round(float(mk.cx)))))
            vy = max(0, min(h_img - 1, int(round(float(mk.cy)))))
            cv2.circle(canvas, (vx, vy), outer_r, (25, 25, 245), outer_thick, cv2.LINE_AA)
            cv2.circle(canvas, (vx, vy), inner_r, (25, 25, 245), -1, cv2.LINE_AA)
            cv2.line(
                canvas,
                (max(0, vx - cross_len), vy),
                (min(w_img - 1, vx + cross_len), vy),
                (255, 255, 255),
                cross_thick,
            )
            cv2.line(
                canvas,
                (vx, max(0, vy - cross_len)),
                (vx, min(h_img - 1, vy + cross_len)),
                (255, 255, 255),
                cross_thick,
            )
            tag = _fit_text_to_width(
                f"ID #{mk.person_id} | {mk.event_type}",
                max(8, w_img - 2 * tag_pad_x - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                tag_scale,
                tag_thick,
            )
            if not tag:
                continue
            (tw, th), bl = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, tag_scale, tag_thick)
            pill_w = tw + 2 * tag_pad_x
            pill_h = th + bl + 2 * tag_pad_y
            pill_x1 = max(0, min(max(0, w_img - pill_w - 2), vx - tw // 2 - tag_pad_x))
            pill_x2 = min(w_img - 1, pill_x1 + pill_w)
            if vy - pill_offset >= pill_h + 2:
                pill_y2 = vy - pill_offset
                pill_y1 = max(0, pill_y2 - pill_h)
            elif vy + pill_offset + pill_h < h_img - 2:
                pill_y1 = vy + pill_offset
                pill_y2 = min(h_img - 1, pill_y1 + pill_h)
            else:
                pill_y2 = min(h_img - 1, max(pill_h + 2, vy - pill_offset))
                pill_y1 = max(0, pill_y2 - pill_h)
            cv2.rectangle(canvas, (pill_x1, pill_y1), (pill_x2, pill_y2), (25, 25, 225), -1)
            cv2.rectangle(canvas, (pill_x1, pill_y1), (pill_x2, pill_y2), (255, 255, 255), pill_border)
            cv2.putText(
                canvas,
                tag,
                (pill_x1 + tag_pad_x, max(th, pill_y2 - bl - tag_pad_y)),
                cv2.FONT_HERSHEY_SIMPLEX,
                tag_scale,
                (255, 255, 255),
                tag_thick,
                cv2.LINE_AA,
            )

    # Top-right red alert banner if any person is in confirmed fall state (auto-fit right of HUD,
    # or stack cleanly below HUD on narrow frames < ~520px so they NEVER overlap!)
    hud_margin = int(round(8 * ui_scale))
    hud_h = int(round(74 * ui_scale))
    if ui_scale > 1.0:
        hud_w = min(
            int(round(560 * ui_scale)),
            max(int(round(240 * ui_scale)), w_img - int(round(520 * ui_scale))),
        )
    else:
        hud_w = min(410, max(240, w_img - 260))
    hud_w = min(hud_w, max(1, w_img - 2 * hud_margin))
    hud_x2 = min(w_img - 1, hud_margin + hud_w)
    hud_y2 = min(h_img - 1, hud_margin + hud_h)

    if any_fall_confirmed:
        banner_text = vanished_banner or "ALERT: FALL CONFIRMED"
        font = cv2.FONT_HERSHEY_DUPLEX
        b_scale = 0.72 * ui_scale
        b_thick = max(2, int(round(2 * ui_scale)))
        b_margin = int(round(10 * ui_scale))
        b_pad_x = int(round(8 * ui_scale))
        b_pad_y = int(round(7 * ui_scale))
        (bw, bh), _ = cv2.getTextSize(banner_text, font, b_scale, b_thick)
        right_space = w_img - (hud_x2 + hud_margin) - b_margin - 2 * b_pad_x
        if right_space >= int(round(120 * ui_scale)):
            avail_right = max(int(round(120 * ui_scale)), right_space)
            if bw > avail_right:
                b_scale = max(0.38 * ui_scale, b_scale * (avail_right / float(bw)) * 0.96)
                (bw, bh), _ = cv2.getTextSize(banner_text, font, b_scale, b_thick)
                if bw > avail_right:
                    b_scale = max(0.36 * ui_scale, b_scale * (avail_right / float(bw)) * 0.96)
                    (bw, bh), _ = cv2.getTextSize(banner_text, font, b_scale, b_thick)
                if bw > avail_right and b_thick > 1:
                    b_thick = max(1, b_thick - 1)
                    (bw, bh), _ = cv2.getTextSize(banner_text, font, b_scale, b_thick)
            bx1 = max(hud_x2 + hud_margin, w_img - bw - b_margin - 2 * b_pad_x)
            right_guard = int(round(12 * ui_scale))
            if bx1 + bw + right_guard >= w_img:
                bx1 = max(hud_x2 + hud_margin, w_img - bw - b_margin - right_guard)
            bx2 = max(bx1, w_img - b_margin)
            by1 = b_margin
            by2 = min(h_img - 1, by1 + 2 * b_pad_y + bh)
        else:
            # Narrow frame (e.g. 160x120 / 320x240): stack cleanly BELOW the HUD to prevent overlap
            b_thick = 1
            b_pad_x = max(3, int(round(5 * ui_scale)))
            b_pad_y = max(2, int(round(4 * ui_scale)))
            bx1 = min(hud_margin, max(0, w_img - 2))
            bx2 = max(bx1, w_img - hud_margin)
            max_b_w = max(8, (bx2 - bx1) - 2 * b_pad_x)
            b_scale = min(0.50 * ui_scale, max(0.32, b_scale * (max_b_w / float(max(bw, 1)))))
            (bw, bh), _ = cv2.getTextSize(banner_text, font, b_scale, b_thick)
            box_h = 2 * b_pad_y + bh
            by1 = min(max(0, h_img - box_h - 2), hud_y2 + max(3, hud_margin // 2))
            by2 = min(h_img - 1, by1 + box_h)

        fitted_banner = _fit_text_to_width(
            banner_text, max(0, (bx2 - bx1) - 2 * b_pad_x), font, b_scale, b_thick
        )
        if bx2 > bx1 and by2 > by1:
            cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (25, 25, 230), -1)
            cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (255, 255, 255), b_thick)
            if fitted_banner:
                cv2.putText(
                    canvas,
                    fitted_banner,
                    (bx1 + b_pad_x, min(by2 - 1, by1 + b_pad_y + bh)),
                    font,
                    b_scale,
                    (255, 255, 255),
                    b_thick,
                    cv2.LINE_AA,
                )

    # Translucent top-left telemetry HUD (clip text cleanly inside box width)
    hud_lines = [
        f"FPS: {safe_fps:5.1f} | Tracks: {len(persons)} | Device: {device_label}",
        f"Source: {source_label} | Thr: {safe_thr:.4f}",
        f"Telegram: {telegram_status}",
    ]
    hud_border = max(1, int(round(1.0 * ui_scale)))
    if hud_margin < h_img and hud_margin < w_img:
        roi = canvas[hud_margin : min(h_img, hud_margin + hud_h), hud_margin : min(w_img, hud_margin + hud_w)]
        if roi.size > 0:
            dark = np.zeros_like(roi)
            cv2.addWeighted(roi, 0.38, dark, 0.62, 0.0, dst=roi)
            cv2.rectangle(canvas, (hud_margin, hud_margin), (hud_x2, hud_y2), (95, 95, 95), hud_border)

    hud_font_scale = 0.48 * ui_scale
    hud_font_thick = max(1, int(round(1.0 * ui_scale)))
    hud_text_x = hud_margin + int(round(8 * ui_scale))
    hud_text_y0 = hud_margin + int(round(20 * ui_scale))
    hud_line_step = int(round(21 * ui_scale))
    max_hud_text_px = max(0, (hud_x2 - hud_text_x) - int(round(6 * ui_scale)))
    for i, line in enumerate(hud_lines):
        ty = hud_text_y0 + i * hud_line_step
        if ty >= h_img:
            break
        fitted = _fit_text_to_width(
            line, max_hud_text_px, cv2.FONT_HERSHEY_SIMPLEX, hud_font_scale, hud_font_thick
        )
        if fitted:
            cv2.putText(
                canvas,
                fitted,
                (hud_text_x, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                hud_font_scale,
                (240, 240, 240),
                hud_font_thick,
                cv2.LINE_AA,
            )

    return canvas
