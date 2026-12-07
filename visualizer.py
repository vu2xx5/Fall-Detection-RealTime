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


def draw_person_skeleton(
    canvas: np.ndarray,
    keypoints: np.ndarray,
    min_conf: float = 0.20,
    limb_color: tuple[int, int, int] = (255, 210, 60),
    joint_color: tuple[int, int, int] = (255, 255, 255),
    joint_importance: np.ndarray | None = None,
) -> None:
    """Draw 17-keypoint COCO skeleton, skipping noisy joints with conf < 0.20."""
    if canvas.size == 0 or canvas.ndim < 2 or canvas.shape[0] == 0 or canvas.shape[1] == 0:
        return

    arr = np.asarray(keypoints, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[0] >= 17 and arr.shape[1] >= 3:
        kpts = arr[:17, :3]
    elif arr.size >= 17 * 3 and arr.size % 3 == 0:
        kpts = arr.reshape(-1, 3)[:17]
    else:
        return

    h_img, w_img = canvas.shape[:2]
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
            cv2.line(canvas, p1, p2, limb_color, 2, cv2.LINE_AA)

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
                radius = int(round(3 + 4 * s))
                j_col = _importance_to_bgr(s)
                cv2.circle(canvas, pt, radius, j_col, -1, cv2.LINE_AA)
                cv2.circle(canvas, pt, radius + 1, (20, 20, 20), 1, cv2.LINE_AA)
            else:
                cv2.circle(canvas, pt, 3, joint_color, -1, cv2.LINE_AA)
                cv2.circle(canvas, pt, 4, limb_color, 1, cv2.LINE_AA)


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
) -> None:
    """Draw optional ROI polygons and HeavySceneGuard obstacle masks onto canvas."""
    h_img, w_img = canvas.shape[:2]
    if roi_manager is not None:
        for zone_list, color in (
            (getattr(roi_manager, "hazard_zones", ()), (30, 80, 255)),
            (getattr(roi_manager, "safe_exit_zones", ()), (235, 175, 45)),
        ):
            for z in zone_list:
                pts = np.column_stack(
                    [z.points_norm[:, 0] * w_img, z.points_norm[:, 1] * h_img]
                ).astype(np.int32)
                if len(pts) >= 3:
                    cv2.polylines(canvas, [pts.reshape(-1, 1, 2)], True, color, 2, cv2.LINE_AA)
                    tx, ty = int(pts[0, 0]), max(16, int(pts[0, 1]) - 6)
                    cv2.putText(
                        canvas, z.name, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA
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
            if poly is not None and len(poly) >= 3:
                pts = np.asarray(poly, dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(canvas, [pts], True, col, 2 if cat == "hazard" else 1, cv2.LINE_AA)
            else:
                bb = getattr(obs, "bbox_xyxy", None)
                if bb is not None and len(bb) >= 4:
                    x1, y1, x2, y2 = [int(round(float(v))) for v in bb[:4]]
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), col, 1, cv2.LINE_AA)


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

    safe_thr = float(threshold) if np.isfinite(threshold) else 0.5
    safe_thr_clamped = float(np.clip(safe_thr, 0.0, 1.0))
    safe_fps = float(fps) if np.isfinite(fps) else 0.0
    any_fall_confirmed = False
    vanished_banner: str | None = None

    if roi_manager is not None or scene_obstacles:
        _draw_roi_and_obstacles(canvas, roi_manager, scene_obstacles)

    for person in persons:
        color = STATUS_COLORS.get(person.status, (70, 205, 70))
        is_fall = person.status in (
            PersonStatus.FALL_CONFIRMED,
            PersonStatus.PIT_FALL_CONFIRMED,
            PersonStatus.OCCLUDED_FALL_CONFIRMED,
        )
        if person.status == PersonStatus.FALL_CONFIRMED:
            any_fall_confirmed = True

        if draw_skeleton:
            limb_col = (40, 60, 255) if is_fall else (255, 210, 60)
            draw_person_skeleton(
                canvas,
                person.keypoints,
                min_conf=min_kpt_conf,
                limb_color=limb_col,
                joint_importance=person.joint_importance if show_explain_hud else None,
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

        thickness = 3 if is_fall else 2
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)

        prob = float(person.probability) if np.isfinite(person.probability) else 0.0
        prob_clamped = float(np.clip(prob, 0.0, 1.0))

        # Probability bar at bottom of bounding box
        bar_w = max(x2 - x1, 40)
        bar_y1 = max(0, min(h_img - 6, y2 + 2))
        bar_y2 = max(bar_y1, min(h_img - 1, y2 + 7))
        bar_x2 = min(w_img - 1, x1 + bar_w)
        cv2.rectangle(canvas, (x1, bar_y1), (bar_x2, bar_y2), (40, 40, 40), -1)
        fill_w = int(round((bar_x2 - x1) * prob_clamped))
        if fill_w > 0:
            cv2.rectangle(canvas, (x1, bar_y1), (x1 + fill_w, bar_y2), color, -1)
        thr_x = min(w_img - 1, x1 + int(round((bar_x2 - x1) * safe_thr_clamped)))
        cv2.line(canvas, (thr_x, max(0, bar_y1 - 1)), (thr_x, min(h_img - 1, bar_y2 + 1)), (255, 255, 255), 1)

        if show_explain_hud and person.attn_weights is not None:
            _draw_attention_sparkline(
                canvas,
                person.attn_weights,
                x1=x1,
                y1=bar_y2 + 3,
                width=max(bar_x2 - x1, 60),
                height=16,
            )

        # Status label pill above bounding box
        label = f"ID #{person.person_id} | {person.status.value} | p={prob:.2f}"
        if person.detail_note:
            label += f" ({person.detail_note})"

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.50
        font_thick = 1
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, font_thick)
        lbl_y2 = max(th + baseline + 6, y1)
        lbl_y1 = max(0, lbl_y2 - th - baseline - 6)
        # Keep status pill inside right frame edge when person stands/lies near right border
        lbl_x1 = max(0, min(x1, w_img - tw - 10))
        lbl_x2 = min(w_img - 1, lbl_x1 + tw + 10)

        cv2.rectangle(canvas, (lbl_x1, lbl_y1), (lbl_x2, lbl_y2), color, -1)
        text_col = (255, 255, 255) if is_fall or person.status == PersonStatus.OCCLUDED else (15, 15, 15)
        cv2.putText(
            canvas,
            label,
            (lbl_x1 + 5, lbl_y2 - baseline - 3),
            font,
            font_scale,
            text_col,
            font_thick,
            cv2.LINE_AA,
        )

    # Render red target crosshairs for PIT_FALL / OCCLUDED_FALL vanished victims
    if vanished_markers:
        for mk in vanished_markers:
            any_fall_confirmed = True
            vanished_banner = (
                "ALERT: PIT FALL"
                if mk.event_type == "PIT_FALL"
                else "ALERT: OCCLUDED FALL"
            )
            vx = max(0, min(w_img - 1, int(round(float(mk.cx)))))
            vy = max(0, min(h_img - 1, int(round(float(mk.cy)))))
            cv2.circle(canvas, (vx, vy), 24, (25, 25, 245), 3, cv2.LINE_AA)
            cv2.circle(canvas, (vx, vy), 6, (25, 25, 245), -1, cv2.LINE_AA)
            cv2.line(canvas, (max(0, vx - 32), vy), (min(w_img - 1, vx + 32), vy), (255, 255, 255), 2)
            cv2.line(canvas, (vx, max(0, vy - 32)), (vx, min(h_img - 1, vy + 32)), (255, 255, 255), 2)
            tag = f"ID #{mk.person_id} | {mk.event_type}"
            (tw, th), bl = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
            pill_x1 = max(4, min(w_img - tw - 12, vx - tw // 2 - 5))
            pill_y2 = max(th + bl + 8, vy - 44)
            pill_y1 = max(0, pill_y2 - th - bl - 6)
            cv2.rectangle(canvas, (pill_x1, pill_y1), (min(w_img - 1, pill_x1 + tw + 10), pill_y2), (25, 25, 225), -1)
            cv2.rectangle(canvas, (pill_x1, pill_y1), (min(w_img - 1, pill_x1 + tw + 10), pill_y2), (255, 255, 255), 1)
            cv2.putText(
                canvas,
                tag,
                (pill_x1 + 5, pill_y2 - bl - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

    # Top-right red alert banner if any person is in confirmed fall state (auto-fit right of HUD)
    hud_w, hud_h = min(410, max(240, w_img - 260)), 74
    if any_fall_confirmed:
        banner_text = vanished_banner or "ALERT: FALL CONFIRMED"
        font = cv2.FONT_HERSHEY_DUPLEX
        b_scale = 0.72
        (bw, bh), _ = cv2.getTextSize(banner_text, font, b_scale, 2)
        avail_right = max(120, w_img - (8 + hud_w) - 36)
        if bw > avail_right:
            b_scale = max(0.48, b_scale * (avail_right / float(bw)))
            (bw, bh), _ = cv2.getTextSize(banner_text, font, b_scale, 2)
        bx1 = max(8 + hud_w + 8, w_img - bw - 26)
        if bx1 + bw + 12 >= w_img:
            bx1 = max(10, w_img - bw - 22)
        cv2.rectangle(canvas, (bx1, 10), (w_img - 10, 24 + bh), (25, 25, 230), -1)
        cv2.rectangle(canvas, (bx1, 10), (w_img - 10, 24 + bh), (255, 255, 255), 2)
        cv2.putText(
            canvas,
            banner_text,
            (bx1 + 8, 17 + bh),
            font,
            b_scale,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    # Translucent top-left telemetry HUD (clip text cleanly inside box width)
    hud_lines = [
        f"FPS: {safe_fps:5.1f} | Tracks: {len(persons)} | Device: {device_label}",
        f"Source: {source_label} | Thr: {safe_thr:.4f}",
        f"Telegram: {telegram_status}",
    ]
    hud_x2 = min(w_img - 1, 8 + hud_w)
    hud_y2 = min(h_img - 1, 8 + hud_h)
    roi = canvas[8 : min(h_img, 8 + hud_h), 8 : min(w_img, 8 + hud_w)]
    if roi.size > 0:
        dark = np.zeros_like(roi)
        cv2.addWeighted(roi, 0.38, dark, 0.62, 0.0, dst=roi)
        cv2.rectangle(canvas, (8, 8), (hud_x2, hud_y2), (95, 95, 95), 1)

    max_hud_text_px = max(0, (hud_x2 - 16) - 6)
    for i, line in enumerate(hud_lines):
        fitted = _fit_text_to_width(
            line, max_hud_text_px, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1
        )
        if fitted:
            cv2.putText(
                canvas,
                fitted,
                (16, 28 + i * 21),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (240, 240, 240),
                1,
                cv2.LINE_AA,
            )

    return canvas
