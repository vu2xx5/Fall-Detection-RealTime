"""
Real-time OpenCV visualization overlay for bounding boxes, COCO-17 skeletons,
per-person fall probabilities, Anti-ADL status badges, and system telemetry HUD.
"""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from anti_adl import PersonRenderInfo, PersonStatus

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
    PersonStatus.WARMUP: (180, 180, 180),          # Light gray
    PersonStatus.NORMAL: (70, 205, 70),            # Green
    PersonStatus.OCCLUDED: (130, 130, 130),        # Muted gray
    PersonStatus.ADL_SUPPRESSED: (230, 185, 40),   # Cyan-amber (filtered ADL)
    PersonStatus.VERIFYING: (0, 165, 255),         # Orange
    PersonStatus.FALL_CONFIRMED: (35, 35, 245),    # Bright red
}


def draw_person_skeleton(
    canvas: np.ndarray,
    keypoints: np.ndarray,
    min_conf: float = 0.20,
    limb_color: tuple[int, int, int] = (255, 210, 60),
    joint_color: tuple[int, int, int] = (255, 255, 255),
) -> None:
    """Draw 17-keypoint COCO skeleton, skipping noisy joints with conf < 0.20."""
    arr = np.asarray(keypoints, dtype=np.float32)
    if arr.size < 17 * 3:
        return
    kpts = arr.reshape(-1, 3)[:17]

    valid = (
        np.isfinite(kpts[:, 0])
        & np.isfinite(kpts[:, 1])
        & np.isfinite(kpts[:, 2])
        & (kpts[:, 2] >= min_conf)
        & (kpts[:, 0] > 0)
        & (kpts[:, 1] > 0)
    )

    for i, j in COCO_SKELETON_EDGES:
        if valid[i] and valid[j]:
            p1 = (int(round(float(kpts[i, 0]))), int(round(float(kpts[i, 1]))))
            p2 = (int(round(float(kpts[j, 0]))), int(round(float(kpts[j, 1]))))
            cv2.line(canvas, p1, p2, limb_color, 2, cv2.LINE_AA)

    for idx in range(17):
        if valid[idx]:
            pt = (int(round(float(kpts[idx, 0]))), int(round(float(kpts[idx, 1]))))
            cv2.circle(canvas, pt, 3, joint_color, -1, cv2.LINE_AA)
            cv2.circle(canvas, pt, 4, limb_color, 1, cv2.LINE_AA)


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
) -> np.ndarray:
    """
    Render bounding boxes, skeletons, probability meters, status badges, and HUD
    onto a copy of `frame` and return the annotated image.
    """
    canvas = frame.copy()
    h_img, w_img = canvas.shape[:2]
    if h_img == 0 or w_img == 0:
        return canvas
    any_fall_confirmed = False

    for person in persons:
        color = STATUS_COLORS.get(person.status, (70, 205, 70))
        is_fall = person.status == PersonStatus.FALL_CONFIRMED
        if is_fall:
            any_fall_confirmed = True

        if draw_skeleton:
            limb_col = (40, 60, 255) if is_fall else (255, 210, 60)
            draw_person_skeleton(
                canvas,
                person.keypoints,
                min_conf=min_kpt_conf,
                limb_color=limb_col,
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
        thr_x = min(w_img - 1, x1 + int(round((bar_x2 - x1) * float(np.clip(threshold, 0.0, 1.0)))))
        cv2.line(canvas, (thr_x, max(0, bar_y1 - 1)), (thr_x, min(h_img - 1, bar_y2 + 1)), (255, 255, 255), 1)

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
        lbl_x2 = min(w_img - 1, x1 + tw + 10)

        cv2.rectangle(canvas, (x1, lbl_y1), (lbl_x2, lbl_y2), color, -1)
        text_col = (255, 255, 255) if is_fall or person.status == PersonStatus.OCCLUDED else (15, 15, 15)
        cv2.putText(
            canvas,
            label,
            (x1 + 5, lbl_y2 - baseline - 3),
            font,
            font_scale,
            text_col,
            font_thick,
            cv2.LINE_AA,
        )

    # Top-right red alert banner if any person is in confirmed fall state
    if any_fall_confirmed:
        banner_text = "ALERT: FALL CONFIRMED"
        font = cv2.FONT_HERSHEY_DUPLEX
        (bw, bh), _ = cv2.getTextSize(banner_text, font, 0.75, 2)
        bx1 = max(10, w_img - bw - 30)
        cv2.rectangle(canvas, (bx1, 10), (w_img - 10, 24 + bh), (25, 25, 230), -1)
        cv2.rectangle(canvas, (bx1, 10), (w_img - 10, 24 + bh), (255, 255, 255), 2)
        cv2.putText(
            canvas,
            banner_text,
            (bx1 + 10, 17 + bh),
            font,
            0.75,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    # Translucent top-left telemetry HUD
    hud_lines = [
        f"FPS: {fps:5.1f} | Tracks: {len(persons)} | Device: {device_label}",
        f"Source: {source_label} | Thr: {threshold:.4f}",
        f"Telegram: {telegram_status}",
    ]
    hud_w, hud_h = 410, 74
    roi = canvas[8 : min(h_img, 8 + hud_h), 8 : min(w_img, 8 + hud_w)]
    if roi.size > 0:
        dark = np.zeros_like(roi)
        cv2.addWeighted(roi, 0.38, dark, 0.62, 0.0, dst=roi)
        cv2.rectangle(canvas, (8, 8), (min(w_img - 1, 8 + hud_w), min(h_img - 1, 8 + hud_h)), (95, 95, 95), 1)

    for i, line in enumerate(hud_lines):
        cv2.putText(
            canvas,
            line,
            (16, 28 + i * 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )

    return canvas
