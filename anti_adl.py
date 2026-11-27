"""
Multi-Person Sliding-Window State Machine & Kinematic Anti-ADL Filter.

Maintains an independent strided window per tracked person ID and suppresses false
positives caused by sitting, lying down slowly, bending, crouching, or heavy occlusion.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Deque

import numpy as np

from config import AntiADLConfig, BiLSTMConfig, PoseTrackingConfig
from features import (
    FramePoseSample,
    WindowKinematics,
    build_features,
    compute_window_kinematics,
    extract_frame_sample,
    standardize_features,
)
from model import FallBiLSTMClassifier


class PersonStatus( str, Enum ):
    WARMUP = "WARMUP"
    NORMAL = "NORMAL"
    OCCLUDED = "OCCLUDED"
    ADL_SUPPRESSED = "ADL FILTERED"
    VERIFYING = "VERIFYING"
    FALL_CONFIRMED = "FALL DETECTED"


@dataclass
class FallConfirmationEvent:
    """Emitted at the exact moment a tracked person's fall is confirmed."""

    person_id: int
    confidence: float
    peak_confidence: float
    timestamp_wall: float
    kinematics: WindowKinematics


@dataclass
class PersonRenderInfo:
    """Snapshot of a tracked person's state for OpenCV visualization on the current frame."""

    person_id: int
    bbox_xyxy: np.ndarray           # (4,) float32 [x1, y1, x2, y2]
    keypoints: np.ndarray           # (17, 3) float32 [x, y, conf]
    status: PersonStatus
    probability: float
    detail_note: str = ""


@dataclass
class PersonTrackState:
    """Per-person temporal buffer, reference upright scale, and Anti-ADL state machine."""

    person_id: int
    seq_len: int
    frame_stride: int
    samples: Deque[FramePoseSample] = field(init=False)

    # Frame & timing counters
    seen_frames: int = 0
    valid_frames: int = 0
    last_seen_time: float = 0.0
    last_bbox_xyxy: np.ndarray | None = None

    # Upright reference height (in pixels) updated via EMA while standing upright
    ref_standing_h_px: float | None = None

    # Model probability & kinematic tracking
    last_prob: float = 0.0
    peak_event_prob: float = 0.0
    last_kinematics: WindowKinematics | None = None
    last_impulse_time: float = -1e9

    # Multi-stage confirmation state
    consecutive_pos_windows: int = 0
    verifying_post_impact: bool = False
    post_impact_steps_elapsed: int = 0
    post_impact_horizontal_hits: int = 0
    post_impact_upright_streak: int = 0

    fall_confirmed: bool = False
    fall_confirmed_time: float = -1e9
    recovery_upright_streak: int = 0

    status: PersonStatus = PersonStatus.WARMUP
    detail_note: str = ""

    def __post_init__(self) -> None:
        self.samples = deque(maxlen=self.seq_len)

    def build_raw_window(self) -> np.ndarray:
        """
        Return a (seq_len, 52) raw feature window.
        If in early warmup (min_warmup_steps <= len < seq_len), left-pad with the
        initial valid frame so initial velocities are zero without artificial jumps.
        """
        n = len(self.samples)
        arr = np.stack([s.raw_52 for s in self.samples], axis=0)
        if n < self.seq_len:
            pad_len = self.seq_len - n
            pad = np.repeat(arr[:1], pad_len, axis=0)
            arr = np.vstack([pad, arr])
        return arr.astype(np.float32)


class MultiPersonFallTracker:
    """
    Coordinates per-person strided buffering, batched BiLSTM inference, and
    the kinematic Anti-ADL post-processing filter.
    """

    def __init__(
        self,
        classifier: FallBiLSTMClassifier,
        pose_cfg: PoseTrackingConfig,
        bilstm_cfg: BiLSTMConfig,
        anti_adl_cfg: AntiADLConfig,
    ) -> None:
        self.classifier = classifier
        self.pose_cfg = pose_cfg
        self.bilstm_cfg = bilstm_cfg
        self.anti_adl_cfg = anti_adl_cfg

        self.seq_len = classifier.meta.seq_len
        self.frame_stride = classifier.meta.frame_stride
        self.threshold = classifier.meta.threshold
        self.min_warmup = min(max(2, bilstm_cfg.min_warmup_steps), self.seq_len)

        self.tracks: dict[int, PersonTrackState] = {}

    def _update_standing_reference(
        self, track: PersonTrackState, sample: FramePoseSample
    ) -> None:
        """Update standing reference pixel height via EMA when clearly standing full-body upright."""
        if (
            sample.leg_ok
            and sample.torso_ok
            and sample.aspect < 0.65
            and sample.torso_angle < 0.40
            and sample.torso_dy > 0.25
        ):
            if track.ref_standing_h_px is None:
                track.ref_standing_h_px = sample.h_px
            else:
                track.ref_standing_h_px = (
                    0.90 * track.ref_standing_h_px + 0.10 * sample.h_px
                )

    def _is_horizontal_posture(
        self, sample: FramePoseSample, track: PersonTrackState
    ) -> bool:
        """
        Evaluate whether the person's current body geometry corresponds to lying
        horizontally on the ground/floor while rejecting sitting, reclining, kneeling,
        waist-bending, crouching, and upright webcam bust-shots.
        """
        cfg = self.anti_adl_cfg
        if sample.is_noisy_or_occluded:
            return False

        # 0. Reject standing waist-bends, bent-knee lifting, and kneeling where legs stay upright.
        #    Gate on body-length-normalized `leg_dy_scale_ratio >= 0.38` AND skip when strongly
        #    foreshortened (`h_px / ref_standing_h_px <= 0.46`) so flat-on-floor tucked-knee falls
        #    and 3D axial backward falls are never vetoed by a collapsed `h_px`.
        is_strongly_foreshortened = (
            track.ref_standing_h_px is not None
            and track.ref_standing_h_px > 20.0
            and (sample.h_px / track.ref_standing_h_px) <= 0.46
        )
        if (
            not is_strongly_foreshortened
            and sample.leg_ok
            and sample.leg_angle < cfg.upright_leg_block_rad
            and sample.leg_dy_ratio >= cfg.upright_leg_min_dy_ratio
            and sample.leg_dy_scale_ratio >= 0.38
        ):
            return False

        # 0b. When hips are off-screen (`not torso_ok`, e.g. laptop webcam bust shot),
        #     reject upright/nodding poses where shoulders stay level and head is NOT laterally
        #     horizontal. Allow genuine side-view occluded-hip falls where head extends laterally
        #     beyond the shoulder span (`0.82 <= head_sh_angle <= 2.35` & `head_sh_dx_ratio >= 0.45`).
        if not sample.torso_ok and (sample.head_sh_ok or sample.sh_line_ok):
            head_laterally_horizontal = (
                sample.head_sh_ok
                and cfg.horizontal_torso_angle_rad <= sample.head_sh_angle <= 2.35
                and (not sample.sh_line_ok or sample.head_sh_dx_ratio >= 0.45)
            )
            sh_tilted = sample.sh_line_ok and sample.sh_line_angle >= 0.65
            if (
                sample.sh_line_ok
                and sample.sh_line_angle < 0.45
                and not head_laterally_horizontal
            ):
                return False
            if not (head_laterally_horizontal or sh_tilted):
                return False

        # 1. Lateral / diagonal horizontal body (bbox wider than tall + horizontal torso)
        if sample.aspect >= cfg.horizontal_aspect_ratio:
            if (
                not sample.torso_ok
                or sample.torso_angle >= cfg.horizontal_torso_angle_rad
                or sample.torso_dy <= cfg.max_horizontal_torso_dy
            ):
                return True

        # 2. Strong horizontal torso tilt (blocks standing waist-bends via min aspect floor)
        if (
            sample.torso_ok
            and sample.torso_angle >= cfg.strong_horizontal_torso_rad
            and sample.aspect >= cfg.min_aspect_for_strong_torso
        ):
            return True

        # 3. Foreshortened axial fall (fallen parallel to camera optical axis)
        if (
            track.ref_standing_h_px is not None
            and track.ref_standing_h_px > 20.0
            and (sample.h_px / track.ref_standing_h_px) <= cfg.foreshortened_height_ratio
            and sample.aspect >= 0.75
            and (
                not sample.torso_ok
                or sample.torso_dy <= cfg.max_horizontal_torso_dy
                or sample.torso_angle >= cfg.horizontal_torso_angle_rad
            )
        ):
            return True

        return False

    def _is_upright_posture(self, sample: FramePoseSample) -> bool:
        """Check whether the person is clearly upright (standing or seated upright, full or half-body)."""
        if sample.is_noisy_or_occluded:
            return False
        if sample.aspect < 0.80 and (
            not sample.torso_ok
            or (sample.torso_angle < 0.55 and sample.torso_dy > 0.22)
        ):
            return True
        # Half-body / legs-cropped upright posture (missing legs inflate bbox aspect up to ~1.5)
        if (
            not sample.leg_ok
            and sample.torso_ok
            and sample.torso_angle < 0.45
            and sample.torso_dy > 0.35
            and sample.aspect < 1.50
        ):
            return True
        return False

    def _has_rapid_fall_kinematics(
        self, kin: WindowKinematics, sample: FramePoseSample | None = None
    ) -> bool:
        """
        Reject slow posture transitions (lying down slowly, gentle sitting/crouching),
        horizontal bed roll-overs, stand-up transitions, and stationary-hip seated desk ducks
        using recent-tail directional kinematics.
        """
        cfg = self.anti_adl_cfg
        if not kin.had_non_horizontal_prior:
            return False

        # Require actual pelvis/hip movement whenever hips are visible: pivoting the upper
        # body on a stationary chair (reclining chair, desk duck, standing waist bend) has
        # ~0 hip velocity, whereas every real fall accelerates/drops the pelvis.
        if kin.recent_hip_ok and kin.recent_hip_velocity < cfg.min_hip_velocity:
            return False

        fast_core = kin.recent_core_velocity >= cfg.min_core_velocity
        fast_angle = kin.recent_torso_angle_rate >= cfg.min_torso_angle_rate
        fast_aspect = (
            kin.recent_damped_aspect_rate >= cfg.min_damped_aspect_rate
            and kin.recent_raw_aspect_rate >= cfg.min_raw_aspect_rate
        )
        return fast_core and (fast_angle or fast_aspect)

    def _update_track_decision(
        self,
        track: PersonTrackState,
        prob: float,
        sample: FramePoseSample,
        kin: WindowKinematics,
        now_mono: float,
        now_wall: float,
    ) -> FallConfirmationEvent | None:
        """Advance a tracked person's Anti-ADL state machine on a new strided inference step."""
        cfg = self.anti_adl_cfg
        track.last_prob = prob
        track.last_kinematics = kin

        # Latch rapid kinematic transition timestamp (evaluated on recent tail only)
        if self._has_rapid_fall_kinematics(kin, sample=sample):
            track.last_impulse_time = now_mono

        recent_rapid_impulse = (
            now_mono - track.last_impulse_time
        ) <= cfg.impulse_memory_seconds
        is_horizontal = self._is_horizontal_posture(sample, track)
        is_upright = self._is_upright_posture(sample)

        # --- State 1: Already confirmed fall -> hold until person recovers upright ---
        if track.fall_confirmed:
            if prob > track.peak_event_prob:
                track.peak_event_prob = prob

            if is_upright and (
                now_mono - track.fall_confirmed_time >= cfg.min_alert_display_seconds
            ):
                track.recovery_upright_streak += 1
                if track.recovery_upright_streak >= cfg.recovery_upright_steps:
                    track.fall_confirmed = False
                    track.recovery_upright_streak = 0
                    track.consecutive_pos_windows = 0
                    track.peak_event_prob = 0.0
                    track.last_impulse_time = -1e9
                    track.status = PersonStatus.NORMAL
                    track.detail_note = "Recovered"
                    return None
            else:
                track.recovery_upright_streak = 0

            track.status = PersonStatus.FALL_CONFIRMED
            track.detail_note = f"conf={track.peak_event_prob:.2f}"
            return None

        # --- State 2: Post-impact horizontal posture check ---
        if track.verifying_post_impact:
            track.post_impact_steps_elapsed += 1
            if prob > track.peak_event_prob:
                track.peak_event_prob = prob
            if is_horizontal:
                track.post_impact_horizontal_hits += 1
                track.post_impact_upright_streak = 0
            elif is_upright:
                track.post_impact_upright_streak += 1
            else:
                track.post_impact_upright_streak = 0

            # Confirm immediately once required horizontal steps are observed!
            if (
                track.post_impact_horizontal_hits
                >= cfg.post_impact_min_horizontal_steps
            ):
                track.verifying_post_impact = False
                track.post_impact_upright_streak = 0
                track.fall_confirmed = True
                track.fall_confirmed_time = now_mono
                track.recovery_upright_streak = 0
                track.status = PersonStatus.FALL_CONFIRMED
                conf_score = max(prob, track.peak_event_prob)
                track.peak_event_prob = conf_score
                track.detail_note = f"conf={conf_score:.2f}"
                return FallConfirmationEvent(
                    person_id=track.person_id,
                    confidence=conf_score,
                    peak_confidence=conf_score,
                    timestamp_wall=now_wall,
                    kinematics=kin,
                )

            # Cancel early if person clearly recovered upright (>=2 steps) or window expired
            if (
                track.post_impact_upright_streak >= 2
                or track.post_impact_steps_elapsed >= cfg.post_impact_window_steps
            ):
                track.verifying_post_impact = False
                track.post_impact_upright_streak = 0
                track.consecutive_pos_windows = 0
                track.peak_event_prob = 0.0
                track.last_impulse_time = -1e9
                track.status = PersonStatus.ADL_SUPPRESSED
                track.detail_note = "Upright post-motion (sit/bend/crouch)"
                return None

            track.status = PersonStatus.VERIFYING
            track.detail_note = (
                f"Post-impact {track.post_impact_horizontal_hits}/"
                f"{cfg.post_impact_min_horizontal_steps}"
            )
            return None

        # --- State 3: Normal monitoring -> check BiLSTM threshold + rapid kinematics ---
        if prob >= self.threshold:
            if recent_rapid_impulse:
                track.consecutive_pos_windows += 1
                track.peak_event_prob = max(track.peak_event_prob, prob)

                if track.consecutive_pos_windows >= cfg.consecutive_positive_windows:
                    # Enter post-impact horizontal verification (count current frame if already horizontal)
                    track.verifying_post_impact = True
                    track.post_impact_steps_elapsed = 1 if is_horizontal else 0
                    track.post_impact_horizontal_hits = 1 if is_horizontal else 0
                    track.post_impact_upright_streak = 0

                    if (
                        track.post_impact_horizontal_hits
                        >= cfg.post_impact_min_horizontal_steps
                    ):
                        track.verifying_post_impact = False
                        track.fall_confirmed = True
                        track.fall_confirmed_time = now_mono
                        track.recovery_upright_streak = 0
                        track.status = PersonStatus.FALL_CONFIRMED
                        track.detail_note = f"conf={track.peak_event_prob:.2f}"
                        return FallConfirmationEvent(
                            person_id=track.person_id,
                            confidence=track.peak_event_prob,
                            peak_confidence=track.peak_event_prob,
                            timestamp_wall=now_wall,
                            kinematics=kin,
                        )

                    track.status = PersonStatus.VERIFYING
                    track.detail_note = (
                        f"Post-impact {track.post_impact_horizontal_hits}/"
                        f"{cfg.post_impact_min_horizontal_steps}"
                    )
                else:
                    track.status = PersonStatus.VERIFYING
                    track.detail_note = (
                        f"Win {track.consecutive_pos_windows}/"
                        f"{cfg.consecutive_positive_windows}"
                    )
            else:
                # Model fired without rapid fall kinematics: stationary upright stays NORMAL;
                # non-upright slow transitions (e.g., lying down slowly) are flagged ADL_SUPPRESSED.
                track.consecutive_pos_windows = 0
                track.peak_event_prob = 0.0
                if is_upright and kin.recent_core_velocity < 0.02:
                    track.status = PersonStatus.NORMAL
                    track.detail_note = ""
                else:
                    track.status = PersonStatus.ADL_SUPPRESSED
                    track.detail_note = "Slow transition"
        else:
            track.consecutive_pos_windows = 0
            track.peak_event_prob = 0.0
            track.status = PersonStatus.NORMAL
            track.detail_note = ""

        return None

    def _try_relink_switched_track(
        self,
        new_raw_id: int,
        bbox: np.ndarray,
        kpts: np.ndarray,
        active_raw_ids: set[int],
        now_mono: float,
    ) -> PersonTrackState | None:
        """
        Handle ByteTrack ID switches during rapid vertical->horizontal falls without
        stealing a distinct person's track or confirmed-fall state when paths cross.
        """
        relink_win = self.pose_cfg.id_switch_relink_seconds
        if relink_win <= 0.0:
            return None

        new_w = max(float(bbox[2] - bbox[0]), 1.0)
        new_h = max(float(bbox[3] - bbox[1]), 1.0)
        new_cx = 0.5 * float(bbox[0] + bbox[2])
        new_cy = 0.5 * float(bbox[1] + bbox[3])
        new_scale = max(new_w, new_h)
        new_aspect = new_w / new_h
        new_valid = (
            (kpts[:, 2] >= self.pose_cfg.min_keypoint_conf)
            & (kpts[:, 0] > 0)
            & (kpts[:, 1] > 0)
            & np.isfinite(kpts[:, 0])
            & np.isfinite(kpts[:, 1])
        )
        # Core + ankle anchor indices (excludes noisy outstretched wrists/elbows)
        anchor_indices = np.array([0, 5, 6, 11, 12, 15, 16], dtype=np.int64)

        best_key: int | None = None
        best_dist = float("inf")

        for cand_key, cand_tr in self.tracks.items():
            if cand_key in active_raw_ids:
                continue
            dt = now_mono - cand_tr.last_seen_time
            if dt <= 0.0 or dt > relink_win or cand_tr.last_bbox_xyxy is None:
                continue

            ob = cand_tr.last_bbox_xyxy
            old_w = max(float(ob[2] - ob[0]), 1.0)
            old_h = max(float(ob[3] - ob[1]), 1.0)
            old_cx = 0.5 * float(ob[0] + ob[2])
            old_cy = 0.5 * float(ob[1] + ob[3])
            old_scale = max(old_w, old_h)
            old_aspect = old_w / old_h
            old_ref_scale = max(old_scale, cand_tr.ref_standing_h_px or 0.0)
            ref_scale = max(old_scale, new_scale)

            # Bbox containment (handles YOLO briefly shrinking to partial body right before
            # re-detecting the full horizontal fallen body on the next frame)
            ix1 = max(float(ob[0]), float(bbox[0]))
            iy1 = max(float(ob[1]), float(bbox[1]))
            ix2 = min(float(ob[2]), float(bbox[2]))
            iy2 = min(float(ob[3]), float(bbox[3]))
            inter_area = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            min_area = max(min(old_w * old_h, new_w * new_h), 1.0)
            containment = inter_area / min_area

            # 1. Scale consistency (use standing ref scale or strong spatial containment)
            scale_ratio = min(old_ref_scale, new_scale) / max(old_ref_scale, new_scale)
            if scale_ratio < 0.60 and not (containment >= 0.50 and new_aspect >= 1.0 and dt <= 0.35):
                continue

            # 2. Posture continuity: a confirmed/horizontal fallen track cannot instantly
            #    become an upright standing person within <0.5s
            if (cand_tr.fall_confirmed or old_aspect >= 1.20) and new_aspect < 0.65 and dt < 0.50:
                continue

            center_dist = float(np.hypot(new_cx - old_cx, new_cy - old_cy)) / ref_scale

            # 3. Median core/anchor joint distance (robust against single-limb proximity)
            med_joint_dist: float | None = None
            if cand_tr.samples and np.any(new_valid):
                prev_s = cand_tr.samples[-1]
                both_valid = prev_s.valid_mask & new_valid
                anchor_valid = both_valid[anchor_indices]
                if int(anchor_valid.sum()) >= 2:
                    idx_use = anchor_indices[anchor_valid]
                    j_dists = (
                        np.linalg.norm(
                            kpts[idx_use, :2] - prev_s.kpts_px[idx_use, :2], axis=-1
                        )
                        / ref_scale
                    )
                    med_joint_dist = float(np.median(j_dists))
                elif int(both_valid.sum()) >= 3:
                    j_dists = (
                        np.linalg.norm(
                            kpts[both_valid, :2] - prev_s.kpts_px[both_valid, :2], axis=-1
                        )
                        / ref_scale
                    )
                    med_joint_dist = float(np.median(j_dists))

            is_fall_aspect_switch = (
                (old_aspect < 0.85 and new_aspect >= 0.85)
                or (old_aspect >= 0.85 and new_aspect >= 0.85 and dt <= 0.25)
                or (containment >= 0.50 and new_aspect >= 1.0 and dt <= 0.35)
            )
            max_center = 0.55 if is_fall_aspect_switch else 0.35
            max_joint = 0.60 if (containment >= 0.50 and is_fall_aspect_switch) else (0.50 if is_fall_aspect_switch else 0.35)

            if center_dist > max_center:
                continue
            if med_joint_dist is not None and med_joint_dist > max_joint:
                continue

            score = (
                0.5 * (center_dist + med_joint_dist)
                if med_joint_dist is not None
                else center_dist
            )
            if score < best_dist:
                best_dist = score
                best_key = cand_key

        if best_key is None:
            return None

        inherited = self.tracks.pop(best_key)
        self.tracks[new_raw_id] = inherited
        return inherited

    def process_detections(
        self,
        track_ids: np.ndarray,
        bboxes_xyxy: np.ndarray,
        keypoints_batch: np.ndarray,
        now_mono: float,
        now_wall: float,
    ) -> tuple[list[PersonRenderInfo], list[FallConfirmationEvent]]:
        """
        Process all tracked persons in the current video frame.

        Args:
            track_ids:       (M,) int array of tracker IDs
            bboxes_xyxy:     (M, 4) float32 bounding boxes
            keypoints_batch: (M, 17, 3) float32 COCO keypoints [x_px, y_px, conf]
            now_mono:        Monotonic timestamp in seconds
            now_wall:        Wall-clock Unix timestamp in seconds

        Returns:
            render_items:    List of PersonRenderInfo for OpenCV overlay
            confirmed_falls: List of newly confirmed FallConfirmationEvent triggers
        """
        render_items: list[PersonRenderInfo] = []
        confirmed_falls: list[FallConfirmationEvent] = []

        # Batch container for tracks ready for BiLSTM inference on this frame
        pending_eval: list[tuple[PersonTrackState, FramePoseSample, np.ndarray]] = []
        pending_render_idx: list[int] = []
        active_raw_ids = {int(tid) for tid in track_ids}

        for idx in range(len(track_ids)):
            raw_pid = int(track_ids[idx])
            bbox = np.asarray(bboxes_xyxy[idx], dtype=np.float32)
            kpts = np.asarray(keypoints_batch[idx], dtype=np.float32)

            track = self.tracks.get(raw_pid)
            if track is None:
                track = self._try_relink_switched_track(
                    new_raw_id=raw_pid,
                    bbox=bbox,
                    kpts=kpts,
                    active_raw_ids=active_raw_ids,
                    now_mono=now_mono,
                )
            if track is None:
                used_canonical_ids = {tr.person_id for tr in self.tracks.values()}
                canonical_pid = raw_pid
                if canonical_pid in used_canonical_ids:
                    canonical_pid = max(used_canonical_ids, default=0) + 1
                track = PersonTrackState(
                    person_id=canonical_pid,
                    seq_len=self.seq_len,
                    frame_stride=self.frame_stride,
                )
                self.tracks[raw_pid] = track

            pid = track.person_id
            track.seen_frames += 1
            track.last_seen_time = now_mono
            track.last_bbox_xyxy = bbox.copy()

            # 1. Occlusion / low-confidence frame check (< 0.20 keypoint confidence)
            sample = extract_frame_sample(
                kpts,
                min_kpt_conf=self.pose_cfg.min_keypoint_conf,
                min_frame_mean_conf=self.pose_cfg.min_frame_mean_conf,
                min_valid_keypoints=self.pose_cfg.min_valid_keypoints,
                timestamp_mono=now_mono,
            )

            if sample.is_noisy_or_occluded:
                # Ignore noisy frames during heavy occlusion: do NOT push into sliding window
                # and do NOT trigger false alarms. Keep confirmed fall state if already confirmed.
                shown_status = (
                    PersonStatus.FALL_CONFIRMED
                    if track.fall_confirmed
                    else PersonStatus.OCCLUDED
                )
                if track.fall_confirmed:
                    note = track.detail_note
                elif sample.valid_count < self.pose_cfg.min_valid_keypoints:
                    note = f"kpts={sample.valid_count}<{self.pose_cfg.min_valid_keypoints}"
                else:
                    note = (
                        f"conf={sample.mean_conf_valid:.2f}"
                        f"<{self.pose_cfg.min_frame_mean_conf:.2f}"
                    )
                render_items.append(
                    PersonRenderInfo(
                        person_id=pid,
                        bbox_xyxy=bbox,
                        keypoints=kpts,
                        status=shown_status,
                        probability=track.last_prob,
                        detail_note=note,
                    )
                )
                continue

            # 2. Strided frame sampling per tracked person (frame_stride = 2 on valid frames)
            track.valid_frames += 1
            is_stride_tick = (track.valid_frames - 1) % self.frame_stride == 0
            if is_stride_tick:
                track.samples.append(sample)
                self._update_standing_reference(track, sample)

            if len(track.samples) < self.min_warmup:
                track.status = PersonStatus.WARMUP
                track.detail_note = f"{len(track.samples)}/{self.seq_len}"
                render_items.append(
                    PersonRenderInfo(
                        person_id=pid,
                        bbox_xyxy=bbox,
                        keypoints=kpts,
                        status=track.status,
                        probability=0.0,
                        detail_note=track.detail_note,
                    )
                )
                continue

            if is_stride_tick:
                raw_win = track.build_raw_window()
                pending_eval.append((track, sample, raw_win))
                pending_render_idx.append(len(render_items))

            render_items.append(
                PersonRenderInfo(
                    person_id=pid,
                    bbox_xyxy=bbox,
                    keypoints=kpts,
                    status=track.status,
                    probability=track.last_prob,
                    detail_note=track.detail_note,
                )
            )

        # 3. Single batched BiLSTM forward pass across all strided updates in this frame
        if pending_eval:
            raw_batch = np.stack([item[2] for item in pending_eval], axis=0)  # (B, 30, 52)
            feat_batch = build_features(
                raw_batch, min_conf=self.pose_cfg.min_keypoint_conf
            )  # (B, 30, 108)
            std_batch = standardize_features(
                feat_batch, self.classifier.meta.mean, self.classifier.meta.std
            )
            probs = self.classifier.predict_standardized_batch(std_batch)

            for b_i, (track, sample, _) in enumerate(pending_eval):
                prob = float(probs[b_i])
                kin = compute_window_kinematics(track.samples, feat_batch[b_i])
                evt = self._update_track_decision(
                    track=track,
                    prob=prob,
                    sample=sample,
                    kin=kin,
                    now_mono=now_mono,
                    now_wall=now_wall,
                )
                if evt is not None:
                    confirmed_falls.append(evt)

                r_idx = pending_render_idx[b_i]
                render_items[r_idx].status = track.status
                render_items[r_idx].probability = track.last_prob
                render_items[r_idx].detail_note = track.detail_note

        # 4. Garbage-collect stale tracks that left camera view
        stale_ids = [
            pid
            for pid, tr in self.tracks.items()
            if (now_mono - tr.last_seen_time) > self.pose_cfg.max_lost_seconds
        ]
        for pid in stale_ids:
            del self.tracks[pid]

        return render_items, confirmed_falls
