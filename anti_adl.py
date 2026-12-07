"""
Multi-Person Sliding-Window State Machine & Kinematic Anti-ADL Filter.

Maintains an independent strided window per tracked person ID and suppresses false
positives caused by sitting, lying down slowly, bending, crouching, or heavy occlusion.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Deque

import numpy as np

from config import AntiADLConfig, BiLSTMConfig, PitFallConfig, PoseTrackingConfig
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
    WARMUP = "TRACKING"
    NORMAL = "NORMAL"
    OCCLUDED = "OCCLUDED"
    ADL_SUPPRESSED = "ADL FILTERED"
    VERIFYING = "VERIFYING"
    FALL_CONFIRMED = "FALL DETECTED"
    PIT_FALL_CONFIRMED = "PIT FALL DETECTED"
    OCCLUDED_FALL_CONFIRMED = "OCCLUDED FALL"


@dataclass
class FallConfirmationEvent:
    """Emitted at the exact moment a tracked person's fall is confirmed."""

    person_id: int
    confidence: float
    peak_confidence: float
    timestamp_wall: float
    kinematics: WindowKinematics
    event_type: str = "FALL"                          # "FALL" | "PIT_FALL" | "OCCLUDED_FALL"
    vanish_point_xy: tuple[float, float] | None = None
    onset_mono: float | None = None
    last_bbox_xyxy: np.ndarray | None = None
    reason: str = ""


@dataclass(frozen=True)
class PlungePoint:
    """Native-FPS trajectory sample recorded from frame 1 (bypasses 8-step warmup barrier)."""

    t_mono: float
    upper_y: float                  # Head/shoulder vertical pixel position (+Y downward)
    hip_y: float | None
    ankle_y: float | None
    top_y: float
    bot_y: float
    cx: float
    cy: float
    h_px: float
    valid_lower_count: int          # Count of visible lower-body joints (knees + ankles: 13..16)
    valid_upper_count: int          # Count of visible upper-body joints (head + shoulders: 0..6)
    torso_ok: bool
    torso_angle: float
    aspect: float
    bbox_xyxy: np.ndarray


@dataclass
class VanishedAlertMarker:
    """Persistent HUD marker highlighting where a PIT_FALL or OCCLUDED_FALL victim vanished."""

    person_id: int
    cx: float
    cy: float
    bbox_xyxy: np.ndarray
    timestamp_mono: float
    confidence: float
    event_type: str
    reason: str = ""


@dataclass
class PersonRenderInfo:
    """Snapshot of a tracked person's state for OpenCV visualization on the current frame."""

    person_id: int
    bbox_xyxy: np.ndarray           # (4,) float32 [x1, y1, x2, y2]
    keypoints: np.ndarray           # (17, 3) float32 [x, y, conf]
    status: PersonStatus
    probability: float
    detail_note: str = ""
    attn_weights: np.ndarray | None = None       # Optional (T,) temporal attention for --explain-hud
    joint_importance: np.ndarray | None = None   # Optional (17,) normalized joint saliency [0, 1]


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
    last_sample_time: float = -1e9
    prev_valid_mono: float | None = None
    sample_dt_accum: float = 0.0
    last_bbox_xyxy: np.ndarray | None = None

    # Upright reference heights (in pixels) updated via EMA while standing full-body
    # (`ref_standing_h_px`) or upright with legs occluded/seated (`ref_upper_h_px`)
    ref_standing_h_px: float | None = None
    ref_upper_h_px: float | None = None

    # Model probability & kinematic tracking
    last_prob: float = 0.0
    peak_event_prob: float = 0.0
    last_kinematics: WindowKinematics | None = None
    last_impulse_time: float = -1e9
    calm_upright_streak: int = 0
    calm_horizontal_streak: int = 0
    post_impulse_horiz_streak: int = 0
    had_calm_sleeper_overlap: bool = False

    # Multi-stage confirmation state
    consecutive_pos_windows: int = 0
    verifying_post_impact: bool = False
    post_impact_steps_elapsed: int = 0
    post_impact_horizontal_hits: int = 0
    post_impact_upright_streak: int = 0

    fall_confirmed: bool = False
    fall_confirmed_time: float = -1e9
    recovery_upright_streak: int = 0

    status: PersonStatus = PersonStatus.NORMAL
    detail_note: str = ""
    last_attn_weights: np.ndarray | None = None
    last_joint_importance: np.ndarray | None = None
    # High-rate native-FPS trajectory buffer for Early-Plunge PIT_FALL & OCCLUDED_FALL detection
    plunge_samples: Deque[PlungePoint] = field(default_factory=lambda: deque(maxlen=45))
    initial_ref_h_px: float | None = None
    last_valid_sample: FramePoseSample | None = None
    pit_fall_evaluated: bool = False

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
        collect_explanations: bool = False,
        pit_fall_cfg: PitFallConfig | None = None,
    ) -> None:
        self.classifier = classifier
        self.pose_cfg = pose_cfg
        self.bilstm_cfg = bilstm_cfg
        self.anti_adl_cfg = anti_adl_cfg
        self.pit_fall_cfg = pit_fall_cfg if pit_fall_cfg is not None else PitFallConfig()
        self.collect_explanations = bool(collect_explanations)
        self.active_vanished_markers: list[VanishedAlertMarker] = []

        self.seq_len = classifier.meta.seq_len
        self.frame_stride = classifier.meta.frame_stride
        self.threshold = classifier.meta.threshold
        self.min_warmup = min(max(2, bilstm_cfg.min_warmup_steps), self.seq_len)

        self.tracks: dict[int, PersonTrackState] = {}
        # Monotonic canonical ID tracking so GC'd IDs are never reused across distinct people
        self._max_canonical_id: int = 0
        self._evicted_canonical_pids: dict[int, float] = {}
        # Live-stream buffer catch-up burst clock guard
        self._last_raw_mono: float | None = None
        self._eff_mono: float = 0.0
        self._frame_dt_hist: list[float] = []
        self._nominal_frame_dt: float | None = None
        # Established calm-sleeper footprints: pid -> (cx, cy, scale, kpts_px, valid_mask, last_t, displaced)
        self._calm_sleeper_zones: dict[
            int, tuple[float, float, float, np.ndarray, np.ndarray, float, bool]
        ] = {}

    def _normalize_monotonic_clock(self, now_mono: float) -> float:
        """
        Guard kinematic timestamps against live-stream decoder catch-up bursts where
        buffered frames drain at >= 2x nominal stream rate (compressing `dt` and inflating
        slow-ADL velocities), while staying bit-identical on constant-FPS and slow-FPS streams.
        """
        if self._last_raw_mono is None:
            self._last_raw_mono = now_mono
            self._eff_mono = now_mono
            return self._eff_mono

        dt_raw = now_mono - self._last_raw_mono
        if dt_raw < 0.0:
            self._last_raw_mono = now_mono
            self._eff_mono = now_mono
            self._frame_dt_hist.clear()
            self._nominal_frame_dt = None
            return self._eff_mono
        if dt_raw == 0.0:
            return self._eff_mono

        if self._nominal_frame_dt is None:
            if 0.002 <= dt_raw <= 0.25:
                self._frame_dt_hist.append(dt_raw)
                if len(self._frame_dt_hist) >= 15:
                    med = float(np.median(self._frame_dt_hist))
                    std = float(np.std(self._frame_dt_hist))
                    if med > 0.0 and (std / med) < 0.15:
                        self._nominal_frame_dt = med
            dt_eff = dt_raw
        else:
            if dt_raw < 0.75 * self._nominal_frame_dt:
                # Compressed burst frame arriving faster than established camera cadence
                dt_eff = self._nominal_frame_dt
            else:
                dt_eff = dt_raw
                if 0.75 * self._nominal_frame_dt <= dt_raw <= 1.35 * self._nominal_frame_dt:
                    self._nominal_frame_dt = 0.95 * self._nominal_frame_dt + 0.05 * dt_raw

        self._eff_mono += dt_eff
        self._last_raw_mono = now_mono
        return self._eff_mono

    def _allocate_canonical_pid(self, raw_pid: int) -> int:
        """Assign a unique canonical person ID that never reuses an active or recently evicted ID."""
        used_canonical_ids = {tr.person_id for tr in self.tracks.values()}
        if (
            raw_pid not in used_canonical_ids
            and raw_pid not in self._evicted_canonical_pids
        ):
            canonical_pid = raw_pid
        else:
            canonical_pid = max(
                self._max_canonical_id,
                max(used_canonical_ids, default=0),
            ) + 1
        if canonical_pid > self._max_canonical_id:
            self._max_canonical_id = canonical_pid
        return canonical_pid

    def _matches_displaced_calm_sleeper(
        self,
        person_id: int,
        bbox: np.ndarray,
        sample: FramePoseSample,
        now_mono: float,
    ) -> bool:
        """Check if a newly horizontal detection sits on top of another track's calm sleeper zone."""
        if not self._calm_sleeper_zones or sample.is_noisy_or_occluded:
            return False
        cx = 0.5 * float(bbox[0] + bbox[2])
        cy = 0.5 * float(bbox[1] + bbox[3])
        scale = max(float(bbox[2] - bbox[0]), float(bbox[3] - bbox[1]), 1.0)
        anchor_idxs = np.array([0, 5, 6, 11, 12, 15, 16], dtype=np.int64)

        for z_pid, (zcx, zcy, zscale, zkpts, zvalid, ztime, displaced) in self._calm_sleeper_zones.items():
            if z_pid == person_id or not displaced:
                continue
            if (now_mono - ztime) > 1.5:
                continue
            ref_s = max(scale, zscale, 1.0)
            cdist = float(np.hypot(cx - zcx, cy - zcy)) / ref_s
            if cdist > 0.35:
                continue
            both = sample.valid_mask & zvalid
            anc = both[anchor_idxs]
            if int(anc.sum()) >= 2:
                idx_u = anchor_idxs[anc]
                mdist = float(
                    np.median(
                        np.linalg.norm(sample.kpts_px[idx_u, :2] - zkpts[idx_u, :2], axis=-1)
                        / ref_s
                    )
                )
                if mdist <= 0.35:
                    return True
            elif cdist <= 0.25:
                return True
        return False

    def _update_standing_reference(
        self, track: PersonTrackState, sample: FramePoseSample
    ) -> None:
        """
        Update standing reference pixel height via EMA when clearly standing full-body upright
        (excluding seated postures via vertical thigh & leg_dy checks), plus an upper/seated
        reference height for legs-occluded or seated-start fall recovery.
        """
        standing_legs = (
            sample.leg_ok
            and sample.leg_angle < 0.40
            and sample.leg_dy_ratio >= 0.42
            and (
                not sample.thigh_ok
                or (sample.thigh_angle < 0.50 and sample.thigh_dy_ratio >= 0.15)
            )
        )
        if (
            standing_legs
            and sample.torso_ok
            and sample.aspect < 0.65
            and sample.torso_angle < 0.25
            and sample.torso_dy > 0.25
        ):
            if track.ref_standing_h_px is None:
                track.ref_standing_h_px = sample.h_px
            else:
                # Adapt faster when a person clearly walks to a different camera depth
                # (straight vertical legs + >20% pixel height shift) so stale reference
                # height from walking close to the camera does not trigger foreshortening.
                rel_diff = abs(sample.h_px - track.ref_standing_h_px) / max(
                    track.ref_standing_h_px, 1.0
                )
                alpha = (
                    0.45
                    if (
                        rel_diff > 0.20
                        and sample.leg_angle < 0.35
                        and sample.leg_dy_scale_ratio >= 0.35
                    )
                    else 0.15
                )
                track.ref_standing_h_px = (
                    (1.0 - alpha) * track.ref_standing_h_px + alpha * sample.h_px
                )

        # Also maintain upright reference height when legs are occluded or seated upright
        # (require non-foreshortened torso_dy > 0.32 & torso_angle < 0.25 so early axial
        # fall frames never shrink ref_upper_h_px mid-collapse)
        if (
            sample.torso_ok
            and sample.torso_angle < 0.25
            and sample.torso_dy > 0.32
            and sample.aspect < 1.15
        ):
            if track.ref_upper_h_px is None:
                track.ref_upper_h_px = sample.h_px
            else:
                rel_u = abs(sample.h_px - track.ref_upper_h_px) / max(
                    track.ref_upper_h_px, 1.0
                )
                alpha_u = 0.45 if rel_u > 0.25 else 0.15
                track.ref_upper_h_px = (
                    (1.0 - alpha_u) * track.ref_upper_h_px + alpha_u * sample.h_px
                )

    def _is_horizontal_posture(
        self, sample: FramePoseSample, track: PersonTrackState
    ) -> bool:
        """
        Evaluate whether the person's current body geometry corresponds to lying
        horizontally on the ground/floor while rejecting sitting, reclining, kneeling,
        waist-bending, crouching, planks, and upright webcam bust-shots.
        """
        cfg = self.anti_adl_cfg
        if sample.is_noisy_or_occluded:
            return False

        # Reject straight-arm high-plank / push-up / burpee support (chest & hips held high off floor)
        if sample.is_plank_arm_propped:
            return False

        # Collinear 3D axial fall along optical axis (eye-level, elevated CCTV 2.2-3.0m, or
        # seated-start axial fall): body collapses into a wide, collinear foreshortened silhouette
        # where torso, thigh, and shin stay aligned (`|ta - leg| <= 0.30`, `|th - sh| <= 0.30`) —
        # geometrically impossible for standing waist-bends, kneeling, or seated desk slumps.
        axial_ref_h = (
            (track.ref_standing_h_px or track.ref_upper_h_px)
            if sample.leg_ok
            else None
        )
        if (
            sample.leg_ok
            and sample.torso_ok
            and axial_ref_h is not None
            and axial_ref_h > 20.0
            and (sample.h_px / axial_ref_h) <= 0.60
            and sample.aspect >= 0.90
            and (
                sample.torso_dy <= 0.30
                or ((sample.h_px / axial_ref_h) <= 0.36 and sample.torso_dy <= 0.38)
            )
            and (sample.torso_dy * sample.h_px / axial_ref_h) <= 0.18
            and abs(sample.torso_angle - sample.leg_angle) <= 0.30
            and (
                not (sample.thigh_ok and sample.shin_ok)
                or abs(sample.thigh_angle - sample.shin_angle) <= 0.30
            )
        ):
            return True

        # 0. Reject standing waist-bends, bent-knee lifting, kneeling (vertical thighs), and
        #    seated desk-slumps / deep standing yoga folds (vertical shins).
        is_strongly_foreshortened = (
            sample.leg_ok
            and track.ref_standing_h_px is not None
            and track.ref_standing_h_px > 20.0
            and (sample.h_px / track.ref_standing_h_px) <= 0.46
        )
        clearly_standing_legs = (
            sample.leg_ok
            and sample.leg_angle < 0.35
            and sample.leg_dy_scale_ratio >= 0.62
        )
        if (
            (not is_strongly_foreshortened or clearly_standing_legs)
            and sample.leg_ok
            and sample.leg_angle < cfg.upright_leg_block_rad
            and sample.leg_dy_ratio >= cfg.upright_leg_min_dy_ratio
            and sample.leg_dy_scale_ratio >= 0.38
        ):
            return False

        # Vertical thighs (e.g. kneeling/praying/scrubbing floor where ankles tuck behind knees)
        if (
            sample.thigh_ok
            and sample.thigh_angle < 0.55
            and sample.thigh_dy_ratio >= 0.35
            and sample.thigh_dy_scale_ratio >= 0.25
        ):
            return False

        # Vertical shins (e.g. seated desk slump or standing deep yoga forward fold;
        # thresholds >=0.48 / >=0.35 preserve wheelchair slumps where torso drops to 82 deg)
        if (
            sample.shin_ok
            and sample.shin_angle < 0.55
            and sample.shin_dy_ratio >= 0.48
            and sample.shin_dy_scale_ratio >= 0.35
        ):
            return False

        # 0b. When hips/shoulders do not form a valid torso (`not torso_ok`, e.g. laptop webcam
        #     bust shot or limb-only occlusion behind furniture):
        #     - Require upper-body orientation evidence (`head_sh_ok` or `sh_line_ok`); pure limb
        #       keypoints (elbows/wrists on a desk) can never confirm a horizontal fall.
        #     - Reject clearly upright head-above-shoulders poses (`head_sh_angle < 0.55`).
        #     - Reject level-shoulder poses (`sh_line_angle < 0.55`) EXCEPT true chest-up forward
        #       collapses where head plunges deeply below shoulder level (`head_below_sh_ratio >= 0.30`
        #       and `aspect >= 1.90`, preserving webcam quick-nod FP guard).
        if not sample.torso_ok:
            if not (sample.head_sh_ok or sample.sh_line_ok):
                if not (sample.leg_ok and sample.leg_angle >= 1.05):
                    return False
            else:
                if sample.head_sh_ok and sample.head_sh_angle < 0.55:
                    return False
                # Chest-up sideways fall (both head-shoulder and shoulder-line strongly tilted)
                if (
                    sample.head_sh_ok
                    and sample.sh_line_ok
                    and cfg.horizontal_torso_angle_rad <= sample.head_sh_angle <= 2.35
                    and sample.sh_line_angle >= 0.85
                ):
                    return True
                # Chest-up forward collapse with head plunged deeply below shoulder line
                if (
                    sample.head_sh_ok
                    and sample.sh_line_ok
                    and sample.head_sh_angle >= 2.35
                    and sample.head_below_sh_ratio >= 0.30
                    and sample.aspect >= 1.90
                ):
                    return True
                # Level shoulders cannot be a sideways horizontal posture (blocks head-on-hand
                # and bottom-frame-edge walk-outs)
                if sample.sh_line_ok and sample.sh_line_angle < 0.55:
                    return False
                head_laterally_horizontal = (
                    sample.head_sh_ok
                    and cfg.horizontal_torso_angle_rad <= sample.head_sh_angle <= 2.35
                    and (not sample.sh_line_ok or sample.head_sh_dx_ratio >= 0.45)
                )
                sh_tilted = sample.sh_line_ok and sample.sh_line_angle >= 0.65
                if not (head_laterally_horizontal or sh_tilted):
                    return False

        # 0c. Semi-reclined / crouched moderate torso tilt (47..65 deg with visible legs and
        #     tall torso_dy > 0.25): reject elevated sofa/couch recline & deep shoe-tying crouch
        #     unless the body is genuinely down on the floor (flat floor legs OR head collapsed
        #     at/below shoulder level as in fetal curl).
        if (
            sample.torso_ok
            and sample.leg_ok
            and sample.torso_angle < 1.15
            and sample.torso_dy > cfg.max_horizontal_torso_dy
        ):
            flat_floor_legs = (
                sample.leg_angle >= 1.43
                and sample.leg_dy_ratio <= 0.16
                and (not sample.shin_ok or sample.shin_dy_ratio <= 0.16)
            )
            head_collapsed = sample.head_sh_ok and sample.head_sh_angle >= 1.35
            if not (flat_floor_legs or head_collapsed):
                return False

        # 1. Lateral / diagonal horizontal body (bbox wider than tall + horizontal torso).
        #    Require `torso_angle >= 0.40` on `torso_dy` branch so 0-deg upright Y-pose arm
        #    stretches (where raised wrists expand h_px and shrink torso_dy) never pass!
        if sample.aspect >= cfg.horizontal_aspect_ratio:
            if (
                not sample.torso_ok
                or sample.torso_angle >= cfg.horizontal_torso_angle_rad
                or (
                    sample.torso_angle >= 0.40
                    and sample.torso_dy <= cfg.max_horizontal_torso_dy
                )
            ):
                return True

        # 2. Strong horizontal torso tilt (blocks standing waist-bends via min aspect floor)
        #    Also accept fully inverted top-down radial downward falls (head below hips with
        #    non-upright legs) whose image-plane aspect can be < 0.78.
        if sample.torso_ok and sample.torso_angle >= cfg.strong_horizontal_torso_rad:
            if sample.aspect >= cfg.min_aspect_for_strong_torso:
                return True
            if (
                sample.torso_angle >= 1.85
                and sample.torso_dy <= -0.15
                and (not sample.leg_ok or sample.leg_angle >= 1.0)
            ):
                return True

        # 3. Foreshortened axial / curled-up floor fall (requires `leg_ok` so legs-cropped
        #    people walking behind a counter are never compared against full-body standing height,
        #    and never accepts a strictly vertical tall torso).
        if (
            sample.leg_ok
            and track.ref_standing_h_px is not None
            and track.ref_standing_h_px > 20.0
            and (sample.h_px / track.ref_standing_h_px) <= cfg.foreshortened_height_ratio
            and sample.aspect >= 0.75
            and not (sample.torso_ok and sample.torso_angle < 0.45 and sample.torso_dy > 0.35)
            and (
                not sample.torso_ok
                or sample.torso_dy <= cfg.max_horizontal_torso_dy
                or sample.torso_angle >= cfg.horizontal_torso_angle_rad
                or (
                    (sample.h_px / track.ref_standing_h_px) <= 0.45
                    and sample.aspect >= 0.90
                    and (sample.torso_dy * sample.h_px / track.ref_standing_h_px) <= 0.22
                )
            )
        ):
            return True

        return False

    def _is_upright_posture(
        self, sample: FramePoseSample, track: PersonTrackState | None = None
    ) -> bool:
        """
        Check whether the person is clearly upright (standing, seated upright with armrests/walker,
        hunched elderly standing <=40 deg, or chest-up webcam upright) without mislabeling a
        foreshortened mid-axial fall as upright.
        """
        if sample.is_noisy_or_occluded:
            return False

        # Foreshortened mid-axial fall guard (prevents self-anti-hijack during axial ID switches
        # and prevents clearing last_impulse_time while lying foreshortened on floor)
        upright_ref_h = (
            (track.ref_standing_h_px or track.ref_upper_h_px)
            if track is not None
            else None
        )
        if (
            upright_ref_h is not None
            and upright_ref_h > 20.0
            and sample.leg_ok
            and sample.torso_ok
            and (sample.h_px / upright_ref_h) <= 0.70
            and sample.torso_dy <= 0.30
            and sample.aspect >= 0.70
        ):
            return False

        # 1. Standard upright (narrow aspect, upright torso)
        if sample.aspect < 0.80 and (
            not sample.torso_ok
            or (sample.torso_angle < 0.55 and sample.torso_dy > 0.22)
        ):
            if sample.torso_ok or not sample.head_sh_ok or sample.head_sh_angle < 0.55:
                return True

        # 2. Wide-armed standing / seated upright / legs-cropped upper-body upright
        #    (outstretched arms on armrests/walker or cropped legs inflate aspect up to ~1.5)
        if (
            sample.torso_ok
            and sample.torso_angle < 0.55
            and sample.torso_dy > 0.22
            and sample.aspect < 1.50
            and (not sample.leg_ok or sample.leg_angle < 0.65)
        ):
            return True

        # 3. Mildly stooped / kyphotic elderly standing upright (<= 40 deg on vertical legs)
        if (
            sample.torso_ok
            and sample.torso_angle < 0.70
            and sample.torso_dy > 0.22
            and sample.aspect < 0.85
            and sample.leg_ok
            and sample.leg_angle < 0.45
            and sample.leg_dy_ratio >= 0.42
        ):
            return True

        # 4. Chest-up webcam upright (`not torso_ok`: head above level shoulders)
        if (
            not sample.torso_ok
            and sample.head_sh_ok
            and sample.head_sh_angle < 0.45
            and (not sample.sh_line_ok or sample.sh_line_angle < 0.40)
            and sample.aspect < 1.60
        ):
            return True

        return False

    def _has_rapid_fall_kinematics(
        self, kin: WindowKinematics, sample: FramePoseSample | None = None
    ) -> bool:
        """
        Reject slow posture transitions (lying down slowly, gentle sitting/crouching),
        horizontal bed roll-overs, rigid camera bumps, stand-up transitions, and stationary-seat
        desk slumps / office-chair reclines using recent-tail directional kinematics.
        """
        cfg = self.anti_adl_cfg
        # Elevated horizontal plunge (e.g. rolling off the edge of a bed onto the floor):
        # require BOTH rapid downward plunge of upper body & pelvis AND non-rigid body
        # rotation/deformation so a rigid camera bump/PTZ tilt never triggers it.
        non_rigid_tumble = (
            kin.recent_abs_torso_angle_change >= 0.08
            or kin.recent_abs_aspect_change >= 0.15
        )
        rapid_vertical_plunge = (
            non_rigid_tumble
            and kin.recent_downward_velocity >= 0.14
            and kin.recent_hip_ok
            and kin.recent_hip_downward_velocity >= 0.11
        )
        if rapid_vertical_plunge:
            return True

        if not kin.had_non_horizontal_prior:
            return False

        # Require actual downward pelvis/hip acceleration whenever hips are visible:
        # pivoting on a stationary seat, rolling backward horizontally on an office chair,
        # scooting hips back on a desk slump, mat sit-ups, and upward stand-up lunges all
        # have near-zero or negative downward hip velocity, whereas true falls drop the pelvis.
        if kin.recent_hip_ok and (
            kin.recent_hip_velocity < cfg.min_hip_velocity
            or kin.recent_hip_downward_velocity < cfg.min_hip_downward_velocity
        ):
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
        has_rapid_kin = self._has_rapid_fall_kinematics(kin, sample=sample)
        if has_rapid_kin:
            track.last_impulse_time = now_mono
            track.calm_upright_streak = 0

        recent_rapid_impulse = (
            now_mono - track.last_impulse_time
        ) <= cfg.impulse_memory_seconds
        is_horizontal = self._is_horizontal_posture(sample, track)
        is_upright = False if is_horizontal else self._is_upright_posture(sample, track)

        if is_horizontal and recent_rapid_impulse:
            track.post_impulse_horiz_streak += 1
        elif not is_horizontal:
            track.post_impulse_horiz_streak = 0

        # Track established calm sleepers (non-falling horizontal people) so an active-track
        # crossing ID swap onto their exact floor footprint never fires a false fall.
        if (
            is_horizontal
            and not track.fall_confirmed
            and not track.verifying_post_impact
            and not recent_rapid_impulse
        ):
            track.calm_horizontal_streak += 1
            if track.calm_horizontal_streak >= 8 and track.last_bbox_xyxy is not None:
                bb = track.last_bbox_xyxy
                zcx = 0.5 * float(bb[0] + bb[2])
                zcy = 0.5 * float(bb[1] + bb[3])
                zscale = max(float(bb[2] - bb[0]), float(bb[3] - bb[1]), 1.0)
                self._calm_sleeper_zones[track.person_id] = (
                    zcx,
                    zcy,
                    zscale,
                    sample.kpts_px.copy(),
                    sample.valid_mask.copy(),
                    now_mono,
                    False,
                )
        elif is_upright:
            if track.calm_horizontal_streak >= 8 and track.person_id in self._calm_sleeper_zones:
                # Former calm sleeper suddenly turned upright (e.g. ByteTrack crossing swap!)
                z = self._calm_sleeper_zones[track.person_id]
                self._calm_sleeper_zones[track.person_id] = (
                    z[0], z[1], z[2], z[3], z[4], now_mono, True
                )
            track.calm_horizontal_streak = 0
            track.had_calm_sleeper_overlap = False

        if (
            not track.fall_confirmed
            and is_horizontal
            and track.last_bbox_xyxy is not None
            and (
                track.had_calm_sleeper_overlap
                or self._matches_displaced_calm_sleeper(
                    track.person_id, track.last_bbox_xyxy, sample, now_mono
                )
            )
        ):
            track.had_calm_sleeper_overlap = True
            track.verifying_post_impact = False
            track.post_impact_steps_elapsed = 0
            track.post_impact_horizontal_hits = 0
            track.post_impact_upright_streak = 0
            track.consecutive_pos_windows = 0
            track.peak_event_prob = 0.0
            track.last_impulse_time = -1e9
            track.status = PersonStatus.ADL_SUPPRESSED
            track.detail_note = "Sleeper crossing swap"
            return None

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

            # Extend verification while actively accumulating horizontal floor hits (prevents
            # two-stage stumble->collapse from expiring on the exact step the body hits floor).
            max_verif_steps = (
                cfg.post_impact_window_steps + cfg.post_impact_min_horizontal_steps
                if is_horizontal
                else cfg.post_impact_window_steps
            )
            # Cancel early if person clearly recovered upright (>=2 steps) or window expired
            if (
                track.post_impact_upright_streak >= 2
                or track.post_impact_steps_elapsed >= max_verif_steps
            ):
                recovered_upright = track.post_impact_upright_streak >= 2
                track.verifying_post_impact = False
                track.post_impact_upright_streak = 0
                track.consecutive_pos_windows = 0
                track.peak_event_prob = 0.0
                if recovered_upright:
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
            track.calm_upright_streak = 0
            if recent_rapid_impulse:
                track.consecutive_pos_windows += 1
                track.peak_event_prob = max(track.peak_event_prob, prob)

                if track.consecutive_pos_windows >= cfg.consecutive_positive_windows:
                    # Enter post-impact horizontal verification (count current frame if already
                    # horizontal; if the person has already lain flat post-impact for >=6 steps
                    # while BiLSTM caught up, credit the sustained post-impact floor dwell).
                    prior_hits = (
                        min(
                            track.post_impulse_horiz_streak,
                            cfg.post_impact_min_horizontal_steps,
                        )
                        if (is_horizontal and track.post_impulse_horiz_streak >= 6)
                        else (1 if is_horizontal else 0)
                    )
                    track.verifying_post_impact = True
                    track.post_impact_steps_elapsed = prior_hits
                    track.post_impact_horizontal_hits = prior_hits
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
            # Clear stale impulse memory once the person has settled calmly upright with low prob
            # (prevents a brisk sit-down from leaking its impulse into a later gentle lie-down).
            if is_upright and not has_rapid_kin:
                track.calm_upright_streak += 1
                if track.calm_upright_streak >= 2:
                    track.last_impulse_time = -1e9
            else:
                track.calm_upright_streak = 0
            track.status = PersonStatus.NORMAL
            track.detail_note = ""

        return None

    def _try_relink_switched_track(
        self,
        new_raw_id: int,
        bbox: np.ndarray,
        kpts: np.ndarray,
        new_sample: FramePoseSample,
        active_raw_ids: set[int],
        now_mono: float,
    ) -> PersonTrackState | None:
        """
        Handle ByteTrack ID switches during rapid vertical->horizontal falls and
        post-motion-blur floor reappearances without stealing a distinct person's
        track or confirmed-fall state when paths cross.
        """
        relink_win = self.pose_cfg.id_switch_relink_seconds
        blur_win = max(relink_win, self.pose_cfg.blur_fall_relink_seconds)
        if blur_win <= 0.0:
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
        new_is_inverted_fall = (
            not new_sample.is_noisy_or_occluded
            and new_sample.torso_ok
            and new_sample.torso_angle >= 1.85
            and new_sample.torso_dy <= -0.15
            and (not new_sample.leg_ok or new_sample.leg_angle >= 1.0)
        )
        # Core + ankle anchor indices (excludes noisy outstretched wrists/elbows)
        anchor_indices = np.array([0, 5, 6, 11, 12, 15, 16], dtype=np.int64)

        best_key: int | None = None
        best_dist = float("inf")
        best_is_blur_recovery = False

        for cand_key, cand_tr in self.tracks.items():
            if cand_key == new_raw_id or cand_key in active_raw_ids:
                continue
            dt = now_mono - cand_tr.last_seen_time
            if dt <= 0.0 or dt > blur_win or cand_tr.last_bbox_xyxy is None:
                continue

            ob = cand_tr.last_bbox_xyxy
            old_w = max(float(ob[2] - ob[0]), 1.0)
            old_h = max(float(ob[3] - ob[1]), 1.0)
            old_cx = 0.5 * float(ob[0] + ob[2])
            old_cy = 0.5 * float(ob[1] + ob[3])
            old_scale = max(old_w, old_h)
            old_aspect = old_w / old_h
            cand_ref_h = cand_tr.ref_standing_h_px or cand_tr.ref_upper_h_px
            old_ref_scale = max(old_scale, cand_ref_h or 0.0)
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

            scale_ratio = min(old_ref_scale, new_scale) / max(old_ref_scale, new_scale)
            center_dist = float(np.hypot(new_cx - old_cx, new_cy - old_cy)) / ref_scale
            new_is_upright = (
                not new_sample.is_noisy_or_occluded
                and not new_is_inverted_fall
                and self._is_upright_posture(new_sample, cand_tr)
            )
            new_looks_standing = new_is_upright or (
                new_aspect < 0.65 and not new_is_inverted_fall
            )

            # Posture continuity guard: a confirmed/verifying fallen track must never be
            # stolen by an upright bystander walking past (even after >0.5s occlusion),
            # a horizontal lying track cannot instantaneously become upright, and an
            # actively falling track must not be stolen by a distinct upright bystander.
            if (cand_tr.fall_confirmed or cand_tr.verifying_post_impact) and new_looks_standing:
                continue

            if old_aspect >= 1.20 and new_looks_standing and dt < 0.85:
                continue

            cand_actively_falling = (
                cand_tr.last_prob >= self.threshold
                and cand_tr.ref_standing_h_px is not None
            )
            if (
                cand_actively_falling
                and new_looks_standing
                and (scale_ratio < 0.75 or center_dist > 0.25)
            ):
                continue

            # --- Path A: Standard short-window ByteTrack ID-switch relink (dt <= relink_win) ---
            matched_standard = False
            if relink_win > 0.0 and dt <= relink_win:
                # Reject physically impossible instantaneous standing/leaning -> flat sleeper snaps
                # (e.g. caregiver stepping away revealing an already-sleeping person 67-100ms later)
                unphysical_snap = False
                if (
                    dt < 0.25
                    and cand_tr.samples
                    and not new_sample.is_noisy_or_occluded
                    and not new_is_inverted_fall
                ):
                    prev_s_chk = cand_tr.samples[-1]
                    if prev_s_chk.torso_ok and new_sample.torso_ok:
                        dta = new_sample.torso_angle - prev_s_chk.torso_angle
                        if dta >= 0.70 and (dta / max(dt, 0.033)) >= 6.0:
                            unphysical_snap = True

                scale_ok = (not unphysical_snap) and (
                    scale_ratio >= 0.60
                    or (
                        scale_ratio >= 0.45
                        and containment >= 0.50
                        and (new_aspect >= 0.85 or new_is_inverted_fall)
                        and dt <= 0.35
                    )
                )
                if scale_ok:
                    # Median core/anchor joint distance (robust against single-limb proximity)
                    med_joint_dist: float | None = None
                    if cand_tr.samples and np.any(new_valid):
                        prev_s = cand_tr.samples[-1]
                        both_valid = prev_s.valid_mask & new_valid
                        anchor_valid = both_valid[anchor_indices]
                        if int(anchor_valid.sum()) >= 2:
                            idx_use = anchor_indices[anchor_valid]
                            j_dists = (
                                np.linalg.norm(
                                    kpts[idx_use, :2] - prev_s.kpts_px[idx_use, :2],
                                    axis=-1,
                                )
                                / ref_scale
                            )
                            med_joint_dist = float(np.median(j_dists))
                        elif int(both_valid.sum()) >= 3:
                            j_dists = (
                                np.linalg.norm(
                                    kpts[both_valid, :2] - prev_s.kpts_px[both_valid, :2],
                                    axis=-1,
                                )
                                / ref_scale
                            )
                            med_joint_dist = float(np.median(j_dists))

                    is_fall_aspect_switch = (
                        (old_aspect < 0.85 and new_aspect >= 0.85)
                        or (old_aspect >= 0.85 and new_aspect >= 0.85 and dt <= 0.25)
                        or (containment >= 0.50 and new_aspect >= 0.85 and dt <= 0.35)
                        or new_is_inverted_fall
                    )
                    max_center = 0.55 if is_fall_aspect_switch else 0.35
                    max_joint = (
                        0.60
                        if (containment >= 0.50 and is_fall_aspect_switch)
                        else (0.50 if is_fall_aspect_switch else 0.35)
                    )

                    if center_dist <= max_center and (
                        med_joint_dist is None or med_joint_dist <= max_joint
                    ):
                        score = (
                            0.5 * (center_dist + med_joint_dist)
                            if med_joint_dist is not None
                            else center_dist
                        )
                        if score < best_dist:
                            best_dist = score
                            best_key = cand_key
                            best_is_blur_recovery = False
                        matched_standard = True

            if matched_standard:
                continue

            # --- Path B: Blur/occlusion fall recovery (dt <= blur_fall_relink_seconds) ---
            # Recovers a person who vanished right after BiLSTM detected fall onset (e.g.,
            # heavy motion blur dropping off a ball/bed/chair or legs-occluded collapse)
            # and reappears collapsed horizontally on the floor below — still gated by
            # post-impact verification. Supports `ref_upper_h_px` when legs were occluded.
            if (
                dt < 0.20
                or scale_ratio < 0.45
                or new_sample.is_noisy_or_occluded
                or new_is_upright
                or (new_aspect < 0.85 and not new_is_inverted_fall)
                or cand_ref_h is None
                or cand_ref_h <= 20.0
            ):
                continue

            dy_down = new_cy - old_cy
            dx_abs = abs(new_cx - old_cx)
            collapsed_height = new_h <= 0.65 * old_ref_scale

            if cand_tr.fall_confirmed:
                # Re-attach an already-confirmed fallen track that briefly occluded on the floor
                if (
                    collapsed_height
                    and abs(dy_down) <= 0.35 * old_ref_scale
                    and dx_abs <= 0.45 * old_ref_scale
                ):
                    score = 1.0 + center_dist
                    if score < best_dist:
                        best_dist = score
                        best_key = cand_key
                        best_is_blur_recovery = False
                continue

            prev_last_s = cand_tr.samples[-1] if cand_tr.samples else None
            # Reject mild crouched-on-feet stances (<49 deg tilt with planted ankles) and slow
            # ADL_SUPPRESSED stoops/walks from Path B; allow verifying_post_impact, severe fall
            # tilt/legs-occluded onset, or true elevated whole-body free-fall drops.
            severe_consec_onset = (
                cand_tr.consecutive_pos_windows >= 1
                and (
                    prev_last_s is None
                    or not prev_last_s.leg_ok
                    or (
                        prev_last_s.torso_angle >= 0.85
                        if prev_last_s.torso_ok
                        else prev_last_s.leg_angle >= 0.85
                    )
                )
            )
            elevated_freefall_onset = (
                cand_tr.last_prob >= self.threshold
                and cand_tr.last_kinematics is not None
                and cand_tr.last_kinematics.recent_downward_velocity >= 0.055
                and cand_tr.last_kinematics.recent_hip_ok
                and cand_tr.last_kinematics.recent_hip_downward_velocity >= 0.050
                and (
                    not cand_tr.last_kinematics.recent_ankle_ok
                    or cand_tr.last_kinematics.recent_ankle_downward_velocity >= 0.045
                )
            )
            had_fall_onset = (
                cand_tr.verifying_post_impact
                or severe_consec_onset
                or elevated_freefall_onset
            )
            if not (had_fall_onset and collapsed_height):
                continue

            already_tilted_low = (
                cand_tr.consecutive_pos_windows >= 1
                and (
                    old_aspect >= 0.85
                    or (
                        cand_tr.last_kinematics is not None
                        and cand_tr.last_kinematics.curr_torso_angle >= 0.70
                    )
                )
            )
            if cand_tr.verifying_post_impact:
                # Allow both floor-level occlusion and elevated drops off bed/step into floor zone
                spatial_ok = (
                    dy_down >= -0.35 * old_ref_scale
                    and dy_down <= 1.25 * old_ref_scale
                    and dx_abs <= 0.75 * old_ref_scale
                )
            elif already_tilted_low:
                # Already substantially tilted/lowered before vanishing: remaining drop to floor
                # can be smaller than 0.18 * standing_h
                spatial_ok = (
                    dy_down >= -0.10 * old_ref_scale
                    and dy_down <= 1.25 * old_ref_scale
                    and dx_abs <= 0.75 * old_ref_scale
                )
            else:
                # Dropped downward from upright/elevated stance into floor zone below
                spatial_ok = (
                    dy_down >= 0.18 * old_ref_scale
                    and dy_down <= 1.25 * old_ref_scale
                    and dx_abs <= 0.85 * old_ref_scale
                )

            if spatial_ok:
                score = 1.0 + float(np.hypot(dx_abs, max(0.0, dy_down))) / old_ref_scale
                if score < best_dist:
                    best_dist = score
                    best_key = cand_key
                    best_is_blur_recovery = True

        if best_key is None:
            return None

        inherited = self.tracks.pop(best_key)
        if best_is_blur_recovery and not inherited.fall_confirmed:
            inherited.peak_event_prob = max(
                inherited.peak_event_prob, inherited.last_prob
            )
            inherited.last_impulse_time = now_mono
            # Always reset post-impact counters on Path B floor reappearance so a track
            # that entered blur at steps_elapsed=5 gets a fresh verification window on floor.
            inherited.verifying_post_impact = True
            inherited.post_impact_steps_elapsed = 0
            inherited.post_impact_horizontal_hits = 0
            inherited.post_impact_upright_streak = 0
        self.tracks[new_raw_id] = inherited
        return inherited

    def _record_plunge_point(
        self, track: PersonTrackState, sample: FramePoseSample, bbox: np.ndarray, now_mono: float
    ) -> None:
        """Record a high-rate trajectory point on EVERY valid frame (even during Warmup!)."""
        kpts = sample.kpts_px
        vm = sample.valid_mask
        upper_idxs = [i for i in (0, 1, 2, 3, 4, 5, 6) if vm[i]]
        hip_idxs = [i for i in (11, 12) if vm[i]]
        ank_idxs = [i for i in (15, 16) if vm[i]]
        lower_cnt = int(vm[[13, 14, 15, 16]].sum())
        upper_cnt = len(upper_idxs)

        if upper_idxs:
            upper_y = float(np.mean(kpts[upper_idxs, 1]))
        else:
            upper_y = float(bbox[1])
        hip_y = float(np.mean(kpts[hip_idxs, 1])) if hip_idxs else None
        ankle_y = float(np.mean(kpts[ank_idxs, 1])) if ank_idxs else None
        cx = 0.5 * float(bbox[0] + bbox[2])
        cy = 0.5 * float(bbox[1] + bbox[3])

        pt = PlungePoint(
            t_mono=float(now_mono),
            upper_y=upper_y,
            hip_y=hip_y,
            ankle_y=ankle_y,
            top_y=float(bbox[1]),
            bot_y=float(bbox[3]),
            cx=cx,
            cy=cy,
            h_px=float(max(sample.h_px, float(bbox[3] - bbox[1]), 1.0)),
            valid_lower_count=lower_cnt,
            valid_upper_count=upper_cnt,
            torso_ok=sample.torso_ok,
            torso_angle=sample.torso_angle,
            aspect=sample.aspect,
            bbox_xyxy=bbox.copy(),
        )
        track.plunge_samples.append(pt)
        track.last_valid_sample = sample
        if track.initial_ref_h_px is None and pt.h_px >= 20.0:
            track.initial_ref_h_px = pt.h_px
        elif track.initial_ref_h_px is not None and pt.h_px > track.initial_ref_h_px and sample.aspect < 0.75:
            track.initial_ref_h_px = 0.7 * track.initial_ref_h_px + 0.3 * pt.h_px

    def _is_border_walkout(
        self,
        win: list[PlungePoint],
        frame_shape: tuple[int, int] | None,
        dy_head_norm: float,
        dx_net_norm: float,
        peak_vy: float,
    ) -> bool:
        """Return True if the person exited cleanly across a frame boundary rather than dropping inside."""
        if frame_shape is None or len(win) < 2:
            return False
        h_img, w_img = int(frame_shape[0]), int(frame_shape[1])
        if h_img <= 0 or w_img <= 0:
            return False
        margin_x = self.pit_fall_cfg.border_exit_margin_ratio * w_img
        margin_y = self.pit_fall_cfg.border_exit_margin_ratio * h_img
        last_p = win[-1]
        first_p = win[0]
        x1, y1, x2, y2 = [float(v) for v in last_p.bbox_xyxy]

        # Left / right / top boundary exit
        if (x1 <= margin_x and last_p.cx <= first_p.cx) or (
            x2 >= (w_img - margin_x) and last_p.cx >= first_p.cx
        ):
            return True
        if y1 <= margin_y and last_p.upper_y <= first_p.upper_y:
            return True
        # Bottom boundary walk-out: reject calm downward walk-outs, preserve rapid head plunges well inside frame
        if y2 >= (h_img - margin_y) and (
            y1 >= (h_img - 2.5 * margin_y) or peak_vy < self.pit_fall_cfg.min_downward_speed_body_per_sec
        ):
            return True
        return False

    def _evaluate_vanished_tracks(
        self,
        active_raw_ids: set[int],
        active_upright_centers: list[tuple[float, float, float]],
        eff_mono: float,
        now_wall: float,
        frame_shape: tuple[int, int] | None,
        scene_guard: Any | None,
        roi_manager: Any | None,
    ) -> list[FallConfirmationEvent]:
        """
        Inspect absent (vanished) tracks for:
          - Branch 2 (`PIT_FALL`): rapid vertical plunge or bottom-up sink (even before Warmup=8!)
          - Branch 3 (`OCCLUDED_FALL`): severe fall onset disappearing behind/under a static car or table
        Protected by 4 anti-FP guards: border exit, safe_exit ROI, moving vehicle occlusion,
        and horizontal boarding into a parked car's upper cabin.
        """
        cfg = self.pit_fall_cfg
        if not cfg.enabled:
            return []

        emitted: list[FallConfirmationEvent] = []
        for raw_id, track in list(self.tracks.items()):
            if raw_id in active_raw_ids or track.fall_confirmed or track.pit_fall_evaluated:
                continue
            if len(track.plunge_samples) < cfg.min_samples_for_plunge or track.last_bbox_xyxy is None:
                continue

            vanish_dt = eff_mono - track.last_seen_time
            if vanish_dt < min(cfg.vanish_confirm_seconds, cfg.hazard_vanish_confirm_seconds):
                continue

            last_p = track.plunge_samples[-1]
            vanish_pt = (last_p.cx, last_p.bot_y)
            hazard_name = (
                roi_manager.match_hazard_zone(vanish_pt, frame_shape) if roi_manager is not None else None
            )
            if hazard_name is None and scene_guard is not None:
                hazard_name = scene_guard.is_in_dynamic_hazard(vanish_pt)
            in_hazard = hazard_name is not None

            # Gather trajectory tail within plunge_window_seconds before last_seen_time
            cutoff_t = last_p.t_mono - cfg.plunge_window_seconds
            win = [p for p in track.plunge_samples if p.t_mono >= cutoff_t]
            if len(win) < cfg.min_samples_for_plunge:
                win = list(track.plunge_samples)[-max(cfg.min_samples_for_plunge, 4) :]
            if len(win) < cfg.min_samples_for_plunge:
                continue

            first_p = win[0]
            ref_h = max(
                track.ref_standing_h_px or 0.0,
                track.ref_upper_h_px or 0.0,
                track.initial_ref_h_px or 0.0,
                max(p.h_px for p in win),
                20.0,
            )

            dy_head = (last_p.upper_y - first_p.upper_y) / ref_h
            dx_net = abs(last_p.cx - first_p.cx) / ref_h
            dt_span = max(last_p.t_mono - first_p.t_mono, 0.05)

            # Peak downward velocity (body-heights / second) across consecutive pairs in tail
            peak_vy = dy_head / dt_span
            for j in range(1, len(win)):
                dt_j = win[j].t_mono - win[j - 1].t_mono
                if dt_j > 0.01:
                    vy_j = ((win[j].upper_y - win[j - 1].upper_y) / ref_h) / dt_j
                    if vy_j > peak_vy:
                        peak_vy = vy_j

            hip_pts = [p for p in win if p.hip_y is not None]
            dy_hip = (
                ((hip_pts[-1].hip_y - hip_pts[0].hip_y) / ref_h)
                if len(hip_pts) >= 2 and hip_pts[0].hip_y is not None and hip_pts[-1].hip_y is not None
                else 0.0
            )
            ank_pts = [p for p in win if p.ankle_y is not None]
            dy_ankle = (
                ((ank_pts[-1].ankle_y - ank_pts[0].ankle_y) / ref_h)
                if len(ank_pts) >= 2 and ank_pts[0].ankle_y is not None and ank_pts[-1].ankle_y is not None
                else 0.0
            )

            # --- 4 Safety Guards shared across Branch 2 & Branch 3 ---
            if self._is_border_walkout(win, frame_shape, dy_head, dx_net, peak_vy):
                continue
            if roi_manager is not None and roi_manager.match_safe_exit(vanish_pt, frame_shape) is not None:
                track.pit_fall_evaluated = True
                continue
            if scene_guard is not None and scene_guard.is_occluded_by_moving_vehicle(
                last_p.bbox_xyxy, track.last_seen_time, eff_mono
            ):
                track.pit_fall_evaluated = True
                continue
            if scene_guard is not None and scene_guard.is_boarding_parked_vehicle(
                last_p.bbox_xyxy, last_p.upper_y, dy_head, dx_net
            ):
                track.pit_fall_evaluated = True
                continue

            # If an upright person is standing right on the vanish spot now, person likely reappeared
            reappeared_upright_nearby = any(
                float(np.hypot(ucx - last_p.cx, ucy - last_p.cy)) <= 0.55 * max(ref_h, uscale)
                for (ucx, ucy, uscale) in active_upright_centers
            )
            if reappeared_upright_nearby:
                continue

            # --- Branch 2: PIT_FALL (Vertical Free-Fall or Bottom-Up Sink into Sewer/Pit) ---
            req_vanish_pit = cfg.hazard_vanish_confirm_seconds if in_hazard else cfg.vanish_confirm_seconds
            req_head_drop = cfg.hazard_head_drop_ratio if in_hazard else cfg.min_head_drop_ratio
            req_hip_drop = (0.8 * cfg.min_hip_drop_ratio) if in_hazard else cfg.min_hip_drop_ratio

            vert_dominant = dy_head >= cfg.min_vertical_dominance * max(dx_net, 0.05)
            fast_plunge = peak_vy >= (
                0.85 * cfg.min_downward_speed_body_per_sec if in_hazard else cfg.min_downward_speed_body_per_sec
            )
            whole_body_drop = (
                dy_head >= req_head_drop
                and dy_hip >= req_hip_drop
                and dy_ankle >= cfg.min_ankle_drop_ratio
            )
            first_hip_y = hip_pts[0].hip_y if hip_pts else (first_p.top_y + 0.50 * first_p.h_px)
            bottom_up_sink = (
                first_p.valid_lower_count >= 2
                and last_p.valid_lower_count == 0
                and last_p.valid_upper_count >= 1
                and dy_head >= req_head_drop
                and first_hip_y is not None
                and last_p.upper_y >= (first_hip_y - 0.10 * ref_h)
            )

            event_type: str | None = None
            reason = ""
            conf_score = 0.0

            if vanish_dt >= req_vanish_pit and vert_dominant and fast_plunge and (whole_body_drop or bottom_up_sink):
                event_type = "PIT_FALL"
                mode_tag = "bottom-up sink" if bottom_up_sink else "vertical free-fall"
                hz_tag = f" in {hazard_name}" if hazard_name else ""
                reason = f"Sudden {mode_tag}{hz_tag} (drop={dy_head:.2f}H, vy={peak_vy:.2f}H/s)"
                conf_score = float(np.clip(max(track.peak_event_prob, track.last_prob, 0.85), 0.75, 0.99))

            # --- Branch 3: OCCLUDED_FALL (Severe fall collapse vanishing under parked car / table) ---
            # When HeavySceneGuard confirms a static obstacle (parked car / table) at the vanish spot,
            # confirm quickly at `occluded_collapse_confirm_seconds` (1.5s). Without a confirmed static
            # occluder, wait past `blur_fall_relink_seconds` (3.5s) so normal motion-blur ID-switch
            # reappearance can relink via Path B before emitting a vanished OCCLUDED_FALL alert.
            static_obs = (
                scene_guard.find_static_occluder(last_p.bbox_xyxy)
                if scene_guard is not None
                else None
            )
            req_vanish_occ = (
                cfg.occluded_collapse_confirm_seconds
                if static_obs is not None
                else max(
                    cfg.occluded_collapse_confirm_seconds,
                    self.pose_cfg.blur_fall_relink_seconds + 0.15,
                )
            )
            if event_type is None and vanish_dt >= req_vanish_occ:
                last_s = track.last_valid_sample
                if last_s is not None and not last_s.is_noisy_or_occluded:
                    had_impulse_near_vanish = (
                        (track.last_seen_time - track.last_impulse_time) <= self.anti_adl_cfg.impulse_memory_seconds
                    )
                    had_severe_onset = track.verifying_post_impact or (
                        track.last_prob >= self.threshold and had_impulse_near_vanish
                    )
                    last_is_horiz = self._is_horizontal_posture(last_s, track)
                    last_is_upright = self._is_upright_posture(last_s, track)
                    upright_legs_guard = (
                        last_s.leg_ok
                        and last_s.leg_angle < 0.65
                        and last_s.leg_dy_ratio >= 0.42
                        and last_s.leg_dy_scale_ratio >= 0.38
                    )
                    severe_tilt = last_s.torso_ok and last_s.torso_angle >= cfg.occluded_collapse_min_torso_rad
                    hip_dropped = dy_hip >= cfg.occluded_collapse_min_hip_drop_ratio or last_is_horiz

                    if (
                        had_severe_onset
                        and not last_is_upright
                        and not upright_legs_guard
                        and (last_is_horiz or severe_tilt)
                        and hip_dropped
                    ):
                        obs_desc = (
                            f" under/behind {static_obs.label}" if static_obs is not None else " behind obstacle"
                        )
                        event_type = "OCCLUDED_FALL"
                        reason = f"Collapsed{obs_desc} & vanished ({vanish_dt:.1f}s)"
                        conf_score = float(np.clip(max(track.peak_event_prob, track.last_prob, 0.80), 0.70, 0.99))

            if event_type is not None:
                track.fall_confirmed = True
                track.pit_fall_evaluated = True
                track.fall_confirmed_time = eff_mono
                track.peak_event_prob = max(track.peak_event_prob, conf_score)
                track.status = (
                    PersonStatus.PIT_FALL_CONFIRMED
                    if event_type == "PIT_FALL"
                    else PersonStatus.OCCLUDED_FALL_CONFIRMED
                )
                track.detail_note = reason

                kin = track.last_kinematics or WindowKinematics(
                    max_core_velocity=float(peak_vy / 15.0),
                    max_downward_velocity=float(peak_vy / 15.0),
                    max_torso_angle_rate=0.0,
                    max_raw_aspect_rate=0.0,
                    max_damped_aspect_rate=0.0,
                    curr_aspect=last_p.aspect,
                    curr_torso_angle=last_p.torso_angle,
                    curr_torso_dy=0.0,
                    curr_torso_ok=last_p.torso_ok,
                    curr_h_px=last_p.h_px,
                )
                onset_mono = float(first_p.t_mono)
                self.active_vanished_markers.append(
                    VanishedAlertMarker(
                        person_id=track.person_id,
                        cx=last_p.cx,
                        cy=last_p.cy,
                        bbox_xyxy=last_p.bbox_xyxy.copy(),
                        timestamp_mono=eff_mono,
                        confidence=conf_score,
                        event_type=event_type,
                        reason=reason,
                    )
                )
                emitted.append(
                    FallConfirmationEvent(
                        person_id=track.person_id,
                        confidence=conf_score,
                        peak_confidence=conf_score,
                        timestamp_wall=now_wall,
                        kinematics=kin,
                        event_type=event_type,
                        vanish_point_xy=(last_p.cx, last_p.cy),
                        onset_mono=onset_mono,
                        last_bbox_xyxy=first_p.bbox_xyxy.copy(),
                        reason=reason,
                    )
                )
        return emitted

    def process_detections(
        self,
        track_ids: np.ndarray,
        bboxes_xyxy: np.ndarray,
        keypoints_batch: np.ndarray,
        now_mono: float,
        now_wall: float,
        frame_shape: tuple[int, int] | None = None,
        scene_guard: Any | None = None,
        roi_manager: Any | None = None,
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
        eff_mono = self._normalize_monotonic_clock(now_mono)
        render_items: list[PersonRenderInfo] = []
        confirmed_falls: list[FallConfirmationEvent] = []

        # Batch container for tracks ready for BiLSTM inference on this frame
        pending_eval: list[tuple[PersonTrackState, FramePoseSample, np.ndarray]] = []
        pending_render_idx: list[int] = []
        active_raw_ids = {int(tid) for tid in track_ids}
        active_upright_centers: list[tuple[float, float, float]] = []

        # Deduplicate same-frame duplicate raw_pid entries by keeping highest-quality keypoints
        dedup_indices: dict[int, tuple[int, FramePoseSample]] = {}
        ordered_raw_pids: list[int] = []
        for idx in range(len(track_ids)):
            raw_pid = int(track_ids[idx])
            kpts = np.asarray(keypoints_batch[idx], dtype=np.float32)
            sample = extract_frame_sample(
                kpts,
                min_kpt_conf=self.pose_cfg.min_keypoint_conf,
                min_frame_mean_conf=self.pose_cfg.min_frame_mean_conf,
                min_valid_keypoints=self.pose_cfg.min_valid_keypoints,
                timestamp_mono=eff_mono,
            )
            prev_entry = dedup_indices.get(raw_pid)
            if prev_entry is None:
                dedup_indices[raw_pid] = (idx, sample)
                ordered_raw_pids.append(raw_pid)
            else:
                _, prev_sample = prev_entry
                if (
                    (not sample.is_noisy_or_occluded and prev_sample.is_noisy_or_occluded)
                    or (
                        sample.is_noisy_or_occluded == prev_sample.is_noisy_or_occluded
                        and (sample.valid_count, sample.mean_conf_valid)
                        > (prev_sample.valid_count, prev_sample.mean_conf_valid)
                    )
                ):
                    dedup_indices[raw_pid] = (idx, sample)

        # Pre-scan for active established calm sleepers that abruptly flipped upright on this
        # frame (ByteTrack crossing ID swap) before processing other tracks in the same frame.
        for raw_pid in ordered_raw_pids:
            _, sample = dedup_indices[raw_pid]
            tr_pre = self.tracks.get(raw_pid)
            if (
                tr_pre is not None
                and tr_pre.calm_horizontal_streak >= 8
                and not sample.is_noisy_or_occluded
                and self._is_upright_posture(sample, tr_pre)
                and tr_pre.person_id in self._calm_sleeper_zones
            ):
                z = self._calm_sleeper_zones[tr_pre.person_id]
                self._calm_sleeper_zones[tr_pre.person_id] = (
                    z[0], z[1], z[2], z[3], z[4], eff_mono, True
                )

        for raw_pid in ordered_raw_pids:
            idx, sample = dedup_indices[raw_pid]
            bbox = np.asarray(bboxes_xyxy[idx], dtype=np.float32)
            kpts = np.asarray(keypoints_batch[idx], dtype=np.float32)

            track = self.tracks.get(raw_pid)
            # Retry relinking if track is new OR was previously created only from noisy/occluded
            # frame(s) (`valid_frames == 0`) so 1 blurred reappearance frame cannot poison Path B.
            if track is None or (track.valid_frames == 0 and not sample.is_noisy_or_occluded):
                relinked = self._try_relink_switched_track(
                    new_raw_id=raw_pid,
                    bbox=bbox,
                    kpts=kpts,
                    new_sample=sample,
                    active_raw_ids=active_raw_ids,
                    now_mono=eff_mono,
                )
                if relinked is not None:
                    track = relinked
            if track is None:
                canonical_pid = self._allocate_canonical_pid(raw_pid)
                track = PersonTrackState(
                    person_id=canonical_pid,
                    seq_len=self.seq_len,
                    frame_stride=self.frame_stride,
                )
                self.tracks[raw_pid] = track

            pid = track.person_id
            prev_bbox = track.last_bbox_xyxy
            track.seen_frames += 1
            track.last_seen_time = eff_mono
            track.last_bbox_xyxy = bbox.copy()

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

            # Record native-FPS trajectory point BEFORE warmup check so PIT_FALL catches
            # rapid vertical drops even when the person just appeared (< 8 warmup steps!).
            self._record_plunge_point(track, sample, bbox, eff_mono)
            if self._is_upright_posture(sample, track):
                active_upright_centers.append(
                    (
                        0.5 * float(bbox[0] + bbox[2]),
                        0.5 * float(bbox[1] + bbox[3]),
                        max(float(bbox[2] - bbox[0]), float(bbox[3] - bbox[1]), 1.0),
                    )
                )

            # Hanoi two-wheeler guard: if person is actively riding a moving motorcycle/scooter
            # upright (NOT collapsed horizontally on the road), suppress false ADL triggers.
            if scene_guard is not None and scene_guard.is_active_two_wheeler_rider(
                bbox,
                torso_angle_rad=sample.torso_angle if sample.torso_ok else 0.0,
                is_horizontal=self._is_horizontal_posture(sample, track),
            ):
                track.consecutive_pos_windows = 0
                track.verifying_post_impact = False
                track.last_impulse_time = -1e9
                track.status = PersonStatus.NORMAL
                track.detail_note = "Rider"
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

            # Same-ID motion-blur / occlusion gap recovery (0.45s..2.0s):
            # When ByteTrack preserves the same ID across a total dropout or low-conf blur
            # where an upright standing person reappears collapsed horizontally in place,
            # latch `last_impulse_time` so BiLSTM + 3-step horizontal verification can confirm.
            if (
                not track.fall_confirmed
                and len(track.samples) >= 2
                and prev_bbox is not None
            ):
                prev_s = track.samples[-1]
                gap_dt = eff_mono - prev_s.timestamp_mono
                if (
                    0.45 <= gap_dt <= 2.0
                    and self._is_upright_posture(prev_s, track)
                    and not self._is_horizontal_posture(prev_s, track)
                    and self._is_horizontal_posture(sample, track)
                ):
                    ref_h = track.ref_standing_h_px or track.ref_upper_h_px or prev_s.h_px
                    new_w = max(float(bbox[2] - bbox[0]), 1.0)
                    new_h = max(float(bbox[3] - bbox[1]), 1.0)
                    new_cx = 0.5 * float(bbox[0] + bbox[2])
                    new_cy = 0.5 * float(bbox[1] + bbox[3])
                    old_w = max(float(prev_bbox[2] - prev_bbox[0]), 1.0)
                    old_h = max(float(prev_bbox[3] - prev_bbox[1]), 1.0)
                    old_cx = 0.5 * float(prev_bbox[0] + prev_bbox[2])
                    old_cy = 0.5 * float(prev_bbox[1] + prev_bbox[3])
                    old_ref_scale = max(old_w, old_h, ref_h or 0.0, 1.0)
                    new_scale = max(new_w, new_h, 1.0)
                    scale_ratio = min(old_ref_scale, new_scale) / max(old_ref_scale, new_scale)
                    dy_down = new_cy - old_cy
                    dx_abs = abs(new_cx - old_cx)
                    if (
                        ref_h > 20.0
                        and sample.h_px <= 0.65 * ref_h
                        and scale_ratio >= 0.45
                        and dx_abs <= 0.85 * old_ref_scale
                        and -0.15 * old_ref_scale <= dy_down <= 1.25 * old_ref_scale
                    ):
                        track.last_impulse_time = eff_mono

            # 2. Fractional phase-accumulator strided resampling targeting the exact
            #    training cadence (30 FPS / frame_stride = 15.0 Hz when frame_stride=2):
            #    - <=15 FPS -> keeps every frame (no scarce frames dropped)
            #    - 18-24 FPS -> resamples smoothly to 15.0 Hz (eliminates 18-19 FPS cliff)
            #    - 30 FPS   -> exact stride 2 (15.0 Hz)
            #    - 60 FPS   -> exact stride 4 (15.0 Hz)
            track.valid_frames += 1
            target_dt = self.frame_stride / 30.0
            init_accum = 0.5 * target_dt - 1e-5
            if self.frame_stride <= 1 or len(track.samples) == 0:
                is_stride_tick = True
                track.sample_dt_accum = init_accum
                track.prev_valid_mono = eff_mono
            elif track.prev_valid_mono is not None and eff_mono > track.prev_valid_mono:
                dt_step = eff_mono - track.prev_valid_mono
                track.prev_valid_mono = eff_mono
                if dt_step >= target_dt:
                    is_stride_tick = True
                    track.sample_dt_accum = init_accum
                else:
                    track.sample_dt_accum += dt_step
                    if track.sample_dt_accum >= target_dt:
                        is_stride_tick = True
                        track.sample_dt_accum -= target_dt
                        if track.sample_dt_accum >= target_dt:
                            track.sample_dt_accum = init_accum
                    else:
                        is_stride_tick = False
            elif eff_mono > 0.0 and eff_mono == track.last_sample_time:
                is_stride_tick = False
            else:
                is_stride_tick = (track.valid_frames - 1) % self.frame_stride == 0
                track.prev_valid_mono = eff_mono
            if is_stride_tick:
                track.last_sample_time = eff_mono
                track.samples.append(sample)
                self._update_standing_reference(track, sample)

            if len(track.samples) < self.min_warmup:
                # Brief initial kinematics seeding (default 3 steps ≈ 0.13s); stay cleanly NORMAL
                # without showing a misleading WARMUP badge while AI inference ramps up immediately.
                track.status = PersonStatus.NORMAL
                track.detail_note = ""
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
                    attn_weights=track.last_attn_weights if self.collect_explanations else None,
                    joint_importance=track.last_joint_importance if self.collect_explanations else None,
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
            attn_batch: np.ndarray | None = None
            joint_batch: np.ndarray | None = None
            if self.collect_explanations and hasattr(self.classifier, "predict_with_explanation"):
                probs, attn_batch, joint_batch = self.classifier.predict_with_explanation(std_batch)
            else:
                probs = self.classifier.predict_standardized_batch(std_batch)

            for b_i, (track, sample, _) in enumerate(pending_eval):
                prob = float(probs[b_i])
                if attn_batch is not None and joint_batch is not None:
                    track.last_attn_weights = attn_batch[b_i].copy()
                    track.last_joint_importance = joint_batch[b_i].copy()
                kin = compute_window_kinematics(track.samples, feat_batch[b_i])
                evt = self._update_track_decision(
                    track=track,
                    prob=prob,
                    sample=sample,
                    kin=kin,
                    now_mono=eff_mono,
                    now_wall=now_wall,
                )
                if evt is not None:
                    confirmed_falls.append(evt)

                r_idx = pending_render_idx[b_i]
                render_items[r_idx].status = track.status
                render_items[r_idx].probability = track.last_prob
                render_items[r_idx].detail_note = track.detail_note
                if self.collect_explanations:
                    render_items[r_idx].attn_weights = track.last_attn_weights
                    render_items[r_idx].joint_importance = track.last_joint_importance

        # 3b. Evaluate vanished tracks for Branch 2 (`PIT_FALL`) & Branch 3 (`OCCLUDED_FALL`)
        vanished_events = self._evaluate_vanished_tracks(
            active_raw_ids=active_raw_ids,
            active_upright_centers=active_upright_centers,
            eff_mono=eff_mono,
            now_wall=now_wall,
            frame_shape=frame_shape,
            scene_guard=scene_guard,
            roi_manager=roi_manager,
        )
        if vanished_events:
            confirmed_falls.extend(vanished_events)

        # Prune expired vanished HUD markers
        if self.active_vanished_markers:
            self.active_vanished_markers = [
                m
                for m in self.active_vanished_markers
                if (eff_mono - m.timestamp_mono) <= self.pit_fall_cfg.marker_display_seconds
            ]

        # 4. Garbage-collect stale tracks that left camera view (recording evicted canonical
        #    IDs so distinct newly entering people never inherit another person's cooldown)
        stale_ids = [
            rid
            for rid, tr in self.tracks.items()
            if (eff_mono - tr.last_seen_time) > self.pose_cfg.max_lost_seconds
        ]
        for rid in stale_ids:
            evicted = self.tracks.pop(rid)
            self._evicted_canonical_pids[evicted.person_id] = eff_mono

        # Prune expired evicted-ID tombstones (>300s) and calm-sleeper zones (>2.0s) for 24/7 bounds
        if self._evicted_canonical_pids:
            expired_evicted = [
                cpid
                for cpid, ev_t in self._evicted_canonical_pids.items()
                if (eff_mono - ev_t) > 300.0
            ]
            for cpid in expired_evicted:
                del self._evicted_canonical_pids[cpid]
        if self._calm_sleeper_zones:
            expired_zones = [
                zpid
                for zpid, zval in self._calm_sleeper_zones.items()
                if (eff_mono - zval[5]) > 2.0
            ]
            for zpid in expired_zones:
                del self._calm_sleeper_zones[zpid]

        return render_items, confirmed_falls
