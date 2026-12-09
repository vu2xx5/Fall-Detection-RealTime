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
    plunge_samples: Deque[PlungePoint] = field(default_factory=lambda: deque(maxlen=90))
    initial_ref_h_px: float | None = None
    last_valid_sample: FramePoseSample | None = None
    pit_fall_evaluated: bool = False

    # Branch 4A: High-Energy Crash-to-Ground Collapse state (camera-angle-invariant)
    last_high_speed_mono: float = -1e9
    peak_approach_speed_h_s: float = 0.0
    peak_approach_speed_px_s: float = 0.0
    peak_approach_vec_xy: tuple[float, float] = (0.0, 0.0)
    pre_crash_upper_y: float | None = None
    pre_crash_bot_y: float | None = None
    pre_crash_ref_h_px: float | None = None
    calm_upright_streak_s: float = 0.0
    last_approach_update_mono: float | None = None
    crash_collapse_onset_mono: float | None = None
    crash_collapse_hits: int = 0
    crash_collapse_last_bbox: np.ndarray | None = None
    crash_collapse_reason: str = ""
    last_upright_log_mono: float = -1e9
    last_upright_log_xy: tuple[float, float] = (0.0, 0.0)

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
        # Live-stream buffer catch-up burst clock guard (bounded O(1) rolling history for 24/7 streams)
        self._last_raw_mono: float | None = None
        self._eff_mono: float = 0.0
        self._frame_dt_hist: Deque[float] = deque(maxlen=30)
        self._nominal_frame_dt: float | None = None
        self._fast_dt_hist: Deque[float] = deque(maxlen=120)
        self._fast_dt_span_s: float = 0.0
        # Established calm-sleeper footprints: pid -> (cx, cy, scale, kpts_px, valid_mask, last_t, displaced)
        self._calm_sleeper_zones: dict[
            int, tuple[float, float, float, np.ndarray, np.ndarray, float, bool]
        ] = {}
        # Rolling upright appearances (t_mono, cx, cy, scale_px, person_id) over last ~4.5s
        # for Sub-Branch 3B anti-pass-behind guard & Branch 4A vanished-recovery guard
        self._recent_upright_appearances: Deque[
            tuple[float, float, float, float, int]
        ] = deque(maxlen=8192)
        # Recent confirmed fall locations (t_mono, cx, cy, ref_h, person_id) over last ~10s
        # for Branch 4A split-box deduplication (blocks duplicate alerts within 1.5*ref_h & 6.0s)
        self._recent_confirmed_falls: Deque[
            tuple[float, float, float, float, int]
        ] = deque(maxlen=64)

    def _normalize_monotonic_clock(self, now_mono: float) -> float:
        """
        Guard kinematic timestamps against live-stream decoder catch-up bursts where
        buffered frames drain at >= 2x nominal stream rate (compressing `dt` and inflating
        slow-ADL velocities), while staying bit-identical on constant-FPS and slow-FPS streams.
        """
        if not np.isfinite(now_mono):
            return self._eff_mono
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
            self._fast_dt_hist.clear()
            self._fast_dt_span_s = 0.0
            self.tracks.clear()
            self.active_vanished_markers.clear()
            self._calm_sleeper_zones.clear()
            self._evicted_canonical_pids.clear()
            self._recent_upright_appearances.clear()
            self._recent_confirmed_falls.clear()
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
                        self._frame_dt_hist.clear()
            dt_eff = dt_raw
        else:
            if dt_raw < 0.75 * self._nominal_frame_dt:
                # Compressed burst frame arriving faster than established camera cadence.
                # Re-lock nominal cadence ONLY after a sustained steady upward FPS switch
                # (>=120 consecutive frames & >=3.0s raw wall time with low jitter), so short
                # RTSP catch-up bursts stay clamped without locking 2x speed forever on 15->30 FPS.
                dt_eff = self._nominal_frame_dt
                if 0.002 <= dt_raw <= 0.25:
                    self._fast_dt_hist.append(dt_raw)
                    self._fast_dt_span_s += dt_raw
                    if len(self._fast_dt_hist) >= 120 and self._fast_dt_span_s >= 3.0:
                        med_f = float(np.median(self._fast_dt_hist))
                        std_f = float(np.std(self._fast_dt_hist))
                        if med_f > 0.0 and (std_f / med_f) < 0.15:
                            self._nominal_frame_dt = med_f
                            self._fast_dt_hist.clear()
                            self._fast_dt_span_s = 0.0
                            dt_eff = dt_raw
                else:
                    self._fast_dt_hist.clear()
                    self._fast_dt_span_s = 0.0
            else:
                self._fast_dt_hist.clear()
                self._fast_dt_span_s = 0.0
                dt_eff = dt_raw
                if 0.75 * self._nominal_frame_dt <= dt_raw <= 1.35 * self._nominal_frame_dt:
                    self._nominal_frame_dt = 0.95 * self._nominal_frame_dt + 0.05 * dt_raw

        self._eff_mono += dt_eff
        self._last_raw_mono = now_mono
        return self._eff_mono

    @staticmethod
    def _eff_to_raw_mono(eff_t: float, eff_mono: float, raw_mono: float) -> float:
        """Map an internal `_eff_mono` timestamp back into external caller `now_mono` time."""
        if not np.isfinite(raw_mono):
            return float(eff_t)
        return float(raw_mono - (eff_mono - eff_t))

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

        # 1. Standard upright (narrow aspect, upright torso — when torso is occluded,
        #    require positive upright orientation and never label horizontal legs or
        #    sideways shoulders as upright)
        if sample.aspect < 0.80:
            if sample.torso_ok:
                if sample.torso_angle < 0.55 and sample.torso_dy > 0.22:
                    return True
            else:
                if not (sample.sh_line_ok and sample.sh_line_angle >= 0.55) and not (
                    sample.leg_ok and sample.leg_angle >= 0.65
                ):
                    if (
                        (sample.head_sh_ok and sample.head_sh_angle < 0.55)
                        or (sample.sh_line_ok and sample.sh_line_angle < 0.40)
                        or (
                            sample.leg_ok
                            and sample.leg_angle < 0.55
                            and sample.leg_dy_ratio >= 0.42
                        )
                    ):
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
        else:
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
                    track.pit_fall_evaluated = False
                    track.recovery_upright_streak = 0
                    track.consecutive_pos_windows = 0
                    track.peak_event_prob = 0.0
                    track.last_impulse_time = -1e9
                    track.last_high_speed_mono = -1e9
                    track.peak_approach_speed_h_s = 0.0
                    track.peak_approach_speed_px_s = 0.0
                    track.peak_approach_vec_xy = (0.0, 0.0)
                    track.crash_collapse_onset_mono = None
                    track.crash_collapse_hits = 0
                    track.crash_collapse_last_bbox = None
                    track.crash_collapse_reason = ""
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
                if track.last_bbox_xyxy is not None:
                    bb_c = track.last_bbox_xyxy
                    ref_c = (
                        track.pre_crash_ref_h_px
                        or track.ref_standing_h_px
                        or track.ref_upper_h_px
                        or max(sample.h_px, float(bb_c[3] - bb_c[1]), 24.0)
                    )
                    self._record_confirmed_fall(
                        now_mono,
                        0.5 * float(bb_c[0] + bb_c[2]),
                        0.5 * float(bb_c[1] + bb_c[3]),
                        float(ref_c),
                        track.person_id,
                    )
                return FallConfirmationEvent(
                    person_id=track.person_id,
                    confidence=conf_score,
                    peak_confidence=conf_score,
                    timestamp_wall=now_wall,
                    kinematics=kin,
                )

            # Extend verification while actively accumulating horizontal floor hits (prevents
            # two-stage stumble->collapse from expiring on the exact step the body hits floor
            # or aborting prematurely on a single non-horizontal/non-upright jitter step).
            max_verif_steps = (
                cfg.post_impact_window_steps + cfg.post_impact_min_horizontal_steps
                if (is_horizontal or track.post_impact_horizontal_hits > 0)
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
                        if track.last_bbox_xyxy is not None:
                            bb_c = track.last_bbox_xyxy
                            ref_c = (
                                track.pre_crash_ref_h_px
                                or track.ref_standing_h_px
                                or track.ref_upper_h_px
                                or max(sample.h_px, float(bb_c[3] - bb_c[1]), 24.0)
                            )
                            self._record_confirmed_fall(
                                now_mono,
                                0.5 * float(bb_c[0] + bb_c[2]),
                                0.5 * float(bb_c[1] + bb_c[3]),
                                float(ref_c),
                                track.person_id,
                            )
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
            & np.isfinite(kpts[:, 2])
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
            cand_ref_h = (
                cand_tr.ref_standing_h_px
                or cand_tr.ref_upper_h_px
                or cand_tr.pre_crash_ref_h_px
            )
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
            if (
                cand_tr.fall_confirmed
                or cand_tr.verifying_post_impact
                or cand_tr.crash_collapse_onset_mono is not None
            ) and new_looks_standing:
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

            prev_valid_s = (
                cand_tr.last_valid_sample
                if cand_tr.last_valid_sample is not None
                else (cand_tr.samples[-1] if cand_tr.samples else None)
            )
            valid_dt = (
                (now_mono - prev_valid_s.timestamp_mono)
                if (prev_valid_s is not None and prev_valid_s.timestamp_mono > 0.0)
                else dt
            )

            # --- Path A: Standard short-window ByteTrack ID-switch relink (dt <= relink_win) ---
            matched_standard = False
            if relink_win > 0.0 and dt <= relink_win:
                # Reject physically impossible instantaneous standing/leaning -> flat sleeper snaps
                # (e.g. caregiver stepping away revealing an already-sleeping person 67-100ms later).
                # Use elapsed time since last VALID pose (`valid_dt`) so noisy/blurred frames
                # prior to an ID switch never artificially inflate `dta / dt`.
                unphysical_snap = False
                if (
                    valid_dt < 0.25
                    and prev_valid_s is not None
                    and not new_sample.is_noisy_or_occluded
                    and not new_is_inverted_fall
                ):
                    if prev_valid_s.torso_ok and new_sample.torso_ok:
                        dta = new_sample.torso_angle - prev_valid_s.torso_angle
                        if dta >= 0.70 and (dta / max(valid_dt, 0.033)) >= 6.0:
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
                    if prev_valid_s is not None and np.any(new_valid):
                        both_valid = prev_valid_s.valid_mask & new_valid
                        anchor_valid = both_valid[anchor_indices]
                        if int(anchor_valid.sum()) >= 2:
                            idx_use = anchor_indices[anchor_valid]
                            j_dists = (
                                np.linalg.norm(
                                    kpts[idx_use, :2] - prev_valid_s.kpts_px[idx_use, :2],
                                    axis=-1,
                                )
                                / ref_scale
                            )
                            med_joint_dist = float(np.median(j_dists))
                        elif int(both_valid.sum()) >= 3:
                            j_dists = (
                                np.linalg.norm(
                                    kpts[both_valid, :2] - prev_valid_s.kpts_px[both_valid, :2],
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
                max(dt, valid_dt) < 0.20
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
            had_recent_high_speed_crash = (
                getattr(self.pit_fall_cfg, "crash_collapse_enabled", True)
                and cand_tr.peak_approach_speed_h_s
                >= float(
                    getattr(self.pit_fall_cfg, "crash_collapse_min_approach_speed_h_s", 1.40)
                )
                and (now_mono - cand_tr.last_high_speed_mono)
                <= float(
                    getattr(self.pit_fall_cfg, "crash_collapse_approach_memory_seconds", 3.50)
                )
                and new_h
                <= float(getattr(self.pit_fall_cfg, "crash_collapse_max_height_ratio", 0.58))
                * cand_ref_h
                and new_aspect >= 1.25
            )
            had_fall_onset = (
                cand_tr.verifying_post_impact
                or cand_tr.crash_collapse_onset_mono is not None
                or had_recent_high_speed_crash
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
            if (
                cand_tr.verifying_post_impact
                or cand_tr.crash_collapse_onset_mono is not None
            ):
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
            elif had_recent_high_speed_crash:
                # High-speed rider/runner vanished mid-crash blur and reappeared collapsed nearby
                spatial_ok = (
                    dy_down >= -0.15 * old_ref_scale
                    and dy_down <= 1.25 * old_ref_scale
                    and dx_abs <= 0.85 * old_ref_scale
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
            if inherited.verifying_post_impact or inherited.last_prob >= self.threshold:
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

    def _record_confirmed_fall(
        self, t_mono: float, cx: float, cy: float, ref_h: float, person_id: int
    ) -> None:
        """Record a confirmed fall location for Branch 4A split-box deduplication."""
        self._recent_confirmed_falls.append(
            (float(t_mono), float(cx), float(cy), float(max(ref_h, 24.0)), int(person_id))
        )

    def _has_nearby_confirmed_fall(
        self, cx: float, cy: float, ref_h: float, eff_mono: float
    ) -> bool:
        """Return True if a confirmed fall already fired within 1.5*ref_h in the last 6.0s."""
        for (ft, fx, fy, f_ref_h, _fpid) in self._recent_confirmed_falls:
            age = eff_mono - ft
            if 0.0 <= age <= 6.0:
                rad = 1.5 * max(float(ref_h), f_ref_h, 24.0)
                if float(np.hypot(cx - fx, cy - fy)) <= rad:
                    return True
        return False

    def _try_handoff_colocated_approach(
        self,
        track: PersonTrackState,
        raw_pid: int,
        bbox: np.ndarray,
        sample: FramePoseSample,
        dedup_indices: dict[int, tuple[int, FramePoseSample]],
        bboxes_xyxy: np.ndarray,
        eff_mono: float,
    ) -> None:
        """
        Co-Located Duplicate-Box Kinematic Handoff for Branch 4A:
        When ByteTrack emits a duplicate overlapping track box right next to an active
        high-speed track on the same frame (e.g., IoU >= 0.50, scale_ratio >= 0.75,
        median anchor joint dist <= 0.25*max_scale), copy ONLY kinematic approach state
        (`last_high_speed_mono`, `peak_approach_*`, `pre_crash_*`, and missing `ref_*_h_px`)
        — never `person_id`, `fall_confirmed`, or `samples`.
        """
        if (
            len(track.plunge_samples) > 0
            or sample.is_noisy_or_occluded
            or track.last_high_speed_mono > -1e8
        ):
            return
        cfg = self.pit_fall_cfg
        if not cfg.enabled or not getattr(cfg, "crash_collapse_enabled", True):
            return
        min_approach = float(getattr(cfg, "crash_collapse_min_approach_speed_h_s", 1.40))

        new_w = max(float(bbox[2] - bbox[0]), 1.0)
        new_h = max(float(bbox[3] - bbox[1]), 1.0)
        new_cx = 0.5 * float(bbox[0] + bbox[2])
        new_cy = 0.5 * float(bbox[1] + bbox[3])
        new_scale = max(new_w, new_h, 1.0)
        anchor_indices = np.array([0, 5, 6, 11, 12, 15, 16], dtype=np.int64)

        best_other: PersonTrackState | None = None
        best_iou = 0.0
        for other_rid, other_tr in self.tracks.items():
            if other_rid == raw_pid or other_tr is track or other_tr.fall_confirmed:
                continue
            if other_rid not in dedup_indices:
                continue
            if (
                other_tr.peak_approach_speed_h_s < min_approach
                or (eff_mono - other_tr.last_high_speed_mono) > 1.0
            ):
                continue

            o_idx, o_samp = dedup_indices[other_rid]
            other_bbox = np.asarray(bboxes_xyxy[o_idx], dtype=np.float32)
            other_w = max(float(other_bbox[2] - other_bbox[0]), 1.0)
            other_h = max(float(other_bbox[3] - other_bbox[1]), 1.0)
            other_scale = max(other_w, other_h, 1.0)
            max_scale = max(new_scale, other_scale, 1.0)
            scale_ratio = min(new_scale, other_scale) / max_scale
            if scale_ratio < 0.75:
                continue

            ix1 = max(float(bbox[0]), float(other_bbox[0]))
            iy1 = max(float(bbox[1]), float(other_bbox[1]))
            ix2 = min(float(bbox[2]), float(other_bbox[2]))
            iy2 = min(float(bbox[3]), float(other_bbox[3]))
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            union = max(new_w * new_h + other_w * other_h - inter, 1e-6)
            iou = inter / union
            if iou < 0.50:
                continue

            ref_samp = (
                o_samp if not o_samp.is_noisy_or_occluded else other_tr.last_valid_sample
            )
            if ref_samp is not None:
                both = sample.valid_mask & ref_samp.valid_mask
                anc = both[anchor_indices]
                if int(anc.sum()) >= 2:
                    idx_u = anchor_indices[anc]
                    med_dist = float(
                        np.median(
                            np.linalg.norm(
                                sample.kpts_px[idx_u, :2] - ref_samp.kpts_px[idx_u, :2],
                                axis=-1,
                            )
                            / max_scale
                        )
                    )
                    if med_dist > 0.25:
                        continue
                elif int(both.sum()) >= 3:
                    med_dist = float(
                        np.median(
                            np.linalg.norm(
                                sample.kpts_px[both, :2] - ref_samp.kpts_px[both, :2],
                                axis=-1,
                            )
                            / max_scale
                        )
                    )
                    if med_dist > 0.25:
                        continue
                else:
                    other_cx = 0.5 * float(other_bbox[0] + other_bbox[2])
                    other_cy = 0.5 * float(other_bbox[1] + other_bbox[3])
                    if float(np.hypot(new_cx - other_cx, new_cy - other_cy)) / max_scale > 0.20:
                        continue

            if iou > best_iou:
                best_iou = iou
                best_other = other_tr

        if best_other is None:
            return

        track.last_high_speed_mono = best_other.last_high_speed_mono
        track.peak_approach_speed_h_s = best_other.peak_approach_speed_h_s
        track.peak_approach_speed_px_s = best_other.peak_approach_speed_px_s
        track.peak_approach_vec_xy = best_other.peak_approach_vec_xy
        track.pre_crash_upper_y = best_other.pre_crash_upper_y
        track.pre_crash_bot_y = best_other.pre_crash_bot_y
        track.pre_crash_ref_h_px = best_other.pre_crash_ref_h_px
        track.calm_upright_streak_s = 0.0
        if track.ref_standing_h_px is None and best_other.ref_standing_h_px is not None:
            track.ref_standing_h_px = best_other.ref_standing_h_px
        if track.ref_upper_h_px is None and best_other.ref_upper_h_px is not None:
            track.ref_upper_h_px = best_other.ref_upper_h_px
        if track.initial_ref_h_px is None and best_other.initial_ref_h_px is not None:
            track.initial_ref_h_px = best_other.initial_ref_h_px

    def _update_approach_kinematics(
        self,
        track: PersonTrackState,
        sample: FramePoseSample,
        bbox: np.ndarray,
        eff_mono: float,
    ) -> None:
        """
        Update high-energy approach velocity memory, depth-matched pre-crash anchors,
        and the calm upright reset lock on every valid frame (including active riders).
        """
        if sample.is_noisy_or_occluded or not track.plunge_samples:
            return
        cfg = self.pit_fall_cfg
        if not cfg.enabled or not getattr(cfg, "crash_collapse_enabled", True):
            return

        pts = track.plunge_samples
        curr = pts[-1]
        is_horiz = self._is_horizontal_posture(sample, track)

        dt_since_last = (
            float(np.clip(eff_mono - track.last_approach_update_mono, 0.0, 0.50))
            if track.last_approach_update_mono is not None
            else 0.0
        )
        track.last_approach_update_mono = eff_mono

        min_approach = float(getattr(cfg, "crash_collapse_min_approach_speed_h_s", 1.40))
        approach_mem_s = float(getattr(cfg, "crash_collapse_approach_memory_seconds", 3.50))
        calm_reset_s = float(getattr(cfg, "crash_collapse_calm_reset_seconds", 0.45))
        calm_speed_cap = float(getattr(cfg, "crash_collapse_max_ground_speed_h_s", 0.65))

        # 1. Refresh depth-matched upright anchors so perspective changes (receding/approaching
        #    camera, leaning cyclists/riders, and post-pole-occlusion depth shifts) are always
        #    referenced at impact depth, while ignoring leg-clipped frames & in-place crouches.
        non_collapsed = (
            not is_horiz
            and sample.aspect < 1.15
            and (not sample.torso_ok or sample.torso_angle < 0.72)
        )
        strict_upright_pose = (
            not is_horiz
            and (not sample.torso_ok or sample.torso_angle < 0.45)
            and sample.aspect < 0.85
        )
        clean_anchor_pose = (
            not is_horiz
            and (not sample.torso_ok or sample.torso_angle < 0.60)
            and sample.aspect < 1.15
        )
        crouching_in_place = (
            track.pre_crash_ref_h_px is not None
            and track.pre_crash_ref_h_px > 20.0
            and track.pre_crash_upper_y is not None
            and curr.upper_y > track.pre_crash_upper_y + 0.12 * track.pre_crash_ref_h_px
            and sample.h_px < 0.90 * track.pre_crash_ref_h_px
            and (
                track.pre_crash_bot_y is None
                or abs(curr.bot_y - track.pre_crash_bot_y) <= 0.12 * track.pre_crash_ref_h_px
            )
        )
        depth_moved_away = (
            track.pre_crash_ref_h_px is not None
            and track.pre_crash_ref_h_px > 20.0
            and curr.valid_lower_count >= 2
            and sample.leg_ok
            and sample.leg_angle < 0.55
            and sample.leg_dy_ratio >= 0.35
            and (
                (
                    track.pre_crash_upper_y is not None
                    and curr.upper_y <= track.pre_crash_upper_y + 0.10 * track.pre_crash_ref_h_px
                )
                or (
                    track.pre_crash_bot_y is not None
                    and abs(curr.bot_y - track.pre_crash_bot_y) > 0.15 * track.pre_crash_ref_h_px
                )
            )
        )
        is_upright_anchor = (
            (strict_upright_pose or (clean_anchor_pose and not crouching_in_place))
            and (
                track.pre_crash_ref_h_px is None
                or track.pre_crash_ref_h_px <= 20.0
                or sample.h_px > 0.75 * track.pre_crash_ref_h_px
                or depth_moved_away
            )
        )
        if is_upright_anchor and sample.h_px >= 20.0:
            if track.pre_crash_ref_h_px is None:
                track.pre_crash_ref_h_px = float(sample.h_px)
            elif (
                curr.valid_lower_count >= 1
                or sample.h_px >= 0.85 * track.pre_crash_ref_h_px
                or depth_moved_away
            ):
                track.pre_crash_ref_h_px = (
                    0.65 * track.pre_crash_ref_h_px + 0.35 * float(sample.h_px)
                )
            if track.pre_crash_upper_y is None:
                track.pre_crash_upper_y = float(curr.upper_y)
            else:
                track.pre_crash_upper_y = (
                    0.40 * track.pre_crash_upper_y + 0.60 * float(curr.upper_y)
                )
            if track.pre_crash_bot_y is None:
                track.pre_crash_bot_y = float(curr.bot_y)
            elif curr.valid_lower_count >= 2:
                track.pre_crash_bot_y = (
                    0.40 * track.pre_crash_bot_y + 0.60 * float(curr.bot_y)
                )
        elif non_collapsed and track.pre_crash_upper_y is None and sample.h_px >= 20.0:
            track.pre_crash_upper_y = float(curr.upper_y)
            track.pre_crash_bot_y = float(curr.bot_y)
            track.pre_crash_ref_h_px = float(sample.h_px)

        # 2. Short-window instantaneous speed (>= 0.065s spans >= 2 distinct real frames
        #    even on 60 FPS duplicate-frame recordings) for immediate stop/calm detection.
        inst_speed_ok = False
        inst_speed_h_s = 0.0
        p_short: PlungePoint | None = None
        for idx_s in range(len(pts) - 2, -1, -1):
            dt_s = curr.t_mono - pts[idx_s].t_mono
            if dt_s >= 0.065:
                if dt_s <= 0.45:
                    p_short = pts[idx_s]
                break
        if p_short is not None:
            dt_s = max(curr.t_mono - p_short.t_mono, 1e-3)
            ivx = (curr.cx - p_short.cx) / dt_s
            ivy = (curr.upper_y - p_short.upper_y) / dt_s
            ref_h_short = max(
                track.pre_crash_ref_h_px or 0.0,
                track.ref_standing_h_px or 0.0,
                track.ref_upper_h_px or 0.0,
                curr.h_px,
                20.0,
            )
            inst_speed_h_s = float(np.hypot(ivx, ivy)) / ref_h_short
            inst_speed_ok = True

        # 3. Contiguous non-collapsed, steady-posture locomotion velocity over 0.18..0.65s
        #    (>= 3 points) using unoccluded (cx, upper_y) anchors.
        #    Stopping at any collapsed/tilted frame AND requiring steady torso orientation
        #    (`torso_span <= 0.35 rad`) and non-collapsing height guarantees 1-frame sleeper
        #    glitches, bed roll-overs, pushing halfway up off a pillow, and stationary
        #    in-place falls NEVER fabricate high-speed approach energy!
        def _is_clean_approach_pt(pt: PlungePoint) -> bool:
            return pt.aspect < 1.15 and (not pt.torso_ok or pt.torso_angle < 0.60)

        approach_non_collapsed = (not is_horiz) and _is_clean_approach_pt(curr)
        start_idx = len(pts) - 1
        if approach_non_collapsed:
            while start_idx > 0:
                prev_p = pts[start_idx - 1]
                if not _is_clean_approach_pt(prev_p):
                    break
                if (curr.t_mono - prev_p.t_mono) > 0.65:
                    break
                if (pts[start_idx].t_mono - prev_p.t_mono) > 0.45:
                    break
                start_idx -= 1
        win = (
            [pts[k] for k in range(start_idx, len(pts))]
            if approach_non_collapsed
            else []
        )
        dt_span = float(curr.t_mono - win[0].t_mono) if len(win) >= 2 else 0.0

        if approach_non_collapsed and len(win) >= 3 and dt_span >= 0.18:
            ta_vals = [p.torso_angle for p in win if p.torso_ok]
            torso_span = (max(ta_vals) - min(ta_vals)) if len(ta_vals) >= 2 else 0.0
            is_in_place_collapse = (
                curr.upper_y > win[0].upper_y
                and curr.h_px < 0.85 * max(win[0].h_px, 1.0)
                and abs(curr.cx - win[0].cx) < 0.35 * max(win[0].h_px, 20.0)
            )
            if torso_span <= 0.35 and not is_in_place_collapse:
                vx_px_s = float(curr.cx - win[0].cx) / dt_span
                vy_px_s = float(curr.upper_y - win[0].upper_y) / dt_span
                speed_px_s = float(np.hypot(vx_px_s, vy_px_s))
                med_h = float(np.median([p.h_px for p in win]))
                if curr.valid_lower_count >= 2:
                    local_ref_h = max(med_h, 20.0)
                else:
                    local_ref_h = max(
                        med_h,
                        track.pre_crash_ref_h_px or 0.0,
                        track.ref_standing_h_px or 0.0,
                        20.0,
                    )
                approach_speed_h_s = speed_px_s / local_ref_h

                # Require instantaneous motion as well so a rider who just stopped does not
                # keep extending `last_high_speed_mono` via trailing window lag.
                if approach_speed_h_s >= min_approach and (
                    not inst_speed_ok or inst_speed_h_s >= 0.55 * min_approach
                ):
                    if (eff_mono - track.last_high_speed_mono) > approach_mem_s:
                        track.peak_approach_speed_h_s = 0.0
                        track.peak_approach_speed_px_s = 0.0
                    track.last_high_speed_mono = eff_mono
                    track.calm_upright_streak_s = 0.0
                    if approach_speed_h_s >= track.peak_approach_speed_h_s:
                        track.peak_approach_speed_h_s = approach_speed_h_s
                        track.peak_approach_speed_px_s = speed_px_s
                    track.peak_approach_vec_xy = (vx_px_s, vy_px_s)

        # 4. Calm Upright Reset Lock: if the person settles upright at low speed for >= 0.45s
        #    (e.g., parks scooter, pauses, then crouches behind front wheel to check a tire),
        #    completely wipe high-speed approach memory and any pending onset!
        ref_h_chk = (
            track.pre_crash_ref_h_px
            or track.ref_standing_h_px
            or track.ref_upper_h_px
            or track.initial_ref_h_px
        )
        is_upright_tall = (
            not is_horiz
            and (not sample.torso_ok or sample.torso_angle < 0.45)
            and (
                ref_h_chk is None
                or ref_h_chk <= 20.0
                or sample.h_px > 0.75 * ref_h_chk
                or (
                    curr.valid_lower_count >= 2
                    and sample.leg_ok
                    and sample.leg_angle < 0.40
                    and sample.leg_dy_ratio >= 0.42
                    and sample.aspect < 0.75
                    and (
                        track.pre_crash_bot_y is None
                        or abs(curr.bot_y - track.pre_crash_bot_y) > 0.15 * ref_h_chk
                    )
                )
            )
        )
        if is_upright_tall and inst_speed_ok and inst_speed_h_s < calm_speed_cap:
            track.calm_upright_streak_s += dt_since_last
            if track.calm_upright_streak_s >= calm_reset_s:
                track.last_high_speed_mono = -1e9
                track.peak_approach_speed_h_s = 0.0
                track.peak_approach_speed_px_s = 0.0
                track.peak_approach_vec_xy = (0.0, 0.0)
                track.pre_crash_upper_y = None
                track.pre_crash_bot_y = None
                track.pre_crash_ref_h_px = None
                track.crash_collapse_onset_mono = None
                track.crash_collapse_hits = 0
                track.crash_collapse_last_bbox = None
                track.crash_collapse_reason = ""
        else:
            track.calm_upright_streak_s = 0.0

    def _evaluate_crash_collapse(
        self,
        track: PersonTrackState,
        sample: FramePoseSample,
        bbox: np.ndarray,
        eff_mono: float,
        now_wall: float,
        raw_mono: float | None = None,
    ) -> FallConfirmationEvent | None:
        """
        Branch 4A: Camera-angle-invariant High-Energy Crash-to-Ground Collapse detector.
        Enforces 6 simultaneous physical anti-FP gates:
          1. Instant reset on upright recovery
          2. Recent high-energy approach (>= 1.40 H/s within 3.50s, wiped by 0.45s calm stop)
          3. Forward kinetic arrest or direction rebound along approach vector
          4. Ground-collapsed geometry (h <= 0.58H, aspect >= 1.35, torso >= 0.90 rad,
             anti-plank + anti-upright-legs / vertical-thighs / vertical-shins guards)
          5. Genuine downward head plunge (`upper_y` drop >= 0.25H with horizontal legs >= 0.90 rad,
             or >= 0.35H + ground-plane `bot_y` + severe tilt when legs are occluded)
          6. Sustained collapse persistence (>= 0.75s, >= 2 hits, ground rest speed check,
             and split-box nearby-confirmed-fall deduplication).
        """
        cfg = self.pit_fall_cfg
        if (
            not cfg.enabled
            or not getattr(cfg, "crash_collapse_enabled", True)
            or track.fall_confirmed
            or sample.is_noisy_or_occluded
            or not track.plunge_samples
        ):
            return None

        ref_h = (
            track.pre_crash_ref_h_px
            or track.ref_standing_h_px
            or track.ref_upper_h_px
            or track.initial_ref_h_px
        )

        # Gate 1: Instant reset on upright recovery (blocks trip-and-bounce-back FPs)
        is_upright_now = self._is_upright_posture(sample, track) or (
            ref_h is not None
            and ref_h > 20.0
            and sample.h_px >= 0.72 * ref_h
            and sample.torso_ok
            and sample.torso_angle < 0.60
        )
        if is_upright_now:
            track.crash_collapse_onset_mono = None
            track.crash_collapse_hits = 0
            track.crash_collapse_last_bbox = None
            track.crash_collapse_reason = ""
            return None

        # Gate 2: Recent high-energy approach memory
        min_approach = float(getattr(cfg, "crash_collapse_min_approach_speed_h_s", 1.40))
        approach_mem_s = float(getattr(cfg, "crash_collapse_approach_memory_seconds", 3.50))
        has_recent_approach = track.peak_approach_speed_h_s >= min_approach and (
            (eff_mono - track.last_high_speed_mono) <= approach_mem_s
            or (
                track.crash_collapse_onset_mono is not None
                and (eff_mono - track.crash_collapse_onset_mono) <= 4.0
            )
        )
        if not has_recent_approach:
            track.crash_collapse_onset_mono = None
            track.crash_collapse_hits = 0
            track.crash_collapse_last_bbox = None
            track.crash_collapse_reason = ""
            return None

        if ref_h is None or ref_h < 24.0 or sample.is_plank_arm_propped:
            return None

        # Gate 3: Forward kinetic arrest / direction rebound along approach vector
        pts = track.plunge_samples
        curr = pts[-1]
        p_prev: PlungePoint | None = None
        for idx_p in range(len(pts) - 2, -1, -1):
            if (curr.t_mono - pts[idx_p].t_mono) >= 0.065:
                p_prev = pts[idx_p]
                break
        if p_prev is None and len(pts) >= 2 and (curr.t_mono - pts[0].t_mono) >= 0.02:
            p_prev = pts[0]
        if p_prev is None:
            return None

        dt_v = max(curr.t_mono - p_prev.t_mono, 1e-3)
        avx, avy = track.peak_approach_vec_xy
        anorm = float(np.hypot(avx, avy))
        if anorm <= 1e-6 or track.peak_approach_speed_px_s <= 1e-6:
            return None
        ux, uy = avx / anorm, avy / anorm
        curr_vx = (curr.cx - p_prev.cx) / dt_v
        curr_vy = (curr.upper_y - p_prev.upper_y) / dt_v
        v_fwd_px_s = curr_vx * ux + curr_vy * uy
        curr_speed_px_s = float(np.hypot(curr_vx, curr_vy))

        max_post_ratio = float(getattr(cfg, "crash_collapse_max_post_speed_ratio", 0.45))
        ref_peak_px_s = min(
            track.peak_approach_speed_px_s,
            track.peak_approach_speed_h_s * ref_h,
        )
        if v_fwd_px_s > max_post_ratio * max(ref_peak_px_s, 1e-6):
            return None

        # Gate 4: Ground-collapsed geometry + Anti-ADL lower-body guards
        max_h_ratio = float(getattr(cfg, "crash_collapse_max_height_ratio", 0.58))
        min_aspect = float(getattr(cfg, "crash_collapse_min_aspect", 1.35))
        min_torso = float(getattr(cfg, "crash_collapse_min_torso_rad", 0.90))
        min_leg = float(getattr(cfg, "crash_collapse_min_leg_rad", 0.90))

        h_ratio = sample.h_px / ref_h
        if (
            h_ratio > max_h_ratio
            or sample.aspect < min_aspect
            or not sample.torso_ok
            or sample.torso_angle < min_torso
        ):
            return None

        adl_cfg = self.anti_adl_cfg
        upright_legs = (
            sample.leg_ok
            and sample.leg_angle < adl_cfg.upright_leg_block_rad
            and sample.leg_dy_ratio >= adl_cfg.upright_leg_min_dy_ratio
            and sample.leg_dy_scale_ratio >= 0.38
        )
        vertical_thighs = (
            sample.thigh_ok
            and sample.thigh_angle < 0.55
            and sample.thigh_dy_ratio >= 0.35
            and sample.thigh_dy_scale_ratio >= 0.25
        )
        vertical_shins = (
            sample.shin_ok
            and sample.shin_angle < 0.55
            and sample.shin_dy_ratio >= 0.48
            and sample.shin_dy_scale_ratio >= 0.35
        )
        if upright_legs or vertical_thighs or vertical_shins:
            return None

        # Gate 5: Genuine downward head/shoulder plunge + anti-wheel/car leg-occlusion lock
        if track.pre_crash_upper_y is None:
            return None
        head_drop_norm = (curr.upper_y - track.pre_crash_upper_y) / ref_h
        min_head_drop = float(getattr(cfg, "crash_collapse_min_head_drop_ratio", 0.25))
        occ_min_head_drop = float(
            getattr(cfg, "crash_collapse_occluded_leg_min_head_drop_ratio", 0.35)
        )
        if sample.leg_ok:
            if sample.leg_angle < min_leg or head_drop_norm < min_head_drop:
                return None
        else:
            if track.pre_crash_bot_y is None:
                return None
            if head_drop_norm < occ_min_head_drop:
                return None
            if curr.bot_y < (track.pre_crash_bot_y - 0.25 * ref_h):
                return None
            if not (
                sample.torso_angle >= 1.05
                or (sample.head_sh_ok and sample.head_sh_angle >= 0.90)
            ):
                return None

        # Gate 6: Sustained ground persistence + ground rest speed + split-box dedup
        if track.crash_collapse_onset_mono is None:
            track.crash_collapse_onset_mono = eff_mono
            track.crash_collapse_hits = 1
            track.crash_collapse_last_bbox = bbox.copy()
            track.crash_collapse_reason = (
                f"High-energy crash collapse (v={track.peak_approach_speed_h_s:.1f}H/s, "
                f"h={h_ratio:.2f}H, drop={head_drop_norm:.2f}H)"
            )
            return None

        track.crash_collapse_hits += 1
        track.crash_collapse_last_bbox = bbox.copy()
        elapsed_s = eff_mono - track.crash_collapse_onset_mono
        sustain_s = float(getattr(cfg, "crash_collapse_sustain_seconds", 0.75))
        max_ground_speed = float(getattr(cfg, "crash_collapse_max_ground_speed_h_s", 0.65))
        curr_speed_h_s = curr_speed_px_s / ref_h
        ground_speed_cap = max(
            max_ground_speed, max_post_ratio * track.peak_approach_speed_h_s
        )
        if (
            elapsed_s < sustain_s
            or track.crash_collapse_hits < 2
            or curr_speed_h_s > ground_speed_cap
        ):
            return None

        if self._has_nearby_confirmed_fall(curr.cx, curr.cy, ref_h, eff_mono):
            track.crash_collapse_onset_mono = None
            track.crash_collapse_hits = 0
            track.crash_collapse_last_bbox = None
            track.crash_collapse_reason = ""
            return None

        reason = (
            f"High-energy crash collapse (v={track.peak_approach_speed_h_s:.1f}H/s, "
            f"h={h_ratio:.2f}H, sustain={elapsed_s:.2f}s)"
        )
        conf_score = float(
            np.clip(max(track.peak_event_prob, track.last_prob, 0.86), 0.78, 0.96)
        )
        track.fall_confirmed = True
        track.fall_confirmed_time = eff_mono
        track.verifying_post_impact = False
        track.recovery_upright_streak = 0
        track.peak_event_prob = max(track.peak_event_prob, conf_score)
        track.status = PersonStatus.FALL_CONFIRMED
        track.detail_note = f"conf={conf_score:.2f}"
        track.crash_collapse_reason = reason
        self._record_confirmed_fall(eff_mono, curr.cx, curr.cy, ref_h, track.person_id)

        kin = track.last_kinematics or WindowKinematics(
            max_core_velocity=float(track.peak_approach_speed_h_s / 15.0),
            max_downward_velocity=float(
                max(0.0, head_drop_norm) / max(elapsed_s, 0.1) / 15.0
            ),
            max_torso_angle_rate=0.0,
            max_raw_aspect_rate=0.0,
            max_damped_aspect_rate=0.0,
            curr_aspect=sample.aspect,
            curr_torso_angle=sample.torso_angle,
            curr_torso_dy=sample.torso_dy,
            curr_torso_ok=sample.torso_ok,
            curr_h_px=sample.h_px,
        )
        onset_raw_4a = self._eff_to_raw_mono(
            float(track.crash_collapse_onset_mono),
            eff_mono,
            eff_mono if raw_mono is None else raw_mono,
        )
        return FallConfirmationEvent(
            person_id=track.person_id,
            confidence=conf_score,
            peak_confidence=conf_score,
            timestamp_wall=now_wall,
            kinematics=kin,
            event_type="FALL",
            onset_mono=onset_raw_4a,
            last_bbox_xyxy=bbox.copy(),
            reason=reason,
        )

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

    def _has_far_side_reemergence(
        self,
        static_veh: Any,
        track: PersonTrackState,
        last_p: PlungePoint,
        ref_h: float,
        vx_px_s: float,
        vy_px_s: float,
        active_upright_centers: list[tuple[float, float, float]],
    ) -> bool:
        """
        Anti-Pass-Behind Guard for Sub-Branch 3B: return True if any upright person is
        currently active or appeared AFTER `track.last_seen_time + 0.10` on/around the
        static vehicle or along the forward travel ray past it (blocking false alarms
        when a scooter or pedestrian passes behind a parked car and exits the far side).
        """
        vcx, vcy = static_veh.center
        vscale = max(float(static_veh.scale_px), 1.0)
        t_cutoff = track.last_seen_time + 0.10

        def _matches_exit_zone(ucx: float, ucy: float) -> bool:
            # 1. Tightly overlapping the static vehicle or standing right at the vanish point
            if static_veh.contains_point(ucx, ucy, pad_px=0.20 * vscale):
                return True
            if float(np.hypot(ucx - last_p.cx, ucy - last_p.cy)) <= 0.75 * ref_h:
                return True
            # 2. Forward of the vanish point near/around the vehicle (0.65 * scale)
            proj_from_last = (ucx - last_p.cx) * vx_px_s + (ucy - last_p.cy) * vy_px_s
            if proj_from_last > 0.0 and static_veh.contains_point(
                ucx, ucy, pad_px=0.65 * vscale
            ):
                return True
            # 3. Along the forward travel ray past the vehicle center (within 1.5 * scale)
            proj_past_veh = (ucx - vcx) * vx_px_s + (ucy - vcy) * vy_px_s
            if (
                proj_past_veh > 0.0
                and float(np.hypot(ucx - vcx, ucy - vcy)) <= 1.5 * vscale
            ):
                return True
            return False

        for (ucx, ucy, _uscale) in active_upright_centers:
            if _matches_exit_zone(ucx, ucy):
                return True

        for (t_app, ucx, ucy, _uscale, pid_app) in self._recent_upright_appearances:
            if t_app >= t_cutoff and pid_app != track.person_id:
                if _matches_exit_zone(ucx, ucy):
                    return True

        return False

    @staticmethod
    def _smooth_plunge_series(
        values: list[float], timestamps: list[float]
    ) -> list[float]:
        """
        Zero-latency 3-point median smoother for Branch 2 (`PIT_FALL`) trajectory series.
        Eliminates single-frame YOLO pose/bbox glitches at interior points and both
        endpoints while preserving genuine monotonic/accelerating plunges (including
        duplicate-frame 10->30/60 FPS CCTV recordings via a 0.35s trend lookback).
        """
        n = len(values)
        if n < 3:
            return list(values)
        sm = list(values)
        for i in range(1, n - 1):
            sm[i] = float(np.median((values[i - 1], values[i], values[i + 1])))

        # Endpoint 0: preserve real plunge start; clamp isolated 1-frame spike at index 0
        step_start = sm[1] - values[0]
        if n == 3:
            trend_start = values[2] - sm[1]
        else:
            next_idx = 2
            while next_idx + 1 <= n - 2 and (timestamps[next_idx + 1] - timestamps[1]) <= 0.35:
                next_idx += 1
            if step_start > 0.0:
                trend_start = max(sm[1 : next_idx + 1]) - sm[1]
            elif step_start < 0.0:
                trend_start = min(sm[1 : next_idx + 1]) - sm[1]
            else:
                trend_start = 0.0
        same_start = (trend_start > 0.0 and step_start > 0.0) or (
            trend_start < 0.0 and step_start < 0.0
        )
        if not (same_start and abs(trend_start) >= 0.15 * abs(step_start)):
            sm[0] = float(np.median((values[0], values[1], values[2])))

        # Endpoint n-1: preserve real plunge end; clamp isolated 1-frame spike at index n-1
        step_end = values[n - 1] - sm[n - 2]
        if n == 3:
            trend_end = sm[1] - values[0]
        else:
            prev_idx = n - 3
            while prev_idx - 1 >= 1 and (timestamps[n - 2] - timestamps[prev_idx - 1]) <= 0.35:
                prev_idx -= 1
            if step_end > 0.0:
                trend_end = sm[n - 2] - min(sm[prev_idx : n - 1])
            elif step_end < 0.0:
                trend_end = sm[n - 2] - max(sm[prev_idx : n - 1])
            else:
                trend_end = 0.0
        same_end = (trend_end > 0.0 and step_end > 0.0) or (
            trend_end < 0.0 and step_end < 0.0
        )
        if not (same_end and abs(trend_end) >= 0.15 * abs(step_end)):
            sm[n - 1] = float(np.median((values[n - 3], values[n - 2], values[n - 1])))

        return sm

    def _evaluate_vanished_tracks(
        self,
        active_raw_ids: set[int],
        active_upright_centers: list[tuple[float, float, float]],
        eff_mono: float,
        now_wall: float,
        frame_shape: tuple[int, int] | None,
        scene_guard: Any | None,
        roi_manager: Any | None,
        raw_mono: float | None = None,
    ) -> list[FallConfirmationEvent]:
        """
        Inspect absent (vanished) tracks for:
          - Branch 2 (`PIT_FALL`): rapid vertical plunge or bottom-up sink (even before Warmup=8!)
          - Branch 3A (`OCCLUDED_FALL`): severe fall onset disappearing behind/under a static car or table
          - Branch 3B (`OCCLUDED_FALL`): high-speed non-braking impact vanishing behind a static vehicle
            past expected car transit time with zero far-side re-emergence
        Protected by 5 anti-FP guards: border exit, safe_exit ROI, moving vehicle occlusion,
        slow horizontal boarding into a parked car's upper cabin, and far-side re-emergence.
        """
        cfg = self.pit_fall_cfg
        if not cfg.enabled:
            return []

        emitted: list[FallConfirmationEvent] = []
        for raw_id, track in list(self.tracks.items()):
            if raw_id in active_raw_ids or track.fall_confirmed or track.pit_fall_evaluated:
                continue
            has_crash_onset = track.crash_collapse_onset_mono is not None
            if track.last_bbox_xyxy is None or len(track.plunge_samples) < 2:
                continue
            if len(track.plunge_samples) < cfg.min_samples_for_plunge and not has_crash_onset:
                continue

            vanish_dt = eff_mono - track.last_seen_time
            min_vanish_gate = min(
                cfg.vanish_confirm_seconds,
                cfg.hazard_vanish_confirm_seconds,
                0.75
                if (has_crash_onset and getattr(cfg, "crash_collapse_enabled", True))
                else cfg.vanish_confirm_seconds,
            )
            if vanish_dt < min_vanish_gate:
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
            if len(win) < 2:
                continue
            has_plunge_win = len(win) >= cfg.min_samples_for_plunge
            if not has_plunge_win and not has_crash_onset:
                continue

            first_p = win[0]
            win_ts = [p.t_mono for p in win]
            sm_upper_y = self._smooth_plunge_series([p.upper_y for p in win], win_ts)
            sm_top_y = self._smooth_plunge_series([p.top_y for p in win], win_ts)
            sm_bot_y = self._smooth_plunge_series([p.bot_y for p in win], win_ts)
            sm_h = self._smooth_plunge_series([p.h_px for p in win], win_ts)

            ref_h = max(
                track.ref_standing_h_px or 0.0,
                track.ref_upper_h_px or 0.0,
                track.initial_ref_h_px or 0.0,
                max(sm_h),
                20.0,
            )

            dy_head = (sm_upper_y[-1] - sm_upper_y[0]) / ref_h
            dx_net = abs(last_p.cx - first_p.cx) / ref_h
            raw_dt_span = float(last_p.t_mono - first_p.t_mono)
            dt_span = max(raw_dt_span, 0.05)

            # Trajectory approach velocity & final-segment tail speed (robust to 60 FPS duplicates).
            # Use unoccluded `upper_y` (head/shoulders) instead of bbox midpoint `cy` for vertical
            # velocity so bottom-up leg clipping behind a parked car cannot inject phantom upward
            # velocity and inflate `tail_speed / approach_speed` on a braking/parking rider.
            vx_px_s = float(last_p.cx - first_p.cx) / dt_span
            vy_px_s = float(last_p.upper_y - first_p.upper_y) / dt_span
            speed_px_s = float(np.hypot(vx_px_s, vy_px_s))
            approach_speed = speed_px_s / ref_h

            tail_window_s = max(0.05, 0.35 * raw_dt_span)
            tail_idx = len(win) - 1
            while tail_idx > 0 and (
                (last_p.t_mono - win[tail_idx].t_mono) < tail_window_s
                or (len(win) - tail_idx) < 3
            ):
                tail_idx -= 1
            tail_dt = float(last_p.t_mono - win[tail_idx].t_mono)
            if tail_dt >= 0.05:
                tail_vx_px_s = float(last_p.cx - win[tail_idx].cx) / tail_dt
                tail_vy_px_s = float(last_p.upper_y - win[tail_idx].upper_y) / tail_dt
                tail_speed_px_s = float(np.hypot(tail_vx_px_s, tail_vy_px_s))
                if speed_px_s > 1e-6:
                    tail_forward_px_s = max(
                        0.0,
                        (tail_vx_px_s * vx_px_s + tail_vy_px_s * vy_px_s) / speed_px_s,
                    )
                else:
                    tail_forward_px_s = 0.0
                tail_speed = tail_forward_px_s / ref_h
            else:
                tail_speed_px_s = 0.0
                tail_speed = 0.0

            # Peak downward velocity (body-heights / second) across smoothed trajectory pairs
            peak_vy = dy_head / dt_span
            for j in range(1, len(win)):
                dt_j = win[j].t_mono - win[j - 1].t_mono
                if dt_j > 0.01:
                    vy_j = ((sm_upper_y[j] - sm_upper_y[j - 1]) / ref_h) / dt_j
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
            ext_now_mono = eff_mono if raw_mono is None else raw_mono
            ext_vanish_mono = self._eff_to_raw_mono(
                track.last_seen_time, eff_mono, ext_now_mono
            )
            if scene_guard is not None and scene_guard.is_occluded_by_moving_vehicle(
                last_p.bbox_xyxy, ext_vanish_mono, ext_now_mono
            ):
                track.pit_fall_evaluated = True
                continue
            if scene_guard is not None:
                try:
                    is_boarding = scene_guard.is_boarding_parked_vehicle(
                        last_p.bbox_xyxy,
                        last_p.upper_y,
                        dy_head,
                        dx_net,
                        approach_speed_norm=approach_speed,
                    )
                except TypeError:
                    is_boarding = scene_guard.is_boarding_parked_vehicle(
                        last_p.bbox_xyxy, last_p.upper_y, dy_head, dx_net
                    )
                if is_boarding:
                    track.pit_fall_evaluated = True
                    continue

            # If an upright person is standing right on the vanish spot now — or stood
            # upright right on the vanish spot after this track vanished (and later walked
            # away) — the person recovered/reappeared under a new ID rather than staying lost.
            reappeared_upright_nearby = any(
                float(np.hypot(ucx - last_p.cx, ucy - last_p.cy)) <= 0.55 * max(ref_h, uscale)
                for (ucx, ucy, uscale) in active_upright_centers
            ) or any(
                (t_app >= track.last_seen_time + 0.10)
                and pid_app != track.person_id
                and float(np.hypot(ucx - last_p.cx, ucy - last_p.cy)) <= 0.55 * max(ref_h, uscale)
                for (t_app, ucx, ucy, uscale, pid_app) in self._recent_upright_appearances
            )
            if reappeared_upright_nearby:
                continue

            # --- Branch 2: PIT_FALL (Vertical Free-Fall, Bottom-Up Sink, or Rim-Clipped Sewer Sink) ---
            # When a pedestrian walks away from the camera before stepping into a manhole/pit,
            # `win[0]` still reflects walking-away upward drift (`upper_y` rising) and a larger
            # closer-to-camera `ref_h`. Anchor pit-plunge geometry at the actual pre-plunge apex
            # on the glitch-smoothed `sm_upper_y` series (breaking ties/flat plateaus toward the
            # latest pre-plunge index so prior lateral walking never inflates `pit_dx_net`) and
            # normalize by the smoothed local height at the pit.
            pit_apex_idx = 0
            if len(win) >= 3:
                valid_apex_indices = [
                    i
                    for i in range(len(win) - 2)
                    if (last_p.t_mono - win[i].t_mono) >= 0.08
                ]
                if valid_apex_indices:
                    min_sm_y = min(sm_upper_y[i] for i in valid_apex_indices)
                    apex_tol = 0.01 * max(max(sm_h), 20.0)
                    plateau_indices = [
                        i
                        for i in valid_apex_indices
                        if (sm_upper_y[i] - min_sm_y) <= apex_tol
                    ]
                    pit_apex_idx = (
                        max(plateau_indices)
                        if plateau_indices
                        else min(valid_apex_indices, key=lambda i: (sm_upper_y[i], -i))
                    )
            pit_win = win[pit_apex_idx:]
            apex_p = pit_win[0]
            local_pit_ref_h = max(max(sm_h[pit_apex_idx:]), 20.0)
            pit_dt = max(float(last_p.t_mono - apex_p.t_mono), 0.05)
            pit_dy_head = (sm_upper_y[-1] - sm_upper_y[pit_apex_idx]) / local_pit_ref_h
            pit_dy_top = (sm_top_y[-1] - sm_top_y[pit_apex_idx]) / local_pit_ref_h
            pit_dx_net = abs(last_p.cx - apex_p.cx) / local_pit_ref_h
            pit_h_shrink = (local_pit_ref_h - sm_h[-1]) / local_pit_ref_h
            pit_bot_drift = abs(sm_bot_y[-1] - sm_bot_y[pit_apex_idx]) / local_pit_ref_h

            pit_peak_vy = pit_dy_head / pit_dt
            for j in range(1, len(pit_win)):
                dt_j = pit_win[j].t_mono - pit_win[j - 1].t_mono
                if dt_j > 0.01:
                    vy_j = (
                        (sm_upper_y[pit_apex_idx + j] - sm_upper_y[pit_apex_idx + j - 1])
                        / local_pit_ref_h
                    ) / dt_j
                    if vy_j > pit_peak_vy:
                        pit_peak_vy = vy_j

            pit_hip_pts = [p for p in pit_win if p.hip_y is not None]
            pit_dy_hip = (
                ((pit_hip_pts[-1].hip_y - pit_hip_pts[0].hip_y) / local_pit_ref_h)
                if len(pit_hip_pts) >= 2
                and pit_hip_pts[0].hip_y is not None
                and pit_hip_pts[-1].hip_y is not None
                else 0.0
            )
            pit_ank_pts = [p for p in pit_win if p.ankle_y is not None]
            pit_dy_ankle = (
                ((pit_ank_pts[-1].ankle_y - pit_ank_pts[0].ankle_y) / local_pit_ref_h)
                if len(pit_ank_pts) >= 2
                and pit_ank_pts[0].ankle_y is not None
                and pit_ank_pts[-1].ankle_y is not None
                else 0.0
            )

            eff_dy_head = max(dy_head, pit_dy_head)
            eff_dy_hip = max(dy_hip, pit_dy_hip)
            eff_dy_ankle = max(dy_ankle, pit_dy_ankle)
            eff_peak_vy = max(peak_vy, pit_peak_vy)

            req_vanish_pit = cfg.hazard_vanish_confirm_seconds if in_hazard else cfg.vanish_confirm_seconds
            req_head_drop = cfg.hazard_head_drop_ratio if in_hazard else cfg.min_head_drop_ratio
            req_hip_drop = (0.8 * cfg.min_hip_drop_ratio) if in_hazard else cfg.min_hip_drop_ratio

            vert_dominant = (
                dy_head >= cfg.min_vertical_dominance * max(dx_net, 0.05)
                or pit_dy_head >= cfg.min_vertical_dominance * max(pit_dx_net, 0.05)
            )
            fast_plunge = eff_peak_vy >= (
                0.85 * cfg.min_downward_speed_body_per_sec if in_hazard else cfg.min_downward_speed_body_per_sec
            )
            whole_body_drop = (
                eff_dy_head >= req_head_drop
                and eff_dy_hip >= req_hip_drop
                and eff_dy_ankle >= cfg.min_ankle_drop_ratio
            )
            first_hip_y = hip_pts[0].hip_y if hip_pts else (first_p.top_y + 0.50 * first_p.h_px)
            apex_hip_y = (
                pit_hip_pts[0].hip_y
                if pit_hip_pts
                else (apex_p.top_y + 0.50 * apex_p.h_px)
            )
            bottom_up_sink = (
                last_p.valid_lower_count == 0
                and last_p.valid_upper_count >= 1
                and eff_dy_head >= req_head_drop
                and (
                    (
                        first_p.valid_lower_count >= 2
                        and first_hip_y is not None
                        and sm_upper_y[-1] >= (first_hip_y - 0.10 * ref_h)
                    )
                    or (
                        apex_p.valid_lower_count >= 2
                        and apex_hip_y is not None
                        and sm_upper_y[-1] >= (apex_hip_y - 0.10 * local_pit_ref_h)
                    )
                )
            )
            # Sub-Mode 2C: Rim-Clipped Manhole/Sewer Sink (handles real YOLO11-Pose hallucinating
            # knee/ankle keypoints right on the manhole rim while the body sinks bottom-up into the
            # pavement and vanishes persistently in open ground).
            req_rim_head_drop = 0.22 if in_hazard else 0.25
            req_rim_top_drop = 0.23 if in_hazard else 0.26
            rim_vert_dominant = (
                pit_dy_head >= 1.40 * max(pit_dx_net, 0.05)
                and pit_dy_top >= 1.40 * max(pit_dx_net, 0.05)
            )
            rim_mean_vy = pit_dy_top / pit_dt
            rim_upright_narrow = (
                last_p.aspect < 0.90
                and (not last_p.torso_ok or last_p.torso_angle < 0.65)
            )
            rim_reappeared_recent = any(
                (t_app >= track.last_seen_time + 0.10)
                and (float(np.hypot(ucx - last_p.cx, ucy - last_p.cy)) <= 0.55 * max(local_pit_ref_h, uscale))
                for (t_app, ucx, ucy, uscale, _upid) in self._recent_upright_appearances
            )
            rim_clipped_sink = (
                not rim_reappeared_recent
                and rim_vert_dominant
                and pit_dy_head >= req_rim_head_drop
                and pit_dy_top >= req_rim_top_drop
                and pit_peak_vy >= (
                    0.85 * cfg.min_downward_speed_body_per_sec
                    if in_hazard
                    else cfg.min_downward_speed_body_per_sec
                )
                and rim_mean_vy >= 0.55
                and pit_h_shrink >= 0.22
                and pit_bot_drift <= 0.16
                and sm_bot_y[-1] >= (sm_bot_y[pit_apex_idx] - 0.10 * local_pit_ref_h)
                and rim_upright_narrow
            )

            event_type: str | None = None
            reason = ""
            conf_score = 0.0

            if (
                has_plunge_win
                and vanish_dt >= req_vanish_pit
                and vert_dominant
                and fast_plunge
                and (whole_body_drop or bottom_up_sink or rim_clipped_sink)
            ):
                event_type = "PIT_FALL"
                if bottom_up_sink:
                    mode_tag = "bottom-up sink"
                elif rim_clipped_sink and not whole_body_drop:
                    mode_tag = f"rim-clipped sink (shrink={pit_h_shrink * 100.0:.0f}%)"
                else:
                    mode_tag = "vertical free-fall"
                hz_tag = f" in {hazard_name}" if hazard_name else ""
                reason = f"Sudden {mode_tag}{hz_tag} (drop={eff_dy_head:.2f}H, vy={eff_peak_vy:.2f}H/s)"
                conf_score = float(np.clip(max(track.peak_event_prob, track.last_prob, 0.85), 0.75, 0.99))

            # --- Branch 3A: OCCLUDED_FALL (Severe fall collapse vanishing under parked car / table) ---
            # When HeavySceneGuard confirms a static obstacle (parked car / table) at the vanish spot,
            # confirm quickly at `occluded_collapse_confirm_seconds` (1.4s). Without a confirmed static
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
            if event_type is None and has_plunge_win and vanish_dt >= req_vanish_occ:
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

            # --- Sub-Branch 3B: OCCLUDED_FALL (High-Speed Impact behind Static Vehicle) ---
            # Catches fast scooter/running impacts vanishing behind a parked vehicle without
            # braking, gated by 5 strict physical & anti-pass-behind conditions.
            if (
                event_type is None
                and has_plunge_win
                and getattr(cfg, "occluded_impact_enabled", True)
                and scene_guard is not None
            ):
                try:
                    static_veh = scene_guard.find_static_occluder(
                        last_p.bbox_xyxy,
                        velocity_xy=(vx_px_s, vy_px_s),
                        categories=("vehicle",),
                    )
                except TypeError:
                    static_veh = scene_guard.find_static_occluder(last_p.bbox_xyxy)

                # Condition 1: Confirmed STATIC vehicle (never furniture, never moving vehicle)
                cond1_static_veh = (
                    static_veh is not None
                    and getattr(static_veh, "category", "") == "vehicle"
                    and not bool(getattr(static_veh, "is_moving", False))
                )
                if cond1_static_veh:
                    # Condition 2: High sustained speed toward static vehicle with NO braking
                    min_impact_speed = float(
                        getattr(cfg, "occluded_impact_min_speed_body_per_sec", 1.40)
                    )
                    min_tail_ratio = float(
                        getattr(cfg, "occluded_impact_min_tail_speed_ratio", 0.55)
                    )
                    vcx, vcy = static_veh.center
                    moving_toward_veh = (
                        vx_px_s * (vcx - first_p.cx) + vy_px_s * (vcy - first_p.cy)
                    ) > 0.0
                    cond2_high_speed = (
                        len(win) >= 4
                        and raw_dt_span >= 0.15
                        and approach_speed >= min_impact_speed
                        and tail_speed >= min_tail_ratio * approach_speed
                        and moving_toward_veh
                    )

                    # Condition 3: Progressive occlusion by the static vehicle
                    max_lower_win = max(p.valid_lower_count for p in win)
                    max_h_win = max(p.h_px for p in win)
                    lower_limbs_lost = last_p.valid_lower_count < max_lower_win
                    bbox_clipped = last_p.h_px <= 0.85 * max_h_win
                    veh_overlap = float(static_veh.overlap_fraction_with_bbox(last_p.bbox_xyxy))
                    # Full intact 4-lower-limb unclipped skeleton completely inside the car's
                    # 2D silhouette (>75% overlap) is standing IN FRONT of the car (e.g. near-side
                    # door boarding), not occluded behind it.
                    unoccluded_in_front = (
                        veh_overlap > 0.75
                        and not lower_limbs_lost
                        and not bbox_clipped
                        and last_p.valid_lower_count >= 3
                    )
                    cond3_progressive_occ = (
                        lower_limbs_lost
                        or bbox_clipped
                        or (veh_overlap >= 0.15 and not unoccluded_in_front)
                    )

                    if cond2_high_speed and cond3_progressive_occ:
                        # Condition 5: Anti-Pass-Behind Guard (latch early so fast far-side
                        # exits at t=0.7s permanently suppress false alarms!)
                        if self._has_far_side_reemergence(
                            static_veh=static_veh,
                            track=track,
                            last_p=last_p,
                            ref_h=ref_h,
                            vx_px_s=vx_px_s,
                            vy_px_s=vy_px_s,
                            active_upright_centers=active_upright_centers,
                        ):
                            track.pit_fall_evaluated = True
                            continue

                        # Condition 4: Vanished beyond expected car transit time
                        obs_span_px = max(
                            float(static_veh.bbox_xyxy[2] - static_veh.bbox_xyxy[0]),
                            float(static_veh.bbox_xyxy[3] - static_veh.bbox_xyxy[1]),
                            1.0,
                        )
                        # Account for perspective speed increase as a rider nears a foreground car
                        transit_speed_px_s = max(
                            speed_px_s,
                            min(tail_speed_px_s, 1.6 * speed_px_s),
                            1.0,
                        )
                        expected_transit_s = obs_span_px / transit_speed_px_s
                        impact_confirm_s = float(
                            getattr(cfg, "occluded_impact_confirm_seconds", 1.40)
                        )
                        transit_margin = float(
                            getattr(cfg, "occluded_impact_transit_margin", 1.40)
                        )
                        req_vanish_impact = max(
                            impact_confirm_s,
                            min(3.5, expected_transit_s * transit_margin),
                        )
                        if vanish_dt >= req_vanish_impact:
                            event_type = "OCCLUDED_FALL"
                            reason = (
                                f"High-speed impact behind parked {static_veh.label}"
                                f" & vanished ({vanish_dt:.1f}s, v={approach_speed:.1f}H/s)"
                            )
                            conf_score = float(
                                np.clip(
                                    max(track.peak_event_prob, track.last_prob, 0.85),
                                    0.78,
                                    0.96,
                                )
                            )

            # --- Branch 4A (Vanished): Confirmed Ground Collapse Lost On-Spot ---
            if (
                event_type is None
                and has_crash_onset
                and getattr(cfg, "crash_collapse_enabled", True)
                and track.crash_collapse_onset_mono is not None
            ):
                onset_mono_4a = float(track.crash_collapse_onset_mono)
                vanish_confirm_s = float(
                    getattr(cfg, "crash_collapse_vanish_confirm_seconds", 1.00)
                )
                collapse_ref_h = max(
                    track.pre_crash_ref_h_px or 0.0,
                    track.ref_standing_h_px or 0.0,
                    track.ref_upper_h_px or 0.0,
                    ref_h,
                    24.0,
                )
                if track.crash_collapse_last_bbox is not None:
                    cbb = track.crash_collapse_last_bbox
                    ccx = 0.5 * float(cbb[0] + cbb[2])
                    ccy = 0.5 * float(cbb[1] + cbb[3])
                else:
                    ccx, ccy = last_p.cx, last_p.cy

                upright_reappeared = any(
                    float(np.hypot(ucx - ccx, ucy - ccy))
                    <= 0.85 * max(collapse_ref_h, uscale)
                    for (ucx, ucy, uscale) in active_upright_centers
                ) or any(
                    t_app >= (onset_mono_4a + 0.15)
                    and pid_app != track.person_id
                    and float(np.hypot(ucx - ccx, ucy - ccy))
                    <= 0.85 * max(collapse_ref_h, uscale)
                    for (t_app, ucx, ucy, uscale, pid_app) in self._recent_upright_appearances
                )
                if upright_reappeared:
                    track.crash_collapse_onset_mono = None
                    track.crash_collapse_hits = 0
                    track.pit_fall_evaluated = True
                    continue

                if self._has_nearby_confirmed_fall(ccx, ccy, collapse_ref_h, eff_mono):
                    track.crash_collapse_onset_mono = None
                    track.crash_collapse_hits = 0
                    track.pit_fall_evaluated = True
                    continue

                if (eff_mono - onset_mono_4a) >= vanish_confirm_s and vanish_dt >= 0.75:
                    event_type = "FALL"
                    reason = (
                        f"High-energy crash collapse & vanished on-spot "
                        f"(v={track.peak_approach_speed_h_s:.1f}H/s, "
                        f"down={eff_mono - onset_mono_4a:.1f}s)"
                    )
                    conf_score = float(
                        np.clip(
                            max(track.peak_event_prob, track.last_prob, 0.85),
                            0.78,
                            0.96,
                        )
                    )

            if event_type is not None:
                track.fall_confirmed = True
                track.pit_fall_evaluated = True
                track.fall_confirmed_time = eff_mono
                track.peak_event_prob = max(track.peak_event_prob, conf_score)
                track.status = (
                    PersonStatus.PIT_FALL_CONFIRMED
                    if event_type == "PIT_FALL"
                    else (
                        PersonStatus.FALL_CONFIRMED
                        if event_type == "FALL"
                        else PersonStatus.OCCLUDED_FALL_CONFIRMED
                    )
                )
                track.detail_note = reason
                self._record_confirmed_fall(
                    eff_mono, last_p.cx, last_p.cy, ref_h, track.person_id
                )

                evt_peak_vy = eff_peak_vy if event_type == "PIT_FALL" else peak_vy
                kin = track.last_kinematics or WindowKinematics(
                    max_core_velocity=float(evt_peak_vy / 15.0),
                    max_downward_velocity=float(evt_peak_vy / 15.0),
                    max_torso_angle_rate=0.0,
                    max_raw_aspect_rate=0.0,
                    max_damped_aspect_rate=0.0,
                    curr_aspect=last_p.aspect,
                    curr_torso_angle=last_p.torso_angle,
                    curr_torso_dy=0.0,
                    curr_torso_ok=last_p.torso_ok,
                    curr_h_px=last_p.h_px,
                )
                if event_type == "PIT_FALL":
                    # Capture exact pre-plunge apex frame & bbox for Pre-Event Rescue Snapshot
                    onset_mono_eff = float(apex_p.t_mono)
                    onset_bbox = apex_p.bbox_xyxy.copy()
                elif event_type == "FALL" and track.crash_collapse_onset_mono is not None:
                    onset_mono_eff = float(track.crash_collapse_onset_mono)
                    onset_bbox = (
                        track.crash_collapse_last_bbox.copy()
                        if track.crash_collapse_last_bbox is not None
                        else last_p.bbox_xyxy.copy()
                    )
                else:
                    onset_mono_eff = float(first_p.t_mono)
                    onset_bbox = first_p.bbox_xyxy.copy()
                onset_mono = self._eff_to_raw_mono(
                    onset_mono_eff, eff_mono, ext_now_mono
                )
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
                        last_bbox_xyxy=onset_bbox,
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
        crash_eval_candidates: list[
            tuple[PersonTrackState, FramePoseSample, np.ndarray, int]
        ] = []
        active_raw_ids: set[int] = set()
        active_upright_centers: list[tuple[float, float, float]] = []

        # Deduplicate same-frame duplicate raw_pid entries by keeping highest-quality keypoints,
        # skipping malformed/non-finite bounding boxes so NaN/Inf can never poison track state.
        dedup_indices: dict[int, tuple[int, FramePoseSample]] = {}
        ordered_raw_pids: list[int] = []
        n_dets = min(len(track_ids), len(bboxes_xyxy), len(keypoints_batch))
        for idx in range(n_dets):
            bb_chk = np.asarray(bboxes_xyxy[idx], dtype=np.float32).reshape(-1)
            if bb_chk.size < 4 or not np.all(np.isfinite(bb_chk[:4])):
                continue
            raw_pid = int(track_ids[idx])
            active_raw_ids.add(raw_pid)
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
        # frame (ByteTrack crossing ID swap) OR whose track was dropped/merged while another
        # track takes over their floor footprint before processing other tracks in the same frame.
        active_canonical_pids: set[int] = set()
        for raw_pid in ordered_raw_pids:
            _, sample = dedup_indices[raw_pid]
            tr_pre = self.tracks.get(raw_pid)
            if tr_pre is not None:
                active_canonical_pids.add(tr_pre.person_id)
                if (
                    tr_pre.calm_horizontal_streak >= 8
                    and not sample.is_noisy_or_occluded
                    and self._is_upright_posture(sample, tr_pre)
                    and tr_pre.person_id in self._calm_sleeper_zones
                ):
                    z = self._calm_sleeper_zones[tr_pre.person_id]
                    self._calm_sleeper_zones[tr_pre.person_id] = (
                        z[0], z[1], z[2], z[3], z[4], eff_mono, True
                    )
        if self._calm_sleeper_zones:
            for z_pid, z in list(self._calm_sleeper_zones.items()):
                if not z[6] and z_pid not in active_canonical_pids:
                    self._calm_sleeper_zones[z_pid] = (
                        z[0], z[1], z[2], z[3], z[4], z[5], True
                    )

        for raw_pid in ordered_raw_pids:
            idx, sample = dedup_indices[raw_pid]
            bbox = np.asarray(bboxes_xyxy[idx], dtype=np.float32)
            kpts = np.asarray(keypoints_batch[idx], dtype=np.float32)

            track = self.tracks.get(raw_pid)
            # Retry relinking if track is new OR was previously created only from noisy/occluded
            # frame(s) (`valid_frames == 0` and no recorded plunge trajectory) so 1 blurred
            # reappearance frame cannot poison Path B, without wiping an established
            # two-wheeler rider track whose `valid_frames` was skipped while suppressed.
            if track is None or (
                track.valid_frames == 0
                and len(track.plunge_samples) == 0
                and not sample.is_noisy_or_occluded
            ):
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

            # Re-enable vanished-track evaluation if a previously suppressed (non-confirmed)
            # track validly reappears (e.g. emerged after a moving bus passed in front of it).
            if not track.fall_confirmed and track.pit_fall_evaluated:
                track.pit_fall_evaluated = False

            # Co-located duplicate-box kinematic handoff BEFORE recording first plunge point:
            # if ByteTrack spawns a duplicate overlapping box beside an active high-speed track,
            # copy ONLY approach kinematics & missing reference heights (never ID/samples/fall).
            if len(track.plunge_samples) == 0:
                self._try_handoff_colocated_approach(
                    track=track,
                    raw_pid=raw_pid,
                    bbox=bbox,
                    sample=sample,
                    dedup_indices=dedup_indices,
                    bboxes_xyxy=bboxes_xyxy,
                    eff_mono=eff_mono,
                )

            # Record native-FPS trajectory point BEFORE warmup check so PIT_FALL catches
            # rapid vertical drops even when the person just appeared (< 8 warmup steps!).
            self._record_plunge_point(track, sample, bbox, eff_mono)
            is_upright_obs = self._is_upright_posture(sample, track)
            upright_log_ref_h = (
                track.pre_crash_ref_h_px
                or track.ref_standing_h_px
                or track.ref_upper_h_px
                or track.initial_ref_h_px
            )
            not_collapsed_pose = sample.aspect < 1.50 and (
                upright_log_ref_h is None
                or upright_log_ref_h <= 20.0
                or sample.h_px > 0.65 * upright_log_ref_h
            )
            if is_upright_obs or (
                sample.torso_ok
                and sample.torso_angle < 0.70
                and not_collapsed_pose
                and not self._is_horizontal_posture(sample, track)
            ):
                ucx = 0.5 * float(bbox[0] + bbox[2])
                ucy = 0.5 * float(bbox[1] + bbox[3])
                uscale = max(float(bbox[2] - bbox[0]), float(bbox[3] - bbox[1]), 1.0)
                if is_upright_obs:
                    active_upright_centers.append((ucx, ucy, uscale))
                moved_dist = float(
                    np.hypot(
                        ucx - track.last_upright_log_xy[0],
                        ucy - track.last_upright_log_xy[1],
                    )
                )
                if (eff_mono - track.last_upright_log_mono) >= 0.08 or moved_dist > 0.10 * uscale:
                    self._recent_upright_appearances.append((eff_mono, ucx, ucy, uscale, pid))
                    track.last_upright_log_mono = eff_mono
                    track.last_upright_log_xy = (ucx, ucy)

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
            #    Always runs BEFORE the Rider guard so riding history & reference heights
            #    are NEVER wiped prior to a motorbike crash!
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

            # Update high-energy approach velocity & depth-matched pre-crash anchors on every
            # valid frame (including upright cruising riders!) BEFORE the Rider guard.
            self._update_approach_kinematics(track, sample, bbox, eff_mono)

            # Non-destructive Hanoi two-wheeler guard: suppress false ADL triggers ONLY while
            # cruising upright on a moving two-wheeler, preserving `samples`, `ref_h`, and
            # high-speed approach history intact for immediate crash detection upon impact!
            is_cruising_rider = False
            if scene_guard is not None and not track.fall_confirmed:
                rider_ref_h = (
                    track.pre_crash_ref_h_px
                    or track.ref_standing_h_px
                    or track.ref_upper_h_px
                    or track.initial_ref_h_px
                )
                rider_height_ratio = (
                    float(sample.h_px / rider_ref_h)
                    if (rider_ref_h is not None and rider_ref_h > 20.0)
                    else 1.0
                )
                rider_torso = sample.torso_angle if sample.torso_ok else 0.0
                rider_horiz = self._is_horizontal_posture(sample, track)
                try:
                    is_cruising_rider = bool(
                        scene_guard.is_active_two_wheeler_rider(
                            bbox,
                            torso_angle_rad=rider_torso,
                            is_horizontal=rider_horiz,
                            height_ratio=rider_height_ratio,
                        )
                    )
                except TypeError:
                    is_cruising_rider = bool(
                        scene_guard.is_active_two_wheeler_rider(
                            bbox,
                            torso_angle_rad=rider_torso,
                            is_horizontal=rider_horiz,
                        )
                    )
            if is_cruising_rider:
                track.consecutive_pos_windows = 0
                track.verifying_post_impact = False
                track.last_impulse_time = -1e9
                track.crash_collapse_onset_mono = None
                track.crash_collapse_hits = 0
                track.crash_collapse_last_bbox = None
                track.crash_collapse_reason = ""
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

            if len(track.samples) < self.min_warmup:
                # Brief initial kinematics seeding (default 3 steps ≈ 0.13s); stay cleanly NORMAL
                # without showing a misleading WARMUP badge while AI inference ramps up immediately.
                if not track.fall_confirmed:
                    track.status = PersonStatus.NORMAL
                    track.detail_note = ""
                r_idx_w = len(render_items)
                render_items.append(
                    PersonRenderInfo(
                        person_id=pid,
                        bbox_xyxy=bbox,
                        keypoints=kpts,
                        status=track.status,
                        probability=track.last_prob if track.fall_confirmed else 0.0,
                        detail_note=track.detail_note,
                    )
                )
                crash_eval_candidates.append((track, sample, bbox, r_idx_w))
                continue

            r_idx_curr = len(render_items)
            if is_stride_tick:
                raw_win = track.build_raw_window()
                pending_eval.append((track, sample, raw_win))
                pending_render_idx.append(r_idx_curr)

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
            crash_eval_candidates.append((track, sample, bbox, r_idx_curr))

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
                raw_prob = float(probs[b_i])
                prob = raw_prob if np.isfinite(raw_prob) else 0.0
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

        # 3a. Branch 4A: Visible High-Energy Crash-to-Ground Collapse (camera-angle-invariant)
        for track, sample, bbox, r_idx in crash_eval_candidates:
            if track.fall_confirmed:
                continue
            crash_evt = self._evaluate_crash_collapse(
                track=track,
                sample=sample,
                bbox=bbox,
                eff_mono=eff_mono,
                now_wall=now_wall,
                raw_mono=now_mono,
            )
            if crash_evt is not None:
                confirmed_falls.append(crash_evt)
                render_items[r_idx].status = track.status
                render_items[r_idx].probability = track.peak_event_prob
                render_items[r_idx].detail_note = track.detail_note
            elif track.crash_collapse_onset_mono is not None and track.status not in (
                PersonStatus.FALL_CONFIRMED,
                PersonStatus.PIT_FALL_CONFIRMED,
                PersonStatus.OCCLUDED_FALL_CONFIRMED,
                PersonStatus.VERIFYING,
            ):
                track.status = PersonStatus.VERIFYING
                track.detail_note = "Crash impact"
                render_items[r_idx].status = track.status
                render_items[r_idx].detail_note = track.detail_note
            elif (
                track.crash_collapse_onset_mono is None
                and track.status == PersonStatus.VERIFYING
                and track.detail_note == "Crash impact"
                and not track.verifying_post_impact
            ):
                track.status = PersonStatus.NORMAL
                track.detail_note = ""
                render_items[r_idx].status = track.status
                render_items[r_idx].detail_note = track.detail_note

        # 3b. Evaluate vanished tracks for Branch 2 (`PIT_FALL`), Branch 3 (`OCCLUDED_FALL`),
        #     and Branch 4A vanished on-spot confirmation (`FALL`)
        vanished_events = self._evaluate_vanished_tracks(
            active_raw_ids=active_raw_ids,
            active_upright_centers=active_upright_centers,
            eff_mono=eff_mono,
            now_wall=now_wall,
            frame_shape=frame_shape,
            scene_guard=scene_guard,
            roi_manager=roi_manager,
            raw_mono=now_mono,
        )
        if vanished_events:
            confirmed_falls.extend(vanished_events)

        # Prune expired vanished HUD markers (with hard cap for 24/7 streams)
        if self.active_vanished_markers:
            self.active_vanished_markers = [
                m
                for m in self.active_vanished_markers
                if 0.0 <= (eff_mono - m.timestamp_mono) <= self.pit_fall_cfg.marker_display_seconds
            ][-64:]

        # 4. Garbage-collect stale tracks that left camera view (recording evicted canonical
        #    IDs so distinct newly entering people never inherit another person's cooldown)
        stale_ids = [
            rid
            for rid, tr in self.tracks.items()
            if (eff_mono - tr.last_seen_time) > self.pose_cfg.max_lost_seconds
            or (eff_mono - tr.last_seen_time) < 0.0
        ]
        for rid in stale_ids:
            evicted = self.tracks.pop(rid)
            self._evicted_canonical_pids[evicted.person_id] = eff_mono

        # Prune expired evicted-ID tombstones (>300s) and calm-sleeper zones (>2.0s) for 24/7 bounds
        if self._evicted_canonical_pids:
            expired_evicted = [
                cpid
                for cpid, ev_t in self._evicted_canonical_pids.items()
                if (eff_mono - ev_t) > 300.0 or (eff_mono - ev_t) < 0.0
            ]
            for cpid in expired_evicted:
                del self._evicted_canonical_pids[cpid]
            if len(self._evicted_canonical_pids) > 4096:
                overflow = len(self._evicted_canonical_pids) - 4096
                for cpid in list(self._evicted_canonical_pids.keys())[:overflow]:
                    del self._evicted_canonical_pids[cpid]
        if self._calm_sleeper_zones:
            expired_zones = [
                zpid
                for zpid, zval in self._calm_sleeper_zones.items()
                if (eff_mono - zval[5]) > 2.0 or (eff_mono - zval[5]) < 0.0
            ]
            for zpid in expired_zones:
                del self._calm_sleeper_zones[zpid]
        while self._recent_upright_appearances and (
            (eff_mono - self._recent_upright_appearances[0][0]) > 4.5
            or (eff_mono - self._recent_upright_appearances[0][0]) < 0.0
        ):
            self._recent_upright_appearances.popleft()
        while self._recent_confirmed_falls and (
            (eff_mono - self._recent_confirmed_falls[0][0]) > 10.0
            or (eff_mono - self._recent_confirmed_falls[0][0]) < 0.0
        ):
            self._recent_confirmed_falls.popleft()

        return render_items, confirmed_falls
