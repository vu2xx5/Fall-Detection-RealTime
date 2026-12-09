"""
Targeted regression tests covering every real bug hardened during the Full-System Audit:
  - Runtime & Security: Telegram token redaction in worker exceptions & urllib3 DEBUG logs,
    CaseInsensitiveDict Retry-After, malformed alert fields/cooldown safety, Markdown caption
    safety, RTSP/query credential redaction, webcam reopen retry, UTF-8 BOM .env loading,
    CLI validation, Auto-HD pose fallback, non-dict/NaN ensemble checkpoints, ONNX cuda:0
    provider & TensorRT/AdaptiveCascade edge inputs.
  - Physics & Vision: PIT_FALL 1-frame glitch resistance & apex-anchored rescue snapshot
    alignment, 24/7 memory bounds & clock rollback recovery, pit_fall_evaluated reset on
    reappearance, NaN bbox/prob safety, features.py malformed/NaN/zero-std safety,
    outdoor_guard malformed ROI JSON / stale moving vehicle / NaN bbox / PreEventFrameBuffer
    rollback, visualizer tiny-to-4K & vanished FALL banner fix.
  - MLOps & Scripts: benchmark_edge ONNX/INT8/guard handling, export_edge standalone INT8
    metadata & CLI validation, explainability empty/NaN/2D/black-box ONNX fallback, training
    losses/augmentations/datasets/trainer/extract edge cases, compare_v2_vs_v4_video
    mismatched tiles / 0-frame / NumPy JSON / CLI guards.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
import requests
import torch

from conftest import StubBiLSTMClassifier, bbox_from_kpts, make_pose

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import anti_adl
import benchmark_edge
import config as cfg_mod
import edge_runtime
import explainability
import export_edge
import features
import main as main_mod
import model as model_mod
import outdoor_guard
import stream_loader
import telegram_alert
import visualizer
from scripts import compare_v2_vs_v4_video as cmp_mod
from training import augmentations as tr_aug
from training import config as tr_cfg
from training import datasets as tr_ds
from training import extract_public_datasets as tr_ext
from training import losses as tr_loss
from training import trainer as tr_trn


# ==============================================================================
# A. Runtime & Security Regressions (@audit-runtime)
# ==============================================================================


def test_telegram_worker_exception_redacts_bot_token_in_traceback(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_token = "987654321:SUPER_SECRET_BOT_TOKEN_XYZ123456"
    tcfg = cfg_mod.TelegramConfig(
        enabled=True,
        bot_token=secret_token,
        chat_id="123456",
        cooldown_seconds=60.0,
        save_snapshots_dir=str(tmp_path / "snaps"),
    )
    svc = telegram_alert.TelegramAlertService(tcfg)

    def _boom(_payload: telegram_alert.AlertPayload) -> bool:
        raise RuntimeError(
            f"Simulated unexpected crash hitting https://api.telegram.org/bot{secret_token}/sendPhoto"
        )

    monkeypatch.setattr(svc, "_send_telegram_photo", _boom)

    frame = np.full((120, 160, 3), 80, dtype=np.uint8)
    with caplog.at_level(logging.ERROR, logger="telegram_alert"):
        ok = svc.trigger_alert(
            annotated_frame=frame,
            person_id=7,
            confidence=0.92,
            source_label="cam0",
            torso_angle_rad=1.3,
            aspect_ratio=1.8,
            now_mono=100.0,
            timestamp_wall=1700000100.0,
        )
        assert ok is True
        svc.close(drain_timeout=3.0)

    joined_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "Unexpected error in TelegramAlertWorker" in joined_logs
    assert secret_token not in joined_logs
    assert "/bot***/sendPhoto" in joined_logs
    # Cooldown must have been rolled back on unexpected worker failure
    assert 7 not in svc._last_alert_mono_by_person


def test_telegram_urllib3_debug_filter_redacts_token(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    secret_token = "112233445:DEBUG_LEAK_GUARD_TOKEN_987654321"
    tcfg = cfg_mod.TelegramConfig(
        enabled=False,
        bot_token=secret_token,
        chat_id="123456",
        save_snapshots_dir=str(tmp_path / "snaps"),
    )
    # Construct twice to verify idempotent filter attachment
    svc1 = telegram_alert.TelegramAlertService(tcfg)
    svc2 = telegram_alert.TelegramAlertService(tcfg)
    svc1.close(drain_timeout=1.0)
    svc2.close(drain_timeout=1.0)

    u3_logger = logging.getLogger("urllib3.connectionpool")
    matching = [f for f in u3_logger.filters if f is telegram_alert._URLLIB3_TOKEN_FILTER]
    assert len(matching) == 1

    with caplog.at_level(logging.DEBUG, logger="urllib3.connectionpool"):
        u3_logger.debug("https://api.telegram.org:443 \"POST /bot%s/sendPhoto HTTP/1.1\" 200", secret_token)

    logged = "\n".join(rec.getMessage() for rec in caplog.records)
    assert secret_token not in logged
    assert "/bot***/sendPhoto" in logged


def test_telegram_malformed_fields_do_not_crash_or_leak_cooldown(tmp_path: Path) -> None:
    tcfg = cfg_mod.TelegramConfig(
        enabled=True,
        bot_token="",
        chat_id="",
        cooldown_seconds=60.0,
        save_snapshots_dir=str(tmp_path / "snaps"),
    )
    svc = telegram_alert.TelegramAlertService(tcfg)
    try:
        frame = np.full((120, 160, 3), 90, dtype=np.uint8)
        # Invalid person_id must return False cleanly without mutating cooldown map
        assert (
            svc.trigger_alert(
                annotated_frame=frame,
                person_id="not_an_int",  # type: ignore[arg-type]
                confidence=0.9,
                source_label="cam",
                torso_angle_rad=1.2,
                aspect_ratio=1.5,
                now_mono=50.0,
                timestamp_wall=1700000050.0,
            )
            is False
        )
        assert len(svc._last_alert_mono_by_person) == 0

        # Non-numeric/None/NaN/Inf payload metrics must sanitize cleanly before cooldown reservation
        ok = svc.trigger_alert(
            annotated_frame=frame,
            person_id=3,
            confidence=None,  # type: ignore[arg-type]
            source_label="cam",
            torso_angle_rad="bad",  # type: ignore[arg-type]
            aspect_ratio=float("inf"),
            now_mono=60.0,
            timestamp_wall=1700000060.0,
        )
        assert ok is True
    finally:
        svc.close(drain_timeout=3.0)


def test_telegram_extract_retry_after_case_insensitive_dict_and_caption_safety() -> None:
    fake_resp = SimpleNamespace(
        headers=requests.structures.CaseInsensitiveDict({"Retry-After": "2.5"}),
        text="rate limited",
    )
    assert telegram_alert._extract_retry_after(fake_resp) == pytest.approx(2.5)

    # Very long extra_note must never split an open Markdown code span
    svc = telegram_alert.TelegramAlertService(
        cfg_mod.TelegramConfig(enabled=False, save_snapshots_dir=None)
    )
    try:
        payload = telegram_alert.AlertPayload(
            person_id=1,
            confidence=0.95,
            timestamp_str="2026-12-08 12:00:00",
            source_label="rtsp://10.0.0.1/" + "a" * 300,
            torso_angle_deg=82.0,
            aspect_ratio=1.9,
            jpeg_bytes=b"abc",
            saved_path=None,
            event_type="PIT_FALL",
            extra_note="very_long_detail_" + ("x" * 900),
        )
        caption = svc._build_caption(payload)
        assert len(caption) <= telegram_alert._MAX_CAPTION_LEN
        assert caption.count("`") % 2 == 0
    finally:
        svc.close(drain_timeout=1.0)


def test_stream_loader_redact_semicolon_and_vendor_query_secrets() -> None:
    url = (
        "https://cam.example.com/live.m3u8?"
        "X-Amz-Signature=deadbeef;X-Amz-Credential=AKIASECRET&"
        "client_secret=mysec&auth_token=tok123&%74oken=enc_tok&channel=2"
    )
    redacted = stream_loader.redact_url_credentials(url)
    for secret in ("deadbeef", "AKIASECRET", "mysec", "tok123", "enc_tok"):
        assert secret not in redacted
    assert "channel=2" in redacted
    assert "X-Amz-Signature=***;X-Amz-Credential=***" in redacted


def test_stream_loader_webcam_reopen_none_cap_retries_to_max(monkeypatch: pytest.MonkeyPatch) -> None:
    reader = stream_loader.VideoStreamReader.__new__(stream_loader.VideoStreamReader)
    reader.source = 0
    reader._safe_source = "0"
    reader.is_live = True
    reader.is_network_stream = False
    reader.reconnect_delay = 0.0
    reader.max_reconnect_attempts = 5
    reader._stopped = __import__("threading").Event()
    reader._cap_lock = __import__("threading").Lock()
    reader._cap = None

    attempts = {"n": 0}
    good_frame = np.full((64, 64, 3), 120, dtype=np.uint8)

    class _FakeCap:
        def read(self):
            return True, good_frame

    def _fake_open():
        attempts["n"] += 1
        if attempts["n"] == 1:
            # First reopen raises -> leaves _cap=None; next iteration MUST keep retrying
            raise RuntimeError("transient camera busy")
        return _FakeCap()

    monkeypatch.setattr(reader, "_open_capture", _fake_open)
    ok, frm = reader.read()
    assert ok is True
    assert frm is not None and frm.shape == (64, 64, 3)
    assert attempts["n"] == 2


def test_config_load_dotenv_strips_utf8_bom(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_bytes("\ufeffAUDIT_TEST_BOM_KEY=bom_ok_value\n".encode("utf-8"))
    monkeypatch.delenv("AUDIT_TEST_BOM_KEY", raising=False)
    monkeypatch.delenv("\ufeffAUDIT_TEST_BOM_KEY", raising=False)

    cfg_mod._load_dotenv(env_file)
    assert cfg_mod.os.environ.get("AUDIT_TEST_BOM_KEY") == "bom_ok_value"
    assert "\ufeffAUDIT_TEST_BOM_KEY" not in cfg_mod.os.environ


def test_main_parse_args_validation_edge_cases() -> None:
    for bad_argv in (
        ["--imgsz", "32"],
        ["--imgsz", "5000"],
        ["--device", "gpu"],
        ["--roi-config", ""],
        ["--roi-config", "/definitely/missing/roi_file.json"],
        ["--save-output", "   "],
    ):
        with pytest.raises(SystemExit) as exc_info:
            main_mod.parse_args(bad_argv)
        assert exc_info.value.code == 2

    cfg = main_mod.parse_args(
        ["--device", "CUDA:0", "--roi-config", "configs/hanoi_street_roi.example.json"]
    )
    assert cfg.device == "cuda:0"
    assert cfg.outdoor.roi_config_path is not None
    assert Path(cfg.outdoor.roi_config_path).is_file()


def test_main_auto_hd_pose_upgrade_failure_restores_previous_model(tmp_path: Path) -> None:
    fake_hd = tmp_path / "yolo11m-pose.pt"
    fake_hd.write_bytes(b"corrupt")

    eng = main_mod.FallDetectionEngine.__new__(main_mod.FallDetectionEngine)
    eng.cfg = cfg_mod.SystemConfig()
    eng.cfg.outdoor.scene_mode = "auto"
    eng.cfg.outdoor.auto_hd_pose_weights = str(fake_hd)
    eng.cfg.pose.yolo_weights = "yolo11n-pose.pt"
    eng.cfg.pose.imgsz = 640
    eng.cfg.pose.det_conf = 0.15
    eng._pose_weights_overridden = False
    eng._pose_imgsz_overridden = False
    eng._pose_det_conf_overridden = False
    eng._auto_hd_pose_upgraded = False
    eng.logger = logging.getLogger("test_auto_hd")

    orig_model = object()
    eng.pose_model = orig_model
    calls = {"n": 0}

    def _bad_load(_weights: str):
        calls["n"] += 1
        raise RuntimeError("corrupt checkpoint")

    eng._instantiate_yolo_pose = _bad_load  # type: ignore[method-assign]
    eng._warmup_pose_model = lambda: None  # type: ignore[method-assign]

    assert eng._maybe_upgrade_auto_hd_pose(1920, 1080) is False
    assert eng.pose_model is orig_model
    assert eng.cfg.pose.yolo_weights == "yolo11n-pose.pt"
    assert eng.cfg.pose.imgsz == 640
    assert eng.cfg.pose.det_conf == pytest.approx(0.15)
    assert eng._auto_hd_pose_upgraded is True
    # Subsequent call must NOT retry the broken upgrade
    assert eng._maybe_upgrade_auto_hd_pose(1920, 1080) is False
    assert calls["n"] == 1


def test_model_non_dict_checkpoint_and_nan_ensemble_weight(tmp_path: Path) -> None:
    bad_ckpt = tmp_path / "not_a_dict.pt"
    torch.save([1, 2, 3], str(bad_ckpt))
    with pytest.raises(ValueError, match="expected a dict"):
        model_mod.FallBiLSTMClassifier(bad_ckpt, device="cpu")

    # Build a 2-member ensemble where member 0 has a NaN weight
    m_cfg = {"in_dim": 108, "hidden": 16, "dropout": 0.0}
    net1 = model_mod.ImprovedBiLSTM(**m_cfg)
    net2 = model_mod.ImprovedBiLSTM(**m_cfg)
    ens_ckpt = tmp_path / "nan_weight_ens.pt"
    torch.save(
        {
            "is_ensemble": True,
            "model_type": "improved_bilstm",
            "seq_len": 30,
            "frame_stride": 2,
            "feature_dim": 108,
            "threshold": 0.5,
            "mean": np.zeros(108, dtype=np.float32),
            "std": np.ones(108, dtype=np.float32),
            "members": [
                {"model_type": "improved_bilstm", "cfg": m_cfg, "state_dict": net1.state_dict(), "weight": float("nan")},
                {"model_type": "improved_bilstm", "cfg": m_cfg, "state_dict": net2.state_dict(), "weight": 1.0},
            ],
        },
        str(ens_ckpt),
    )
    clf = model_mod.FallBiLSTMClassifier(ens_ckpt, device="cpu")
    assert all(np.isfinite(w) and w > 0.0 for w in clf._member_weights)
    assert sum(clf._member_weights) == pytest.approx(1.0)
    probs = clf.predict_standardized_batch(np.zeros((2, 30, 108), dtype=np.float32))
    assert probs.shape == (2,)
    assert np.all(np.isfinite(probs)) and np.all((probs > 0.0) & (probs < 1.0))


def test_edge_runtime_onnx_cuda_device_trt_validation_and_cascade_edges(
    classifier: model_mod.FallBiLSTMClassifier, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Verify OnnxFallClassifier splits "cuda:0" -> "cuda" when requesting providers
    fake_ort = SimpleNamespace(
        get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
        GraphOptimizationLevel=SimpleNamespace(ORT_ENABLE_ALL=99),
        SessionOptions=lambda: SimpleNamespace(
            graph_optimization_level=0, intra_op_num_threads=1, inter_op_num_threads=1
        ),
    )
    captured_providers: list[list[str]] = []

    class _FakeSession:
        def __init__(self, _path, sess_options=None, providers=None):
            captured_providers.append(list(providers or []))

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def get_inputs(self):
            return [SimpleNamespace(name="x")]

        def get_outputs(self):
            return [SimpleNamespace(name="prob")]

        def get_modelmeta(self):
            return SimpleNamespace(custom_metadata_map={})

    fake_ort.InferenceSession = _FakeSession
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setattr(
        edge_runtime,
        "_load_sidecar_or_embedded_metadata",
        lambda _p, _s: {
            "seq_len": 30,
            "frame_stride": 2,
            "feature_dim": 108,
            "threshold": 0.5,
            "mean": [0.0] * 108,
            "std": [1.0] * 108,
        },
    )
    dummy_onnx = ROOT_DIR / "fall_bilstm_v2.pt"  # any existing file for is_file()
    _ = edge_runtime.OnnxFallClassifier(dummy_onnx, device="cuda:0")
    assert captured_providers and captured_providers[0][0] == "CUDAExecutionProvider"

    # 2. Verify TensorRTFallClassifier input validation (2D, empty, wrong feature_dim, NaN)
    trt_clf = edge_runtime.TensorRTFallClassifier.__new__(edge_runtime.TensorRTFallClassifier)
    trt_clf.meta = classifier.meta
    trt_clf.proj_feature_weights = np.ones(108, dtype=np.float32)
    trt_clf._run_trt = lambda arr: (
        np.full((arr.shape[0],), 0.75, dtype=np.float32),
        np.full((arr.shape[0], arr.shape[1]), 1.0 / arr.shape[1], dtype=np.float32),
    )
    p0, a0, j0 = trt_clf.predict_with_explanation(np.empty((0, 30, 108), dtype=np.float32))
    assert p0.shape == (0,) and a0.shape == (0, 30) and j0.shape == (0, 17)
    p2d, a2d, j2d = trt_clf.predict_with_explanation(np.full((30, 108), np.nan, dtype=np.float32))
    assert p2d.shape == (1,) and np.all(np.isfinite(p2d)) and a2d.shape == (1, 30) and j2d.shape == (1, 17)
    with pytest.raises(ValueError):
        trt_clf.predict_with_explanation(np.zeros((1, 30, 64), dtype=np.float32))

    # 3. Verify AdaptiveCascadeFallClassifier on empty, 2D, and NaN/Inf inputs
    fast_stub = StubBiLSTMClassifier(classifier, prob_fn=0.10)
    fast_stub.backend_name = "stub-fast"
    fast_stub.device = torch.device("cpu")
    fast_stub.checkpoint_path = Path("fast.onnx")
    fast_stub.active_providers = ["CPUExecutionProvider"]
    acc_stub = StubBiLSTMClassifier(classifier, prob_fn=0.90)
    acc_stub.backend_name = "stub-acc"
    acc_stub.device = torch.device("cpu")
    acc_stub.checkpoint_path = Path("acc.onnx")
    acc_stub.active_providers = ["CPUExecutionProvider"]
    cascade = edge_runtime.AdaptiveCascadeFallClassifier(
        fast_clf=fast_stub, accurate_clf=acc_stub, gate_threshold=0.20
    )
    cp0, ca0, cj0 = cascade.predict_with_explanation(np.empty((0, 30, 108), dtype=np.float32))
    assert cp0.shape == (0,) and ca0.shape == (0, 30) and cj0.shape == (0, 17)
    cp2d = cascade.predict_standardized_batch(np.full((30, 108), np.inf, dtype=np.float32))
    assert cp2d.shape == (1,) and np.all(np.isfinite(cp2d))


# ==============================================================================
# B. Physics, Features, Outdoor Guard & Visualizer Regressions (@audit-physics)
# ==============================================================================


def _make_standing_frame(cx: float, ankle_y: float, h: float) -> tuple[np.ndarray, np.ndarray]:
    kpts = make_pose(tilt_deg=0.0, cx=cx, ankle_y=ankle_y, body_height=h)
    bbox = np.array(
        [cx - 0.16 * h, ankle_y - h, cx + 0.16 * h, ankle_y],
        dtype=np.float32,
    )
    return kpts, bbox


@pytest.mark.parametrize("glitch_pos", ["start", "interior", "end"])
def test_pit_fall_single_frame_glitch_resistance(
    classifier: model_mod.FallBiLSTMClassifier, glitch_pos: str
) -> None:
    cfg = cfg_mod.SystemConfig()
    stub = StubBiLSTMClassifier(classifier, prob_fn=0.05)
    tracker = anti_adl.MultiPersonFallTracker(
        classifier=stub,
        pose_cfg=cfg.pose,
        bilstm_cfg=cfg.bilstm,
        anti_adl_cfg=cfg.anti_adl,
        pit_fall_cfg=cfg.pit_fall,
    )

    fps = 30.0
    n_frames = 12
    for f in range(n_frames):
        t = (f + 1) / fps
        kpts, bbox = _make_standing_frame(cx=320.0, ankle_y=420.0, h=140.0)
        if glitch_pos == "start" and f == 0:
            # Single-frame upward jump glitch at index 0
            kpts, bbox = _make_standing_frame(cx=320.0, ankle_y=330.0, h=200.0)
        elif glitch_pos == "interior" and f == 5:
            # Single-frame upward spike in the middle of the window
            kpts, bbox = _make_standing_frame(cx=320.0, ankle_y=320.0, h=200.0)
        elif glitch_pos == "end" and f == n_frames - 1:
            # Single-frame rim-clipped downward glitch right before vanishing
            kpts, bbox = _make_standing_frame(cx=320.0, ankle_y=420.0, h=85.0)
        tracker.process_detections(
            track_ids=np.array([1], dtype=np.int64),
            bboxes_xyxy=bbox[None, :],
            keypoints_batch=kpts[None, :, :],
            now_mono=t,
            now_wall=1700000000.0 + t,
            frame_shape=(720, 1280),
        )

    # Person vanishes for 1.5s -> single-frame glitch must NOT trigger PIT_FALL
    events: list[anti_adl.FallConfirmationEvent] = []
    for k in range(1, 50):
        t = (n_frames + k) / fps
        _, evts = tracker.process_detections(
            track_ids=np.empty((0,), dtype=np.int64),
            bboxes_xyxy=np.empty((0, 4), dtype=np.float32),
            keypoints_batch=np.empty((0, 17, 3), dtype=np.float32),
            now_mono=t,
            now_wall=1700000000.0 + t,
            frame_shape=(720, 1280),
        )
        events.extend(evts)

    assert not [e for e in events if e.event_type == "PIT_FALL"], (
        f"Single-frame {glitch_pos} glitch fabricated a false PIT_FALL!"
    )


def test_pit_fall_rim_clipped_sink_aligns_apex_onset_and_bbox(
    classifier: model_mod.FallBiLSTMClassifier,
) -> None:
    cfg = cfg_mod.SystemConfig()
    stub = StubBiLSTMClassifier(classifier, prob_fn=0.05)
    tracker = anti_adl.MultiPersonFallTracker(
        classifier=stub,
        pose_cfg=cfg.pose,
        bilstm_cfg=cfg.bilstm,
        anti_adl_cfg=cfg.anti_adl,
        pit_fall_cfg=cfg.pit_fall,
    )

    fps = 30.0
    # Phase 1: Walking slightly away from camera (upper_y rises from 310 -> 280, ankle_y stays ~420)
    # Phase 2: Genuine monotonic rim-clipped manhole sink (height shrinks 140 -> 92, bottom fixed at 420)
    seq: list[tuple[float, float, float, float]] = []
    for i in range(10):
        t = (i + 1) / fps
        ankle_y = 445.0 - 2.5 * i
        h = 155.0 - 1.5 * i
        seq.append((t, 320.0, ankle_y, h))
    apex_t = seq[-1][0]
    apex_h = seq[-1][3]
    apex_ankle_y = seq[-1][2]
    for j in range(1, 6):
        t = (10 + j) / fps
        frac = j / 5.0
        h = apex_h * (1.0 - 0.38 * frac)
        seq.append((t, 320.0, apex_ankle_y, h))

    for t, cx, ankle_y, h in seq:
        kpts, bbox = _make_standing_frame(cx=cx, ankle_y=ankle_y, h=h)
        tracker.process_detections(
            track_ids=np.array([1], dtype=np.int64),
            bboxes_xyxy=bbox[None, :],
            keypoints_batch=kpts[None, :, :],
            now_mono=t,
            now_wall=1700000000.0 + t,
            frame_shape=(720, 1280),
        )

    events: list[anti_adl.FallConfirmationEvent] = []
    for k in range(1, 55):
        t = (len(seq) + k) / fps
        _, evts = tracker.process_detections(
            track_ids=np.empty((0,), dtype=np.int64),
            bboxes_xyxy=np.empty((0, 4), dtype=np.float32),
            keypoints_batch=np.empty((0, 17, 3), dtype=np.float32),
            now_mono=t,
            now_wall=1700000000.0 + t,
            frame_shape=(720, 1280),
        )
        events.extend(evts)

    pit_evts = [e for e in events if e.event_type == "PIT_FALL"]
    assert len(pit_evts) == 1
    ev = pit_evts[0]
    # onset_mono should be anchored near the pre-plunge apex, NOT win[0] (t=1/30)
    assert ev.onset_mono is not None
    assert abs(ev.onset_mono - apex_t) <= 0.12
    assert ev.last_bbox_xyxy is not None
    assert (ev.last_bbox_xyxy[3] - ev.last_bbox_xyxy[1]) >= 0.90 * apex_h


def test_anti_adl_24_7_memory_pruning_and_clock_rollback(
    classifier: model_mod.FallBiLSTMClassifier,
) -> None:
    cfg = cfg_mod.SystemConfig()
    stub = StubBiLSTMClassifier(classifier, prob_fn=0.05)
    tracker = anti_adl.MultiPersonFallTracker(
        classifier=stub,
        pose_cfg=cfg.pose,
        bilstm_cfg=cfg.bilstm,
        anti_adl_cfg=cfg.anti_adl,
        pit_fall_cfg=cfg.pit_fall,
    )

    kpts, bbox = _make_standing_frame(cx=320.0, ankle_y=420.0, h=160.0)
    t = 1.0
    # 1. Feed 120 jittery frames (high std/med >= 0.15) -> _frame_dt_hist MUST remain bounded <= 30
    for i in range(120):
        t += 0.01 if (i % 2 == 0) else 0.09
        tracker.process_detections(
            track_ids=np.array([1], dtype=np.int64),
            bboxes_xyxy=bbox[None, :],
            keypoints_batch=kpts[None, :, :],
            now_mono=t,
            now_wall=1700000000.0 + t,
            frame_shape=(720, 1280),
        )
    assert len(tracker._frame_dt_hist) <= 30
    assert len(tracker._recent_upright_appearances) <= 8192

    # 2. Non-finite now_mono must NOT poison _eff_mono
    eff_before = tracker._eff_mono
    tracker.process_detections(
        track_ids=np.array([1], dtype=np.int64),
        bboxes_xyxy=bbox[None, :],
        keypoints_batch=kpts[None, :, :],
        now_mono=float("nan"),
        now_wall=1700000000.0,
        frame_shape=(720, 1280),
    )
    assert np.isfinite(tracker._eff_mono) and tracker._eff_mono == pytest.approx(eff_before)

    # 3. Clock rollback (dt_raw < 0) must flush stale state cleanly
    tracker.active_vanished_markers.append(
        anti_adl.VanishedAlertMarker(
            person_id=99,
            cx=100.0,
            cy=100.0,
            bbox_xyxy=bbox.copy(),
            timestamp_mono=eff_before,
            confidence=0.9,
            event_type="PIT_FALL",
            reason="stale",
        )
    )
    tracker.process_detections(
        track_ids=np.empty((0,), dtype=np.int64),
        bboxes_xyxy=np.empty((0, 4), dtype=np.float32),
        keypoints_batch=np.empty((0, 17, 3), dtype=np.float32),
        now_mono=0.5,
        now_wall=1700000000.5,
        frame_shape=(720, 1280),
    )
    assert len(tracker.tracks) == 0
    assert len(tracker.active_vanished_markers) == 0
    assert tracker._eff_mono == pytest.approx(0.5)


def test_anti_adl_pit_fall_evaluated_resets_on_reappearance_and_nan_safety(
    classifier: model_mod.FallBiLSTMClassifier,
) -> None:
    cfg = cfg_mod.SystemConfig()
    stub = StubBiLSTMClassifier(classifier, prob_fn=lambda _s: float("nan"))
    tracker = anti_adl.MultiPersonFallTracker(
        classifier=stub,
        pose_cfg=cfg.pose,
        bilstm_cfg=cfg.bilstm,
        anti_adl_cfg=cfg.anti_adl,
        pit_fall_cfg=cfg.pit_fall,
    )

    kpts, bbox = _make_standing_frame(cx=320.0, ankle_y=420.0, h=150.0)
    nan_bbox = np.array([np.nan, 100.0, 200.0, 300.0], dtype=np.float32)

    # Pass a NaN bbox alongside a valid person -> valid person tracked, NaN bbox skipped, NaN prob sanitized
    for i in range(1, 8):
        t = i / 30.0
        items, _ = tracker.process_detections(
            track_ids=np.array([99, 1], dtype=np.int64),
            bboxes_xyxy=np.stack([nan_bbox, bbox], axis=0),
            keypoints_batch=np.stack([kpts, kpts], axis=0),
            now_mono=t,
            now_wall=1700000000.0 + t,
            frame_shape=(720, 1280),
        )
        assert len(items) == 1 and items[0].person_id == 1
        assert np.isfinite(items[0].probability)

    # Simulate prior moving-bus suppression setting pit_fall_evaluated=True, then valid reappearance
    tr = tracker.tracks[1]
    tr.pit_fall_evaluated = True
    t_re = 1.0
    tracker.process_detections(
        track_ids=np.array([1], dtype=np.int64),
        bboxes_xyxy=bbox[None, :],
        keypoints_batch=kpts[None, :, :],
        now_mono=t_re,
        now_wall=1700000000.0 + t_re,
        frame_shape=(720, 1280),
    )
    assert tr.pit_fall_evaluated is False


def test_features_malformed_kpts_nan_zero_std_and_empty_kinematics() -> None:
    for bad_kpts in (None, np.zeros((17, 2), dtype=np.float32), np.zeros((10,), dtype=np.float32)):
        raw = features.normalize_frame(bad_kpts)  # type: ignore[arg-type]
        assert raw.shape == (52,) and np.all(raw == 0.0)
        sample = features.extract_frame_sample(bad_kpts, timestamp_mono=float("nan"))  # type: ignore[arg-type]
        assert sample.is_noisy_or_occluded is True
        assert sample.timestamp_mono == 0.0

    # Empty & NaN/Inf in build_features + zero std / float64 stats in standardize_features
    empty_f = features.build_features(np.empty((0, 30, 52), dtype=np.float32))
    assert empty_f.shape == (0, 30, 108)
    nan_raw = np.full((1, 5, 52), np.nan, dtype=np.float32)
    f_clean = features.build_features(nan_raw)
    assert f_clean.shape == (1, 5, 108) and np.all(np.isfinite(f_clean))

    std_out = features.standardize_features(
        f_clean,
        mean=np.full(108, np.nan, dtype=np.float64),
        std=np.zeros(108, dtype=np.float64),
    )
    assert std_out.dtype == np.float32 and np.all(np.isfinite(std_out))

    kin0 = features.compute_window_kinematics([], np.zeros((30, 108), dtype=np.float32))
    assert kin0.max_core_velocity == 0.0 and kin0.curr_torso_ok is False


def test_outdoor_guard_malformed_roi_json_nan_bboxes_stride_and_buffer(tmp_path: Path) -> None:
    # 1. Malformed ROI JSON handling
    with pytest.raises(ValueError):
        outdoor_guard.ROIZoneManager.from_dict([])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        outdoor_guard.ROIZoneManager.from_dict({"hazard_zones": "bad"})
    bad_utf8 = tmp_path / "bad.json"
    bad_utf8.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(ValueError):
        outdoor_guard.ROIZoneManager.from_json_file(bad_utf8)

    mgr = outdoor_guard.ROIZoneManager.from_dict(
        {
            "hazard_zones": [
                "not_a_dict",
                {"name": "nan_poly", "polygon": [[0.1, float("nan")], [0.2, 0.2], [0.3, 0.3]]},
                {"name": "ok_pit", "polygon": [[0.4, 0.4], [0.6, 0.4], [0.6, 0.6], [0.4, 0.6]]},
            ]
        }
    )
    assert len(mgr.hazard_zones) == 1 and mgr.hazard_zones[0].name == "ok_pit"
    assert mgr.match_hazard_zone((float("nan"), 100.0), (480, 640)) is None

    # 2. NaN bbox dropped by filter_outdoor_clutter_detections
    k = make_pose(cx=200.0, ankle_y=350.0)
    tids, bbs, kps = outdoor_guard.filter_outdoor_clutter_detections(
        track_ids=np.array([1, 2], dtype=np.int64),
        bboxes_xyxy=np.array([[np.nan, 0.0, 100.0, 200.0], bbox_from_kpts(k)], dtype=np.float32),
        keypoints_batch=np.stack([k, k], axis=0),
        frame_shape=(480, 640),
    )
    assert tids.tolist() == [2] and len(bbs) == 1 and len(kps) == 1

    # 3. HeavySceneGuard stride validation, stale moving-vehicle timestamp, and NaN torso rider check
    guard = outdoor_guard.HeavySceneGuard(load_model=False, detect_stride=4)
    assert guard.set_detect_stride(True) == 4  # type: ignore[arg-type]
    assert guard.set_detect_stride(float("nan")) == 4  # type: ignore[arg-type]
    assert guard.set_detect_stride(2) == 2

    # Inject a stale moving vehicle seen 5s BEFORE vanish_mono -> must NOT suppress vanish
    stale_veh = outdoor_guard.TrackedObstacle(
        obs_id=1,
        category="vehicle",
        label="car",
        bbox_xyxy=np.array([100.0, 100.0, 300.0, 300.0], dtype=np.float32),
        confidence=0.9,
        last_seen_mono=1.0,
        is_moving=True,
    )
    guard.obstacles[1] = stale_veh
    assert (
        guard.is_occluded_by_moving_vehicle(
            np.array([150.0, 150.0, 220.0, 260.0], dtype=np.float32),
            vanish_mono=6.0,
            now_mono=7.0,
        )
        is False
    )

    # Active two-wheeler rider with NaN torso_angle_rad must fail safe (False, never suppress!)
    guard.obstacles[2] = outdoor_guard.TrackedObstacle(
        obs_id=2,
        category="two_wheeler",
        label="motorcycle",
        bbox_xyxy=np.array([100.0, 150.0, 260.0, 320.0], dtype=np.float32),
        confidence=0.9,
        last_seen_mono=7.0,
        is_moving=True,
    )
    assert (
        guard.is_active_two_wheeler_rider(
            np.array([120.0, 100.0, 220.0, 290.0], dtype=np.float32),
            torso_angle_rad=float("nan"),
            is_horizontal=False,
        )
        is False
    )

    # 4. PreEventFrameBuffer clock rollback & compose_rescue_snapshot edge frames
    buf = outdoor_guard.PreEventFrameBuffer(max_seconds=3.0, sample_hz=5.0)
    gray_small = np.full((120, 160), 100, dtype=np.uint8)
    rgba_small = np.full((120, 160, 4), 110, dtype=np.uint8)
    buf.record(gray_small, now_mono=10.0)
    buf.record(rgba_small, now_mono=2.0)  # rollback must reset instead of freezing!
    assert buf.get_frame_near(2.0) is not None
    snap = buf.compose_rescue_snapshot(
        current_frame=rgba_small,
        vanish_pt_xy=(float("inf"), 60.0),
        pre_fall_mono=2.0,
        pre_fall_bbox=np.array([np.nan, 0.0, 50.0, 80.0], dtype=np.float32),
        person_id=1,
        event_title="PIT FALL",
    )
    assert snap.ndim == 3 and snap.shape[2] == 3 and snap.dtype == np.uint8


def test_visualizer_tiny_to_4k_nan_safety_and_vanished_fall_banner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_texts: list[tuple[str, tuple[int, int]]] = []
    orig_put_text = cv2.putText

    def _spy_put_text(img, text, org, *args, **kwargs):
        recorded_texts.append((str(text), (int(org[0]), int(org[1]))))
        return orig_put_text(img, text, org, *args, **kwargs)

    monkeypatch.setattr(cv2, "putText", _spy_put_text)

    for ev_type, expected_banner in (
        ("FALL", "ALERT: FALL CONFIRMED"),
        ("PIT_FALL", "ALERT: PIT FALL"),
        ("OCCLUDED_FALL", "ALERT: OCCLUDED FALL"),
    ):
        recorded_texts.clear()
        frame = np.full((480, 640, 3), 90, dtype=np.uint8)
        mk = anti_adl.VanishedAlertMarker(
            person_id=3,
            cx=320.0,
            cy=240.0,
            bbox_xyxy=np.array([280.0, 160.0, 360.0, 300.0], dtype=np.float32),
            timestamp_mono=5.0,
            confidence=0.91,
            event_type=ev_type,
            reason="test",
        )
        out = visualizer.render_frame_overlay(
            frame=frame,
            persons=[],
            fps=30.0,
            threshold=0.5582,
            source_label="cam.mp4",
            device_label="cpu",
            telegram_status="READY",
            vanished_markers=[mk],
        )
        assert out.shape == frame.shape
        drawn = [t for t, _ in recorded_texts]
        assert expected_banner in drawn, f"Expected {expected_banner!r} for {ev_type!r}, got {drawn}"

    # Tiny 160x120 and 4K 3840x2160 frames with NaN bbox, None keypoints, NaN marker must not crash
    for h, w in ((120, 160), (2160, 3840)):
        frame = np.full((h, w, 3), 70, dtype=np.uint8)
        p_nan = anti_adl.PersonRenderInfo(
            person_id=1,
            bbox_xyxy=np.array([np.nan, 0.0, 100.0, 100.0], dtype=np.float32),
            keypoints=None,  # type: ignore[arg-type]
            status=anti_adl.PersonStatus.FALL_CONFIRMED,
            probability=float("nan"),
        )
        mk_nan = anti_adl.VanishedAlertMarker(
            person_id=2,
            cx=float("nan"),
            cy=float("inf"),
            bbox_xyxy=np.array([0.0, 0.0, 10.0, 10.0], dtype=np.float32),
            timestamp_mono=1.0,
            confidence=0.9,
            event_type="FALL",
            reason="",
        )
        out = visualizer.render_frame_overlay(
            frame=frame,
            persons=[p_nan],
            fps=float("nan"),
            threshold=float("inf"),
            source_label="x" * 200,
            device_label="cpu",
            telegram_status="READY",
            vanished_markers=[mk_nan],
        )
        assert out.shape == (h, w, 3)


# ==============================================================================
# C. MLOps, Training & Comparison Script Regressions (@audit-mlops)
# ==============================================================================


def test_benchmark_edge_onnx_int8_dedup_and_guards(
    classifier: model_mod.FallBiLSTMClassifier, tmp_path: Path
) -> None:
    # _resolve_artifact_siblings must not fabricate *_int8_int8.onnx
    int8_path = tmp_path / "demo_int8.onnx"
    int8_path.write_bytes(b"stub")
    pt_p, ox_p, i8_p, eng_p = benchmark_edge._resolve_artifact_siblings(int8_path, None, None, None)
    assert i8_p == int8_path
    assert "_int8_int8" not in str(i8_p)
    assert ox_p.name == "demo.onnx"
    assert pt_p.name == "demo.pt"
    assert eng_p.name == "demo.engine"

    # benchmark_classifier clamps iters=0 and warmup=-1 cleanly (no empty np.percentile crash)
    stub = StubBiLSTMClassifier(classifier, prob_fn=0.4)
    stub.device = torch.device("cpu")
    rows = benchmark_edge.benchmark_classifier(
        "Stub", stub, str(ROOT_DIR / "fall_bilstm_v2.pt"), batch_sizes=(1,), warmup=-1, iters=0
    )
    assert len(rows) == 1 and rows[0]["mean_ms"] >= 0.0

    # Zero benchmarkable files must raise FileNotFoundError
    with pytest.raises(FileNotFoundError):
        benchmark_edge.run_benchmark(checkpoint=tmp_path / "does_not_exist.pt", include_cascade=False)


def test_export_edge_standalone_int8_preserves_metadata_and_cli_guards(tmp_path: Path) -> None:
    # Export a tiny synthetic PyTorch checkpoint to ONNX, then quantize via quantize_onnx_int8
    m_cfg = {"in_dim": 108, "hidden": 16, "dropout": 0.0}
    net = model_mod.ImprovedBiLSTM(**m_cfg)
    ckpt = tmp_path / "tiny.pt"
    torch.save(
        {
            "model_type": "improved_bilstm",
            "cfg": m_cfg,
            "state_dict": net.state_dict(),
            "seq_len": 30,
            "frame_stride": 2,
            "feature_dim": 108,
            "threshold": 0.51,
            "temperature": 1.0,
            "mean": np.zeros(108, dtype=np.float32),
            "std": np.ones(108, dtype=np.float32),
        },
        str(ckpt),
    )
    res_fp32 = export_edge.export_classifier_onnx(
        ckpt, output_onnx_path=tmp_path / "tiny.onnx", verify_parity=False, quantize_int8=False
    )
    res_i8 = export_edge.quantize_onnx_int8(res_fp32["onnx_path"])
    assert Path(res_i8["onnx_path"]).is_file()
    assert res_i8.get("meta_path") and Path(res_i8["meta_path"]).is_file()
    embedded = export_edge._extract_embedded_onnx_meta_json(Path(res_i8["onnx_path"]))
    assert embedded is not None and json.loads(embedded)["threshold"] == pytest.approx(0.51)

    # CLI validation: invalid opset & mismatched output suffix
    proc = subprocess.run(
        [sys.executable, str(ROOT_DIR / "export_edge.py"), "--opset", "9"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2
    proc2 = subprocess.run(
        [
            sys.executable,
            str(ROOT_DIR / "export_edge.py"),
            "--format",
            "onnx",
            "--output",
            str(tmp_path / "wrong.engine"),
        ],
        capture_output=True,
        text=True,
    )
    assert proc2.returncode == 2


def test_explainability_empty_nan_2d_and_blackbox_fallback(
    classifier: model_mod.FallBiLSTMClassifier, tmp_path: Path
) -> None:
    # 2D promotion & NaN sanitization
    w2d = explainability._sanitize_windows_3d(np.full((30, 108), np.nan, dtype=np.float32))
    assert w2d.shape == (1, 30, 108) and np.all(np.isfinite(w2d))

    # Empty background returns zero baseline
    base = explainability._resolve_baseline_array(
        np.ones((2, 30, 108), dtype=np.float32), np.empty((0, 30, 108), dtype=np.float32)
    )
    assert base.shape == (2, 30, 108) and np.all(base == 0.0)

    # Black-box IG fallback for ONNX/Cascade classifiers without .members
    stub = StubBiLSTMClassifier(classifier, prob_fn=0.6)
    ig = explainability.compute_integrated_gradients(
        stub, np.ones((1, 30, 108), dtype=np.float32), steps=4
    )
    assert ig.shape == (1, 30, 108) and np.all(np.isfinite(ig))

    # Mismatched len(X_raw_eval) != len(y_eval) raises ValueError
    with pytest.raises(ValueError):
        explainability.run_error_explanation_suite(
            classifier=stub,
            X_raw_bg=np.zeros((1, 30, 52), dtype=np.float32),
            X_raw_eval=np.zeros((2, 30, 52), dtype=np.float32),
            y_eval=np.array([0], dtype=np.int64),
            out_dir=tmp_path / "exp_mismatch",
            method="ig",
        )

    # Empty eval set produces strict JSON (no NaN) without crashing
    rep = explainability.run_error_explanation_suite(
        classifier=stub,
        X_raw_bg=np.empty((0, 30, 52), dtype=np.float32),
        X_raw_eval=np.empty((0, 30, 52), dtype=np.float32),
        y_eval=np.empty((0,), dtype=np.int64),
        out_dir=tmp_path / "exp_empty",
        method="ig",
    )
    json.dumps(rep, allow_nan=False)


def test_training_edge_cases_losses_augment_datasets_extract_trainer() -> None:
    # 1. losses.py: OHEM ratio > 1.0, empty batch, NaN temperature/threshold
    crit = tr_loss.AsymmetricFocalHNMWithLogitsLoss(tr_cfg.LossHNMConfig(ohem_neg_top_ratio=2.5))
    loss_val = crit(torch.tensor([0.2, -0.5, 0.8]), torch.tensor([1.0, 0.0, 0.0]))
    assert torch.isfinite(loss_val)
    empty_loss = crit(torch.empty((0,)), torch.empty((0,)))
    assert float(empty_loss) == 0.0

    scaler = tr_loss.TemperatureScaler()
    t_val = scaler.fit(np.array([np.nan, 0.5, -0.5], dtype=np.float32), np.array([0, 1, 0]))
    assert np.isfinite(t_val) and t_val > 0.0
    thr_val = tr_loss.choose_threshold_precision_aware(
        np.array([0, 1, 0, 1]), np.array([np.nan, 0.9, 0.1, np.inf])
    )
    assert np.isfinite(thr_val) and 0.0 < float(thr_val) < 1.0

    # 2. augmentations.py: NaN aspect & excessive max_dropped_frames
    seq = np.zeros((10, 52), dtype=np.float32)
    seq[:, 51] = np.nan
    coords_a, conf_a, valid_a = tr_aug.raw52_to_aspect_kpts(seq)
    assert np.all(np.isfinite(coords_a)) and np.all(np.isfinite(conf_a)) and valid_a.shape == (10, 17)
    aug_seq = tr_aug.apply_domain_augmentation(
        seq,
        tr_cfg.AugmentationConfig(p_frame_drop=1.0, max_dropped_frames=100),
        rng=np.random.default_rng(7),
    )
    assert aug_seq.shape == (10, 52) and np.all(np.isfinite(aug_seq))

    # 3. datasets.py: empty sampler & mismatched HNM update
    with pytest.raises(ValueError):
        tr_ds.DynamicSourceHNMSampler(np.empty((0,), dtype=np.int64), np.empty((0,), dtype=object))
    sampler = tr_ds.DynamicSourceHNMSampler(
        np.array([0, 1, 0, 1], dtype=np.int64),
        np.array(["a", "a", "b", "b"], dtype=object),
    )
    with pytest.raises(ValueError):
        sampler.update_hard_negatives(np.array([0, 2]), np.array([0.9]))

    # 4. trainer.py: NaN probabilities in sigmoid_np & compute_metrics_dict
    sig = tr_trn.sigmoid_np(np.array([np.nan, np.inf, -np.inf, 0.0]))
    assert np.all(np.isfinite(sig))
    metrics = tr_trn.compute_metrics_dict(
        np.array([0, 1, 0, 1]), np.array([np.nan, 0.9, 0.1, 0.8]), threshold=0.5
    )
    assert np.isfinite(metrics["f1"])

    # 5. extract_public_datasets.py: all-NaN keypoints selection must not crash
    all_nan_kpts = np.full((2, 17, 3), np.nan, dtype=np.float32)
    fake_res = SimpleNamespace(
        keypoints=SimpleNamespace(data=torch.from_numpy(all_nan_kpts)),
        boxes=None,
    )
    out_k = tr_ext._select_primary_person_kpts(fake_res)
    assert out_k.shape == (17, 3) and np.all(np.isfinite(out_k))


def test_compare_v2_vs_v4_video_mismatched_tiles_zero_frames_and_json_safe(tmp_path: Path) -> None:
    # 1. _json_safe handles NumPy types, Path, NaN -> strict JSON
    payload = cmp_mod._json_safe(
        {
            "p": tmp_path / "x.mp4",
            "arr": np.array([1.0, np.nan, np.inf], dtype=np.float32),
            "flag": np.bool_(True),
            "cnt": np.int64(5),
        }
    )
    text = json.dumps(payload, allow_nan=False)
    parsed = json.loads(text)
    assert parsed["arr"] == [1.0, None, None] and parsed["flag"] is True and parsed["cnt"] == 5

    # 2. _fit_tile_preserve_aspect handles grayscale, RGBA, and mismatched aspect ratio
    for img in (
        np.full((100, 200), 120, dtype=np.uint8),
        np.full((200, 100, 4), 140, dtype=np.uint8),
    ):
        fitted = cmp_mod._fit_tile_preserve_aspect(img, 320, 240)
        assert fitted.shape == (240, 320, 3) and fitted.dtype == np.uint8

    # 3. render_side_by_side_video composites mismatched resolutions cleanly
    v1 = tmp_path / "p1.mp4"
    v2 = tmp_path / "p2.mp4"
    for vp, (w, h) in ((v1, (320, 240)), (v2, (480, 270))):
        vw = cv2.VideoWriter(str(vp), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (w, h))
        assert vw.isOpened()
        for _ in range(3):
            vw.write(np.full((h, w, 3), 90, dtype=np.uint8))
        vw.release()
    out_sbs = cmp_mod.render_side_by_side_video(
        [
            ({"profile": "auto", "model_type": "cascade", "backend": "onnx", "threshold": 0.5582}, v1),
            ({"profile": "fast", "model_type": "stgcn", "backend": "onnx", "threshold": 0.5863}, v2),
        ],
        tmp_path / "side_by_side.mp4",
    )
    assert out_sbs.is_file() and out_sbs.stat().st_size > 0

    # 4. 0-frame video raises RuntimeError and unlinks partial output
    empty_v = tmp_path / "empty.mp4"
    vw0 = cv2.VideoWriter(str(empty_v), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (320, 240))
    vw0.release()
    out_zero = tmp_path / "zero_out.mp4"
    with pytest.raises(RuntimeError):
        cmp_mod.render_side_by_side_video(
            [({"profile": "auto", "model_type": "cascade", "backend": "onnx", "threshold": 0.5}, empty_v)],
            out_zero,
        )
    assert not out_zero.exists()

    # 5. CLI rejects invalid flags cleanly
    for bad_argv in (
        ["--video", str(v1), "--imgsz", "32"],
        ["--video", str(v1), "--det-conf", "1.5"],
        ["--video", str(v1), "--max-frames", "0"],
        ["--video", str(v1), "--out-json", "   "],
    ):
        with pytest.raises(SystemExit) as exc_info:
            cmp_mod.main(bad_argv)
        assert exc_info.value.code == 2


# ==============================================================================
# D. ML, Features, Model & Edge Runtime Audit Regressions (@audit-ml)
# ==============================================================================


def test_flat_floor_unclipped_torso_angle_and_plank_scale_floor(
    classifier: model_mod.FallBiLSTMClassifier,
) -> None:
    """
    Regressions for Findings #1 & #2:
      1. `extract_frame_sample` must compute `torso_angle` in unclipped pixel space so flat
         floor bodies (`w_px / h_px > 5.0`) are not biased upright while `raw_52[51]` stays
         clipped at 5.0 for exact NN feature parity.
      2. `is_plank_arm_propped` must require `arm_dy >= 0.20 * scale_px` so collapsed floor
         victims with a hand resting near the chest are not vetoed as straight-arm planks,
         while authentic high-plank poses remain rejected.
    """
    cfg = cfg_mod.SystemConfig()
    tracker = anti_adl.MultiPersonFallTracker(
        classifier=StubBiLSTMClassifier(classifier, prob_fn=0.90),
        pose_cfg=cfg.pose,
        bilstm_cfg=cfg.bilstm,
        anti_adl_cfg=cfg.anti_adl,
    )
    track = anti_adl.PersonTrackState(person_id=1, seq_len=30, frame_stride=2)
    track.ref_standing_h_px = 200.0

    # 1. Super-flat floor victim (w=280, h=16, raw w/h=17.5, face occluded)
    k_flat = np.zeros((17, 3), dtype=np.float32)
    k_flat[5] = [140.0, 401.0, 0.9]
    k_flat[6] = [140.0, 403.0, 0.9]
    k_flat[11] = [220.0, 413.0, 0.9]
    k_flat[12] = [220.0, 415.0, 0.9]
    k_flat[13] = [290.0, 415.0, 0.9]
    k_flat[14] = [290.0, 416.0, 0.9]
    k_flat[15] = [420.0, 417.0, 0.9]
    k_flat[16] = [420.0, 417.0, 0.9]
    s_flat = features.extract_frame_sample(k_flat)
    expected_ta = float(np.arctan2(80.0, 12.0))
    assert s_flat.aspect == pytest.approx(5.0)
    assert s_flat.raw_52[51] == pytest.approx(5.0)
    assert s_flat.torso_angle == pytest.approx(expected_ta, abs=1e-4)
    assert abs(s_flat.torso_angle - s_flat.leg_angle) <= 0.30
    assert tracker._is_horizontal_posture(s_flat, track) is True

    # 2a. Collapsed flat victim with wrist resting 18px (0.069 * scale) below shoulder
    k_col1 = np.zeros((17, 3), dtype=np.float32)
    k_col1[0] = [110.0, 400.0, 0.9]
    k_col1[5] = [140.0, 402.0, 0.9]
    k_col1[6] = [140.0, 402.0, 0.9]
    k_col1[7] = [146.0, 412.0, 0.9]
    k_col1[8] = [146.0, 412.0, 0.9]
    k_col1[9] = [144.0, 420.0, 0.9]
    k_col1[10] = [144.0, 420.0, 0.9]
    k_col1[11] = [220.0, 412.0, 0.9]
    k_col1[12] = [220.0, 412.0, 0.9]
    k_col1[13] = [295.0, 417.0, 0.9]
    k_col1[14] = [295.0, 417.0, 0.9]
    k_col1[15] = [370.0, 422.0, 0.9]
    k_col1[16] = [370.0, 422.0, 0.9]
    s_col1 = features.extract_frame_sample(k_col1)
    assert s_col1.is_plank_arm_propped is False
    assert tracker._is_horizontal_posture(s_col1, track) is True

    # 2b. Collapsed floor victim at exact aspect=5.0 (w=240, h=48, arm_dy=36px = 0.15 * scale)
    k_col2 = np.zeros((17, 3), dtype=np.float32)
    k_col2[0] = [110.0, 396.0, 0.9]
    k_col2[5] = [140.0, 400.0, 0.9]
    k_col2[6] = [140.0, 400.0, 0.9]
    k_col2[9] = [148.0, 436.0, 0.9]
    k_col2[10] = [148.0, 436.0, 0.9]
    k_col2[11] = [215.0, 418.0, 0.9]
    k_col2[12] = [215.0, 418.0, 0.9]
    k_col2[13] = [285.0, 430.0, 0.9]
    k_col2[14] = [285.0, 430.0, 0.9]
    k_col2[15] = [350.0, 444.0, 0.9]
    k_col2[16] = [350.0, 444.0, 0.9]
    s_col2 = features.extract_frame_sample(k_col2)
    assert s_col2.is_plank_arm_propped is False
    assert tracker._is_horizontal_posture(s_col2, track) is True

    # 2c. Authentic straight-arm high-plank (arm_dy / scale ~ 0.263) must remain propped=True
    k_plank = np.zeros((17, 3), dtype=np.float32)
    k_plank[0] = [398.0, 358.0, 0.9]
    k_plank[5] = [370.0, 368.0, 0.9]
    k_plank[6] = [370.0, 368.0, 0.9]
    k_plank[9] = [372.0, 420.0, 0.9]
    k_plank[10] = [378.0, 420.0, 0.9]
    k_plank[11] = [305.0, 392.0, 0.9]
    k_plank[12] = [305.0, 392.0, 0.9]
    k_plank[13] = [255.0, 412.0, 0.9]
    k_plank[14] = [260.0, 412.0, 0.9]
    k_plank[15] = [200.0, 420.0, 0.9]
    k_plank[16] = [206.0, 420.0, 0.9]
    s_plank = features.extract_frame_sample(k_plank)
    assert s_plank.is_plank_arm_propped is True
    assert tracker._is_horizontal_posture(s_plank, track) is False


def test_cascade_override_metadata_and_gate_clamping(
    classifier: model_mod.FallBiLSTMClassifier,
) -> None:
    """
    Regression for Finding #3:
      - Direct `AdaptiveCascadeFallClassifier(..., override_threshold=...)` updates `self.meta`.
      - `gate_threshold` is clamped to `<= self.meta.threshold` so windows passing `meta.threshold`
        can never bypass Stage-2 verification.
    """
    fast_stub = StubBiLSTMClassifier(classifier, prob_fn=0.15)
    fast_stub.backend_name = "onnx"
    fast_stub.device = torch.device("cpu")
    fast_stub.checkpoint_path = Path("fast.onnx")
    acc_stub = StubBiLSTMClassifier(classifier, prob_fn=0.02)
    acc_stub.backend_name = "onnx"
    acc_stub.device = torch.device("cpu")
    acc_stub.checkpoint_path = Path("acc.onnx")

    # 1. Direct override_threshold=0.35 updates meta.threshold while keeping gate=0.20
    cas_norm = edge_runtime.AdaptiveCascadeFallClassifier(
        fast_clf=fast_stub,
        accurate_clf=acc_stub,
        gate_threshold=0.20,
        override_threshold=0.35,
        override_frame_stride=3,
        allow_mps=False,
    )
    assert cas_norm.meta.threshold == pytest.approx(0.35)
    assert cas_norm.meta.frame_stride == 3
    assert cas_norm.gate_threshold == pytest.approx(0.20)

    # 2. Low override_threshold=0.10 (< gate 0.20) clamps gate_threshold -> 0.10 so p_fast=0.15
    #    escalates to Stage 2 (returning Stage-2 0.02 instead of unverified Stage-1 0.15 >= 0.10!)
    cas_low = edge_runtime.AdaptiveCascadeFallClassifier(
        fast_clf=fast_stub,
        accurate_clf=acc_stub,
        gate_threshold=0.20,
        override_threshold=0.10,
        allow_mps=False,
    )
    assert cas_low.meta.threshold == pytest.approx(0.10)
    assert cas_low.gate_threshold == pytest.approx(0.10)
    x = np.zeros((2, 30, 108), dtype=np.float32)
    probs = cas_low.predict_standardized_batch(x)
    assert np.allclose(probs, 0.02)
    assert cas_low.cascade_stats()["stage2_escalated_samples"] == 2

    # 3. Invalid override_seq_len mismatched with loaded Stage-1/Stage-2 raises ValueError
    with pytest.raises(ValueError, match="override_seq_len"):
        edge_runtime.AdaptiveCascadeFallClassifier(
            fast_clf=fast_stub,
            accurate_clf=acc_stub,
            override_seq_len=15,
            allow_mps=False,
        )


def test_trt_io_ordering_attn_nan_sanitization_and_batch_chunking(
    classifier: model_mod.FallBiLSTMClassifier,
) -> None:
    """
    Regression for Finding #4:
      - `_resolve_named_io_outputs` handles reversed `["attn_weights", "probs"]` and rank fallback.
      - `TensorRTFallClassifier.predict_with_explanation` sanitizes NaN/Inf in `attn`.
      - `TensorRTFallClassifier._run_trt` chunks batches exceeding `_profile_max_batch`.
    """
    assert edge_runtime._resolve_named_io_outputs(["attn_weights", "probs"]) == (
        "probs",
        "attn_weights",
    )
    assert edge_runtime._resolve_named_io_outputs(
        ["out_a", "out_b"], [(4, 30), (4,)]
    ) == ("out_b", "out_a")

    trt_clf = edge_runtime.TensorRTFallClassifier.__new__(edge_runtime.TensorRTFallClassifier)
    trt_clf.meta = classifier.meta
    trt_clf.proj_feature_weights = np.ones(108, dtype=np.float32)
    trt_clf._profile_max_batch = 3
    trt_clf._fixed_seq_len = 30
    seen_chunk_sizes: list[int] = []

    def _fake_chunk(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        bsz, seq_t = arr.shape[0], arr.shape[1]
        seen_chunk_sizes.append(bsz)
        probs = np.full((bsz,), 0.6, dtype=np.float32)
        attn = np.full((bsz, seq_t), 1.0 / seq_t, dtype=np.float32)
        attn[0, 0] = np.nan
        attn[0, 1] = np.inf
        return probs, attn

    trt_clf._run_trt_chunk = _fake_chunk  # type: ignore[method-assign]
    x7 = np.ones((7, 30, 108), dtype=np.float32)
    probs, attn, joints = trt_clf.predict_with_explanation(x7)
    assert seen_chunk_sizes == [3, 3, 1]
    assert probs.shape == (7,) and attn.shape == (7, 30) and joints.shape == (7, 17)
    assert np.all(np.isfinite(probs)) and np.all(np.isfinite(attn)) and np.all(np.isfinite(joints))
    with pytest.raises(ValueError, match="fixed seq_len=30"):
        trt_clf.predict_with_explanation(np.zeros((1, 20, 108), dtype=np.float32))


def test_load_fall_classifier_backend_sibling_resolution_and_static_onnx_meta_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Regressions for Findings #5 & #6a:
      - `load_fall_classifier("<stem>.onnx", backend="pytorch")` resolves sibling `.pt`.
      - `load_fall_classifier("<stem>.pt", backend="tensorrt")` discovers sibling `.trt`/`.plan`.
      - `OnnxFallClassifier` rejects static `seq_len` mismatch at init and reorders outputs by name.
      - `_parse_edge_metadata` rejects negative `std`, invalid `seq_len`/`frame_stride`/`temperature`,
        and falls back cleanly on NaN `proj_feature_weights`.
    """
    # 1. Sibling .pt resolution when backend="pytorch" is paired with an .onnx path
    v2_src = ROOT_DIR / "fall_bilstm_v2.pt"
    pt_copy = tmp_path / "demo_model.pt"
    pt_copy.write_bytes(v2_src.read_bytes())
    fake_onnx = tmp_path / "demo_model.onnx"
    fake_onnx.write_bytes(b"not-a-pickle-onnx-payload")

    pt_clf = edge_runtime.load_fall_classifier(fake_onnx, device="cpu", backend="pytorch")
    assert isinstance(pt_clf, model_mod.FallBiLSTMClassifier)
    assert pt_clf.checkpoint_path == pt_copy

    orphan_onnx = tmp_path / "no_sibling.onnx"
    orphan_onnx.write_bytes(b"onnx-only")
    with pytest.raises(FileNotFoundError, match="no_sibling.pt"):
        edge_runtime.load_fall_classifier(orphan_onnx, device="cpu", backend="pytorch")

    # 2. Sibling .trt / .plan discovery for backend="tensorrt"
    trt_plan = tmp_path / "demo_model.plan"
    trt_plan.write_bytes(b"fake-trt-plan")
    seen_engine_paths: list[Path] = []
    monkeypatch.setattr(
        edge_runtime,
        "TensorRTFallClassifier",
        lambda engine_path, **_kw: seen_engine_paths.append(Path(engine_path)) or SimpleNamespace(
            checkpoint_path=Path(engine_path)
        ),
    )
    _ = edge_runtime.load_fall_classifier(pt_copy, backend="tensorrt")
    assert seen_engine_paths == [trt_plan]

    # 3. _parse_edge_metadata strict validation
    base_meta = {
        "feature_dim": 108,
        "raw_dim": 52,
        "mean": [0.0] * 108,
        "std": [1.0] * 108,
        "threshold": 0.5,
        "seq_len": 30,
        "frame_stride": 2,
        "temperature": 1.0,
    }
    for bad_key, bad_val in (
        ("std", [-0.1] + [1.0] * 107),
        ("seq_len", 0),
        ("frame_stride", 0),
        ("temperature", 0.0),
    ):
        corrupt = dict(base_meta)
        corrupt[bad_key] = bad_val
        with pytest.raises(ValueError):
            edge_runtime._parse_edge_metadata(corrupt, tmp_path / "bad.meta.json")

    nan_proj_meta = dict(base_meta)
    nan_proj_meta["proj_feature_weights"] = [float("nan")] * 108
    _, proj_w = edge_runtime._parse_edge_metadata(nan_proj_meta, tmp_path / "nan_proj.meta.json")
    assert proj_w.shape == (108,) and np.allclose(proj_w, 1.0)

    # 4. OnnxFallClassifier static seq_len guard + named output reordering
    fake_ort = SimpleNamespace(
        get_available_providers=lambda: ["CPUExecutionProvider"],
        GraphOptimizationLevel=SimpleNamespace(ORT_ENABLE_ALL=99),
        SessionOptions=lambda: SimpleNamespace(
            graph_optimization_level=0, intra_op_num_threads=1, inter_op_num_threads=1
        ),
    )

    class _StaticFakeSession:
        def __init__(self, _path, sess_options=None, providers=None):
            pass

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def get_inputs(self):
            return [SimpleNamespace(name="input", shape=["batch", 30, 108])]

        def get_outputs(self):
            # Deliberately reversed output order!
            return [
                SimpleNamespace(name="attn_weights", shape=["batch", 30]),
                SimpleNamespace(name="probs", shape=["batch"]),
            ]

        def get_modelmeta(self):
            return SimpleNamespace(custom_metadata_map={})

    fake_ort.InferenceSession = _StaticFakeSession
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setattr(
        edge_runtime, "_load_sidecar_or_embedded_metadata", lambda _p, _s: dict(base_meta)
    )
    ox_ok = edge_runtime.OnnxFallClassifier(fake_onnx, device="cpu")
    assert ox_ok._output_names == ["probs", "attn_weights"]
    with pytest.raises(ValueError, match="static seq_len=30"):
        edge_runtime.OnnxFallClassifier(fake_onnx, device="cpu", override_seq_len=20)
    with pytest.raises(ValueError, match="static seq_len=30"):
        ox_ok.predict_standardized_batch(np.zeros((1, 20, 108), dtype=np.float32))


def test_ensemble_member_normalization_validation(tmp_path: Path) -> None:
    """
    Regression for Finding #6b:
      - Ensemble members with `mean: None` / `std: None` fall back cleanly to top-level stats.
      - Ensemble members with NaN, negative `std`, or mismatched-shape stats raise `ValueError`.
    """
    net = model_mod.ImprovedBiLSTM(in_dim=108, hidden=16, dropout=0.1)
    sd = net.state_dict()
    base_mean = np.zeros(108, dtype=np.float32)
    base_std = np.ones(108, dtype=np.float32)

    def _save_ens(name: str, m_mean: object, m_std: object) -> Path:
        p = tmp_path / name
        torch.save(
            {
                "is_ensemble": True,
                "model_type": "improved_bilstm",
                "mean": base_mean,
                "std": base_std,
                "threshold": 0.5,
                "seq_len": 30,
                "frame_stride": 2,
                "feature_dim": 108,
                "raw_dim": 52,
                "cfg": {"hidden": 16, "dropout": 0.1},
                "members": [
                    {
                        "model_type": "improved_bilstm",
                        "cfg": {"hidden": 16, "dropout": 0.1},
                        "state_dict": sd,
                        "mean": m_mean,
                        "std": m_std,
                        "temperature": 1.0,
                        "weight": 1.0,
                    }
                ],
            },
            p,
        )
        return p

    # None falls back to top-level mean/std without poisoning predictions with NaN
    p_none = _save_ens("ens_none.pt", None, None)
    clf_ok = model_mod.FallBiLSTMClassifier(p_none, device="cpu")
    probs = clf_ok.predict_standardized_batch(np.zeros((2, 30, 108), dtype=np.float32))
    assert probs.shape == (2,) and np.all(np.isfinite(probs))

    # Corrupt member stats must raise ValueError at load time
    for fname, bad_m, bad_s in (
        ("ens_nan.pt", np.full(108, np.nan, dtype=np.float32), base_std),
        ("ens_neg_std.pt", base_mean, np.full(108, -1.0, dtype=np.float32)),
        ("ens_shape.pt", np.zeros(64, dtype=np.float32), base_std),
    ):
        p_bad = _save_ens(fname, bad_m, bad_s)
        with pytest.raises(ValueError, match="ensemble member"):
            model_mod.FallBiLSTMClassifier(p_bad, device="cpu")
