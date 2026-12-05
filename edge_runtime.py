"""
Multi-Backend Edge Inference Runtime for Fall Detection (PyTorch · ONNX Runtime · TensorRT).

All classifier implementations expose the exact same contract used by `MultiPersonFallTracker`:
  - `.meta: CheckpointMetadata`
  - `.backend_name: str`
  - `.device: torch.device | str`
  - `.predict_standardized_batch(x_standardized) -> np.ndarray`
  - `.predict_with_explanation(x_standardized) -> (probs, attn_weights, joint_importance)`
"""

from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

from model import (
    EXPECTED_FEATURE_SCHEMA,
    CheckpointMetadata,
    FallBiLSTMClassifier,
    compute_fast_joint_importance,
    resolve_device,
)

logger = logging.getLogger(__name__)


def metadata_sidecar_path(model_path: str | Path) -> Path:
    """Return canonical `<stem>.meta.json` sidecar path for `.onnx` or `.engine` files."""
    p = Path(model_path)
    return p.with_suffix(".meta.json")


def _parse_edge_metadata(
    meta_dict: dict[str, Any],
    source_path: Path,
    override_threshold: float | None = None,
    override_seq_len: int | None = None,
    override_frame_stride: int | None = None,
) -> tuple[CheckpointMetadata, np.ndarray]:
    feature_dim = int(meta_dict.get("feature_dim", 108))
    raw_dim = int(meta_dict.get("raw_dim", 52))
    mean = np.asarray(meta_dict["mean"], dtype=np.float32).reshape(-1)
    std = np.maximum(np.asarray(meta_dict["std"], dtype=np.float32).reshape(-1), 1e-6)
    if mean.shape != (feature_dim,) or std.shape != (feature_dim,):
        raise ValueError(
            f"Invalid mean/std shape in {source_path}: expected ({feature_dim},), "
            f"got {mean.shape} / {std.shape}."
        )
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std)):
        raise ValueError(f"Non-finite normalization stats in {source_path}.")

    threshold = (
        float(override_threshold)
        if override_threshold is not None
        else float(meta_dict.get("threshold", 0.4581))
    )
    seq_len = (
        int(override_seq_len)
        if override_seq_len is not None
        else int(meta_dict.get("seq_len", 30))
    )
    frame_stride = (
        int(override_frame_stride)
        if override_frame_stride is not None
        else int(meta_dict.get("frame_stride", 2))
    )
    if not math.isfinite(threshold) or not (0.0 < threshold < 1.0):
        raise ValueError(f"Decision threshold must be in (0, 1), got {threshold!r}.")

    proj_w_raw = meta_dict.get("proj_feature_weights")
    if proj_w_raw is not None:
        proj_w = np.asarray(proj_w_raw, dtype=np.float32).reshape(-1)
    else:
        proj_w = np.ones((feature_dim,), dtype=np.float32)

    meta = CheckpointMetadata(
        mean=mean,
        std=std,
        threshold=threshold,
        seq_len=seq_len,
        frame_stride=frame_stride,
        raw_dim=raw_dim,
        feature_dim=feature_dim,
        pose_model=str(meta_dict.get("pose_model", "yolo11s-pose.pt")),
        feature_schema=str(meta_dict.get("feature_schema", EXPECTED_FEATURE_SCHEMA)),
        cfg=dict(meta_dict.get("cfg", {})),
        test_metrics=dict(meta_dict.get("test_metrics", {})),
        temperature=float(meta_dict.get("temperature", 1.0)),
        model_type=str(meta_dict.get("model_type", "improved_bilstm")),
        is_ensemble=bool(meta_dict.get("is_ensemble", False)),
        num_members=int(meta_dict.get("num_members", 1)),
    )
    return meta, proj_w


def _load_sidecar_or_embedded_metadata(
    model_path: Path, ort_session: Any | None = None
) -> dict[str, Any]:
    sidecar = metadata_sidecar_path(model_path)
    if sidecar.is_file():
        return json.loads(sidecar.read_text(encoding="utf-8"))
    if ort_session is not None:
        custom_map = ort_session.get_modelmeta().custom_metadata_map or {}
        if "fall_meta_json" in custom_map:
            return json.loads(custom_map["fall_meta_json"])
    raise FileNotFoundError(
        f"Missing metadata sidecar {sidecar} (and no embedded 'fall_meta_json' in {model_path}). "
        f"Re-export with `python3 export_edge.py`."
    )


class OnnxFallClassifier:
    """
    ONNX Runtime inference wrapper for single or multi-seed ensemble fall classifiers.
    Runs cross-platform on macOS (arm64/x86), Linux/Windows CPU, and NVIDIA CUDA.
    """

    backend_name: str = "onnx"

    def __init__(
        self,
        onnx_path: str | Path,
        device: str | torch.device = "auto",
        override_threshold: float | None = None,
        override_seq_len: int | None = None,
        override_frame_stride: int | None = None,
        use_coreml: bool = False,
        intra_op_num_threads: int | None = None,
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "onnxruntime is required for ONNX backend. Install via `pip install onnxruntime`."
            ) from exc

        self.checkpoint_path = Path(onnx_path)
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"ONNX model not found at: {self.checkpoint_path}")

        dev_str = str(device).strip().lower() if device is not None else "auto"
        available = ort.get_available_providers()
        providers: list[str] = []
        if dev_str in ("auto", "cuda") and "CUDAExecutionProvider" in available:
            providers.append("CUDAExecutionProvider")
        if use_coreml and "CoreMLExecutionProvider" in available and dev_str in ("auto", "mps", "coreml"):
            providers.append("CoreMLExecutionProvider")
        providers.append("CPUExecutionProvider")

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if intra_op_num_threads is not None:
            sess_opts.intra_op_num_threads = int(intra_op_num_threads)
        else:
            # Small BiLSTM runs fastest with bounded intra-op threads to avoid thread-pool contention
            sess_opts.intra_op_num_threads = min(4, max(1, (os.cpu_count() or 2) // 2))
        sess_opts.inter_op_num_threads = 1

        self.session = ort.InferenceSession(
            str(self.checkpoint_path), sess_options=sess_opts, providers=providers
        )
        self.active_providers = self.session.get_providers()
        self.device = (
            torch.device("cuda")
            if "CUDAExecutionProvider" in self.active_providers
            else torch.device("cpu")
        )

        self._input_name = self.session.get_inputs()[0].name
        self._output_names = [o.name for o in self.session.get_outputs()]

        raw_meta = _load_sidecar_or_embedded_metadata(self.checkpoint_path, self.session)
        self.meta, self.proj_feature_weights = _parse_edge_metadata(
            raw_meta,
            self.checkpoint_path,
            override_threshold=override_threshold,
            override_seq_len=override_seq_len,
            override_frame_stride=override_frame_stride,
        )

        logger.info(
            "Loaded ONNX %s | providers=%s | members=%d | seq_len=%d threshold=%.4f",
            self.checkpoint_path.name,
            self.active_providers,
            self.meta.num_members,
            self.meta.seq_len,
            self.meta.threshold,
        )

    def _prepare_batch(self, x_standardized: np.ndarray) -> np.ndarray:
        arr = np.asarray(x_standardized, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[None, ...]
        if arr.ndim != 3:
            raise ValueError(
                f"Expected 3D batch (N, T, {self.meta.feature_dim}), got shape {arr.shape}."
            )
        if arr.shape[0] == 0:
            return arr
        if arr.shape[1] == 0 or arr.shape[2] != self.meta.feature_dim:
            raise ValueError(
                f"Expected window shape (N, T>=1, {self.meta.feature_dim}), got {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            arr = np.nan_to_num(arr, nan=0.0, posinf=10.0, neginf=-10.0)
        return np.ascontiguousarray(arr, dtype=np.float32)

    def predict_with_explanation(
        self, x_standardized: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        arr = self._prepare_batch(x_standardized)
        if arr.shape[0] == 0:
            return (
                np.empty((0,), dtype=np.float32),
                np.empty((0, self.meta.seq_len), dtype=np.float32),
                np.empty((0, 17), dtype=np.float32),
            )
        outs = self.session.run(self._output_names, {self._input_name: arr})
        probs = np.asarray(outs[0], dtype=np.float32).reshape(-1)
        if len(outs) >= 2:
            attn = np.asarray(outs[1], dtype=np.float32).reshape(arr.shape[0], arr.shape[1])
        else:
            attn = np.full((arr.shape[0], arr.shape[1]), 1.0 / max(arr.shape[1], 1), dtype=np.float32)

        probs = np.clip(np.nan_to_num(probs, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0).astype(np.float32)
        attn = np.nan_to_num(attn, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        joint_imp = compute_fast_joint_importance(arr, attn, self.proj_feature_weights)
        return probs, attn, joint_imp

    def predict_standardized_batch(self, x_standardized: np.ndarray) -> np.ndarray:
        arr = self._prepare_batch(x_standardized)
        if arr.shape[0] == 0:
            return np.empty((0,), dtype=np.float32)
        outs = self.session.run([self._output_names[0]], {self._input_name: arr})
        probs = np.asarray(outs[0], dtype=np.float32).reshape(-1)
        return np.clip(np.nan_to_num(probs, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0).astype(np.float32)


class TensorRTFallClassifier:
    """
    NVIDIA TensorRT FP16/FP32 engine wrapper (Colab T4 / Jetson / NVIDIA GPU).
    Uses zero-copy PyTorch CUDA tensors for dynamic-batch TensorRT execution.
    """

    backend_name: str = "tensorrt"

    def __init__(
        self,
        engine_path: str | Path,
        override_threshold: float | None = None,
        override_seq_len: int | None = None,
        override_frame_stride: int | None = None,
    ) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "TensorRT backend requires an NVIDIA CUDA GPU (not available on macOS/CPU). "
                "Use `--backend onnx` or `--backend pytorch` on this machine, or run TensorRT on Colab T4 / Jetson."
            )
        try:
            import tensorrt as trt
        except ImportError as exc:
            raise ImportError(
                "NVIDIA `tensorrt` Python package is not installed. "
                "Install on CUDA host (`pip install tensorrt`) or use `--backend onnx`."
            ) from exc

        self.checkpoint_path = Path(engine_path)
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"TensorRT engine not found at: {self.checkpoint_path}")

        self.device = torch.device("cuda")
        raw_meta = _load_sidecar_or_embedded_metadata(self.checkpoint_path)
        self.meta, self.proj_feature_weights = _parse_edge_metadata(
            raw_meta,
            self.checkpoint_path,
            override_threshold=override_threshold,
            override_seq_len=override_seq_len,
            override_frame_stride=override_frame_stride,
        )

        self._trt = trt
        self._logger = trt.Logger(trt.Logger.WARNING)
        self._runtime = trt.Runtime(self._logger)
        self._engine = self._runtime.deserialize_cuda_engine(self.checkpoint_path.read_bytes())
        if self._engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {self.checkpoint_path}")
        self._context = self._engine.create_execution_context()
        self._stream = torch.cuda.Stream()

        # TensorRT 10.x tensor-name API vs 8.x binding API
        self._use_v3 = hasattr(self._context, "execute_async_v3") and hasattr(
            self._engine, "num_io_tensors"
        )
        if self._use_v3:
            self._io_names = [
                self._engine.get_tensor_name(i) for i in range(self._engine.num_io_tensors)
            ]
            self._input_name = next(
                n
                for n in self._io_names
                if self._engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT
            )
            self._output_names = [
                n
                for n in self._io_names
                if self._engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT
            ]
        else:
            self._input_name = self._engine.get_binding_name(0)
            self._output_names = [
                self._engine.get_binding_name(i) for i in range(1, self._engine.num_bindings)
            ]

    def _run_trt(self, arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        bsz, seq_t, fdim = arr.shape
        inp = torch.from_numpy(arr).to(device=self.device, dtype=torch.float32).contiguous()
        out_probs = torch.empty((bsz,), device=self.device, dtype=torch.float32)
        out_attn = torch.empty((bsz, seq_t), device=self.device, dtype=torch.float32)

        with torch.cuda.stream(self._stream):
            if self._use_v3:
                self._context.set_input_shape(self._input_name, (bsz, seq_t, fdim))
                self._context.set_tensor_address(self._input_name, int(inp.data_ptr()))
                self._context.set_tensor_address(self._output_names[0], int(out_probs.data_ptr()))
                if len(self._output_names) >= 2:
                    self._context.set_tensor_address(self._output_names[1], int(out_attn.data_ptr()))
                self._context.execute_async_v3(int(self._stream.cuda_stream))
            else:
                self._context.set_binding_shape(0, (bsz, seq_t, fdim))
                bindings = [int(inp.data_ptr()), int(out_probs.data_ptr())]
                if len(self._output_names) >= 2:
                    bindings.append(int(out_attn.data_ptr()))
                self._context.execute_async_v2(bindings, int(self._stream.cuda_stream))
        self._stream.synchronize()

        probs_np = out_probs.cpu().numpy().astype(np.float32).reshape(-1)
        if len(self._output_names) >= 2:
            attn_np = out_attn.cpu().numpy().astype(np.float32).reshape(bsz, seq_t)
        else:
            attn_np = np.full((bsz, seq_t), 1.0 / max(seq_t, 1), dtype=np.float32)
        return probs_np, attn_np

    def predict_with_explanation(
        self, x_standardized: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        arr = np.asarray(x_standardized, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[None, ...]
        if arr.shape[0] == 0:
            return (
                np.empty((0,), dtype=np.float32),
                np.empty((0, self.meta.seq_len), dtype=np.float32),
                np.empty((0, 17), dtype=np.float32),
            )
        arr = np.ascontiguousarray(np.nan_to_num(arr, nan=0.0, posinf=10.0, neginf=-10.0))
        probs, attn = self._run_trt(arr)
        probs = np.clip(np.nan_to_num(probs, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0).astype(np.float32)
        joint_imp = compute_fast_joint_importance(arr, attn, self.proj_feature_weights)
        return probs, attn, joint_imp

    def predict_standardized_batch(self, x_standardized: np.ndarray) -> np.ndarray:
        probs, _, _ = self.predict_with_explanation(x_standardized)
        return probs


def load_fall_classifier(
    checkpoint_path: str | Path,
    device: str | torch.device = "auto",
    backend: str = "auto",
    override_threshold: float | None = None,
    override_seq_len: int | None = None,
    override_frame_stride: int | None = None,
) -> FallBiLSTMClassifier | OnnxFallClassifier | TensorRTFallClassifier:
    """
    Unified factory loading PyTorch (`.pt`), ONNX Runtime (`.onnx`), or TensorRT (`.engine`)
    fall classifiers. When `backend` explicitly specifies `onnx` or `tensorrt` alongside a
    `.pt` path, automatically checks for a sibling `.onnx` / `.engine` file.
    """
    path = Path(checkpoint_path)
    req_backend = (backend or "auto").strip().lower()
    suffix = path.suffix.lower()

    if req_backend == "auto":
        if suffix == ".onnx":
            req_backend = "onnx"
        elif suffix in (".engine", ".trt", ".plan"):
            req_backend = "tensorrt"
        else:
            req_backend = "pytorch"

    if req_backend == "pytorch":
        return FallBiLSTMClassifier(
            checkpoint_path=path,
            device=device,
            override_threshold=override_threshold,
            override_seq_len=override_seq_len,
            override_frame_stride=override_frame_stride,
        )
    if req_backend == "onnx":
        target = path if suffix == ".onnx" else path.with_suffix(".onnx")
        if not target.is_file():
            raise FileNotFoundError(
                f"ONNX model not found at {target}. Export it first with: "
                f"python3 export_edge.py --checkpoint {path} --format onnx"
            )
        return OnnxFallClassifier(
            onnx_path=target,
            device=device,
            override_threshold=override_threshold,
            override_seq_len=override_seq_len,
            override_frame_stride=override_frame_stride,
        )
    if req_backend == "tensorrt":
        target = path if suffix in (".engine", ".trt", ".plan") else path.with_suffix(".engine")
        if not target.is_file():
            raise FileNotFoundError(
                f"TensorRT engine not found at {target}. Export it on an NVIDIA GPU with: "
                f"python3 export_edge.py --checkpoint {path} --format tensorrt"
            )
        return TensorRTFallClassifier(
            engine_path=target,
            override_threshold=override_threshold,
            override_seq_len=override_seq_len,
            override_frame_stride=override_frame_stride,
        )

    raise ValueError(
        f"Unsupported backend={backend!r}. Choose from: 'auto', 'pytorch', 'onnx', 'tensorrt'."
    )
