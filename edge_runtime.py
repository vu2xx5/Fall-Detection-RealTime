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

from dataclasses import replace
import json
import logging
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

from config import resolve_default_checkpoint
from model import (
    EXPECTED_FEATURE_SCHEMA,
    CheckpointMetadata,
    FallBiLSTMClassifier,
    compute_fast_joint_importance,
    resolve_device,
)

logger = logging.getLogger(__name__)


def _mps_available() -> bool:
    """Return True when PyTorch Apple Silicon MPS execution is available."""
    return bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())


def _is_v4_checkpoint(path: Path) -> bool:
    """Return True when `path` is an existing v4 artifact inside a `models/v4/` directory."""
    return path.is_file() and path.parent.name == "v4" and "v4" in path.stem.lower()


def metadata_sidecar_path(model_path: str | Path) -> Path:
    """Return canonical `<stem>.meta.json` sidecar path for `.onnx` or `.engine` files."""
    p = Path(model_path)
    return p.with_suffix(".meta.json")


def _resolve_named_io_outputs(
    output_names: list[str],
    output_shapes: list[Any] | None = None,
) -> tuple[str, str | None]:
    """
    Resolve `(probs_output_name, attn_output_name)` explicitly by canonical name
    (`"probs"`, `"attn_weights"`) with rank-based fallback so reordered ONNX/TensorRT
    output bindings never swap probability and attention buffers.
    """
    if not output_names:
        raise ValueError("Model graph exposes no output tensors.")
    if len(output_names) == 1:
        return output_names[0], None

    lower_map = {n.strip().lower(): n for n in output_names}
    probs_name = lower_map.get("probs") or lower_map.get("prob")
    attn_name = lower_map.get("attn_weights") or lower_map.get("attn")
    if probs_name is not None and attn_name is not None and probs_name != attn_name:
        return probs_name, attn_name
    if probs_name is not None:
        other = next((n for n in output_names if n != probs_name), None)
        return probs_name, other
    if attn_name is not None:
        other = next((n for n in output_names if n != attn_name), output_names[0])
        return other, attn_name

    if output_shapes and len(output_shapes) == len(output_names):
        ranks: list[int | None] = [
            len(s) if isinstance(s, (list, tuple)) else None for s in output_shapes
        ]
        if 1 in ranks and 2 in ranks:
            return output_names[ranks.index(1)], output_names[ranks.index(2)]
    return output_names[0], output_names[1]


def _parse_edge_metadata(
    meta_dict: dict[str, Any],
    source_path: Path,
    override_threshold: float | None = None,
    override_seq_len: int | None = None,
    override_frame_stride: int | None = None,
) -> tuple[CheckpointMetadata, np.ndarray]:
    feature_dim = int(meta_dict.get("feature_dim", 108))
    raw_dim = int(meta_dict.get("raw_dim", 52))
    if feature_dim < 1 or raw_dim < 1:
        raise ValueError(
            f"Invalid dimensions in {source_path}: feature_dim={feature_dim}, raw_dim={raw_dim}."
        )
    mean = np.asarray(meta_dict["mean"], dtype=np.float32).reshape(-1)
    std_raw = np.asarray(meta_dict["std"], dtype=np.float32).reshape(-1)
    if mean.shape != (feature_dim,) or std_raw.shape != (feature_dim,):
        raise ValueError(
            f"Invalid mean/std shape in {source_path}: expected ({feature_dim},), "
            f"got {mean.shape} / {std_raw.shape}."
        )
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std_raw)):
        raise ValueError(f"Non-finite normalization stats in {source_path}.")
    if np.any(std_raw < 0.0):
        raise ValueError(f"Negative std values in {source_path}.")
    std = np.maximum(std_raw, 1e-6)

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
    temperature = float(meta_dict.get("temperature", 1.0))
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"Temperature must be finite and > 0 in {source_path}, got {temperature!r}.")
    if not math.isfinite(threshold) or not (0.0 < threshold < 1.0):
        raise ValueError(f"Decision threshold must be in (0, 1), got {threshold!r}.")
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1 in {source_path}, got {seq_len!r}.")
    if frame_stride < 1:
        raise ValueError(f"frame_stride must be >= 1 in {source_path}, got {frame_stride!r}.")

    proj_w_raw = meta_dict.get("proj_feature_weights")
    if proj_w_raw is not None:
        proj_w = np.asarray(proj_w_raw, dtype=np.float32).reshape(-1)
        if proj_w.shape != (feature_dim,) or not np.all(np.isfinite(proj_w)):
            logger.warning(
                "Invalid proj_feature_weights in %s; falling back to uniform weights.",
                source_path,
            )
            proj_w = np.ones((feature_dim,), dtype=np.float32)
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
        temperature=temperature,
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
        dev_kind = dev_str.split(":", 1)[0]  # "cuda:0" -> "cuda"
        available = ort.get_available_providers()
        providers: list[str] = []
        if dev_kind in ("auto", "cuda") and "CUDAExecutionProvider" in available:
            providers.append("CUDAExecutionProvider")
        if use_coreml and "CoreMLExecutionProvider" in available and dev_kind in ("auto", "mps", "coreml"):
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

        inp0 = self.session.get_inputs()[0]
        self._input_name = inp0.name
        raw_outs = self.session.get_outputs()
        raw_out_names = [o.name for o in raw_outs]
        raw_out_shapes = [getattr(o, "shape", None) for o in raw_outs]
        probs_name, attn_name = _resolve_named_io_outputs(raw_out_names, raw_out_shapes)
        self._output_names = [probs_name] + ([attn_name] if attn_name is not None else [])

        inp_shape = getattr(inp0, "shape", None)
        self._fixed_seq_len: int | None = None
        self._fixed_feature_dim: int | None = None
        if isinstance(inp_shape, (list, tuple)) and len(inp_shape) == 3:
            if isinstance(inp_shape[1], int) and inp_shape[1] > 0:
                self._fixed_seq_len = int(inp_shape[1])
            if isinstance(inp_shape[2], int) and inp_shape[2] > 0:
                self._fixed_feature_dim = int(inp_shape[2])

        raw_meta = _load_sidecar_or_embedded_metadata(self.checkpoint_path, self.session)
        self.meta, self.proj_feature_weights = _parse_edge_metadata(
            raw_meta,
            self.checkpoint_path,
            override_threshold=override_threshold,
            override_seq_len=override_seq_len,
            override_frame_stride=override_frame_stride,
        )
        if self._fixed_feature_dim is not None and self.meta.feature_dim != self._fixed_feature_dim:
            raise ValueError(
                f"ONNX model {self.checkpoint_path.name} expects feature_dim={self._fixed_feature_dim}, "
                f"got metadata feature_dim={self.meta.feature_dim}."
            )
        if self._fixed_seq_len is not None and self.meta.seq_len != self._fixed_seq_len:
            raise ValueError(
                f"ONNX model {self.checkpoint_path.name} was exported with static seq_len={self._fixed_seq_len}, "
                f"incompatible with requested seq_len={self.meta.seq_len}. "
                f"Re-export ONNX for seq_len={self.meta.seq_len} or use `--backend pytorch`."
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
        fixed_seq_len = getattr(self, "_fixed_seq_len", None)
        if fixed_seq_len is not None and arr.shape[1] != fixed_seq_len:
            raise ValueError(
                f"ONNX model expects static seq_len={fixed_seq_len}, got input shape {arr.shape}."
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
        self._input_binding_idx: int = 0
        self._probs_binding_idx: int = 1
        self._attn_binding_idx: int | None = None
        self._num_bindings: int = 0
        self._profile_max_batch: int | None = None
        self._fixed_seq_len: int | None = None

        if self._use_v3:
            self._io_names = [
                self._engine.get_tensor_name(i) for i in range(self._engine.num_io_tensors)
            ]
            self._input_name = next(
                n
                for n in self._io_names
                if self._engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT
            )
            raw_outputs = [
                n
                for n in self._io_names
                if self._engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT
            ]
            raw_out_shapes = [
                tuple(self._engine.get_tensor_shape(n))
                if hasattr(self._engine, "get_tensor_shape")
                else None
                for n in raw_outputs
            ]
            probs_name, attn_name = _resolve_named_io_outputs(raw_outputs, raw_out_shapes)
            self._output_names = [probs_name] + ([attn_name] if attn_name is not None else [])
            if hasattr(self._engine, "get_tensor_profile_shape"):
                try:
                    min_s, _opt_s, max_s = self._engine.get_tensor_profile_shape(self._input_name, 0)
                    if len(max_s) == 3 and int(max_s[0]) > 0:
                        self._profile_max_batch = int(max_s[0])
                    if len(min_s) == 3 and len(max_s) == 3 and int(min_s[1]) == int(max_s[1]) > 0:
                        self._fixed_seq_len = int(min_s[1])
                except Exception:
                    pass
        else:
            self._num_bindings = int(self._engine.num_bindings)
            input_indices = [
                i
                for i in range(self._num_bindings)
                if (
                    bool(self._engine.binding_is_input(i))
                    if hasattr(self._engine, "binding_is_input")
                    else (i == 0)
                )
            ]
            if not input_indices:
                raise RuntimeError(f"TensorRT engine has no input bindings: {self.checkpoint_path}")
            self._input_binding_idx = input_indices[0]
            self._input_name = self._engine.get_binding_name(self._input_binding_idx)
            output_indices = [i for i in range(self._num_bindings) if i != self._input_binding_idx]
            raw_outputs = [self._engine.get_binding_name(i) for i in output_indices]
            raw_out_shapes = [
                tuple(self._engine.get_binding_shape(i))
                if hasattr(self._engine, "get_binding_shape")
                else None
                for i in output_indices
            ]
            probs_name, attn_name = _resolve_named_io_outputs(raw_outputs, raw_out_shapes)
            self._output_names = [probs_name] + ([attn_name] if attn_name is not None else [])
            name_to_idx = {self._engine.get_binding_name(i): i for i in output_indices}
            self._probs_binding_idx = name_to_idx[probs_name]
            self._attn_binding_idx = name_to_idx[attn_name] if attn_name is not None else None
            if hasattr(self._engine, "get_profile_shape"):
                try:
                    min_s, _opt_s, max_s = self._engine.get_profile_shape(0, self._input_binding_idx)
                    if len(max_s) == 3 and int(max_s[0]) > 0:
                        self._profile_max_batch = int(max_s[0])
                    if len(min_s) == 3 and len(max_s) == 3 and int(min_s[1]) == int(max_s[1]) > 0:
                        self._fixed_seq_len = int(min_s[1])
                except Exception:
                    pass

        if self._fixed_seq_len is not None and self.meta.seq_len != self._fixed_seq_len:
            raise ValueError(
                f"TensorRT engine {self.checkpoint_path.name} has fixed seq_len={self._fixed_seq_len}, "
                f"incompatible with requested seq_len={self.meta.seq_len}."
            )

    def _run_trt_chunk(self, arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        bsz, seq_t, fdim = arr.shape
        inp = torch.from_numpy(arr).to(device=self.device, dtype=torch.float32).contiguous()
        out_probs = torch.empty((bsz,), device=self.device, dtype=torch.float32)
        out_attn = torch.empty((bsz, seq_t), device=self.device, dtype=torch.float32)

        # `inp` (H2D copy) and the output buffers were enqueued on the caller's current stream;
        # make the private TRT stream wait for them (captured BEFORE switching streams, since
        # inside `torch.cuda.stream(...)` current_stream() returns the TRT stream itself).
        caller_stream = torch.cuda.current_stream(self.device)
        with torch.cuda.stream(self._stream):
            self._stream.wait_stream(caller_stream)
            if self._use_v3:
                self._context.set_input_shape(self._input_name, (bsz, seq_t, fdim))
                self._context.set_tensor_address(self._input_name, int(inp.data_ptr()))
                self._context.set_tensor_address(self._output_names[0], int(out_probs.data_ptr()))
                if len(self._output_names) >= 2:
                    self._context.set_tensor_address(self._output_names[1], int(out_attn.data_ptr()))
                self._context.execute_async_v3(int(self._stream.cuda_stream))
            else:
                self._context.set_binding_shape(self._input_binding_idx, (bsz, seq_t, fdim))
                num_b = max(
                    self._num_bindings,
                    self._input_binding_idx + 1,
                    self._probs_binding_idx + 1,
                    (self._attn_binding_idx + 1) if self._attn_binding_idx is not None else 0,
                )
                bindings = [0] * num_b
                bindings[self._input_binding_idx] = int(inp.data_ptr())
                bindings[self._probs_binding_idx] = int(out_probs.data_ptr())
                if self._attn_binding_idx is not None:
                    bindings[self._attn_binding_idx] = int(out_attn.data_ptr())
                self._context.execute_async_v2(bindings, int(self._stream.cuda_stream))
        self._stream.synchronize()

        probs_np = out_probs.cpu().numpy().astype(np.float32).reshape(-1)
        if len(self._output_names) >= 2:
            attn_np = out_attn.cpu().numpy().astype(np.float32).reshape(bsz, seq_t)
        else:
            attn_np = np.full((bsz, seq_t), 1.0 / max(seq_t, 1), dtype=np.float32)
        return probs_np, attn_np

    def _run_trt(self, arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        max_b = getattr(self, "_profile_max_batch", None)
        if isinstance(max_b, int) and max_b > 0 and arr.shape[0] > max_b:
            p_chunks: list[np.ndarray] = []
            a_chunks: list[np.ndarray] = []
            for start in range(0, arr.shape[0], max_b):
                pc, ac = self._run_trt_chunk(np.ascontiguousarray(arr[start : start + max_b]))
                p_chunks.append(pc)
                a_chunks.append(ac)
            return np.concatenate(p_chunks, axis=0), np.concatenate(a_chunks, axis=0)
        return self._run_trt_chunk(arr)

    def predict_with_explanation(
        self, x_standardized: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        arr = np.asarray(x_standardized, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[None, ...]
        if arr.ndim != 3:
            raise ValueError(
                f"Expected 3D batch (N, T, {self.meta.feature_dim}), got shape {arr.shape}."
            )
        if arr.shape[0] == 0:
            return (
                np.empty((0,), dtype=np.float32),
                np.empty((0, self.meta.seq_len), dtype=np.float32),
                np.empty((0, 17), dtype=np.float32),
            )
        if arr.shape[1] == 0 or arr.shape[2] != self.meta.feature_dim:
            raise ValueError(
                f"Expected window shape (N, T>=1, {self.meta.feature_dim}), got {arr.shape}."
            )
        fixed_seq_len = getattr(self, "_fixed_seq_len", None)
        if fixed_seq_len is not None and arr.shape[1] != fixed_seq_len:
            raise ValueError(
                f"TensorRT engine expects fixed seq_len={fixed_seq_len}, got input shape {arr.shape}."
            )
        arr = np.ascontiguousarray(np.nan_to_num(arr, nan=0.0, posinf=10.0, neginf=-10.0))
        probs, attn = self._run_trt(arr)
        probs = np.clip(np.nan_to_num(probs, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0).astype(np.float32)
        attn = np.nan_to_num(attn, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        joint_imp = compute_fast_joint_importance(arr, attn, self.proj_feature_weights)
        return probs, attn, joint_imp

    def predict_standardized_batch(self, x_standardized: np.ndarray) -> np.ndarray:
        probs, _, _ = self.predict_with_explanation(x_standardized)
        return probs


class AdaptiveCascadeFallClassifier:
    """
    All-in-One 2-Stage Adaptive Cascade + Auto-MPS Fall Classifier (`--model-profile auto`).

    Stage 1 (`fast_clf`, e.g. ST-GCN v4 ONNX, ~3.15 ms CPU) screens every sliding window.
    Only windows whose Stage-1 fall probability reaches `gate_threshold` escalate to Stage 2
    (`accurate_clf`, e.g. 9-member Heterogeneous Ensemble, thr=0.5582). When an escalated
    batch contains `>= mps_batch_threshold` people on Apple Silicon and `accurate_mps_path`
    exists on disk, Stage 2 lazily loads a PyTorch MPS instance once for multi-person speedup.

    Exposes the exact classifier contract used by `MultiPersonFallTracker`:
      - `.meta`, `.backend_name`, `.device`, `.checkpoint_path`, `.active_providers`
      - `.predict_standardized_batch(x)` & `.predict_with_explanation(x)`
      - `.cascade_stats()` telemetry summary
    """

    def __init__(
        self,
        fast_clf: FallBiLSTMClassifier | OnnxFallClassifier | TensorRTFallClassifier,
        accurate_clf: FallBiLSTMClassifier | OnnxFallClassifier | TensorRTFallClassifier,
        gate_threshold: float = 0.20,
        mps_batch_threshold: int = 3,
        accurate_mps_path: str | Path | None = None,
        override_threshold: float | None = None,
        override_seq_len: int | None = None,
        override_frame_stride: int | None = None,
        allow_mps: bool = True,
    ) -> None:
        gate_thr = float(gate_threshold)
        if not math.isfinite(gate_thr) or not (0.0 <= gate_thr <= 1.0):
            raise ValueError(
                f"gate_threshold must be finite and in [0.0, 1.0], got {gate_threshold!r}."
            )
        mps_thr = int(mps_batch_threshold)
        if mps_thr < 1:
            raise ValueError(
                f"mps_batch_threshold must be >= 1, got {mps_batch_threshold!r}."
            )

        if fast_clf.meta.feature_dim != accurate_clf.meta.feature_dim:
            raise ValueError(
                f"Stage-1 feature_dim={fast_clf.meta.feature_dim} does not match "
                f"Stage-2 feature_dim={accurate_clf.meta.feature_dim}."
            )
        if fast_clf.meta.seq_len != accurate_clf.meta.seq_len:
            raise ValueError(
                f"Stage-1 seq_len={fast_clf.meta.seq_len} does not match "
                f"Stage-2 seq_len={accurate_clf.meta.seq_len}."
            )

        self.fast_clf = fast_clf
        self.accurate_clf = accurate_clf
        self.mps_batch_threshold: int = mps_thr

        # Canonical contract inherits Stage-2 accurate metadata (thr=0.5582, mean/std, 9 members)
        # and applies explicit runtime overrides so direct instantiation matches factory behavior.
        meta = accurate_clf.meta
        if override_threshold is not None:
            ov_thr = float(override_threshold)
            if not math.isfinite(ov_thr) or not (0.0 < ov_thr < 1.0):
                raise ValueError(
                    f"override_threshold must be finite and strictly in (0, 1), got {override_threshold!r}."
                )
            meta = replace(meta, threshold=ov_thr)
        if override_seq_len is not None:
            ov_seq = int(override_seq_len)
            if ov_seq < 1:
                raise ValueError(f"override_seq_len must be >= 1, got {override_seq_len!r}.")
            if ov_seq != fast_clf.meta.seq_len or ov_seq != accurate_clf.meta.seq_len:
                raise ValueError(
                    f"override_seq_len={ov_seq} does not match loaded Stage-1/Stage-2 seq_len "
                    f"({fast_clf.meta.seq_len}/{accurate_clf.meta.seq_len})."
                )
            meta = replace(meta, seq_len=ov_seq)
        if override_frame_stride is not None:
            ov_stride = int(override_frame_stride)
            if ov_stride < 1:
                raise ValueError(
                    f"override_frame_stride must be >= 1, got {override_frame_stride!r}."
                )
            meta = replace(meta, frame_stride=ov_stride)
        self.meta: CheckpointMetadata = meta

        # Clamp Stage-1 gate_threshold <= decision threshold so Stage-1-only samples can never
        # exceed meta.threshold without Stage-2 verification (e.g. when --threshold < 0.20).
        eff_gate_thr = min(gate_thr, float(self.meta.threshold))
        if eff_gate_thr < gate_thr:
            logger.info(
                "AdaptiveCascade clamped gate_threshold %.4f -> %.4f to stay <= decision threshold %.4f.",
                gate_thr,
                eff_gate_thr,
                self.meta.threshold,
            )
        self.gate_threshold: float = eff_gate_thr
        self.device = accurate_clf.device
        acc_ckpt = getattr(accurate_clf, "checkpoint_path", None)
        self.checkpoint_path: Path = Path(acc_ckpt) if acc_ckpt is not None else Path("<cascade>")
        fast_ckpt = getattr(fast_clf, "checkpoint_path", None)
        self.fast_checkpoint_path: Path | None = Path(fast_ckpt) if fast_ckpt is not None else None
        self.active_providers: list[str] = list(getattr(accurate_clf, "active_providers", []) or [])
        self.proj_feature_weights: np.ndarray = np.asarray(
            getattr(
                accurate_clf,
                "proj_feature_weights",
                np.ones((self.meta.feature_dim,), dtype=np.float32),
            ),
            dtype=np.float32,
        )

        acc_backend = str(getattr(accurate_clf, "backend_name", "onnx") or "onnx").strip().lower()
        self._base_backend_name: str = f"cascade-{acc_backend}"
        self.backend_name: str = self._base_backend_name

        # Exact affine re-standardization from accurate_clf (caller) space -> fast_clf space:
        #   x_raw      = x_acc * acc_std + acc_mean
        #   x_for_fast = (x_raw - fast_mean) / fast_std
        #              = x_acc * (acc_std / fast_std) + (acc_mean - fast_mean) / fast_std
        acc_mean = np.asarray(accurate_clf.meta.mean, dtype=np.float32).reshape(-1)
        acc_std = np.maximum(np.asarray(accurate_clf.meta.std, dtype=np.float32).reshape(-1), 1e-6)
        fast_mean = np.asarray(fast_clf.meta.mean, dtype=np.float32).reshape(-1)
        fast_std = np.maximum(np.asarray(fast_clf.meta.std, dtype=np.float32).reshape(-1), 1e-6)
        re_scale = (acc_std / fast_std).astype(np.float32)
        re_shift = ((acc_mean - fast_mean) / fast_std).astype(np.float32)
        self._needs_fast_rescale: bool = bool(
            float(np.max(np.abs(re_scale - 1.0))) > 1e-5
            or float(np.max(np.abs(re_shift))) > 1e-5
        )
        self._fast_re_scale: np.ndarray = re_scale.reshape(1, 1, -1)
        self._fast_re_shift: np.ndarray = re_shift.reshape(1, 1, -1)

        # Lazy Apple Silicon MPS Stage-2 accelerator state
        self._accurate_mps_path: Path | None = (
            Path(accurate_mps_path) if accurate_mps_path is not None else None
        )
        self._allow_mps: bool = bool(allow_mps)
        self._override_threshold = override_threshold
        self._override_seq_len = override_seq_len
        self._override_frame_stride = override_frame_stride
        self._mps_clf: FallBiLSTMClassifier | None = None
        self._mps_load_failed: bool = False
        self._mps_needs_rescale: bool = False
        self._mps_re_scale: np.ndarray | None = None
        self._mps_re_shift: np.ndarray | None = None

        # Telemetry counters
        self.total_samples: int = 0
        self.stage1_only_samples: int = 0
        self.stage2_escalated_samples: int = 0
        self.mps_batch_calls: int = 0

        logger.info(
            "Initialized AdaptiveCascade | stage1=%s (rescale=%s) -> stage2=%s "
            "| gate=%.2f mps_batch>=%d mps_path=%s",
            self.fast_checkpoint_path.name if self.fast_checkpoint_path else "<in-memory>",
            self._needs_fast_rescale,
            self.checkpoint_path.name,
            self.gate_threshold,
            self.mps_batch_threshold,
            self._accurate_mps_path.name if self._accurate_mps_path else "none",
        )

    def reset_cascade_stats(self) -> None:
        """Reset cascade escalation telemetry counters to zero."""
        self.total_samples = 0
        self.stage1_only_samples = 0
        self.stage2_escalated_samples = 0
        self.mps_batch_calls = 0

    def cascade_stats(self) -> dict[str, Any]:
        """Return live telemetry for Stage-1 screening, Stage-2 escalation, and MPS batching."""
        esc_rate = (
            float(self.stage2_escalated_samples) / float(self.total_samples)
            if self.total_samples > 0
            else 0.0
        )
        return {
            "total_samples": int(self.total_samples),
            "stage1_only_samples": int(self.stage1_only_samples),
            "stage2_escalated_samples": int(self.stage2_escalated_samples),
            "escalation_rate": esc_rate,
            "mps_batch_calls": int(self.mps_batch_calls),
            "mps_loaded": self._mps_clf is not None,
            "gate_threshold": float(self.gate_threshold),
        }

    def _prepare_batch(self, x_standardized: np.ndarray) -> np.ndarray:
        arr = np.asarray(x_standardized, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[None, ...]
        if arr.ndim != 3:
            raise ValueError(
                f"Expected 3D batch (N, T, {self.meta.feature_dim}) or "
                f"2D window (T, {self.meta.feature_dim}), got shape {arr.shape}."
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

    def _to_fast_standardized(self, x_acc: np.ndarray) -> np.ndarray:
        if not self._needs_fast_rescale:
            return x_acc
        return np.ascontiguousarray(
            x_acc * self._fast_re_scale + self._fast_re_shift,
            dtype=np.float32,
        )

    def _to_mps_standardized(self, x_acc: np.ndarray) -> np.ndarray:
        if (
            not self._mps_needs_rescale
            or self._mps_re_scale is None
            or self._mps_re_shift is None
        ):
            return x_acc
        return np.ascontiguousarray(
            x_acc * self._mps_re_scale + self._mps_re_shift,
            dtype=np.float32,
        )

    def _get_mps_classifier(self) -> FallBiLSTMClassifier | None:
        if self._mps_clf is not None:
            return self._mps_clf
        if self._mps_load_failed or not self._allow_mps:
            return None
        if self._accurate_mps_path is None or not self._accurate_mps_path.is_file():
            return None
        if not _mps_available():
            return None

        try:
            mps_clf = FallBiLSTMClassifier(
                checkpoint_path=self._accurate_mps_path,
                device="mps",
                override_threshold=self._override_threshold,
                override_seq_len=self._override_seq_len,
                override_frame_stride=self._override_frame_stride,
            )
            mps_meta = getattr(mps_clf, "meta", None)
            if mps_meta is not None:
                mps_fdim = int(getattr(mps_meta, "feature_dim", self.meta.feature_dim))
                if mps_fdim != self.meta.feature_dim:
                    raise ValueError(
                        f"MPS checkpoint feature_dim={mps_fdim} != {self.meta.feature_dim}."
                    )
                raw_m_mean = getattr(mps_meta, "mean", None)
                raw_m_std = getattr(mps_meta, "std", None)
                if raw_m_mean is not None and raw_m_std is not None:
                    acc_mean = np.asarray(self.meta.mean, dtype=np.float32).reshape(-1)
                    acc_std = np.maximum(
                        np.asarray(self.meta.std, dtype=np.float32).reshape(-1), 1e-6
                    )
                    m_mean = np.asarray(raw_m_mean, dtype=np.float32).reshape(-1)
                    m_std = np.maximum(np.asarray(raw_m_std, dtype=np.float32).reshape(-1), 1e-6)
                    m_scale = (acc_std / m_std).astype(np.float32)
                    m_shift = ((acc_mean - m_mean) / m_std).astype(np.float32)
                    self._mps_needs_rescale = bool(
                        float(np.max(np.abs(m_scale - 1.0))) > 1e-5
                        or float(np.max(np.abs(m_shift))) > 1e-5
                    )
                    self._mps_re_scale = m_scale.reshape(1, 1, -1)
                    self._mps_re_shift = m_shift.reshape(1, 1, -1)

            self._mps_clf = mps_clf
            self.backend_name = f"{self._base_backend_name}+mps"
            logger.info(
                "AdaptiveCascade activated lazy MPS Stage-2 accelerator (%s) for escalated batch >= %d",
                self._accurate_mps_path.name,
                self.mps_batch_threshold,
            )
            return self._mps_clf
        except Exception as exc:
            self._mps_load_failed = True
            logger.warning(
                "Lazy MPS Stage-2 load failed for %s (%s); staying on %s.",
                self._accurate_mps_path,
                exc,
                self._base_backend_name,
            )
            return None

    def _run_stage2_probs(self, x_esc: np.ndarray) -> np.ndarray:
        if x_esc.shape[0] >= self.mps_batch_threshold:
            mps_clf = self._get_mps_classifier()
            if mps_clf is not None:
                try:
                    p_mps = mps_clf.predict_standardized_batch(self._to_mps_standardized(x_esc))
                    self.mps_batch_calls += 1
                    return np.clip(
                        np.nan_to_num(
                            np.asarray(p_mps, dtype=np.float32).reshape(-1),
                            nan=0.0,
                            posinf=1.0,
                            neginf=0.0,
                        ),
                        0.0,
                        1.0,
                    ).astype(np.float32)
                except Exception as exc:
                    logger.warning(
                        "MPS Stage-2 inference failed (%s); falling back to %s.",
                        exc,
                        self._base_backend_name,
                    )
                    self._mps_clf = None
                    self._mps_load_failed = True
                    self.backend_name = self._base_backend_name

        p_acc = self.accurate_clf.predict_standardized_batch(x_esc)
        return np.clip(
            np.nan_to_num(
                np.asarray(p_acc, dtype=np.float32).reshape(-1),
                nan=0.0,
                posinf=1.0,
                neginf=0.0,
            ),
            0.0,
            1.0,
        ).astype(np.float32)

    def _run_stage2_with_explanation(
        self, x_esc: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        bsz, seq_t = int(x_esc.shape[0]), int(x_esc.shape[1])
        if bsz >= self.mps_batch_threshold:
            mps_clf = self._get_mps_classifier()
            if mps_clf is not None:
                try:
                    p_mps, attn_mps, joint_mps = mps_clf.predict_with_explanation(
                        self._to_mps_standardized(x_esc)
                    )
                    self.mps_batch_calls += 1
                    p_mps = np.clip(
                        np.nan_to_num(
                            np.asarray(p_mps, dtype=np.float32).reshape(-1),
                            nan=0.0,
                            posinf=1.0,
                            neginf=0.0,
                        ),
                        0.0,
                        1.0,
                    ).astype(np.float32)
                    attn_mps = np.nan_to_num(
                        np.asarray(attn_mps, dtype=np.float32).reshape(bsz, seq_t),
                        nan=0.0,
                        posinf=0.0,
                        neginf=0.0,
                    ).astype(np.float32)
                    joint_mps = np.nan_to_num(
                        np.asarray(joint_mps, dtype=np.float32).reshape(bsz, 17),
                        nan=0.0,
                        posinf=0.0,
                        neginf=0.0,
                    ).astype(np.float32)
                    return p_mps, attn_mps, joint_mps
                except Exception as exc:
                    logger.warning(
                        "MPS Stage-2 explain inference failed (%s); falling back to %s.",
                        exc,
                        self._base_backend_name,
                    )
                    self._mps_clf = None
                    self._mps_load_failed = True
                    self.backend_name = self._base_backend_name

        p_acc, attn_acc, joint_acc = self.accurate_clf.predict_with_explanation(x_esc)
        p_acc = np.clip(
            np.nan_to_num(
                np.asarray(p_acc, dtype=np.float32).reshape(-1),
                nan=0.0,
                posinf=1.0,
                neginf=0.0,
            ),
            0.0,
            1.0,
        ).astype(np.float32)
        attn_acc = np.nan_to_num(
            np.asarray(attn_acc, dtype=np.float32).reshape(bsz, seq_t),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).astype(np.float32)
        joint_acc = np.nan_to_num(
            np.asarray(joint_acc, dtype=np.float32).reshape(bsz, 17),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).astype(np.float32)
        return p_acc, attn_acc, joint_acc

    def predict_standardized_batch(self, x_standardized: np.ndarray) -> np.ndarray:
        x_acc = self._prepare_batch(x_standardized)
        if x_acc.shape[0] == 0:
            return np.empty((0,), dtype=np.float32)

        x_fast = self._to_fast_standardized(x_acc)
        p_fast = np.clip(
            np.nan_to_num(
                np.asarray(
                    self.fast_clf.predict_standardized_batch(x_fast), dtype=np.float32
                ).reshape(-1),
                nan=0.0,
                posinf=1.0,
                neginf=0.0,
            ),
            0.0,
            1.0,
        ).astype(np.float32)

        esc_idx = np.flatnonzero(p_fast >= self.gate_threshold)
        n_total = int(x_acc.shape[0])
        n_esc = int(esc_idx.size)
        self.total_samples += n_total
        self.stage2_escalated_samples += n_esc
        self.stage1_only_samples += n_total - n_esc

        if n_esc == 0:
            return p_fast

        probs = p_fast.copy()
        x_esc = np.ascontiguousarray(x_acc[esc_idx], dtype=np.float32)
        probs[esc_idx] = self._run_stage2_probs(x_esc)
        return probs

    def predict_with_explanation(
        self, x_standardized: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x_acc = self._prepare_batch(x_standardized)
        if x_acc.shape[0] == 0:
            return (
                np.empty((0,), dtype=np.float32),
                np.empty((0, self.meta.seq_len), dtype=np.float32),
                np.empty((0, 17), dtype=np.float32),
            )

        bsz, seq_t = int(x_acc.shape[0]), int(x_acc.shape[1])
        x_fast = self._to_fast_standardized(x_acc)
        p_fast_raw, attn_fast_raw, joint_fast_raw = self.fast_clf.predict_with_explanation(x_fast)
        p_fast = np.clip(
            np.nan_to_num(
                np.asarray(p_fast_raw, dtype=np.float32).reshape(-1),
                nan=0.0,
                posinf=1.0,
                neginf=0.0,
            ),
            0.0,
            1.0,
        ).astype(np.float32)
        attn_fast = np.nan_to_num(
            np.asarray(attn_fast_raw, dtype=np.float32).reshape(bsz, seq_t),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).astype(np.float32)
        joint_fast = np.nan_to_num(
            np.asarray(joint_fast_raw, dtype=np.float32).reshape(bsz, 17),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).astype(np.float32)

        esc_idx = np.flatnonzero(p_fast >= self.gate_threshold)
        n_esc = int(esc_idx.size)
        self.total_samples += bsz
        self.stage2_escalated_samples += n_esc
        self.stage1_only_samples += bsz - n_esc

        if n_esc == 0:
            return p_fast, attn_fast, joint_fast

        probs = p_fast.copy()
        attn = attn_fast.copy()
        joint_imp = joint_fast.copy()
        x_esc = np.ascontiguousarray(x_acc[esc_idx], dtype=np.float32)
        p_acc, attn_acc, joint_acc = self._run_stage2_with_explanation(x_esc)
        probs[esc_idx] = p_acc
        attn[esc_idx] = attn_acc
        joint_imp[esc_idx] = joint_acc
        return probs, attn, joint_imp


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
        target = (
            path.with_suffix(".pt")
            if suffix in (".onnx", ".engine", ".trt", ".plan")
            else path
        )
        if not target.is_file():
            raise FileNotFoundError(
                f"PyTorch checkpoint not found at {target} (requested backend='pytorch' for {path})."
            )
        return FallBiLSTMClassifier(
            checkpoint_path=target,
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
        if suffix in (".engine", ".trt", ".plan"):
            target = path
        else:
            trt_candidates = [path.with_suffix(ext) for ext in (".engine", ".trt", ".plan")]
            target = next((c for c in trt_candidates if c.is_file()), trt_candidates[0])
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


def load_all_in_one_classifier(
    device: str | torch.device = "auto",
    backend: str = "auto",
    gate_threshold: float = 0.20,
    mps_batch_threshold: int = 3,
    override_threshold: float | None = None,
    override_seq_len: int | None = None,
    override_frame_stride: int | None = None,
    base_dir: Path | str | None = None,
) -> (
    AdaptiveCascadeFallClassifier
    | FallBiLSTMClassifier
    | OnnxFallClassifier
    | TensorRTFallClassifier
):
    """
    Factory for the All-in-One (`auto`) 2-Stage Adaptive Cascade classifier.

    Resolves Stage-1 (`fast`: ST-GCN v4) and Stage-2 (`accurate`: 9-member Heterogeneous
    Ensemble v4) checkpoints for the requested `backend`, plus an optional PyTorch `.pt`
    path for lazy Apple Silicon MPS acceleration when escalated batches reach
    `mps_batch_threshold`.

    If BOTH distinct v4 weights exist on disk, returns `AdaptiveCascadeFallClassifier`.
    Otherwise (e.g., fresh Git clones without `models/v4/`), falls back gracefully to
    `load_fall_classifier(accurate_path, ...)` so startup never fails.
    """
    fast_path = Path(resolve_default_checkpoint("fast", backend=backend, base_dir=base_dir))
    accurate_path = Path(
        resolve_default_checkpoint("accurate", backend=backend, base_dir=base_dir)
    )

    has_distinct_v4 = (
        _is_v4_checkpoint(fast_path)
        and _is_v4_checkpoint(accurate_path)
        and fast_path.resolve() != accurate_path.resolve()
    )
    if not has_distinct_v4:
        fallback_backend = backend
        req_b = str(backend or "auto").strip().lower()
        if accurate_path.suffix.lower() == ".pt" and req_b in ("auto", "onnx", "tensorrt"):
            has_sibling_target = (
                any(accurate_path.with_suffix(ext).is_file() for ext in (".engine", ".trt", ".plan"))
                if req_b == "tensorrt"
                else accurate_path.with_suffix(".onnx").is_file()
            )
            if not has_sibling_target:
                fallback_backend = "pytorch"
        logger.info(
            "All-in-One cascade v4 weights incomplete (stage1=%s, stage2=%s); "
            "falling back to single classifier %s (backend=%s).",
            fast_path.name,
            accurate_path.name,
            accurate_path.name,
            fallback_backend,
        )
        return load_fall_classifier(
            checkpoint_path=accurate_path,
            device=device,
            backend=fallback_backend,
            override_threshold=override_threshold,
            override_seq_len=override_seq_len,
            override_frame_stride=override_frame_stride,
        )

    fast_clf = load_fall_classifier(
        checkpoint_path=fast_path,
        device=device,
        backend=backend,
        override_threshold=None,
        override_seq_len=override_seq_len,
        override_frame_stride=override_frame_stride,
    )
    accurate_clf = load_fall_classifier(
        checkpoint_path=accurate_path,
        device=device,
        backend=backend,
        override_threshold=override_threshold,
        override_seq_len=override_seq_len,
        override_frame_stride=override_frame_stride,
    )

    accurate_mps_path: Path | None = None
    mps_candidate = Path(
        resolve_default_checkpoint("accurate", backend="pytorch", base_dir=base_dir)
    )
    if _is_v4_checkpoint(mps_candidate) and mps_candidate.suffix.lower() == ".pt":
        accurate_mps_path = mps_candidate

    dev_str = str(device).strip().lower() if device is not None else "auto"
    acc_dev_str = str(getattr(accurate_clf, "device", "")).strip().lower()
    allow_mps = (dev_str == "auto" or dev_str.startswith("mps")) and not acc_dev_str.startswith(
        "mps"
    )

    return AdaptiveCascadeFallClassifier(
        fast_clf=fast_clf,
        accurate_clf=accurate_clf,
        gate_threshold=gate_threshold,
        mps_batch_threshold=mps_batch_threshold,
        accurate_mps_path=accurate_mps_path,
        override_threshold=override_threshold,
        override_seq_len=override_seq_len,
        override_frame_stride=override_frame_stride,
        allow_mps=allow_mps,
    )
