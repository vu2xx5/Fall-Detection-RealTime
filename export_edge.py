"""
Edge Acceleration Exporter (Direction 04): PyTorch -> ONNX (FP32 / INT8) & TensorRT FP16.

Supports both Single (`fall_bilstm_v2.pt`, `fall_bilstm_v3_best.pt`) and Multi-Seed Ensemble
(`fall_bilstm_v3_ensemble.pt`) classifiers by baking per-member affine standardization,
temperature scaling, probability averaging, and attention averaging into ONE unified graph:
  Input:  `input`        -> float32 `(B, seq_len, 108)`
  Output: `probs`        -> float32 `(B,)`
          `attn_weights` -> float32 `(B, seq_len)`
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from edge_runtime import OnnxFallClassifier, metadata_sidecar_path
from model import FallBiLSTMClassifier

logger = logging.getLogger(__name__)


class UnifiedEdgeExportModule(nn.Module):
    """Wraps a single or multi-seed FallBiLSTMClassifier into a clean ONNX/TRT module."""

    def __init__(self, classifier: FallBiLSTMClassifier) -> None:
        super().__init__()
        self.is_ensemble = bool(classifier.meta.is_ensemble)
        self.members = nn.ModuleList([m.to("cpu").eval() for m in classifier.members])
        for idx, (sc, sh, temp, wt) in enumerate(
            zip(
                classifier._member_scales,
                classifier._member_shifts,
                classifier._member_temps,
                classifier._member_weights,
            )
        ):
            self.register_buffer(f"scale_{idx}", sc.detach().cpu().float())
            self.register_buffer(f"shift_{idx}", sh.detach().cpu().float())
            self.register_buffer(f"inv_temp_{idx}", torch.tensor(1.0 / float(temp), dtype=torch.float32))
            self.register_buffer(f"weight_{idx}", torch.tensor(float(wt), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        prob_accum: torch.Tensor | None = None
        attn_accum: torch.Tensor | None = None
        for idx, net in enumerate(self.members):
            scale_k = getattr(self, f"scale_{idx}")
            shift_k = getattr(self, f"shift_{idx}")
            inv_temp_k = getattr(self, f"inv_temp_{idx}")
            weight_k = getattr(self, f"weight_{idx}")

            xk = x * scale_k + shift_k if self.is_ensemble else x
            logits_k, attn_k = net.forward_with_attention(xk)
            probs_k = torch.sigmoid(logits_k * inv_temp_k)
            prob_accum = probs_k * weight_k if prob_accum is None else (prob_accum + probs_k * weight_k)
            attn_accum = attn_k * weight_k if attn_accum is None else (attn_accum + attn_k * weight_k)
        return prob_accum, attn_accum


def _build_sidecar_dict(clf: FallBiLSTMClassifier) -> dict[str, Any]:
    return {
        "mean": clf.meta.mean.astype(np.float32).tolist(),
        "std": clf.meta.std.astype(np.float32).tolist(),
        "threshold": float(clf.meta.threshold),
        "temperature": float(clf.meta.temperature),
        "seq_len": int(clf.meta.seq_len),
        "frame_stride": int(clf.meta.frame_stride),
        "raw_dim": int(clf.meta.raw_dim),
        "feature_dim": int(clf.meta.feature_dim),
        "pose_model": clf.meta.pose_model,
        "feature_schema": clf.meta.feature_schema,
        "model_type": clf.meta.model_type,
        "is_ensemble": bool(clf.meta.is_ensemble),
        "num_members": int(clf.meta.num_members),
        "cfg": clf.meta.cfg,
        "test_metrics": clf.meta.test_metrics,
        "proj_feature_weights": clf.proj_feature_weights.astype(np.float32).tolist(),
    }


def _set_onnx_meta_prop(onnx_model: Any, key: str, value: str) -> None:
    """Set or replace a single metadata property inside an ONNX ModelProto."""
    for prop in onnx_model.metadata_props:
        if prop.key == key:
            prop.value = value
            return
    prop = onnx_model.metadata_props.add()
    prop.key = key
    prop.value = value


def _extract_embedded_onnx_meta_json(onnx_path: Path) -> str | None:
    """Best-effort extraction of embedded `fall_meta_json` from an `.onnx` file."""
    try:
        import onnx

        model = onnx.load(str(onnx_path), load_external_data=False)
        for prop in model.metadata_props:
            if prop.key == "fall_meta_json" and prop.value:
                return str(prop.value)
    except Exception:
        pass
    return None


def quantize_onnx_int8(
    onnx_path: str | Path,
    output_int8_path: str | Path | None = None,
    sidecar_dict: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Dynamically quantize an exported FP32 `.onnx` classifier to QUInt8 while preserving metadata."""
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    src_onnx = Path(onnx_path)
    if not src_onnx.is_file():
        raise FileNotFoundError(f"ONNX model not found at: {src_onnx}")

    int8_path = Path(output_int8_path) if output_int8_path else src_onnx.with_name(src_onnx.stem + "_int8.onnx")
    int8_path.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        model_input=str(src_onnx),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
    )

    meta_payload = sidecar_dict
    if meta_payload is None:
        src_sidecar = metadata_sidecar_path(src_onnx)
        if src_sidecar.is_file():
            meta_payload = json.loads(src_sidecar.read_text(encoding="utf-8"))
        else:
            raw_meta = _extract_embedded_onnx_meta_json(src_onnx)
            if raw_meta:
                meta_payload = json.loads(raw_meta)

    int8_meta_path = metadata_sidecar_path(int8_path)
    if meta_payload is not None:
        meta_json = json.dumps(meta_payload)
        int8_model = onnx.load(str(int8_path))
        _set_onnx_meta_prop(int8_model, "fall_meta_json", meta_json)
        onnx.save(int8_model, str(int8_path))
        int8_meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

    return {
        "onnx_path": str(int8_path),
        "meta_path": str(int8_meta_path) if meta_payload is not None else None,
        "size_mb": round(int8_path.stat().st_size / (1024 * 1024), 4),
    }


def export_classifier_onnx(
    checkpoint_path: str | Path,
    output_onnx_path: str | Path | None = None,
    opset: int = 17,
    verify_parity: bool = True,
    quantize_int8: bool = False,
    parity_tol: float = 1e-4,
) -> dict[str, Any]:
    """
    Export PyTorch checkpoint (single or ensemble) to ONNX + embedded/sidecar metadata,
    verify numerical parity vs PyTorch, and optionally create an INT8 quantized variant.
    """
    import onnx

    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"PyTorch checkpoint not found at: {ckpt_path}")

    out_onnx = Path(output_onnx_path) if output_onnx_path else ckpt_path.with_suffix(".onnx")
    out_onnx.parent.mkdir(parents=True, exist_ok=True)

    clf = FallBiLSTMClassifier(ckpt_path, device="cpu")
    wrapper = UnifiedEdgeExportModule(clf).eval()

    dummy_input = torch.randn(1, clf.meta.seq_len, clf.meta.feature_dim, dtype=torch.float32)

    export_kwargs: dict[str, Any] = dict(
        input_names=["input"],
        output_names=["probs", "attn_weights"],
        dynamic_axes={
            "input": {0: "batch"},
            "probs": {0: "batch"},
            "attn_weights": {0: "batch"},
        },
        opset_version=int(opset),
        do_constant_folding=True,
    )
    # PyTorch 2.6+ supports `dynamo=False` for rock-solid TorchScript LSTM opset=17 export
    try:
        torch.onnx.export(wrapper, (dummy_input,), str(out_onnx), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapper, (dummy_input,), str(out_onnx), **export_kwargs)

    # Embed metadata inside ONNX custom_metadata_map AND save .meta.json sidecar
    sidecar_dict = _build_sidecar_dict(clf)
    sidecar_json = json.dumps(sidecar_dict)

    onnx_model = onnx.load(str(out_onnx))
    onnx.checker.check_model(onnx_model)
    _set_onnx_meta_prop(onnx_model, "fall_meta_json", sidecar_json)
    onnx.save(onnx_model, str(out_onnx))

    sidecar_path = metadata_sidecar_path(out_onnx)
    sidecar_path.write_text(json.dumps(sidecar_dict, indent=2), encoding="utf-8")

    result: dict[str, Any] = {
        "onnx_path": str(out_onnx),
        "meta_path": str(sidecar_path),
        "size_mb": round(out_onnx.stat().st_size / (1024 * 1024), 4),
        "is_ensemble": clf.meta.is_ensemble,
        "num_members": clf.meta.num_members,
    }

    if verify_parity:
        ort_clf = OnnxFallClassifier(out_onnx, device="cpu")
        rng = np.random.default_rng(42)
        test_x = rng.normal(0.0, 1.0, size=(32, clf.meta.seq_len, clf.meta.feature_dim)).astype(
            np.float32
        )
        pt_probs, pt_attn, pt_joint = clf.predict_with_explanation(test_x)
        ox_probs, ox_attn, ox_joint = ort_clf.predict_with_explanation(test_x)

        max_prob_diff = float(np.max(np.abs(pt_probs - ox_probs)))
        max_attn_diff = float(np.max(np.abs(pt_attn - ox_attn)))
        max_joint_diff = float(np.max(np.abs(pt_joint - ox_joint)))
        result["parity"] = {
            "max_prob_diff": max_prob_diff,
            "max_attn_diff": max_attn_diff,
            "max_joint_diff": max_joint_diff,
            "passed": bool(max_prob_diff < parity_tol and max_attn_diff < parity_tol),
        }
        if not result["parity"]["passed"]:
            raise AssertionError(
                f"ONNX parity check failed! max_prob_diff={max_prob_diff:.2e}, "
                f"max_attn_diff={max_attn_diff:.2e} (tol={parity_tol:.2e})"
            )

    if quantize_int8:
        int8_info = quantize_onnx_int8(out_onnx, sidecar_dict=sidecar_dict)
        int8_path = Path(int8_info["onnx_path"])
        int8_clf = OnnxFallClassifier(int8_path, device="cpu")
        rng = np.random.default_rng(42)
        test_x = rng.normal(0.0, 1.0, size=(32, clf.meta.seq_len, clf.meta.feature_dim)).astype(np.float32)
        pt_p = clf.predict_standardized_batch(test_x)
        q_p = int8_clf.predict_standardized_batch(test_x)
        result["int8"] = {
            **int8_info,
            "max_prob_diff_vs_fp32": float(np.max(np.abs(pt_p - q_p))),
            "mean_prob_diff_vs_fp32": float(np.mean(np.abs(pt_p - q_p))),
        }

    logger.info("Exported ONNX classifier: %s (%.2f MB)", out_onnx, result["size_mb"])
    return result


def export_classifier_tensorrt(
    onnx_path: str | Path,
    output_engine_path: str | Path | None = None,
    fp16: bool = True,
    max_batch: int = 32,
    opt_batch: int = 4,
    workspace_mb: int = 1024,
) -> dict[str, Any]:
    """
    Build an NVIDIA TensorRT `.engine` (FP16/FP32) from an exported `.onnx` classifier.
    Intended for Google Colab T4 / Jetson / NVIDIA Edge devices.
    """
    if not torch.cuda.is_available():
        raise RuntimeError(
            "TensorRT engine export requires an NVIDIA CUDA GPU. "
            "Run this step on Google Colab T4 or an NVIDIA edge device."
        )
    src_onnx = Path(onnx_path)
    if not src_onnx.is_file():
        raise FileNotFoundError(f"ONNX model not found at: {src_onnx}")

    import tensorrt as trt

    out_engine = Path(output_engine_path) if output_engine_path else src_onnx.with_suffix(".engine")
    out_engine.parent.mkdir(parents=True, exist_ok=True)

    sidecar_src = metadata_sidecar_path(src_onnx)
    sidecar_text: str | None = None
    if sidecar_src.is_file():
        sidecar_text = sidecar_src.read_text(encoding="utf-8")
        meta_dict = json.loads(sidecar_text)
        seq_len = int(meta_dict.get("seq_len", 30))
        feature_dim = int(meta_dict.get("feature_dim", 108))
    else:
        embedded_raw = _extract_embedded_onnx_meta_json(src_onnx)
        if embedded_raw:
            meta_dict = json.loads(embedded_raw)
            sidecar_text = json.dumps(meta_dict, indent=2)
            seq_len = int(meta_dict.get("seq_len", 30))
            feature_dim = int(meta_dict.get("feature_dim", 108))
        else:
            seq_len, feature_dim = 30, 108

    trt_logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(trt_logger)
    # TensorRT 10.x removed EXPLICIT_BATCH (explicit batch is now mandatory/default)
    ndc_flag = getattr(trt, "NetworkDefinitionCreationFlag", None)
    explicit_flag = getattr(ndc_flag, "EXPLICIT_BATCH", None) if ndc_flag is not None else None
    net_flags = (1 << int(explicit_flag)) if explicit_flag is not None else 0
    network = builder.create_network(net_flags)
    parser = trt.OnnxParser(network, trt_logger)

    parsed = parser.parse(src_onnx.read_bytes())
    if not parsed:
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError(f"TensorRT ONNX parse failed: {errors}")

    config = builder.create_builder_config()
    workspace_bytes = max(1, int(workspace_mb)) * (1 << 20)
    if hasattr(config, "set_memory_pool_limit") and hasattr(trt, "MemoryPoolType"):
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_bytes)
    elif hasattr(config, "max_workspace_size"):
        config.max_workspace_size = workspace_bytes
    has_fast_fp16 = bool(getattr(builder, "platform_has_fast_fp16", False))
    if fp16 and has_fast_fp16 and hasattr(trt, "BuilderFlag") and hasattr(trt.BuilderFlag, "FP16"):
        config.set_flag(trt.BuilderFlag.FP16)

    if getattr(network, "num_inputs", 1) < 1:
        raise RuntimeError(f"TensorRT parsed ONNX graph has no inputs: {src_onnx}")
    profile = builder.create_optimization_profile()
    input_name = network.get_input(0).name
    eff_max_batch = max(1, int(max_batch))
    eff_opt_batch = min(max(1, int(opt_batch)), eff_max_batch)
    profile.set_shape(
        input_name,
        min=(1, seq_len, feature_dim),
        opt=(eff_opt_batch, seq_len, feature_dim),
        max=(eff_max_batch, seq_len, feature_dim),
    )
    config.add_optimization_profile(profile)

    if hasattr(builder, "build_serialized_network"):
        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise RuntimeError("TensorRT build_serialized_network returned None.")
        engine_bytes = bytes(serialized)
    elif hasattr(builder, "build_engine"):
        engine = builder.build_engine(network, config)
        if engine is None:
            raise RuntimeError("TensorRT build_engine returned None.")
        serialized = engine.serialize()
        if serialized is None:
            raise RuntimeError("TensorRT engine.serialize() returned None.")
        engine_bytes = bytes(serialized)
    else:
        raise RuntimeError(
            "TensorRT builder supports neither build_serialized_network nor build_engine."
        )
    out_engine.write_bytes(engine_bytes)

    sidecar_dst = metadata_sidecar_path(out_engine)
    if sidecar_text is not None:
        same_sidecar = sidecar_src.is_file() and sidecar_dst.resolve() == sidecar_src.resolve()
        if not same_sidecar:
            sidecar_dst.write_text(sidecar_text, encoding="utf-8")

    return {
        "engine_path": str(out_engine),
        "meta_path": str(sidecar_dst) if sidecar_dst.is_file() else None,
        "fp16": bool(fp16 and has_fast_fp16),
        "size_mb": round(out_engine.stat().st_size / (1024 * 1024), 4),
    }


def export_yolo_edge(
    yolo_weights: str | Path,
    fmt: str = "onnx",
    imgsz: int = 640,
    half: bool = False,
    opset: int = 17,
    simplify: bool = False,
) -> str:
    """Export YOLOv11-Pose weights (`.pt`) to `.onnx` or TensorRT `.engine` via Ultralytics."""
    from ultralytics import YOLO

    model = YOLO(str(yolo_weights))
    kwargs: dict[str, Any] = {"format": fmt, "imgsz": int(imgsz)}
    if fmt == "onnx":
        kwargs.update({"opset": int(opset), "simplify": bool(simplify)})
    elif fmt == "engine":
        kwargs.update({"half": bool(half), "workspace": 4})
    exported_path = model.export(**kwargs)
    return str(exported_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Fall Detection models to ONNX / TensorRT")
    parser.add_argument("--checkpoint", type=str, default="fall_bilstm_v2.pt")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--format", choices=["onnx", "tensorrt", "both"], default="onnx")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--quantize-int8", action="store_true")
    parser.add_argument("--fp16", dest="fp16", action="store_true", default=True)
    parser.add_argument("--no-fp16", dest="fp16", action="store_false", help="Disable TensorRT FP16 precision.")
    parser.add_argument("--export-yolo", type=str, default=None, help="Optional YOLOv11-Pose .pt path to export")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    if args.opset < 11:
        parser.error(f"--opset must be >= 11 (got {args.opset}).")
    if args.imgsz < 32:
        parser.error(f"--imgsz must be >= 32 (got {args.imgsz}).")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    summary: dict[str, Any] = {}

    ckpt_str = str(args.checkpoint).strip()
    if not ckpt_str:
        parser.error("--checkpoint cannot be empty.")

    out_str = args.output.strip() if args.output else None
    out_lower = out_str.lower() if out_str else ""
    onnx_out = out_str if out_lower.endswith(".onnx") else None
    eng_out = out_str if out_lower.endswith((".engine", ".trt", ".plan")) else None
    if out_str and args.format == "onnx" and onnx_out is None:
        parser.error(f"--output must end with '.onnx' when --format onnx (got {out_str!r}).")
    if out_str and args.format == "tensorrt" and eng_out is None:
        parser.error(
            f"--output must end with '.engine'/'.trt'/'.plan' when --format tensorrt (got {out_str!r})."
        )

    ckpt_path = Path(ckpt_str)
    if ckpt_str.lower().endswith(".onnx"):
        sibling_pt = ckpt_path.with_suffix(".pt")
        if args.format == "tensorrt":
            summary["classifier_tensorrt"] = export_classifier_tensorrt(
                onnx_path=ckpt_str,
                output_engine_path=eng_out,
                fp16=args.fp16,
            )
        elif sibling_pt.is_file():
            onnx_res = export_classifier_onnx(
                checkpoint_path=sibling_pt,
                output_onnx_path=onnx_out or ckpt_path,
                opset=args.opset,
                verify_parity=True,
                quantize_int8=args.quantize_int8,
            )
            summary["classifier_onnx"] = onnx_res
            if args.format == "both":
                summary["classifier_tensorrt"] = export_classifier_tensorrt(
                    onnx_path=onnx_res["onnx_path"],
                    output_engine_path=eng_out,
                    fp16=args.fp16,
                )
        elif args.quantize_int8:
            summary["classifier_int8"] = quantize_onnx_int8(ckpt_path, output_int8_path=onnx_out)
            if args.format == "both":
                summary["classifier_tensorrt"] = export_classifier_tensorrt(
                    onnx_path=ckpt_path,
                    output_engine_path=eng_out,
                    fp16=args.fp16,
                )
        elif args.format == "both":
            summary["classifier_tensorrt"] = export_classifier_tensorrt(
                onnx_path=ckpt_path,
                output_engine_path=eng_out,
                fp16=args.fp16,
            )
        else:
            parser.error(
                f"Cannot export ONNX from ONNX input {ckpt_str!r} without sibling .pt {sibling_pt!s} "
                "(pass --quantize-int8 or --format tensorrt)."
            )
    else:
        onnx_res = export_classifier_onnx(
            checkpoint_path=ckpt_path,
            output_onnx_path=onnx_out,
            opset=args.opset,
            verify_parity=True,
            quantize_int8=args.quantize_int8,
        )
        summary["classifier_onnx"] = onnx_res

        if args.format in ("tensorrt", "both"):
            summary["classifier_tensorrt"] = export_classifier_tensorrt(
                onnx_path=onnx_res["onnx_path"],
                output_engine_path=eng_out,
                fp16=args.fp16,
            )

    if args.export_yolo:
        if args.format in ("onnx", "both"):
            summary["yolo_onnx"] = export_yolo_edge(
                args.export_yolo, fmt="onnx", imgsz=args.imgsz, opset=args.opset
            )
        if args.format in ("tensorrt", "both"):
            summary["yolo_tensorrt"] = export_yolo_edge(
                args.export_yolo, fmt="engine", imgsz=args.imgsz, half=args.fp16
            )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
