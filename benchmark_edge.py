"""
Edge Inference Latency, Throughput & Numerical Parity Benchmark (Direction 04).

Compares PyTorch (CPU / MPS / CUDA), ONNX Runtime (FP32 / INT8), and TensorRT (FP16 when on CUDA)
across batch sizes and prints a publication-ready Markdown table + JSON report.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from edge_runtime import OnnxFallClassifier, TensorRTFallClassifier
from model import FallBiLSTMClassifier


def _sync_device(device: Any) -> None:
    d_str = str(device).lower()
    if "cuda" in d_str and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif "mps" in d_str and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()


def benchmark_classifier(
    name: str,
    clf: Any,
    model_path: Path,
    batch_sizes: tuple[int, ...] = (1, 4, 8),
    warmup: int = 20,
    iters: int = 150,
    ref_probs_by_bs: dict[int, np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    size_mb = round(model_path.stat().st_size / (1024 * 1024), 3) if model_path.is_file() else 0.0
    rng = np.random.default_rng(123)

    for bs in batch_sizes:
        x = rng.normal(0.0, 1.0, size=(bs, clf.meta.seq_len, clf.meta.feature_dim)).astype(np.float32)

        for _ in range(warmup):
            _ = clf.predict_standardized_batch(x)
        _sync_device(getattr(clf, "device", "cpu"))

        lat_ms: list[float] = []
        last_probs = None
        for _ in range(iters):
            t0 = time.perf_counter()
            last_probs = clf.predict_standardized_batch(x)
            _sync_device(getattr(clf, "device", "cpu"))
            lat_ms.append((time.perf_counter() - t0) * 1000.0)

        arr = np.asarray(lat_ms, dtype=np.float64)
        mean_ms = float(arr.mean())
        max_diff = 0.0
        if ref_probs_by_bs is not None and bs in ref_probs_by_bs and last_probs is not None:
            max_diff = float(np.max(np.abs(ref_probs_by_bs[bs] - last_probs)))
        elif ref_probs_by_bs is not None and last_probs is not None:
            ref_probs_by_bs[bs] = last_probs.copy()

        rows.append(
            {
                "backend": name,
                "batch_size": bs,
                "size_mb": size_mb,
                "mean_ms": round(mean_ms, 3),
                "p50_ms": round(float(np.percentile(arr, 50)), 3),
                "p95_ms": round(float(np.percentile(arr, 95)), 3),
                "p99_ms": round(float(np.percentile(arr, 99)), 3),
                "windows_per_sec": round(bs * 1000.0 / max(mean_ms, 1e-6), 1),
                "max_diff_vs_fp32": float(f"{max_diff:.2e}"),
            }
        )
    return rows


def benchmark_yolo_models(
    yolo_paths: list[Path], imgsz: int = 640, warmup: int = 5, iters: int = 30
) -> list[dict[str, Any]]:
    from ultralytics import YOLO

    rows: list[dict[str, Any]] = []
    dummy = np.full((720, 1280, 3), 128, dtype=np.uint8)
    for yp in yolo_paths:
        if not yp.is_file():
            continue
        is_edge = yp.suffix.lower() in (".onnx", ".engine")
        model = YOLO(str(yp), task="pose") if is_edge else YOLO(str(yp))
        dev = "cuda" if torch.cuda.is_available() else ("mps" if (not is_edge and hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu")
        for _ in range(warmup):
            model.predict(dummy, imgsz=imgsz, device=dev, verbose=False)
        _sync_device(dev)

        lat_ms: list[float] = []
        for _ in range(iters):
            t0 = time.perf_counter()
            model.predict(dummy, imgsz=imgsz, device=dev, verbose=False)
            _sync_device(dev)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
        arr = np.asarray(lat_ms, dtype=np.float64)
        mean_ms = float(arr.mean())
        rows.append(
            {
                "model": yp.name,
                "device": dev,
                "size_mb": round(yp.stat().st_size / (1024 * 1024), 2),
                "mean_ms": round(mean_ms, 2),
                "p95_ms": round(float(np.percentile(arr, 95)), 2),
                "fps": round(1000.0 / max(mean_ms, 1e-6), 1),
            }
        )
    return rows


def format_markdown_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "_No benchmark entries._"
    cols = list(rows[0].keys())
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [header, sep]
    for r in rows:
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def run_benchmark(
    checkpoint: str | Path,
    onnx_path: str | Path | None = None,
    onnx_int8_path: str | Path | None = None,
    engine_path: str | Path | None = None,
    yolo_paths: list[str] | None = None,
    batch_sizes: tuple[int, ...] = (1, 4, 8),
    iters: int = 150,
    out_json: str | Path | None = None,
) -> dict[str, Any]:
    ckpt = Path(checkpoint)
    rows: list[dict[str, Any]] = []
    ref_probs: dict[int, np.ndarray] = {}

    # 1. PyTorch CPU baseline (always reference for parity)
    pt_cpu = FallBiLSTMClassifier(ckpt, device="cpu")
    rows.extend(benchmark_classifier("PyTorch FP32 (CPU)", pt_cpu, ckpt, batch_sizes, iters=iters, ref_probs_by_bs=ref_probs))

    # 2. PyTorch MPS / CUDA if available
    if torch.cuda.is_available():
        pt_cuda = FallBiLSTMClassifier(ckpt, device="cuda")
        rows.extend(benchmark_classifier("PyTorch FP32 (CUDA)", pt_cuda, ckpt, batch_sizes, iters=iters, ref_probs_by_bs=ref_probs))
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        pt_mps = FallBiLSTMClassifier(ckpt, device="mps")
        rows.extend(benchmark_classifier("PyTorch FP32 (MPS)", pt_mps, ckpt, batch_sizes, iters=iters, ref_probs_by_bs=ref_probs))

    # 3. ONNX Runtime FP32
    ox = Path(onnx_path) if onnx_path else ckpt.with_suffix(".onnx")
    if ox.is_file():
        ox_clf = OnnxFallClassifier(ox, device="auto")
        prov = ox_clf.active_providers[0].replace("ExecutionProvider", "")
        rows.extend(benchmark_classifier(f"ONNX Runtime FP32 ({prov})", ox_clf, ox, batch_sizes, iters=iters, ref_probs_by_bs=ref_probs))

    # 4. ONNX Runtime INT8 (if exported)
    ox_i8 = Path(onnx_int8_path) if onnx_int8_path else ox.with_name(ox.stem + "_int8.onnx")
    if ox_i8.is_file():
        ox_i8_clf = OnnxFallClassifier(ox_i8, device="cpu")
        rows.extend(benchmark_classifier("ONNX Runtime INT8 (CPU)", ox_i8_clf, ox_i8, batch_sizes, iters=iters, ref_probs_by_bs=ref_probs))

    # 5. TensorRT FP16 (on NVIDIA CUDA)
    eng = Path(engine_path) if engine_path else ckpt.with_suffix(".engine")
    if eng.is_file() and torch.cuda.is_available():
        trt_clf = TensorRTFallClassifier(eng)
        rows.extend(benchmark_classifier("TensorRT FP16 (CUDA)", trt_clf, eng, batch_sizes, iters=iters, ref_probs_by_bs=ref_probs))

    yolo_rows = benchmark_yolo_models([Path(p) for p in (yolo_paths or [])])
    report = {"classifier_benchmark": rows, "yolo_benchmark": yolo_rows}

    if out_json:
        out_p = Path(out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark PyTorch vs ONNX vs TensorRT Fall Classifiers")
    parser.add_argument("--checkpoint", type=str, default="fall_bilstm_v2.pt")
    parser.add_argument("--onnx", type=str, default=None)
    parser.add_argument("--onnx-int8", type=str, default=None)
    parser.add_argument("--engine", type=str, default=None)
    parser.add_argument("--yolo", nargs="*", default=None, help="Optional YOLO .pt/.onnx/.engine paths")
    parser.add_argument("--iters", type=int, default=150)
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    rep = run_benchmark(
        checkpoint=args.checkpoint,
        onnx_path=args.onnx,
        onnx_int8_path=args.onnx_int8,
        engine_path=args.engine,
        yolo_paths=args.yolo,
        iters=args.iters,
        out_json=args.out_json,
    )
    print("\n### Classifier Benchmark\n")
    print(format_markdown_table(rep["classifier_benchmark"]))
    if rep["yolo_benchmark"]:
        print("\n### YOLOv11-Pose Benchmark\n")
        print(format_markdown_table(rep["yolo_benchmark"]))


if __name__ == "__main__":
    main()
