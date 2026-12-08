"""
Edge Inference Latency, Throughput & Numerical Parity Benchmark (Direction 04).

Compares PyTorch (CPU / MPS / CUDA), ONNX Runtime (FP32 / INT8), and TensorRT (FP16 when on CUDA)
across batch sizes and prints a publication-ready Markdown table + JSON report.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from config import (
    DEFAULT_MODEL_PROFILE,
    MODEL_PROFILE_ALIASES,
    MODEL_PROFILES,
    resolve_default_checkpoint,
)
from edge_runtime import (
    AdaptiveCascadeFallClassifier,
    OnnxFallClassifier,
    TensorRTFallClassifier,
    load_all_in_one_classifier,
)
from model import FallBiLSTMClassifier

logger = logging.getLogger(__name__)


def _sync_device(device: Any) -> None:
    d_str = str(device).lower()
    if "cuda" in d_str and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif "mps" in d_str and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()


def _sync_classifier(clf: Any) -> None:
    _sync_device(getattr(clf, "device", "cpu"))
    mps_clf = getattr(clf, "_mps_clf", None)
    if mps_clf is not None:
        _sync_device(getattr(mps_clf, "device", "mps"))


def _compute_artifact_size_mb(model_path: str | Path | Sequence[str | Path]) -> float:
    if isinstance(model_path, (str, Path)):
        paths = [Path(model_path)]
    else:
        paths = [Path(p) for p in model_path]
    seen: set[Path] = set()
    total_bytes = 0
    for p in paths:
        try:
            rp = p.resolve()
        except OSError:
            rp = p
        if rp in seen:
            continue
        seen.add(rp)
        if p.is_file():
            total_bytes += p.stat().st_size
    return round(total_bytes / (1024 * 1024), 3)


def benchmark_classifier(
    name: str,
    clf: Any,
    model_path: str | Path | Sequence[str | Path],
    batch_sizes: tuple[int, ...] = (1, 4, 8),
    warmup: int = 20,
    iters: int = 150,
    ref_probs_by_bs: dict[int, np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    eff_warmup = max(0, int(warmup))
    eff_iters = max(1, int(iters))
    rows: list[dict[str, Any]] = []
    size_mb = _compute_artifact_size_mb(model_path)
    rng = np.random.default_rng(123)

    for bs in batch_sizes:
        x = rng.normal(0.0, 1.0, size=(bs, clf.meta.seq_len, clf.meta.feature_dim)).astype(np.float32)

        for _ in range(eff_warmup):
            _ = clf.predict_standardized_batch(x)
        _sync_classifier(clf)

        lat_ms: list[float] = []
        last_probs = None
        for _ in range(eff_iters):
            t0 = time.perf_counter()
            last_probs = clf.predict_standardized_batch(x)
            _sync_classifier(clf)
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

    eff_warmup = max(0, int(warmup))
    eff_iters = max(1, int(iters))
    eff_imgsz = max(32, int(imgsz))
    rows: list[dict[str, Any]] = []
    dummy = np.full((720, 1280, 3), 128, dtype=np.uint8)
    for yp in yolo_paths:
        if not yp.is_file():
            continue
        is_edge = yp.suffix.lower() in (".onnx", ".engine", ".trt", ".plan")
        model = YOLO(str(yp), task="pose") if is_edge else YOLO(str(yp))
        dev = "cuda" if torch.cuda.is_available() else ("mps" if (not is_edge and hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu")
        for _ in range(eff_warmup):
            model.predict(dummy, imgsz=eff_imgsz, device=dev, verbose=False)
        _sync_device(dev)

        lat_ms: list[float] = []
        for _ in range(eff_iters):
            t0 = time.perf_counter()
            model.predict(dummy, imgsz=eff_imgsz, device=dev, verbose=False)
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


def _resolve_artifact_siblings(
    ckpt: Path,
    onnx_path: str | Path | None,
    onnx_int8_path: str | Path | None,
    engine_path: str | Path | None,
) -> tuple[Path, Path, Path, Path]:
    suffix = ckpt.suffix.lower()
    if suffix == ".onnx":
        if ckpt.stem.endswith("_int8"):
            base_stem = ckpt.stem[:-5]
            base_onnx = ckpt.with_name(base_stem + ".onnx")
            ox_i8 = Path(onnx_int8_path) if onnx_int8_path else ckpt
            ox = Path(onnx_path) if onnx_path else base_onnx
        else:
            ox = Path(onnx_path) if onnx_path else ckpt
            ox_i8 = Path(onnx_int8_path) if onnx_int8_path else ox.with_name(ox.stem + "_int8.onnx")
        pt_path = ox.with_suffix(".pt")
        eng = Path(engine_path) if engine_path else ox.with_suffix(".engine")
    elif suffix in (".engine", ".trt", ".plan"):
        eng = Path(engine_path) if engine_path else ckpt
        ox = Path(onnx_path) if onnx_path else ckpt.with_suffix(".onnx")
        ox_i8 = Path(onnx_int8_path) if onnx_int8_path else ox.with_name(ox.stem + "_int8.onnx")
        pt_path = ckpt.with_suffix(".pt")
    else:
        pt_path = ckpt
        ox = Path(onnx_path) if onnx_path else ckpt.with_suffix(".onnx")
        ox_i8 = Path(onnx_int8_path) if onnx_int8_path else ox.with_name(ox.stem + "_int8.onnx")
        eng = Path(engine_path) if engine_path else ckpt.with_suffix(".engine")
    return pt_path, ox, ox_i8, eng


def run_benchmark(
    checkpoint: str | Path | None = None,
    onnx_path: str | Path | None = None,
    onnx_int8_path: str | Path | None = None,
    engine_path: str | Path | None = None,
    yolo_paths: list[str] | None = None,
    batch_sizes: tuple[int, ...] = (1, 4, 8),
    iters: int = 150,
    out_json: str | Path | None = None,
    include_cascade: bool = False,
    warmup: int = 20,
) -> dict[str, Any]:
    if int(iters) < 1:
        raise ValueError(f"iters must be >= 1, got {iters!r}.")
    if int(warmup) < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup!r}.")

    ckpt = Path(checkpoint) if checkpoint is not None else Path(resolve_default_checkpoint("accurate"))
    pt_path, ox, ox_i8, eng = _resolve_artifact_siblings(ckpt, onnx_path, onnx_int8_path, engine_path)

    rows: list[dict[str, Any]] = []
    ref_probs: dict[int, np.ndarray] = {}

    # 1. PyTorch CPU baseline (reference for parity when .pt is available)
    if pt_path.is_file():
        pt_cpu = FallBiLSTMClassifier(pt_path, device="cpu")
        rows.extend(
            benchmark_classifier(
                "PyTorch FP32 (CPU)",
                pt_cpu,
                pt_path,
                batch_sizes,
                warmup=warmup,
                iters=iters,
                ref_probs_by_bs=ref_probs,
            )
        )

        # 2. PyTorch MPS / CUDA if available
        if torch.cuda.is_available():
            try:
                pt_cuda = FallBiLSTMClassifier(pt_path, device="cuda")
                rows.extend(
                    benchmark_classifier(
                        "PyTorch FP32 (CUDA)",
                        pt_cuda,
                        pt_path,
                        batch_sizes,
                        warmup=warmup,
                        iters=iters,
                        ref_probs_by_bs=ref_probs,
                    )
                )
            except Exception as exc:
                logger.warning("Skipping PyTorch FP32 (CUDA) benchmark: %s", exc)
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            try:
                pt_mps = FallBiLSTMClassifier(pt_path, device="mps")
                rows.extend(
                    benchmark_classifier(
                        "PyTorch FP32 (MPS)",
                        pt_mps,
                        pt_path,
                        batch_sizes,
                        warmup=warmup,
                        iters=iters,
                        ref_probs_by_bs=ref_probs,
                    )
                )
            except Exception as exc:
                logger.warning("Skipping PyTorch FP32 (MPS) benchmark: %s", exc)

    # 3. ONNX Runtime FP32
    same_as_int8 = ox_i8.is_file() and ox.is_file() and ox.resolve() == ox_i8.resolve()
    if ox.is_file() and not same_as_int8:
        ox_clf = OnnxFallClassifier(ox, device="auto")
        prov = (
            ox_clf.active_providers[0].replace("ExecutionProvider", "")
            if ox_clf.active_providers
            else "CPU"
        )
        rows.extend(
            benchmark_classifier(
                f"ONNX Runtime FP32 ({prov})",
                ox_clf,
                ox,
                batch_sizes,
                warmup=warmup,
                iters=iters,
                ref_probs_by_bs=ref_probs,
            )
        )

    # 4. ONNX Runtime INT8 (if exported)
    if ox_i8.is_file():
        ox_i8_clf = OnnxFallClassifier(ox_i8, device="cpu")
        rows.extend(
            benchmark_classifier(
                "ONNX Runtime INT8 (CPU)",
                ox_i8_clf,
                ox_i8,
                batch_sizes,
                warmup=warmup,
                iters=iters,
                ref_probs_by_bs=ref_probs,
            )
        )

    # 5. TensorRT FP16 (on NVIDIA CUDA)
    if eng.is_file() and torch.cuda.is_available():
        trt_clf = TensorRTFallClassifier(eng)
        rows.extend(
            benchmark_classifier(
                "TensorRT FP16 (CUDA)",
                trt_clf,
                eng,
                batch_sizes,
                warmup=warmup,
                iters=iters,
                ref_probs_by_bs=ref_probs,
            )
        )

    # 6. Optional All-in-One 2-Stage Adaptive Cascade (`--model-profile auto`)
    if include_cascade:
        cas = load_all_in_one_classifier(device="auto", backend="auto")
        if isinstance(cas, AdaptiveCascadeFallClassifier):
            cas_paths = [p for p in (cas.fast_checkpoint_path, cas.checkpoint_path) if p is not None]
            rows.extend(
                benchmark_classifier(
                    "AdaptiveCascade (auto)",
                    cas,
                    cas_paths or [ckpt],
                    batch_sizes,
                    warmup=warmup,
                    iters=iters,
                    ref_probs_by_bs=ref_probs,
                )
            )

    yolo_rows = benchmark_yolo_models([Path(p) for p in (yolo_paths or [])], iters=min(iters, 30) if iters < 30 else 30)
    if not rows and not yolo_rows:
        raise FileNotFoundError(
            f"No benchmarkable classifier or YOLO files found (checkpoint={ckpt}, "
            f"pt={pt_path}, onnx={ox}, int8={ox_i8}, engine={eng})."
        )

    report = {"classifier_benchmark": rows, "yolo_benchmark": yolo_rows}

    if out_json:
        out_p = Path(out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark PyTorch vs ONNX vs TensorRT Fall Classifiers")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Explicit classifier checkpoint (.pt / .onnx / .engine). Overrides --model-profile.",
    )
    parser.add_argument(
        "--model-profile",
        type=str,
        choices=list(MODEL_PROFILES.keys()) + list(MODEL_PROFILE_ALIASES.keys()),
        default=None,
        help=f"Deployment profile to benchmark when --checkpoint is omitted (default: {DEFAULT_MODEL_PROFILE}).",
    )
    parser.add_argument("--onnx", type=str, default=None)
    parser.add_argument("--onnx-int8", type=str, default=None)
    parser.add_argument("--engine", type=str, default=None)
    parser.add_argument("--yolo", nargs="*", default=None, help="Optional YOLO .pt/.onnx/.engine paths")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=150)
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    if args.iters < 1:
        parser.error(f"--iters must be >= 1 (got {args.iters}).")
    if args.warmup < 0:
        parser.error(f"--warmup must be >= 0 (got {args.warmup}).")

    include_cascade = False
    if args.checkpoint is not None:
        ckpt = args.checkpoint.strip()
        if not ckpt:
            parser.error("--checkpoint cannot be empty.")
    else:
        raw_prof = args.model_profile or DEFAULT_MODEL_PROFILE
        prof = MODEL_PROFILE_ALIASES.get(raw_prof.lower(), raw_prof.lower())
        ckpt = resolve_default_checkpoint(prof)
        include_cascade = prof == "auto"

    rep = run_benchmark(
        checkpoint=ckpt,
        onnx_path=args.onnx,
        onnx_int8_path=args.onnx_int8,
        engine_path=args.engine,
        yolo_paths=args.yolo,
        iters=args.iters,
        out_json=args.out_json,
        include_cascade=include_cascade,
        warmup=args.warmup,
    )
    print("\n### Classifier Benchmark\n")
    print(format_markdown_table(rep["classifier_benchmark"]))
    if rep["yolo_benchmark"]:
        print("\n### YOLOv11-Pose Benchmark\n")
        print(format_markdown_table(rep["yolo_benchmark"]))


if __name__ == "__main__":
    main()
