"""
Unified dataset loaders & YOLOv11-Pose skeleton extractors for Fall Detection v3.

Supports all 5 multi-domain sources with identical 52-dim `normalize_frame` encoding:
  1. SAFER-Activities (`aic_normal_dataset_with_3d.pkl`, `aic_wheelchair_dataset_with_3d.pkl`)
     + SAFER Non-Lab OOD test set (`aic_normal_test_set_with_split_3d.pkl`)
  2. Kaggle Fall-Video CSV (`payutch/fall-video-dataset`)
  3. OCCU heavy occlusion cache (`occu_pose.npz`)
  4. NEW — Le2i Fall Dataset (`tuyenldvn/falldataset-imvia` — Home, Coffee, Office, Lecture)
  5. NEW — UR Fall Detection Dataset (`fenix.ur.edu.pl` — 30 Falls + 40 ADLs, multi-cam grouped)
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import math
import os
import pickle
import re
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from features import RAW_DIM, normalize_frame
from model import resolve_device

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    def tqdm(it, **_kwargs):
        return it

logger = logging.getLogger(__name__)

CLASSES = {"No_Fall": 0, "Fall": 1}
FALL_LABEL_IDS = np.array([9, 10], dtype=np.int64)  # SAFER: 9=unstable, 10=fall
MIN_FALL_FRAMES = 5  # >= 5 fall steps -> Fall; 1..4 border steps -> dropped


def _pad_seq_and_labels(
    frames: np.ndarray, labels: np.ndarray, seq_len: int = 30
) -> tuple[np.ndarray, np.ndarray]:
    if len(frames) < seq_len:
        pad = seq_len - len(frames)
        frames = np.vstack([frames, np.repeat(frames[-1:], pad, axis=0)])
        labels = np.concatenate([labels, np.repeat(labels[-1:], pad)])
    return frames, labels


def slice_sequence_to_windows(
    frames_raw52: np.ndarray,
    frame_labels: np.ndarray,
    group_id: str,
    seq_len: int = 30,
    frame_stride: int = 2,
    window_step: int | None = None,
    min_fall_frames: int = MIN_FALL_FRAMES,
) -> tuple[list[np.ndarray], list[int], list[str], list[float]]:
    """
    Subsample a raw 52-dim frame sequence by `frame_stride` and slice into overlapping
    `(seq_len, 52)` windows, dropping ambiguous boundary windows (`0 < n_fall < min_fall_frames`).
    """
    if len(frames_raw52) == 0:
        return [], [], [], []
    step = int(window_step) if window_step is not None else max(1, seq_len // 2)
    frames_s = np.asarray(frames_raw52, dtype=np.float32)[::frame_stride]
    labels_s = np.asarray(frame_labels, dtype=np.int64)[::frame_stride]
    frames_s, labels_s = _pad_seq_and_labels(frames_s, labels_s, seq_len=seq_len)

    xs, ys, gs, vs = [], [], [], []
    for start in range(0, max(1, len(frames_s) - seq_len + 1), step):
        chunk, l_chunk = _pad_seq_and_labels(
            frames_s[start : start + seq_len],
            labels_s[start : start + seq_len],
            seq_len=seq_len,
        )
        if not np.any(chunk):
            continue
        n_fall = int(np.sum(l_chunk > 0))
        if 0 < n_fall < min_fall_frames:
            continue
        xs.append(chunk.astype(np.float32))
        ys.append(int(n_fall >= min_fall_frames))
        gs.append(group_id)
        vs.append(float(np.mean(chunk[:, 2:51:3] >= 0.20)))
    return xs, ys, gs, vs


def _select_primary_person_kpts(result: Any) -> np.ndarray:
    """Extract the highest-confidence `(17, 3)` COCO pose from a single Ultralytics result."""
    if (
        result is None
        or result.keypoints is None
        or result.keypoints.data is None
        or len(result.keypoints.data) == 0
    ):
        return np.zeros((17, 3), dtype=np.float32)
    kpts_all = result.keypoints.data.detach().cpu().numpy().astype(np.float32)
    if kpts_all.ndim != 3 or kpts_all.shape[1] < 17 or kpts_all.shape[2] < 3:
        return np.zeros((17, 3), dtype=np.float32)
    # Pick person with largest mean keypoint confidence (matches single-subject benchmark videos)
    scores = np.nanmean(kpts_all[:, :17, 2], axis=1)
    if not np.any(np.isfinite(scores)):
        return np.zeros((17, 3), dtype=np.float32)
    best_idx = int(np.nanargmax(scores))
    return kpts_all[best_idx, :17, :3]


def _probe_video_wh(video_path: Path) -> tuple[int, int] | None:
    """Probe video width/height via isolated `ffprobe` (video stream only, no audio decoding)."""
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return None
    try:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height",
                "-of",
                "json",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            return None
        info = json.loads(proc.stdout)
        streams = info.get("streams") or []
        if not streams:
            return None
        w = int(streams[0].get("width", 0))
        h = int(streams[0].get("height", 0))
        if 0 < w <= 16384 and 0 < h <= 16384:
            return w, h
    except Exception as exc:
        logger.debug("ffprobe failed for %s: %s", video_path, exc)
    return None


def _read_exact(stream: Any, num_bytes: int) -> bytes:
    """Read exactly `num_bytes` from a pipe unless EOF is reached."""
    chunks: list[bytes] = []
    remaining = num_bytes
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _iter_video_frames_safe(video_path: Path) -> Iterator[np.ndarray]:
    """
    Yield BGR frames safely via an isolated `ffmpeg -an` subprocess so corrupted audio
    streams (e.g. Le2i `.avi` `mp3float` header bugs) NEVER cause C++ heap corruption
    (`corrupted size vs. prev_size`) inside the main Python/Colab kernel process.
    Falls back to `cv2.VideoCapture` only when `ffmpeg`/`ffprobe` are unavailable.
    """
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        wh = _probe_video_wh(video_path)
        if wh is None:
            logger.warning("Skipping corrupt or unreadable video (ffprobe failed): %s", video_path)
            return
        w, h = wh
        frame_bytes = w * h * 3
        cmd = [
            ffmpeg_bin,
            "-nostdin",
            "-v",
            "error",
            "-err_detect",
            "ignore_err",
            "-an",  # Disable audio completely (prevents mp3float heap crash!)
            "-sn",  # Disable subtitles
            "-dn",  # Disable data streams
            "-i",
            str(video_path),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-",
        ]
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=frame_bytes * 2,
        )
        try:
            assert proc.stdout is not None
            while True:
                buf = _read_exact(proc.stdout, frame_bytes)
                if len(buf) < frame_bytes:
                    break
                frame = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 3)).copy()
                yield frame
        finally:
            try:
                if proc.stdout is not None:
                    proc.stdout.close()
            except Exception:
                pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        return

    # Fallback when ffmpeg/ffprobe are not installed
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logger.warning("Cannot open video: %s", video_path)
        return
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            yield frame
    finally:
        cap.release()


def extract_video_raw52(
    video_path: str | Path,
    pose_model: Any,
    imgsz: int = 640,
    det_conf: float = 0.20,
    device: str = "auto",
    frame_stride: int = 1,
    batch_size: int = 16,
) -> np.ndarray:
    """
    Run batched YOLOv11-Pose on a video file via isolated `ffmpeg -an` decoding and
    return `(T, 52)` raw vectors. When `frame_stride > 1`, runs pose only on frames
    `f_idx % frame_stride == 0` (2x faster while preserving exact `[::frame_stride]`
    label alignment in `slice_sequence_to_windows`).
    """
    vpath = Path(video_path)
    dev_str = str(resolve_device(device))
    stride = max(1, int(frame_stride))
    bs = max(1, int(batch_size))

    sampled_indices: list[int] = []
    sampled_raws: list[np.ndarray] = []
    batch_frames: list[np.ndarray] = []
    batch_indices: list[int] = []
    total_frames = 0

    def _flush_batch() -> None:
        if not batch_frames:
            return
        results = pose_model.predict(
            source=batch_frames, imgsz=imgsz, conf=det_conf, device=dev_str, verbose=False
        ) or []
        for idx_f, res in zip(batch_indices, results):
            kpts = _select_primary_person_kpts(res)
            sampled_indices.append(idx_f)
            sampled_raws.append(normalize_frame(kpts))
        batch_frames.clear()
        batch_indices.clear()

    for f_idx, frame in enumerate(_iter_video_frames_safe(vpath)):
        total_frames = f_idx + 1
        if f_idx % stride != 0:
            continue
        batch_frames.append(frame)
        batch_indices.append(f_idx)
        if len(batch_frames) >= bs:
            _flush_batch()
    _flush_batch()

    if total_frames == 0 or not sampled_raws:
        return np.zeros((0, RAW_DIM), dtype=np.float32)

    out = np.zeros((total_frames, RAW_DIM), dtype=np.float32)
    for idx_f, raw_vec in zip(sampled_indices, sampled_raws):
        out[idx_f] = raw_vec
    return out


def extract_image_folder_raw52(
    img_dir: str | Path,
    pose_model: Any,
    imgsz: int = 640,
    det_conf: float = 0.20,
    device: str = "auto",
) -> tuple[np.ndarray, list[int]]:
    """Run YOLOv11-Pose on sorted RGB frames (e.g. URFD PNG folders) -> `((T, 52), frame_nums)`."""
    img_paths = sorted(
        p
        for p in Path(img_dir).iterdir()
        if p.suffix.lower() in (".png", ".jpg", ".jpeg")
    )
    if not img_paths:
        return np.zeros((0, RAW_DIM), dtype=np.float32), []

    dev_str = str(resolve_device(device))
    frames_out: list[np.ndarray] = []
    frame_nums: list[int] = []
    for idx, p in enumerate(img_paths, start=1):
        img = cv2.imread(str(p))
        if img is None:
            continue
        res = pose_model.predict(
            source=img, imgsz=imgsz, conf=det_conf, device=dev_str, verbose=False
        )
        kpts = _select_primary_person_kpts(res[0] if res else None)
        frames_out.append(normalize_frame(kpts))
        m = re.findall(r"(\d+)", p.stem)
        frame_nums.append(int(m[-1]) if m else idx)

    if not frames_out:
        return np.zeros((0, RAW_DIM), dtype=np.float32), []
    return np.stack(frames_out, axis=0).astype(np.float32), frame_nums


# ==============================================================================
# 1. Existing Datasets: Kaggle & SAFER (plus full-sequence loader for Anti-ADL OOD)
# ==============================================================================

def _read_kpts_csv(path: str) -> np.ndarray:
    df = pd.read_csv(path)
    if df.empty:
        return np.zeros((0, 17, 3), np.float32)
    if {"X", "Y", "Confidence"}.issubset(df.columns):
        cols = ["X", "Y", "Confidence"]
        if "Frame" in df.columns:
            frames = []
            for _, g in df.groupby("Frame", sort=True):
                if "Keypoint" in g.columns:
                    g = g.sort_values("Keypoint")
                a = g[cols].to_numpy(np.float32)
                if len(a) >= 17:
                    frames.append(a[:17])
            if frames:
                return np.asarray(frames, np.float32)
        a = df[cols].to_numpy(np.float32)
        n = len(a) // 17
        return a[: n * 17].reshape(n, 17, 3)
    a = df.select_dtypes(include=[np.number]).to_numpy(np.float32)
    if a.shape[1] < 51:
        return np.zeros((0, 17, 3), np.float32)
    return a[:, -51:].reshape(len(a), 17, 3)


def _pad_or_sample(arr: list[np.ndarray] | np.ndarray, seq_len: int = 30) -> np.ndarray:
    arr_np = np.asarray(arr, dtype=np.float32)
    if len(arr_np) == 0:
        return np.zeros((seq_len, RAW_DIM), np.float32)
    if len(arr_np) < seq_len:
        return np.vstack([arr_np, np.repeat(arr_np[-1:], seq_len - len(arr_np), axis=0)])
    idx = np.linspace(0, len(arr_np) - 1, seq_len, dtype=int)
    return arr_np[idx]


def load_kaggle_raw(
    kaggle_dir: str | Path, seq_len: int = 30, frame_stride: int = 2
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load Kaggle Fall-Video CSVs into `(X_raw (N, 30, 52), y, groups, visibility)`."""
    k_dir = str(kaggle_dir)
    k_raw, k_y, k_g, k_v = [], [], [], []
    for label, yi in CLASSES.items():
        csvs = sorted(glob.glob(os.path.join(k_dir, "**", label, "**", "*.csv"), recursive=True))
        for p in csvs:
            try:
                kpts = _read_kpts_csv(p)[::frame_stride]
                raw = _pad_or_sample([normalize_frame(x) for x in kpts], seq_len=seq_len)
            except Exception as exc:
                logger.warning("Skip unreadable Kaggle CSV %s: %s", p, exc)
                continue
            if not np.any(raw):
                continue
            k_raw.append(raw)
            k_y.append(yi)
            k_g.append("kaggle:" + os.path.relpath(p, k_dir))
            k_v.append(float(np.mean(raw[:, 2:51:3] >= 0.20)))
    if not k_raw:
        raise RuntimeError(f"No valid Kaggle Fall/No_Fall CSVs found under {k_dir}")
    return (
        np.asarray(k_raw, dtype=np.float32),
        np.asarray(k_y, dtype=np.int64),
        np.asarray(k_g, dtype=object),
        np.asarray(k_v, dtype=np.float32),
    )


def safer_pkl_to_windows(
    pkl_path: str | Path, seq_len: int = 30, frame_stride: int = 2
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert a SAFER NTU-format `.pkl` into `(X_raw (N, 30, 52), y, groups, visibility)`."""
    xs, ys, gs, vs = [], [], [], []
    with open(pkl_path, "rb") as f:
        obj = pickle.load(f)
    for ann in obj["annotations"]:
        kp = np.asarray(ann["keypoint"], dtype=np.float32)
        sc = np.asarray(ann["keypoint_score"], dtype=np.float32)
        lbl = np.asarray(ann["labels"], dtype=np.int64)
        if kp.ndim == 4:
            if kp.shape[0] == 0 or sc.shape[0] == 0:
                continue
            p_scores = np.nanmean(sc, axis=(1, 2))
            p_idx = int(np.nanargmax(p_scores)) if np.any(np.isfinite(p_scores)) else 0
            kp, sc = kp[p_idx], sc[p_idx]
        t = min(len(kp), len(sc), len(lbl))
        if t == 0:
            continue
        kpts_t = np.concatenate([kp[:t, :17, :2], sc[:t, :17, None]], axis=-1)
        raw_frames = np.stack([normalize_frame(x) for x in kpts_t], axis=0)
        bin_lbl = np.isin(lbl[:t], FALL_LABEL_IDS).astype(np.int64)

        stem = re.sub(r"(_d\d+|_Camera_\d+|_cam\d+)$", "", Path(ann["frame_dir"]).stem)
        base_group = "safer:" + stem

        wx, wy, wg, wv = slice_sequence_to_windows(
            raw_frames, bin_lbl, base_group, seq_len=seq_len, frame_stride=frame_stride
        )
        xs.extend(wx)
        ys.extend(wy)
        gs.extend(wg)
        vs.extend(wv)

    return (
        np.asarray(xs, dtype=np.float32),
        np.asarray(ys, dtype=np.int64),
        np.asarray(gs, dtype=object),
        np.asarray(vs, dtype=np.float32),
    )


def safer_pkl_to_video_sequences(pkl_path: str | Path) -> list[dict[str, Any]]:
    """
    Load full pixel-space keypoint sequences from SAFER OOD `.pkl` for end-to-end
    `MultiPersonFallTracker` (BiLSTM + Anti-ADL) video-level evaluation.
    """
    videos: list[dict[str, Any]] = []
    with open(pkl_path, "rb") as f:
        obj = pickle.load(f)
    for ann in obj["annotations"]:
        kp = np.asarray(ann["keypoint"], dtype=np.float32)
        sc = np.asarray(ann["keypoint_score"], dtype=np.float32)
        lbl = np.asarray(ann["labels"], dtype=np.int64)
        if kp.ndim == 4:
            if kp.shape[0] == 0 or sc.shape[0] == 0:
                continue
            p_scores = np.nanmean(sc, axis=(1, 2))
            p_idx = int(np.nanargmax(p_scores)) if np.any(np.isfinite(p_scores)) else 0
            kp, sc = kp[p_idx], sc[p_idx]
        t = min(len(kp), len(sc), len(lbl))
        if t == 0:
            continue
        kpts_t = np.concatenate([kp[:t, :17, :2], sc[:t, :17, None]], axis=-1).astype(np.float32)
        bin_lbl = np.isin(lbl[:t], FALL_LABEL_IDS).astype(np.int64)
        stem = re.sub(r"(_d\d+|_Camera_\d+|_cam\d+)$", "", Path(ann["frame_dir"]).stem)
        videos.append(
            {
                "frame_dir": str(ann["frame_dir"]),
                "group": "safer:" + stem,
                "keypoints": kpts_t,       # (T, 17, 3) pixel coordinates + confidence
                "labels": bin_lbl,         # (T,) 1=fall/unstable, 0=ADL
                "has_fall": bool(np.any(bin_lbl > 0)),
            }
        )
    return videos


# ==============================================================================
# 2. NEW Public Dataset A: Le2i Fall Detection Dataset (Home/Coffee/Office/Lecture)
# ==============================================================================

def parse_le2i_annotation(txt_path: str | Path, num_frames: int) -> np.ndarray:
    """
    Parse Le2i annotation file:
      - Line 1: fall start frame (1-indexed; 0 means no fall)
      - Line 2: fall end frame (1-indexed; 0 means no fall)
    Returns binary per-frame label array of length `num_frames`.
    """
    labels = np.zeros(num_frames, dtype=np.int64)
    p = Path(txt_path)
    if not p.is_file():
        return labels
    try:
        nums: list[int] = []
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            token = line.split(",")[0].strip()
            if token.lstrip("-").isdigit():
                nums.append(int(token))
            if len(nums) >= 2:
                break
        if len(nums) >= 2 and nums[0] > 0 and nums[1] >= nums[0]:
            start_idx = max(0, nums[0] - 1)
            end_idx = min(num_frames, nums[1])
            labels[start_idx:end_idx] = 1
    except OSError as exc:
        logger.warning("Failed reading Le2i annotation %s: %s", p, exc)
    return labels


def _find_le2i_annotation_for_video(video_path: Path, root_dir: Path) -> Path | None:
    """Locate matching `.txt` annotation for a Le2i video across common Kaggle mirror layouts."""
    stem = video_path.stem
    candidates = [
        video_path.parent.parent / "Annotation_files" / f"{stem}.txt",
        video_path.parent / "Annotation_files" / f"{stem}.txt",
        video_path.with_suffix(".txt"),
    ]
    for c in candidates:
        if c.is_file():
            return c
    # Fallback search inside same scene directory
    scene_dir = video_path.parent.parent if video_path.parent.name.lower() == "videos" else video_path.parent
    matches = list(scene_dir.rglob(f"{stem}.txt"))
    if matches:
        return matches[0]
    # Last resort: root search
    if root_dir != scene_dir:
        matches = list(root_dir.rglob(f"{stem}.txt"))
        if matches:
            return matches[0]
    return None


def download_le2i_kaggle(target_dir: str | Path, slug: str = "tuyenldvn/falldataset-imvia") -> Path:
    """Download & unzip the Le2i Fall Dataset mirror from Kaggle."""
    out = Path(target_dir)
    out.mkdir(parents=True, exist_ok=True)
    existing = list(out.rglob("*.avi")) + list(out.rglob("*.mp4"))
    if existing:
        logger.info("[Le2i] Found %d existing videos in %s, skipping download.", len(existing), out)
        return out
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", slug, "-p", str(out), "--unzip"],
        check=True,
    )
    return out


def extract_le2i_to_npz(
    le2i_dir: str | Path,
    out_npz: str | Path,
    yolo_weights: str = "yolo11s-pose.pt",
    seq_len: int = 30,
    frame_stride: int = 2,
    imgsz: int = 640,
    device: str = "auto",
) -> Path:
    """Extract Le2i videos via YOLOv11-Pose into a reusable 52-dim `.npz` cache."""
    from ultralytics import YOLO

    root = Path(le2i_dir)
    out_path = Path(out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    videos = sorted(
        p for p in root.rglob("*") if p.suffix.lower() in (".avi", ".mp4", ".mkv", ".mov")
    )
    if not videos:
        raise FileNotFoundError(f"No Le2i video files found under {root}")

    pose_model = YOLO(yolo_weights)
    dev_str = str(resolve_device(device))
    xs, ys, gs, vs = [], [], [], []

    for vpath in tqdm(videos, desc="Extracting Le2i"):
        try:
            raw_frames = extract_video_raw52(
                vpath,
                pose_model,
                imgsz=imgsz,
                device=dev_str,
                frame_stride=frame_stride,
            )
        except Exception as exc:
            logger.warning("[Le2i] Skip unreadable video %s: %s", vpath, exc)
            continue
        if len(raw_frames) == 0:
            continue
        ann_path = _find_le2i_annotation_for_video(vpath, root)
        if ann_path is not None:
            labels = parse_le2i_annotation(ann_path, len(raw_frames))
        else:
            # Videos without annotation file in Le2i Office/Lecture ADL subsets are pure ADL
            labels = np.zeros(len(raw_frames), dtype=np.int64)

        rel = vpath.relative_to(root).with_suffix("").as_posix()
        group_id = f"le2i:{rel}"
        wx, wy, wg, wv = slice_sequence_to_windows(
            raw_frames, labels, group_id, seq_len=seq_len, frame_stride=frame_stride
        )
        xs.extend(wx)
        ys.extend(wy)
        gs.extend(wg)
        vs.extend(wv)

    if not xs:
        raise RuntimeError(f"Le2i extraction produced 0 valid windows from {root}")

    np.savez_compressed(
        str(out_path),
        X_raw=np.asarray(xs, dtype=np.float32),
        y=np.asarray(ys, dtype=np.int64),
        groups=np.asarray(gs, dtype=object),
        visibility=np.asarray(vs, dtype=np.float32),
        meta_json=json.dumps({"source": "le2i", "yolo_weights": yolo_weights, "videos": len(videos)}),
    )
    logger.info("[Le2i] Saved %d windows (%d fall) to %s", len(ys), int(np.sum(ys)), out_path)
    return out_path


# ==============================================================================
# 3. NEW Public Dataset B: UR Fall Detection Dataset (30 Falls + 40 ADLs)
# ==============================================================================

URFD_BASE_URL = "https://fenix.ur.edu.pl/~mkepski/ds/data"


def download_urfd_official(target_dir: str | Path, include_cam1: bool = False) -> Path:
    """
    Download UR Fall Detection RGB videos & CSV annotations from the official University
    of Rzeszów server (`30` falls + `40` ADLs). Skips files already present locally.
    """
    out = Path(target_dir)
    out.mkdir(parents=True, exist_ok=True)

    urls: list[tuple[str, str]] = [
        (f"{URFD_BASE_URL}/urfall-cam0-falls.csv", "urfall-cam0-falls.csv"),
        (f"{URFD_BASE_URL}/urfall-cam0-adls.csv", "urfall-cam0-adls.csv"),
    ]
    for i in range(1, 31):
        urls.append((f"{URFD_BASE_URL}/fall-{i:02d}-cam0-rgb.mp4", f"fall-{i:02d}-cam0-rgb.mp4"))
        if include_cam1:
            urls.append((f"{URFD_BASE_URL}/fall-{i:02d}-cam1-rgb.mp4", f"fall-{i:02d}-cam1-rgb.mp4"))
    for i in range(1, 41):
        urls.append((f"{URFD_BASE_URL}/adl-{i:02d}-cam0-rgb.mp4", f"adl-{i:02d}-cam0-rgb.mp4"))

    for url, fname in urls:
        dest = out / fname
        if dest.is_file() and dest.stat().st_size > 0:
            continue
        try:
            urllib.request.urlretrieve(url, str(dest))
        except Exception as exc:
            # Some URFD mirrors serve .zip frame archives instead of .mp4
            if fname.endswith(".mp4"):
                zip_url = url.replace(".mp4", ".zip")
                zip_dest = out / fname.replace(".mp4", ".zip")
                try:
                    urllib.request.urlretrieve(zip_url, str(zip_dest))
                    extract_dir = out / fname.replace(".mp4", "")
                    extract_dir.mkdir(parents=True, exist_ok=True)
                    with zipfile.ZipFile(zip_dest, "r") as zf:
                        zf.extractall(extract_dir)
                    zip_dest.unlink(missing_ok=True)
                    continue
                except Exception:
                    pass
            logger.warning("[URFD] Could not download %s: %s", url, exc)
    return out


def parse_urfd_fall_csv(csv_path: str | Path) -> dict[str, dict[int, int]]:
    """
    Parse `urfall-cam0-falls.csv` -> `{ 'fall-01': {frame_num: bin_label} }`.
    In URFD CSV: col 0 = seq name, col 1 = frame index, col 2 = class (-1=not lying, 0=falling, 1=lying).
    Both `0` (active fall transition) and `1` (lying post-fall) map to binary Fall = 1.
    """
    mapping: dict[str, dict[int, int]] = {}
    p = Path(csv_path)
    if not p.is_file():
        return mapping
    df = pd.read_csv(p, header=None)
    if df.shape[1] < 3:
        return mapping
    for _, row in df.iterrows():
        seq_name = str(row.iloc[0]).strip().lower()
        try:
            frame_idx = int(row.iloc[1])
            cls_val = int(row.iloc[2])
        except (ValueError, TypeError):
            continue
        mapping.setdefault(seq_name, {})[frame_idx] = 1 if cls_val in (0, 1) else 0
    return mapping


def extract_urfd_to_npz(
    urfd_dir: str | Path,
    out_npz: str | Path,
    yolo_weights: str = "yolo11s-pose.pt",
    seq_len: int = 30,
    frame_stride: int = 2,
    imgsz: int = 640,
    device: str = "auto",
) -> Path:
    """
    Extract URFD videos / RGB frame directories via YOLOv11-Pose into a reusable `.npz` cache.
    Groups `cam0` and `cam1` of the same sequence (`urfd:fall-01`) together to prevent leakage.
    """
    from ultralytics import YOLO

    root = Path(urfd_dir)
    out_path = Path(out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fall_csv_candidates = list(root.rglob("*fall*csv"))
    fall_label_map: dict[str, dict[int, int]] = {}
    for cpath in fall_csv_candidates:
        fall_label_map.update(parse_urfd_fall_csv(cpath))

    # Discover both video files and extracted RGB frame directories
    items: list[tuple[str, Path, bool]] = []
    for p in sorted(root.rglob("*")):
        name_l = p.name.lower()
        m = re.match(r"^(fall-\d+|adl-\d+)", name_l)
        if not m:
            continue
        seq_key = m.group(1)
        if p.is_file() and p.suffix.lower() in (".mp4", ".avi", ".mkv"):
            items.append((seq_key, p, False))
        elif p.is_dir() and "rgb" in name_l:
            items.append((seq_key, p, True))

    if not items:
        raise FileNotFoundError(f"No URFD video files or RGB frame folders found under {root}")

    pose_model = YOLO(yolo_weights)
    dev_str = str(resolve_device(device))
    xs, ys, gs, vs = [], [], [], []

    for seq_key, item_path, is_dir in tqdm(items, desc="Extracting URFD"):
        try:
            if is_dir:
                raw_frames, frame_nums = extract_image_folder_raw52(
                    item_path, pose_model, imgsz=imgsz, device=dev_str
                )
            else:
                raw_frames = extract_video_raw52(
                    item_path,
                    pose_model,
                    imgsz=imgsz,
                    device=dev_str,
                    frame_stride=frame_stride,
                )
                frame_nums = list(range(1, len(raw_frames) + 1))
        except Exception as exc:
            logger.warning("[URFD] Skip unreadable item %s: %s", item_path, exc)
            continue

        if len(raw_frames) == 0:
            continue

        if seq_key.startswith("adl-"):
            labels = np.zeros(len(raw_frames), dtype=np.int64)
        else:
            seq_map = fall_label_map.get(seq_key)
            if seq_map:
                labels = np.array([seq_map.get(fn, 0) for fn in frame_nums], dtype=np.int64)
            else:
                # Fallback if CSV is absent: mark central-to-late segment of short URFD fall clip
                labels = np.zeros(len(raw_frames), dtype=np.int64)
                labels[len(raw_frames) // 3 :] = 1

        # Group by canonical sequence ID (`urfd:fall-01`) so cam0 & cam1 never split across train/test
        group_id = f"urfd:{seq_key}"
        wx, wy, wg, wv = slice_sequence_to_windows(
            raw_frames, labels, group_id, seq_len=seq_len, frame_stride=frame_stride
        )
        xs.extend(wx)
        ys.extend(wy)
        gs.extend(wg)
        vs.extend(wv)

    if not xs:
        raise RuntimeError(f"URFD extraction produced 0 valid windows from {root}")

    np.savez_compressed(
        str(out_path),
        X_raw=np.asarray(xs, dtype=np.float32),
        y=np.asarray(ys, dtype=np.int64),
        groups=np.asarray(gs, dtype=object),
        visibility=np.asarray(vs, dtype=np.float32),
        meta_json=json.dumps({"source": "urfd", "yolo_weights": yolo_weights, "items": len(items)}),
    )
    logger.info("[URFD] Saved %d windows (%d fall) to %s", len(ys), int(np.sum(ys)), out_path)
    return out_path


def _probe_video_fps(video_path: Path, default_fps: float = 30.0) -> float:
    """Probe nominal video FPS via `ffprobe` (or OpenCV fallback), defaulting to 30.0."""
    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin:
        try:
            proc = subprocess.run(
                [
                    ffprobe_bin,
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=avg_frame_rate,r_frame_rate",
                    "-of",
                    "json",
                    str(video_path),
                ],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                streams = json.loads(proc.stdout).get("streams") or []
                if streams:
                    for key in ("avg_frame_rate", "r_frame_rate"):
                        rate_s = str(streams[0].get(key, "")).strip()
                        if "/" in rate_s:
                            num_s, den_s = rate_s.split("/", 1)
                            num, den = float(num_s), float(den_s)
                            if den > 0 and 1.0 <= (num / den) <= 240.0:
                                return num / den
        except Exception:
            pass
    try:
        cap = cv2.VideoCapture(str(video_path))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        cap.release()
        if 1.0 <= fps <= 240.0:
            return fps
    except Exception:
        pass
    return float(default_fps)


def load_npz_cache(
    npz_path: str | Path, prefix: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load any standardized 52-dim `.npz` cache (`SAFER`, `OCCU`, `Le2i`, `URFD`, `CAUCAFall`, `GMDCSA24`, `Outdoor`, `VN`)."""
    with np.load(str(npz_path), allow_pickle=True) as d:
        x_raw = d["X_raw"].astype(np.float32)
        y = d["y"].astype(np.int64)
        groups = np.asarray(
            [g if str(g).startswith(f"{prefix}:") else f"{prefix}:{g}" for g in d["groups"]],
            dtype=object,
        )
        vis = d["visibility"].astype(np.float32)
    return x_raw, y, groups, vis


# ==============================================================================
# 4. NEW Public Dataset C: CAUCAFall (10 Subjects · 100 Sequences · Night/Occlusion)
#    Source: Hugging Face `khoadole/CAUCAFall-17-keypoints` (100% open, 13.1 MB CSV)
# ==============================================================================

CAUCAFALL_HF_CSV_URL = (
    "https://huggingface.co/datasets/khoadole/CAUCAFall-17-keypoints/resolve/main/keypoints_raw.csv"
)

_CAUCAFALL_COCO17_NAMES: tuple[str, ...] = (
    "Nose",
    "Left_Eye",
    "Right_Eye",
    "Left_Ear",
    "Right_Ear",
    "Left_Shoulder",
    "Right_Shoulder",
    "Left_Elbow",
    "Right_Elbow",
    "Left_Wrist",
    "Right_Wrist",
    "Left_Hip",
    "Right_Hip",
    "Left_Knee",
    "Right_Knee",
    "Left_Ankle",
    "Right_Ankle",
)


def _download_url_to_file(url: str, dest: Path, hf_token: str | None = None, timeout: int = 60) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "FallDetectionV4/1.0"}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    req = urllib.request.Request(url, headers=headers)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as fout:
        shutil.copyfileobj(resp, fout)
    os.replace(str(tmp), str(dest))
    return dest


def download_caucafall_hf(target_csv: str | Path) -> Path:
    """Download open CAUCAFall 17-keypoint COCO CSV (`13.1 MB`) from Hugging Face."""
    dest = Path(target_csv)
    if dest.is_file() and dest.stat().st_size > 1_000_000:
        return dest
    return _download_url_to_file(CAUCAFALL_HF_CSV_URL, dest, timeout=60)


def extract_caucafall_to_npz(
    csv_path: str | Path,
    out_npz: str | Path,
    seq_len: int = 30,
    frame_stride: int = 2,
) -> Path:
    """
    Convert CAUCAFall `keypoints_raw.csv` (10 subjects, 100 sequences, natural/night lighting)
    into standardized 52-dim `(N, 30, 52)` windows grouped strictly by subject (`caucafall:Subject.X`).
    """
    p = Path(csv_path)
    out_path = Path(out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not p.is_file():
        raise FileNotFoundError(f"CAUCAFall CSV not found at {p}")

    df = pd.read_csv(p)
    req_cols = {"subject", "action", "frame_idx", "is_fall"}
    if not req_cols.issubset(df.columns):
        raise ValueError(f"CAUCAFall CSV missing required columns: {req_cols - set(df.columns)}")

    xs, ys, gs, vs = [], [], [], []
    for (subj, action), grp in df.groupby(["subject", "action"], sort=True):
        grp_sorted = grp.sort_values("frame_idx")
        n_f = len(grp_sorted)
        if n_f == 0:
            continue

        scores = (
            pd.to_numeric(grp_sorted["detection_score"], errors="coerce").fillna(0.85).to_numpy(np.float32)
            if "detection_score" in grp_sorted.columns
            else np.full(n_f, 0.85, dtype=np.float32)
        )
        raw_seq = np.zeros((n_f, RAW_DIM), dtype=np.float32)
        kpts_all = np.zeros((n_f, 17, 3), dtype=np.float32)
        for j_idx, j_name in enumerate(_CAUCAFALL_COCO17_NAMES):
            xc = f"{j_name}_x"
            yc = f"{j_name}_y"
            if xc in grp_sorted.columns and yc in grp_sorted.columns:
                xv = pd.to_numeric(grp_sorted[xc], errors="coerce").fillna(0.0).to_numpy(np.float32)
                yv = pd.to_numeric(grp_sorted[yc], errors="coerce").fillna(0.0).to_numpy(np.float32)
                valid = np.isfinite(xv) & np.isfinite(yv) & (xv > 0.0) & (yv > 0.0)
                kpts_all[:, j_idx, 0] = np.where(valid, xv, 0.0)
                kpts_all[:, j_idx, 1] = np.where(valid, yv, 0.0)
                kpts_all[:, j_idx, 2] = np.where(valid, scores, 0.0)

        for i in range(n_f):
            raw_seq[i] = normalize_frame(kpts_all[i])

        labels = (pd.to_numeric(grp_sorted["is_fall"], errors="coerce").fillna(0).to_numpy(np.int64) > 0).astype(
            np.int64
        )
        # Group strictly by subject so all 10 actions of a subject stay in the same CV fold
        group_id = f"caucafall:{str(subj).strip()}"
        wx, wy, wg, wv = slice_sequence_to_windows(
            raw_seq, labels, group_id, seq_len=seq_len, frame_stride=frame_stride
        )
        xs.extend(wx)
        ys.extend(wy)
        gs.extend(wg)
        vs.extend(wv)

    if not xs:
        raise RuntimeError(f"CAUCAFall extraction produced 0 valid windows from {p}")

    np.savez_compressed(
        str(out_path),
        X_raw=np.asarray(xs, dtype=np.float32),
        y=np.asarray(ys, dtype=np.int64),
        groups=np.asarray(gs, dtype=object),
        visibility=np.asarray(vs, dtype=np.float32),
        meta_json=json.dumps({"source": "caucafall", "sequences": int(df.groupby(["subject", "action"]).ngroups)}),
    )
    logger.info("[CAUCAFall] Saved %d windows (%d fall) to %s", len(ys), int(np.sum(ys)), out_path)
    return out_path


# ==============================================================================
# 5. NEW Public Dataset D: GMDCSA-24 (160 Real Videos · Night · Partial Occlusion · Sleeping ADL)
#    Source: GitHub `ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos`
# ==============================================================================

GMDCSA24_GITHUB_URL = "https://github.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos.git"
_GMDCSA_FALL_RE = re.compile(
    r"(?:fall(?:ing)?)\b[^\[\];]*\[\s*([0-9]+(?:\.[0-9]+)?)\s*(?:to|-)\s*([0-9]+(?:\.[0-9]+)?)\s*\]",
    flags=re.IGNORECASE,
)


def download_gmdcsa24_github(target_dir: str | Path) -> Path:
    """Clone the open GMDCSA-24 video repository (`Subject 1..4`, 160 videos + CSV labels)."""
    out = Path(target_dir)
    if (out / "Subject 1").is_dir() and any(out.rglob("*.mp4")):
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", GMDCSA24_GITHUB_URL, str(out)],
        check=True,
    )
    return out


def parse_gmdcsa24_fall_intervals(classes_str: str) -> list[tuple[float, float]]:
    """Extract all `(start_sec, end_sec)` fall intervals from a GMDCSA-24 `Classes` string."""
    intervals: list[tuple[float, float]] = []
    for m in _GMDCSA_FALL_RE.finditer(str(classes_str or "")):
        t0, t1 = float(m.group(1)), float(m.group(2))
        if t1 > t0:
            intervals.append((t0, t1))
    return intervals


def _load_gmdcsa_csv_map(csv_path: Path) -> dict[str, tuple[float | None, str]]:
    """Map lowercase filename -> `(length_sec, classes_str)` for a GMDCSA-24 Subject CSV."""
    out: dict[str, tuple[float | None, str]] = {}
    if not csv_path.is_file():
        return out
    try:
        df = pd.read_csv(csv_path)
    except Exception:
        return out
    cols = {str(c).strip().lower(): c for c in df.columns}
    fn_col = cols.get("file name") or cols.get("filename")
    len_col = cols.get("length (seconds)") or cols.get("length")
    cls_col = cols.get("classes")
    if not fn_col:
        return out
    for _, row in df.iterrows():
        fname = str(row[fn_col]).strip().lower()
        if not fname or fname == "nan":
            continue
        length_s: float | None = None
        if len_col is not None:
            try:
                v = float(row[len_col])
                if v > 0:
                    length_s = v
            except (ValueError, TypeError):
                pass
        cls_s = str(row[cls_col]) if cls_col is not None else ""
        out[fname] = (length_s, cls_s)
    return out


def extract_gmdcsa24_to_npz(
    gmdcsa_dir: str | Path,
    out_npz: str | Path,
    yolo_weights: str = "yolo11s-pose.pt",
    seq_len: int = 30,
    frame_stride: int = 2,
    imgsz: int = 640,
    device: str = "auto",
) -> Path:
    """
    Extract GMDCSA-24 real-world Fall & ADL videos (including Lights-Off night scenes,
    partial-body occlusion, and sitting-to-sleeping Hard Negatives) via YOLOv11-Pose.
    """
    from ultralytics import YOLO

    root = Path(gmdcsa_dir)
    out_path = Path(out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    subject_dirs = sorted(p for p in root.iterdir() if p.is_dir() and p.name.lower().startswith("subject"))
    if not subject_dirs:
        raise FileNotFoundError(f"No GMDCSA-24 'Subject *' directories found under {root}")

    tasks: list[tuple[str, str, Path, list[tuple[float, float]], float | None]] = []
    for sdir in subject_dirs:
        subj_slug = re.sub(r"\s+", "_", sdir.name.strip().lower())
        for kind, csv_name in (("fall", "Fall.csv"), ("adl", "ADL.csv")):
            csv_map = _load_gmdcsa_csv_map(sdir / csv_name)
            vdir = next((p for p in sdir.iterdir() if p.is_dir() and p.name.lower() == kind), None)
            if vdir is None:
                continue
            for vp in sorted(p for p in vdir.iterdir() if p.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv")):
                len_s, cls_s = csv_map.get(vp.name.lower(), (None, ""))
                intervals = parse_gmdcsa24_fall_intervals(cls_s) if kind == "fall" else []
                tasks.append((subj_slug, kind, vp, intervals, len_s))

    if not tasks:
        raise FileNotFoundError(f"No GMDCSA-24 videos found under {root}")

    pose_model = YOLO(yolo_weights)
    dev_str = str(resolve_device(device))
    xs, ys, gs, vs = [], [], [], []

    for subj_slug, kind, vpath, intervals, declared_len in tqdm(tasks, desc="Extracting GMDCSA-24"):
        try:
            raw_frames = extract_video_raw52(
                vpath, pose_model, imgsz=imgsz, device=dev_str, frame_stride=frame_stride
            )
        except Exception as exc:
            logger.warning("[GMDCSA-24] Skip unreadable video %s: %s", vpath, exc)
            continue
        n_f = len(raw_frames)
        if n_f == 0:
            continue

        labels = np.zeros(n_f, dtype=np.int64)
        if kind == "fall":
            fps = _probe_video_fps(vpath, default_fps=30.0)
            if declared_len and declared_len > 0.5:
                eff_fps = float(n_f) / float(declared_len)
                if 5.0 <= eff_fps <= 120.0:
                    fps = eff_fps
            if intervals:
                for t0, t1 in intervals:
                    i0 = max(0, int(round(t0 * fps)))
                    i1 = min(n_f, int(round(t1 * fps)) + 1)
                    if i1 > i0:
                        labels[i0:i1] = 1
            else:
                labels[n_f // 3 :] = 1

        group_id = f"gmdcsa24:{subj_slug}_{kind}_{vpath.stem}"
        wx, wy, wg, wv = slice_sequence_to_windows(
            raw_frames, labels, group_id, seq_len=seq_len, frame_stride=frame_stride
        )
        xs.extend(wx)
        ys.extend(wy)
        gs.extend(wg)
        vs.extend(wv)

    if not xs:
        raise RuntimeError(f"GMDCSA-24 extraction produced 0 valid windows from {root}")

    np.savez_compressed(
        str(out_path),
        X_raw=np.asarray(xs, dtype=np.float32),
        y=np.asarray(ys, dtype=np.int64),
        groups=np.asarray(gs, dtype=object),
        visibility=np.asarray(vs, dtype=np.float32),
        meta_json=json.dumps({"source": "gmdcsa24", "yolo_weights": yolo_weights, "videos": len(tasks)}),
    )
    logger.info("[GMDCSA-24] Saved %d windows (%d fall) to %s", len(ys), int(np.sum(ys)), out_path)
    return out_path


# ==============================================================================
# 6. Multi-Person ByteTrack Outdoor / Vietnam Traffic CCTV Extractor (Hard Negatives)
#    Supports:
#      - HumynLabs/Street-videos (131 UNGATED urban street videos)
#      - nhthau/CCTV-giao-thong-da-nang (962 REAL Vietnamese street traffic CCTV clips)
#      - Custom user Hanoi/Vietnam folder (`custom_vietnam_videos/{fall,adl}/`)
# ==============================================================================

def _compute_raw52_torso_angle_and_aspect(raw52: np.ndarray, min_conf: float = 0.20) -> tuple[float, float, int, float]:
    """Quick geometry audit on a 52-dim normalized pose for label-noise safety filtering."""
    kpts = raw52[:51].reshape(17, 3)
    raw_asp = float(raw52[51])
    aspect = raw_asp if math.isfinite(raw_asp) else 0.0
    valid = kpts[:, 2] >= min_conf
    n_valid = int(valid.sum())
    mean_c = float(kpts[valid, 2].mean()) if n_valid > 0 else 0.0

    torso_angle = 0.0
    sh_idx = [j for j in (5, 6) if valid[j]]
    hp_idx = [j for j in (11, 12) if valid[j]]
    if sh_idx and hp_idx:
        sh = kpts[sh_idx, :2].mean(axis=0)
        hp = kpts[hp_idx, :2].mean(axis=0)
        dx = float((hp[0] - sh[0]) * max(aspect, 1e-3))
        dy = float(hp[1] - sh[1])
        torso_angle = float(np.arctan2(abs(dx), abs(dy) + 1e-6))
    return torso_angle, aspect, n_valid, mean_c


def _reset_pose_tracker(pose_model: Any) -> None:
    """Reset Ultralytics ByteTrack state cleanly between independent outdoor videos."""
    pred = getattr(pose_model, "predictor", None)
    trackers = getattr(pred, "trackers", None) if pred is not None else None
    if trackers:
        for tr in trackers:
            if hasattr(tr, "reset"):
                tr.reset()


def extract_multiperson_outdoor_tracks_raw52(
    video_path: str | Path,
    pose_model: Any,
    group_id: str,
    seq_len: int = 30,
    frame_stride: int = 2,
    imgsz: int = 640,
    det_conf: float = 0.25,
    device: str = "auto",
    tracker_cfg: str = "bytetrack.yaml",
    min_track_steps: int = 20,
    min_mean_valid_joints: float = 6.0,
    min_mean_conf: float = 0.30,
    filter_collapsed_outliers: bool = True,
    max_frames: int = 900,
    max_windows_per_video: int = 120,
) -> tuple[list[np.ndarray], list[int], list[str], list[float]]:
    """
    Extract clean per-person 52-dim `(seq_len, 52)` trajectories from multi-person outdoor
    street / Vietnamese traffic CCTV videos using ByteTrack (`persist=True`).

    Safety guards:
      - Keeps every tracked person ID in its own continuous trajectory (never mixes people).
      - Rejects low-quality / tiny distant detections (`valid_joints < 6` or `mean_conf < 0.30`).
      - When `filter_collapsed_outliers=True` (unlabeled traffic/street videos), automatically
        drops any window containing >= 6 horizontal-on-ground steps (`torso_angle >= 66 deg`
        and `aspect >= 1.35`) so an accidental real street fall NEVER contaminates `y = 0`!
    """
    vpath = Path(video_path)
    dev_str = str(resolve_device(device))
    stride = max(1, int(frame_stride))
    _reset_pose_tracker(pose_model)

    # Resolve custom bytetrack_fall.yaml if available locally
    local_bt = Path(__file__).resolve().parent.parent / "bytetrack_fall.yaml"
    eff_tracker = str(local_bt) if local_bt.is_file() and tracker_cfg == "bytetrack.yaml" else tracker_cfg

    # Map track_id -> list of (raw52, torso_angle, aspect, valid_count, mean_conf)
    tracks_buf: dict[int, list[tuple[np.ndarray, float, float, int, float]]] = {}
    f_idx = 0
    for frame in _iter_video_frames_safe(vpath):
        if f_idx >= max_frames:
            break
        if f_idx % stride == 0:
            res_list = pose_model.track(
                source=frame,
                persist=True,
                tracker=eff_tracker,
                imgsz=imgsz,
                conf=det_conf,
                device=dev_str,
                verbose=False,
            )
            res = res_list[0] if res_list else None
            if (
                res is not None
                and res.boxes is not None
                and res.boxes.id is not None
                and res.keypoints is not None
                and res.keypoints.data is not None
            ):
                tids = res.boxes.id.detach().cpu().numpy().reshape(-1)
                kpts_all = res.keypoints.data.detach().cpu().numpy().astype(np.float32)
                if kpts_all.ndim != 3 or kpts_all.shape[1] < 17 or kpts_all.shape[2] < 3:
                    f_idx += 1
                    continue
                n = min(len(tids), len(kpts_all))
                for i in range(n):
                    if not np.isfinite(tids[i]):
                        continue
                    tid = int(tids[i])
                    raw52 = normalize_frame(kpts_all[i, :17, :3])
                    t_ang, asp, n_val, m_conf = _compute_raw52_torso_angle_and_aspect(raw52)
                    tracks_buf.setdefault(tid, []).append((raw52, t_ang, asp, n_val, m_conf))
        f_idx += 1

    _reset_pose_tracker(pose_model)

    xs, ys, gs, vs = [], [], [], []
    step = max(1, seq_len // 2)
    for _, entries in sorted(tracks_buf.items()):
        if len(entries) < min_track_steps:
            continue
        raw_arr = np.stack([e[0] for e in entries], axis=0).astype(np.float32)
        angs = np.array([e[1] for e in entries], dtype=np.float32)
        asps = np.array([e[2] for e in entries], dtype=np.float32)
        nvals = np.array([e[3] for e in entries], dtype=np.float32)
        confs = np.array([e[4] for e in entries], dtype=np.float32)

        if float(nvals.mean()) < min_mean_valid_joints or float(confs.mean()) < min_mean_conf:
            continue

        if len(raw_arr) < seq_len:
            pad = seq_len - len(raw_arr)
            raw_arr = np.vstack([raw_arr, np.repeat(raw_arr[-1:], pad, axis=0)])
            angs = np.concatenate([angs, np.repeat(angs[-1:], pad)])
            asps = np.concatenate([asps, np.repeat(asps[-1:], pad)])

        for s in range(0, max(1, len(raw_arr) - seq_len + 1), step):
            chunk = raw_arr[s : s + seq_len]
            if not np.any(chunk):
                continue
            if filter_collapsed_outliers:
                w_ang = angs[s : s + seq_len]
                w_asp = asps[s : s + seq_len]
                horiz_hits = int(np.sum(((w_ang >= 1.10) & (w_asp >= 1.30)) | (w_asp >= 1.65)))
                if horiz_hits >= 2 or float(w_asp.max()) >= 1.75:
                    continue
            xs.append(chunk.astype(np.float32))
            ys.append(0)
            gs.append(group_id)
            vs.append(float(np.mean(chunk[:, 2:51:3] >= 0.20)))
            if len(xs) >= max_windows_per_video:
                return xs, ys, gs, vs
    return xs, ys, gs, vs


def _list_hf_dataset_files(repo_id: str, subdir: str = "", hf_token: str | None = None) -> list[dict[str, Any]]:
    url = f"https://huggingface.co/api/datasets/{repo_id}/tree/main"
    if subdir:
        url = f"{url}/{subdir.strip('/')}"
    headers = {"User-Agent": "FallDetectionV4/1.0"}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_hf_outdoor_street_videos(
    target_dir: str | Path,
    max_videos: int = 50,
    max_file_mb: float = 18.0,
) -> Path:
    """
    Download ungated real-world urban outdoor street videos from `HumynLabs/Street-videos`
    (squares, intersections, crosswalks, parked/moving traffic, pedestrians).
    """
    out = Path(target_dir)
    out.mkdir(parents=True, exist_ok=True)
    repo_id = "HumynLabs/Street-videos"
    tree = _list_hf_dataset_files(repo_id)
    candidates = [
        x
        for x in tree
        if str(x.get("path", "")).lower().endswith((".mp4", ".mov"))
        and 300_000 <= int(x.get("size", 0)) <= int(max_file_mb * 1024 * 1024)
    ]
    candidates.sort(key=lambda x: str(x["path"]))
    selected = candidates[: max(1, int(max_videos))]
    for idx, entry in enumerate(tqdm(selected, desc="Downloading Outdoor Street videos")):
        rpath = str(entry["path"])
        ext = Path(rpath).suffix.lower() or ".mp4"
        dest = out / f"street_{idx:03d}{ext}"
        if dest.is_file() and dest.stat().st_size > 100_000:
            continue
        url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{urllib.parse.quote(rpath, safe='/')}"
        try:
            _download_url_to_file(url, dest, timeout=60)
        except Exception as exc:
            logger.warning("[OutdoorStreet] Failed downloading %s: %s", rpath, exc)
    return out


def extract_outdoor_street_to_npz(
    street_dir: str | Path,
    out_npz: str | Path,
    yolo_weights: str = "yolo11s-pose.pt",
    seq_len: int = 30,
    frame_stride: int = 2,
    imgsz: int = 640,
    device: str = "auto",
    source_name: str = "outdoor_street",
) -> Path:
    """Extract multi-person outdoor street Hard Negatives (`y = 0`) to a reusable 52-dim `.npz`."""
    from ultralytics import YOLO

    root = Path(street_dir)
    out_path = Path(out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    videos = sorted(p for p in root.rglob("*") if p.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv"))
    if not videos:
        raise FileNotFoundError(f"No outdoor street videos found under {root}")

    pose_model = YOLO(yolo_weights)
    dev_str = str(resolve_device(device))
    xs, ys, gs, vs = [], [], [], []
    for vpath in tqdm(videos, desc=f"Extracting {source_name}"):
        gid = f"{source_name}:{vpath.stem}"
        try:
            wx, wy, wg, wv = extract_multiperson_outdoor_tracks_raw52(
                vpath,
                pose_model,
                group_id=gid,
                seq_len=seq_len,
                frame_stride=frame_stride,
                imgsz=imgsz,
                device=dev_str,
            )
            xs.extend(wx)
            ys.extend(wy)
            gs.extend(wg)
            vs.extend(wv)
        except Exception as exc:
            logger.warning("[%s] Skip unreadable video %s: %s", source_name, vpath, exc)

    if not xs:
        raise RuntimeError(f"{source_name} extraction produced 0 valid tracks from {root}")

    np.savez_compressed(
        str(out_path),
        X_raw=np.asarray(xs, dtype=np.float32),
        y=np.asarray(ys, dtype=np.int64),
        groups=np.asarray(gs, dtype=object),
        visibility=np.asarray(vs, dtype=np.float32),
        meta_json=json.dumps({"source": source_name, "yolo_weights": yolo_weights, "videos": len(videos)}),
    )
    logger.info("[%s] Saved %d outdoor Hard Negative windows to %s", source_name, len(ys), out_path)
    return out_path


def download_vn_traffic_cctv_hf(
    target_dir: str | Path,
    max_videos: int = 80,
    hf_token: str | None = None,
) -> Path:
    """
    Download REAL Vietnamese Traffic CCTV `.mp4` clips from `nhthau/CCTV-giao-thong-da-nang`
    (962 clips of dense Vietnamese motorbikes, scooters, sidewalks & elevated street CCTV).

    Requires free 1-click dataset access agreement on Hugging Face + `HF_TOKEN`.
    """
    token = (hf_token or os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if not token:
        raise RuntimeError(
            "Dataset 'nhthau/CCTV-giao-thong-da-nang' yêu cầu HF_TOKEN miễn phí. "
            "Nhấn 'Agree' tại https://huggingface.co/datasets/nhthau/CCTV-giao-thong-da-nang "
            "rồi đặt biến môi trường HF_TOKEN (hoặc Colab Secret HF_TOKEN)."
        )

    out = Path(target_dir)
    out.mkdir(parents=True, exist_ok=True)
    repo_id = "nhthau/CCTV-giao-thong-da-nang"
    tree = _list_hf_dataset_files(repo_id, subdir="clips", hf_token=token)
    clips = sorted(
        [x for x in tree if str(x.get("path", "")).lower().endswith(".mp4")],
        key=lambda x: str(x["path"]),
    )
    if not clips:
        raise RuntimeError(f"No .mp4 clips listed in {repo_id}/clips")

    # Sample evenly across the 962 clips for maximum camera-angle & time-of-day diversity
    n_take = min(len(clips), max(1, int(max_videos)))
    pick_idx = np.linspace(0, len(clips) - 1, n_take, dtype=int)
    selected = [clips[int(i)] for i in pick_idx]

    for entry in tqdm(selected, desc="Downloading Vietnam Traffic CCTV"):
        rpath = str(entry["path"])
        dest = out / Path(rpath).name
        if dest.is_file() and dest.stat().st_size > 50_000:
            continue
        url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{urllib.parse.quote(rpath, safe='/')}"
        try:
            _download_url_to_file(url, dest, hf_token=token, timeout=60)
        except Exception as exc:
            logger.warning("[VN_Traffic] Failed downloading %s: %s", rpath, exc)
    return out


def extract_vn_traffic_to_npz(
    vn_dir: str | Path,
    out_npz: str | Path,
    yolo_weights: str = "yolo11s-pose.pt",
    seq_len: int = 30,
    frame_stride: int = 2,
    imgsz: int = 640,
    device: str = "auto",
) -> Path:
    """Extract Vietnamese street CCTV multi-person tracks (`vn_traffic`, Hard Negatives `y = 0`)."""
    return extract_outdoor_street_to_npz(
        street_dir=vn_dir,
        out_npz=out_npz,
        yolo_weights=yolo_weights,
        seq_len=seq_len,
        frame_stride=frame_stride,
        imgsz=imgsz,
        device=device,
        source_name="vn_traffic",
    )


def extract_custom_outdoor_folder_to_npz(
    custom_dir: str | Path,
    out_npz: str | Path,
    yolo_weights: str = "yolo11s-pose.pt",
    seq_len: int = 30,
    frame_stride: int = 2,
    imgsz: int = 640,
    device: str = "auto",
) -> Path:
    """
    Extract user-supplied Hanoi / Vietnam street video clips from:
      - `<custom_dir>/adl/*.mp4`  -> Multi-person ByteTrack Outdoor Hard Negatives (`y = 0`)
      - `<custom_dir>/fall/*.mp4` -> Positive street / motorbike fall clips (`y = 1`, optional
        `<custom_dir>/fall/annotations.csv` with columns `filename,start_sec,end_sec`)
    """
    from ultralytics import YOLO

    root = Path(custom_dir)
    out_path = Path(out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    adl_dir = root / "adl"
    fall_dir = root / "fall"
    adl_vids = sorted(p for p in adl_dir.rglob("*") if p.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv")) if adl_dir.is_dir() else []
    fall_vids = sorted(p for p in fall_dir.rglob("*") if p.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv")) if fall_dir.is_dir() else []
    if not adl_vids and not fall_vids:
        raise FileNotFoundError(f"No videos found under {adl_dir} or {fall_dir}")

    # Optional timestamp intervals for custom fall clips
    fall_ann: dict[str, list[tuple[float, float]]] = {}
    ann_csv = fall_dir / "annotations.csv"
    if ann_csv.is_file():
        df_ann = pd.read_csv(ann_csv)
        for _, row in df_ann.iterrows():
            fn = str(row.get("filename", "")).strip().lower()
            try:
                t0, t1 = float(row["start_sec"]), float(row["end_sec"])
                if fn and t1 > t0:
                    fall_ann.setdefault(fn, []).append((t0, t1))
            except (KeyError, ValueError, TypeError):
                pass

    pose_model = YOLO(yolo_weights)
    dev_str = str(resolve_device(device))
    xs, ys, gs, vs = [], [], [], []

    for vp in tqdm(adl_vids, desc="Extracting Custom VN ADL"):
        wx, wy, wg, wv = extract_multiperson_outdoor_tracks_raw52(
            vp, pose_model, group_id=f"custom_vn:adl_{vp.stem}", seq_len=seq_len, frame_stride=frame_stride, imgsz=imgsz, device=dev_str
        )
        xs.extend(wx); ys.extend(wy); gs.extend(wg); vs.extend(wv)

    for vp in tqdm(fall_vids, desc="Extracting Custom VN Fall"):
        raw_frames = extract_video_raw52(vp, pose_model, imgsz=imgsz, device=dev_str, frame_stride=frame_stride)
        if len(raw_frames) == 0:
            continue
        labels = np.zeros(len(raw_frames), dtype=np.int64)
        ivs = fall_ann.get(vp.name.lower())
        if ivs:
            fps = _probe_video_fps(vp, default_fps=30.0)
            for t0, t1 in ivs:
                labels[max(0, int(round(t0 * fps))) : min(len(raw_frames), int(round(t1 * fps)) + 1)] = 1
        else:
            labels[len(raw_frames) // 3 :] = 1
        wx, wy, wg, wv = slice_sequence_to_windows(
            raw_frames, labels, f"custom_vn:fall_{vp.stem}", seq_len=seq_len, frame_stride=frame_stride
        )
        xs.extend(wx); ys.extend(wy); gs.extend(wg); vs.extend(wv)

    if not xs:
        raise RuntimeError(f"Custom outdoor folder produced 0 valid windows from {root}")

    np.savez_compressed(
        str(out_path),
        X_raw=np.asarray(xs, dtype=np.float32),
        y=np.asarray(ys, dtype=np.int64),
        groups=np.asarray(gs, dtype=object),
        visibility=np.asarray(vs, dtype=np.float32),
        meta_json=json.dumps({"source": "custom_vn", "adl_videos": len(adl_vids), "fall_videos": len(fall_vids)}),
    )
    logger.info("[CustomVN] Saved %d windows (%d fall) to %s", len(ys), int(np.sum(ys)), out_path)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract public indoor & outdoor/Vietnam fall datasets to 52-dim .npz"
    )
    parser.add_argument(
        "--dataset",
        choices=["le2i", "urfd", "caucafall", "gmdcsa24", "outdoor_street", "vn_traffic", "custom_vn"],
        required=True,
    )
    parser.add_argument("--input-dir", type=str, required=True)
    parser.add_argument("--out-npz", type=str, required=True)
    parser.add_argument("--yolo-weights", type=str, default="yolo11s-pose.pt")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max-videos", type=int, default=60)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    if args.dataset == "le2i":
        if args.download:
            download_le2i_kaggle(args.input_dir)
        extract_le2i_to_npz(args.input_dir, args.out_npz, yolo_weights=args.yolo_weights, device=args.device)
    elif args.dataset == "urfd":
        if args.download:
            download_urfd_official(args.input_dir)
        extract_urfd_to_npz(args.input_dir, args.out_npz, yolo_weights=args.yolo_weights, device=args.device)
    elif args.dataset == "caucafall":
        csv_p = Path(args.input_dir) / "keypoints_raw.csv" if Path(args.input_dir).is_dir() or not str(args.input_dir).endswith(".csv") else Path(args.input_dir)
        if args.download:
            download_caucafall_hf(csv_p)
        extract_caucafall_to_npz(csv_p, args.out_npz)
    elif args.dataset == "gmdcsa24":
        if args.download:
            download_gmdcsa24_github(args.input_dir)
        extract_gmdcsa24_to_npz(args.input_dir, args.out_npz, yolo_weights=args.yolo_weights, device=args.device)
    elif args.dataset == "outdoor_street":
        if args.download:
            download_hf_outdoor_street_videos(args.input_dir, max_videos=args.max_videos)
        extract_outdoor_street_to_npz(args.input_dir, args.out_npz, yolo_weights=args.yolo_weights, device=args.device)
    elif args.dataset == "vn_traffic":
        if args.download:
            download_vn_traffic_cctv_hf(args.input_dir, max_videos=args.max_videos)
        extract_vn_traffic_to_npz(args.input_dir, args.out_npz, yolo_weights=args.yolo_weights, device=args.device)
    else:
        extract_custom_outdoor_folder_to_npz(args.input_dir, args.out_npz, yolo_weights=args.yolo_weights, device=args.device)


if __name__ == "__main__":
    main()
