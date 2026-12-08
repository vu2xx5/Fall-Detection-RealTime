"""
Disk-backed raw 52-dim memmap dataset, source-balanced + dynamic Hard Negative Mining
sampler, and chunked feature standardization stats computation.
"""

from __future__ import annotations

import gc
import os
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from features import FEATURE_DIM, RAW_DIM, build_features
from training.augmentations import apply_domain_augmentation
from training.config import AugmentationConfig


class RawMemmapFallDataset(Dataset):
    """
    Memory-safe Dataset reading raw `(N, T, 52)` windows from disk memmap or ndarray.

    When `train=True`, applies geometrically consistent Domain Generalization
    augmentations in 2D skeleton space BEFORE calling `features.build_features` (108-dim),
    then standardizes with `(x - mean) / std`.
    """

    def __init__(
        self,
        X_raw: np.ndarray,
        y: np.ndarray,
        mean: np.ndarray,
        std: np.ndarray,
        indices: np.ndarray | None = None,
        train: bool = False,
        aug_cfg: AugmentationConfig | None = None,
        min_conf: float = 0.20,
        return_index: bool = False,
    ) -> None:
        self.X_raw = X_raw
        self.y = y
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.maximum(np.asarray(std, dtype=np.float32), 1e-6)
        self.indices = np.asarray(indices, dtype=np.int64) if indices is not None else None
        self.train = bool(train)
        self.aug_cfg = aug_cfg or AugmentationConfig()
        self.min_conf = float(min_conf)
        self.return_index = bool(return_index)

    def __len__(self) -> int:
        return len(self.indices) if self.indices is not None else len(self.X_raw)

    def __getitem__(self, i: int):
        idx = int(self.indices[i]) if self.indices is not None else int(i)
        raw_win = np.array(self.X_raw[idx], dtype=np.float32, copy=True)

        if self.train and self.aug_cfg.enabled:
            raw_win = apply_domain_augmentation(
                raw_win, cfg=self.aug_cfg, min_conf=self.min_conf
            )

        feat = build_features(raw_win, min_conf=self.min_conf)
        feat = ((feat - self.mean) / self.std).astype(np.float32)
        if not np.all(np.isfinite(feat)):
            feat = np.nan_to_num(feat, nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)
        x_t = torch.from_numpy(feat)
        y_t = torch.tensor(float(self.y[idx]), dtype=torch.float32)
        if self.return_index:
            return x_t, y_t, int(i)
        return x_t, y_t


class DynamicSourceHNMSampler(Sampler[int]):
    """
    Source-balanced, class-aware sampler with dynamic epoch-level Hard Negative Mining.

    Eliminates SAFER's 96.42% dominance by assigning target probability mass per source
    (e.g. SAFER / Kaggle / Le2i / OCCU / URFD) and per class (`target_pos_ratio`), then
    smoothly boosting Hard Negative windows (`y=0, prob >= thresh`) between epochs.
    """

    def __init__(
        self,
        y_train: np.ndarray,
        sources_train: np.ndarray,
        source_target_weights: dict[str, float] | None = None,
        target_pos_ratio: float = 0.30,
        num_samples: int | None = None,
        seed: int = 42,
    ) -> None:
        self.y = np.asarray(y_train, dtype=np.int64).reshape(-1)
        self.sources = np.asarray(sources_train).reshape(-1)
        if len(self.y) != len(self.sources):
            raise ValueError("y_train and sources_train must have the same length.")
        self.n = len(self.y)
        if self.n == 0:
            raise ValueError("DynamicSourceHNMSampler requires at least 1 training sample.")
        self.target_pos_ratio = float(np.clip(target_pos_ratio, 0.05, 0.95))
        self.num_samples = max(0, int(num_samples)) if num_samples is not None else self.n
        self.seed = int(seed)
        self._epoch = 0

        unique_sources = np.unique(self.sources)
        raw_src_w: dict[str, float] = {}
        for s in unique_sources:
            s_key = str(s)
            if source_target_weights and s_key in source_target_weights:
                raw_src_w[s_key] = max(float(source_target_weights[s_key]), 1e-4)
            else:
                # Default: inverse sqrt frequency fallback for unseen source names
                raw_src_w[s_key] = 1.0 / max(np.sqrt(float(np.sum(self.sources == s))), 1.0)
        total_w = sum(raw_src_w.values())
        self.source_weights = {k: v / total_w for k, v in raw_src_w.items()}

        base = np.zeros(self.n, dtype=np.float64)
        for s in unique_sources:
            s_key = str(s)
            w_s = self.source_weights[s_key]
            m_src = self.sources == s
            m_pos = m_src & (self.y == 1)
            m_neg = m_src & (self.y == 0)
            n_pos = int(m_pos.sum())
            n_neg = int(m_neg.sum())
            if n_pos > 0 and n_neg > 0:
                base[m_pos] = (w_s * self.target_pos_ratio) / n_pos
                base[m_neg] = (w_s * (1.0 - self.target_pos_ratio)) / n_neg
            elif n_pos > 0:
                base[m_pos] = w_s / n_pos
            elif n_neg > 0:
                base[m_neg] = w_s / n_neg

        # Re-normalize global positive vs negative mass so negative-only outdoor Hard-Negative
        # sources (e.g. outdoor_street, vn_traffic) never dilute `target_pos_ratio` on early epochs.
        pos_mask = self.y == 1
        neg_mask = self.y == 0
        pos_mass = float(base[pos_mask].sum())
        neg_mass = float(base[neg_mask].sum())
        if pos_mass > 0.0 and neg_mass > 0.0:
            base[pos_mask] *= self.target_pos_ratio / pos_mass
            base[neg_mask] *= (1.0 - self.target_pos_ratio) / neg_mass

        base_sum = base.sum()
        self.base_weights = (base / base_sum) if base_sum > 0 else np.full(self.n, 1.0 / max(self.n, 1))
        self.hnm_multipliers = np.ones(self.n, dtype=np.float64)
        self.current_weights = self.base_weights.copy()

    def update_hard_negatives(
        self,
        local_neg_indices: np.ndarray,
        neg_probs: np.ndarray,
        prob_thresh: float = 0.25,
        boost_scale: float = 3.0,
        max_boost: float = 4.0,
    ) -> dict[str, float]:
        """
        Update negative sampling multipliers based on latest model false-positive probabilities
        while preserving the overall positive/negative balance across the epoch.
        """
        idx_arr = np.asarray(local_neg_indices, dtype=np.int64).reshape(-1)
        p_arr = np.clip(
            np.nan_to_num(np.asarray(neg_probs, dtype=np.float64).reshape(-1), nan=0.0, posinf=1.0, neginf=0.0),
            0.0,
            1.0,
        )
        if len(idx_arr) != len(p_arr):
            raise ValueError("local_neg_indices and neg_probs must have the same length.")

        self.hnm_multipliers.fill(1.0)
        hard_mask = p_arr >= float(prob_thresh)
        if np.any(hard_mask):
            boosts = np.clip(1.0 + float(boost_scale) * (p_arr[hard_mask] ** 2), 1.0, float(max_boost))
            valid_hard_idx = idx_arr[hard_mask]
            # Strictly only boost true negative samples
            neg_guard = self.y[valid_hard_idx] == 0
            self.hnm_multipliers[valid_hard_idx[neg_guard]] = boosts[neg_guard]

        # Re-normalize negative mass to preserve target positive vs negative ratio
        updated = self.base_weights * self.hnm_multipliers
        pos_mask = self.y == 1
        neg_mask = self.y == 0
        pos_mass = float(updated[pos_mask].sum())
        neg_mass = float(updated[neg_mask].sum())
        if pos_mass > 0.0 and neg_mass > 0.0:
            target_neg_ratio = 1.0 - self.target_pos_ratio
            updated[pos_mask] *= self.target_pos_ratio / pos_mass
            updated[neg_mask] *= target_neg_ratio / neg_mass

        w_sum = float(updated.sum())
        if not np.isfinite(w_sum) or w_sum <= 0.0:
            self.current_weights = np.full(self.n, 1.0 / self.n, dtype=np.float64)
        else:
            self.current_weights = updated / w_sum
        return {
            "hard_neg_count": int(hard_mask.sum()),
            "hard_neg_ratio": float(hard_mask.mean()) if len(p_arr) else 0.0,
            "mean_hard_prob": float(p_arr[hard_mask].mean()) if np.any(hard_mask) else 0.0,
        }

    def __iter__(self) -> Iterator[int]:
        gen = np.random.default_rng(self.seed + self._epoch * 9973)
        self._epoch += 1
        sampled = gen.choice(self.n, size=self.num_samples, replace=True, p=self.current_weights)
        return iter(sampled.tolist())

    def __len__(self) -> int:
        return self.num_samples


def compute_mean_std_from_raw_chunked(
    X_raw: np.ndarray,
    indices: np.ndarray,
    chunk_size: int = 10000,
    min_conf: float = 0.20,
    sample_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute exact 108-dim feature `(mean, std)` directly from disk-backed `(N, T, 52)` raw
    windows in RAM-safe chunks. Optionally accepts per-sample weights for source-balanced stats.
    """
    idx_arr = np.asarray(indices, dtype=np.int64)
    w_arr = (
        np.asarray(sample_weights, dtype=np.float64).reshape(-1)
        if sample_weights is not None
        else None
    )
    if w_arr is not None and len(w_arr) != len(idx_arr):
        raise ValueError("sample_weights must match indices length.")

    eff_chunk = max(1, int(chunk_size))
    total_w = 0.0
    s1 = np.zeros(FEATURE_DIM, dtype=np.float64)
    s2 = np.zeros(FEATURE_DIM, dtype=np.float64)

    for start in range(0, len(idx_arr), eff_chunk):
        end = min(start + eff_chunk, len(idx_arr))
        batch_idx = idx_arr[start:end]
        raw_part = np.asarray(X_raw[batch_idx], dtype=np.float32)
        feat_part = build_features(raw_part, min_conf=min_conf).astype(np.float64)
        if not np.all(np.isfinite(feat_part)):
            feat_part = np.nan_to_num(feat_part, nan=0.0, posinf=10.0, neginf=-10.0)
        n_b, t_b, _ = feat_part.shape

        if w_arr is None:
            flat = feat_part.reshape(-1, FEATURE_DIM)
            s1 += flat.sum(axis=0)
            s2 += (flat**2).sum(axis=0)
            total_w += float(len(flat))
        else:
            bw = w_arr[start:end]  # (n_b,)
            # Broadcast per-window weight evenly across all T timesteps
            s1 += np.einsum("b,btd->d", bw, feat_part)
            s2 += np.einsum("b,btd->d", bw, feat_part**2)
            total_w += float(bw.sum()) * float(t_b)

    denom = max(total_w, 1.0)
    mean = (s1 / denom).astype(np.float32)
    var = np.maximum(s2 / denom - (s1 / denom) ** 2, 0.0)
    std = (np.sqrt(var) + 1e-5).astype(np.float32)
    return mean, std


def merge_sources_to_raw_memmap(
    source_parts: Sequence[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    out_raw_path: str | Path,
    seq_len: int = 30,
    chunk_size: int = 10000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Merge multiple `(source_name, X_raw, y, groups, visibility)` datasets into one
    disk-backed `(N_total, seq_len, 52)` float32 memmap (`~50%` smaller than 108-dim memmap).
    """
    out_path = Path(out_raw_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    total_n = sum(len(part[2]) for part in source_parts)
    if total_n == 0:
        raise ValueError("Cannot merge empty dataset list.")

    mm = np.lib.format.open_memmap(
        str(out_path), mode="w+", dtype=np.float32, shape=(total_n, seq_len, RAW_DIM)
    )
    y_chunks, g_chunks, v_chunks, s_chunks = [], [], [], []
    offset = 0

    eff_chunk = max(1, int(chunk_size))
    for src_name, x_raw, y, groups, vis in source_parts:
        n_part = len(y)
        for i in range(0, n_part, eff_chunk):
            end = min(i + eff_chunk, n_part)
            mm[offset + i : offset + end] = np.asarray(x_raw[i:end], dtype=np.float32)
        offset += n_part
        y_chunks.append(np.asarray(y, dtype=np.int64))
        g_chunks.append(np.asarray(groups, dtype=object))
        v_chunks.append(np.asarray(vis, dtype=np.float32))
        s_chunks.append(np.asarray([src_name] * n_part, dtype=object))
        gc.collect()

    mm.flush()
    del mm
    gc.collect()

    X_raw_mmap = np.load(str(out_path), mmap_mode="r")
    y_all = np.concatenate(y_chunks, axis=0)
    groups_all = np.concatenate(g_chunks, axis=0)
    vis_all = np.concatenate(v_chunks, axis=0)
    source_all = np.concatenate(s_chunks, axis=0)
    return X_raw_mmap, y_all, groups_all, vis_all, source_all
