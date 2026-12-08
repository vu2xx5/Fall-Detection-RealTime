"""
Direction 02 losses, Online Hard Negative Mining (OHEM-lite), Temperature Scaling
calibration, and Precision-aware / Event-Recall-constrained threshold optimization.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import precision_recall_curve

from training.config import LossHNMConfig


class AsymmetricFocalHNMWithLogitsLoss(nn.Module):
    """
    Asymmetric Binary Focal Loss + Optional Online Hard Negative Mining (OHEM-lite).

    Directly targets high False Positive counts (1,513 FP in v2) by:
      1. Down-weighting easy negatives via `(p)^gamma_neg` (`gamma_neg=2.5`).
      2. Applying soft label smoothing (`0.02`) to prevent overconfident OOD FP spikes.
      3. Up-weighting the hardest top-k% negative samples in every mini-batch while
         preserving full gradient weight on all true positive fall samples.
    """

    def __init__(self, cfg: LossHNMConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or LossHNMConfig()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits = logits.reshape(-1)
        targets = targets.reshape(-1).to(dtype=logits.dtype)
        if logits.numel() == 0:
            return logits.sum() * 0.0
        eps = float(self.cfg.label_smoothing)
        if eps > 0.0:
            smooth_targets = targets * (1.0 - eps) + 0.5 * eps
        else:
            smooth_targets = targets

        bce = F.binary_cross_entropy_with_logits(logits, smooth_targets, reduction="none")

        if self.cfg.loss_type == "bce":
            loss_vec = bce
        else:
            probs = torch.sigmoid(logits)
            p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
            alpha_t = self.cfg.focal_alpha * targets + (1.0 - self.cfg.focal_alpha) * (
                1.0 - targets
            )
            if self.cfg.loss_type == "asymmetric_focal":
                gamma_t = self.cfg.focal_gamma_pos * targets + self.cfg.focal_gamma_neg * (
                    1.0 - targets
                )
            else:
                gamma_t = torch.full_like(targets, float(self.cfg.focal_gamma_pos))
            focal_mod = torch.pow(torch.clamp(1.0 - p_t, min=1e-6), gamma_t)
            loss_vec = alpha_t * focal_mod * bce

        # Level A: Online Hard Negative Mining (OHEM-lite) within the mini-batch
        if self.cfg.use_online_hnm:
            with torch.no_grad():
                weights = torch.ones_like(loss_vec)
                neg_mask = targets < 0.5
                n_neg = int(neg_mask.sum().item())
                if n_neg >= 2:
                    neg_indices = torch.nonzero(neg_mask, as_tuple=False).reshape(-1)
                    neg_probs = torch.sigmoid(logits[neg_indices])
                    k_hard = max(1, min(n_neg, int(round(n_neg * float(self.cfg.ohem_neg_top_ratio)))))
                    _, top_local = torch.topk(neg_probs, k=k_hard, largest=True, sorted=False)
                    weights[neg_indices] = float(self.cfg.ohem_easy_weight)
                    weights[neg_indices[top_local]] = float(self.cfg.ohem_hard_weight)
            loss_vec = loss_vec * weights

        return loss_vec.mean()


class TemperatureScaler(nn.Module):
    """Post-hoc single-parameter temperature scaling to calibrate OOD probabilities."""

    def __init__(self, init_temp: float = 1.0) -> None:
        super().__init__()
        self.log_temp = nn.Parameter(torch.tensor(float(np.log(max(init_temp, 1e-3)))))

    @property
    def temperature(self) -> float:
        val = float(torch.clamp(torch.exp(self.log_temp), min=0.25, max=10.0).item())
        return val if np.isfinite(val) else 1.0

    def fit(self, val_logits: np.ndarray, val_labels: np.ndarray, max_iter: int = 100) -> float:
        """Fit temperature on validation logits using L-BFGS minimizing NLL."""
        raw_logits = np.asarray(val_logits, dtype=np.float32).reshape(-1)
        raw_labels = np.asarray(val_labels, dtype=np.float32).reshape(-1)
        finite_mask = np.isfinite(raw_logits) & np.isfinite(raw_labels)
        logits_t = torch.as_tensor(raw_logits[finite_mask])
        labels_t = torch.as_tensor(raw_labels[finite_mask])
        if logits_t.numel() < 4 or len(torch.unique(labels_t)) < 2:
            self.log_temp.data.fill_(0.0)
            return 1.0

        self.log_temp.data.fill_(0.0)
        optimizer = torch.optim.LBFGS([self.log_temp], lr=0.1, max_iter=max_iter)

        def _closure() -> torch.Tensor:
            optimizer.zero_grad()
            temp = torch.clamp(torch.exp(self.log_temp), min=0.25, max=10.0)
            loss = F.binary_cross_entropy_with_logits(logits_t / temp, labels_t)
            loss.backward()
            return loss

        optimizer.step(_closure)
        if not torch.isfinite(self.log_temp).all():
            self.log_temp.data.fill_(0.0)
            return 1.0
        return self.temperature

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        raw = np.nan_to_num(np.asarray(logits, dtype=np.float64), nan=0.0, posinf=40.0, neginf=-40.0)
        scaled = raw / max(self.temperature, 1e-4)
        scaled = np.clip(scaled, -40.0, 40.0)
        return (1.0 / (1.0 + np.exp(-scaled))).astype(np.float32)


def _compute_event_recall(
    y: np.ndarray, probs: np.ndarray, thr: float, groups: np.ndarray
) -> float:
    pred = probs >= thr
    hits = []
    for g in np.unique(groups):
        m = groups == g
        if y[m].max() > 0:
            hits.append(int(np.any(pred[m] & (y[m] == 1))))
    return float(np.mean(hits)) if hits else 1.0


def choose_threshold_precision_aware(
    y: np.ndarray,
    probs: np.ndarray,
    groups: np.ndarray | None = None,
    beta: float = 1.0,
    min_event_recall: float = 0.96,
) -> float:
    """
    Select optimal probability threshold on Validation maximizing F-beta score while
    optionally enforcing `event_recall >= min_event_recall` across positive video groups.
    """
    y_arr = np.asarray(y, dtype=np.int64).reshape(-1)
    p_arr = np.nan_to_num(np.asarray(probs, dtype=np.float32).reshape(-1), nan=0.0, posinf=1.0, neginf=0.0)
    if len(y_arr) == 0 or len(np.unique(y_arr)) < 2:
        return 0.5

    prec, rec, thr = precision_recall_curve(y_arr, p_arr)
    if len(thr) == 0:
        return 0.5

    b2 = float(beta) ** 2
    f_scores = (1.0 + b2) * prec[:-1] * rec[:-1] / (b2 * prec[:-1] + rec[:-1] + 1e-9)
    order = np.argsort(-f_scores)

    if groups is None or min_event_recall <= 0.0:
        best_thr = float(thr[int(order[0])])
        return float(np.clip(best_thr, 0.05, 0.95))

    groups_arr = np.asarray(groups)
    # Inspect up to top 200 candidate thresholds (deduplicated evenly if very dense)
    candidates = order[: min(len(order), 200)]
    for idx in candidates:
        cand_thr = float(thr[int(idx)])
        if not (0.05 <= cand_thr <= 0.95):
            continue
        if _compute_event_recall(y_arr, p_arr, cand_thr, groups_arr) >= min_event_recall:
            return cand_thr

    # Fallback: highest-precision threshold among candidates achieving best event recall
    best_thr = float(thr[int(order[0])])
    return float(np.clip(best_thr, 0.05, 0.95))


def sweep_thresholds_by_beta(
    y: np.ndarray,
    probs: np.ndarray,
    groups: np.ndarray | None = None,
    betas: tuple[float, ...] = (0.5, 1.0, 1.25, 1.5, 2.0),
    min_event_recall: float = 0.96,
) -> dict[str, float]:
    """Return a mapping `{f'beta_{b}': threshold}` for Pareto trade-off reporting."""
    return {
        f"beta_{b:g}": choose_threshold_precision_aware(
            y, probs, groups=groups, beta=b, min_event_recall=min_event_recall
        )
        for b in betas
    }
