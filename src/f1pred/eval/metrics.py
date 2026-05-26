"""Evaluation metrics. All take numpy arrays of 0/1 labels and [0,1] probabilities."""
from __future__ import annotations

import numpy as np


def brier(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return float(np.mean((y_prob - y_true) ** 2))


def log_loss(y_true: np.ndarray, y_prob: np.ndarray, eps: float = 1e-15) -> float:
    p = np.clip(y_prob, eps, 1 - eps)
    return float(-np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p)))


def top3_accuracy_per_race(
    race_ids: np.ndarray, y_prob: np.ndarray, y_true: np.ndarray
) -> float:
    """Fraction of predicted top-3 drivers that actually finished top-3, averaged per race.

    If the ground-truth podium has fewer than 3 drivers (shouldn't happen for a
    real race, but defensive), normalizes to that count.
    """
    acc = []
    for rid in np.unique(race_ids):
        mask = race_ids == rid
        probs = y_prob[mask]
        labels = y_true[mask]
        if len(probs) < 3:
            continue
        top3 = np.argsort(-probs)[:3]
        predicted_podium = set(top3.tolist())
        actual_podium = set(np.where(labels == 1)[0].tolist())
        denom = min(3, len(actual_podium)) or 1
        acc.append(len(predicted_podium & actual_podium) / denom)
    return float(np.mean(acc)) if acc else 0.0


def calibration_bins(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> list[tuple[float, float, int]]:
    """Return [(bin_midpoint, empirical_rate, count), ...] for plotting."""
    edges = np.linspace(0, 1, n_bins + 1)
    out: list[tuple[float, float, int]] = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi if i < n_bins - 1 else y_prob <= hi)
        mid = (lo + hi) / 2
        cnt = int(mask.sum())
        rate = float(y_true[mask].mean()) if cnt > 0 else 0.0
        out.append((float(mid), rate, cnt))
    return out
