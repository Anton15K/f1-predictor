"""Baselines to beat (spec §9.2)."""
from __future__ import annotations

import numpy as np


def grid_baseline_predict(
    history_grid: np.ndarray,
    history_label: np.ndarray,
    target_grid: np.ndarray,
    smoothing: float = 1.0,
) -> np.ndarray:
    """P(podium | grid=k) empirical from training set, Laplace-smoothed."""
    out = np.zeros_like(target_grid, dtype=float)
    for g in np.unique(target_grid):
        mask = history_grid == g
        if mask.sum() == 0:
            rate = history_label.mean()
        else:
            rate = (history_label[mask].sum() + smoothing) / (mask.sum() + 2 * smoothing)
        out[target_grid == g] = rate
    return out


def quali_top3_baseline_predict(quali_positions: np.ndarray) -> np.ndarray:
    return (quali_positions <= 3).astype(float)
