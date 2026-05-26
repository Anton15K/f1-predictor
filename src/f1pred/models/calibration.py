"""Isotonic calibration wrapper."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.isotonic import IsotonicRegression


class IsotonicCalibrator:
    def __init__(self) -> None:
        self._iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)

    def fit(self, probs: np.ndarray, labels: np.ndarray) -> "IsotonicCalibrator":
        self._iso.fit(probs, labels)
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        return self._iso.transform(probs)

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._iso, path)

    @classmethod
    def load(cls, path: Path | str) -> "IsotonicCalibrator":
        obj = cls()
        obj._iso = joblib.load(path)
        return obj
