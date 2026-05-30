"""Inference API.

Exposes predict_podium_prerace and predict_podium_inrace.
Probabilities are renormalized using iterative proportional fitting (raking) to sum to 3.0.
Retired/DNF'd drivers are forced to 0.0%.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np

from f1pred.features.in_race import build_inrace_snapshot, build_inrace_features_from_state
from f1pred.features.pre_race import build_prerace_for_race
from f1pred.models.calibration import IsotonicCalibrator


@dataclass(frozen=True)
class ModelBundle:
    prerace_booster: lgb.Booster
    prerace_calibrator: IsotonicCalibrator
    prerace_feature_cols: list[str]
    inrace_booster: lgb.Booster
    inrace_calibrator: IsotonicCalibrator
    inrace_feature_cols: list[str]

    @classmethod
    def load(cls, models_dir: Path | str) -> "ModelBundle":
        models_dir = Path(models_dir)
        cols = json.loads((models_dir / "feature_cols.json").read_text())
        return cls(
            prerace_booster=lgb.Booster(model_file=str(models_dir / "prerace.lgb")),
            prerace_calibrator=IsotonicCalibrator.load(models_dir / "prerace_calibrator.joblib"),
            prerace_feature_cols=cols["prerace"],
            inrace_booster=lgb.Booster(model_file=str(models_dir / "inrace.lgb")),
            inrace_calibrator=IsotonicCalibrator.load(models_dir / "inrace_calibrator.joblib"),
            inrace_feature_cols=cols["inrace"],
        )


def renormalize_to_podium(probs: dict[int, float], max_iters: int = 15, tol: float = 1e-5) -> dict[int, float]:
    """Iterative proportional fitting (raking) to normalize probabilities to sum to 3.0.

    Ensures values are bounded in [0.0, 1.0].
    """
    if not probs:
        return probs

    active_ids = [k for k, v in probs.items() if v > 0.0]
    if len(active_ids) <= 3:
        return {k: (1.0 if k in active_ids else 0.0) for k in probs}

    ids = list(probs.keys())
    p = np.array([probs[i] for i in ids], dtype=float)
    n = len(p)

    if p.sum() == 0:
        p = np.full(n, 3.0 / n)

    for _ in range(max_iters):
        clipped_high = p >= 1.0
        clipped_low = p <= 0.0
        unclipped = ~(clipped_high | clipped_low)
        
        sum_clipped = p[clipped_high].sum() + p[clipped_low].sum()
        sum_unclipped = p[unclipped].sum()
        
        target_unclipped = 3.0 - sum_clipped
        
        if abs(p.sum() - 3.0) < tol:
            break
            
        if sum_unclipped > 0 and target_unclipped > 0:
            p[unclipped] = p[unclipped] * (target_unclipped / sum_unclipped)
        elif target_unclipped <= 0:
            p[clipped_high] = p[clipped_high] * (3.0 / sum_clipped)
            
        p = np.clip(p, 0.0, 1.0)

    return {ids[i]: float(p[i]) for i in range(n)}


def predict_podium_prerace(
    bundle: ModelBundle, con: duckdb.DuckDBPyConnection, race_id: int
) -> dict[int, float]:
    df = build_prerace_for_race(con, race_id)
    if df.empty:
        return {}
    X = df[bundle.prerace_feature_cols].to_numpy()
    raw = bundle.prerace_booster.predict(X)
    cal = bundle.prerace_calibrator.transform(raw)
    probs = {int(row["driverId"]): float(p) for row, p in zip(df.to_dict("records"), cal, strict=True)}
    return renormalize_to_podium(probs)


def predict_podium_inrace(
    bundle: ModelBundle, con: duckdb.DuckDBPyConnection, race_id: int, lap: int
) -> dict[int, float]:
    # 1. Fetch the full pre-race roster to identify all starting drivers
    pre_df = build_prerace_for_race(con, race_id)
    if pre_df.empty:
        return {}

    all_drivers = set(pre_df["driverId"].astype(int).tolist())

    # 2. Fetch the active snapshot
    df = build_inrace_snapshot(con, race_id, lap)
    
    probs = {}
    if not df.empty:
        X = df[bundle.inrace_feature_cols].to_numpy()
        raw = bundle.inrace_booster.predict(X)
        cal = bundle.inrace_calibrator.transform(raw)
        probs = {int(row["driverId"]): float(p) for row, p in zip(df.to_dict("records"), cal, strict=True)}

    # 3. Override DNF/retired drivers to 0.0%
    retired_rows = con.execute(
        """
        SELECT driverId FROM results
        WHERE raceId = ?
          AND statusId NOT IN (SELECT statusId FROM status WHERE status = 'Finished' OR status LIKE '+%')
          AND driverId IN (
              SELECT driverId FROM lap_times
              WHERE raceId = ?
              GROUP BY driverId
              HAVING MAX(lap) <= ?
          )
        """,
        [race_id, race_id, lap],
    ).fetchall()
    retired_ids = {int(row[0]) for row in retired_rows}

    for driver_id in all_drivers:
        if driver_id not in probs or driver_id in retired_ids:
            probs[driver_id] = 0.0

    return renormalize_to_podium(probs)
