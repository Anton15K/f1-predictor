"""Train both models end-to-end.

Command: python -m f1pred.models.train
Output:
    artifacts/models/prerace.lgb
    artifacts/models/prerace_calibrator.joblib
    artifacts/models/inrace.lgb
    artifacts/models/inrace_calibrator.joblib
    artifacts/models/feature_cols.json
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import lightgbm as lgb
import numpy as np

from f1pred.data.db import DEFAULT_DB_PATH, get_conn
from f1pred.eval.splits import TEST_YEARS, TRAIN_YEARS, VAL_YEARS, split_by_year
from f1pred.features.in_race import IN_RACE_FEATURES, build_inrace_training
from f1pred.features.pre_race import PRE_RACE_FEATURES, build_prerace_training
from f1pred.models.calibration import IsotonicCalibrator

log = logging.getLogger(__name__)

MODELS_DIR = Path("artifacts/models")


LGB_PARAMS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.9,
    "bagging_freq": 5,
    "min_data_in_leaf": 20,
    "verbose": -1,
}


def _train_one(
    df,
    feature_cols: list[str],
    model_path: Path,
    calibrator_path: Path,
) -> None:
    train_df, val_df, _ = split_by_year(df)
    if train_df.empty or val_df.empty:
        raise RuntimeError("empty train or val partition; check year coverage in DB")

    X_tr = train_df[feature_cols].to_numpy()
    y_tr = train_df["label"].to_numpy()
    X_va = val_df[feature_cols].to_numpy()
    y_va = val_df["label"].to_numpy()

    dtr = lgb.Dataset(X_tr, label=y_tr, feature_name=feature_cols)
    dva = lgb.Dataset(X_va, label=y_va, feature_name=feature_cols, reference=dtr)
    
    # Run LightGBM training with early stopping
    booster = lgb.train(
        LGB_PARAMS,
        dtr,
        num_boost_round=1000,
        valid_sets=[dtr, dva],
        valid_names=["train", "val"],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)],
    )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(model_path))
    log.info("saved %s", model_path)

    raw_val = booster.predict(X_va, num_iteration=booster.best_iteration)
    calibrator = IsotonicCalibrator().fit(raw_val, y_va)
    calibrator.save(calibrator_path)
    log.info("saved %s", calibrator_path)


def train(db_path: Path = DEFAULT_DB_PATH) -> None:
    log.info("training pre-race model")
    with get_conn(db_path) as con:
        pre_df = build_prerace_training(
            con, year_start=min(TRAIN_YEARS), year_end=max(TEST_YEARS)
        )
    _train_one(
        pre_df,
        feature_cols=PRE_RACE_FEATURES,
        model_path=MODELS_DIR / "prerace.lgb",
        calibrator_path=MODELS_DIR / "prerace_calibrator.joblib",
    )

    log.info("training in-race model (this takes longer — building snapshots)")
    with get_conn(db_path) as con:
        in_df = build_inrace_training(
            con, year_start=min(TRAIN_YEARS), year_end=max(TEST_YEARS), step=5
        )
    _train_one(
        in_df,
        feature_cols=IN_RACE_FEATURES,
        model_path=MODELS_DIR / "inrace.lgb",
        calibrator_path=MODELS_DIR / "inrace_calibrator.joblib",
    )

    (MODELS_DIR / "feature_cols.json").write_text(
        json.dumps({"prerace": PRE_RACE_FEATURES, "inrace": IN_RACE_FEATURES}, indent=2)
    )
    log.info("done; artifacts in %s", MODELS_DIR)


def _cli() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    train(Path(args.db))


if __name__ == "__main__":
    _cli()
