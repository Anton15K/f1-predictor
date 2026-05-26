"""Emit artifacts/reports/eval.md + figures.

Command: python -m f1pred.eval.report
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from f1pred.data.db import DEFAULT_DB_PATH, get_conn
from f1pred.eval.baselines import grid_baseline_predict, quali_top3_baseline_predict
from f1pred.eval.metrics import brier, calibration_bins, log_loss, top3_accuracy_per_race
from f1pred.eval.splits import TEST_YEARS, TRAIN_YEARS, split_by_year
from f1pred.features.in_race import IN_RACE_FEATURES, build_inrace_training
from f1pred.features.pre_race import PRE_RACE_FEATURES, build_prerace_training
from f1pred.models.predict import ModelBundle

log = logging.getLogger(__name__)
REPORTS = Path("artifacts/reports")
FIGURES = Path("artifacts/figures")


def _plot_calibration(y: np.ndarray, p: np.ndarray, title: str, out_path: Path) -> None:
    bins = calibration_bins(y, p, n_bins=10)
    xs = [b[0] for b in bins]
    ys = [b[1] for b in bins]
    counts = [b[2] for b in bins]
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfectly calibrated")
    ax.plot(xs, ys, marker="o", label="Model")
    for x, y_, c in zip(xs, ys, counts, strict=True):
        ax.annotate(str(c), (x, y_), fontsize=8)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Empirical podium rate")
    ax.set_title(title)
    ax.legend()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def main(db_path: Path = DEFAULT_DB_PATH, models_dir: Path = Path("artifacts/models")) -> None:
    bundle = ModelBundle.load(models_dir)
    lines: list[str] = [
        "# F1 Podium Predictor — Evaluation",
        "",
        f"Test years: {list(TEST_YEARS)}",
        "",
    ]

    with get_conn(db_path) as con:
        pre_all = build_prerace_training(con, year_start=min(TRAIN_YEARS), year_end=max(TEST_YEARS))
        in_all = build_inrace_training(con, year_start=min(TRAIN_YEARS), year_end=max(TEST_YEARS))

    _, _, pre_test = split_by_year(pre_all)
    _, _, in_test = split_by_year(in_all)

    # Pre-race evaluation
    X = pre_test[PRE_RACE_FEATURES].to_numpy()
    raw = bundle.prerace_booster.predict(X)
    p = bundle.prerace_calibrator.transform(raw)
    y = pre_test["label"].to_numpy()

    lines += [
        "## Pre-race model",
        "",
        f"- Brier: **{brier(y, p):.4f}**",
        f"- Log loss: **{log_loss(y, p):.4f}**",
        f"- Top-3 accuracy: **{top3_accuracy_per_race(pre_test['raceId'].to_numpy(), p, y):.3f}**",
        "",
        "### Baselines",
        "",
    ]

    # Baselines
    pre_train, _, _ = split_by_year(pre_all)
    grid_p = grid_baseline_predict(
        pre_train["grid"].to_numpy(),
        pre_train["label"].to_numpy(),
        pre_test["grid"].to_numpy(),
    )
    lines += [
        f"- Grid-position baseline Brier: **{brier(y, grid_p):.4f}**",
    ]

    with get_conn(db_path) as con:
        quali_rows = con.execute(
            """
            SELECT raceId, driverId, position FROM qualifying
            WHERE raceId IN (SELECT raceId FROM races WHERE year IN ({}))
            """.format(", ".join(str(y) for y in TEST_YEARS))
        ).df()
    merged = pre_test.merge(quali_rows, on=["raceId", "driverId"], how="left")
    qp = quali_top3_baseline_predict(merged["position"].fillna(20).to_numpy())
    lines += [
        f"- Quali-top-3 baseline Brier: **{brier(y, qp):.4f}**",
        "",
    ]

    _plot_calibration(y, p, "Pre-race calibration (test)", FIGURES / "prerace_calibration.png")
    lines += ["![pre-race calibration](../figures/prerace_calibration.png)", ""]

    # In-race evaluation by lap bucket
    lines += ["## In-race model", "", "Brier by race-progress percentile:", "", "| Progress | Brier |", "|---|---|"]
    X = in_test[IN_RACE_FEATURES].to_numpy()
    raw = bundle.inrace_booster.predict(X)
    p_in = bundle.inrace_calibrator.transform(raw)
    y_in = in_test["label"].to_numpy()
    progress = in_test["laps_completed_frac"].to_numpy()

    for lo, hi, label in [(0.0, 0.25, "0-25%"), (0.25, 0.5, "25-50%"), (0.5, 0.75, "50-75%"), (0.75, 0.90, "75-90%"), (0.90, 1.01, "90-100%")]:
        mask = (progress >= lo) & (progress < hi)
        if mask.sum() < 10:
            continue
        lines += [f"| {label} | {brier(y_in[mask], p_in[mask]):.4f} |"]
    lines += [""]
    _plot_calibration(y_in, p_in, "In-race calibration (test, all laps)", FIGURES / "inrace_calibration.png")
    lines += ["![in-race calibration](../figures/inrace_calibration.png)", ""]

    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "eval.md").write_text("\n".join(lines))
    log.info("wrote %s", REPORTS / "eval.md")


def _cli() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(DEFAULT_DB_PATH))
    ap.add_argument("--models", default="artifacts/models")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main(Path(args.db), Path(args.models))


if __name__ == "__main__":
    _cli()
