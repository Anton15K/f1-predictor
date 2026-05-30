"""Plot helpers. Each function takes a DuckDB connection and returns a matplotlib Figure.

Save with `fig.savefig(path)` from the notebook or CLI.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from f1pred.eval.splits import TEST_YEARS, TRAIN_YEARS


def grid_vs_finish_heatmap(con, year_start: int = None, year_end: int = None):
    year_start = year_start or min(TRAIN_YEARS)
    year_end = year_end or max(TEST_YEARS)
    df = con.execute(
        """
        SELECT res.grid, res.positionOrder
        FROM results res
        JOIN races r USING (raceId)
        WHERE r.year BETWEEN ? AND ?
          AND res.grid > 0 AND res.positionOrder IS NOT NULL
        """,
        [year_start, year_end],
    ).df()
    pivot = (
        df.groupby(["grid", "positionOrder"]).size().unstack(fill_value=0).iloc[:20, :20]
    )
    fig, ax = plt.subplots(figsize=(8, 8))
    sns.heatmap(pivot, cmap="Blues", ax=ax)
    ax.set_title(f"Grid vs finish ({year_start}-{year_end})")
    ax.set_xlabel("Finish position")
    ax.set_ylabel("Grid position")
    return fig


def podium_rate_by_grid(con, year_start: int = None, year_end: int = None):
    year_start = year_start or min(TRAIN_YEARS)
    year_end = year_end or max(TEST_YEARS)
    df = con.execute(
        """
        SELECT res.grid,
               AVG(CASE WHEN res.positionOrder <= 3 THEN 1.0 ELSE 0.0 END) AS podium_rate,
               COUNT(*) AS n
        FROM results res
        JOIN races r USING (raceId)
        WHERE r.year BETWEEN ? AND ? AND res.grid BETWEEN 1 AND 20
        GROUP BY res.grid
        ORDER BY res.grid
        """,
        [year_start, year_end],
    ).df()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(df["grid"], df["podium_rate"])
    ax.set_xlabel("Grid position")
    ax.set_ylabel("P(podium)")
    ax.set_title(f"Empirical podium rate by grid ({year_start}-{year_end})")
    return fig


def dnf_rate_by_year(con):
    df = con.execute(
        """
        SELECT r.year, 
               AVG(CASE WHEN res.statusId NOT IN (
                   SELECT statusId FROM status WHERE status = 'Finished' OR status LIKE '+%'
               ) THEN 1.0 ELSE 0.0 END) AS dnf_rate
        FROM results res JOIN races r USING (raceId)
        WHERE r.year >= 2014
        GROUP BY r.year ORDER BY r.year
        """
    ).df()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df["year"], df["dnf_rate"], marker="o")
    ax.set_xlabel("Year")
    ax.set_ylabel("DNF rate")
    ax.set_title("DNF rate per season")
    return fig


def pit_stop_duration_dist(con, year: int = 2022):
    df = con.execute(
        """
        SELECT p.milliseconds
        FROM pit_stops p JOIN races r USING (raceId)
        WHERE r.year = ? AND p.milliseconds BETWEEN 15000 AND 60000
        """,
        [year],
    ).df()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(df["milliseconds"] / 1000.0, bins=40)
    ax.set_xlabel("Pit stop duration (s)")
    ax.set_ylabel("Count")
    ax.set_title(f"Pit-stop duration distribution, {year}")
    return fig
