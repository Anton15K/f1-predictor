"""Time-based train/val/test splits.

Turbo-hybrid era only (spec §5.1). No shuffling. Non-overlapping year windows.
"""
from __future__ import annotations

import pandas as pd

TRAIN_YEARS: tuple[int, ...] = tuple(range(2014, 2024))  # 2014..2023
VAL_YEARS: tuple[int, ...] = (2024,)
TEST_YEARS: tuple[int, ...] = (2025,)


def split_by_year(df: pd.DataFrame, year_col: str = "year") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = df[df[year_col].isin(TRAIN_YEARS)].copy()
    val = df[df[year_col].isin(VAL_YEARS)].copy()
    test = df[df[year_col].isin(TEST_YEARS)].copy()
    return train, val, test
