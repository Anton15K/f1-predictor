import numpy as np

from f1pred.eval.baselines import grid_baseline_predict, quali_top3_baseline_predict


def test_grid_baseline_monotone_in_grid():
    # Fit on synthetic history: grid 1 → 3/3 podium, grid 5 → 0/3 podium
    history_grid = np.array([1, 1, 1, 5, 5, 5])
    history_label = np.array([1, 1, 1, 0, 0, 0])
    preds = grid_baseline_predict(history_grid, history_label, np.array([1, 2, 5]))
    assert preds[0] >= preds[2]
    assert 0 <= preds[1] <= 1


def test_quali_top3_baseline_returns_one_for_top3():
    quali_positions = np.array([1, 2, 3, 4, 5])
    preds = quali_top3_baseline_predict(quali_positions)
    assert preds.tolist() == [1.0, 1.0, 1.0, 0.0, 0.0]
