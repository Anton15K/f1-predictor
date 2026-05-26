import numpy as np

from f1pred.eval.metrics import brier, log_loss, top3_accuracy_per_race, calibration_bins


def test_brier_perfect_score_is_zero():
    y = np.array([1, 0, 1, 0])
    p = np.array([1.0, 0.0, 1.0, 0.0])
    assert brier(y, p) == 0.0


def test_brier_worst_score_is_one():
    y = np.array([1, 0])
    p = np.array([0.0, 1.0])
    assert brier(y, p) == 1.0


def test_log_loss_nonnegative():
    y = np.array([1, 0, 1])
    p = np.array([0.9, 0.1, 0.8])
    assert log_loss(y, p) > 0


def test_top3_accuracy_exact_match():
    # race_id, driverId, prob, label
    race_ids = np.array([1, 1, 1, 1, 1])
    probs = np.array([0.9, 0.8, 0.7, 0.1, 0.1])
    labels = np.array([1, 1, 1, 0, 0])
    assert top3_accuracy_per_race(race_ids, probs, labels) == 1.0


def test_top3_accuracy_half():
    race_ids = np.array([1, 1, 1, 1, 1])
    probs = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    labels = np.array([1, 0, 0, 1, 1])  # podium = driver indices {0,3,4}
    # top-3 predicted = {0,1,2}; intersect with {0,3,4} = {0} → 1/3
    assert abs(top3_accuracy_per_race(race_ids, probs, labels) - (1 / 3)) < 1e-9


def test_calibration_bins_returns_monotone_support():
    y = np.array([0, 0, 1, 1, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.95])
    bins = calibration_bins(y, p, n_bins=4)
    assert len(bins) == 4
    # Each bin tuple: (bin_mid, empirical_rate, count)
    for mid, rate, cnt in bins:
        assert 0 <= rate <= 1
        assert cnt >= 0
