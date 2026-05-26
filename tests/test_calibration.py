import numpy as np

from f1pred.models.calibration import IsotonicCalibrator


def test_fit_transform_roundtrip(tmp_path):
    # Generate miscalibrated probs
    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.2, size=500)
    raw = np.clip(y + rng.normal(0, 0.3, size=500), 0.01, 0.99)

    cal = IsotonicCalibrator().fit(raw, y)
    out = cal.transform(raw)
    assert out.shape == raw.shape
    assert (0 <= out).all() and (out <= 1).all()

    path = tmp_path / "cal.joblib"
    cal.save(path)
    reloaded = IsotonicCalibrator.load(path)
    np.testing.assert_allclose(reloaded.transform(raw), out, atol=1e-9)


def test_transform_is_monotonic():
    y = np.array([0, 0, 0, 1, 1, 1, 1])
    raw = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 0.95])
    cal = IsotonicCalibrator().fit(raw, y)
    out = cal.transform(raw)
    assert all(out[i] <= out[i + 1] for i in range(len(out) - 1))
