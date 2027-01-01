"""Unit tests for eeye.qc (slope calibration baseline)."""

import numpy as np
import pytest

from eeye.qc import apply_slope_baseline, calibrate_slope


def test_recovers_exact_linear_map():
    slope = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    se = 3.0 + 2.0 * slope
    b, a = calibrate_slope(slope, se)
    assert abs(b - 2.0) < 1e-9
    assert abs(a - 3.0) < 1e-9


def test_apply_is_inverse_of_fit():
    rng = np.random.default_rng(3)
    slope = rng.uniform(0, 80, 250)
    se = -1.69 + 0.025 * slope + rng.normal(0, 0.05, 250)
    b, a = calibrate_slope(slope, se)
    pred = apply_slope_baseline(slope, a, b)
    assert np.corrcoef(pred, se)[0, 1] > 0.99  # bounded by the injected noise


def test_negative_slope_coefficient_sign():
    # in the real fit the slope coefficient is positive but SE is negative on average;
    # here just check signs propagate correctly
    slope = np.array([1.0, 2.0, 3.0, 4.0])
    se = 5.0 - 1.5 * slope
    b, a = calibrate_slope(slope, se)
    assert b < 0
    assert a > 0
    out = apply_slope_baseline(np.array([2.0]), a, b)
    assert out[0] == pytest.approx(5.0 - 1.5 * 2.0)


def test_works_with_list_input():
    b, a = calibrate_slope([1.0, 2.0, 3.0], [2.0, 3.0, 4.0])
    assert abs(b - 1.0) < 1e-9
    assert abs(a - 1.0) < 1e-9


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
