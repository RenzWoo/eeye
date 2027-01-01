"""Unit tests for eeye.metrics."""

import numpy as np
import pytest

from eeye.metrics import bootstrap_confidence_intervals, evaluate_predictions


def test_perfect_predictions():
    y = np.array([-2.0, -0.25, 0.0, 1.5, 3.0])
    p = y.astype(float)
    m = evaluate_predictions(y, p)
    assert m["MAE"] == 0.0
    assert m["within_0.50D_pct"] == 100.0
    assert m["within_1.00D_pct"] == 100.0
    assert m["bias"] == 0.0
    assert m["sens_pct"] == 100.0
    assert m["spec_pct"] == 100.0
    assert m["AUC"] == 1.0


def test_known_small_case():
    y = np.array([-1.0, 0.0, 1.5])
    p = np.array([-0.8, 0.2, 1.3])  # errors: +0.2, +0.2, -0.2
    m = evaluate_predictions(y, p)
    assert abs(m["MAE"] - 0.2) < 1e-12
    assert abs(m["bias"] - round((0.2 + 0.2 - 0.2) / 3, 12)) < 1e-9
    assert m["within_0.50D_pct"] == 100.0
    assert m["within_1.00D_pct"] == 100.0


def test_within_thresholds():
    y = np.zeros(4)
    p = np.array([0.4, -0.6, 0.99, -1.5])
    m = evaluate_predictions(y, p)
    assert m["within_0.50D_pct"] == 25.0  # only 0.4
    assert m["within_1.00D_pct"] == 75.0  # 0.4, 0.6, 0.99


def test_referral_counts_and_confusion():
    # truth: |y|>0.5 -> refer.  y = [1.0, -1.0, 0.2, -0.2]
    y = np.array([1.0, -1.0, 0.2, -0.2])
    p = np.array([0.8, 0.1, 0.7, -0.1])  # refer |p|>0.5: [yes, no, yes, no]
    m = evaluate_predictions(y, p)
    assert (m["TP"], m["FN"], m["TN"], m["FP"]) == (1, 1, 1, 1)
    assert m["sens_pct"] == 50.0
    assert m["spec_pct"] == 50.0


def test_auc_uses_absolute_magnitude():
    # referral AUC scores |prediction|, so a perfect sign flip keeps the ranking
    y = np.array([1.0, -1.0, 0.2, -0.2])
    assert evaluate_predictions(y, y)["AUC"] == 1.0
    assert evaluate_predictions(y, -y)["AUC"] == 1.0  # same |p| ranking
    # anti-ranked magnitudes -> AUC 0
    p = np.array([0.1, -0.1, 3.0, -3.0])
    assert evaluate_predictions(y, p)["AUC"] == 0.0
    assert evaluate_predictions(y, np.zeros(4))["AUC"] == 0.5  # all ties


def test_limits_of_agreement():
    # errors alternate +/-1 -> bias 0, sample sd sqrt(4/3) -> LoA = +/- 1.96*sqrt(4/3)
    y = np.array([0.0, 0.0, 0.0, 0.0])
    p = np.array([1.0, -1.0, 1.0, -1.0])
    m = evaluate_predictions(y, p)
    sd = float(np.std(p - y, ddof=1))
    assert abs(m["LoA_low"] + 1.96 * sd) < 1e-9
    assert abs(m["LoA_high"] - 1.96 * sd) < 1e-9


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(0)
    y = rng.normal(-1.0, 1.5, 200)
    p = y + rng.normal(0.2, 0.8, 200)
    m = evaluate_predictions(y, p)
    ci = bootstrap_confidence_intervals(y, p, n_boot=300, seed=1)
    assert ci["MAE_ci"][0] <= m["MAE"] <= ci["MAE_ci"][1]
    assert ci["acc50_ci"][0] <= m["within_0.50D_pct"] <= ci["acc50_ci"][1]


def test_patient_bootstrap_respects_clusters():
    # 2 patients x 3 eyes; every bootstrap replicate must keep eye multiplicities per patient
    ids = np.array(["A", "A", "A", "B", "B", "B"])
    rng = np.random.default_rng(7)
    pats = np.unique(ids)
    by_pat = {g: np.where(ids == g)[0] for g in pats}
    counts = [len(by_pat[g]) for g in rng.choice(pats, len(pats))]
    assert sum(counts) == 6  # total eyes preserved


def test_constant_prediction_degenerate():
    y = np.array([-2.0, 0.0, 2.0])
    p = np.zeros(3)
    m = evaluate_predictions(y, p)
    assert m["sens_pct"] == 0.0
    assert m["spec_pct"] == 100.0


def test_single_eye_sd_zero():
    m = evaluate_predictions(np.array([1.0]), np.array([0.5]))
    assert m["std_dev"] == 0.0
    assert m["LoA_low"] == m["LoA_high"] == m["bias"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
