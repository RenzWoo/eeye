#!/usr/bin/env python3
"""
Recompute the headline E-EYE result tables from the shipped prediction files.

No training and no TensorFlow are needed - only NumPy and pandas.

What it prints:
  1. Simulated test-split table (n = 786)           -> results/ablation_sim.csv
  2. Real-eye table with 95% patient-bootstrap CIs  (n = 51 eyes / 28 patients)
  3. Paired bootstrap comparisons vs the fusion model
  4. Real-trained leave-one-patient-out models vs their no-skill baseline
  5. The published overall ranking (from results/ranking_all_models.csv)

The tables are also cross-checked against the published CSVs in results/.

Usage:
    python scripts/reproduce_results.py
    python scripts/reproduce_results.py --n-boot 2000 --seed 12345
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # keep the +/- symbols readable on Windows consoles
    except Exception:
        pass

from eeye.metrics import evaluate_predictions  # noqa: E402
from eeye.qc import apply_slope_baseline, calibrate_slope  # noqa: E402

RESULTS = ROOT / "results"

# Shipped prediction files (see docs/results_guide.md for the naming scheme).
SIM_PRED_FILES = {
    "MLP only (F5)":                     "mlp__MLP__F5__s42__e777bd_test_pred.npy",
    "MLP only (F7)":                      "mlp__MLP__F7__s42__0c6423_test_pred.npy",
    "CNN only":                           "cnn__MobileNetV3Small__noF__s42__a5c213_test_pred.npy",
    "CNN + MLP fusion (F7)":              "fusion__MobileNetV3Small__F7__s42__c88e89_test_pred.npy",
    "CNN + MLP fusion (F5)":              "fusion__MobileNetV3Small__F5__s42__1d7595_test_pred.npy",
    "CNN + MLP fusion (EfficientNetB0)":  "fusion__EfficientNetB0__F7__s42__c88e89_test_pred.npy",
    "CNN + MLP fusion (SimpleCNN)":       "fusion__SimpleCNN__F7__s42__c88e89_test_pred.npy",
}

REAL_PRED_COLS = {
    "MLP only (F7)":            "mlp | MLP | F7 | seed 42 | lr=0.001 bs=16 head=128-64 mlp=64-32",
    "CNN only":                 "cnn | MobileNetV3Small | - | seed 42 | lr=0.001 bs=16 head=128-64 mlp=64-32",
    "CNN + MLP fusion (F7)":    "SELECTED | fusion | MobileNetV3Small | F7 | seed 42 | lr=0.001 bs=16 head=128-64 mlp=64-32",
}

LOPO_FILES = {
    "Real | line on slope":            "Real_line_on_slope_oof_pred.npy",
    "Real | ridge on 6 features":      "Real_ridge_on_6_features_oof_pred.npy",
    "Real | fine-tuned CNN + MLP (F7)": "Real_fine_tuned_CNN_MLP_F7_oof_pred.npy",
    "Real | fine-tuned CNN only":       "Real_fine_tuned_CNN_only_oof_pred.npy",
    "Real | fine-tuned MLP only (F7)":  "Real_fine_tuned_MLP_only_F7_oof_pred.npy",
}


def patient_bootstrap_indices(patient_ids: np.ndarray, n_boot: int, seed: int) -> list[np.ndarray]:
    """Cluster bootstrap: resample patients (with replacement), keep all their eyes."""
    rng = np.random.default_rng(seed)
    pats = np.unique(patient_ids)
    by_pat = {p: np.where(patient_ids == p)[0] for p in pats}
    return [np.concatenate([by_pat[p] for p in rng.choice(pats, len(pats))]) for _ in range(n_boot)]


def row_from_metrics(name: str, m: dict) -> dict:
    return {
        "model": name,
        "MAE (D)": round(m["MAE"], 4),
        "±0.50 D (%)": round(m["within_0.50D_pct"], 2),
        "±1.00 D (%)": round(m["within_1.00D_pct"], 2),
        "bias (D)": round(m["bias"], 3),
        "95% LoA (D)": f"[{m['LoA_low']:+.2f}, {m['LoA_high']:+.2f}]",
        "refer sens (%)": round(m["sens_pct"], 1),
        "refer spec (%)": round(m["spec_pct"], 1),
        "AUC": round(m["AUC"], 3),
    }


def print_df(title: str, df: pd.DataFrame) -> None:
    print(f"\n=== {title} ===")
    print(df.to_string(index=False))


def sim_table() -> pd.DataFrame:
    splits = pd.read_csv(RESULTS / "sim_split.csv")
    train = splits[splits.split == "train"]
    test = splits[splits.split == "test"].reset_index(drop=True)

    b, a = calibrate_slope(train.gradient_slope_mean.values, train.se_diopters.values)
    y = test.se_diopters.values.astype(float)
    train_mean = float(train.se_diopters.mean())

    preds = {
        "Baseline | mean of train SE": np.full(len(y), train_mean),
        "Baseline | line on slope": apply_slope_baseline(test.gradient_slope_mean.values, a, b),
    }
    preds.update({k: np.load(RESULTS / "cache" / "full" / f).ravel() for k, f in SIM_PRED_FILES.items()})

    print(f"Simulated test split: n = {len(y)}   (train mean SE = {train_mean:+.3f} D, "
          f"calibration: SE = {a:.3f} + {b:.3f} x slope)")

    rows = [row_from_metrics(n, evaluate_predictions(y, p)) for n, p in preds.items()]
    return pd.DataFrame(rows)


def real_tables(n_boot: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    splits = pd.read_csv(RESULTS / "sim_split.csv")
    train = splits[splits.split == "train"]
    b, a = calibrate_slope(train.gradient_slope_mean.values, train.se_diopters.values)
    train_mean = float(train.se_diopters.mean())

    real = pd.read_csv(RESULTS / "real_predictions.csv")
    y = real.se_autorefractor.values.astype(float)
    groups = real.patient_id.values
    boots = patient_bootstrap_indices(groups, n_boot, seed)

    preds = {
        "Baseline | mean of train SE": np.full(len(y), train_mean),
        "Baseline | line on slope": apply_slope_baseline(real.gradient_slope_mean.values, a, b),
    }
    preds.update({k: real[c].values for k, c in REAL_PRED_COLS.items()})

    rows, ci_rows = [], []
    for name, p in preds.items():
        m = evaluate_predictions(y, p)
        rows.append(row_from_metrics(name, m))
        err = np.abs(p - y)
        mae_ci = np.percentile([err[idx].mean() for idx in boots], [2.5, 97.5])
        a50_ci = np.percentile([100 * (err[idx] <= 0.50).mean() for idx in boots], [2.5, 97.5])
        a100_ci = np.percentile([100 * (err[idx] <= 1.00).mean() for idx in boots], [2.5, 97.5])
        ci_rows.append({
            "model": name,
            "MAE (D)": round(m["MAE"], 3),
            "MAE 95% CI": f"[{mae_ci[0]:.2f}, {mae_ci[1]:.2f}]",
            "±0.50 D (%)": round(m["within_0.50D_pct"], 1),
            "±0.50 CI": f"[{a50_ci[0]:.0f}, {a50_ci[1]:.0f}]",
            "±1.00 D (%)": round(m["within_1.00D_pct"], 1),
            "±1.00 CI": f"[{a100_ci[0]:.0f}, {a100_ci[1]:.0f}]",
        })

    # Paired comparisons: fusion minus each other model (negative = fusion better).
    fusion = preds["CNN + MLP fusion (F7)"]
    pair_rows = []
    for name, p in preds.items():
        if name == "CNN + MLP fusion (F7)":
            continue
        d0 = np.abs(fusion - y).mean() - np.abs(p - y).mean()
        d = [np.abs(fusion[idx] - y[idx]).mean() - np.abs(p[idx] - y[idx]).mean() for idx in boots]
        lo, hi = np.percentile(d, [2.5, 97.5])
        verdict = "not distinguishable" if (lo <= 0 <= hi) else ("fusion better" if d0 < 0 else "fusion worse")
        pair_rows.append({"comparison": f"fusion - {name}", "dMAE (D)": round(d0, 3),
                          "95% CI": f"[{lo:+.3f}, {hi:+.3f}]", "verdict": verdict})

    return pd.DataFrame(rows), pd.DataFrame(ci_rows), pd.DataFrame(pair_rows)


def lopo_table(n_boot: int, seed: int) -> pd.DataFrame:
    real = pd.read_csv(RESULTS / "real_predictions.csv")
    y = real.se_autorefractor.values.astype(float)
    groups = real.patient_id.values
    boots = patient_bootstrap_indices(groups, n_boot, seed)

    # No-skill baseline: for each eye, the mean SE of all OTHER patients' eyes.
    no_skill = np.array([y[groups != g].mean() for g in groups])
    rows = [{
        "model": "No-skill | mean of other patients' SE",
        "MAE (D)": round(float(np.abs(no_skill - y).mean()), 3),
        "±0.50 D (%)": round(float(100 * (np.abs(no_skill - y) <= 0.50).mean()), 1),
        "dMAE vs no-skill (D)": "-",
        "95% CI": "-",
        "verdict": "-",
    }]
    for name, f in LOPO_FILES.items():
        p = np.load(RESULTS / "cache" / "real" / f).ravel()
        m = evaluate_predictions(y, p)
        d0 = np.abs(p - y).mean() - np.abs(no_skill - y).mean()
        d = [np.abs(p[idx] - y[idx]).mean() - np.abs(no_skill[idx] - y[idx]).mean() for idx in boots]
        lo, hi = np.percentile(d, [2.5, 97.5])
        rows.append({
            "model": name,
            "MAE (D)": round(m["MAE"], 3),
            "±0.50 D (%)": round(m["within_0.50D_pct"], 1),
            "dMAE vs no-skill (D)": round(d0, 3),
            "95% CI": f"[{lo:+.3f}, {hi:+.3f}]",
            "verdict": "not distinguishable" if (lo <= 0 <= hi) else ("better" if d0 < 0 else "worse"),
        })
    return pd.DataFrame(rows)


def cross_check(sim: pd.DataFrame, real_ci: pd.DataFrame) -> None:
    print("\n=== Cross-check vs published CSVs ===")
    pub_sim = pd.read_csv(RESULTS / "ablation_sim.csv")
    merged = pub_sim.set_index("model")["MAE (D)"].to_dict()
    ok = True
    tol = 5e-3  # published real-eye table rounds MAE to 2 decimals
    for _, r in sim.iterrows():
        ref = merged.get(r["model"])
        if ref is not None and abs(r["MAE (D)"] - float(ref)) > 1e-3:
            print(f"  MISMATCH sim MAE {r['model']}: {r['MAE (D)']} vs published {ref}")
            ok = False
    pub_real = pd.read_csv(RESULTS / "ablation_real.csv")
    merged_r = pub_real.set_index("model")["MAE (D)"].to_dict()
    for _, r in real_ci.iterrows():
        ref = merged_r.get(r["model"])
        if ref is not None:
            # published real-eye MAEs carry their CI, e.g. "0.99 [0.73, 1.29]" -> take the point estimate
            ref_val = float(str(ref).split("[")[0].strip())
            if abs(r["MAE (D)"] - ref_val) > tol:
                print(f"  MISMATCH real MAE {r['model']}: {r['MAE (D)']} vs published {ref}")
                ok = False
    print("  all shipped MAEs match the published tables" if ok else "  CHECK FAILED")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--n-boot", type=int, default=2000, help="bootstrap replicates (default 2000)")
    ap.add_argument("--seed", type=int, default=12345, help="bootstrap RNG seed (default 12345)")
    args = ap.parse_args()

    print(f"E-EYE reproduce_results.py  (n_boot={args.n_boot}, seed={args.seed})")
    sim = sim_table()
    print_df("Simulated test split (n=786)", sim)

    real, real_ci, pairs = real_tables(args.n_boot, args.seed)
    rp = pd.read_csv(RESULTS / "real_predictions.csv")
    print_df(f"Real eyes: n={len(rp)} eyes / {rp.patient_id.nunique()} patients; "
             f"CIs from {args.n_boot} patient-level bootstrap replicates", real_ci)
    print_df("Paired bootstrap: fusion minus other models (all 'not distinguishable' = CI contains 0)", pairs)

    lopo = lopo_table(args.n_boot, args.seed)
    print_df("Real-trained models, leave-one-patient-out (n=51 eyes / 28 patients)", lopo)

    rank = pd.read_csv(RESULTS / "ranking_all_models.csv")
    rank = rank.rename(columns={rank.columns[0]: "model"})
    print_df("Published ranking (descriptive only - ranks reflect noise at n=51)",
             rank[["model", "MAE (D)", "±0.50 D (%)", "AUC", "mean rank"]])

    cross_check(sim, real_ci)
    print("\nDone. Reminder: no model is statistically distinguishable from its baseline - see README 'Limitations'.")


if __name__ == "__main__":
    main()
