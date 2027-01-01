#!/usr/bin/env python3
"""
Evaluate prediction columns of any CSV against a ground-truth column.

Examples:
    python scripts/evaluate_predictions.py results/real_predictions.csv \
        --truth se_autorefractor \
        --preds "SELECTED | fusion | MobileNetV3Small | F7 | seed 42 | lr=0.001 bs=16 head=128-64 mlp=64-32" \
        --groups patient_id

    python scripts/evaluate_predictions.py my_eval.csv --truth se --preds model_a model_b
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eeye.metrics import bootstrap_confidence_intervals, evaluate_predictions  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate prediction columns of a CSV.")
    ap.add_argument("csv", help="CSV file with a ground-truth column and one or more prediction columns")
    ap.add_argument("--truth", required=True, help="ground-truth column name (SE in diopters)")
    ap.add_argument("--preds", nargs="+", required=True, help="prediction column name(s)")
    ap.add_argument("--groups", default=None, help="optional patient/cluster ID column for bootstrap CIs")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=12345)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    if args.truth not in df.columns:
        sys.exit(f"truth column '{args.truth}' not found; columns: {list(df.columns)}")
    for c in args.preds:
        if c not in df.columns:
            sys.exit(f"prediction column '{c}' not found; columns: {list(df.columns)}")

    y = df[args.truth].values.astype(float)
    ids = df[args.groups].values if args.groups else None

    rows = []
    for name in args.preds:
        p = df[name].values.astype(float)
        m = evaluate_predictions(y, p)
        ci = bootstrap_confidence_intervals(y, p, patient_ids=ids, n_boot=args.n_boot, seed=args.seed)
        rows.append({
            "model": name,
            "n": len(y),
            "MAE (D)": round(m["MAE"], 4),
            "MAE 95% CI": f"[{ci['MAE_ci'][0]:.2f}, {ci['MAE_ci'][1]:.2f}]",
            "±0.50 D (%)": round(m["within_0.50D_pct"], 2),
            "±1.00 D (%)": round(m["within_1.00D_pct"], 2),
            "bias (D)": round(m["bias"], 3),
            "95% LoA (D)": f"[{m['LoA_low']:+.2f}, {m['LoA_high']:+.2f}]",
            "sens (%)": round(m["sens_pct"], 1),
            "spec (%)": round(m["spec_pct"], 1),
            "AUC": round(m["AUC"], 3),
        })

    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
