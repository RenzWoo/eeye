"""
Evaluation metrics for refractive error estimation (Spherical Equivalent, SE in Diopters).
Includes MAE, percentage within ±0.50D and ±1.00D, bias, 95% Limits of Agreement,
and clinical screening metrics (Sensitivity, Specificity, AUC) at |SE| > 0.50 D cutoff.
"""

import numpy as np
import pandas as pd

def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Compute standard refractive error metrics given true and predicted SE in diopters.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    
    errors = y_pred - y_true
    abs_errors = np.abs(errors)
    
    mae = float(np.mean(abs_errors))
    bias = float(np.mean(errors))
    sd = float(np.std(errors, ddof=1)) if len(errors) > 1 else 0.0
    
    acc_50 = float(np.mean(abs_errors <= 0.50) * 100.0)
    acc_100 = float(np.mean(abs_errors <= 1.00) * 100.0)
    
    loa_low = float(bias - 1.96 * sd)
    loa_high = float(bias + 1.96 * sd)
    
    # Clinical referral threshold: |SE| > 0.50 D (ametropic vs emmetropic)
    ref_true = np.abs(y_true) > 0.50
    ref_pred = np.abs(y_pred) > 0.50
    
    tp = int(np.sum(ref_pred & ref_true))
    fp = int(np.sum(ref_pred & ~ref_true))
    tn = int(np.sum(~ref_pred & ~ref_true))
    fn = int(np.sum(~ref_pred & ref_true))
    
    sens = float(tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
    spec = float(tn / (tn + fp) * 100.0) if (tn + fp) > 0 else 0.0
    
    # AUC for referral classification using predicted magnitude
    pos_scores = np.abs(y_pred)[ref_true]
    neg_scores = np.abs(y_pred)[~ref_true]
    if len(pos_scores) > 0 and len(neg_scores) > 0:
        auc = float(np.mean([(p > n) + 0.5 * (p == n) for p in pos_scores for n in neg_scores]))
    else:
        auc = 0.5
        
    return {
        "MAE": mae,
        "within_0.50D_pct": acc_50,
        "within_1.00D_pct": acc_100,
        "bias": bias,
        "std_dev": sd,
        "LoA_low": loa_low,
        "LoA_high": loa_high,
        "sens_pct": sens,
        "spec_pct": spec,
        "AUC": auc,
        "TP": tp, "FP": fp, "TN": tn, "FN": fn
    }

def bootstrap_confidence_intervals(y_true: np.ndarray, y_pred: np.ndarray, patient_ids: np.ndarray = None, n_boot: int = 2000, seed: int = 42) -> dict:
    """
    Compute 95% confidence intervals via cluster bootstrap over patient IDs or standard bootstrap.
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    n = len(y_true)
    
    if patient_ids is not None:
        pats = np.unique(patient_ids)
        by_pat = {p: np.where(patient_ids == p)[0] for p in pats}
        indices_list = [np.concatenate([by_pat[p] for p in rng.choice(pats, len(pats))]) for _ in range(n_boot)]
    else:
        indices_list = [rng.integers(0, n, n) for _ in range(n_boot)]
        
    maes = []
    acc50s = []
    acc100s = []
    
    for idx in indices_list:
        yt = y_true[idx]
        yp = y_pred[idx]
        err = np.abs(yp - yt)
        maes.append(np.mean(err))
        acc50s.append(np.mean(err <= 0.50) * 100.0)
        acc100s.append(np.mean(err <= 1.00) * 100.0)
        
    return {
        "MAE_ci": (float(np.percentile(maes, 2.5)), float(np.percentile(maes, 97.5))),
        "acc50_ci": (float(np.percentile(acc50s, 2.5)), float(np.percentile(acc50s, 97.5))),
        "acc100_ci": (float(np.percentile(acc100s, 2.5)), float(np.percentile(acc100s, 97.5))),
    }
