"""
Quality Control (QC) and slope regression calibration for eccentric photorefraction.
"""

import numpy as np
import pandas as pd

def calibrate_slope(train_slope: np.ndarray, train_se: np.ndarray) -> tuple:
    """
    Fit linear regression from gradient slope mean to spherical equivalent (SE).
    Returns (slope_coeff, intercept_coeff).
    """
    b, a = np.polyfit(train_slope, train_se, 1)
    return float(b), float(a)

def apply_slope_baseline(slope: np.ndarray, a: float, b: float) -> np.ndarray:
    """
    Apply linear calibration formula: SE = a + b * slope.
    """
    return a + b * np.asarray(slope, dtype=float)
