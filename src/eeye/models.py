"""
Model architecture descriptions and configuration for E-EYE (CNN + MLP Late Fusion).
"""

import json

MODEL_CONFIG = {
    "name": "fusion__MobileNetV3Small__F7__s42__c88e89",
    "cnn_backbone": "MobileNetV3Small",
    "mlp_features": 7,
    "input_shape_frames": (10, 96, 96, 3),
    "hyperparameters": {
        "learning_rate": 1e-3,
        "fine_tune_lr": 1e-4,
        "batch_size": 16,
        "epochs": 30,
        "patience": 6,
        "dropout": 0.2,
        "dense_head": [128, 64],
        "mlp_hidden": [64, 32],
        "seed": 42
    },
    "features_list": [
        "pupil_diameter_mm_mean",
        "pupil_diameter_mm_var",
        "brightness_mean",
        "brightness_var",
        "working_distance_mm_mean",
        "gradient_slope_mean",
        "gradient_slope_var"
    ]
}

def get_model_spec():
    return MODEL_CONFIG
