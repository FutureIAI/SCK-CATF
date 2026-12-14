"""Experiment configuration and locked dataset split protocols.

This module contains:
  - the generic ``ExperimentConfig`` dataclass used by the runner;
  - the XJTU-SY bearing/condition mapping and exclusion protocol;
  - the FEMTO-ST/PRONOSTIA split protocol.

Bearing identifiers overlap between the two datasets (both use names like
``Bearing1_1``), so the XJTU and FEMTO-ST mappings are kept in separate
namespaces and must never be combined into a single global mapping.
"""

from __future__ import annotations

import os
import pickle
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# =====================================================================
# XJTU-SY protocol
# =====================================================================

# XJTU-SY archive and feature layout mirrors the FEMTO-ST/PRONOSTIA layout
# under outputs/femto_st/ (see scripts/01-02 vs scripts/03-04).
XJTU_SY_RAW_ARCHIVE = os.path.join("outputs", "xjtu_sy", "xjtu_sy_raw.npz")
XJTU_SY_FEATURES_DIR = os.path.join("outputs", "xjtu_sy", "bearing_features")
XJTU_SY_CAUSAL_FEATURES_DIR = os.path.join(
    "outputs", "xjtu_sy", "bearing_features_causal_wavelet"
)

XJTU_CONDITION_BEARINGS = {
    '35Hz12kN': [f'Bearing1_{i}' for i in range(1, 6)],
    '37.5Hz11kN': [f'Bearing2_{i}' for i in range(1, 6)],
    '40Hz10kN': [f'Bearing3_{i}' for i in range(1, 6)],
}

ALL_BEARINGS = [
    bearing
    for bearings in XJTU_CONDITION_BEARINGS.values()
    for bearing in bearings
]

# The locked RATK XJTU-SY protocol uses six training bearings
# (Bearing1_1/Bearing1_2, Bearing2_1/Bearing2_2, Bearing3_1/Bearing3_3) and nine
# test bearings. Bearing3_2 is retained in the condition-3 test set; no XJTU-SY
# bearing is excluded from the evaluation population.
EXCLUDED_BEARINGS = ()
ACTIVE_BEARINGS = [
    bearing for bearing in ALL_BEARINGS if bearing not in EXCLUDED_BEARINGS
]


def infer_condition_from_bearing(bearing_name: str) -> str:
    """Infer the XJTU-SY operating condition from a bearing name."""
    for condition, bearings in XJTU_CONDITION_BEARINGS.items():
        if bearing_name in bearings:
            return condition
    raise ValueError(
        f"Cannot infer condition for bearing '{bearing_name}'. "
        f"Known bearings: {ALL_BEARINGS}"
    )


# =====================================================================
# FEMTO-ST/PRONOSTIA protocol
# =====================================================================

FEMTO_ST_FEATURES_DIR = os.path.join("outputs", "femto_st", "bearing_features")
FEMTO_ST_CAUSAL_FEATURES_DIR = os.path.join(
    "outputs", "femto_st", "bearing_features_causal_wavelet"
)

FEMTO_ST_GROUPS = {
    "group1": {
        "condition": "1800rpm4000N",
        "speed_rpm": 1800.0,
        "load_n": 4000.0,
        "train_bearings": ["Bearing1_1", "Bearing1_2"],
        "test_bearings": [
            "Bearing1_3", "Bearing1_4", "Bearing1_5",
            "Bearing1_6", "Bearing1_7",
        ],
    },
    "group2": {
        "condition": "1650rpm4200N",
        "speed_rpm": 1650.0,
        "load_n": 4200.0,
        "train_bearings": ["Bearing2_1", "Bearing2_2"],
        "test_bearings": [
            "Bearing2_3", "Bearing2_4", "Bearing2_5",
            "Bearing2_6", "Bearing2_7",
        ],
    },
    "group3": {
        "condition": "1500rpm5000N",
        "speed_rpm": 1500.0,
        "load_n": 5000.0,
        "train_bearings": ["Bearing3_1", "Bearing3_2"],
        "test_bearings": ["Bearing3_3"],
    },
}

FEMTO_ST_TRAIN_BEARINGS = [
    bearing
    for group in FEMTO_ST_GROUPS.values()
    for bearing in group["train_bearings"]
]
FEMTO_ST_TEST_BEARINGS = [
    bearing
    for group in FEMTO_ST_GROUPS.values()
    for bearing in group["test_bearings"]
]
FEMTO_ST_ALL_BEARINGS = FEMTO_ST_TRAIN_BEARINGS + FEMTO_ST_TEST_BEARINGS


def infer_femto_st_group(bearing_name: str) -> str:
    """Infer the FEMTO-ST condition group without using XJTU mappings."""
    for group_name, group in FEMTO_ST_GROUPS.items():
        bearings = group["train_bearings"] + group["test_bearings"]
        if bearing_name in bearings:
            return group_name
    raise ValueError(
        f"Unknown FEMTO-ST bearing {bearing_name!r}; "
        f"known={FEMTO_ST_ALL_BEARINGS}"
    )


def validate_femto_st_protocol(
    features_dir: str = FEMTO_ST_FEATURES_DIR,
) -> dict:
    """Validate disjointness, complete coverage, files, and stored metadata."""
    feature_root = os.path.abspath(features_dir)
    train = list(FEMTO_ST_TRAIN_BEARINGS)
    test = list(FEMTO_ST_TEST_BEARINGS)
    all_bearings = train + test
    if len(train) != len(set(train)):
        raise ValueError("Duplicate FEMTO-ST training bearings")
    if len(test) != len(set(test)):
        raise ValueError("Duplicate FEMTO-ST test bearings")
    overlap = sorted(set(train) & set(test))
    if overlap:
        raise ValueError(f"FEMTO-ST train/test overlap: {overlap}")
    if len(all_bearings) != 17 or len(set(all_bearings)) != 17:
        raise ValueError(
            f"FEMTO-ST protocol must cover exactly 17 bearings, got {all_bearings}"
        )

    records = []
    for bearing in all_bearings:
        group_name = infer_femto_st_group(bearing)
        group = FEMTO_ST_GROUPS[group_name]
        role = "train" if bearing in group["train_bearings"] else "test"
        path = os.path.join(feature_root, f"{bearing}_features.pkl")
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        with open(path, "rb") as file:
            payload = pickle.load(file)
        if payload.get("dataset_name") != "FEMTO-ST/PRONOSTIA":
            raise ValueError(f"Dataset metadata mismatch: {path}")
        if payload.get("condition") != group["condition"]:
            raise ValueError(
                f"Condition metadata mismatch for {bearing}: "
                f"{payload.get('condition')} != {group['condition']}"
            )
        features = payload["features"]
        labels = payload["rul_labels"]
        if features.ndim != 3 or features.shape[1:] != (2, 34):
            raise ValueError(f"Invalid FEMTO-ST feature shape: {bearing} {features.shape}")
        if len(labels) != len(features):
            raise ValueError(f"Feature/label mismatch: {bearing}")
        records.append({
            "group": group_name,
            "condition": group["condition"],
            "speed_rpm": group["speed_rpm"],
            "load_n": group["load_n"],
            "role": role,
            "bearing": bearing,
            "n_acquisitions": int(len(features)),
            "feature_file": path,
        })
    return {
        "dataset": "FEMTO-ST/PRONOSTIA",
        "features_dir": feature_root,
        "group_count": len(FEMTO_ST_GROUPS),
        "training_bearing_count": len(train),
        "test_bearing_count": len(test),
        "bearing_count": len(all_bearings),
        "train_test_overlap": [],
        "groups": deepcopy(FEMTO_ST_GROUPS),
        "records": records,
    }


# =====================================================================
# Generic experiment configuration
# =====================================================================

@dataclass
class ExperimentConfig:
    """Configuration of one training/evaluation experiment."""
    experiment_name: str
    test_bearing: str
    train_bearings: List[str]

    # Data parameters
    # 02_XJTU_FeatureEngineering stores unique [time, channel, feature] points. The experiment
    # loader standardizes those points per bearing before creating this local
    # temporal window.
    window_size: int = 10
    stride: int = 1
    # Causal H-step-ahead forecast protocol: the last H samples of every
    # window are replaced by the last observed sample (zero-order hold), so no
    # information after t-H enters the input while the label remains RUL(t).
    forecast_hold_steps: int = 0
    # Append a three-channel one-hot operating-condition vector to every
    # window.  The condition is known metadata (speed/load), not a label.
    condition_channels: bool = False
    # Pass a known operating-condition one-hot as an auxiliary training/test
    # context instead of appending it to the feature vector.
    condition_context: bool = False
    condition_balanced: bool = False
    condition_mixup: bool = False
    condition_mixup_alpha: float = 0.4
    condition_mixup_ratio: float = 0.5
    loss_type: str = "mse"
    train_noise_std: float = 0.0
    # One model sample is one window; no extra stack of adjacent windows.
    segment_count: int = 1
    segment_stride: int = 1
    normalization_mode: str = 'per_bearing'
    # For normalization_mode='causal_prefix': use expanding statistics before
    # this many samples, then freeze the prefix scaler for later predictions.
    causal_normalization_prefix_count: int = 5
    baseline_correction: str = 'initial_delta'
    baseline_window_count: int = 5
    # Re-index the usable windows of each bearing from RUL=1 to RUL=0.
    # The raw acquisition-position labels remain preserved in 02_XJTU_FeatureEngineering files.
    label_mode: str = 'window_normalized'
    # XJTU-SY channel input: 'horizontal', 'vertical', or 'both'.
    channel_selection: str = 'both'
    # Feature group: full 34, time-domain 18, or frequency/time-frequency 16.
    feature_group: str = 'full'
    # Targeted compatibility switch used by FEMTO-ST, whose Bearing3_2 is a
    # different physical record and belongs to its official training split.
    allow_excluded_training_bearings: bool = False
    # Population guard retained for compatibility with the shared runner;
    # the final RATK protocol uses the full XJTU-SY and PHM2012 splits.
    allow_excluded_evaluation_bearings: bool = False
    # Model parameters (final RATK backbone only)
    model_type: str = 'ratk_backbone'
    model_kwargs: Dict[str, Any] = field(default_factory=dict)

    # Training parameters
    batch_size: int = 16
    epochs: int = 50
    learning_rate: float = None
    weight_decay: float = 5e-4
    scheduler_patience: int = 10
    scheduler_factor: float = 0.5
    early_stopping: bool = True
    early_stopping_patience: int = 40
    # Validation protocol. ``blocked_window`` holds out the chronological tail
    # of every training bearing and removes an overlap guard between the two
    # blocks. ``phase_blocked_window`` samples guarded blocks across the full
    # life instead of selecting only terminal life. ``whole_bearing`` holds
    # out complete bearings.
    validation_mode: str = 'whole_bearing'
    validation_bearings: List[str] = field(default_factory=list)
    # ``macro_bearing`` gives each held-out validation bearing equal weight
    # during scheduler and early-stopping selection.
    validation_aggregation: str = 'sample'
    # Fraction held out by random_window or blocked_window validation.
    val_ratio: float = 0.10
    # None selects window_size - 1 for blocked_window, which prevents adjacent
    # stride-one windows from sharing original time points across the split.
    validation_gap: Optional[int] = None
    balanced_sampling: bool = False
    late_sample_weight: float = 0.0
    seed: int = 42
    # Optional model-initialization seed, independent of the data seed.
    model_init_seed: Optional[int] = None

    # Data paths
    data_npz_path: str = ''
    features_dir: str = XJTU_SY_FEATURES_DIR
    # Optional provenance guard for causal experiments.
    required_denoising_mode: Optional[str] = None
    output_dir: str = 'outputs'
