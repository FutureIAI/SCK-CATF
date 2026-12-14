"""Shared data and checkpoint helpers for RATK training.

Preprocessing mirrors the paper:
  - causal prefix-only wavelet feature caches;
  - causal initial-delta baseline correction;
  - train-only scaler stored next to the pretrained backbone checkpoint;
  - window lengths L=4 (XJTU-SY, hold 0) and L=15 (PHM2012, hold 2);
  - 9 XJTU-SY test bearings (including Bearing3_2) and 11 PHM2012 test
    bearings.

Run ``scripts/06_Backbone_Pretrain.py`` first to produce the backbone
checkpoint under ``outputs/backbone/{dataset}_s{seed}/``.
"""

from __future__ import annotations

import glob
import os
from types import SimpleNamespace

import numpy as np
import torch

from configs.model_config import ModelConfig
from data_processing import DataPipeline
from experiments.experiment_runner import ExperimentRunner
from models.factory import ModelFactory

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

XJTU_TRAIN = [
    "Bearing1_1", "Bearing1_2",
    "Bearing2_1", "Bearing2_2",
    "Bearing3_1", "Bearing3_3",
]
XJTU_TEST = [
    "Bearing1_3", "Bearing1_4", "Bearing1_5",
    "Bearing2_3", "Bearing2_4", "Bearing2_5",
    "Bearing3_2", "Bearing3_4", "Bearing3_5",
]
PHM_TRAIN = [
    "Bearing1_1", "Bearing1_2",
    "Bearing2_1", "Bearing2_2",
    "Bearing3_1", "Bearing3_2",
]
PHM_TEST = [
    "Bearing1_3", "Bearing1_4", "Bearing1_5", "Bearing1_6", "Bearing1_7",
    "Bearing2_3", "Bearing2_4", "Bearing2_5", "Bearing2_6", "Bearing2_7",
    "Bearing3_3",
]


def dataset_paths(dataset: str):
    """Return features dir, train/test bearings, window length, interval, hold."""
    if dataset == "xjtu":
        return (
            os.path.join(ROOT, "outputs", "xjtu_sy", "bearing_features_causal_wavelet"),
            list(XJTU_TRAIN), list(XJTU_TEST), 4, 60.0, 0,
        )
    if dataset == "phm":
        return (
            os.path.join(ROOT, "outputs", "femto_st", "bearing_features_causal_wavelet"),
            list(PHM_TRAIN), list(PHM_TEST), 15, 10.0, 2,
        )
    raise ValueError(f"Unknown dataset: {dataset}")


def find_checkpoint(dataset: str, seed: int) -> str:
    """Find the pretrained RATK backbone checkpoint for one dataset and seed."""
    primary = os.path.join(
        ROOT, "outputs", "backbone", f"{dataset}_s{seed}", "backbone_best.pth"
    )
    if os.path.isfile(primary):
        return primary
    hits = glob.glob(
        os.path.join(ROOT, "outputs", "backbone", f"{dataset}_s{seed}", "**", "*.pth"),
        recursive=True,
    )
    if not hits:
        raise FileNotFoundError(
            f"No backbone checkpoint found for dataset={dataset}, seed={seed}. "
            "Run scripts/06_Backbone_Pretrain.py first."
        )
    return sorted(hits)[-1]


def load_backbone(dataset: str, seed: int, device):
    """Load the pretrained contractive Koopman backbone and its scaler."""
    ckpt_path = find_checkpoint(dataset, seed)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = ckpt["model_config"]
    mc = ModelConfig(
        seq_len=cfg["seq_len"], enc_in=cfg["enc_in"], model_type="ratk_backbone"
    )
    for key, value in cfg.items():
        setattr(mc, key, value)
    model = ModelFactory.create_model("ratk_backbone", mc)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    spec = SimpleNamespace(
        baseline_correction="causal_initial_delta",
        baseline_window_count=5,
        window_size=cfg["seq_len"],
        stride=1,
    )
    return model, spec, ckpt_path


def prepare_bearing(features_dir, bearing, spec, mean, scale, hold):
    """Load causal features and build normalized windows for one bearing."""
    path = os.path.join(features_dir, f"{bearing}_features.pkl")
    record = DataPipeline.load_bearing_feature_record(path)
    features = np.asarray(record["features"], dtype=np.float32)
    labels = np.asarray(record["rul_labels"], dtype=np.float32)
    features = ExperimentRunner._apply_baseline_correction(features, spec)
    windows, _ = DataPipeline.create_windows_from_points(
        features, labels, window_size=spec.window_size, stride=1
    )
    n = len(windows)
    labels = 1.0 - np.arange(n, dtype=np.float32) / max(n - 1, 1)
    windows = (windows - mean[None, :, :]) / scale[None, :, :]
    if hold > 0:
        windows[:, -hold:, :, :] = windows[:, -1:, :, :]
    return windows.reshape(n, spec.window_size, -1), labels
