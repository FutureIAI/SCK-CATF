"""Bearing-cluster paired statistics for the locked H=3 SCK experiment."""

from __future__ import annotations

import os
import sys

# Expose the repository root so that the configs / models / trainers /
# experiments packages resolve when the script runs from any directory.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.screen_utils import resolve_latest_session

summarize_validation = importlib.import_module(
    "14_SCK_JointDynamicsValidation"
).summarize


ROOT = Path(__file__).resolve().parents[1]
SCK_ROOT = ROOT / "outputs/sck_joint_dynamics_confirmation"
BASE_ROOT = ROOT / "outputs/base_koopman_confirmation"
VALIDATION_ROOTS = {
    "XJTU-SY": ROOT / "outputs/sck_joint_dynamics_validation_xjtu",
    "PHM2012": ROOT / "outputs/sck_joint_dynamics_validation_phm",
}


def default_confirmation_path(root: Path, filename: str) -> Path:
    """Newest confirmation session result file below ``root``."""

    session = resolve_latest_session(str(root), "confirmation")
    return Path(session) / filename


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sck", type=Path, default=None)
    parser.add_argument("--base", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/final_sck_h3_statistics")
    parser.add_argument("--draws", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260811)
    return parser.parse_args()


def seed_summary(rows: pd.DataFrame) -> pd.DataFrame:
    per_seed = (
        rows.groupby(["dataset", "variant", "seed"], as_index=False)
        [["RMSE", "MAE", "R2"]].mean()
    )
    output = (
        per_seed.groupby(["dataset", "variant"])[["RMSE", "MAE", "R2"]]
        .agg(["mean", "std"])
    )
    output.columns = [f"{metric}_{stat}" for metric, stat in output.columns]
    return output.reset_index()


def paired_effects(rows: pd.DataFrame, draws: int, seed: int) -> pd.DataFrame:
    comparisons = (
        ("sck_raw", "base_koopman"),
        ("sck_catf", "sck_raw"),
        ("sck_catf", "base_koopman"),
    )
    rng = np.random.default_rng(seed)
    output = []
    for dataset in sorted(rows.dataset.unique()):
        scoped = rows[rows.dataset == dataset]
        per_bearing = (
            scoped.groupby(["bearing", "variant"], as_index=False).RMSE.mean()
            .pivot(index="bearing", columns="variant", values="RMSE")
        )
        for left, right in comparisons:
            pair = per_bearing[[left, right]].dropna()
            difference = (pair[left] - pair[right]).to_numpy(dtype=float)
            indices = rng.integers(0, len(pair), size=(draws, len(pair)))
            boot = difference[indices].mean(axis=1)
            left_mean = float(pair[left].mean())
            right_mean = float(pair[right].mean())
            output.append({
                "dataset": dataset,
                "comparison": f"{left}_minus_{right}",
                "n_bearings": len(pair),
                "left_mean_RMSE": left_mean,
                "right_mean_RMSE": right_mean,
                "relative_improvement_pct": 100.0 * (right_mean - left_mean) / right_mean,
                "paired_mean_difference": float(difference.mean()),
                "ci95_lower": float(np.quantile(boot, 0.025)),
                "ci95_upper": float(np.quantile(boot, 0.975)),
                "improved_bearings": int(np.sum(difference < 0)),
                "improved_bearing_fraction": float(np.mean(difference < 0)),
            })
    return pd.DataFrame(output)


def validation_screen_summary() -> pd.DataFrame:
    frames = []
    for display, root in VALIDATION_ROOTS.items():
        session = resolve_latest_session(str(root), "joint_validation")
        records = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted((Path(session) / "records").glob("*.json"))
        ]
        frame = pd.DataFrame(records)
        scoped = summarize_validation(frame[frame.seed == 42].copy())
        scoped.insert(0, "display_dataset", display)
        frames.append(scoped)
    return pd.concat(frames, ignore_index=True)


def main():
    args = parse_args()
    if args.sck is None:
        args.sck = default_confirmation_path(SCK_ROOT, "sck_bearing_results.csv")
    if args.base is None:
        args.base = default_confirmation_path(BASE_ROOT, "base_bearing_results.csv")
    sck = pd.read_csv(args.sck)
    base = pd.read_csv(args.base)
    sck = sck.assign(variant=sck.variant.astype(str))
    base = base.assign(variant="base_koopman")
    common = ["dataset", "variant", "seed", "bearing", "RMSE", "MAE", "R2"]
    rows = pd.concat([sck[common], base[common]], ignore_index=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.output_dir / "combined_bearing_seed_results.csv", index=False)
    seed_summary(rows).to_csv(args.output_dir / "seed_summary.csv", index=False)
    effects = paired_effects(rows, args.draws, args.seed)
    effects.to_csv(args.output_dir / "paired_bearing_bootstrap.csv", index=False)
    screen = validation_screen_summary()
    screen.to_csv(args.output_dir / "validation_seed42_joint_screen.csv", index=False)
    print(seed_summary(rows).to_string(index=False))
    print(effects.to_string(index=False))
    print(screen[[
        "display_dataset", "candidate", "RUL_RMSE",
        "RUL_RMSE_improvement_pct", "latent_iNRMSE_improvement_pct",
        "decoded_iNRMSE_improvement_pct",
        "rollout_rul_iNRMSE_improvement_pct",
        "minimum_horizon_improvement_pct", "eligible_all_primary",
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
