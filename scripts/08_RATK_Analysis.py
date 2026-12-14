"""Summarize the final RATK runs.

Reads ``{bearing}_pred.npz`` files saved by ``scripts/07_RATK.py`` under
``outputs/ratk/{dataset}_s{seed}/`` and writes per-bearing metrics and
three-seed dataset macro summaries to ``outputs/ratk/analysis/``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 103, 2023)
METRICS = ("RMSE", "MAE", "PTV", "max_rise", "rise_fraction", "late_MAE")


def metrics(pred: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    truth = np.asarray(truth, dtype=np.float64).reshape(-1)
    error = pred - truth
    increments = np.diff(pred)
    rises = np.maximum(increments, 0.0)
    late = int(np.floor(0.8 * pred.size))
    return {
        "RMSE": float(np.sqrt(np.mean(error ** 2))),
        "MAE": float(np.mean(np.abs(error))),
        "PTV": float(np.sum(rises)),
        "max_rise": float(np.max(rises, initial=0.0)),
        "rise_fraction": float(np.mean(increments > 0.0)) if increments.size else 0.0,
        "late_MAE": float(np.mean(np.abs(error[late:]))),
    }


def collect(root: Path) -> pd.DataFrame:
    rows = []
    for dataset, display in (("xjtu", "XJTU-SY"), ("phm", "PHM2012")):
        for seed in SEEDS:
            run = root / f"{dataset}_s{seed}"
            if not run.is_dir():
                continue
            for path in sorted(run.glob("*_pred.npz")):
                bearing = path.name.replace("_pred.npz", "")
                archive = np.load(path)
                rows.append({
                    "dataset": display,
                    "seed": seed,
                    "bearing": bearing,
                    **metrics(archive["predictions"], archive["true_values"]),
                    "n_samples": int(archive["true_values"].size),
                })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="outputs/ratk")
    parser.add_argument("--out", default="outputs/ratk/analysis")
    args = parser.parse_args()
    root = ROOT / args.root
    frame = collect(root)
    if frame.empty:
        raise SystemExit(f"No prediction files found under {root}")
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "per_bearing_metrics.csv", index=False)

    rows = []
    for (dataset, seed), group in frame.groupby(["dataset", "seed"]):
        row = {"dataset": dataset, "seed": seed}
        for metric in METRICS:
            row[metric] = float(group[metric].mean())
        rows.append(row)
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(out / "per_seed_macro_metrics.csv", index=False)

    summary_rows = []
    for dataset, group in per_seed.groupby("dataset"):
        row = {"dataset": dataset}
        for metric in METRICS:
            row[metric] = float(group[metric].mean())
            row[f"{metric}_seed_sd"] = float(group[metric].std(ddof=1))
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "dataset_summary.csv", index=False)
    print(summary.to_string(index=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
