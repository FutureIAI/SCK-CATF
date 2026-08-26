"""Compute bearing-level trajectory metrics and paired cluster bootstrap CIs.

The resampling unit is a bearing. Repeated training seeds for the same bearing
remain in the same cluster and are averaged before bootstrap resampling.
"""

from __future__ import annotations

import os
import sys

# Expose the repository root so that the configs / models / trainers /
# experiments packages resolve when the script runs from any directory.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from experiments.screen_utils import resolve_latest_session


DEFAULT_SOURCES = {
    "XJTU-SY": (
        "outputs/xjtu_selected_l4_beta_one_sixth_confirmation",
        "structural_ablation",
    ),
    "PHM2012": ("outputs/femto_st_catf_beta_screen", "beta_screen"),
}


def default_predictions_dir(dataset: str) -> Path:
    """Predictions directory of the newest session for one dataset."""

    output_root, prefix = DEFAULT_SOURCES[dataset]
    return Path(resolve_latest_session(output_root, prefix)) / "predictions"


SAMPLING_INTERVAL_SECONDS = {"XJTU-SY": 60.0, "PHM2012": 10.0}
ARCHIVE_PATTERN = re.compile(
    r"universal_sck_(raw|catf)_s(\d+)_(Bearing\d+_\d+)\.npz$"
)
METRIC_NAMES = (
    "RMSE",
    "rise_count",
    "rise_fraction",
    "positive_total_variation",
    "max_rise",
    "late_MAE",
    "late_signed_bias",
    "threshold_0p2_lag_seconds",
)


def persistent_crossing(values: np.ndarray, threshold: float, run: int = 3) -> int:
    """Return the first index starting a persistent below-threshold run."""
    mask = np.asarray(values, dtype=np.float64) <= float(threshold)
    if mask.size < run:
        return int(mask.size)
    hits = np.convolve(mask.astype(np.int8), np.ones(run, dtype=np.int8), "valid")
    indices = np.flatnonzero(hits == run)
    return int(indices[0]) if indices.size else int(mask.size)


def trajectory_metrics(
    prediction: np.ndarray,
    truth: np.ndarray,
    sampling_interval_seconds: float,
) -> dict[str, float]:
    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1)
    truth = np.asarray(truth, dtype=np.float64).reshape(-1)
    if prediction.shape != truth.shape or prediction.size < 2:
        raise ValueError("Prediction and truth must have the same nontrivial shape")

    difference = np.diff(prediction)
    rises = np.maximum(difference, 0.0)
    late_start = int(np.floor(0.8 * prediction.size))
    late_error = prediction[late_start:] - truth[late_start:]
    predicted_crossing = persistent_crossing(prediction, 0.2)
    truth_crossing = persistent_crossing(truth, 0.2)

    return {
        "RMSE": float(np.sqrt(np.mean((prediction - truth) ** 2))),
        "rise_count": float(np.count_nonzero(difference > 1e-12)),
        "rise_fraction": float(np.mean(difference > 1e-12)),
        "positive_total_variation": float(np.sum(rises)),
        "max_rise": float(np.max(rises, initial=0.0)),
        "late_MAE": float(np.mean(np.abs(late_error))),
        "late_signed_bias": float(np.mean(late_error)),
        "threshold_0p2_lag_seconds": float(
            (predicted_crossing - truth_crossing) * sampling_interval_seconds
        ),
    }


def load_rows(dataset: str, source: Path) -> list[dict[str, object]]:
    grouped: dict[tuple[int, str], dict[str, Path]] = {}
    for path in sorted(source.glob("universal_sck_*.npz")):
        match = ARCHIVE_PATTERN.fullmatch(path.name)
        if match is None:
            continue
        variant, seed_text, bearing = match.groups()
        grouped.setdefault((int(seed_text), bearing), {})[variant] = path

    rows: list[dict[str, object]] = []
    for (seed, bearing), paths in sorted(grouped.items()):
        if set(paths) != {"raw", "catf"}:
            raise FileNotFoundError(
                f"Missing paired archive for {dataset}, seed={seed}, bearing={bearing}"
            )
        raw_archive = np.load(paths["raw"], allow_pickle=False)
        catf_archive = np.load(paths["catf"], allow_pickle=False)
        raw_truth = np.asarray(raw_archive["true_values"], dtype=np.float64)
        catf_truth = np.asarray(catf_archive["true_values"], dtype=np.float64)
        if not np.array_equal(raw_truth, catf_truth):
            raise ValueError(f"Truth mismatch for {dataset}, {seed}, {bearing}")
        for variant, archive in (("raw", raw_archive), ("catf", catf_archive)):
            metrics = trajectory_metrics(
                archive["predictions"],
                raw_truth,
                SAMPLING_INTERVAL_SECONDS[dataset],
            )
            rows.append(
                {
                    "dataset": dataset,
                    "seed": seed,
                    "bearing": bearing,
                    "variant": variant,
                    "n_samples": int(raw_truth.size),
                    **metrics,
                }
            )
    return rows


def paired_bearing_differences(rows: list[dict[str, object]], dataset: str):
    scoped = [row for row in rows if row["dataset"] == dataset]
    bearings = sorted({str(row["bearing"]) for row in scoped})
    output: dict[str, np.ndarray] = {}
    for metric in METRIC_NAMES:
        differences = []
        for bearing in bearings:
            bearing_rows = [row for row in scoped if row["bearing"] == bearing]
            raw = np.mean(
                [float(row[metric]) for row in bearing_rows if row["variant"] == "raw"]
            )
            catf = np.mean(
                [float(row[metric]) for row in bearing_rows if row["variant"] == "catf"]
            )
            differences.append(catf - raw)
        output[metric] = np.asarray(differences, dtype=np.float64)
    return bearings, output


def bootstrap_summary(
    rows: list[dict[str, object]],
    draws: int,
    random_seed: int,
) -> list[dict[str, object]]:
    rng = np.random.default_rng(random_seed)
    summary: list[dict[str, object]] = []
    for dataset in DEFAULT_SOURCES:
        bearings, differences = paired_bearing_differences(rows, dataset)
        n_bearings = len(bearings)
        indices = rng.integers(0, n_bearings, size=(draws, n_bearings))
        for metric, values in differences.items():
            bootstrap_means = values[indices].mean(axis=1)
            summary.append(
                {
                    "dataset": dataset,
                    "comparison": "catf_minus_raw",
                    "metric": metric,
                    "n_bearings": n_bearings,
                    "paired_mean_difference": float(values.mean()),
                    "ci95_lower": float(np.quantile(bootstrap_means, 0.025)),
                    "ci95_upper": float(np.quantile(bootstrap_means, 0.975)),
                    "improved_bearing_fraction": float(np.mean(values < 0.0)),
                }
            )
    return summary


def aggregate_summary(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for dataset in DEFAULT_SOURCES:
        for variant in ("raw", "catf"):
            scoped = [
                row
                for row in rows
                if row["dataset"] == dataset and row["variant"] == variant
            ]
            bearing_means = []
            for bearing in sorted({str(row["bearing"]) for row in scoped}):
                bearing_rows = [row for row in scoped if row["bearing"] == bearing]
                bearing_means.append(
                    {metric: np.mean([float(row[metric]) for row in bearing_rows])
                     for metric in METRIC_NAMES}
                )
            output.append(
                {
                    "dataset": dataset,
                    "variant": variant,
                    "n_bearings": len(bearing_means),
                    **{
                        metric: float(np.mean([item[metric] for item in bearing_means]))
                        for metric in METRIC_NAMES
                    },
                }
            )
    return output


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/trajectory_quality"))
    parser.add_argument("--bootstrap-draws", type=int, default=10_000)
    parser.add_argument("--random-seed", type=int, default=20260810)
    args = parser.parse_args()

    rows: list[dict[str, object]] = []
    sources = {
        dataset: default_predictions_dir(dataset)
        for dataset in DEFAULT_SOURCES
    }
    for dataset, source in sources.items():
        rows.extend(load_rows(dataset, source))
    aggregate = aggregate_summary(rows)
    bootstrap = bootstrap_summary(rows, args.bootstrap_draws, args.random_seed)

    write_csv(args.output_dir / "trajectory_metrics_bearing_seed.csv", rows)
    write_csv(args.output_dir / "trajectory_metrics_summary.csv", aggregate)
    write_csv(args.output_dir / "trajectory_metrics_paired_bootstrap.csv", bootstrap)
    manifest = {
        "bootstrap_unit": "bearing",
        "seed_repeats_kept_within_bearing_cluster": True,
        "bootstrap_draws": args.bootstrap_draws,
        "random_seed": args.random_seed,
        "late_region": "last 20% of each bearing trajectory",
        "threshold_lag": "first run of 3 predictions <= 0.2 minus truth crossing",
        "sources": {key: str(value) for key, value in sources.items()},
    }
    (args.output_dir / "trajectory_metrics_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(json.dumps({"summary": aggregate, "bootstrap": bootstrap}, indent=2))


if __name__ == "__main__":
    main()
