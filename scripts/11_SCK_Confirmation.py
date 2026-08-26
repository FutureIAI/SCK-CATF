"""Three-seed fixed-split evaluation of validation-locked optimized SCK.

Hyperparameters are nevertheless locked from 10_SCK_ValidationScreen training-
bearing-only screens before this script evaluates any candidate checkpoint.
"""

from __future__ import annotations

import os
import sys

# Expose the repository root so that the configs / models / trainers /
# experiments packages resolve when the script runs from any directory.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import importlib
import csv
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np

from analyze_trajectory_quality import trajectory_metrics
from configs import (
    ExperimentConfig,
    FEMTO_ST_FEATURES_DIR,
    FEMTO_ST_TEST_BEARINGS,
    FEMTO_ST_TRAIN_BEARINGS,
    XJTU_SY_FEATURES_DIR,
)
from experiments import ExperimentRunner
from experiments.screen_utils import (
    record_latest_session,
    resolve_latest_session,
)
from experiments.split_protocol import get_joint_train_test_split

CANDIDATES = importlib.import_module("10_SCK_ValidationScreen").CANDIDATES


SEEDS = (42, 103, 2023)
XJTU_TRAIN, XJTU_TEST = get_joint_train_test_split(
    ("bearing1", "bearing2", "bearing3")
)
DATASETS = {
    "xjtu": {
        "display_name": "XJTU-SY",
        "features_dir": XJTU_SY_FEATURES_DIR,
        "seq_len": 4,
        "train_bearings": list(XJTU_TRAIN),
        "test_bearings": list(XJTU_TEST),
        "candidate": "sck_w0005",
        "sampling_interval_seconds": 60.0,
        "catf_beta": 1.0 / 6.0,
        "allow_excluded": False,
        "validation_roots": [
            "outputs/sck_basic_compatible_optimization",
        ],
    },
    "phm": {
        "display_name": "PHM2012",
        "features_dir": FEMTO_ST_FEATURES_DIR,
        "seq_len": 15,
        "train_bearings": list(FEMTO_ST_TRAIN_BEARINGS),
        "test_bearings": list(FEMTO_ST_TEST_BEARINGS),
        "candidate": "sck_latent_d075",
        "sampling_interval_seconds": 10.0,
        "catf_beta": 0.5,
        "allow_excluded": True,
        "validation_roots": [
            "outputs/sck_basic_compatible_optimization",
        ],
    },
}
TAU_SECONDS = 270.0
INITIAL_ANCHOR = 1.0


def parse_list(value):
    return [item.strip() for item in value.split(",") if item.strip()]


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--datasets", default="xjtu,phm")
    result.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    result.add_argument("--epochs", type=int, default=100)
    result.add_argument("--batch-size", type=int, default=32)
    result.add_argument("--learning-rate", type=float, default=1e-3)
    result.add_argument("--early-stopping-patience", type=int, default=20)
    result.add_argument(
        "--output-root", default="outputs/optimized_sck_confirmation"
    )
    result.add_argument("--resume-dir", default=None)
    result.add_argument("--bootstrap-draws", type=int, default=10_000)
    return result


def model_kwargs(dataset):
    spec = DATASETS[dataset]
    kwargs = dict(CANDIDATES[spec["candidate"]])
    kwargs.update({
        "sck_use_catf": True,
        "sck_catf_decrease_gain": 1.0 - math.exp(
            -spec["sampling_interval_seconds"] / TAU_SECONDS
        ),
        "sck_catf_increase_gain": 0.0,
        "sck_catf_blend_alpha": spec["catf_beta"],
        "sck_catf_initial_anchor": INITIAL_ANCHOR,
    })
    return kwargs


def build_configs(dataset, seed, args):
    spec = DATASETS[dataset]
    common = dict(
        train_bearings=list(spec["train_bearings"]),
        window_size=spec["seq_len"],
        model_type="semigroup_consistent_koopman",
        model_kwargs=model_kwargs(dataset),
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        features_dir=spec["features_dir"],
        seed=seed,
        normalization_mode="per_bearing",
        baseline_correction="causal_initial_delta",
        baseline_window_count=5,
        label_mode="window_normalized",
        channel_selection="both",
        required_denoising_mode="wavelet",
        early_stopping=True,
        early_stopping_patience=args.early_stopping_patience,
        validation_mode="phase_blocked_window",
        validation_aggregation="macro_bearing",
        validation_gap=spec["seq_len"] - 1,
        val_ratio=0.10,
        balanced_sampling=True,
        condition_balanced_sampling=True,
        allow_excluded_training_bearings=spec["allow_excluded"],
        allow_excluded_evaluation_bearings=spec["allow_excluded"],
    )
    return [
        ExperimentConfig(
            experiment_name=f"optimized_sck_{dataset}_s{seed}_{bearing}",
            test_bearing=bearing,
            **common,
        )
        for bearing in spec["test_bearings"]
    ]


def scalar_metrics(prediction, truth, interval):
    values = trajectory_metrics(prediction, truth, interval)
    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1)
    truth = np.asarray(truth, dtype=np.float64).reshape(-1)
    error = prediction - truth
    denominator = float(np.sum((truth - np.mean(truth)) ** 2))
    values.update({
        "MAE": float(np.mean(np.abs(error))),
        "R2": (
            float(1.0 - np.sum(error**2) / denominator)
            if denominator > 0.0 else float("nan")
        ),
    })
    return values


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def archive_path(session, dataset, variant, seed, bearing):
    return os.path.join(
        session, "predictions", f"{dataset}_{variant}_s{seed}_{bearing}.npz"
    )


def load_completed(session, dataset, seed):
    spec = DATASETS[dataset]
    rows = []
    for bearing in spec["test_bearings"]:
        for variant in ("sck_raw", "sck_catf"):
            path = archive_path(session, dataset, variant, seed, bearing)
            if not os.path.isfile(path):
                return None
            with np.load(path) as archive:
                prediction = archive["predictions"]
                truth = archive["true_values"]
                parameters = int(archive["parameters"].reshape(-1)[0])
            rows.append({
                "dataset": spec["display_name"],
                "model": "optimized_sck",
                "display_name": "Optimized SCK",
                "variant": variant,
                "seed": seed,
                "bearing": bearing,
                "n_samples": len(truth),
                "parameters": parameters,
                **scalar_metrics(
                    prediction, truth, spec["sampling_interval_seconds"]
                ),
                "prediction_archive": path,
            })
    return rows


def aggregate(rows):
    output = []
    keys = sorted({
        (row["dataset"], row["display_name"], row["variant"])
        for row in rows
    })
    metric_names = ("RMSE", "MAE", "R2", "rise_fraction",
                    "positive_total_variation", "max_rise", "late_MAE",
                    "threshold_0p2_lag_seconds")
    for dataset, display_name, variant in keys:
        scoped = [
            row for row in rows
            if row["dataset"] == dataset
            and row["display_name"] == display_name
            and row["variant"] == variant
        ]
        output.append({
            "dataset": dataset,
            "display_name": display_name,
            "variant": variant,
            "n_bearings": len({row["bearing"] for row in scoped}),
            "n_seeds": len({row["seed"] for row in scoped}),
            **{
                metric: float(np.mean([float(row[metric]) for row in scoped]))
                for metric in metric_names
            },
        })
    return output


def paired_bootstrap(rows, draws, random_seed=20260811):
    comparisons = (
        ("sck_raw", "basic_raw"),
        ("sck_catf", "sck_raw"),
        ("sck_catf", "basic_catf"),
    )
    rng = np.random.default_rng(random_seed)
    output = []
    for dataset in ("XJTU-SY", "PHM2012"):
        scoped = [row for row in rows if row["dataset"] == dataset]
        bearings = sorted({row["bearing"] for row in scoped})
        indices = rng.integers(0, len(bearings), size=(draws, len(bearings)))
        for left, right in comparisons:
            differences = []
            for bearing in bearings:
                left_values = [
                    float(row["RMSE"]) for row in scoped
                    if row["bearing"] == bearing and row["variant"] == left
                ]
                right_values = [
                    float(row["RMSE"]) for row in scoped
                    if row["bearing"] == bearing and row["variant"] == right
                ]
                if not left_values or not right_values:
                    raise ValueError(
                        f"Missing paired rows for {dataset}/{bearing}/{left}/{right}"
                    )
                differences.append(np.mean(left_values) - np.mean(right_values))
            values = np.asarray(differences, dtype=np.float64)
            bootstrap = values[indices].mean(axis=1)
            output.append({
                "dataset": dataset,
                "comparison": f"{left}_minus_{right}",
                "n_bearings": len(bearings),
                "paired_mean_difference": float(values.mean()),
                "ci95_lower": float(np.quantile(bootstrap, 0.025)),
                "ci95_upper": float(np.quantile(bootstrap, 0.975)),
                "left_improved_bearing_fraction": float(np.mean(values < 0.0)),
            })
    return output


def main():
    args = parser().parse_args()
    datasets = parse_list(args.datasets)
    seeds = [int(value) for value in parse_list(args.seeds)]
    unknown = sorted(set(datasets) - set(DATASETS))
    if unknown:
        raise ValueError(f"Unknown datasets: {unknown}")
    if args.resume_dir:
        session = os.path.abspath(args.resume_dir)
        if not os.path.isdir(session):
            raise FileNotFoundError(session)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        session = os.path.abspath(os.path.join(
            args.output_root, f"confirmation_{timestamp}"
        ))
        os.makedirs(session, exist_ok=False)
    os.makedirs(os.path.join(session, "predictions"), exist_ok=True)
    record_latest_session(args.output_root, session)
    for name in datasets:
        # Provenance record only: candidates come from 10's CANDIDATES, so a
        # missing validation screen session must not abort the confirmation.
        sources = []
        for root in DATASETS[name]["validation_roots"]:
            try:
                sources.append(resolve_latest_session(root, "validation_screen"))
            except FileNotFoundError:
                sources.append(None)
        DATASETS[name]["validation_sources"] = sources
    manifest = {
        "created_at": datetime.now().isoformat(),
        "status": "exploratory_reconfirmation_after_prior_test_inspection",
        "test_sets_previously_inspected": True,
        "candidate_selection_scope": "training_bearings_only",
        "catf_parameter_status": (
            "preexisting_training_domain_protocol_reused_without_"
            "retuning_for_optimized_sck"
        ),
        "datasets": {
            dataset: {
                **{
                    key: value for key, value in DATASETS[dataset].items()
                    if key not in {"features_dir", "validation_roots"}
                },
                "model_kwargs": model_kwargs(dataset),
            }
            for dataset in datasets
        },
        "seeds": seeds,
        "settings": vars(args),
    }
    with open(
        os.path.join(session, "confirmation_manifest.json"),
        "w", encoding="utf-8",
    ) as file:
        json.dump(manifest, file, ensure_ascii=False, indent=2)

    sck_rows = []
    for dataset in datasets:
        for seed in seeds:
            completed = load_completed(session, dataset, seed)
            if completed is not None:
                print(f"Reusing {dataset}, seed={seed}")
                sck_rows.extend(completed)
                continue
            print(f"Running locked optimized SCK: {dataset}, seed={seed}")
            runner = ExperimentRunner(output_root=session)
            results = runner.run_train_once_test_many(
                build_configs(dataset, seed, args)
            )
            spec = DATASETS[dataset]
            for bearing, result in results.items():
                truth = np.asarray(result["true_values"], dtype=np.float32)
                predictions = {
                    "sck_raw": np.asarray(
                        result["raw_predictions"], dtype=np.float32
                    ),
                    "sck_catf": np.asarray(result["predictions"], dtype=np.float32),
                }
                for variant, prediction in predictions.items():
                    path = archive_path(
                        session, dataset, variant, seed, bearing
                    )
                    np.savez_compressed(
                        path,
                        predictions=prediction,
                        true_values=truth,
                        parameters=np.asarray(
                            [result["parameters"]], dtype=np.int64
                        ),
                    )
                    sck_rows.append({
                        "dataset": spec["display_name"],
                        "model": "optimized_sck",
                        "display_name": "Optimized SCK",
                        "variant": variant,
                        "seed": seed,
                        "bearing": bearing,
                        "n_samples": len(truth),
                        "parameters": int(result["parameters"]),
                        **scalar_metrics(
                            prediction,
                            truth,
                            spec["sampling_interval_seconds"],
                        ),
                        "prediction_archive": path,
                    })
            write_csv(os.path.join(session, "sck_bearing_results.partial.csv"), sck_rows)

    summary = aggregate(sck_rows)
    bootstrap = paired_bootstrap(sck_rows, args.bootstrap_draws)
    write_csv(os.path.join(session, "sck_bearing_results.csv"), sck_rows)
    write_csv(os.path.join(session, "sck_summary.csv"), summary)
    write_csv(os.path.join(session, "paired_bootstrap.csv"), bootstrap)
    print("Optimized SCK fixed-split summary")
    for row in summary:
        print(
            f"  {row['dataset']} {row['variant']}: "
            f"RMSE={row['RMSE']:.6f}, MAE={row['MAE']:.6f}, R2={row['R2']:.6f}"
        )
    print("Paired bearing-cluster bootstrap")
    print(json.dumps(bootstrap, ensure_ascii=False, indent=2))
    print(f"Confirmation complete: {session}")
    return session


if __name__ == "__main__":
    main()
