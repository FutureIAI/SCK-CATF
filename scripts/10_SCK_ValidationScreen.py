"""Training-bearing-only optimization of Basic-compatible SCK.

Each dataset uses two condition-stratified outer folds.  One bearing per
condition trains the model and the paired bearing per condition scores the
candidate.  Official test bearings are never loaded by this script.  A phase-
blocked split inside the outer training bearings remains responsible for
checkpoint selection and early stopping.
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
from datetime import datetime

import numpy as np

from configs import ExperimentConfig, FEMTO_ST_FEATURES_DIR, XJTU_SY_FEATURES_DIR
from experiments import ExperimentRunner
from experiments.screen_utils import record_latest_session


SEEDS = (42, 103, 2023)
DATASETS = {
    "xjtu": {
        "display_name": "XJTU-SY",
        "features_dir": XJTU_SY_FEATURES_DIR,
        "seq_len": 4,
        "folds": {
            "fold_a": {
                "train": ["Bearing1_2", "Bearing2_2", "Bearing3_3"],
                "validation": ["Bearing1_1", "Bearing2_1", "Bearing3_1"],
            },
            "fold_b": {
                "train": ["Bearing1_1", "Bearing2_1", "Bearing3_1"],
                "validation": ["Bearing1_2", "Bearing2_2", "Bearing3_3"],
            },
        },
        "conditions": {
            "Bearing1_1": "35Hz12kN",
            "Bearing1_2": "35Hz12kN",
            "Bearing2_1": "37.5Hz11kN",
            "Bearing2_2": "37.5Hz11kN",
            "Bearing3_1": "40Hz10kN",
            "Bearing3_3": "40Hz10kN",
        },
        "external_test_bearings": [
            "Bearing1_3", "Bearing1_4", "Bearing1_5",
            "Bearing2_3", "Bearing2_4", "Bearing2_5",
            "Bearing3_4", "Bearing3_5",
        ],
        "allow_excluded": False,
    },
    "phm": {
        "display_name": "PHM2012",
        "features_dir": FEMTO_ST_FEATURES_DIR,
        "seq_len": 15,
        "folds": {
            "fold_a": {
                "train": ["Bearing1_2", "Bearing2_2", "Bearing3_2"],
                "validation": ["Bearing1_1", "Bearing2_1", "Bearing3_1"],
            },
            "fold_b": {
                "train": ["Bearing1_1", "Bearing2_1", "Bearing3_1"],
                "validation": ["Bearing1_2", "Bearing2_2", "Bearing3_2"],
            },
        },
        "conditions": {
            "Bearing1_1": "1800rpm4000N",
            "Bearing1_2": "1800rpm4000N",
            "Bearing2_1": "1650rpm4200N",
            "Bearing2_2": "1650rpm4200N",
            "Bearing3_1": "1500rpm5000N",
            "Bearing3_2": "1500rpm5000N",
        },
        "external_test_bearings": [
            "Bearing1_3", "Bearing1_4", "Bearing1_5", "Bearing1_6", "Bearing1_7",
            "Bearing2_3", "Bearing2_4", "Bearing2_5", "Bearing2_6", "Bearing2_7",
            "Bearing3_3",
        ],
        "allow_excluded": True,
    },
}


def candidate(
    weight, *, decay=1.0, linearity=1.0, warmup=0.0, ramp_end=0.0,
    readout="terminal", consensus_decay=0.5,
):
    return {
        "koopman_dim": 32,
        "koopman_hidden_dim": 64,
        "koopman_reconstruction_weight": 1.0,
        "koopman_prediction_weight": 1.0,
        "koopman_linearity_weight": float(linearity),
        "koopman_target_spectral_radius": 0.95,
        "sck_semigroup_horizons": 3,
        "sck_semigroup_loss_weight": float(weight),
        "sck_horizon_decay": float(decay),
        "sck_warmup_fraction": float(warmup),
        "sck_ramp_end_fraction": float(ramp_end),
        "sck_readout_mode": str(readout),
        "sck_consensus_decay": float(consensus_decay),
        "sck_use_catf": False,
    }


CANDIDATES = {
    "control_w0": candidate(0.0),
    "sck_w001": candidate(0.01),
    "sck_w0025": candidate(0.025),
    "sck_w005": candidate(0.05),
    "sck_w01": candidate(0.1),
    "sck_w025": candidate(0.25),
    "sck_w05": candidate(0.5),
    "sck_w1": candidate(1.0),
    "sck_w01_decay05": candidate(0.1, decay=0.5),
    "sck_w025_decay05": candidate(0.25, decay=0.5),
    "sck_w01_lowortho": candidate(0.1, linearity=0.1),
    "sck_w025_lowortho": candidate(0.25, linearity=0.1),
    "sck_w0001": candidate(0.0001),
    "sck_w0005": candidate(0.0005),
    "sck_w001_tiny": candidate(0.001),
    "sck_w0001_warm": candidate(0.0001, warmup=0.20, ramp_end=0.60),
    "sck_w00025_warm": candidate(0.00025, warmup=0.20, ramp_end=0.60),
    "sck_w0005_warm": candidate(0.0005, warmup=0.20, ramp_end=0.60),
    "sck_w001_warm": candidate(0.001, warmup=0.20, ramp_end=0.60),
    "sck_w0025_warm": candidate(0.0025, warmup=0.20, ramp_end=0.60),
    "sck_w005_warm": candidate(0.005, warmup=0.20, ramp_end=0.60),
    "sck_w01_warm": candidate(0.01, warmup=0.20, ramp_end=0.60),
    "sck_latent_d025": candidate(
        0.0005, readout="latent_consensus", consensus_decay=0.25
    ),
    "sck_latent_d05": candidate(
        0.0005, readout="latent_consensus", consensus_decay=0.50
    ),
    "sck_latent_d075": candidate(
        0.0005, readout="latent_consensus", consensus_decay=0.75
    ),
    "sck_latent_d09": candidate(
        0.0005, readout="latent_consensus", consensus_decay=0.90
    ),
    "sck_pred_d025": candidate(
        0.0005, readout="prediction_consensus", consensus_decay=0.25
    ),
    "sck_pred_d05": candidate(
        0.0005, readout="prediction_consensus", consensus_decay=0.50
    ),
    "sck_pred_d075": candidate(
        0.0005, readout="prediction_consensus", consensus_decay=0.75
    ),
    "sck_pred_d09": candidate(
        0.0005, readout="prediction_consensus", consensus_decay=0.90
    ),
}


def parse_list(value):
    return [item.strip() for item in value.split(",") if item.strip()]


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--datasets", default="xjtu,phm")
    result.add_argument("--candidates", default=",".join(CANDIDATES))
    result.add_argument("--seeds", default="42")
    result.add_argument("--epochs", type=int, default=60)
    result.add_argument("--batch-size", type=int, default=32)
    result.add_argument("--learning-rate", type=float, default=1e-3)
    result.add_argument("--early-stopping-patience", type=int, default=12)
    result.add_argument(
        "--output-root", default="outputs/sck_basic_compatible_optimization"
    )
    result.add_argument("--resume-dir", default=None)
    return result


def metrics(prediction, truth):
    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1)
    truth = np.asarray(truth, dtype=np.float64).reshape(-1)
    error = prediction - truth
    denominator = float(np.sum((truth - np.mean(truth)) ** 2))
    return {
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "MAE": float(np.mean(np.abs(error))),
        "R2": (
            float(1.0 - np.sum(error**2) / denominator)
            if denominator > 0.0 else float("nan")
        ),
    }


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def archive_path(session, dataset, name, fold_name, seed, bearing):
    return os.path.join(
        session, "predictions",
        f"{dataset}_{name}_{fold_name}_s{seed}_{bearing}.npz",
    )


def build_configs(dataset, name, fold_name, seed, args):
    spec = DATASETS[dataset]
    fold = spec["folds"][fold_name]
    common = dict(
        train_bearings=list(fold["train"]),
        window_size=spec["seq_len"],
        model_type="semigroup_consistent_koopman",
        model_kwargs=dict(CANDIDATES[name]),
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
            experiment_name=(
                f"{dataset}_sck_opt_{name}_{fold_name}_s{seed}_{bearing}"
            ),
            test_bearing=bearing,
            **common,
        )
        for bearing in fold["validation"]
    ]


def load_completed(session, dataset, name, fold_name, seed):
    spec = DATASETS[dataset]
    rows = []
    for bearing in spec["folds"][fold_name]["validation"]:
        path = archive_path(session, dataset, name, fold_name, seed, bearing)
        if not os.path.isfile(path):
            return None
        with np.load(path) as archive:
            prediction = archive["predictions"]
            truth = archive["true_values"]
            parameters = int(archive["parameters"].reshape(-1)[0])
        rows.append({
            "dataset": dataset,
            "candidate": name,
            "fold": fold_name,
            "seed": seed,
            "condition": spec["conditions"][bearing],
            "bearing": bearing,
            "n_samples": len(truth),
            "parameters": parameters,
            **metrics(prediction, truth),
            "prediction_archive": path,
        })
    return rows


def summarize(session, rows, datasets, candidates, seeds):
    replicate_rows = []
    for dataset in datasets:
        for name in candidates:
            for fold_name in DATASETS[dataset]["folds"]:
                for seed in seeds:
                    scoped = [
                        row for row in rows
                        if row["dataset"] == dataset
                        and row["candidate"] == name
                        and row["fold"] == fold_name
                        and row["seed"] == seed
                    ]
                    if not scoped:
                        continue
                    replicate_rows.append({
                        "dataset": dataset,
                        "candidate": name,
                        "fold": fold_name,
                        "seed": seed,
                        "n_bearings": len(scoped),
                        "parameters": scoped[0]["parameters"],
                        "macro_RMSE": float(np.mean([x["RMSE"] for x in scoped])),
                        "macro_MAE": float(np.mean([x["MAE"] for x in scoped])),
                        "macro_R2": float(np.mean([x["R2"] for x in scoped])),
                    })
    summary = []
    for dataset in datasets:
        control = [
            row["macro_RMSE"] for row in replicate_rows
            if row["dataset"] == dataset and row["candidate"] == "control_w0"
        ]
        control_mean = float(np.mean(control)) if control else float("nan")
        for name in candidates:
            scoped = [
                row for row in replicate_rows
                if row["dataset"] == dataset and row["candidate"] == name
            ]
            if not scoped:
                continue
            values = [row["macro_RMSE"] for row in scoped]
            mean = float(np.mean(values))
            summary.append({
                "dataset": dataset,
                "candidate": name,
                "n_fold_seed_replicates": len(scoped),
                "parameters": scoped[0]["parameters"],
                "macro_RMSE_mean": mean,
                "macro_RMSE_std": (
                    float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
                ),
                "macro_MAE_mean": float(np.mean([x["macro_MAE"] for x in scoped])),
                "macro_R2_mean": float(np.mean([x["macro_R2"] for x in scoped])),
                "RMSE_change_vs_control_pct": 100.0 * (
                    mean - control_mean
                ) / control_mean,
                "semigroup_weight": CANDIDATES[name]["sck_semigroup_loss_weight"],
                "horizon_decay": CANDIDATES[name]["sck_horizon_decay"],
                "linearity_weight": CANDIDATES[name]["koopman_linearity_weight"],
                "warmup_fraction": CANDIDATES[name]["sck_warmup_fraction"],
                "ramp_end_fraction": CANDIDATES[name]["sck_ramp_end_fraction"],
                "readout_mode": CANDIDATES[name]["sck_readout_mode"],
                "consensus_decay": CANDIDATES[name]["sck_consensus_decay"],
            })
    for dataset in datasets:
        ranked = sorted(
            [row for row in summary if row["dataset"] == dataset],
            key=lambda row: row["macro_RMSE_mean"],
        )
        for rank, row in enumerate(ranked, start=1):
            row["rank"] = rank
    summary.sort(key=lambda row: (row["dataset"], row["rank"]))
    write_csv(os.path.join(session, "bearing_results.csv"), rows)
    write_csv(os.path.join(session, "fold_seed_results.csv"), replicate_rows)
    write_csv(os.path.join(session, "candidate_summary.csv"), summary)
    selection = {}
    for dataset in datasets:
        positive = [
            row for row in summary
            if row["dataset"] == dataset and row["semigroup_weight"] > 0.0
        ]
        selection[dataset] = min(positive, key=lambda row: row["macro_RMSE_mean"])
    with open(
        os.path.join(session, "validation_selection.json"),
        "w", encoding="utf-8",
    ) as file:
        json.dump(selection, file, ensure_ascii=False, indent=2)
    return summary, selection


def main():
    args = parser().parse_args()
    datasets = parse_list(args.datasets)
    candidates = parse_list(args.candidates)
    seeds = [int(value) for value in parse_list(args.seeds)]
    unknown_datasets = sorted(set(datasets) - set(DATASETS))
    unknown_candidates = sorted(set(candidates) - set(CANDIDATES))
    if unknown_datasets or unknown_candidates:
        raise ValueError(
            f"Unknown datasets={unknown_datasets}, candidates={unknown_candidates}"
        )
    if "control_w0" not in candidates:
        raise ValueError("control_w0 is required for the paired control")
    if args.resume_dir:
        session = os.path.abspath(args.resume_dir)
        if not os.path.isdir(session):
            raise FileNotFoundError(session)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        session = os.path.abspath(os.path.join(
            args.output_root, f"validation_screen_{timestamp}"
        ))
        os.makedirs(session, exist_ok=False)
    os.makedirs(os.path.join(session, "predictions"), exist_ok=True)
    record_latest_session(args.output_root, session)
    manifest = {
        "created_at": datetime.now().isoformat(),
        "protocol": "training-bearing-only two-fold condition-stratified screen",
        "official_test_bearings_used": False,
        "datasets": {
            name: {
                "display_name": DATASETS[name]["display_name"],
                "seq_len": DATASETS[name]["seq_len"],
                "folds": DATASETS[name]["folds"],
                "external_test_bearings": DATASETS[name]["external_test_bearings"],
            }
            for name in datasets
        },
        "candidates": {name: CANDIDATES[name] for name in candidates},
        "seeds": seeds,
        "settings": vars(args),
    }
    with open(
        os.path.join(session, "validation_manifest.json"),
        "w", encoding="utf-8",
    ) as file:
        json.dump(manifest, file, ensure_ascii=False, indent=2)

    rows = []
    for dataset in datasets:
        for name in candidates:
            for fold_name in DATASETS[dataset]["folds"]:
                for seed in seeds:
                    completed = load_completed(
                        session, dataset, name, fold_name, seed
                    )
                    if completed is not None:
                        print(
                            f"Reusing {dataset}/{name}/{fold_name}/seed={seed}"
                        )
                        rows.extend(completed)
                        continue
                    print(f"Running {dataset}/{name}/{fold_name}/seed={seed}")
                    runner = ExperimentRunner(output_root=session)
                    results = runner.run_train_once_test_many(
                        build_configs(dataset, name, fold_name, seed, args)
                    )
                    for bearing, result in results.items():
                        prediction = np.asarray(
                            result["raw_predictions"], dtype=np.float32
                        )
                        truth = np.asarray(result["true_values"], dtype=np.float32)
                        path = archive_path(
                            session, dataset, name, fold_name, seed, bearing
                        )
                        np.savez_compressed(
                            path,
                            predictions=prediction,
                            true_values=truth,
                            parameters=np.asarray(
                                [result["parameters"]], dtype=np.int64
                            ),
                        )
                        rows.append({
                            "dataset": dataset,
                            "candidate": name,
                            "fold": fold_name,
                            "seed": seed,
                            "condition": DATASETS[dataset]["conditions"][bearing],
                            "bearing": bearing,
                            "n_samples": len(truth),
                            "parameters": int(result["parameters"]),
                            **metrics(prediction, truth),
                            "prediction_archive": path,
                        })
                    write_csv(os.path.join(session, "bearing_results.partial.csv"), rows)
    summary, selection = summarize(
        session, rows, datasets, candidates, seeds
    )
    print("Validation-only candidate ranking")
    for row in summary:
        print(
            f"  {row['dataset']} #{row['rank']} {row['candidate']}: "
            f"RMSE={row['macro_RMSE_mean']:.6f}, "
            f"delta={row['RMSE_change_vs_control_pct']:+.2f}%"
        )
    print(json.dumps(selection, ensure_ascii=False, indent=2))
    print(f"Validation screen complete: {session}")
    return session


if __name__ == "__main__":
    main()
