"""Training-bearing-only joint RUL and h=1,...,3 SCK validation.

The screen uses the fixed paper windows (XJTU-SY L=4; PHM2012 L=15), two
condition-stratified bearing folds, and never loads the official test
bearings.  Candidates are compared with an unconstrained Base Koopman using
both endpoint RUL RMSE and held-out multistep latent/decoded/RUL rollout
NRMSE.  The script is intended for validation-only model selection; the
selected configuration must subsequently be locked and retrained on the full
training-bearing set before external test evaluation.
"""

from __future__ import annotations

import os
import sys

# Expose the repository root so that the configs / models / trainers /
# experiments packages resolve when the script runs from any directory.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import importlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from configs import ExperimentConfig
from experiments import ExperimentRunner
from experiments.screen_utils import record_latest_session

DATASETS = importlib.import_module("10_SCK_ValidationScreen").DATASETS
_diagnostics = importlib.import_module("12_SCK_DynamicsDiagnostics")
analyze_bearing = _diagnostics.analyze_bearing
load_bearing = _diagnostics.load_bearing
load_model = _diagnostics.load_model


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEEDS = (42,)
HORIZONS = (1, 2, 3)


def base_kwargs() -> dict[str, object]:
    return {
        "koopman_dim": 32,
        "koopman_hidden_dim": 64,
        "koopman_reconstruction_weight": 1.0,
        "koopman_prediction_weight": 1.0,
        "koopman_linearity_weight": 0.0,
        "koopman_target_spectral_radius": 0.95,
    }


def sck_kwargs(
    semigroup_weight: float,
    linearity_weight: float,
    *,
    readout: str = "terminal",
    consensus_decay: float = 0.75,
) -> dict[str, object]:
    values = base_kwargs()
    values.update({
        "koopman_linearity_weight": float(linearity_weight),
        "sck_semigroup_horizons": 3,
        "sck_semigroup_loss_weight": float(semigroup_weight),
        "sck_horizon_decay": 1.0,
        "sck_warmup_fraction": 0.0,
        "sck_ramp_end_fraction": 0.0,
        "sck_readout_mode": str(readout),
        "sck_consensus_decay": float(consensus_decay),
        "sck_use_catf": False,
    })
    return values


CANDIDATES = {
    "base": {"model_type": "koopman", "kwargs": base_kwargs()},
    "sck_l0_w0005": {
        "model_type": "semigroup_consistent_koopman",
        "kwargs": sck_kwargs(0.0005, 0.0),
    },
    "sck_l0_w005": {
        "model_type": "semigroup_consistent_koopman",
        "kwargs": sck_kwargs(0.05, 0.0),
    },
    "sck_l0_w01": {
        "model_type": "semigroup_consistent_koopman",
        "kwargs": sck_kwargs(0.1, 0.0),
    },
    "sck_l0_w05": {
        "model_type": "semigroup_consistent_koopman",
        "kwargs": sck_kwargs(0.5, 0.0),
    },
    "sck_l0_w1": {
        "model_type": "semigroup_consistent_koopman",
        "kwargs": sck_kwargs(1.0, 0.0),
    },
    "sck_l001_w005": {
        "model_type": "semigroup_consistent_koopman",
        "kwargs": sck_kwargs(0.05, 0.01),
    },
    "sck_l001_w01": {
        "model_type": "semigroup_consistent_koopman",
        "kwargs": sck_kwargs(0.1, 0.01),
    },
    "sck_l001_w05": {
        "model_type": "semigroup_consistent_koopman",
        "kwargs": sck_kwargs(0.5, 0.01),
    },
    "sck_l01_w005": {
        "model_type": "semigroup_consistent_koopman",
        "kwargs": sck_kwargs(0.05, 0.1),
    },
    "sck_l01_w01": {
        "model_type": "semigroup_consistent_koopman",
        "kwargs": sck_kwargs(0.1, 0.1),
    },
    "sck_l01_w05": {
        "model_type": "semigroup_consistent_koopman",
        "kwargs": sck_kwargs(0.5, 0.1),
    },
    "sck_l1_w0005": {
        "model_type": "semigroup_consistent_koopman",
        "kwargs": sck_kwargs(0.0005, 1.0),
    },
    "sck_l0_w01_latent": {
        "model_type": "semigroup_consistent_koopman",
        "kwargs": sck_kwargs(0.1, 0.0, readout="latent_consensus"),
    },
    "sck_l0_w05_latent": {
        "model_type": "semigroup_consistent_koopman",
        "kwargs": sck_kwargs(0.5, 0.0, readout="latent_consensus"),
    },
    "sck_l01_w01_latent": {
        "model_type": "semigroup_consistent_koopman",
        "kwargs": sck_kwargs(0.1, 0.1, readout="latent_consensus"),
    },
    "sck_l01_w05_latent": {
        "model_type": "semigroup_consistent_koopman",
        "kwargs": sck_kwargs(0.5, 0.1, readout="latent_consensus"),
    },
    "sck_l1_w0005_latent": {
        "model_type": "semigroup_consistent_koopman",
        "kwargs": sck_kwargs(0.0005, 1.0, readout="latent_consensus"),
    },
}


def parse_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default="xjtu")
    parser.add_argument("--candidates", default=",".join(CANDIDATES))
    parser.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--early-stopping-patience", type=int, default=12)
    parser.add_argument(
        "--output-root", default="outputs/sck_joint_dynamics_validation"
    )
    parser.add_argument("--resume-dir", default=None)
    return parser.parse_args()


def scalar_metrics(prediction, truth) -> dict[str, float]:
    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1)
    truth = np.asarray(truth, dtype=np.float64).reshape(-1)
    error = prediction - truth
    return {
        "RUL_RMSE": float(np.sqrt(np.mean(error**2))),
        "RUL_MAE": float(np.mean(np.abs(error))),
    }


def build_configs(
    dataset: str,
    candidate: str,
    fold_name: str,
    seed: int,
    args: argparse.Namespace,
) -> list[ExperimentConfig]:
    spec = DATASETS[dataset]
    fold = spec["folds"][fold_name]
    candidate_spec = CANDIDATES[candidate]
    common = dict(
        train_bearings=list(fold["train"]),
        window_size=int(spec["seq_len"]),
        model_type=str(candidate_spec["model_type"]),
        model_kwargs=dict(candidate_spec["kwargs"]),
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
        validation_gap=int(spec["seq_len"]) - 1,
        val_ratio=0.10,
        balanced_sampling=True,
        condition_balanced_sampling=True,
        allow_excluded_training_bearings=bool(spec["allow_excluded"]),
        allow_excluded_evaluation_bearings=bool(spec["allow_excluded"]),
    )
    return [
        ExperimentConfig(
            experiment_name=(
                f"{dataset}_joint_{candidate}_{fold_name}_s{seed}_{bearing}"
            ),
            test_bearing=bearing,
            **common,
        )
        for bearing in fold["validation"]
    ]


def archive_path(
    session: Path,
    dataset: str,
    candidate: str,
    fold_name: str,
    seed: int,
    bearing: str,
) -> Path:
    return (
        session / "records"
        / f"{dataset}_{candidate}_{fold_name}_s{seed}_{bearing}.json"
    )


def load_completed(
    session: Path,
    dataset: str,
    candidate: str,
    fold_name: str,
    seed: int,
) -> list[dict[str, object]] | None:
    rows = []
    for bearing in DATASETS[dataset]["folds"][fold_name]["validation"]:
        path = archive_path(
            session, dataset, candidate, fold_name, seed, bearing
        )
        if not path.is_file():
            return None
        rows.append(json.loads(path.read_text(encoding="utf-8")))
    return rows


def evaluate_dynamics(
    runner: ExperimentRunner,
    dataset: str,
    bearing: str,
    checkpoint_path: str,
    device: torch.device,
    batch_size: int,
) -> dict[str, float]:
    display_name = DATASETS[dataset]["display_name"]
    window = int(DATASETS[dataset]["seq_len"])
    model, _ = load_model(Path(checkpoint_path), window, device)
    features, labels = load_bearing(
        runner, display_name, bearing, window
    )
    dynamics = analyze_bearing(
        model, features, labels, device, batch_size=256, max_horizon=3
    )
    output = {}
    for horizon in HORIZONS:
        for space in ("latent", "decoded", "rul"):
            for metric in ("RMSE", "NRMSE"):
                output[f"h{horizon}_{space}_{metric}"] = float(
                    dynamics[horizon][space][metric]
                )
    return output


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    horizon_columns = {
        space: [f"h{h}_{space}_NRMSE" for h in HORIZONS]
        for space in ("latent", "decoded", "rul")
    }
    for space, columns in horizon_columns.items():
        frame[f"{space}_iNRMSE"] = frame[columns].mean(axis=1)
    grouped = frame.groupby(["dataset", "candidate"], as_index=False).agg(
        n_fold_seed_bearings=("bearing", "size"),
        RUL_RMSE=("RUL_RMSE", "mean"),
        RUL_MAE=("RUL_MAE", "mean"),
        latent_iNRMSE=("latent_iNRMSE", "mean"),
        decoded_iNRMSE=("decoded_iNRMSE", "mean"),
        rollout_rul_iNRMSE=("rul_iNRMSE", "mean"),
        **{
            f"h{h}_{space}_NRMSE": (f"h{h}_{space}_NRMSE", "mean")
            for h in HORIZONS
            for space in ("latent", "decoded", "rul")
        },
    )
    rows = []
    for dataset, dataset_frame in grouped.groupby("dataset", sort=False):
        base = dataset_frame.loc[dataset_frame["candidate"] == "base"]
        if len(base) != 1:
            raise RuntimeError(f"Expected one Base row for {dataset}")
        base = base.iloc[0]
        for _, row in dataset_frame.iterrows():
            item = row.to_dict()
            for metric in (
                "RUL_RMSE", "latent_iNRMSE", "decoded_iNRMSE",
                "rollout_rul_iNRMSE",
            ):
                item[f"{metric}_improvement_pct"] = 100.0 * (
                    float(base[metric]) - float(row[metric])
                ) / float(base[metric])
            horizon_improvements = []
            for h in HORIZONS:
                for space in ("latent", "decoded", "rul"):
                    metric = f"h{h}_{space}_NRMSE"
                    improvement = 100.0 * (
                        float(base[metric]) - float(row[metric])
                    ) / float(base[metric])
                    item[f"{metric}_improvement_pct"] = improvement
                    horizon_improvements.append(improvement)
            item["minimum_horizon_improvement_pct"] = float(
                min(horizon_improvements)
            )
            primary = [
                item["RUL_RMSE_improvement_pct"],
                item["latent_iNRMSE_improvement_pct"],
                item["decoded_iNRMSE_improvement_pct"],
                item["rollout_rul_iNRMSE_improvement_pct"],
            ]
            item["minimum_primary_improvement_pct"] = float(min(primary))
            item["mean_primary_improvement_pct"] = float(np.mean(primary))
            rows.append(item)
    output = pd.DataFrame(rows)
    output["eligible_all_primary"] = (
        output["minimum_primary_improvement_pct"] > 0.0
    ) & (output["candidate"] != "base")
    output = output.sort_values(
        ["dataset", "eligible_all_primary", "minimum_primary_improvement_pct",
         "mean_primary_improvement_pct"],
        ascending=[True, False, False, False],
    ).reset_index(drop=True)
    output["rank"] = output.groupby("dataset").cumcount() + 1
    return output


def main() -> str:
    args = parse_args()
    datasets = parse_list(args.datasets)
    candidates = parse_list(args.candidates)
    seeds = [int(item) for item in parse_list(args.seeds)]
    unknown_datasets = sorted(set(datasets) - set(DATASETS))
    unknown_candidates = sorted(set(candidates) - set(CANDIDATES))
    if unknown_datasets or unknown_candidates:
        raise ValueError(
            f"Unknown datasets={unknown_datasets}, candidates={unknown_candidates}"
        )
    if "base" not in candidates:
        raise ValueError("The unconstrained Base candidate is required")
    if args.resume_dir:
        session = Path(args.resume_dir).resolve()
        if not session.is_dir():
            raise FileNotFoundError(session)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        session = (
            ROOT / args.output_root / f"joint_validation_{timestamp}"
        ).resolve()
        session.mkdir(parents=True, exist_ok=False)
    (session / "records").mkdir(exist_ok=True)
    record_latest_session(args.output_root, session)
    manifest = {
        "created_at": datetime.now().isoformat(),
        "protocol": "training-bearing-only two-fold joint RUL and h=1..3 dynamics",
        "official_test_bearings_used": False,
        "windows": {
            name: int(DATASETS[name]["seq_len"]) for name in datasets
        },
        "horizons": list(HORIZONS),
        "datasets": {
            name: {"folds": DATASETS[name]["folds"]} for name in datasets
        },
        "candidates": {name: CANDIDATES[name] for name in candidates},
        "seeds": seeds,
        "settings": vars(args),
    }
    (session / "validation_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows: list[dict[str, object]] = []
    for dataset in datasets:
        for candidate in candidates:
            for fold_name in DATASETS[dataset]["folds"]:
                for seed in seeds:
                    completed = load_completed(
                        session, dataset, candidate, fold_name, seed
                    )
                    if completed is not None:
                        print(
                            f"Reusing {dataset}/{candidate}/{fold_name}/seed={seed}",
                            flush=True,
                        )
                        rows.extend(completed)
                        continue
                    print(
                        f"Running {dataset}/{candidate}/{fold_name}/seed={seed}",
                        flush=True,
                    )
                    runner = ExperimentRunner(output_root=str(session))
                    results = runner.run_train_once_test_many(
                        build_configs(
                            dataset, candidate, fold_name, seed, args
                        )
                    )
                    for bearing, result in results.items():
                        prediction = np.asarray(
                            result["raw_predictions"], dtype=np.float32
                        )
                        truth = np.asarray(result["true_values"], dtype=np.float32)
                        row = {
                            "dataset": dataset,
                            "candidate": candidate,
                            "fold": fold_name,
                            "seed": seed,
                            "condition": DATASETS[dataset]["conditions"][bearing],
                            "bearing": bearing,
                            "n_samples": len(truth),
                            "parameters": int(result["parameters"]),
                            **scalar_metrics(prediction, truth),
                            **evaluate_dynamics(
                                runner,
                                dataset,
                                bearing,
                                str(result["model_path"]),
                                device,
                                args.batch_size,
                            ),
                            "checkpoint": os.path.relpath(
                                str(result["model_path"]), ROOT
                            ),
                        }
                        archive = archive_path(
                            session, dataset, candidate, fold_name, seed, bearing
                        )
                        archive.write_text(
                            json.dumps(row, ensure_ascii=False, indent=2),
                            encoding="utf-8",
                        )
                        rows.append(row)
                    pd.DataFrame(rows).to_csv(
                        session / "bearing_results.partial.csv", index=False
                    )
    frame = pd.DataFrame(rows)
    frame.to_csv(session / "bearing_results.csv", index=False)
    summary = summarize(frame)
    summary.to_csv(session / "candidate_summary.csv", index=False)
    selections = {}
    for dataset in datasets:
        scoped = summary[
            (summary["dataset"] == dataset)
            & (summary["candidate"] != "base")
        ]
        selections[dataset] = scoped.iloc[0].to_dict()
    (session / "validation_selection.json").write_text(
        json.dumps(selections, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\nJoint validation ranking", flush=True)
    print(
        summary[[
            "dataset", "candidate", "RUL_RMSE_improvement_pct",
            "latent_iNRMSE_improvement_pct",
            "decoded_iNRMSE_improvement_pct",
            "rollout_rul_iNRMSE_improvement_pct",
            "minimum_primary_improvement_pct", "eligible_all_primary", "rank",
        ]].to_string(index=False),
        flush=True,
    )
    print(f"Joint validation complete: {session}", flush=True)
    return str(session)


if __name__ == "__main__":
    main()
