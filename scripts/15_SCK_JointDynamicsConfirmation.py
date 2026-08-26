"""Confirm validation-locked SCK models on the official test bearings.

The selected configurations come exclusively from 14_SCK_JointDynamicsValidation's training-bearing
validation: XJTU-SY uses L=4 and sck_l01_w01; PHM2012 uses L=15 and
sck_l01_w05_latent.  Both use supervised horizons H={1,2,3}.  This script
trains once per dataset/seed, evaluates all official test bearings, archives
raw SCK and CATF predictions, and records checkpoint directories for 12_SCK_DynamicsDiagnostics.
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

scalar_metrics = importlib.import_module("11_SCK_Confirmation").scalar_metrics
CANDIDATES = importlib.import_module(
    "14_SCK_JointDynamicsValidation"
).CANDIDATES


ROOT = Path(__file__).resolve().parents[1]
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
        "candidate": "sck_l01_w01",
        "sampling_interval_seconds": 60.0,
        "catf_beta": 1.0 / 6.0,
        "allow_excluded": False,
    },
    "phm": {
        "display_name": "PHM2012",
        "features_dir": FEMTO_ST_FEATURES_DIR,
        "seq_len": 15,
        "train_bearings": list(FEMTO_ST_TRAIN_BEARINGS),
        "test_bearings": list(FEMTO_ST_TEST_BEARINGS),
        "candidate": "sck_l01_w05_latent",
        "sampling_interval_seconds": 10.0,
        "catf_beta": 0.5,
        "allow_excluded": True,
    },
}
TAU_SECONDS = 270.0
VALIDATION_ROOTS = {
    "xjtu": "outputs/sck_joint_dynamics_validation_xjtu",
    "phm": "outputs/sck_joint_dynamics_validation_phm",
}


def validation_source(dataset: str) -> str:
    """Locate the newest 14_SCK_JointDynamicsValidation joint-validation session for one dataset.

    Falls back to the validation root when no session exists yet so that
    dry runs and manifest building stay side-effect free.
    """

    try:
        return resolve_latest_session(
            VALIDATION_ROOTS[dataset], "joint_validation"
        )
    except FileNotFoundError:
        return VALIDATION_ROOTS[dataset]


def parse_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--datasets", default="xjtu,phm")
    result.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    result.add_argument("--epochs", type=int, default=100)
    result.add_argument("--batch-size", type=int, default=32)
    result.add_argument("--learning-rate", type=float, default=1e-3)
    result.add_argument("--early-stopping-patience", type=int, default=20)
    result.add_argument(
        "--output-root", default="outputs/sck_joint_dynamics_confirmation"
    )
    result.add_argument("--resume-dir", default=None)
    result.add_argument("--dry-run", action="store_true")
    return result


def model_kwargs(dataset: str) -> dict[str, object]:
    spec = DATASETS[dataset]
    values = dict(CANDIDATES[spec["candidate"]]["kwargs"])
    values.update({
        "sck_semigroup_horizons": 3,
        "sck_use_catf": True,
        "sck_catf_decrease_gain": 1.0 - math.exp(
            -spec["sampling_interval_seconds"] / TAU_SECONDS
        ),
        "sck_catf_increase_gain": 0.0,
        "sck_catf_blend_alpha": spec["catf_beta"],
        "sck_catf_initial_anchor": 1.0,
    })
    return values


def build_configs(dataset: str, seed: int, args) -> list[ExperimentConfig]:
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
            experiment_name=f"joint_sck_{dataset}_s{seed}_{bearing}",
            test_bearing=bearing,
            **common,
        )
        for bearing in spec["test_bearings"]
    ]


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def find_run(seed_dir: Path) -> Path | None:
    matches = sorted(
        path for path in (seed_dir / "prediction_results").glob(
            "semigroup_consistent_koopman_shared_training_*"
        )
        if list(path.glob("model/*/*.pth"))
    )
    if len(matches) > 1:
        raise RuntimeError(f"Multiple completed SCK runs below {seed_dir}: {matches}")
    return matches[0] if matches else None


def archive_path(session: Path, dataset: str, variant: str, seed: int, bearing: str):
    return session / "predictions" / f"{dataset}_{variant}_s{seed}_{bearing}.npz"


def load_archived_rows(session: Path, dataset: str, seed: int):
    spec = DATASETS[dataset]
    rows = []
    for bearing in spec["test_bearings"]:
        for variant in ("sck_raw", "sck_catf"):
            path = archive_path(session, dataset, variant, seed, bearing)
            if not path.is_file():
                return None
            with np.load(path) as archive:
                prediction = archive["predictions"]
                truth = archive["true_values"]
                parameters = int(archive["parameters"].reshape(-1)[0])
            rows.append({
                "dataset": spec["display_name"],
                "candidate": spec["candidate"],
                "variant": variant,
                "seed": seed,
                "bearing": bearing,
                "n_samples": len(truth),
                "parameters": parameters,
                **scalar_metrics(
                    prediction, truth, spec["sampling_interval_seconds"]
                ),
                "prediction_archive": str(path.relative_to(ROOT)),
            })
    return rows


def aggregate(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    result = []
    for dataset in sorted({str(row["dataset"]) for row in rows}):
        for variant in ("sck_raw", "sck_catf"):
            scoped = [
                row for row in rows
                if row["dataset"] == dataset and row["variant"] == variant
            ]
            result.append({
                "dataset": dataset,
                "variant": variant,
                "n_bearings": len({row["bearing"] for row in scoped}),
                "n_seeds": len({row["seed"] for row in scoped}),
                **{
                    metric: float(np.mean([float(row[metric]) for row in scoped]))
                    for metric in ("RMSE", "MAE", "R2", "rise_fraction",
                                   "positive_total_variation", "max_rise",
                                   "late_MAE", "threshold_0p2_lag_seconds")
                },
            })
    return result


def main() -> str:
    args = parser().parse_args()
    datasets = parse_list(args.datasets)
    seeds = [int(item) for item in parse_list(args.seeds)]
    unknown = sorted(set(datasets) - set(DATASETS))
    if unknown:
        raise ValueError(f"Unknown datasets: {unknown}")
    if args.resume_dir:
        session = Path(args.resume_dir).resolve()
        if not session.is_dir():
            raise FileNotFoundError(session)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        session = (ROOT / args.output_root / f"confirmation_{stamp}").resolve()
        session.mkdir(parents=True, exist_ok=False)
    (session / "predictions").mkdir(exist_ok=True)
    record_latest_session(args.output_root, session)
    manifest = {
        "created_at": datetime.now().isoformat(),
        "status": "exploratory_reconfirmation_after_prior_test_inspection",
        "test_sets_previously_inspected": True,
        "candidate_selection_scope": "training_bearings_only",
        "fixed_horizons": [1, 2, 3],
        "datasets": {
            name: {
                **{key: value for key, value in DATASETS[name].items()
                   if key != "features_dir"},
                "model_kwargs": model_kwargs(name),
                "validation_source": validation_source(name),
            }
            for name in datasets
        },
        "seeds": seeds,
        "settings": vars(args),
        "checkpoint_runs": {},
    }
    if args.dry_run:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return str(session)

    rows: list[dict[str, object]] = []
    for dataset in datasets:
        display = DATASETS[dataset]["display_name"]
        manifest["checkpoint_runs"][display] = {}
        for seed in seeds:
            seed_dir = session / f"{dataset}_s{seed}"
            seed_dir.mkdir(exist_ok=True)
            archived = load_archived_rows(session, dataset, seed)
            run_dir = find_run(seed_dir)
            if archived is None:
                print(f"Training locked SCK: {dataset}, seed={seed}", flush=True)
                runner = ExperimentRunner(output_root=str(seed_dir))
                results = runner.run_train_once_test_many(
                    build_configs(dataset, seed, args)
                )
                run_dir = find_run(seed_dir)
                if run_dir is None:
                    raise RuntimeError(f"Missing SCK checkpoint below {seed_dir}")
                archived = []
                spec = DATASETS[dataset]
                for bearing, output in results.items():
                    truth = np.asarray(output["true_values"], dtype=np.float32)
                    predictions = {
                        "sck_raw": np.asarray(output["raw_predictions"], dtype=np.float32),
                        "sck_catf": np.asarray(output["predictions"], dtype=np.float32),
                    }
                    for variant, prediction in predictions.items():
                        path = archive_path(session, dataset, variant, seed, bearing)
                        np.savez_compressed(
                            path,
                            predictions=prediction,
                            true_values=truth,
                            parameters=np.asarray([output["parameters"]], dtype=np.int64),
                        )
                        archived.append({
                            "dataset": display,
                            "candidate": spec["candidate"],
                            "variant": variant,
                            "seed": seed,
                            "bearing": bearing,
                            "n_samples": len(truth),
                            "parameters": int(output["parameters"]),
                            **scalar_metrics(
                                prediction, truth,
                                spec["sampling_interval_seconds"],
                            ),
                            "prediction_archive": str(path.relative_to(ROOT)),
                        })
            else:
                print(f"Reusing locked SCK: {dataset}, seed={seed}", flush=True)
            if run_dir is None:
                raise RuntimeError(f"Missing SCK checkpoint for {dataset}/seed={seed}")
            manifest["checkpoint_runs"][display][str(seed)] = str(
                run_dir.relative_to(ROOT)
            )
            rows.extend(archived)
            write_csv(session / "sck_bearing_results.partial.csv", rows)

    write_csv(session / "sck_bearing_results.csv", rows)
    write_csv(session / "sck_summary.csv", aggregate(rows))
    (session / "sck_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(aggregate(rows), ensure_ascii=False, indent=2))
    print(f"Locked SCK confirmation complete: {session}")
    return str(session)


if __name__ == "__main__":
    main()
