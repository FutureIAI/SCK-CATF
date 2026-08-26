"""Retrain an unconstrained Base Koopman under the final SCK protocol.

The Base model shares the encoder, decoder, latent dimension, training split,
validation rule, random seeds, and optimization budget used by the final SCK.
It disables the scaled-orthogonal/spectral regularizer and contains no
finite-step semigroup-consistency loss or CATF post-processing.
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
from experiments.screen_utils import record_latest_session
from experiments.split_protocol import get_joint_train_test_split

scalar_metrics = importlib.import_module("11_SCK_Confirmation").scalar_metrics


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
        "sampling_interval_seconds": 60.0,
        "allow_excluded": False,
    },
    "phm": {
        "display_name": "PHM2012",
        "features_dir": FEMTO_ST_FEATURES_DIR,
        "seq_len": 15,
        "train_bearings": list(FEMTO_ST_TRAIN_BEARINGS),
        "test_bearings": list(FEMTO_ST_TEST_BEARINGS),
        "sampling_interval_seconds": 10.0,
        "allow_excluded": True,
    },
}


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
        "--output-root", default="outputs/base_koopman_confirmation"
    )
    result.add_argument("--resume-dir", default=None)
    result.add_argument("--dry-run", action="store_true")
    return result


def model_kwargs() -> dict[str, object]:
    return {
        "koopman_dim": 32,
        "koopman_hidden_dim": 64,
        "koopman_reconstruction_weight": 1.0,
        "koopman_prediction_weight": 1.0,
        "koopman_linearity_weight": 0.0,
        "koopman_target_spectral_radius": 0.95,
    }


def build_configs(dataset: str, seed: int, args) -> list[ExperimentConfig]:
    spec = DATASETS[dataset]
    common = dict(
        train_bearings=list(spec["train_bearings"]),
        window_size=spec["seq_len"],
        model_type="koopman",
        model_kwargs=model_kwargs(),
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
            experiment_name=f"base_koopman_{dataset}_s{seed}_{bearing}",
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
            "koopman_shared_training_*"
        )
        if list(path.glob("model/*/*.pth"))
    )
    if len(matches) > 1:
        raise RuntimeError(f"Multiple completed Base runs below {seed_dir}: {matches}")
    return matches[0] if matches else None


def load_archived_rows(session: Path, dataset: str, seed: int):
    spec = DATASETS[dataset]
    rows = []
    for bearing in spec["test_bearings"]:
        path = session / "predictions" / f"{dataset}_base_s{seed}_{bearing}.npz"
        if not path.is_file():
            return None
        with np.load(path) as archive:
            prediction = archive["predictions"]
            truth = archive["true_values"]
            parameters = int(archive["parameters"].reshape(-1)[0])
        rows.append({
            "dataset": spec["display_name"],
            "model": "base_koopman",
            "display_name": "Base Koopman",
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
    output = []
    for dataset in sorted({str(row["dataset"]) for row in rows}):
        scoped = [row for row in rows if row["dataset"] == dataset]
        output.append({
            "dataset": dataset,
            "display_name": "Base Koopman",
            "n_bearings": len({row["bearing"] for row in scoped}),
            "n_seeds": len({row["seed"] for row in scoped}),
            **{
                metric: float(np.mean([float(row[metric]) for row in scoped]))
                for metric in ("RMSE", "MAE", "R2")
            },
        })
    return output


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
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        session = (ROOT / args.output_root / f"confirmation_{timestamp}").resolve()
        session.mkdir(parents=True, exist_ok=False)
    (session / "predictions").mkdir(exist_ok=True)
    record_latest_session(args.output_root, session)
    manifest = {
        "created_at": datetime.now().isoformat(),
        "comparison_role": "unconstrained_base_koopman",
        "model_kwargs": model_kwargs(),
        "datasets": {name: DATASETS[name] for name in datasets},
        "seeds": seeds,
        "settings": vars(args),
        "checkpoint_runs": {},
    }
    if args.dry_run:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return str(session)

    rows: list[dict[str, object]] = []
    for dataset in datasets:
        manifest["checkpoint_runs"][DATASETS[dataset]["display_name"]] = {}
        for seed in seeds:
            seed_dir = session / f"{dataset}_s{seed}"
            seed_dir.mkdir(exist_ok=True)
            archived = load_archived_rows(session, dataset, seed)
            run_dir = find_run(seed_dir)
            if archived is None:
                print(f"Training Base Koopman: {dataset}, seed={seed}", flush=True)
                runner = ExperimentRunner(output_root=str(seed_dir))
                results = runner.run_train_once_test_many(
                    build_configs(dataset, seed, args)
                )
                run_dir = find_run(seed_dir)
                if run_dir is None:
                    raise RuntimeError(f"Base checkpoint was not written below {seed_dir}")
                spec = DATASETS[dataset]
                archived = []
                for bearing, result in results.items():
                    prediction = np.asarray(result["predictions"], dtype=np.float32)
                    truth = np.asarray(result["true_values"], dtype=np.float32)
                    archive = (
                        session / "predictions"
                        / f"{dataset}_base_s{seed}_{bearing}.npz"
                    )
                    np.savez_compressed(
                        archive,
                        predictions=prediction,
                        true_values=truth,
                        parameters=np.asarray([result["parameters"]], dtype=np.int64),
                    )
                    archived.append({
                        "dataset": spec["display_name"],
                        "model": "base_koopman",
                        "display_name": "Base Koopman",
                        "seed": seed,
                        "bearing": bearing,
                        "n_samples": len(truth),
                        "parameters": int(result["parameters"]),
                        **scalar_metrics(
                            prediction, truth, spec["sampling_interval_seconds"]
                        ),
                        "prediction_archive": str(archive.relative_to(ROOT)),
                    })
            else:
                print(f"Reusing Base Koopman: {dataset}, seed={seed}", flush=True)
            if run_dir is None:
                raise RuntimeError(f"Missing Base checkpoint for {dataset}/seed={seed}")
            manifest["checkpoint_runs"][DATASETS[dataset]["display_name"]][str(seed)] = str(
                run_dir.relative_to(ROOT)
            )
            rows.extend(archived)
            write_csv(session / "base_bearing_results.partial.csv", rows)

    write_csv(session / "base_bearing_results.csv", rows)
    write_csv(session / "base_summary.csv", aggregate(rows))
    (session / "base_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(aggregate(rows), ensure_ascii=False, indent=2))
    print(f"Base Koopman confirmation complete: {session}")
    return str(session)


if __name__ == "__main__":
    main()
