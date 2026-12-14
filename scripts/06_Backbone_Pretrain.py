"""Pretrain the contractive Koopman backbone used by RATK.

The backbone is trained with the causal protocol used in the paper:
  - prefix-only causal wavelet features and a train-only scaler;
  - six training bearings and all test bearings of each dataset;
  - phase-blocked training-bearing validation for checkpoint selection;
  - exact contractive generator, finite-step semigroup consistency, health
    consistency, and latent-consensus readout;
  - Adam, 100 epochs, batch size 128, learning rate 1e-3, weight decay 5e-4,
    early stopping patience 20, three seeds (42, 103, 2023).

Each trained checkpoint and its frozen normalization sidecar are copied to
``outputs/backbone/{dataset}_s{seed}/`` for ``scripts/07_RATK.py``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from configs import ExperimentConfig
from configs.ratk_defaults import SEEDS
from experiments import ExperimentRunner
from ratk_backbone import dataset_paths


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default="xjtu,phm")
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--early-stopping-patience", type=int, default=20)
    parser.add_argument("--no-early-stopping", action="store_true")
    parser.add_argument("--output-root", default=str(ROOT / "outputs" / "backbone"))
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def build_configs(dataset: str, seed: int, args) -> list[ExperimentConfig]:
    features_dir, train_bearings, test_bearings, seq_len, _, _ = dataset_paths(dataset)
    spec = json.loads((ROOT / "configs" / "ratk_backbone.json").read_text(encoding="utf-8"))
    common = dict(
        train_bearings=list(train_bearings),
        window_size=seq_len,
        model_type="ratk_backbone",
        model_kwargs=dict(spec["kwargs"]),
        forecast_hold_steps=(2 if seq_len >= 10 else 0),
        condition_channels=False,
        condition_context=False,
        condition_balanced=False,
        condition_mixup=False,
        loss_type="mse",
        train_noise_std=0.0,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        features_dir=features_dir,
        seed=seed,
        model_init_seed=None,
        normalization_mode="train_only",
        baseline_correction="causal_initial_delta",
        baseline_window_count=5,
        label_mode="window_normalized",
        channel_selection="both",
        required_denoising_mode="causal_wavelet",
        early_stopping=not args.no_early_stopping,
        early_stopping_patience=args.early_stopping_patience,
        validation_mode="phase_blocked_window",
        validation_aggregation="macro_bearing",
        validation_gap=seq_len - 1,
        val_ratio=0.10,
        balanced_sampling=True,
        late_sample_weight=0.0,
        allow_excluded_training_bearings=False,
        allow_excluded_evaluation_bearings=False,
    )
    return [
        ExperimentConfig(
            experiment_name=f"ratk_backbone_{dataset}_s{seed}_{bearing}",
            test_bearing=bearing,
            **common,
        )
        for bearing in test_bearings
    ]


def main() -> None:
    args = parse_args()
    datasets = [item.strip() for item in args.datasets.split(",") if item.strip()]
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    out_root = Path(args.output_root)
    for dataset in datasets:
        if dataset not in {"xjtu", "phm"}:
            raise ValueError(f"Unknown dataset: {dataset}")
        for seed in seeds:
            configs = build_configs(dataset, seed, args)
            if args.dry_run:
                print(
                    f"[dry-run] {dataset} seed={seed} "
                    f"train={configs[0].train_bearings} "
                    f"test={[item.test_bearing for item in configs]} "
                    f"epochs={args.epochs} batch={args.batch_size}"
                )
                continue
            run_root = out_root / f"{dataset}_s{seed}_run"
            run_root.mkdir(parents=True, exist_ok=True)
            print(f"\n=== Backbone pretraining: dataset={dataset}, seed={seed} ===", flush=True)
            runner = ExperimentRunner(output_root=str(run_root))
            results = runner.run_train_once_test_many(configs)
            if not results:
                raise RuntimeError("ExperimentRunner returned no results")
            first = next(iter(results.values()))
            seed_dir = out_root / f"{dataset}_s{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(first["model_path"], seed_dir / "backbone_best.pth")
            shutil.copy2(
                first["normalization_state_path"],
                seed_dir / "normalization_state.npz",
            )
            metadata = {
                "dataset": dataset,
                "seed": seed,
                "config": "configs/ratk_backbone.json",
                "checkpoint": str(seed_dir / "backbone_best.pth"),
                "normalization_state": str(seed_dir / "normalization_state.npz"),
                "train_bearings": configs[0].train_bearings,
                "test_bearings": [item.test_bearing for item in configs],
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "learning_rate": args.learning_rate,
                "weight_decay": args.weight_decay,
                "early_stopping_patience": args.early_stopping_patience,
            }
            (seed_dir / "metadata.json").write_text(
                json.dumps(metadata, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            print(f"Saved backbone checkpoint to {seed_dir / 'backbone_best.pth'}", flush=True)


if __name__ == "__main__":
    main()
