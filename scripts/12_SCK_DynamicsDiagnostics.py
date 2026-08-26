"""Checkpoint-only h=1,...,3 diagnostics for the locked Koopman models.

The script compares the exact three-seed unconstrained Base Koopman and SCK
checkpoints used by the manuscript.  Each dataset retains its trained input
window (XJTU-SY L=4; PHM2012 L=15), while the common diagnostic horizon is
limited to the three steps explicitly supervised by SCK.  Statistics first
average seeds within each bearing and then bootstrap bearings as independent
sampling units.
"""

from __future__ import annotations

import os
import sys

# Expose the repository root so that the configs / models / trainers /
# experiments packages resolve when the script runs from any directory.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from configs import (
    ExperimentConfig,
    FEMTO_ST_FEATURES_DIR,
    FEMTO_ST_TEST_BEARINGS,
    ModelConfig,
    XJTU_SY_FEATURES_DIR,
    infer_condition_from_bearing,
    infer_femto_st_group,
)
from experiments import ExperimentRunner
from experiments.screen_utils import resolve_latest_session
from experiments.split_protocol import get_joint_train_test_split
from models import ModelFactory


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 103, 2023)
MODELS = {
    "base_koopman": "Base Koopman",
    "sck": "SCK",
}
_, XJTU_TEST_BEARINGS = get_joint_train_test_split(
    ("bearing1", "bearing2", "bearing3")
)

CHECKPOINT_ROOTS = {
    "base_koopman": "outputs/base_koopman_confirmation",
    "sck": "outputs/sck_joint_dynamics_confirmation",
}
SHARED_TRAINING_PREFIXES = {
    "base_koopman": "koopman_shared_training",
    "sck": "semigroup_consistent_koopman_shared_training",
}
SEED_DIR_PREFIXES = {"XJTU-SY": "xjtu", "PHM2012": "phm"}


def resolve_checkpoint_run(dataset: str, model: str, seed: int) -> str:
    """Locate the newest shared-training run directory for one cell.

    Resolves the newest confirmation session of the corresponding producer
    script and then the newest shared-training directory inside the
    per-seed prediction results.
    """

    session = resolve_latest_session(CHECKPOINT_ROOTS[model], "confirmation_")
    seed_results = os.path.join(
        session, f"{SEED_DIR_PREFIXES[dataset]}_s{seed}", "prediction_results"
    )
    return resolve_latest_session(seed_results, SHARED_TRAINING_PREFIXES[model])

DATASETS = {
    "XJTU-SY": {
        "features_dir": XJTU_SY_FEATURES_DIR,
        "bearings": list(XJTU_TEST_BEARINGS),
        "allow_excluded": False,
        "condition": infer_condition_from_bearing,
        "trained_window": 4,
    },
    "PHM2012": {
        "features_dir": FEMTO_ST_FEATURES_DIR,
        "bearings": list(FEMTO_ST_TEST_BEARINGS),
        "allow_excluded": True,
        "condition": infer_femto_st_group,
        "trained_window": 15,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default="reports/sck_joint_dynamics_h3",
        help="Stable output directory for manuscript source data.",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-horizon", type=int, default=3)
    parser.add_argument("--bootstrap-iterations", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260811)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def long_path(path: Path) -> str:
    absolute = str(path.resolve())
    if os.name == "nt" and not absolute.startswith("\\\\?\\"):
        return "\\\\?\\" + absolute
    return absolute


def find_checkpoint(run: str) -> Path:
    root = ROOT / run
    matches = sorted(root.glob("model/*/*.pth"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one checkpoint below {root}, found {matches}")
    return matches[0]


def load_checkpoint(path: Path) -> dict:
    with open(long_path(path), "rb") as stream:
        return torch.load(stream, map_location="cpu", weights_only=False)


def load_model(path: Path, diagnostic_window: int, device: torch.device):
    checkpoint = load_checkpoint(path)
    saved = dict(checkpoint["model_config"])
    model_type = str(saved["model_type"])
    config = ModelConfig(
        seq_len=diagnostic_window,
        enc_in=int(saved["enc_in"]),
        pred_len=int(saved.get("pred_len", 1)),
        model_type=model_type,
    )
    for key, value in saved.items():
        setattr(config, key, value)
    config.seq_len = diagnostic_window
    model = ModelFactory.create_model(model_type, config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    return model, checkpoint


def data_config(dataset: str, bearing: str, diagnostic_window: int) -> ExperimentConfig:
    spec = DATASETS[dataset]
    return ExperimentConfig(
        experiment_name=f"optimized_dynamics_{dataset}_{bearing}",
        test_bearing=bearing,
        train_bearings=[],
        window_size=diagnostic_window,
        model_type="koopman",
        epochs=1,
        batch_size=256,
        features_dir=str(spec["features_dir"]),
        normalization_mode="per_bearing",
        baseline_correction="causal_initial_delta",
        baseline_window_count=5,
        label_mode="window_normalized",
        channel_selection="both",
        required_denoising_mode="wavelet",
        allow_excluded_training_bearings=bool(spec["allow_excluded"]),
        allow_excluded_evaluation_bearings=bool(spec["allow_excluded"]),
    )


def load_bearing(
    runner: ExperimentRunner,
    dataset: str,
    bearing: str,
    diagnostic_window: int,
) -> tuple[np.ndarray, np.ndarray]:
    config = data_config(dataset, bearing, diagnostic_window)
    record = runner._load_prepared_bearing(bearing, config, "both")
    features = runner._format_test_inputs(
        record["features"], "flattened_dual_channel", config
    )
    return (
        np.asarray(features, dtype=np.float32),
        np.asarray(record["labels"], dtype=np.float32).reshape(-1),
    )


class MomentAccumulator:
    def __init__(self) -> None:
        self.error_sq = 0.0
        self.target_sum = 0.0
        self.target_sq = 0.0
        self.count = 0

    def update(self, prediction: torch.Tensor, target: torch.Tensor) -> None:
        prediction = prediction.detach().double()
        target = target.detach().double()
        self.error_sq += float(torch.sum((prediction - target) ** 2).cpu())
        self.target_sum += float(torch.sum(target).cpu())
        self.target_sq += float(torch.sum(target**2).cpu())
        self.count += int(target.numel())

    def result(self) -> dict[str, float]:
        mse = self.error_sq / max(self.count, 1)
        centered = self.target_sq - self.target_sum**2 / max(self.count, 1)
        variance = centered / max(self.count, 1)
        return {
            "RMSE": float(np.sqrt(mse)),
            "NRMSE": float(np.sqrt(mse / max(variance, 1e-12))),
        }


def analyze_bearing(
    model,
    features: np.ndarray,
    labels: np.ndarray,
    device: torch.device,
    batch_size: int,
    max_horizon: int,
) -> dict[int, dict[str, dict[str, float]]]:
    latent = {h: MomentAccumulator() for h in range(1, max_horizon + 1)}
    decoded = {h: MomentAccumulator() for h in range(1, max_horizon + 1)}
    endpoint_latents = []
    with torch.no_grad():
        for start in range(0, len(features), batch_size):
            data = torch.as_tensor(
                features[start : start + batch_size], dtype=torch.float32
            ).to(device)
            z = model.encoder(data)
            endpoint_latents.append(z[:, -1].detach().cpu())
            for horizon in range(1, max_horizon + 1):
                predicted = model.transition(z[:, :-horizon], steps=horizon)
                latent[horizon].update(predicted, z[:, horizon:])
                decoded[horizon].update(model.decoder(predicted), data[:, horizon:])
    endpoint_latents = torch.cat(endpoint_latents, dim=0).to(device)
    label_tensor = torch.as_tensor(labels, dtype=torch.float32, device=device)
    if len(endpoint_latents) != len(label_tensor):
        raise ValueError(
            "Endpoint latent states and bearing labels must have equal length"
        )
    rul = {}
    with torch.no_grad():
        for horizon in range(1, max_horizon + 1):
            # The model is trained with g(K z_t) -> y_t.  Therefore K^h z_t
            # aligns with the endpoint RUL label y_(t+h-1).
            start_count = len(endpoint_latents) - horizon + 1
            predicted = model.transition(
                endpoint_latents[:start_count], steps=horizon
            )
            prediction = model.rul_head(predicted).reshape(-1)
            target = label_tensor[horizon - 1 :]
            accumulator = MomentAccumulator()
            accumulator.update(prediction, target)
            rul[horizon] = accumulator.result()
    return {
        horizon: {
            "latent": latent[horizon].result(),
            "decoded": decoded[horizon].result(),
            "rul": rul[horizon],
        }
        for horizon in range(1, max_horizon + 1)
    }


def spectrum_records(
    dataset: str,
    model_key: str,
    seed: int,
    model,
    checkpoint: dict,
    checkpoint_path: Path,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    matrix = model.get_koopman_matrix().detach().cpu().double().numpy()
    eigenvalues = np.linalg.eigvals(matrix)
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    target = float(model.target_spectral_radius)
    summary = {
        "dataset": dataset,
        "model": model_key,
        "display_name": MODELS[model_key],
        "seed": seed,
        "best_epoch": int(checkpoint["best_epoch"]),
        "validation_MSE": float(checkpoint["min_test_mse"]),
        "spectral_radius": float(np.max(np.abs(eigenvalues))),
        "spectral_norm": float(singular_values[0]),
        "mean_abs_eigenvalue": float(np.mean(np.abs(eigenvalues))),
        "n_eigenvalues_over_target": int(np.sum(np.abs(eigenvalues) > target)),
        "n_eigenvalues_over_one": int(np.sum(np.abs(eigenvalues) > 1.0)),
        "checkpoint": str(checkpoint_path.relative_to(ROOT)),
    }
    rows = [
        {
            "dataset": dataset,
            "model": model_key,
            "display_name": MODELS[model_key],
            "seed": seed,
            "eigen_index": index,
            "real": float(value.real),
            "imag": float(value.imag),
            "magnitude": float(abs(value)),
        }
        for index, value in enumerate(eigenvalues)
    ]
    return summary, rows


def bootstrap_interval(values: np.ndarray, iterations: int, rng) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.size == 1:
        return float(values[0]), float(values[0])
    indices = rng.randint(0, values.size, size=(iterations, values.size))
    distribution = np.mean(values[indices], axis=1)
    low, high = np.quantile(distribution, (0.025, 0.975))
    return float(low), float(high)


def bearing_first_summary(
    frame: pd.DataFrame,
    values: list[str],
    groups: list[str],
    iterations: int,
    seed: int,
) -> pd.DataFrame:
    bearing_means = frame.groupby([*groups, "bearing"], as_index=False)[values].mean()
    rng = np.random.RandomState(seed)
    rows: list[dict[str, object]] = []
    for keys, group in bearing_means.groupby(groups, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(groups, keys))
        row["n_bearings"] = int(group["bearing"].nunique())
        for value in values:
            observations = group[value].to_numpy(dtype=np.float64)
            low, high = bootstrap_interval(observations, iterations, rng)
            row[f"{value}_mean"] = float(np.mean(observations))
            row[f"{value}_ci_low"] = low
            row[f"{value}_ci_high"] = high
        rows.append(row)
    return pd.DataFrame(rows)


def paired_effects(
    frame: pd.DataFrame, iterations: int, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    pivot = frame.pivot(
        index=["dataset", "seed", "bearing", "condition", "horizon"],
        columns="model",
        values=["latent_NRMSE", "decoded_NRMSE", "rul_NRMSE"],
    )
    rows = []
    for index, row in pivot.iterrows():
        dataset, current_seed, bearing, condition, horizon = index
        item = {
            "dataset": dataset,
            "seed": current_seed,
            "bearing": bearing,
            "condition": condition,
            "horizon": horizon,
        }
        for metric in ("latent_NRMSE", "decoded_NRMSE", "rul_NRMSE"):
            base = float(row[(metric, "base_koopman")])
            sck = float(row[(metric, "sck")])
            item[f"{metric}_base"] = base
            item[f"{metric}_sck"] = sck
            item[f"{metric}_improvement_pct"] = 100.0 * (base - sck) / base
        rows.append(item)
    paired = pd.DataFrame(rows)
    summary = bearing_first_summary(
        paired,
        [
            "latent_NRMSE_improvement_pct",
            "decoded_NRMSE_improvement_pct",
            "rul_NRMSE_improvement_pct",
        ],
        ["dataset", "horizon"],
        iterations,
        seed,
    )
    return paired, summary


def main() -> None:
    args = parse_args()
    if not 1 <= args.max_horizon:
        raise ValueError("max-horizon must be positive")
    maximum_supported = min(
        int(spec["trained_window"]) - 1 for spec in DATASETS.values()
    )
    if args.max_horizon > maximum_supported:
        raise ValueError(
            f"max-horizon={args.max_horizon} exceeds the common supervised "
            f"range 1,...,{maximum_supported}"
        )
    output = (ROOT / args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        device = torch.device(args.device)

    checkpoints = {
        dataset: {
            model: {
                seed: find_checkpoint(
                    resolve_checkpoint_run(dataset, model, seed)
                )
                for seed in SEEDS
            }
            for model in MODELS
        }
        for dataset in DATASETS
    }
    manifest = {
        "created_at": datetime.now().isoformat(),
        "device": str(device),
        "models": MODELS,
        "seeds": list(SEEDS),
        "datasets": {
            dataset: {
                "bearings": spec["bearings"],
                "trained_window": spec["trained_window"],
                "diagnostic_window": spec["trained_window"],
                "max_horizon": args.max_horizon,
            }
            for dataset, spec in DATASETS.items()
        },
        "statistical_unit": "bearing after averaging three seeds",
        "bootstrap_iterations": args.bootstrap_iterations,
        "bootstrap_seed": args.bootstrap_seed,
        "checkpoint_paths": {
            dataset: {
                model: {
                    str(seed): str(path.relative_to(ROOT))
                    for seed, path in seeds.items()
                }
                for model, seeds in models.items()
            }
            for dataset, models in checkpoints.items()
        },
    }
    (output / "diagnostics_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Diagnostics output: {output}")
    print(
        "Device: "
        f"{device}; windows="
        + ", ".join(
            f"{dataset}:L={spec['trained_window']}"
            for dataset, spec in DATASETS.items()
        )
        + f"; max horizon={args.max_horizon}"
    )
    if args.dry_run:
        print("Dry run complete; all 12 final checkpoints were found.")
        return

    runner = ExperimentRunner(output_root=str(output))
    loaded_data = {
        dataset: {
            bearing: load_bearing(
                runner, dataset, bearing, spec["trained_window"]
            )
            for bearing in spec["bearings"]
        }
        for dataset, spec in DATASETS.items()
    }
    horizon_rows: list[dict[str, object]] = []
    spectrum_rows: list[dict[str, object]] = []
    eigen_rows: list[dict[str, object]] = []
    for dataset, spec in DATASETS.items():
        for model_key in MODELS:
            for seed in SEEDS:
                checkpoint_path = checkpoints[dataset][model_key][seed]
                model, checkpoint = load_model(
                    checkpoint_path, spec["trained_window"], device
                )
                spectrum, eigen = spectrum_records(
                    dataset,
                    model_key,
                    seed,
                    model,
                    checkpoint,
                    checkpoint_path,
                )
                spectrum_rows.append(spectrum)
                eigen_rows.extend(eigen)
                print(f"Analyzing {dataset}/{MODELS[model_key]}/seed={seed}")
                for bearing, (features, labels) in loaded_data[dataset].items():
                    results = analyze_bearing(
                        model,
                        features,
                        labels,
                        device,
                        args.batch_size,
                        args.max_horizon,
                    )
                    for horizon, metrics in results.items():
                        horizon_rows.append(
                            {
                                "dataset": dataset,
                                "model": model_key,
                                "display_name": MODELS[model_key],
                                "seed": seed,
                                "condition": spec["condition"](bearing),
                                "bearing": bearing,
                                "n_windows": len(features),
                                "horizon": horizon,
                                "latent_RMSE": metrics["latent"]["RMSE"],
                                "latent_NRMSE": metrics["latent"]["NRMSE"],
                                "decoded_RMSE": metrics["decoded"]["RMSE"],
                                "decoded_NRMSE": metrics["decoded"]["NRMSE"],
                                "rul_RMSE": metrics["rul"]["RMSE"],
                                "rul_NRMSE": metrics["rul"]["NRMSE"],
                            }
                        )

    horizon_frame = pd.DataFrame(horizon_rows)
    spectrum_frame = pd.DataFrame(spectrum_rows)
    eigen_frame = pd.DataFrame(eigen_rows)
    horizon_summary = bearing_first_summary(
        horizon_frame,
        [
            "latent_RMSE", "latent_NRMSE",
            "decoded_RMSE", "decoded_NRMSE",
            "rul_RMSE", "rul_NRMSE",
        ],
        ["dataset", "model", "horizon"],
        args.bootstrap_iterations,
        args.bootstrap_seed,
    )
    paired, paired_summary = paired_effects(
        horizon_frame, args.bootstrap_iterations, args.bootstrap_seed
    )

    horizon_frame.to_csv(output / "horizon_diagnostics.csv", index=False)
    horizon_summary.to_csv(output / "horizon_summary.csv", index=False)
    paired.to_csv(output / "paired_horizon_effects.csv", index=False)
    paired_summary.to_csv(output / "paired_horizon_effects_summary.csv", index=False)
    spectrum_frame.to_csv(output / "spectrum_summary.csv", index=False)
    eigen_frame.to_csv(output / "spectrum_eigenvalues.csv", index=False)
    print("\nPaired SCK improvement (%)")
    print(paired_summary.to_string(index=False))
    print("\nSpectrum summary")
    print(spectrum_frame.to_string(index=False))
    print(f"Diagnostics complete: {output}")


if __name__ == "__main__":
    main()
