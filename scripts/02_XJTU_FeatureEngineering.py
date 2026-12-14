"""Extract project-compatible XJTU-SY dual-channel bearing features.

The output contract matches the FEMTO-ST pipeline: each physical acquisition
is stored once as ``[N, 2, 34]`` with a normalized run-to-failure label from
1 to 0. Model windows and per-bearing standardization remain downstream
operations.

Pipeline:
  horizontal / vertical raw signal
  -> extract 34 statistical features per channel separately (no concatenation)
  -> wavelet-packet threshold denoising
  -> save [n_samples, 2, 34] per bearing under outputs/xjtu_sy/bearing_features/

Input: outputs/xjtu_sy/xjtu_sy_raw.npz (from scripts/01_XJTU_RawDataRead.py)
Outputs:
  - outputs/xjtu_sy/bearing_features/       per-bearing feature files (.pkl)
  - outputs/xjtu_sy/bearing_features/xjtu_sy_feature_manifest.csv / .json
  - outputs/xjtu_sy/denoised_plots/         denoising comparison plots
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

from data_processing import DataPipeline
from data_processing.feature_extractor import FEATURE_NAMES


OUTPUT_CONTRACT = (
    "Extract one dual-channel feature vector per physical acquisition and "
    "save [n_samples, 2, n_features]. Model windows are created only after "
    "per-bearing point-level normalization in downstream experiments."
)

DEFAULT_RAW = os.path.join("outputs", "xjtu_sy", "xjtu_sy_raw.npz")
DEFAULT_FEATURES = os.path.join("outputs", "xjtu_sy", "bearing_features")
DEFAULT_PLOTS = os.path.join("outputs", "xjtu_sy", "denoised_plots")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=OUTPUT_CONTRACT)
    parser.add_argument("--data-path", default=DEFAULT_RAW)
    parser.add_argument(
        "--denoising-mode", choices=("wavelet", "causal_wavelet", "none"),
        default="wavelet",
        help="Use causal_wavelet for prefix-only denoising or none for raw features.",
    )
    parser.add_argument("--features-dir", default=None)
    parser.add_argument("--plot-dir", default=None)
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument(
        "--bearings", default="all",
        help="Comma-separated bearing names or all.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def scalar(archive, key, default=None):
    if key not in archive.files:
        return default
    value = np.asarray(archive[key])
    return value.reshape(-1)[0].item()


def selected_bearings(value: str, available: list[str]) -> list[str]:
    if value.strip().lower() == "all":
        return available
    selected = [item.strip() for item in value.split(",") if item.strip()]
    unknown = [item for item in selected if item not in available]
    if unknown or not selected:
        raise ValueError(f"Unknown bearings {unknown}; available={available}")
    return selected


def write_manifest(path: str, rows: list[dict]) -> None:
    columns = [
        "bearing", "condition", "speed_rpm", "load_n",
        "n_acquisitions", "n_channels", "n_features", "feature_shape",
        "label_start", "label_end", "finite", "denoising_mode", "feature_file",
    ]
    with open(path, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = build_parser().parse_args()
    data_path = os.path.abspath(args.data_path)
    if not os.path.isfile(data_path):
        raise FileNotFoundError(
            f"{data_path}\nRun scripts/01_XJTU_RawDataRead.py first or pass "
            "--data-path."
        )
    features_dir = os.path.abspath(
        args.features_dir or (
            os.path.join("outputs", "xjtu_sy", "bearing_features_causal")
            if args.denoising_mode == "none"
            else os.path.join("outputs", "xjtu_sy", "bearing_features_causal_wavelet")
            if args.denoising_mode == "causal_wavelet"
            else DEFAULT_FEATURES
        )
    )
    plot_dir = os.path.abspath(
        args.plot_dir or (
            os.path.join("outputs", "xjtu_sy", "raw_feature_plots")
            if args.denoising_mode == "none"
            else os.path.join("outputs", "xjtu_sy", "causal_wavelet_plots")
            if args.denoising_mode == "causal_wavelet"
            else DEFAULT_PLOTS
        )
    )

    archive = np.load(data_path, allow_pickle=True)
    available = sorted(
        key.replace("data_", "") for key in archive.files if key.startswith("data_")
    )
    bearings = selected_bearings(args.bearings, available)
    channel_names = [str(item) for item in archive["channel_names"].tolist()]
    fs = float(scalar(archive, "sampling_frequency_hz", 25600.0))
    print("=" * 78)
    print("02_XJTU_FeatureEngineering: dual-channel 34-feature extraction")
    print(f"Raw archive: {data_path}")
    print(f"Bearings: {len(bearings)}")
    print(f"Sampling frequency: {fs:g} Hz")
    print(f"Denoising: {args.denoising_mode}")
    print("Output contract: [N, 2 channels, 34 features], labels 1 -> 0")
    print("=" * 78)
    if args.dry_run:
        for bearing in bearings:
            print(f"  {bearing}: raw shape={archive[f'data_{bearing}'].shape}")
        print("Dry run complete.")
        return None

    os.makedirs(features_dir, exist_ok=True)
    if not args.skip_plots:
        os.makedirs(plot_dir, exist_ok=True)
    pipeline = DataPipeline(
        window_size=1,
        stride=1,
        fs=fs,
        wavelet="db6",
        wavelet_level=3,
        denoising_mode=args.denoising_mode,
        segment_count=1,
        segment_stride=1,
    )
    rows = []
    for bearing in bearings:
        save_path = os.path.join(features_dir, f"{bearing}_features.pkl")
        if os.path.exists(save_path) and not args.overwrite:
            raise FileExistsError(f"Output already exists (use --overwrite): {save_path}")
        bearing_data = np.asarray(archive[f"data_{bearing}"], dtype=np.float32)
        features, labels, feature_names, raw_features, denoised_features = (
            pipeline.process_single_bearing(
                bearing, bearing_data, channel_names=channel_names
            )
        )
        finite = bool(np.isfinite(features).all() and np.isfinite(labels).all())
        expected_shape = (bearing_data.shape[0], 2, len(FEATURE_NAMES))
        if features.shape != expected_shape:
            raise RuntimeError(
                f"Unexpected XJTU-SY feature shape for {bearing}: "
                f"{features.shape} != {expected_shape}"
            )
        if not finite:
            raise RuntimeError(f"Non-finite XJTU-SY features: {bearing}")
        if len(labels) > 1 and not (
            np.isclose(labels[0], 1.0) and np.isclose(labels[-1], 0.0)
            and np.all(np.diff(labels) <= 1e-7)
        ):
            raise RuntimeError(f"Invalid RUL label trajectory: {bearing}")

        metadata = {
            "dataset_name": str(scalar(archive, "dataset_name", "XJTU-SY")),
            "condition": str(scalar(archive, f"condition_{bearing}", "unknown")),
            "speed_rpm": float(scalar(archive, f"speed_rpm_{bearing}", np.nan)),
            "load_n": float(scalar(archive, f"load_n_{bearing}", np.nan)),
            "sampling_frequency_hz": fs,
            "nominal_acquisition_interval_seconds": float(
                scalar(archive, "nominal_acquisition_interval_seconds", 60.0)
            ),
            "input_format": "point_dual_channel",
            "channel_names": channel_names,
            "window_size": 1,
            "stride": 1,
            "segment_count": 1,
            "segment_stride": 1,
            "denoising_mode": args.denoising_mode,
            "label_definition": "full-lifetime acquisition index normalized from 1 to 0",
        }
        pipeline.save_bearing_features(
            features, labels, feature_names, save_path, metadata=metadata
        )
        if not args.skip_plots:
            for channel_index, channel_name in enumerate(channel_names):
                pipeline.denoiser.plot_trend_denoise_comparison(
                    raw_features[:, channel_index, :],
                    denoised_features[:, channel_index, :],
                    FEATURE_NAMES,
                    save_path=os.path.join(
                        plot_dir,
                        f"{bearing}_{channel_name}_feature_trend_comparison.png",
                    ),
                    title=f"{bearing}/{channel_name}",
                )
        rows.append({
            "bearing": bearing,
            "condition": metadata["condition"],
            "speed_rpm": metadata["speed_rpm"],
            "load_n": metadata["load_n"],
            "n_acquisitions": features.shape[0],
            "n_channels": features.shape[1],
            "n_features": features.shape[2],
            "feature_shape": "x".join(str(item) for item in features.shape),
            "label_start": float(labels[0]),
            "label_end": float(labels[-1]),
            "finite": finite,
            "denoising_mode": args.denoising_mode,
            "feature_file": save_path,
        })
        del bearing_data, features, labels, raw_features, denoised_features

    manifest_csv = os.path.join(features_dir, "xjtu_sy_feature_manifest.csv")
    manifest_json = os.path.join(features_dir, "xjtu_sy_feature_manifest.json")
    write_manifest(manifest_csv, rows)
    with open(manifest_json, "w", encoding="utf-8") as file:
        json.dump({
            "created_at": datetime.now().isoformat(),
            "dataset": "XJTU-SY",
            "raw_archive": data_path,
            "features_dir": features_dir,
            "plot_dir": None if args.skip_plots else plot_dir,
            "denoising_mode": args.denoising_mode,
            "output_contract": "[n_acquisitions, 2 channels, 34 features]",
            "label_definition": "full-lifetime acquisition index normalized from 1 to 0",
            "bearing_count": len(rows),
            "bearings": rows,
        }, file, ensure_ascii=False, indent=2)
    print(f"\nXJTU-SY feature processing complete: {features_dir}")
    print(f"Manifest: {manifest_csv}")
    print("\nNext: run scripts 03-05 for FEMTO-ST preparation, then the screening scripts 06-09.")
    return features_dir


if __name__ == "__main__":
    main()
