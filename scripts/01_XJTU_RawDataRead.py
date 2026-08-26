"""Read XJTU-SY CSV files into a project-compatible raw archive.

XJTU-SY stores each lifetime sampling point as one CSV file with two vibration
channels (horizontal and vertical). One file is retained as one physical life
acquisition, matching the FEMTO-ST 03_FEMTOST_RawDataRead contract
``[time, signal, channel]`` and archive/manifest layout under
``outputs/xjtu_sy/``.

Output:
  outputs/xjtu_sy/xjtu_sy_raw.npz
    data_Bearing1_1: shape (n_csv_files, signal_length, 2)
    ...
  outputs/xjtu_sy/xjtu_sy_raw_manifest.csv / .json
  outputs/xjtu_sy/raw_data_plots/*_raw_rms.png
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
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Set this to the local path of the XJTU-SY dataset, e.g.
# "<your_path>/XJTU-SY_Bearing_Datasets/Data" (also overridable via --dataset-root).
DEFAULT_DATASET_ROOT = os.environ.get(
    "XJTU_SY_DATA_ROOT",
    "E:/study/dataset/XJTU-SY_Bearing_Datasets/Data",
)
DEFAULT_OUTPUT = os.path.join("outputs", "xjtu_sy", "xjtu_sy_raw.npz")
DEFAULT_PLOT_DIR = os.path.join("outputs", "xjtu_sy", "raw_data_plots")

CHANNEL_COLUMNS = (
    "Horizontal_vibration_signals",
    "Vertical_vibration_signals",
)
CHANNEL_NAMES = ("horizontal", "vertical")
# XJTU-SY condition folders are named "<shaft_freq_hz>Hz<load_kN>kN".
# Shaft frequency 35 Hz corresponds to 2100 rpm.
CONDITION_PATTERN = re.compile(
    r"^(?P<freq>\d+(?:\.\d+)?)Hz(?P<load>\d+(?:\.\d+)?)kN$"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--plot-dir", default=DEFAULT_PLOT_DIR)
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--uncompressed", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def numeric_csv_sort_key(filename):
    """Sort XJTU CSV files by the numeric life index in the filename."""
    match = re.search(r"(\d+)", filename)
    return int(match.group(1)) if match else filename


def condition_fields(condition: str) -> dict:
    """Parse speed/load fields from an XJTU-SY condition folder name."""
    match = CONDITION_PATTERN.fullmatch(condition)
    if match is None:
        raise ValueError(f"Unexpected XJTU-SY condition folder name: {condition}")
    freq_hz = float(match.group("freq"))
    load_kn = float(match.group("load"))
    return {
        "condition": condition,
        "speed_rpm": freq_hz * 60.0,
        "load_n": load_kn * 1000.0,
    }


def discover_xjtu_bearings(root_dir):
    """
    Discover all XJTU-SY bearing folders.

    Returns:
        List of record dicts with bearing, condition, path and csv files.
    """
    records = []
    if not os.path.isdir(root_dir):
        raise FileNotFoundError(
            f"XJTU root not found: {root_dir}. Please place the dataset under "
            "XJTU-SY_Bearing_data/XJTU-SY_Bearing_Datasets or pass --dataset-root."
        )

    for condition in sorted(os.listdir(root_dir)):
        condition_path = os.path.join(root_dir, condition)
        if not os.path.isdir(condition_path):
            continue
        fields = condition_fields(condition)
        for bearing_name in sorted(os.listdir(condition_path)):
            bearing_path = os.path.join(condition_path, bearing_name)
            if not os.path.isdir(bearing_path):
                continue
            csv_files = [
                item for item in os.listdir(bearing_path) if item.endswith(".csv")
            ]
            csv_files.sort(key=numeric_csv_sort_key)
            if not csv_files:
                raise ValueError(f"No CSV files found in {bearing_path}")
            records.append({
                "bearing": bearing_name,
                "path": bearing_path,
                "csv_files": csv_files,
                **fields,
            })

    if not records:
        raise ValueError(f"No XJTU-SY bearing folders found under {root_dir}")
    return records


def load_xjtu_bearing_data(record, dtype=np.float32):
    """
    Load one XJTU-SY bearing lifetime.

    Returns:
        segmented_data: shape (n_files, signal_length, 2)
    """
    bearing_name = record["bearing"]
    csv_files = record["csv_files"]
    segments = []
    for idx, csv_name in enumerate(csv_files, start=1):
        csv_path = os.path.join(record["path"], csv_name)
        csv_data = pd.read_csv(csv_path)

        if all(col in csv_data.columns for col in CHANNEL_COLUMNS):
            # Pass a list: a tuple key would be treated by pandas as a single
            # (MultiIndex) column label instead of multi-column selection.
            values = csv_data[list(CHANNEL_COLUMNS)].to_numpy(dtype=dtype)
        else:
            values = csv_data.iloc[:, :2].to_numpy(dtype=dtype)

        if values.ndim != 2 or values.shape[1] != 2:
            raise ValueError(
                f"{csv_path} should contain two vibration columns, got {values.shape}"
            )
        if not np.isfinite(values).all():
            raise ValueError(f"Invalid vibration values in {csv_path}")

        segments.append(values)
        if idx == 1 or idx == len(csv_files) or idx % 100 == 0:
            print(f"  {bearing_name}: {idx:5d}/{len(csv_files)} {csv_path}")

    return np.stack(segments, axis=0)


def plot_rms(data: np.ndarray, record: dict, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    rms = np.sqrt(np.mean(np.square(data, dtype=np.float64), axis=1))
    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    ax.plot(rms[:, 0], linewidth=0.8, label="Horizontal")
    ax.plot(rms[:, 1], linewidth=0.8, label="Vertical")
    ax.set_xlabel("Acquisition index")
    ax.set_ylabel("Vibration RMS")
    ax.set_title(f"{record['bearing']} | {record['condition']}")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(
        os.path.join(output_dir, f"{record['bearing']}_raw_rms.png"),
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(fig)


def write_manifest(path: str, rows: list[dict]) -> None:
    columns = [
        "bearing", "condition", "speed_rpm", "load_n",
        "n_acquisitions", "signal_length", "n_channels", "source_dir",
    ]
    with open(path, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = build_parser().parse_args()
    root = os.path.abspath(args.dataset_root)
    output = os.path.abspath(args.output)
    plot_dir = os.path.abspath(args.plot_dir)
    records = discover_xjtu_bearings(root)
    print("=" * 78)
    print("01_XJTU_RawDataRead: XJTU-SY dual-channel raw data ingestion")
    print(f"Dataset root: {root}")
    print(f"Bearings: {len(records)}")
    for record in records:
        print(
            f"  {record['bearing']:<12} {record['condition']:<12} "
            f"csv={len(record['csv_files']):4d}"
        )
    print("=" * 78)
    if args.dry_run:
        print("Dry run complete; directory and CSV checks passed.")
        return None
    if os.path.exists(output) and not args.overwrite:
        raise FileExistsError(f"Output already exists (use --overwrite): {output}")

    payload = {
        "dataset_name": np.asarray("XJTU-SY"),
        "dataset_root": np.asarray(root),
        "sampling_frequency_hz": np.asarray(25600.0, dtype=np.float64),
        "nominal_acquisition_interval_seconds": np.asarray(60.0, dtype=np.float64),
        "channel_names": np.asarray(CHANNEL_NAMES),
        "channel_columns": np.asarray(CHANNEL_COLUMNS),
    }
    manifest_rows = []
    for record in records:
        bearing = record["bearing"]
        total = len(record["csv_files"])
        print(f"\nLoading {bearing}: {total} CSV acquisitions")
        data = load_xjtu_bearing_data(record)

        payload[f"data_{bearing}"] = data
        payload[f"condition_{bearing}"] = np.asarray(record["condition"])
        payload[f"speed_rpm_{bearing}"] = np.asarray(record["speed_rpm"], dtype=np.float64)
        payload[f"load_n_{bearing}"] = np.asarray(record["load_n"], dtype=np.float64)
        if not args.skip_plots:
            plot_rms(data, record, plot_dir)
        manifest_rows.append({
            "bearing": bearing,
            "condition": record["condition"],
            "speed_rpm": record["speed_rpm"],
            "load_n": record["load_n"],
            "n_acquisitions": data.shape[0],
            "signal_length": data.shape[1],
            "n_channels": data.shape[2],
            "source_dir": record["path"],
        })
        del data

    os.makedirs(os.path.dirname(output), exist_ok=True)
    save = np.savez if args.uncompressed else np.savez_compressed
    save(output, **payload)
    manifest_csv = os.path.splitext(output)[0] + "_manifest.csv"
    manifest_json = os.path.splitext(output)[0] + "_manifest.json"
    write_manifest(manifest_csv, manifest_rows)
    with open(manifest_json, "w", encoding="utf-8") as file:
        json.dump({
            "created_at": datetime.now().isoformat(),
            "dataset": "XJTU-SY",
            "dataset_root": root,
            "output": output,
            "sampling_frequency_hz": 25600.0,
            "nominal_acquisition_interval_seconds": 60.0,
            "channel_names": list(CHANNEL_NAMES),
            "bearing_count": len(records),
            "bearings": manifest_rows,
        }, file, ensure_ascii=False, indent=2)
    print(f"\nXJTU-SY raw archive: {output}")
    print(f"Manifest: {manifest_csv}")
    if not args.skip_plots:
        print(f"Raw plots: {plot_dir}")
    return output


if __name__ == "__main__":
    main()
