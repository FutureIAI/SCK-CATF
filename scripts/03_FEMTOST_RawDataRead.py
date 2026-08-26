"""Read FEMTO-ST/PRONOSTIA CSV files into a project-compatible raw archive.

Each ``acc_*.csv`` contains four timestamp columns followed by horizontal and
vertical acceleration. One file is retained as one physical life acquisition,
matching the XJTU-SY 01_XJTU_RawDataRead contract ``[time, signal, channel]``. Temperature
files are summarized separately and never mixed into vibration channels.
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


# Set this to the local path of the FEMTO-ST/PRONOSTIA dataset, e.g.
# "<your_path>/FEMTOBearingDataSet" (also overridable via --dataset-root).
DEFAULT_DATASET_ROOT = os.environ.get(
    "FEMTO_ST_DATA_ROOT",
    os.path.join("E:\study\dataset\FEMTOBearingDataSet"),
)
DEFAULT_OUTPUT = os.path.join("outputs", "femto_st", "femto_st_raw.npz")
DEFAULT_PLOT_DIR = os.path.join("outputs", "femto_st", "raw_data_plots")
SPLITS = ("Learning_set", "Full_Test_Set")
CHANNEL_NAMES = ("horizontal", "vertical")
CHANNEL_COLUMNS = ("horizontal_acceleration", "vertical_acceleration")
CONDITIONS = {
    "1": {"condition": "1800rpm4000N", "speed_rpm": 1800.0, "load_n": 4000.0},
    "2": {"condition": "1650rpm4200N", "speed_rpm": 1650.0, "load_n": 4200.0},
    "3": {"condition": "1500rpm5000N", "speed_rpm": 1500.0, "load_n": 5000.0},
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--plot-dir", default=DEFAULT_PLOT_DIR)
    parser.add_argument(
        "--splits", default=",".join(SPLITS),
        help="Comma-separated source splits (default: Learning_set,Full_Test_Set).",
    )
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--uncompressed", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def numeric_key(path: str) -> int:
    match = re.search(r"_(\d+)\.csv$", os.path.basename(path), re.IGNORECASE)
    if not match:
        raise ValueError(f"Cannot parse acquisition index: {path}")
    return int(match.group(1))


def selected_splits(value: str) -> list[str]:
    splits = [item.strip() for item in value.split(",") if item.strip()]
    unknown = [item for item in splits if item not in SPLITS]
    if unknown or not splits:
        raise ValueError(f"Invalid splits {unknown}; available={SPLITS}")
    return splits


def condition_for_bearing(bearing: str) -> dict:
    match = re.fullmatch(r"Bearing([123])_\d+", bearing)
    if not match:
        raise ValueError(f"Unexpected FEMTO-ST bearing name: {bearing}")
    return dict(CONDITIONS[match.group(1)])


def discover_bearings(root: str, splits: list[str]) -> list[dict]:
    if not os.path.isdir(root):
        raise FileNotFoundError(f"FEMTO-ST root not found: {root}")
    records = []
    seen = set()
    for split in splits:
        split_dir = os.path.join(root, split)
        if not os.path.isdir(split_dir):
            raise FileNotFoundError(split_dir)
        for name in sorted(os.listdir(split_dir)):
            path = os.path.join(split_dir, name)
            if not os.path.isdir(path) or not name.startswith("Bearing"):
                continue
            if name in seen:
                raise ValueError(f"Bearing appears in multiple splits: {name}")
            seen.add(name)
            acceleration_files = sorted(
                [
                    os.path.join(path, item)
                    for item in os.listdir(path)
                    if re.fullmatch(r"acc_\d+\.csv", item, re.IGNORECASE)
                ],
                key=numeric_key,
            )
            temperature_files = sorted(
                [
                    os.path.join(path, item)
                    for item in os.listdir(path)
                    if re.fullmatch(r"temp_\d+\.csv", item, re.IGNORECASE)
                ],
                key=numeric_key,
            )
            if not acceleration_files:
                raise ValueError(f"No acceleration files found: {path}")
            indices = [numeric_key(item) for item in acceleration_files]
            if indices != list(range(1, len(indices) + 1)):
                raise ValueError(f"Non-contiguous acceleration indices: {name}")
            records.append({
                "bearing": name,
                "split": split,
                "path": path,
                "acceleration_files": acceleration_files,
                "temperature_files": temperature_files,
                **condition_for_bearing(name),
            })
    return records


def load_numeric_csv(path: str) -> np.ndarray:
    """Load official FEMTO files that may use comma or semicolon delimiters."""
    last_error = None
    for delimiter in (",", ";"):
        try:
            values = np.loadtxt(
                path, delimiter=delimiter, dtype=np.float64, ndmin=2
            )
            if values.ndim == 2 and values.shape[1] > 1:
                return values
        except ValueError as error:
            last_error = error
    raise ValueError(f"Cannot parse numeric FEMTO-ST CSV: {path}") from last_error


def read_acceleration(path: str) -> tuple[np.ndarray, float]:
    values = load_numeric_csv(path)
    if values.ndim != 2 or values.shape[1] < 6:
        raise ValueError(f"Expected at least six columns in {path}, got {values.shape}")
    signal = values[:, 4:6]
    if signal.size == 0 or not np.isfinite(signal).all():
        raise ValueError(f"Invalid acceleration values in {path}")
    hour, minute, second, microsecond = values[0, :4]
    timestamp = 3600.0 * hour + 60.0 * minute + second + microsecond / 1e6
    return signal.astype(np.float32), float(timestamp)


def read_temperature(files: list[str]) -> tuple[np.ndarray, np.ndarray]:
    temperatures, timestamps = [], []
    for path in files:
        values = load_numeric_csv(path)
        if values.ndim != 2 or values.shape[1] < 5:
            raise ValueError(f"Expected five temperature columns in {path}")
        temperature = values[:, 4]
        if not np.isfinite(temperature).all():
            raise ValueError(f"Invalid temperature values in {path}")
        temperatures.append(float(np.mean(temperature)))
        timestamps.append(float(3600.0 * values[0, 0] + 60.0 * values[0, 1] + values[0, 2]))
    return np.asarray(temperatures, dtype=np.float32), np.asarray(timestamps, dtype=np.float64)


def plot_rms(data: np.ndarray, record: dict, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    rms = np.sqrt(np.mean(np.square(data, dtype=np.float64), axis=1))
    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    ax.plot(rms[:, 0], linewidth=0.8, label="Horizontal")
    ax.plot(rms[:, 1], linewidth=0.8, label="Vertical")
    ax.set_xlabel("Acquisition index")
    ax.set_ylabel("Acceleration RMS")
    ax.set_title(
        f"{record['bearing']} | {record['condition']} | {record['split']}"
    )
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
        "bearing", "split", "condition", "speed_rpm", "load_n",
        "n_acquisitions", "signal_length", "n_channels",
        "n_temperature_acquisitions", "first_timestamp_seconds",
        "last_timestamp_seconds", "source_dir",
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
    records = discover_bearings(root, selected_splits(args.splits))
    print("=" * 78)
    print("03_FEMTOST_RawDataRead: FEMTO-ST dual-channel raw data ingestion")
    print(f"Dataset root: {root}")
    print(f"Bearings: {len(records)}")
    for record in records:
        print(
            f"  {record['bearing']:<12} {record['split']:<13} "
            f"{record['condition']:<13} acc={len(record['acceleration_files']):4d} "
            f"temp={len(record['temperature_files']):4d}"
        )
    print("=" * 78)
    if args.dry_run:
        print("Dry run complete; directory and acquisition-index checks passed.")
        return None
    if os.path.exists(output) and not args.overwrite:
        raise FileExistsError(f"Output already exists (use --overwrite): {output}")

    payload = {
        "dataset_name": np.asarray("FEMTO-ST/PRONOSTIA"),
        "dataset_root": np.asarray(root),
        "sampling_frequency_hz": np.asarray(25600.0, dtype=np.float64),
        "nominal_acquisition_interval_seconds": np.asarray(10.0, dtype=np.float64),
        "channel_names": np.asarray(CHANNEL_NAMES),
        "channel_columns": np.asarray(CHANNEL_COLUMNS),
    }
    manifest_rows = []
    for record in records:
        bearing = record["bearing"]
        segments, times = [], []
        expected_length = None
        total = len(record["acceleration_files"])
        print(f"\nLoading {bearing}: {total} acceleration acquisitions")
        for index, path in enumerate(record["acceleration_files"], start=1):
            signal, timestamp = read_acceleration(path)
            if expected_length is None:
                expected_length = signal.shape[0]
            elif signal.shape != (expected_length, 2):
                raise ValueError(
                    f"Inconsistent signal shape for {path}: {signal.shape}; "
                    f"expected {(expected_length, 2)}"
                )
            segments.append(signal)
            times.append(timestamp)
            if index == 1 or index == total or index % 250 == 0:
                print(f"  {bearing}: {index:4d}/{total}")
        data = np.stack(segments, axis=0)
        acquisition_times = np.asarray(times, dtype=np.float64)
        temperatures, temperature_times = read_temperature(record["temperature_files"])

        payload[f"data_{bearing}"] = data
        payload[f"acquisition_time_seconds_{bearing}"] = acquisition_times
        payload[f"temperature_mean_{bearing}"] = temperatures
        payload[f"temperature_time_seconds_{bearing}"] = temperature_times
        payload[f"split_{bearing}"] = np.asarray(record["split"])
        payload[f"condition_{bearing}"] = np.asarray(record["condition"])
        payload[f"speed_rpm_{bearing}"] = np.asarray(record["speed_rpm"], dtype=np.float64)
        payload[f"load_n_{bearing}"] = np.asarray(record["load_n"], dtype=np.float64)
        if not args.skip_plots:
            plot_rms(data, record, plot_dir)
        manifest_rows.append({
            "bearing": bearing,
            "split": record["split"],
            "condition": record["condition"],
            "speed_rpm": record["speed_rpm"],
            "load_n": record["load_n"],
            "n_acquisitions": data.shape[0],
            "signal_length": data.shape[1],
            "n_channels": data.shape[2],
            "n_temperature_acquisitions": len(temperatures),
            "first_timestamp_seconds": acquisition_times[0],
            "last_timestamp_seconds": acquisition_times[-1],
            "source_dir": record["path"],
        })

    os.makedirs(os.path.dirname(output), exist_ok=True)
    save = np.savez if args.uncompressed else np.savez_compressed
    save(output, **payload)
    manifest_csv = os.path.splitext(output)[0] + "_manifest.csv"
    manifest_json = os.path.splitext(output)[0] + "_manifest.json"
    write_manifest(manifest_csv, manifest_rows)
    with open(manifest_json, "w", encoding="utf-8") as file:
        json.dump({
            "created_at": datetime.now().isoformat(),
            "dataset": "FEMTO-ST/PRONOSTIA",
            "dataset_root": root,
            "output": output,
            "sampling_frequency_hz": 25600.0,
            "nominal_acquisition_interval_seconds": 10.0,
            "channel_names": list(CHANNEL_NAMES),
            "bearing_count": len(records),
            "bearings": manifest_rows,
        }, file, ensure_ascii=False, indent=2)
    print(f"\nFEMTO-ST raw archive: {output}")
    print(f"Manifest: {manifest_csv}")
    return output


if __name__ == "__main__":
    main()
