"""Matched-memory causal filter comparison on the final locked SCK outputs.

All postprocessors reuse the same H=3 SCK predictions.  CATF, causal EMA,
trailing mean, trailing median, and one-sided Savitzky--Golay receive the same
physical memory scale, initial RUL anchor, and residual blend.  Test labels
are used only for scoring; no network or filter parameter is refit.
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
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.screen_utils import resolve_latest_session

scalar_metrics = importlib.import_module("11_SCK_Confirmation").scalar_metrics


ROOT = Path(__file__).resolve().parents[1]
CONFIRMATION_ROOT = ROOT / "outputs/sck_joint_dynamics_confirmation"


def default_source_dir() -> Path:
    """Predictions directory of the newest locked SCK confirmation session."""

    session = resolve_latest_session(str(CONFIRMATION_ROOT), "confirmation")
    return Path(session) / "predictions"


SEEDS = (42, 103, 2023)
DATASETS = {
    "xjtu": {
        "display": "XJTU-SY",
        "bearings": (
            "Bearing1_3", "Bearing1_4", "Bearing1_5", "Bearing2_3",
            "Bearing2_4", "Bearing2_5", "Bearing3_4", "Bearing3_5",
        ),
        "interval": 60.0,
        "beta": 1.0 / 6.0,
        "conditions": {1: "35 Hz/12 kN", 2: "37.5 Hz/11 kN", 3: "40 Hz/10 kN"},
    },
    "phm": {
        "display": "PHM2012",
        "bearings": (
            "Bearing1_3", "Bearing1_4", "Bearing1_5", "Bearing1_6",
            "Bearing1_7", "Bearing2_3", "Bearing2_4", "Bearing2_5",
            "Bearing2_6", "Bearing2_7", "Bearing3_3",
        ),
        "interval": 10.0,
        "beta": 0.5,
        "conditions": {
            1: "1800 rpm/4000 N", 2: "1650 rpm/4200 N", 3: "1500 rpm/5000 N",
        },
    },
}
FILTERS = (
    "raw", "ema", "moving_average", "median", "savgol", "catf",
)
DISPLAY = {
    "raw": "Raw SCK",
    "ema": "Causal EMA",
    "moving_average": "Moving average",
    "median": "Median filter",
    "savgol": "Causal Savitzky-Golay",
    "catf": "CATF",
}
METRICS = (
    "RMSE", "MAE", "R2", "rise_fraction", "positive_total_variation",
    "max_rise", "late_MAE", "threshold_0p2_lag_seconds",
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=None)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "reports/final_catf_filter_comparison"
    )
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "outputs/figures")
    parser.add_argument("--tau-seconds", type=float, default=270.0)
    parser.add_argument("--initial-anchor", type=float, default=1.0)
    parser.add_argument("--bootstrap-draws", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260812)
    return parser.parse_args()


def recursive_filter(values, gain, anchor, asymmetric=False):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    output = np.empty_like(values)
    state = float(anchor)
    for index, value in enumerate(values):
        if index > 0:
            innovation = float(value) - state
            if not asymmetric or innovation < 0.0:
                state += float(gain) * innovation
        output[index] = state
    return output


def trailing_filter(values, window, anchor, reducer):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    padded = np.concatenate([
        np.full(window - 1, float(anchor), dtype=np.float64), values,
    ])
    return np.asarray([
        reducer(padded[index:index + window]) for index in range(values.size)
    ], dtype=np.float64)


def causal_savgol(values, window, anchor, degree=2):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    padded = np.concatenate([
        np.full(window - 1, float(anchor), dtype=np.float64), values,
    ])
    coordinates = np.arange(window, dtype=np.float64)
    output = np.empty_like(values)
    for index in range(values.size):
        coefficients = np.polyfit(
            coordinates, padded[index:index + window], degree
        )
        output[index] = np.polyval(coefficients, coordinates[-1])
    return output


def matched_window(gain):
    # EMA mean age is (1-alpha)/alpha; a trailing boxcar's is (w-1)/2.
    mean_age = (1.0 - gain) / gain
    window = max(3, int(round(2.0 * mean_age + 1.0)))
    return window + 1 if window % 2 == 0 else window


def apply_filters(raw, gain, window, anchor, beta):
    raw = np.asarray(raw, dtype=np.float64).reshape(-1)
    states = {
        "ema": recursive_filter(raw, gain, anchor, asymmetric=False),
        "moving_average": trailing_filter(raw, window, anchor, np.mean),
        "median": trailing_filter(raw, window, anchor, np.median),
        "savgol": causal_savgol(raw, window, anchor, degree=2),
        "catf": recursive_filter(raw, gain, anchor, asymmetric=True),
    }
    return {
        "raw": raw,
        **{
            name: raw + float(beta) * (state - raw)
            for name, state in states.items()
        },
    }


def load_rows(args):
    rows = []
    maximum_catf_difference = 0.0
    protocol = {}
    for dataset, spec in DATASETS.items():
        gain = 1.0 - math.exp(-spec["interval"] / args.tau_seconds)
        window = matched_window(gain)
        protocol[spec["display"]] = {
            "sampling_interval_seconds": spec["interval"],
            "tau_seconds": args.tau_seconds,
            "recursive_gain": gain,
            "matched_window_samples": window,
            "matched_window_seconds": window * spec["interval"],
            "blend_beta": spec["beta"],
            "initial_anchor": args.initial_anchor,
        }
        for seed in SEEDS:
            for bearing in spec["bearings"]:
                path = args.source_dir / f"{dataset}_sck_raw_s{seed}_{bearing}.npz"
                if not path.is_file():
                    raise FileNotFoundError(path)
                with np.load(path) as archive:
                    raw = np.asarray(archive["predictions"], dtype=np.float64)
                    truth = np.asarray(archive["true_values"], dtype=np.float64)
                candidates = apply_filters(
                    raw, gain, window, args.initial_anchor, spec["beta"]
                )
                locked_path = args.source_dir / f"{dataset}_sck_catf_s{seed}_{bearing}.npz"
                with np.load(locked_path) as archive:
                    locked = np.asarray(archive["predictions"], dtype=np.float64)
                maximum_catf_difference = max(
                    maximum_catf_difference,
                    float(np.max(np.abs(locked - candidates["catf"]))),
                )
                group = int(bearing.split("_")[0].replace("Bearing", ""))
                for name, prediction in candidates.items():
                    rows.append({
                        "dataset": spec["display"],
                        "filter": name,
                        "display_name": DISPLAY[name],
                        "seed": seed,
                        "bearing": bearing,
                        "condition": spec["conditions"][group],
                        "n_samples": len(truth),
                        **scalar_metrics(prediction, truth, spec["interval"]),
                    })
    return pd.DataFrame(rows), protocol, maximum_catf_difference


def summaries(rows):
    per_seed = (
        rows.groupby(["dataset", "filter", "display_name", "seed"], as_index=False)
        [list(METRICS)].mean()
    )
    summary = (
        per_seed.groupby(["dataset", "filter", "display_name"], as_index=False)
        .agg(**{
            f"{metric}_mean": (metric, "mean") for metric in METRICS
        }, **{
            f"{metric}_std": (metric, lambda x: x.std(ddof=1)) for metric in METRICS
        })
    )
    raw = summary.loc[summary["filter"] == "raw", ["dataset", "RMSE_mean"]].rename(
        columns={"RMSE_mean": "raw_RMSE"}
    )
    summary = summary.merge(raw, on="dataset")
    summary["RMSE_improvement_vs_raw_pct"] = 100.0 * (
        summary.raw_RMSE - summary.RMSE_mean
    ) / summary.raw_RMSE
    summary["rank"] = summary.groupby("dataset").RMSE_mean.rank(
        method="min", ascending=True
    ).astype(int)
    condition = (
        rows.groupby(
            ["dataset", "condition", "filter", "display_name", "seed"],
            as_index=False,
        ).RMSE.mean()
        .groupby(["dataset", "condition", "filter", "display_name"], as_index=False)
        .agg(RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", lambda x: x.std(ddof=1)))
    )
    return per_seed, summary.sort_values(["dataset", "rank"]), condition


def paired_bootstrap(rows, draws, random_seed):
    rng = np.random.default_rng(random_seed)
    output = []
    for dataset, scoped in rows.groupby("dataset"):
        bearing_means = (
            scoped.groupby(["bearing", "filter"], as_index=False)[list(METRICS)].mean()
        )
        for competitor in FILTERS:
            if competitor == "catf":
                continue
            for metric in (
                "RMSE", "rise_fraction", "positive_total_variation", "max_rise", "late_MAE",
            ):
                pivot = bearing_means.pivot(
                    index="bearing", columns="filter", values=metric
                )[[competitor, "catf"]].dropna()
                # Positive advantage means lower CATF value for a lower-is-better metric.
                difference = (pivot[competitor] - pivot["catf"]).to_numpy(float)
                indices = rng.integers(0, len(difference), size=(draws, len(difference)))
                boot = difference[indices].mean(axis=1)
                output.append({
                    "dataset": dataset,
                    "metric": metric,
                    "competitor": competitor,
                    "competitor_display_name": DISPLAY[competitor],
                    "n_bearings": len(difference),
                    "mean_advantage_of_CATF": float(difference.mean()),
                    "ci95_lower": float(np.quantile(boot, 0.025)),
                    "ci95_upper": float(np.quantile(boot, 0.975)),
                    "CATF_bearing_wins": int(np.sum(difference > 0.0)),
                })
    return pd.DataFrame(output)


def setup_style():
    # Built-in publication palette (no external theme file required).
    roles = {
        "ink": "#212529",
        "muted": "#6C757D",
        "neutral": "#B0B8C1",
        "light_neutral": "#D9DEE4",
        "grid": "#E3E7EB",
        "axis": "#343A40",
        "comparator": "#3C6E9B",
        "focal": "#C44E52",
        "accent": "#DD8452",
    }
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none", "pdf.fonttype": 42,
        "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 8,
        "axes.titleweight": "bold", "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": 0.7,
        "xtick.labelsize": 6.3, "ytick.labelsize": 6.3,
        "legend.fontsize": 6.2, "legend.frameon": False,
        "savefig.facecolor": "white", "figure.facecolor": "white",
    })
    return roles


def plot(summary, figure_dir):
    roles = setup_style()
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(
        2, 2, figsize=(7.2, 5.7),
        gridspec_kw={"wspace": 0.38, "hspace": 0.48},
    )
    order = list(FILTERS)
    labels = [DISPLAY[item] for item in order]
    colors = [roles["light_neutral"]] * len(order)
    colors[0] = roles["neutral"]
    colors[-1] = roles["focal"]
    hatches = ["", "//", "..", "xx", "\\\\", ""]
    panels = (
        ("XJTU-SY", "RMSE", "a", "Prediction error"),
        ("PHM2012", "RMSE", "b", "Prediction error"),
        ("XJTU-SY", "positive_total_variation", "c", "Positive total variation"),
        ("PHM2012", "positive_total_variation", "d", "Positive total variation"),
    )
    for ax, (dataset, metric, letter, title) in zip(axes.flat, panels):
        scoped = summary[summary.dataset == dataset].set_index("filter").loc[order]
        values = scoped[f"{metric}_mean"].to_numpy()
        errors = scoped[f"{metric}_std"].to_numpy()
        y = np.arange(len(order))
        bars = ax.barh(
            y, values, xerr=errors, color=colors, edgecolor=roles["axis"],
            linewidth=0.45, error_kw={"lw": 0.65, "capsize": 1.8},
        )
        for bar, hatch in zip(bars, hatches):
            bar.set_hatch(hatch)
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.set_xlabel("Bearing-macro RMSE" if metric == "RMSE" else "Positive total variation")
        ax.set_title(f"{title} ({dataset})", loc="left", pad=5)
        ax.grid(axis="x", color=roles["grid"], lw=0.55)
        ax.set_axisbelow(True)
        ax.text(-0.18, 1.07, letter, transform=ax.transAxes, fontsize=10,
                fontweight="bold", va="top")
        for yi, value, error in zip(y, values, errors):
            ax.text(value + error + max(values) * 0.018, yi, f"{value:.3f}",
                    va="center", fontsize=5.8)
        ax.set_xlim(0, max(values + errors) * 1.20)
    fig.suptitle(
        "Matched-memory causal postprocessor comparison",
        fontsize=9, fontweight="bold", y=0.995,
    )
    stem = figure_dir / "fig12_catf_filter_comparison"
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return stem


def write_report(path, summary, paired, protocol, catf_difference):
    lines = [
        "# CATF vs. matched-memory causal filters", "", "## Protocol", "",
        "All methods reuse the final locked three-seed raw SCK predictions; no network retraining and no test-label-based filter parameter selection. Recursive filters share the physical time constant of 270 s; window filters match the history span via the EMA average sample age; all methods share the dataset-specific CATF fusion coefficient and start anchor.", "",
        f"The maximum absolute error of the locked CATF archive reproduction is {catf_difference:.3e}.", "",
        "## Overall results", "",
        "| Dataset | Rank | Filter | RMSE | Improvement vs. raw SCK | Positive total variation | Max rise |", 
        "| :--- | ---: | :--- | ---: | ---: | ---: | ---: |",
    ]
    for row in summary.itertuples(index=False):
        lines.append(
            f"| {row.dataset} | {row.rank} | {row.display_name} | "
            f"{row.RMSE_mean:.6f} ± {row.RMSE_std:.6f} | "
            f"{row.RMSE_improvement_vs_raw_pct:.2f}% | "
            f"{row.positive_total_variation_mean:.6f} | {row.max_rise_mean:.6f} |"
        )
    lines.extend(["", "## Bearing-level paired RMSE comparison of CATF", "",
                  "Positive values mean CATF has lower RMSE.", "",
                  "| Dataset | Competitor | Mean CATF advantage | 95% CI | Bearing wins |",
                  "| :--- | :--- | ---: | :--- | ---: |"])
    selected = paired[paired.metric == "RMSE"]
    for row in selected.itertuples(index=False):
        lines.append(
            f"| {row.dataset} | {row.competitor_display_name} | "
            f"{row.mean_advantage_of_CATF:.6f} | "
            f"[{row.ci95_lower:.6f}, {row.ci95_upper:.6f}] | "
            f"{row.CATF_bearing_wins}/{row.n_bearings} |"
        )
    lines.extend(["", "## Dataset-level matched parameters", "", "```json",
                  json.dumps(protocol, ensure_ascii=False, indent=2), "```", "",
                  "## Limitations", "",
                  "These are retrospective scores on fixed test sets. History-span matching only gives all filters approximately the same memory scale; the effective frequency responses of median and polynomial filters are not exactly equivalent to EMA. Savitzky-Golay outputs are not post-hoc clipped."])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    args = parse_args()
    if args.source_dir is None:
        args.source_dir = default_source_dir()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows, protocol, catf_difference = load_rows(args)
    per_seed, summary, condition = summaries(rows)
    paired = paired_bootstrap(rows, args.bootstrap_draws, args.bootstrap_seed)
    rows.to_csv(args.output_dir / "filter_bearing_seed_results.csv", index=False)
    per_seed.to_csv(args.output_dir / "filter_seed_summary.csv", index=False)
    summary.to_csv(args.output_dir / "filter_summary.csv", index=False)
    condition.to_csv(args.output_dir / "filter_condition_summary.csv", index=False)
    paired.to_csv(args.output_dir / "catf_paired_bootstrap.csv", index=False)
    source_dir = args.figure_dir / "source_data"
    source_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(source_dir / "fig12_filter_summary.csv", index=False)
    paired.to_csv(source_dir / "fig12_filter_paired_bootstrap.csv", index=False)
    condition.to_csv(source_dir / "fig12_filter_condition_summary.csv", index=False)
    figure = plot(summary, args.figure_dir)
    write_report(
        args.output_dir / "filter_comparison_report.md",
        summary, paired, protocol, catf_difference,
    )
    manifest = {
        "protocol": "final locked H=3 SCK matched-memory causal filter comparison",
        "source_dir": str(args.source_dir.resolve()),
        "network_retrained": False,
        "test_labels_used_for_tuning": False,
        "seeds": list(SEEDS),
        "filters": DISPLAY,
        "protocol_by_dataset": protocol,
        "bootstrap_draws": args.bootstrap_draws,
        "maximum_absolute_difference_from_locked_catf": catf_difference,
        "figure_stem": str(figure.relative_to(ROOT)),
    }
    (args.output_dir / "filter_comparison_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(summary[[
        "dataset", "rank", "display_name", "RMSE_mean", "RMSE_std",
        "RMSE_improvement_vs_raw_pct", "positive_total_variation_mean", "max_rise_mean",
    ]].to_string(index=False))
    print("\nCATF paired RMSE comparison")
    print(paired[paired.metric == "RMSE"].to_string(index=False))
    print(f"Locked CATF max absolute reproduction error: {catf_difference:.3e}")


if __name__ == "__main__":
    main()
