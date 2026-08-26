"""Shared helpers for the SCK-CATF sequence-length and CATF beta screens.

Both dataset-specific screens reuse the same curve metrics, CSV writers,
prediction archives, and the time-continuous CATF state recursion, so the
locked implementations live here.
"""

from __future__ import annotations

import csv
import glob
import json
import os

import numpy as np


VARIANTS = ("sck_raw", "sck_catf")

# Pointer file written into each output root so downstream STEP scripts can
# locate the newest run without hardcoding timestamped directory names.
LATEST_SESSION_POINTER = "latest_session.txt"


def record_latest_session(output_root, session_dir) -> None:
    """Record the newest session directory under ``output_root``.

    Downstream scripts resolve this pointer via ``resolve_latest_session``
    instead of hardcoding timestamped run names.
    """

    output_root = str(output_root)
    os.makedirs(output_root, exist_ok=True)
    pointer = os.path.join(output_root, LATEST_SESSION_POINTER)
    with open(pointer, "w", encoding="utf-8") as file:
        file.write(os.path.basename(str(session_dir)) + "\n")


def resolve_latest_session(output_root, prefix=None) -> str:
    """Resolve the newest session directory under ``output_root``.

    Prefers the pointer file written by the upstream producer script and
    falls back to the lexicographically newest timestamped directory whose
    name starts with ``prefix``.
    """

    output_root = str(output_root)
    pointer = os.path.join(output_root, LATEST_SESSION_POINTER)
    if os.path.isfile(pointer):
        with open(pointer, encoding="utf-8") as file:
            name = file.read().strip()
        candidate = os.path.join(output_root, name)
        if os.path.isdir(candidate):
            return candidate
    pattern = f"{prefix}_*" if prefix else "*"
    candidates = sorted(
        entry
        for entry in glob.glob(os.path.join(output_root, pattern))
        if os.path.isdir(entry)
    )
    if not candidates:
        raise FileNotFoundError(
            f"No session directory matching {pattern!r} under {output_root!r}. "
            "Run the upstream STEP script first."
        )
    return candidates[-1]


def parse_ints(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def curve_metrics(prediction, truth) -> dict:
    """RUL curve errors plus direction/jitter diagnostics for one bearing."""

    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1)
    truth = np.asarray(truth, dtype=np.float64).reshape(-1)
    error = prediction - truth
    denominator = float(np.sum((truth - np.mean(truth)) ** 2))
    increments = np.diff(prediction)
    step_count = max(1, increments.size)
    return {
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "MAE": float(np.mean(np.abs(error))),
        "R2": (
            float(1.0 - np.sum(error**2) / denominator)
            if denominator > 0.0 else float("nan")
        ),
        "rise_fraction": float(np.mean(increments > 1e-9)) if increments.size else 0.0,
        "upward_variation_per_step": float(
            np.maximum(increments, 0.0).sum() / step_count
        ),
        "total_variation_per_step": float(
            np.abs(increments).sum() / step_count
        ),
    }


def write_csv(path: str, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def archive_path(session, seq_len, fold_name, seed, bearing, variant):
    return os.path.join(
        session,
        "predictions",
        f"L{seq_len}_{fold_name}_s{seed}_{bearing}_{variant}.npz",
    )


def load_completed(session, seq_len, fold_name, seed, folds, condition_by_bearing,
                   variants=VARIANTS):
    """Reload one finished fold/seed cell, or None if any archive is missing."""

    fold = folds[fold_name]
    paths = [
        archive_path(session, seq_len, fold_name, seed, bearing, variant)
        for bearing in fold["validation"]
        for variant in variants
    ]
    if not all(os.path.isfile(path) for path in paths):
        return None
    rows = []
    for bearing in fold["validation"]:
        for variant in variants:
            path = archive_path(
                session, seq_len, fold_name, seed, bearing, variant
            )
            with np.load(path) as archive:
                prediction = archive["predictions"]
                truth = archive["true_values"]
                parameters = int(archive["parameters"].reshape(-1)[0])
            rows.append({
                "seq_len": seq_len,
                "fold": fold_name,
                "seed": seed,
                "condition": condition_by_bearing[bearing],
                "bearing": bearing,
                "variant": variant,
                "n_samples": len(truth),
                "parameters": parameters,
                **curve_metrics(prediction, truth),
                "prediction_archive": path,
            })
    return rows


def summarize_seq_len(session, rows, sequence_lengths, folds, variants=VARIANTS):
    """Aggregate fold/seed bearing rows and rank CATF by macro RMSE."""

    replicate_rows = []
    for seq_len in sequence_lengths:
        for variant in variants:
            for fold_name in folds:
                seeds = sorted({
                    row["seed"] for row in rows
                    if row["seq_len"] == seq_len
                    and row["variant"] == variant
                    and row["fold"] == fold_name
                })
                for seed in seeds:
                    scoped = [
                        row for row in rows
                        if row["seq_len"] == seq_len
                        and row["variant"] == variant
                        and row["fold"] == fold_name
                        and row["seed"] == seed
                    ]
                    replicate_rows.append({
                        "seq_len": seq_len,
                        "variant": variant,
                        "fold": fold_name,
                        "seed": seed,
                        "n_bearings": len(scoped),
                        "macro_RMSE": float(np.mean([x["RMSE"] for x in scoped])),
                        "macro_MAE": float(np.mean([x["MAE"] for x in scoped])),
                        "macro_R2": float(np.mean([x["R2"] for x in scoped])),
                        "macro_rise_fraction": float(np.mean([
                            x["rise_fraction"] for x in scoped
                        ])),
                        "macro_upward_variation_per_step": float(np.mean([
                            x["upward_variation_per_step"] for x in scoped
                        ])),
                        "macro_total_variation_per_step": float(np.mean([
                            x["total_variation_per_step"] for x in scoped
                        ])),
                    })
    summary = []
    for seq_len in sequence_lengths:
        for variant in variants:
            scoped = [
                row for row in replicate_rows
                if row["seq_len"] == seq_len and row["variant"] == variant
            ]
            rmse = [row["macro_RMSE"] for row in scoped]
            summary.append({
                "seq_len": seq_len,
                "variant": variant,
                "n_fold_seed_replicates": len(scoped),
                "macro_RMSE_mean": float(np.mean(rmse)),
                "macro_RMSE_std": float(np.std(rmse, ddof=1)),
                "macro_MAE_mean": float(np.mean([row["macro_MAE"] for row in scoped])),
                "macro_R2_mean": float(np.mean([row["macro_R2"] for row in scoped])),
                "rise_fraction_mean": float(np.mean([
                    row["macro_rise_fraction"] for row in scoped
                ])),
                "upward_variation_per_step_mean": float(np.mean([
                    row["macro_upward_variation_per_step"] for row in scoped
                ])),
                "total_variation_per_step_mean": float(np.mean([
                    row["macro_total_variation_per_step"] for row in scoped
                ])),
            })
    full = [
        dict(row) for row in summary if row["variant"] == "sck_catf"
    ]
    full.sort(key=lambda row: row["macro_RMSE_mean"])
    for rank, row in enumerate(full, start=1):
        row["rmse_rank"] = rank
    raw_lookup = {
        row["seq_len"]: row for row in summary if row["variant"] == "sck_raw"
    }
    for row in full:
        raw = raw_lookup[row["seq_len"]]
        row["catf_improvement_vs_raw_pct"] = 100.0 * (
            raw["macro_RMSE_mean"] - row["macro_RMSE_mean"]
        ) / raw["macro_RMSE_mean"]
    selected = full[0]
    decision = {
        "selection_scope": "six learning bearings only",
        "selection_metric": "two-fold three-seed macro RMSE",
        "selected_seq_len": int(selected["seq_len"]),
        "selected_macro_RMSE_mean": selected["macro_RMSE_mean"],
        "selected_macro_RMSE_std": selected["macro_RMSE_std"],
        "selected_rise_fraction_mean": selected["rise_fraction_mean"],
        "selected_upward_variation_per_step_mean": (
            selected["upward_variation_per_step_mean"]
        ),
        "external_test_bearings_used_for_selection": False,
        "minimum_seq_len_reason": (
            "The fixed 1-to-3-step semigroup loss requires seq_len >= 4."
        ),
    }
    write_csv(os.path.join(session, "bearing_results.csv"), rows)
    write_csv(os.path.join(session, "fold_seed_results.csv"), replicate_rows)
    write_csv(os.path.join(session, "sequence_length_summary.csv"), summary)
    write_csv(os.path.join(session, "sequence_length_catf_ranking.csv"), full)
    with open(
        os.path.join(session, "sequence_length_decision.json"),
        "w", encoding="utf-8",
    ) as file:
        json.dump(decision, file, ensure_ascii=False, indent=2)
    return full, decision


def catf_state(raw, sampling_interval_seconds, time_constant_seconds):
    """Causal asymmetric trend filter state anchored at RUL=1.

    Downward innovations are absorbed with the physical time-constant gain;
    upward innovations are ignored, so the filtered trajectory never rebounds
    above its running level.
    """

    raw = np.asarray(raw, dtype=np.float64).reshape(-1)
    state = np.empty_like(raw)
    current = 1.0
    state[0] = current
    gain = 1.0 - np.exp(
        -float(sampling_interval_seconds) / float(time_constant_seconds)
    )
    for index in range(1, raw.size):
        innovation = float(raw[index]) - current
        if innovation < 0.0:
            current += gain * innovation
        state[index] = current
    return state
