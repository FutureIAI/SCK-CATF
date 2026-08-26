"""Locked XJTU-SY operating-condition groups and train/test split protocol.

Each condition group keeps a fixed study population.  The first two active
bearings train one shared condition-specific model and every remaining active
bearing is used only for final evaluation.  The joint split pools the
per-condition training bearings into a single optimization problem while
preserving the fixed within-condition test population.
"""

from __future__ import annotations

from typing import List, Sequence

from configs import EXCLUDED_BEARINGS


BEARING_GROUPS = {
    "bearing1": {
        "condition": "35Hz12kN",
        "speed_hz": 35.0,
        "load_kn": 12.0,
        "train_bearings": ["Bearing1_1", "Bearing1_2"],
        "test_bearings": ["Bearing1_3", "Bearing1_4", "Bearing1_5"],
    },
    "bearing2": {
        "condition": "37.5Hz11kN",
        "speed_hz": 37.5,
        "load_kn": 11.0,
        "train_bearings": ["Bearing2_1", "Bearing2_2"],
        "test_bearings": ["Bearing2_3", "Bearing2_4", "Bearing2_5"],
    },
    "bearing3": {
        "condition": "40Hz10kN",
        "speed_hz": 40.0,
        "load_kn": 10.0,
        "train_bearings": ["Bearing3_1", "Bearing3_3"],
        # Keep the excluded record in the physical condition inventory so the
        # protocol audit can prove that it was deliberately omitted rather
        # than silently lost.
        "test_bearings": ["Bearing3_2", "Bearing3_4", "Bearing3_5"],
        "excluded_bearings": [
            bearing for bearing in EXCLUDED_BEARINGS
            if bearing.startswith("Bearing3_")
        ],
    },
}


def get_group_excluded_bearings(group_name: str) -> List[str]:
    """Return explicitly excluded bearings after validating group metadata."""

    group = BEARING_GROUPS[group_name]
    configured = list(group.get("excluded_bearings", []))
    all_bearings = list(group["train_bearings"]) + list(group["test_bearings"])
    if len(configured) != len(set(configured)):
        raise ValueError(f"Duplicate excluded bearings for group: {group_name}")
    unknown = [bearing for bearing in configured if bearing not in all_bearings]
    if unknown:
        raise ValueError(
            f"Excluded bearings are not configured in group {group_name}: {unknown}"
        )
    return configured


def get_group_bearings(group_name: str) -> List[str]:
    """Return active bearings in a condition, preserving configured order."""

    group = BEARING_GROUPS[group_name]
    bearings = list(group["train_bearings"]) + list(group["test_bearings"])
    if len(bearings) != len(set(bearings)):
        raise ValueError(f"Duplicate bearings configured for group: {group_name}")
    excluded = set(get_group_excluded_bearings(group_name))
    active_bearings = [bearing for bearing in bearings if bearing not in excluded]
    if len(active_bearings) < 3:
        raise ValueError(
            f"Group {group_name} needs at least three active bearings for "
            "test, whole-bearing validation, and optimization"
        )
    return active_bearings


def get_group_train_test_split(group_name: str) -> tuple[List[str], List[str]]:
    """Return the locked per-condition train/test bearing split.

    The first two active bearings train one shared condition-specific model;
    every remaining active bearing is used only for final evaluation.
    The locked XJTU-SY protocol uses Bearing3_1/Bearing3_3 for condition-3
    training and Bearing3_4--Bearing3_5 for testing.
    """

    if group_name not in BEARING_GROUPS:
        raise ValueError(f"Unknown bearing group: {group_name}")
    bearings = get_group_bearings(group_name)
    if len(bearings) < 3:
        raise ValueError(f"Group {group_name} has too few active bearings")
    return list(bearings[:2]), list(bearings[2:])


def get_joint_train_test_split(
    group_names: Sequence[str],
) -> tuple[List[str], List[str]]:
    """Return one pooled train/test split spanning the requested conditions.

    The split preserves the fixed within-condition study population while
    pooling its training bearings into a single optimization problem.  This is
    the fair comparison split used by the final SCK-CATF experiments.
    """

    unknown = [name for name in group_names if name not in BEARING_GROUPS]
    if unknown:
        raise ValueError(
            f"Unknown bearing groups {unknown}; available={list(BEARING_GROUPS)}"
        )
    if not group_names:
        raise ValueError("At least one bearing group is required")

    train_bearings: List[str] = []
    test_bearings: List[str] = []
    for group_name in group_names:
        group_train, group_test = get_group_train_test_split(group_name)
        train_bearings.extend(group_train)
        test_bearings.extend(group_test)
    return train_bearings, test_bearings
