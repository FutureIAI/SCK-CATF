"""Validate and export the locked FEMTO-ST train/test protocol."""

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

from configs import FEMTO_ST_FEATURES_DIR, validate_femto_st_protocol


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--features-dir", default=FEMTO_ST_FEATURES_DIR)
    result.add_argument(
        "--output",
        default=os.path.join("outputs", "femto_st", "femto_st_split_protocol.json"),
    )
    return result


def main():
    args = parser().parse_args()
    protocol = validate_femto_st_protocol(args.features_dir)
    protocol["created_at"] = datetime.now().isoformat()
    protocol["status"] = "PASS"
    output = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, "w", encoding="utf-8") as file:
        json.dump(protocol, file, ensure_ascii=False, indent=2)

    csv_path = os.path.splitext(output)[0] + ".csv"
    columns = [
        "group", "condition", "speed_rpm", "load_n", "role", "bearing",
        "n_acquisitions", "feature_file",
    ]
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(protocol["records"])
    print("FEMTO-ST split protocol: PASS")
    for group_name, group in protocol["groups"].items():
        print(
            f"  {group_name}/{group['condition']}: "
            f"train={group['train_bearings']}; test={group['test_bearings']}"
        )
    print(f"Training bearings: {protocol['training_bearing_count']}")
    print(f"Test bearings: {protocol['test_bearing_count']}")
    print(f"Protocol JSON: {output}")
    print(f"Protocol CSV: {csv_path}")
    return output


if __name__ == "__main__":
    main()

