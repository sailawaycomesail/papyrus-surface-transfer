"""Export Villa-compatible 1.1.0 transforms in both directions from the audit files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from coarse import PAIRS
from register import OUT


def to_villa(report, *, inverse=False):
    pairs = [p for p in report["points"] if p["used_for_fit"]]
    test = [p for p in report["points"] if p["split"] == "test" and p["reliable"]]
    matrix = np.vstack((report["matrix"], [0, 0, 0, 1]))
    moving_id, fixed_id = report["old_id"], report["new_id"]
    moving_key, fixed_key = "old_xyz", "new_xyz"
    if inverse:
        # Invert this fit exactly so using the two in succession is consistent.
        # Reverse-direction least squares would have a slightly different answer.
        matrix = np.linalg.inv(matrix)
        moving_id, fixed_id = fixed_id, moving_id
        moving_key, fixed_key = fixed_key, moving_key

    def rms(points):
        residuals = [
            matrix[:3] @ np.r_[p[moving_key], 1.0] - p[fixed_key] for p in points
        ]
        return float(np.sqrt(np.mean(np.sum(np.square(residuals), axis=1))))

    data = {
        "schema_version": "1.1.0",
        "fixed_volume": fixed_id,
        "transformation_matrix": matrix[:3].tolist(),
        "fixed_landmarks": [p[fixed_key] for p in pairs],
        "moving_landmarks": [p[moving_key] for p in pairs],
        "fit": {
            "method": "inverse-of-landmark-fit" if inverse else "landmark-fit",
            "model": "affine",
            "parameters": 12,
            "selection": "forced",
            "landmark_pairs": len(pairs),
            "in_sample_rms": rms(pairs),
            "held_out_rms": rms(test),
        },
    }
    name = report["sample"] + "-" + moving_id + "-to-" + fixed_id + ".json"
    return name, data


def main(schema_path=None):
    folder = OUT / "transforms"
    folder.mkdir(exist_ok=True)
    if schema_path:
        from jsonschema import Draft7Validator

        schema = Draft7Validator(json.loads(Path(schema_path).read_text()))
    for sample in PAIRS:
        report = json.loads((OUT / f"{sample}.json").read_text())
        for inverse in [False, True]:
            filename, data = to_villa(report, inverse=inverse)
            if schema_path:
                schema.validate(data)
            (folder / filename).write_text(
                json.dumps(data, indent=2, allow_nan=False) + "\n"
            )
            print(filename, "RMS", round(data["fit"]["held_out_rms"], 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--schema",
        help="Optional local Villa transform_schema.json, requires jsonschema",
    )
    main(parser.parse_args().schema)
