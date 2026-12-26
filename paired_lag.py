"""Explore depth disagreement within a PHerc0841 texture window.

Uses the paired trial's frozen lateral coordinates. No lag changes a trial
score or a saved surface. Prepared with OpenAI Codex. See PAIRED_LAG.md.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from paired_coords import check, interpolate, predict
from paired_layers import (
    address,
    detail,
    evaluate,
    required,
    rounded,
    tile_key,
    windows,
)
from paired_window import Inputs

CASE = ("20260221022814", 8)


def normalize(a):
    x = a - a.mean(axis=-1, keepdims=True)
    norm = np.sqrt(np.sum(x * x, axis=-1, keepdims=True))
    check(np.all(norm > 0), "Constant depth block")
    return x / norm


def compare(replacement, original, start=24, stop=85, span=24, columns=16):
    """For each fixed block compare the same depth support at every lag."""
    check(
        original.shape == replacement.shape == (109, 64, 64)
        and 0 <= span <= start < stop <= 109 - span
        and columns in (16, 64),
        "Invalid depth comparison",
    )

    def blocks(stack):
        panel = stack.reshape(stop - start, 4, 16, 64 // columns, columns)
        matrix = panel.transpose(1, 3, 0, 2, 4).reshape(4, 64 // columns, -1)
        return normalize(matrix)

    ref = blocks(replacement[start:stop])
    scores = np.stack(
        [
            np.sum(ref * blocks(original[start + lag : stop + lag]), axis=-1)
            for lag in range(-span, span + 1)
        ]
    )
    return scores.argmax(axis=0) - span, scores.max(axis=0), scores[span]


def measure(inputs, record, window, focus):
    check(
        record["sample"] == "PHerc0841" and window["chunks"] == [window["tile"]],
        "Expected one PHerc0841 tile on each side",
    )
    raw = {k: inputs.read(k) for k in required(record, window)}
    stats, means, mask = evaluate(record, window, raw.__getitem__)
    check(mask.all() and "failure" not in stats, "Incomplete paired window")
    info = {
        **address(record, window),
        "detail_r": {k: stats["detail"][k] for k in ("affine", "villa")},
        "replacement_detail_sd": float(detail(means, mask)[0].std()),
    }

    def stack(role):
        layer = record["layers"][role]
        check(
            layer["compressor"] is None and layer["chunks"] == [109, 128, 128],
            "Unexpected raw stack layout",
        )
        key = tile_key(layer, window["tile"])
        return np.frombuffer(raw[key], dtype=np.uint8).reshape(109, 128, 128)

    ref = stack("replacement")[:, 32:96, 32:96].astype(float)
    src = np.moveaxis(stack("target"), 0, -1)
    grids = predict(record["model"], window)
    if focus:
        info["replacement_counts"] = {
            "samples": int(ref.size),
            "zeros": int(np.count_nonzero(ref == 0)),
            "saturated": int(np.count_nonzero(ref == 255)),
        }
    for k in ("villa", "affine"):
        coords = grids[k] - 128 * np.array(window["tile"])
        old = np.moveaxis(interpolate(src, coords), -1, 0)
        lag, peak, zero = compare(ref, old)
        entry = {
            "lag_sd": float(lag.std()),
            "mean_peak_r": float(peak.mean()),
        }
        if focus:
            entry.update(lag=lag.tolist(), peak_r=peak.tolist(), zero_r=zero.tolist())
            # Pool each 16-row band separately and vary the shared depth support.
            stripes = []
            for start, stop, span in ((24, 85, 24), (40, 69, 16), (16, 93, 16)):
                z, r, _ = compare(ref, old, start, stop, span, columns=64)
                stripes.append(
                    {
                        "first_plane": start,
                        "last_plane": stop - 1,
                        "max_abs_lag": span,
                        "lag": z[:, 0].tolist(),
                        "peak_r": r[:, 0].tolist(),
                    }
                )
            entry["stripes"] = stripes
        info[k] = entry
    return info


def run(cache, all_fields=False, fetch=False):
    inputs = Inputs(cache, fetch)
    case, other = None, []
    for record, window in windows():
        if record["sample"] != "PHerc0841":
            continue
        if (record["segment"], window["stratum"]) == CASE:
            check(window["tile"] == [23, 27], "Unexpected focus tile")
            case = measure(inputs, record, window, True)
        elif all_fields:
            other.append(measure(inputs, record, window, False))
    check(case is not None, "Missing focus window")
    result = {
        "scope": "Exploratory only. Original coordinates unchanged. A positive lag samples higher numbered planes in the historical render.",
        "case": case,
    }
    if all_fields:
        check(len(other) == 23, "Expected 23 other PHerc0841 windows")
        all_rows = [case, *other]
        result["comparison"] = {
            "count_including_case": len(all_rows),
            "median_villa_lag_sd": float(
                np.median([row["villa"]["lag_sd"] for row in all_rows])
            ),
            "median_villa_mean_peak_r": float(
                np.median([row["villa"]["mean_peak_r"] for row in all_rows])
            ),
            "median_replacement_detail_sd": float(
                np.median([row["replacement_detail_sd"] for row in all_rows])
            ),
            "other_windows": other,
        }
    return rounded(result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cache", type=Path, required=True, help="local mirror root above PHerc0841"
    )
    p.add_argument(
        "--fetch",
        action="store_true",
        help="download missing pinned public layers into a separate cache",
    )
    p.add_argument(
        "--all-0841",
        dest="all_fields",
        action="store_true",
        help="include the other 23 PHerc0841 windows",
    )
    args = p.parse_args()
    try:
        doc = run(args.cache, args.all_fields, args.fetch)
    except (ValueError, OSError, RuntimeError) as exc:
        p.exit(
            1,
            "Stopped. "
            + (
                str(exc)
                if isinstance(exc, ValueError)
                else "Check cache access and connectivity."
            )
            + "\n",
        )
    print(json.dumps(doc, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
