# SPDX-License-Identifier: MIT
"""Reproduce the blank-band audit and a separate controlled deletion test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from band_calibrate import fit
from band_guard import compare, convert, require
from band_source import Archive, BANDS, SCANS, ROOT, locations, prepare, inventory

STUDY = ROOT / "study.json"
MODES = ("center", "perimeter", "known")


def errors(truth, prediction):
    info = compare(truth, prediction)
    return [info["different"], info["absolute_sum"], info["maximum"]]


def measure(archive, letter, mode, y, x):
    scan = BANDS[letter][0]
    low, width = SCANS[scan][3:5]
    observed, raw, first, a, b, missing = archive.window(letter, y, x, mode)
    i, j = a - first, b - first
    simulated = mode == "known"
    # Pass a copy to the filter. In simulated trials, the reference bytes are
    # concealed up front. The true interval is read for evaluation only below.
    visible = observed.copy()
    if simulated:
        visible[i:j] = 0
    try:
        arrays, report = prepare(
            letter, y, x, first, a, b, visible, raw, missing, simulated=simulated
        )
    except ValueError as exc:
        if str(exc) not in (
            "Different flanking bytes. Check the registration, masking and intensity law.",
            "Alternate source has one or more empty planes",
            "Ambiguous slice order on a flank",
            "Observed band contains signal. Refusing to replace it.",
        ):
            raise
        arrays = None
        refusal = str(exc)
    result = {
        "band": letter,
        "tile_yx": [y, x],
        "test": mode,
        "span": [a, b],
        "masked_absent": missing,
        "positions": (j - i) * 128**2,
        "decision": "emit" if arrays is not None else "decline",
    }
    if arrays is not None:
        result["nonzero_from_source"] = report["nonzero_from_source"]
        result["minimum_nonzero_on_plane"] = report[
            "minimum_nonzero_per_replaced_plane"
        ]
    else:
        result["reason"] = refusal
    if simulated:
        truth = observed[i:j]
        # Round to nearest. There are no half ties with an odd denominator.
        length = len(truth) + 1
        t = np.arange(1, length, dtype="i4")[:, None, None]
        interp = (
            ((length - t) * visible[i - 1] + t * visible[j] + length // 2) // length
        ).astype("u1")
        scores = {
            "zero": errors(truth, np.zeros_like(truth)),
            "high_byte": errors(truth, raw[i:j] >> 8),
            "linear": errors(truth, interp),
        }
        if arrays is not None:
            scores["guarded"] = errors(truth, arrays["restored"][i:j])
        result["hidden_errors"] = scores
    else:
        converted = convert(raw, low, width)
        idx = np.r_[0:i, j : len(raw)]
        truth = observed[idx]
        change = truth != converted[idx]
        result["band_nonzero_observed"] = int(np.count_nonzero(observed[i:j]))
        result["both_boundaries_visible"] = bool(
            observed[i - 1].any() and observed[j].any()
        )
        result["flank_positions"] = int(truth.size)
        result["flank_nonzero"] = int(np.count_nonzero(truth))
        result["errors_on_positive_flank"] = int(
            np.count_nonzero(change & (truth != 0))
        )
        result["flank_errors"] = {
            "zero": errors(truth, np.zeros_like(truth)),
            "high_byte": errors(truth, raw[idx] >> 8),
            "converted": errors(truth, converted[idx]),
        }
        # Exclude only the ends of each visible interval for the two shifts.
        q = np.r_[1 : i - 1, j + 1 : len(raw) - 1]
        result["shift_positions"] = len(q) * 128**2
        result["shift_errors"] = {
            str(offset): errors(observed[q], converted[q + offset])
            for offset in (-1, 0, 1)
        }
    return result


def replay(archive):
    fits = {}
    for key, z in [("7", 32), ("3", 13)]:
        center = SCANS[key][0]
        m, _ = archive.plane_block("mask" + key, z, center, center)
        s, _ = archive.plane_block("source" + key, z, center, center)
        params = fit(s, m)
        require(params == SCANS[key][3:5], "Different calibration")
        fits[key] = list(params)
    rows = []
    for mode in MODES:
        for letter in BANDS:
            for y, x in locations(letter, mode):
                rows.append(measure(archive, letter, mode, y, x))
    return {
        "format": "ct-band-study-1",
        "calibration": fits,
        "error_fields": ["different_bytes", "sum_absolute_error", "max_absolute_error"],
        "rows": rows,
    }


def summarize(study):
    rows = study["rows"]
    expected = [
        (m, l, list(rc)) for m in MODES for l in BANDS for rc in locations(l, m)
    ]
    require(
        [(q["test"], q["band"], q["tile_yx"]) for q in rows] == expected,
        "Incomplete or different case roster",
    )
    require(
        study["calibration"] == {k: list(v[3:5]) for k, v in SCANS.items()},
        "Unexpected fit",
    )
    summary = {}
    for mode in MODES:
        items = [r for r in rows if r["test"] == mode]
        emitted = [r for r in items if r["decision"] == "emit"]
        require(
            all(r["decision"] in ("emit", "decline") for r in items),
            "Unexpected decision",
        )
        result = {
            "trials": len(items),
            "emitted": len(emitted),
            "declined": len(items) - len(emitted),
            "emitted_positions": sum(r["positions"] for r in emitted),
        }
        if mode == "known":
            result["stored_references"] = sum(not r["masked_absent"] for r in items)
            require(
                all(not r["masked_absent"] for r in emitted), "Unobserved reference"
            )
            result["exact"] = sum(
                r["hidden_errors"]["guarded"][0] == 0 for r in emitted
            )
            for key in ("zero", "linear", "high_byte", "guarded"):
                result[key + "_absolute_error"] = sum(
                    r["hidden_errors"][key][1] for r in emitted
                )
        else:
            require(
                all(
                    r["flank_errors"]["converted"] == [0, 0, 0]
                    and r["band_nonzero_observed"] == 0
                    for r in emitted
                ),
                "Unjustified emission",
            )
            result["nonzero_from_source"] = sum(
                r["nonzero_from_source"] for r in emitted
            )
            result["positions_in_existing_chunks"] = sum(
                r["positions"]
                - 128**2
                * sum(
                    max(
                        0, min(r["span"][1], 128 * (z + 1)) - max(r["span"][0], 128 * z)
                    )
                    for z in r["masked_absent"]
                )
                for r in emitted
            )
            result["observed_nonzero_inside"] = sum(
                r["band_nonzero_observed"] for r in items
            )
            result["flank_nonzero"] = sum(r["flank_nonzero"] for r in items)
            result["positive_mismatch"] = sum(
                r["errors_on_positive_flank"] for r in items
            )
            result["flank_mismatch"] = sum(
                r["flank_errors"]["converted"][0] for r in items
            )
            result["visible_boundaries"] = sum(
                r["both_boundaries_visible"] for r in items
            )
        summary[mode] = result
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache",
        type=Path,
        help="Replay from the original private chunks instead of checking the table only",
    )
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="If authorized, retrieve missing EduceLab-Scrolls inputs",
    )
    args = parser.parse_args()
    if args.fetch and not args.cache:
        parser.error("Select a private --cache for missing inputs")
    inventory()
    published = json.loads(STUDY.read_bytes())
    if args.cache:
        actual = replay(Archive(args.cache, args.fetch))
        require(actual == published, "Different primary or secondary result")
        print("Recomputed all rows from the original inputs")
    else:
        print("Offline summary of published rows only")
    print(json.dumps(summarize(published), indent=2))
