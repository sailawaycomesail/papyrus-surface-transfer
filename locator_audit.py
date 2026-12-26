# SPDX-License-Identifier: MIT
"""Check every case against direct search and the paired report. No CT reads."""

import argparse
from collections import Counter
from math import dist
from pathlib import Path

from compass_oracle import evaluate
from field_locator import RESULTS, details
from field_project import check, read, write_doc
from locator_benchmark import summary
from inspect_surface import REQUIRED


def overlaps(first, second):
    a, r, c = first
    b, i, j = second
    return max(abs(i - r), abs(j - c)) <= a + b


def audit():
    requests = read(RESULTS / "requests.json")
    outcomes = read(RESULTS / "outcomes.json")
    answers, checks = evaluate(requests)
    study = read(RESULTS / "study.json")
    seen = set()
    intersection = set()
    old_only = []
    new_only = Counter()
    supported = []
    unsupported = []
    steps = []
    for original, row in zip(answers["rows"], outcomes["rows"], strict=True):
        s, seg = row["sample"], row["segment"]
        check(s == original["sample"] and seg == original["segment"], "Wrong surface")
        seed = original["starter"]
        for q, pick, val in zip(
            original["queries"], original["answers"], row["records"], strict=True
        ):
            check(q == val["q"] and not overlaps([0, *q], seed), "Wrong request")
            entry = val["locator"]
            check(pick == (entry[0] if entry else None), "Choice mismatch")
            if val["flags"] != REQUIRED:
                check(not entry, "Negative accepted")
                unsupported.append(val)
                continue
            supported.append(val)
            if pick:
                address = (s, seg, *pick)
                seen.add(address)
                if overlaps(pick, seed):
                    intersection.add(address)
                if pick[1:] != q:
                    steps.append(dist(pick[1:], q))
            nearest = val["nearest"]
            before = False
            reason = "No square"
            if nearest:
                candidate, status = nearest
                shift = max(map(abs, details(q, candidate)["shift_rc"]))
                reason = (
                    status
                    if shift < candidate[0]
                    else "Edge"
                    if shift == candidate[0]
                    else "Outside"
                )
                before = reason == "OK"
            after = bool(entry and entry[1] == "OK")
            if before and not after:
                old_only.append([s, seg, q])
            if after and not before:
                new_only[reason] += 1
    check(
        study["supported"] == summary(supported)
        and study["negative"] == summary(unsupported),
        "Paired summary changed",
    )
    return {
        "direct": checks,
        "distinct_accepted_fields": len(seen),
        "distinct_fields_overlapping_starter": len(intersection),
        "shifted": len(steps),
        "max_shift_grid_units": max(steps),
        "locator_only_by_nearest_outcome": dict(new_only),
        "nearest_only": old_only,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    out = p.parse_args().output
    check(not out.exists() and not out.is_symlink(), "Choose a new path")
    write_doc(out, audit())
