"""Score every prospectively selected site offline, including unmatchable windows."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from hashlib import sha256

import numpy as np
from coverage_measure import CYCLE, TOLERANCE
from coverage_plan import (
    MASKS,
    PER_GRID,
    ROOT,
    SAMPLES,
    STRESS,
    check_plan,
    digest,
    path_for,
    verify_freeze,
)
from register import MIN_NCC
from selected_support import load_mask, read
from transfer import mapping

REPORT = ROOT / "summary.json"
SCREENS = {"all": 1, "hull": 3, "signal": 13, "strict": 15}
ARMS = ("primary", "signal_only", "missing_signal")
BLANK_SHA = sha256(bytes(192 * 64 * 64)).hexdigest()


def policy(code, name):
    rule = SCREENS[name]
    return (code & rule) == rule


def check_quality(m, prediction, actual_center):
    """Rebuild all flags independently from peak and cycle measurements."""
    forward = bool(m["peak"] >= MIN_NCC and not m["edge"])
    if forward != m["forward"]:
        raise ValueError("Incorrect forward gate")
    if forward:
        back = bool(
            m["reverse_peak"] >= MIN_NCC
            and not m["reverse_edge"]
            and m["closure"] <= CYCLE
        )
        error = np.linalg.norm(prediction - (actual_center + np.array(m["delta_xyz"])))
        if not np.isclose(error, m["error"], atol=1e-5, rtol=0):
            raise ValueError("Distance differs from selected transform")
    else:
        if any(
            m[k] is not None
            for k in ("reverse_peak", "reverse_edge", "closure", "error")
        ):
            raise ValueError("Unexpected estimate after rejected forward match")
        back = False
    if (
        back != m["reciprocal"]
        or bool(back and m["error"] <= TOLERANCE) != m["supported"]
    ):
        raise ValueError("Invalid reciprocal or support flag")
    for key in ("uv_selected", "uv_unchanged", "cube_selected", "cube_unchanged"):
        if m[key] is not None and not (-1.000001 <= m[key] <= 1.000001):
            raise ValueError("Invalid texture correlation")
    for key in ("source_sha256", "target_sha256"):
        if len(bytes.fromhex(m[key])) != 32:
            raise ValueError("Invalid window hash")


def observations(sample):
    path = path_for(sample)
    doc = read(path)
    check_plan(sample, doc)
    measured = read(ROOT / (sample + "-ct.json"))
    if digest(path) != measured["plan_sha256"]:
        raise ValueError("Unmatched site plan")
    possible = set(read(ROOT / "possible-blank.json")[sample])
    record = read(MASKS)["samples"][sample]
    masks = {g["segment"]: load_mask(g) for g in record["grids"]}
    centers = np.array([s["block_zyx"][::-1] for s in doc["sites"]]) * 64 + 31.5
    reg, model, f = mapping(sample)
    if (doc["source"], doc["target"], doc["model"]) != (
        reg["old_id"],
        reg["new_id"],
        model,
    ):
        raise ValueError("Transform provenance mismatch")
    rows = []
    counts = defaultdict(int)
    for i, (site, m, pred) in enumerate(
        zip(doc["sites"], measured["observations"], f(centers), strict=True)
    ):
        if site["block_zyx"] != m["block_zyx"]:
            raise ValueError("Different window")
        seg, arm, code = site["segment"], site["arm"], site["flags"]
        if code != masks[seg][tuple(site["rc"])] or code & 1 == 0:
            raise ValueError("Invalid grid flag")
        if (
            arm not in ARMS
            or (arm == "signal_only" and code != 13)
            or (arm == "missing_signal" and code & 12 == 12)
        ):
            raise ValueError("Invalid arm")
        counts[seg, arm] += 1
        if counts[seg, arm] > (PER_GRID if arm == "primary" else STRESS):
            raise ValueError("Too many observations")
        check_quality(m, pred, centers[i])
        rows.append(
            {**site, **m, "sample": sample, "index": i, "possible_blank": i in possible}
        )
    if {s for s, a in counts if a == "primary"} != set(masks):
        raise ValueError("Primary evaluation does not cover every grid")
    return rows


def fraction(a, b):
    return a / b if b else None


def error_stats(errors):
    if not errors:
        return dict(n=0, median=None, p95=None, maximum=None, over_two=0)
    return dict(
        n=len(errors),
        median=float(np.median(errors)),
        p95=float(np.percentile(errors, 95)),
        maximum=float(max(errors)),
        over_two=sum(v > TOLERANCE for v in errors),
    )


def texture(rows, view):
    a, b = view + "_unchanged", view + "_selected"
    pairs = [(r[a], r[b]) for r in rows if r[a] is not None and r[b] is not None]
    x, y = zip(*pairs) if pairs else ([], [])
    return dict(
        paired=len(pairs),
        missing=len(rows) - len(pairs),
        unchanged_median=float(np.median(x)) if pairs else None,
        selected_median=float(np.median(y)) if pairs else None,
        selected_higher=sum(t > s for s, t in pairs),
    )


def measures(rows):
    count = len(rows)
    supported = sum(r["supported"] for r in rows)
    return dict(
        sites=count,
        supported=supported,
        unsupported=count - supported,
        supported_fraction=fraction(supported, count),
        zero_source=sum(r["source_sha256"] == BLANK_SHA for r in rows),
        zero_target=sum(r["target_sha256"] == BLANK_SHA for r in rows),
        forward=error_stats([r["error"] for r in rows if r["forward"]]),
        reciprocal=error_stats([r["error"] for r in rows if r["reciprocal"]]),
        cube=texture(rows, "cube"),
        surface=texture(rows, "uv"),
    )


def screen(rows):
    qualified = sum(r["supported"] for r in rows)
    output = {}
    for name in SCREENS:
        keep = [r for r in rows if policy(r["flags"], name)]
        val = measures(keep)
        val.update(
            sample_fraction=fraction(len(keep), len(rows)),
            recovered_fraction=fraction(val["supported"], qualified),
            supported_lost=qualified - val["supported"],
            unsupported_removed=len(rows) - qualified - val["unsupported"],
        )
        output[name] = val
    return output


def summarize(rows):
    primary = [r for r in rows if r["arm"] == "primary"]
    return dict(
        primary=screen(primary),
        primary_without_possible_blanks=screen(
            [r for r in primary if not r["possible_blank"]]
        ),
        by_code={
            str(k): measures([r for r in primary if r["flags"] == k])
            for k in sorted({r["flags"] for r in primary})
        },
        extra={arm: measures([r for r in rows if r["arm"] == arm]) for arm in ARMS[1:]},
    )


def full_report():
    verify_freeze()
    records = {s: observations(s) for s in SAMPLES}
    all_rows = [row for rows in records.values() for row in rows]
    scans = {s: summarize(rows) for s, rows in records.items()}
    segments = {}
    for sample, rows in records.items():
        groups = defaultdict(list)
        for r in rows:
            if r["arm"] == "primary":
                groups[r["segment"]].append(r)
        segments[sample] = {
            seg: {
                k: {
                    m: info[m]
                    for m in ("sites", "supported", "unsupported", "supported_lost")
                }
                for k, info in screen(group).items()
            }
            for seg, group in sorted(groups.items())
        }
    return dict(
        freeze_sha256=digest(ROOT / "freeze.json"),
        samples=scans,
        overall=summarize(all_rows),
        primary_by_grid=segments,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--save", action="store_true", help="Write the summary to the results directory"
    )
    args = ap.parse_args()
    report = full_report()
    raw = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.save:
        REPORT.write_text(raw)
    elif json.loads(raw) != read(REPORT):
        raise ValueError("Different results from the archived summary")
    for group, info in [
        ("All five scans", report["overall"]),
        *report["samples"].items(),
    ]:
        print(group)
        for key, m in info["primary"].items():
            print(
                f"  {key:8} retained {m['sites']:4}, supported {m['supported']:4}, unsupported {m['unsupported']:3}, lost {m['supported_lost']:3}"
            )
