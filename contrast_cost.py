# SPDX-License-Identifier: MIT
"""Replay the fine CT preflight on the 82 previously examined PHerc0343P fields."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import contrast_census as census
import contrast_probe as probe
import fine_reader as raw
import numpy as np
from field_return import require

RESULT = probe.ROOT / "cost.json"
MODES = ("first_flat", "complete", "center_only", "all_cubes", "whole_crop")


def _replay(site, cubes, warm, *, complete):
    """Supply exactly the cube intersections visible after each scheduling decision."""

    def observe(coord, records):
        base = np.multiply(coord, raw.SIDE)
        for i, support in enumerate(site.pieces):
            if coord not in support:
                continue
            start = np.subtract(site.addresses[i], 6)
            left = np.maximum(start, base)
            right = np.minimum(start + 13, base + raw.SIDE)
            selection = tuple(
                slice(int(a), int(b))
                for a, b in zip(left - start, right - start, strict=True)
            )
            data = cubes[i][selection]
            require(data.size == probe._size(support[coord]), "Cube section mismatch")
            probe._observe(records[i], data, left)
        return True

    return probe._schedule(
        site, observe, complete=complete, cap=site.cubes["chunk_count"], warm=warm
    )


def _validate(outcome, flat):
    require(
        (outcome["status"] == "flat present") == bool(flat)
        and outcome["status"] != "unresolved"
        and (not outcome["complete_requested"] or outcome["all_classified"]),
        "Incorrect field classification",
    )
    for slot, value in enumerate(outcome["decision"]):
        if value != "unknown":
            require(
                (value == "flat") == (slot in flat), "Incorrect control classification"
            )


def _native(cache, site, outcome):
    """When requested, also run the real offline command handler on native blocks."""
    spec = site.meta
    actual = probe.run(
        spec["segment"],
        spec["center_rc"],
        cache,
        complete=outcome["complete_requested"],
    )
    require(
        actual["charged_bytes"] == 0
        and all(actual[k] == v for k, v in outcome.items()),
        "Native evidence or acquisition order differs",
    )


def _payload(count, headers):
    return {
        "chunks": count,
        "header_reads": headers,
        "payload_bytes": count * raw.CHUNK_BYTES + headers * raw.HEADER_BYTES,
    }


def _entries(a):
    return set(map(tuple, a["chunks_zyx"]))


def _field(site, cubes, flat, cache, shared, conditional):
    full = _entries(site.full)
    neighborhoods = _entries(site.cubes)
    central = set(site.pieces[12])
    require(central <= neighborhoods <= full, "Probe outside build footprint")
    static = {"whole_crop": full, "all_cubes": neighborhoods, "center_only": central}
    trace = {}
    for mode in MODES:
        build = mode == "whole_crop" or (
            12 not in flat if mode == "center_only" else not flat
        )
        counts = {"build_if_clear": build}
        for key, available in (
            ("cold", set()),
            ("shared", shared[mode]),
            ("shared_if_clear", conditional[mode]),
        ):
            if mode in static:
                inspected = static[mode]
            else:
                outcome = _replay(site, cubes, available, complete=mode == "complete")
                _validate(outcome, flat)
                if key == "cold" and cache is not None:
                    _native(cache, site, outcome)
                inspected = set(map(tuple, outcome["inspected_zyx"]))
                if mode == "first_flat" and key == "cold":
                    counts["order_zyx"] = outcome["inspected_zyx"]
            require(inspected <= full, "Probe not reusable in full field")
            needed = inspected - available
            if key == "cold":
                counts["cold_if_clear"] = len(full) if build else len(needed)
            if key == "shared_if_clear" and build:
                needed = full - available
            counts[key] = len(needed)
            available.update(needed)
        trace[mode] = counts
    return trace


def replay(cache=None):
    """Compute object counts, optionally cross-checking native local CT on every field."""
    if cache is not None:
        cache = probe._folder(cache)
    source, cubes, truth = census.load(cache)
    pins = probe.known_pins()
    require(
        all(pins[raw.PREFIX + k] == h for k, h in source["sha256"].items()),
        "Unexpected native hashes",
    )
    shared = {m: set() for m in MODES}
    conditional = {m: set() for m in MODES}
    rows = []
    for record, target in zip(source["fields"], truth["fields"], strict=True):
        segment, r, c = record["name"]
        site = probe._site(segment, [r, c])
        ids = record["addresses"]
        require(
            target["name"] == record["name"]
            and site.meta["origin_xyz"][::-1] == record["origin_zyx"]
            and site.meta["shape_zyx"] == record["shape_zyx"]
            and site.addresses == [source["addresses"][i]["zyx"] for i in ids],
            "Mismatched crop or rounded control",
        )
        flat = target["flat_slots"]
        counts = _field(site, cubes[ids], flat, cache, shared, conditional)
        rows.append({"name": record["name"], "flat_slots": flat, "chunks": counts})
    names = [r["name"] for r in rows]
    require(len(names) == 82 and names == sorted(names), "Wrong shared-cache order")
    result = {}
    for mode in MODES:
        by_field = [record["chunks"][mode] for record in rows]
        entry = {"built_if_clear": sum(r["build_if_clear"] for r in by_field)}
        for kind in ("cold", "cold_if_clear", "shared", "shared_if_clear"):
            total = sum(r[kind] for r in by_field)
            entry[kind] = _payload(total, 1 if kind.startswith("shared") else len(rows))
        require(
            len(shared[mode]) == entry["shared"]["chunks"]
            and len(conditional[mode]) == entry["shared_if_clear"]["chunks"],
            "Double counted shared reads",
        )
        result[mode] = entry
    require(
        all(
            k <= shared["whole_crop"] for k in [*conditional.values(), *shared.values()]
        ),
        "Partial reads outside full builds",
    )
    return {
        "format": "contrast-cost-1",
        "credit": probe.CREDIT,
        "sha256": census.PINS,
        "header_bytes": raw.HEADER_BYTES,
        "chunk_bytes": raw.CHUNK_BYTES,
        "field_count": len(rows),
        "any_flat": sum(bool(row["flat_slots"]) for row in rows),
        "center_flat": sum(12 in row["flat_slots"] for row in rows),
        "summary": result,
        "fields": rows,
    }


def verify(cache=None):
    result = replay(cache)
    require(census.encoded(result) == RESULT.read_bytes(), "Changed cost replay")
    return result["summary"]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--cache",
        type=Path,
        help="also compare against an existing 114-block native cache",
    )
    cli.add_argument(
        "--output",
        type=Path,
        help="write a new receipt instead of verifying the published one",
    )
    args = cli.parse_args()
    try:
        if args.output:
            dest = probe._output(args.output, args.cache)
            result = replay(args.cache)
            probe._save(dest, census.encoded(result))
            summary = result["summary"]
        else:
            summary = verify(args.cache)
        print(json.dumps(summary, sort_keys=True, indent=2))
    except (OSError, ValueError, RuntimeError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
