# SPDX-License-Identifier: MIT
"""Replay the follow-up locally. Add --cache to remeasure raw CT, --fetch to allow downloads."""

import argparse
import base64
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from local_ct import volume
from local_replay import compare
from local_source import SAMPLES, checked, load
from shift_measure import observe, read
from shift_plan import ROOT, plan
from shift_profile import score
from shift_score import evaluate


def document(name):
    return json.loads((ROOT / (name + ".json")).read_bytes())


def no_overlap(previous, current):
    """Discard only identical shard indexes. Reject even partial overlap of payload spans."""
    spans = defaultdict(list)
    for fold, ledger in enumerate((previous, current)):
        for k, (n, sha) in ledger.items():
            if not (isinstance(n, int) and n > 0 and len(sha) == 64):
                raise ValueError("Invalid byte ledger")
            if "/0/c/" in k:
                key, limits = k.rsplit(".", 1)
                if limits == "-65540":
                    if n != 65540 or (k in previous and previous[k] != [n, sha]):
                        raise ValueError("Changed shard index")
                    continue
                start, end = map(int, limits.split("-"))
                if start < 0 or end - start + 1 != n:
                    raise ValueError("Invalid byte span")
            else:
                key, start, end = k, 0, n - 1
            spans[key].append((start, end, fold))
    for key, ranges in spans.items():
        last = [-1, -1]
        for start, end, fold in sorted(ranges):
            if start <= last[1 - fold] or (fold == 1 and start <= last[fold]):
                raise ValueError(f"Overlapping CT payloads under {key}")
            last[fold] = max(last[fold], end)


def earlier():
    ledgers = [
        load("train_bytes"),
        load("test_bytes"),
        json.loads((ROOT.parent / "slices" / "surface_bytes.json").read_bytes()),
    ]
    merged = {}
    for ledger in ledgers:
        for k, entry in ledger.items():
            if merged.setdefault(k, entry) != entry:
                raise ValueError("Earlier byte ledger changed")
    return merged


def measure(draw, cache, fetch, workers):
    pins = document("payloads")
    reads = set()
    output = {}
    for sample, rows in draw.items():
        old, new = (
            volume(sample, k, cache, fetch=fetch, pins=pins) for k in ("old", "new")
        )

        def one_site(row, sample=sample, old=old, new=new):
            return observe(sample, row, *read(row, old, new))

        with ThreadPoolExecutor(max_workers=workers) as executor:
            output[sample] = list(executor.map(one_site, rows))
        for reader in (old, new):
            reads.update(k for k, v in reader.reads.items() if v != "absent")
    if reads != set(pins):
        raise ValueError("Incomplete new byte ledger")
    return output


def verify(cache=None, fetch=False, workers=1):
    if fetch and not cache:
        raise ValueError("Choose a cache directory before fetching")
    if type(workers) != int or not 1 <= workers <= 4:
        raise ValueError("Use 1 to 4 workers")
    lock = document("lock")
    for k, sha in lock["sha256"].items():
        path = ROOT.parent.parent / k
        if path.resolve().is_relative_to(ROOT.parent.parent):
            checked(path, sha)
        else:
            raise ValueError("Outside repository")
    draw = plan()
    compare(draw, document("requests"), "requests")
    compare({s: score(s) for s in SAMPLES}, document("selection"), "selection")
    no_overlap(earlier(), document("payloads"))
    evidence = document("evidence")
    for rows in evidence.values():
        for record in rows:
            for p in record["panels"].values():
                if p is not None and len(base64.b64decode(p, validate=True)) != 289:
                    raise ValueError("Wrong surface panel dimensions")
    if cache:
        measured = measure(draw, cache, fetch, workers)
        compare(measured, evidence, "CT", tol=2e-7)
    sites, summary = evaluate(draw, evidence)
    compare(sites, document("sites"), "sites")
    compare(summary, document("summary"), "summary")
    return {
        s: {g: r["error"]["median"] for g, r in v["group"].items()}
        for s, v in summary.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache", type=Path, help="remeasure all 224 sites using this CT cache"
    )
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="download missing pinned public CT into --cache",
    )
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    print(json.dumps(verify(**vars(args)), indent=2, allow_nan=False))
