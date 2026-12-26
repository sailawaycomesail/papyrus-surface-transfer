"""Reproduce the two local registrations. Default to bundled evidence, without CT or network."""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from local_ct import inputs
from local_draw import verify as verify_draw
from local_eval import fit, match, measure, site, summary
from local_proof import check_lock, verify_inventory
from local_source import SAMPLES, load
from local_v2 import sizes


def compare(value, reference, label, *, tol=1e-8):
    """Require identical structure and decisions. Allow only specified float roundoff."""
    if (
        type(reference) is dict
        and type(value) is dict
        and value.keys() == reference.keys()
    ):
        for k, v in reference.items():
            compare(value[k], v, f"{label}.{k}", tol=tol)
    elif (
        type(reference) is list and type(value) is list and len(value) == len(reference)
    ):
        for i, v in enumerate(reference):
            compare(value[i], v, f"{label}[{i}]", tol=tol)
    elif (
        type(reference) is float
        and type(value) is float
        and math.isclose(value, reference, rel_tol=1e-12, abs_tol=tol)
    ):
        return
    elif type(value) is not type(reference) or value != reference:
        raise ValueError(f"Mismatch at {label}")


def _replay(sample, rows, records, evidence, model, cache, fetch, workers):
    """Check archived match decisions first, then optionally re-search from raw CT."""
    split = "train" if model is None else "test"
    if len(rows) != len(records) or len(records) != len(evidence):
        raise ValueError("Site count differs")
    raw = None if cache is None else inputs(sample, split, cache, fetch=fetch)
    inventory = sizes() if sample == "PHerc0343P" else None

    def one(i):
        row = rows[i]
        label = f"{sample}.{split}[{i}]"
        absent = (
            inventory is not None and inventory[tuple(x // 2 for x in row["ijk"])] == 0
        )
        e = evidence[i]
        if absent and e["ranges"][0] != 0:
            raise ValueError("Missing source with positive range")
        if model is not None and any(
            (v == "absent_source_object") != absent for v in e["texture"].values()
        ):
            raise ValueError("Unexpected missing-object status")

        def compute(obs):
            return match(row, obs) if model is None else site(sample, row, model, obs)

        saved = compute(e)
        compare(saved, records[i], label)
        if raw is not None:
            a, b = raw.pair(i)
            current = measure(sample, row, a, b, model, missing=absent)
            compare(current, e, label + ".measurement", tol=3e-6)
            observed = compute(current)
            compare(observed, records[i], label + ".full", tol=5e-5)
            return observed
        return saved

    if workers == 1 or raw is None:
        replayed = [one(i) for i in range(len(rows))]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            replayed = list(pool.map(one, range(len(rows))))
    return replayed, raw.verify_reads() if raw is not None else 0


def verify(cache_train=None, cache_test=None, *, fetch=False, workers=1):
    """Replay training before test. No held-out data enter a model fit."""
    if (cache_train is None) != (cache_test is None) or (fetch and cache_train is None):
        raise ValueError("Supply two separate cache directories for CT replay")
    if type(fetch) is not bool or type(workers) is not int or not 1 <= workers <= 4:
        raise ValueError("Expected boolean fetch and one to four workers")
    if cache_train is not None:
        a, b = Path(cache_train).resolve(), Path(cache_test).resolve()
        if a.is_relative_to(b) or b.is_relative_to(a):
            raise ValueError("Training and test cache paths must be disjoint")
    verify_inventory()
    drawn = verify_draw()["samples"]
    train = load("training")
    train_evidence = load("train_measurements")
    result = {
        "mode": "archived measurements" if cache_train is None else "CT replay",
        "pretest_sha256": check_lock(train),
        "samples": {},
    }
    for s in SAMPLES:
        rows = [p for p in drawn[s]["rows"] if p["split"] == "train"]
        replayed, n = _replay(
            s,
            rows,
            train[s]["rows"],
            train_evidence[s],
            None,
            cache_train,
            fetch,
            workers,
        )
        model = fit(replayed)
        compare(
            model,
            train[s]["fit"],
            s + ".fit",
            tol=3e-4 if cache_train is not None else 1e-8,
        )
        result["samples"][s] = {"fit": model, "training_input_files": n}
    # Use the exact pretest matrices for scoring, including on a different BLAS build.
    test = load("testing")
    test_evidence = load("test_measurements")
    a, b = load("train_bytes"), load("test_bytes")
    if a.keys() & b.keys():
        raise ValueError("Input byte overlap")
    for s in SAMPLES:
        rows = [p for p in drawn[s]["rows"] if p["split"] == "test"]
        frozen = train[s]["fit"]
        replayed, n = _replay(
            s,
            rows,
            test[s]["rows"],
            test_evidence[s],
            frozen,
            cache_test,
            fetch,
            workers,
        )
        scores = summary(replayed, frozen)
        compare(
            scores,
            test[s]["summary"],
            s + ".summary",
            tol=5e-5 if cache_test is not None else 1e-8,
        )
        result["samples"][s].update(summary=scores, test_input_files=n)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--verify",
        action="store_true",
        help="Check the frozen study without writing a report (default)",
    )
    mode.add_argument(
        "--out",
        type=Path,
        help="Also write fits and all group summaries to a new JSON file",
    )
    p.add_argument(
        "--cache-train", type=Path, help="Recompute from training CT in this directory"
    )
    p.add_argument(
        "--cache-test", type=Path, help="Recompute from test CT in a separate directory"
    )
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Allow missing CT ranges from the pinned public S3 objects (~576 MiB total)",
    )
    p.add_argument(
        "--workers",
        type=int,
        choices=range(1, 5),
        default=1,
        help="Concurrent CT jobs, default 1",
    )
    args = p.parse_args()
    if args.out and args.out.exists():
        p.error("Output already exists")
    try:
        report = verify(
            args.cache_train, args.cache_test, fetch=args.fetch, workers=args.workers
        )
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="\n") as out:
            json.dump(report, out, sort_keys=True, indent=2, allow_nan=False)
            out.write("\n")
    print(report["mode"], "verified")
    for sample, data in report["samples"].items():
        s = data["summary"]["overall"]
        print(
            sample,
            f"{data['fit']['reliable']} reliable training matches",
            f"{s['geometry']['common']}/{s['sites']} test matches",
            f"{s['texture']['common']}/{s['sites']} test CT comparisons",
        )
        print(
            "Median distances (voxels)",
            *(f"{k} {v['median']:.4f}" for k, v in s["geometry"]["summary"].items()),
        )


if __name__ == "__main__":
    main()
