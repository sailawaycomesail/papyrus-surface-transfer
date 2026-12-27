# SPDX-License-Identifier: MIT
"""Replay the PHerc0343P page-order challenge on four pinned surface tiles.

Use --cache DIR --fetch once to read 7,733,248 bytes from public S3, then
--cache DIR for offline replay. This benchmark injects transfer errors. It
does not infer anatomy or establish that any released data had bad ordering.
"""

import argparse
import hashlib
import http.client
import json
from pathlib import Path

import numpy as np

from depthink import order_card, restore

ROOT = Path(__file__).resolve().parent / "results/depthink/trial"
HOST = "vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
PLAN = "d97ab0d2bddb42381179173ffd381e28f68f568f9162933372314408cae212ec"
SIZE = 118 * 128 * 128


def sha(data):
    return hashlib.sha256(data).hexdigest()


def plan():
    raw = (ROOT / "plan.json").read_bytes().replace(b"\r\n", b"\n")
    if sha(raw) != PLAN:
        raise ValueError("Changed trial plan.")
    return json.loads(raw)


def download(site):
    """Request only the exact uncompressed object and revision in the plan."""
    quoted = '"' + site["etag"] + '"'
    conn = http.client.HTTPSConnection(HOST, timeout=35)
    try:
        conn.request("GET", "/" + site["key"], headers={"If-Match": quoted})
        r = conn.getresponse()
        if (
            r.status != 200
            or r.getheader("ETag") != quoted
            or r.getheader("Content-Length") != str(SIZE)
        ):
            raise ValueError(f"Unexpected S3 response ({r.status}).")
        return r.read(SIZE + 1)
    finally:
        conn.close()


def tile(site, cache, fetch, expected):
    p = cache / (sha(site["key"].encode()) + ".bin")
    if p.exists():
        with p.open("rb") as f:
            raw = f.read(SIZE + 1)
        save = False
    elif fetch:
        raw = download(site)
        save = True
    else:
        raise ValueError("Missing trial tile. Use --fetch to populate the cache.")
    if len(raw) != SIZE or sha(raw) != expected:
        raise ValueError("Tile changed or incomplete. Check the local cache.")
    if save:
        with p.open("xb") as f:
            f.write(raw)
    return np.frombuffer(raw, dtype=np.uint8).reshape(118, 128, 128)


def permutations(n):
    idx = np.arange(n)
    return {
        "as_saved": idx,
        "reverse": idx[::-1],
        "decimal_names": np.array(sorted(range(n), key=lambda i: str(i + 1))),
        "pcg64": np.random.Generator(np.random.PCG64(20261227)).permutation(n),
        "even_odd": np.r_[idx[::2], idx[1::2]],
    }


def controls(a, card):
    changed = a.copy()
    changed[0, 0, 0] ^= 1
    repeated = a.copy()
    repeated[1] = repeated[0]
    digest = card["stack_sha256"]
    altered = ("0" if digest[0] != "0" else "1") + digest[1:]
    return {
        "one_bit": (changed, card),
        "duplicate": (repeated, card),
        "missing": (a[:-1], card),
        "width": (a[:, :, :-1], card),
        "wrong_card_digest": (a, dict(card, stack_sha256=altered)),
    }


def evaluate(a):
    """Use a trusted order, no optional metadata, and independently invert each shuffle."""
    result = {
        "shape": list(a.shape),
        "sha256": sha(a),
        "distinct_pages": len({sha(page) for page in a}),
        "orders": {},
        "refusals": {},
    }
    try:
        card = order_card(a)
    except ValueError as exc:
        result["reference_refused"] = str(exc)
        return result
    for name, perm in permutations(len(a)).items():
        observed = a[perm]
        before = sha(observed)
        try:
            out, take, mask = restore(observed, card)
        except ValueError as exc:
            result["orders"][name] = {"error": str(exc)}
            continue
        result["orders"][name] = {
            "exact": bool(
                out.dtype == a.dtype
                and np.array_equal(out, a)
                and mask is None
                and sha(observed) == before
            ),
            "positions": take == np.argsort(perm).tolist(),
            "input_sha256": before,
        }
    for name, (obs, check) in controls(a, card).items():
        try:
            restore(obs, check)
        except ValueError as exc:
            result["refusals"][name] = str(exc)
        else:
            result["refusals"][name] = None
    return result


def report(trial, stacks):
    sections = {}
    for label, (lo, hi) in trial["windows"].items():
        rows = [evaluate(stack[lo:hi]) for stack in stacks]
        sections[label] = {
            "sites": rows,
            "planned_per_type": len(rows) * 5,
            "exact_orders": sum(
                x.get("exact") is True and x.get("positions") is True
                for row in rows
                for x in row["orders"].values()
            ),
            "controls_refused": sum(
                error is not None for row in rows for error in row["refusals"].values()
            ),
        }
    return {"plan_sha256": PLAN, "credits": trial["credits"], **sections}


def main():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument(
        "--cache", required=True, type=Path, help="Directory for four pinned tiles."
    )
    ap.add_argument(
        "--fetch", action="store_true", help="Download missing tiles from S3."
    )
    args = ap.parse_args()
    trial = plan()
    expected = json.loads((ROOT / "results.json").read_bytes())
    if args.fetch:
        args.cache.mkdir(parents=True, exist_ok=True)
    stacks = [
        tile(site, args.cache, args.fetch, row["sha256"])
        for site, row in zip(trial["sites"], expected["primary"]["sites"], strict=True)
    ]
    actual = report(trial, stacks)
    if actual != expected:
        raise ValueError("Trial differs from the published results.")
    for label in trial["windows"]:
        s = actual[label]
        total = s["planned_per_type"]
        print(
            f"{label}  {s['exact_orders']}/{total} exact orders, {s['controls_refused']}/{total} controls refused"
        )


if __name__ == "__main__":
    try:
        main()
    except (http.client.HTTPException, OSError, ValueError) as exc:
        if isinstance(exc, OSError):
            raise SystemExit(
                "Check the trial cache and network availability."
            ) from None
        raise SystemExit(str(exc)) from None
