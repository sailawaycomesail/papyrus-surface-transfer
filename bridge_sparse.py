"""Handle confirmed absent level-2 chunks in the pinned 9B reference Zarr.

The first replay stopped at a 404 for the second field. No site is replaced.
Check both HTTP GET and HEAD before applying the array's explicit zero fill.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
import requests

import bridge_trial as trial
import ct
from bridge_protocol import ROOT
from bridge_volume import read, require
from nine_render import META, access, layer


def key(rc):
    return META["layers"] + "2/0/" + "/".join(str(x // 128) for x in rc)


def probe(rc):
    path = key(rc)
    try:
        _, pins = layer(rc)
        return path, pins[path]
    except requests.HTTPError as exc:
        if (
            exc.response is None
            or exc.response.status_code != 404
            or exc.response.url != ct.BASE + path
        ):
            raise
    with requests.head(ct.BASE + path, timeout=30) as response:
        require(response.status_code == 404, "Inconsistent missing-chunk status")
    return path, None


def census(fetch, fields):
    if fetch:
        with ThreadPoolExecutor(max_workers=3) as pool:
            rows = dict(pool.map(probe, [r["origin"] for r in fields]))
    else:
        rows = read(ROOT / "references.json")
    require(set(rows) == {key(r["origin"]) for r in fields}, "Wrong sparse roster")
    return rows


def sparse(rows):
    def get(rc):
        name = key(rc)
        if rows[name] is not None:
            a, pin = layer(rc)
            require(pin == {name: rows[name]}, "Changed reference bytes")
            return a, pin
        # Only a confirmed sparse key is eligible for Zarr's declared fill.
        group = META["layers"]
        header = ct.fetch(group + "2/.zarray")
        require(sha256(header).hexdigest() == META["pins"]["2/.zarray"], "Wrong array")
        h = json.loads(header)
        require(
            h["dtype"] == "|u1"
            and h["fill_value"] == 0
            and h["chunks"] == [109, 128, 128]
            and h["compressor"] is None
            and h["dimension_separator"] == "/",
            "Different sparse convention",
        )
        return np.zeros((21, 128, 128), np.uint8), {name: None}

    return get


def run(folder, binary, fetch, save=None):
    fields = trial.check()["fields"]
    with access(fetch):
        rows = census(fetch, fields)
    if save:
        with save.open("x") as f:
            print(json.dumps(rows, sort_keys=True, indent=2), file=f)
    else:
        require(
            rows == read(ROOT / "references.json"), "Published sparse pattern changed"
        )
    print(
        sum(v is None for v in rows.values()),
        "declared-fill reference tiles",
        flush=True,
    )
    with patch.object(trial, "layer", sparse(rows)):
        trial.prepare(folder, binary, fetch)
    result = trial.assess(folder)
    for row in result["fields"]:
        if rows[key(row["source"]["origin"])] is None:
            require(row["outcome"] == "abstain", "Empty reference was accepted")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--cli", type=Path, required=True)
    p.add_argument("--fetch", action="store_true")
    p.add_argument(
        "--record", type=Path, help="Write new results in an empty directory"
    )
    args = p.parse_args()
    if args.record:
        args.record.mkdir(parents=True)
    result = run(
        args.folder,
        args.cli.resolve(),
        args.fetch,
        args.record / "references.json" if args.record else None,
    )
    if args.record:
        with (args.record / "trial.json").open("x") as f:
            print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False), file=f)
    else:
        require(read(ROOT / "trial.json") == result, "Trial results differ")
    print(result["summary"])
