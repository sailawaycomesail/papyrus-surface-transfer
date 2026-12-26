"""Build three self-contained native CT viewers. All assets are local and checksummed."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results"
OUT = DATA / "atlas"
KEYS = ("source", "identity", "axial", "affine", "profile")
PAGES = {"locations": "PHerc0343", "scroll": "PHerc0343", "fragment": "PHerc0343P"}


def b64(data):
    return base64.b64encode(data.tobytes()).decode("ascii")


def array(text, dtype):
    return np.frombuffer(base64.b64decode(text, validate=True), dtype=dtype)


def raw(path):
    return json.loads(path.read_bytes())


def positions():
    path = DATA / "landmark"
    cells = raw(path / "cells.json")
    boxes = raw(path / "summary.json")["boxes"]
    stress = raw(path / "dense.json")["rows"]
    tests = raw(path / "probes.json")["addresses"]
    cases = raw(path / "sections.json")
    with np.load(path / "map.npz", allow_pickle=False) as db:
        projection = db["winner_rc"]
    info = []
    for meta, counts in zip(cells["boxes"], boxes, strict=True):
        k = meta["id"]
        members = [r for r in stress if r["box"] == k]
        records = []
        for record in members:
            r, c = record["origin"]
            xy = (projection[r, c] + projection[r + 1, c + 1]).mean(axis=0)[::-1] * 10
            records.append([r, c, *record["failed"], *np.round(xy, 5).tolist()])
        if len(members) != counts["accepted"] or counts["id"] != k:
            raise ValueError("Inconsistent support")
        rows = [p for p in tests if p["box"] == k]
        if [p["ij"] for p in rows] != [list(ij) for ij in np.ndindex(9, 9)]:
            raise ValueError("Missing or reordered probes")
        info.append(
            {
                **meta,
                "history": counts["historical_inset"],
                "clip": counts["clipped_inset"],
                "cells": records,
                "tests": rows,
            }
        )
    if sorted((r, c, b["id"]) for b in info for r, c, *_ in b["cells"]) != list(
        map(tuple, cells["accepted"])
    ):
        raise ValueError("Inconsistent coverage")
    return info, cases


def rasters(folder, kind, record):
    stats = record["stats"]
    n = stats["n_cells"]
    h, w = stats["shape_rc"]
    offset = stats["origin_rc"]
    rc = array(record["rc"], "<u2").reshape(n, 2)
    g = rc.astype(int) + offset
    rows = ([], []) if kind == "fragment" else positions()
    boxes, links = rows
    compact = kind == "locations"
    stations = links + ([] if compact else record["stations"])
    subset = np.ones(n, dtype=bool)
    if compact:
        subset.fill(False)
        for t in links:
            subset |= np.max(np.abs(g - t["rc"]), axis=1) <= 4
        inverse = {tuple(v): i for i, v in enumerate(g)}
        for b in boxes:
            for r, c, *_ in b["cells"]:
                subset[inverse[r, c]] = True
    methods = ("source", "affine", "profile") if compact else KEYS
    centers = {}
    planes = {}
    r, c = rc[subset].T
    for name in methods:
        centers[name] = b64(array(record["centers"][name], "<f4").reshape(n, 3)[subset])
        with Image.open(folder / (name + "-2.png")) as image:
            if image.size != (w * 20, h * 20) or image.mode != "L":
                raise ValueError("Wrong raster")
            data = np.asarray(image).reshape(h, 20, w, 20).transpose(0, 2, 1, 3)
            planes[name] = b64(data[r, c])
    zero = array(record["zero_count"], "<u2").reshape(5, 5, n)[2]
    count = np.sum(zero, axis=0, dtype="<u2")
    header = {k: v for k, v in stats.items() if k != "scores"}
    return {
        "sample": stats["sample"],
        "kind": kind,
        "base": header,
        "included": int(subset.sum()),
        "rc": b64(g[subset].astype("<u2")),
        "centers": centers,
        "images": planes,
        "boxes": boxes,
        "stations": stations,
        "corr": b64(array(record["corr"], "<f4").reshape(5, 5, n)[2][:, subset]),
        "outcome": b64(array(record["outcome"], "i1").reshape(5, n)[2][subset]),
        "zero": b64(count[subset]),
        "comparison": stats["scores"][2]["comparison"],
    }


def render(kind, record):
    theme = (ROOT / "atlas_page.html.in").read_text(encoding="utf-8")
    cfg = rasters(OUT / record["path"], kind, record)
    blob = json.dumps(
        cfg, ensure_ascii=True, separators=(",", ":"), sort_keys=True, allow_nan=False
    )
    if "<" in blob or theme.count("__PAYLOAD__") != 1:
        raise ValueError("Unsafe or invalid page template")
    return theme.replace("__PAYLOAD__", blob).encode("utf-8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    choice = cli.add_mutually_exclusive_group(required=True)
    choice.add_argument("--verify", action="store_true")
    choice.add_argument("--output", type=Path, metavar="NEW_DIRECTORY")
    args = cli.parse_args()
    data = raw(OUT / "index.json")
    if args.output:
        args.output.mkdir()
    for name, key in PAGES.items():
        if data[key]["path"] != key or data[key]["stats"]["sample"] != key:
            raise ValueError("Mismatched specimen")
        generated = render(name, data[key])
        file = name + ".html"
        if args.verify:
            if (OUT / file).read_bytes() != generated:
                raise ValueError("Page differs: " + file)
        else:
            with (args.output / file).open("xb") as f:
                f.write(generated)
        print(file, len(generated), "bytes")


if __name__ == "__main__":
    main()
