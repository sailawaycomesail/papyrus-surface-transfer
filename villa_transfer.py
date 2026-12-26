# SPDX-License-Identifier: MIT
"""Assemble three real December stacks around the 78 published PHerc0009B fields.

The eleven extra CT fields complete their bounding boxes. No labels are fetched.
Default operation is offline. Use --replay to recompute the eleven fields only.
"""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import nine_render as nr
import numpy as np
from nine_overlap import windows
from villa_context import check, dump, encoded

ROOT = Path(__file__).resolve().parent / "results" / "native" / "transfer"
SPEC = ((35, 28, 6, 5), (39, 16, 7, 5), (40, 23, 6, 4))
STUDY = "9928ef0e237f0765bed124bf92e17a17f63f28308ec1d48ef21d37d9e43d92b2"


def digest(x):
    return sha256(x if isinstance(x, bytes) else x.tobytes()).hexdigest()


def study():
    raw = (nr.ROOT / "study.json").read_bytes()
    check(digest(raw) == STUDY, "Wrong PHerc0009B release")
    data = json.loads(raw)
    entries = {tuple(t["origin"]): t for t in data["fields"]}
    check(
        len(entries) == 78 and len(windows(entries)) == 249, "Unexpected study roster"
    )
    return entries, data["order"].index("guard")


def origins():
    return [
        (128 * (r + i), 128 * (c + j))
        for r, c, h, w in SPEC
        for i in range(h)
        for j in range(w)
    ]


def stored(row, channel):
    path = nr.ROOT / row["file"]
    check(digest(path.read_bytes()) == row["sha256"], "Field archive changed")
    with np.load(path, allow_pickle=False) as src:
        stack = src["ct"][channel]
        ok = src["valid"][channel]
    check(
        stack.dtype == np.uint8
        and stack.shape == (21, 128, 128)
        and ok.dtype == bool
        and ok.shape == (128, 128)
        and np.all(ok)
        and np.all(stack[2:19].any(0)),
        "Incomplete transferred field",
    )
    return stack


def render(fetch=False):
    fields, _ = study()
    grid = nr.grids(fetch)
    extras = []
    values = []
    chunks = {}
    with nr.access(fetch):
        vol = nr.scan(nr.DEC)
        for pt in origins():
            if pt in fields:
                continue
            guard = nr.geometry(grid, pt)["guard"]
            check(np.all(guard[3]), "Missing added CT support")
            box = nr.box_limits([guard])
            voxels, hashes = nr.load_box(vol, box, workers=2)
            for k, v in hashes.items():
                check(chunks.setdefault(k, v) == v, "Repeated volume chunk changed")
            x = nr.sample(voxels, guard)
            check(np.all(x[2:19].any(axis=0)), "Blank input in additional CT")
            extras.append({"origin": list(pt), "box": box, "sha256": digest(x)})
            values.append(x)
    check(len(extras) == 11, "Wrong number of context tiles")
    return {
        "volume": nr.DEC,
        "fields": extras,
        "decoded_chunks": chunks,
        "study": STUDY,
    }, np.stack(values)


def write_extras(out, fetch=False):
    check(not out.exists() and not out.is_symlink(), "Choose a fresh context directory")
    ledger, x = render(fetch)
    out.mkdir()
    np.savez_compressed(out / "context.npz", ct=x)
    (out / "context.json").write_bytes(encoded(ledger))


def extras(root):
    ledger = json.loads((root / "context.json").read_bytes())
    check(
        ledger["volume"] == nr.DEC and ledger["study"] == STUDY,
        "Wrong volume or roster",
    )
    with np.load(root / "context.npz", allow_pickle=False) as f:
        check(f.files == ["ct"], "Unexpected archive contents")
        x = f["ct"]
    check(x.shape == (11, 21, 128, 128) and x.dtype == np.uint8, "Wrong CT layout")
    data = {}
    for t, a in zip(ledger["fields"], x, strict=True):
        check(digest(a) == t["sha256"] and np.all(a[2:19].any(0)), "Changed added CT")
        data[tuple(t["origin"])] = a
    return data


def assemble(root):
    fields, channel = study()
    new = extras(root)
    check(
        set(new) == set(origins()) - fields.keys() and len(new) == 11,
        "Unexpected additional CT",
    )
    roster = []
    volumes = []
    for n, (r, c, h, w) in enumerate(SPEC, 1):
        mosaic = np.empty((21, h * 128, w * 128), dtype=np.uint8)
        tiles = []
        for i in range(h):
            for j in range(w):
                pt = ((r + i) * 128, (c + j) * 128)
                tile = stored(fields[pt], channel) if pt in fields else new[pt]
                y, x = i * 128, j * 128
                mosaic[:, y : y + 128, x : x + 128] = tile
                tiles.append(
                    {
                        "origin_rc": list(pt),
                        "prior": pt in fields,
                        "chunk": f"0.{i}.{j}",
                        "local_rc": [y, x],
                        "input_sha256": digest(tile),
                    }
                )
        roster.append(
            {
                "name": f"area{n}.zarr",
                "origin_rc": [r * 128, c * 128],
                "shape_zyx": list(mosaic.shape),
                "windows": (2 * h - 1) * (2 * w - 1),
                "ct_sha256": digest(mosaic),
                "tiles": tiles,
            }
        )
        volumes.append(mosaic)
    check(
        sum(v["windows"] for v in roster) == 293
        and sum(t["prior"] for v in roster for t in v["tiles"]) == 78,
        "Incomplete original coverage",
    )
    return roster, volumes


def make(root, out):
    check(not out.exists() and not out.is_symlink(), "Choose a new output directory")
    areas, volumes = assemble(root)
    check(
        encoded(areas) == (root / "inputs.json").read_bytes(),
        "Unrecognized transfer inputs",
    )
    out.mkdir()
    for area, m in zip(areas, volumes, strict=True):
        dump(out / area["name"], m, area["tiles"])
        print(area["name"], area["shape_zyx"], area["ct_sha256"])


def replay(root, fetch):
    ledger, x = render(fetch)
    check(
        encoded(ledger) == (root / "context.json").read_bytes(),
        "Changed source or rendering recipe",
    )
    saved = extras(root)
    for t, row in zip(ledger["fields"], x, strict=True):
        check(np.array_equal(row, saved[tuple(t["origin"])]), "Re-rendered CT mismatch")
    print("Verified all eleven context fields from the December volume")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--out", type=Path)
    g.add_argument("--replay", action="store_true")
    p.add_argument(
        "--fetch",
        action="store_true",
        help="With --replay only, fetch missing source data in SCROLL_CACHE",
    )
    a = p.parse_args()
    if a.fetch and not a.replay:
        p.error("Use --fetch only with --replay")
    if a.replay:
        replay(ROOT, a.fetch)
    else:
        make(ROOT, a.out)
