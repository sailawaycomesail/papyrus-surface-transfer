"""Build a standalone geometry browser for all December ray fields, without CT."""

from __future__ import annotations

import argparse
import base64
import json
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

from inspect_surface import grids
from ray_check import audit
from ray_fields import METHODS, ROOT, SIDE, depths, frames, surface
from ray_verify import masks, roster

HERE = Path(__file__).resolve().parent
OUTPUT = ROOT / "atlas.html"
BINS = [1e-10, 0.01, 0.1, 0.5, 1.0]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(x):
    return sha256(np.ascontiguousarray(x)).hexdigest()


def encode(bits):
    """Store the exclusive end (little-endian uint16) and byte value of each run."""
    a = bits.ravel()
    ends = np.r_[np.flatnonzero(a[1:] != a[:-1]) + 1, a.size]
    table = np.column_stack([ends % 256, ends // 256, a[ends - 1]]).astype("u1")
    return base64.b64encode(table.tobytes()).decode("ascii")


def flags(frame, original, d, stats):
    p, n, ok, valid = frame
    check = audit(p, n, d)
    bad = check.minimum <= 0
    sampled = check.sampled
    require(
        not (sampled & ~bad).any() and not (ok & bad).any(), "Invalid corner witness"
    )
    require(
        stats["masks"]
        == {"quads": digest(ok), "valid": digest(valid), "nonpositive": digest(bad)},
        "Published masks differ",
    )
    delta = np.linalg.norm(n - original[1], axis=-1) * np.max(abs(d))
    require(np.array_equal(p, original[0]), "Moved surface")
    expected = {
        "sampled": int(sampled.sum()),
        "reversed": int(bad.sum()),
        "rejected": int((~ok).sum()),
        "masked": int((~valid).sum()),
        "restored": int((~original[3] & valid).sum()),
        "new_masked": int((original[3] & ~valid).sum()),
        "new_rejected": int((original[2] & ~ok).sum()),
        "changed": int((delta > BINS[0]).sum()),
        "peak": round(float(delta.max()), 9),
        "square_sum": round(float((delta**2).sum()), 9),
        "minimum": round(float(check.minimum.min()), 9),
    }
    require(
        expected == {k: v for k, v in stats.items() if k != "masks"},
        "Different field measurements",
    )
    # A quad occupies its upper-left address. The final pixel row and column
    # have no interior quad. A mask can still be due solely to an exterior quad.
    _, crop_only = masks(np.pad(ok, 10, constant_values=True))
    require(not (valid & ~crop_only).any(), "Inconsistent border")
    bits = np.searchsorted(BINS, delta, side="left").astype("u1") << 5
    bits |= (~valid).astype("u1") << 3
    bits |= (crop_only & ~valid).astype("u1") << 4
    bits[:-1, :-1] |= (
        (~ok).astype("u1") | (bad.astype("u1") << 1) | (sampled.astype("u1") << 2)
    )
    return encode(bits), np.unravel_index(check.minimum.argmin(), bad.shape)


def corner(p, n, depth):
    """Find the corner and depth attaining the minimum on one specific quad."""
    options = []
    for r, c in product([0, 1], repeat=2):
        a, b = p[1, c] - p[0, c], p[r, 1] - p[r, 0]
        da, db = n[1, c] - n[0, c], n[r, 1] - n[r, 0]
        ray = n[r, c]
        A = np.dot(np.cross(da, db), ray)
        B = np.dot(np.cross(a, db) + np.cross(da, b), ray)
        trial = [depth[0], depth[-1]]
        if A > 0 and depth[0] * 2 * A < -B < depth[-1] * 2 * A:
            trial.append(-B / (2 * A))
        for t in trial:
            value = float(np.dot(np.cross(a + t * da, b + t * db), ray))
            options.append((value, r, c, float(t)))
    return min(options)


def section(data, rc, d, reported):
    """Store the true corner quad and a short row or column through the same vertex."""
    r, c = map(int, rc)
    box = np.s_[r : r + 2, c : c + 2]
    p, n, _, _ = data["native"]
    minimum, dr, dc, t = corner(p[box], n[box], d)
    require(abs(minimum - reported) < 1e-8, "Profile minimum differs")
    center = np.array([r + dr, c + dc])
    # Choose the edge with the greatest relative contraction in its initial
    # tangent direction at the depth of the native minimum.
    choices = []
    m = n[tuple(center)]
    for axis, delta in enumerate([1 - 2 * dr, 1 - 2 * dc]):
        j = center.copy()
        j[axis] += delta
        v = p[tuple(j)] - p[tuple(center)]
        v -= np.dot(v, m) * m
        scale = np.linalg.norm(v)
        if scale > 1e-8:
            ratio = 1 + t * np.dot(n[tuple(j)] - m, v) / scale**2
            choices.append((ratio, axis, delta))
    require(bool(choices), "No transverse edge")
    _, axis, delta = min(choices)
    start = max(0, min(SIDE - 17, int(center[axis]) - 8))
    k = int(center[axis]) - start
    idx = np.repeat(center[:, None], 17, axis=1)
    idx[axis] = np.arange(start, start + 17)
    positions = (idx[0], idx[1])

    def pack(a):
        return {"quad": a[box].reshape(4, 3).tolist(), "line": a[positions].tolist()}

    return {
        "cell": [r, c],
        "at": [dr, dc],
        "depth": t,
        "axis": axis,
        "anchor": k,
        "neighbor": k + delta,
        "p": pack(p),
        "n": {name: pack(data[name][1]) for name in METHODS},
    }


def catalog():
    records = (ROOT / "fields.json").read_bytes()
    receipt = json.loads((ROOT / "verification.json").read_bytes())
    require(
        sha256(records).hexdigest() == receipt["fields_sha256"], "Changed field results"
    )
    report = json.loads(records)
    plan = roster()
    fields = []
    for info, g, _, codes in grids():
        sample, segment = info["sample"], info["segment"]
        name = f"{sample}/{segment}"
        spec = plan[name]
        d = depths(spec["voxel_um"])
        for i, site in enumerate(spec["sites"], 1):
            key = f"{name}-{i}"
            rec = report["sites"][key]
            origin = site["origin_rc"]
            step = spec["step_rc"]
            data = dict(frames(surface(g, codes, origin, step), d))
            packed = {}
            for method in METHODS:
                packed[method], rc = flags(data[method], data["native"], d, rec[method])
                if method == "native":
                    trace = section(data, rc, d, rec["native"]["minimum"])
            fields.append(
                {
                    "id": key,
                    "scan": sample,
                    "segment": segment,
                    "site": i,
                    "origin": origin,
                    "step": step,
                    "voxel": spec["voxel_um"],
                    "target": spec["target"],
                    "table": rec,
                    "bits": packed,
                    "trace": trace,
                }
            )
    require(
        len(fields) == len(report["sites"]) == len({s["id"] for s in fields}),
        "Wrong field count",
    )
    return {
        "fields": fields,
        "overall": report["overall"],
        "samples": report["samples"],
        "methods": list(METHODS),
        "bins": BINS,
        "source": receipt["fields_sha256"],
    }


def build(model=None):
    if model is None:
        model = catalog()
    data = json.dumps(model, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    html = (HERE / "ray_atlas.html.in").read_text(encoding="utf-8")
    app = (HERE / "ray_atlas.js").read_text(encoding="utf-8")
    require(html.count("@@CATALOG@@") == html.count("@@APP@@") == 1, "Changed template")
    return html.replace("@@APP@@", app).replace("@@CATALOG@@", data).encode("utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--verify", action="store_true", help="Compare a full rebuild without writing"
    )
    cli.add_argument("--output", type=Path, default=OUTPUT, help="Atlas HTML path")
    args = cli.parse_args()
    page = build()
    if args.verify:
        require(page == args.output.read_bytes(), "Atlas bytes differ")
    else:
        with args.output.open("xb") as stream:
            stream.write(page)
    print(sha256(page).hexdigest(), args.output.name, len(page), "bytes")
