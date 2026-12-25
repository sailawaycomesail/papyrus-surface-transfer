"""Measure recovery of independent PHerc0814 surface texture at fixed addresses."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

import ct
from cross_render import pooled
from cross_surface import DEPTH, move
from demo import Sampler
from ink import digest
from mesh import load_grid
from pitch import measure
from pitch_plan import (
    CONTROL,
    PITCH,
    REG,
    ROOT,
    SAMPLE,
    SIDE,
    TARGET,
    axes,
    chunks,
    rays,
    read,
    require,
    sample,
    tables,
)
from replica_geometry import WARP, ReplicaRevision2

METHODS = ("native", "cubic", "measured", "aligned", "unchanged", "previous")


def corr(a, b):
    x = np.asarray(a, dtype=float).ravel()
    y = np.asarray(b, dtype=float).ravel()
    x = x - x.mean()
    y = y - y.mean()
    norm = np.linalg.norm(x) * np.linalg.norm(y)
    return round(float((x @ y) / norm), 9) if norm > 0 else None


def restore(stack, source, destination, order):
    """Bring a rendered raster back to the common coordinates without changing depth."""
    rc = [(v - x[0]) / (x[1] - x[0]) for x, v in zip(source, destination, strict=True)]
    require(
        all(
            min(x) >= 0 and max(x) <= n - 1
            for n, x in zip(stack.shape[1:], rc, strict=True)
        ),
        "Unsupported interpolation",
    )
    idx = np.array(np.meshgrid(*rc, indexing="ij"))
    # SciPy interpolates in float64 and rounds and clips back to the input uint8 type.
    return np.stack(
        [
            map_coordinates(plane, idx, order=order, mode="mirror", prefilter=order > 1)
            for plane in stack
        ]
    )


def maps(arrays, recipe, origin):
    a = dict(axes(recipe, origin))
    return {
        **arrays,
        **{
            method: restore(arrays[k], a[k], a["aligned"], order)
            for method, k, order in (
                ("native", "native", 1),
                ("cubic", "native", 3),
                ("measured", "measured", 1),
            )
        },
    }


def results(arrays, recipe, origin):
    aligned = maps(arrays, recipe, origin)
    reference = aligned["reference"]
    record = {}
    for method in METHODS:
        stack = aligned[method]
        record[method] = {
            "reference": corr(reference, stack),
            "plane_10": corr(reference[10], stack[10]),
            "depth_reversed": corr(reference, stack[::-1]),
            "previous": corr(aligned["previous"], stack),
            "high_pass": corr(
                np.diff(reference.astype(int), axis=2),
                np.diff(stack.astype(int), axis=2),
            ),
        }
    return record


def group(rows, field="metrics", names=METHODS):
    ref = [r[field] for r in rows]

    def one(k):
        valid = [
            (s[k]["reference"], s["native"]["reference"])
            for s in ref
            if s[k]["reference"] is not None and s["native"]["reference"] is not None
        ]
        if not valid:
            return {"count": 0}
        x, y = np.array(valid).T
        return {
            "count": len(x),
            "median": round(float(np.median(x)), 9),
            "median_change": round(float(np.median(x - y)), 9),
            "higher": int((x > y).sum()),
            "tied": int((x == y).sum()),
        }

    return {k: one(k) for k in names}


def summarize(rows, field="metrics", names=METHODS):
    high = [r for r in rows if r["segment"] != CONTROL]
    groups = {
        "six": high,
        "clean": [r for r in high if not r["prior"]],
        "control": [r for r in rows if r["segment"] == CONTROL],
    }
    return {k: group(v, field, names) for k, v in groups.items()}


def draw(sampler, grid, vectors):
    pos, n = sample(grid, vectors)
    stack = np.stack([sampler.get(pos + z * n) for z in DEPTH])
    return np.rint(stack).astype("u1")


def surface(key, src, old, xyz, recipe, info):
    for name, h in src["pins"].items():
        require(
            sha256(ct.fetch(name)).hexdigest() == h, "Source metadata or grid changed"
        )
    a, m = load_grid(ct.CACHE / src["fine_grid"])
    pins = read(ROOT.parent / "replica/sources.json")
    warp = ct.fetch(WARP)
    require(sha256(warp).hexdigest() == pins[WARP], "Changed calibration")
    prior = move(a, ReplicaRevision2(json.loads(warp)), REG["source_shape_zyx"])
    require(
        m["scale"] == [0.05, 0.05] and np.array_equal(prior, old),
        "Fine source does not map exactly to this historical surface",
    )
    fine = src["fine_layers"]
    z = read(ct.CACHE / fine / str(recipe["level"]) / ".zarray")
    require(
        z["chunks"] == [109, 128, 128]
        and z["dtype"] == "|u1"
        and z["compressor"] is None
        and z["shape"]
        == [109, *[round(n / recipe["aligned_step"]) for n in old.shape[:2]]],
        "Unexpected reference layers",
    )
    check = measure(xyz, info["scale"], PITCH, TARGET)
    require(
        np.allclose(
            check["step_xy"][::-1], recipe["measured_step_rc"], rtol=0, atol=1e-12
        ),
        "Pitch disagreement",
    )
    print(key, "fine geometry verified", flush=True)


class Limited:
    def __init__(self, vol, allowed):
        self.volume = vol
        self.shape = vol.shape
        self.allowed = allowed
        self.seen = set()

    def chunk(self, k):
        require(k in self.allowed, "Unplanned scan read")
        self.seen.add(k)
        return self.volume.chunk(k)


def collect(key, old, new, volumes, recipe, site, flags, workers):
    origin = site["origin_rc"]
    active = rays(old, new, recipe, origin)
    require(
        active <= chunks(site["box_zyx"])
        and [sum(int(flags[k] > 0) for k in active), len(active)] == site["ray_counts"],
        "Different reservation",
    )
    a, b = [Limited(v, active) for v in volumes]
    previous = Sampler(a, workers)
    december = Sampler(b, workers)
    raw = ct.fetch(site["layer"])
    one = pooled(raw)
    pairs = dict(axes(recipe, origin))
    data = {
        "reference": one,
        "previous": draw(previous, old, pairs["aligned"]),
        "unchanged": draw(december, old, pairs["aligned"]),
    }
    for name, uv in pairs.items():
        data[name] = draw(december, new, uv)
    actual = a.seen | b.seen
    return data, {
        "segment": key,
        "origin_rc": origin,
        "prior": int(sum(flags[k] != 0 for k in actual)),
        "prior_bound": site["ray_counts"][0],
        "chunks": len(actual),
        "reference_object": sha256(raw).hexdigest(),
        "original": previous.digests,
        "december": december.digests,
        "arrays": {k: digest(v) for k, v in data.items()},
        "metrics": results(data, recipe, origin),
    }


def identifier(key, i):
    return key + "-" + str(i + 1)


def load_case(name, receipt, base=ROOT):
    with np.load(base / (name + ".npz"), allow_pickle=False) as z:
        data = dict(z)
    require(
        {k: digest(v) for k, v in data.items()} == receipt["arrays"],
        "Modified site " + name,
    )
    return data


def verify(base=ROOT):
    report = read(base / "study.json")
    plan = read(ROOT / "plan.json")
    rows = {}
    for key, row in plan["segments"].items():
        for i, site in enumerate(row["sites"]):
            name = identifier(key, i)
            rec = report["sites"][name]
            require(
                rec["origin_rc"] == site["origin_rc"] and rec["segment"] == key,
                "Wrong site",
            )
            data = load_case(name, rec, base)
            require(
                set(data)
                == {
                    "previous",
                    "reference",
                    "unchanged",
                    "aligned",
                    "native",
                    "measured",
                }
                and all(
                    v.dtype == np.uint8 and v.shape[0] == 21 for v in data.values()
                ),
                "Unexpected stack",
            )
            require(
                data["aligned"].shape == (21, SIDE, SIDE), "Unexpected patch dimensions"
            )
            require(
                results(data, row["recipe"], site["origin_rc"]) == rec["metrics"],
                "Metrics changed",
            )
            rows[name] = rec
    require(
        rows == report["sites"] and summarize(list(rows.values())) == report["summary"],
        "Summary changed",
    )
    print("Verified", len(rows), "sites and all correlations")


def run(out, workers):
    out.mkdir(parents=True, exist_ok=False)
    sources = read(ROOT / "sources.json")
    plan = read(ROOT / "plan.json")
    with np.load(ROOT / "history.npz", allow_pickle=False) as z:
        flags = z["flags"]
    require(digest(flags) == read(ROOT / "history.json")["sha256"], "History changed")
    volumes = [ct.Volume(SAMPLE, REG[k]) for k in ("old_id", "new_id")]
    rows = {}
    for key, info, old, new, _ in tables():
        entry = plan["segments"][key]
        recipe = entry["recipe"]
        require(digest(new) == entry["selected_xyz"], "Different grid")
        surface(key, sources[key], old, new, recipe, info)
        for i, site in enumerate(entry["sites"]):
            name = identifier(key, i)
            data, rec = collect(key, old, new, volumes, recipe, site, flags, workers)
            with (out / (name + ".npz")).open("xb") as f:
                np.savez_compressed(f, **data)
            rows[name] = rec
            print(name, rec["origin_rc"], rec["prior"], rec["chunks"], flush=True)
    output = {"sites": rows, "summary": summarize(list(rows.values()))}
    (out / "study.json").write_text(
        json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    verify(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay", type=Path, help="Read original data into a new output directory"
    )
    parser.add_argument("--workers", type=int, default=2, choices=range(1, 5))
    parser.add_argument(
        "--compare", action="store_true", help="Also compare the replay to the release"
    )
    a = parser.parse_args()
    if a.replay:
        run(a.replay, a.workers)
        if a.compare:
            require(
                read(a.replay / "study.json") == read(ROOT / "study.json"),
                "Different replay result",
            )
    else:
        if a.compare:
            parser.error("--compare requires --replay")
        verify()


if __name__ == "__main__":
    main()
