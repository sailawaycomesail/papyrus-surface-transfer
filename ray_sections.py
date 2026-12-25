"""Compare December crop support and native scanner XY sections on five scrolls."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import tifffile
from PIL import Image, ImageDraw

import ct
from cross_view import INK, MUTED, TEAL
from ink import digest
from pitch_plan import read, require
from ray_examples import SELECTION, examples
from ray_plan import ROOT, write
from ray_render import geometry, open_volume, render
from reader_oracle import cached
from replica_figure import Plate

ORDER = ("native", "guard", "wide")
XY_SIDE = 192
WIDTH = 352
OMIT = (247, 151, 67)
TRACE = (87, 252, 205)


def collect(fetch, workers):
    arrays, sources = {}, {}
    for sample, key, origin, code, _ in examples():
        print(code, flush=True)
        inputs = {}
        for method in ORDER:
            m, stack, p, _, _, mask = render(
                sample, key, origin, method=method, fetch=fetch, workers=workers
            )
            arrays[sample + "_" + method] = stack
            arrays[sample + "_" + method + "_valid"] = mask
            inputs[method] = m["chunk_sha256_zyx"]
        # Use exactly one raw axial slice, centered on the rounded middle vertex.
        base = np.rint(p[64, 64, ::-1]).astype(int) - [0, XY_SIDE // 2, XY_SIDE // 2]
        with nullcontext() if fetch else patch.object(ct, "fetch", cached):
            v = open_volume(m)
            raw = v.box(base, [1, XY_SIDE, XY_SIDE])[0]
            lo = base // 64
            hi = (base + [0, XY_SIDE - 1, XY_SIDE - 1]) // 64
            chunks = {}
            for index in np.ndindex(tuple(hi - lo + 1)):
                idx = tuple(map(int, lo + index))
                chunks[",".join(map(str, idx))] = digest(v.chunk(idx))
        arrays[sample + "_xy"] = raw
        arrays[sample + "_xyz"] = p
        sources[sample] = {
            "site": code,
            "origin_rc": origin,
            "volume": m["volume"],
            "slice_zyx": base.tolist(),
            "scan_sha256": chunks,
            "ray_sha256": inputs,
        }
    return arrays, sources


def assess(arrays, sources):
    fields = {}
    with ZipFile(ROOT / "examples.zip") as z:
        for sample, key, origin, code, rec in examples():
            src = sources[sample]
            require(
                src["site"] == code and src["origin_rc"] == origin, "Different case"
            )
            a = {k: arrays[sample + "_" + k] for k in (*ORDER, "xy", "xyz")}
            masks = {k: arrays[sample + "_" + k + "_valid"] for k in ORDER}
            for k in ORDER:
                require(
                    a[k].dtype == np.uint8
                    and a[k].shape == (21, 128, 128)
                    and masks[k].dtype == bool
                    and not a[k][:, ~masks[k]].any(),
                    "Different CT or mask",
                )
            m, p, _, _, ok = geometry(sample, key, origin)
            require(
                np.array_equal(p, a["xyz"])
                and np.array_equal(masks["guard"], ok)
                and digest(ok) == rec["masks"]["valid"],
                "Different geometry",
            )
            base = np.rint(p[64, 64, ::-1]).astype(int) - [
                0,
                XY_SIDE // 2,
                XY_SIDE // 2,
            ]
            require(
                src["slice_zyx"] == base.tolist()
                and a["xy"].shape == (XY_SIDE, XY_SIDE)
                and a["xy"].dtype == np.uint8
                and src["volume"] == m["volume"],
                "Different section",
            )
            for name, want in (
                ("valid", ok),
                ("stack", a["guard"]),
                ("plane10", a["guard"][10]),
            ):
                got = tifffile.imread(BytesIO(z.read(sample + "/" + name + ".tif")))
                require(np.array_equal(got, want), "Different export " + name)
            shared = np.logical_and.reduce(list(masks.values()))
            record = {"common_rays": int(shared.sum()), "methods": {}}
            for k in ORDER:
                diff = np.abs(a[k][:, shared].astype(float) - a["native"][:, shared])
                record["methods"][k] = {
                    "masked": int((~masks[k]).sum()),
                    "mae_native": round(float(diff.mean()), 8),
                    "mae_plane10": round(float(diff[10].mean()), 8),
                    "mae_endpoints": round(float(diff[[0, -1]].mean()), 8),
                    "p99_endpoints": round(float(np.quantile(diff[[0, -1]], 0.99)), 8),
                }
            fields[sample] = record
    return {
        "selection": SELECTION,
        "fields": fields,
        "sources": sources,
        "arrays": {k: digest(a) for k, a in arrays.items()},
    }


def paths(xyz, z):
    """Intersect each source quad along its NW–SE diagonal with the axial plane."""
    p = xyz[:-1, :-1]
    q = xyz[1:, 1:]
    for r in (xyz[:-1, 1:], xyz[1:, :-1]):
        tri = np.stack([p, q, r], axis=-2).reshape(-1, 3, 3)
        side = tri[:, :, 2] >= z
        tri = tri[side.any(axis=1) & ~side.all(axis=1)]
        x, y = tri, np.roll(tri, -1, axis=1)
        keep = (x[:, :, 2] >= z) != (y[:, :, 2] >= z)
        a, b = x[keep], y[keep]
        t = (z - a[:, 2]) / (b[:, 2] - a[:, 2])
        yield from (a[:, :2] + (b[:, :2] - a[:, :2]) * t[:, None]).reshape(-1, 2, 2)


def color(values):
    u = np.rint(np.clip(values.astype(float) * 255 / 220, 0, 255)).astype("u1")
    return np.repeat(u[:, :, None], 3, axis=2)


def panel(data, source):
    plate = Plate(1552, 2440)
    plate.text(
        46,
        30,
        "DECEMBER CT    /    FIVE SELECTED STRESS TESTS    /    128 × 128 RAYS",
        22,
        TEAL,
        True,
    )
    plate.text(44, 76, "How much of the same sheet can we sample?", 45, INK, True)
    plate.text(
        46,
        148,
        "Orange marks rays excluded over the full depth range. Green traces the shared zero surface in a scanner slice.",
        24,
        MUTED,
    )
    xs = [46 + i * 369 for i in range(4)]
    for x, title in zip(
        xs,
        ["Original tangents", "Local correction", "Wider tangents", "Scanner XY"],
        strict=True,
    ):
        plate.text(x, 206, title, 27, INK, True)
    for j, (s, src) in enumerate(sorted(source.items())):
        y = 258 + 420 * j
        z, r, c = src["slice_zyx"]
        plate.text(xs[0], y, s, 23, TEAL, True)
        plate.text(xs[3], y, f"Z = {z:,}", 23, MUTED)
        for x, k in zip(xs[:3], ORDER, strict=True):
            valid = data[s + "_" + k + "_valid"]
            im = color(data[s + "_" + k][10])
            im[~valid] = OMIT
            tile = Image.fromarray(im).resize((WIDTH, WIDTH), Image.Resampling.NEAREST)
            plate.image.paste(tile, (x, y + 36))
            plate.text(
                x + WIDTH - 4, y, f"{int((~valid).sum()):,} out", 21, INK, True, "ra"
            )
        xy = Image.fromarray(color(data[s + "_xy"])).resize(
            (WIDTH, WIDTH), Image.Resampling.BILINEAR
        )
        pen = ImageDraw.Draw(xy)
        for seg in paths(data[s + "_xyz"], z):
            pts = (seg - [c, r] + 0.5) * WIDTH / XY_SIDE - 0.5
            pen.line(tuple(pts.ravel()), fill=TRACE, width=2)
        plate.image.paste(xy, (xs[3], y + 36))
    plate.text(
        46,
        2360,
        "Each scroll’s largest drop in reversed cells. Plane 10 at +1.1995 µm. All views use gray levels 0–220.",
        23,
        MUTED,
    )
    plate.text(
        46,
        2401,
        "Vesuvius Challenge  ·  CC BY-NC 4.0     /     The XY trace uses triangles. One slice cannot establish sheet identity.",
        21,
        MUTED,
    )
    return plate.png()


def run():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--replay", type=Path, help="Re-read CT and write into a new folder"
    )
    cli.add_argument("--fetch", action="store_true")
    cli.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if not args.replay and (args.fetch or not args.verify):
        cli.error(
            "Use --replay NEW_FOLDER for scan reads or --verify for an offline check"
        )
    if args.replay:
        args.replay.mkdir(exist_ok=False)
        arrays, src = collect(args.fetch, args.workers)
    else:
        with np.load(ROOT / "sections.npz", allow_pickle=False) as z:
            arrays = dict(z)
        src = read(ROOT / "sections.json")["sources"]
    report = assess(arrays, src)
    figure = panel(arrays, src)
    if args.replay:
        np.savez_compressed(args.replay / "sections.npz", **arrays)
        write(args.replay / "sections.json", report)
        (args.replay / "sections.png").write_bytes(figure)
    if args.verify:
        require(read(ROOT / "sections.json") == report, "Different section report")
        require(
            (ROOT / "sections.png").read_bytes() == figure, "Different section views"
        )
    print("Verified five cross sections", sha256(figure).hexdigest())


if __name__ == "__main__":
    run()
