# SPDX-License-Identifier: MIT
"""Link a saved surface to the same coordinate on a native XY slice. Offline only."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import compact_strokes as strokes
import field_return as field
import fine_projection as fine
import fine_reader as raw
import fine_view
import numpy as np
import paired_kit
from field_return import require
from local_source import digest

ROOT = strokes.ROOT
OFFSETS = (-80, -40, 0, 40, 80)
PIN = "a055281fb8028b91390c9468eb2a98363eee6053dc8af97dd6c18d61d56524b8"
TEMPLATE = Path(__file__).with_name("compact_sections.html.in")


def common(row):
    """Take the full physical intersection, including exactly the common outer margin."""
    lo = np.array([row["canonical_zyx"], row["compact_zyx"]])
    high = lo + row["shape_zyx"]
    return lo.max(axis=0), high.min(axis=0)


def planes(row, world):
    o = np.array(row["canonical_zyx"][::-1])
    center = int(np.rint(world[2, 2, 2] - o[2]) + o[2])
    a, b = common(row)
    levels = np.add(center, OFFSETS)
    require(((a[0] <= levels) & (levels < b[0])).all(), "Incomplete XY span")
    return levels.tolist()


def section(grid, z):
    """A fixed column intersects the zero-offset bilinear surface once at this Z."""
    require(
        grid.shape == (5, 5, 3)
        and np.isfinite(grid).all()
        and np.all(np.diff(grid[:, :, 2], axis=0) > 0)
        and np.all(grid[0, :, 2] < z)
        and np.all(grid[-1, :, 2] > z),
        "Z must cross every column once",
    )
    cols = np.arange(513) / 128
    j = np.minimum(3, cols.astype(int))
    v = (cols - j)[:, None]
    p = grid[:, j, :] * (1 - v) + grid[:, j + 1, :] * v
    i = (p[:, :, 2] < z).sum(0) - 1
    u = p[i, np.arange(513)]
    w = p[i + 1, np.arange(513)]
    t = (z - u[:, 2]) / (w[:, 2] - u[:, 2])
    hit = u + (w - u) * t[:, None]
    require(np.max(np.abs(hit[:, 2] - z)) < 1e-9, "Plane residual")
    return np.column_stack((hit[:, :2], i + t, cols))


def cuts(row, world, reader):
    """Read the same 5 native XY sections from both original volumes without interpolation."""
    a, b = common(row)
    zs = planes(row, world)
    data = []
    for name in strokes.MODES:
        lo = np.array(row[name + "_zyx"])
        ct = reader.read(lo.tolist(), (lo + row["shape_zyx"]).tolist())
        region = ct[
            np.array(zs) - lo[0],
            a[1] - lo[1] : b[1] - lo[1],
            a[2] - lo[2] : b[2] - lo[2],
        ]
        require(region.shape == (5, *(b - a)[1:]), "Truncated common section")
        data.append(region)
    require(np.array_equal(*data), "Native sections disagree")
    return data[0].tobytes()


def archive(out, cache):
    rows, pins = strokes.records()
    reader = raw.Reader(cache, pins=pins)
    files = {}
    for row in rows:
        g = strokes.geo.geometry(strokes.geo.ROOT, row["segment"])
        patch = g.original["fine"][
            strokes.geo.square(g.shape, row["center_rc"], 2)
        ].astype(float)
        files[row["segment"] + ".u8"] = cuts(row, patch, reader)
    require(reader.reads == pins, "Incomplete source verification")
    files["README.txt"] = (
        strokes.compact.CREDIT
        + "\nNative unsigned bytes per segment, shape 5 by common Y by common X. See COMPACT_SECTIONS.md. https://scrollprize.org/data\n"
    ).encode()
    dest = fine.new_path(out)
    with TemporaryDirectory(dir=dest.parent) as td:
        stage = Path(td) / "xy.zip"
        paired_kit._pack(stage, files)
        require(
            digest(stage.read_bytes()) == PIN,
            "Different measured section bytes or ZIP encoding",
        )
        dest.hardlink_to(stage)


def encoded(data):
    return base64.b64encode(data).decode("ascii")


def records(cache=None):
    rows, pins = strokes.records()
    reader = raw.Reader(cache, pins=pins) if cache is not None else None
    require(
        digest(field.blob(ROOT / "strokes.zip")) == strokes.PACK
        and digest(field.blob(ROOT / "sections.zip")) == PIN,
        "Changed archive",
    )
    sites = []
    with ZipFile(ROOT / "strokes.zip") as z, ZipFile(ROOT / "sections.zip") as xy:
        for row in rows:
            pair = []
            for mode in strokes.MODES:
                with TemporaryDirectory() as tmp:
                    pair.append(strokes.decode(z, Path(tmp), row, mode, pins=pins))
            first, second = pair
            require(
                np.array_equal(first["world"], second["world"]),
                "Initial controls differ",
            )
            grids = [first["world"], first["saved"], second["saved"]]
            a, b = common(row)
            origin = a[:0:-1]
            zs = planes(row, grids[0])
            data = xy.read(row["segment"] + ".u8")
            array = np.frombuffer(data, np.uint8).reshape(5, *(b - a)[1:])
            if reader is not None:
                require(data == cuts(row, grids[0], reader), "Absolute section differs")
            center = np.rint(grids[0][2, 2, :2] - origin).astype(int)
            # The original crop-local tie rule is applied before rebasing into common XY.
            orig = np.array(row["canonical_zyx"][:0:-1])
            cx, cy = np.rint(grids[0][2, 2, :2] - orig).astype(int) + orig - origin
            require(
                np.array_equal(center, [cx, cy])
                and np.array_equal(
                    array[2, cy - 24 : cy + 25, cx - 24 : cx + 25], first["xy"]
                ),
                "Incorrect center or indexed XY cut",
            )
            for level in zs:
                for g in grids:
                    local = section(g, level)[:, :2] - origin
                    require(
                        (local >= 0).all() and (local < (b - a)[:0:-1]).all(),
                        "Trace outside common XY",
                    )
            textures = [
                second["stock"][0, 2],
                first["stock"][1, 2],
                second["stock"][1, 2],
            ]
            sites.append(
                {
                    "segment": row["segment"],
                    "center": row["center_rc"],
                    "origin": origin.tolist(),
                    "levels": zs,
                    "width": int(b[2] - a[2]),
                    "height": int(b[1] - a[1]),
                    "xy": encoded(data),
                    "grids": [g.tolist() for g in grids],
                    "images": [encoded(img.tobytes()) for img in textures],
                }
            )
    if reader is not None:
        require(reader.reads == pins, "Source set differs")
    return {"scale": fine_view.SCALE, "phase": fine_view.PHASE, "sites": sites}


def page(cache=None):
    data = json.dumps(
        records(cache), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    template = field.blob(TEMPLATE)
    require(
        template.count(b"__DATA__") == 1 and "<" not in data, "Invalid page template"
    )
    return template.replace(b"__DATA__", data.encode())


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    options = cli.add_mutually_exclusive_group(required=True)
    options.add_argument("--verify", action="store_true")
    options.add_argument("--output", type=Path)
    options.add_argument("--archive-out", type=Path)
    cli.add_argument(
        "--cache", type=Path, help="Optional local native trial cache. Never downloads."
    )
    a = cli.parse_args()
    try:
        if a.archive_out:
            require(a.cache is not None, "Supply --cache for archive reconstruction")
            archive(a.archive_out, a.cache)
        else:
            data = page(a.cache)
            if a.verify:
                require(data == field.blob(ROOT / "sections.html"), "Viewer changed")
            else:
                with fine.new_path(a.output).open("xb") as f:
                    f.write(data)
    except (ValueError, KeyError, OSError, IndexError, BadZipFile) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
