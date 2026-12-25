"""Rebuild the December geometry and March CT comparison entirely offline."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image

from cross_view import INK, MUTED, TEAL, read, write
from ray_fields import summarize
from ray_plan import CONTROL, ROOT, require
from ray_study import assess, restore
from replica_figure import Plate

WINDOW = (0, 220)
DIFF_MAX = 20
PANELS = (48, 570, 1092)
SIZE = 500
METHODS = {
    "native": "Original tangents",
    "guard": "Local guard",
    "smooth": "Global smoothing",
    "wide": "Wider tangents",
}


def geometry():
    """Recompute the plotted totals from all site rows and check the audit linkage."""
    check = read(ROOT / "verification.json")
    for file in ("fields", "freeze"):
        digest = sha256((ROOT / (file + ".json")).read_bytes()).hexdigest()
        require(digest == check[file + "_sha256"], "Changed geometry input")
    study = read(ROOT / "fields.json")
    report = summarize(list(study["sites"].values()), 128, tuple(METHODS))
    require(
        report == study["overall"]
        and len(study["samples"]) == check["scans"] == 5
        and report["fields"] == check["fields"] == 279
        and report["pixels"] == check["rays_per_method"]
        and report["quads"] == check["quads_per_method"]
        and check["grids_with_fields"] == 93,
        "Geometry totals disagree",
    )
    return report, check


def examples():
    """The two first coarse segments, fixed in the protocol before CT sampling."""
    fine = read(ROOT / "fine.json")["fields"]
    plan = read(ROOT / "plan.json")["fine"]
    keys = sorted(set(plan) - {CONTROL})[:2]
    require(
        keys == ["20250928235954", "20260225160055"] and set(fine) == set(plan),
        "Illustration roster changed",
    )
    for key in keys:
        row = fine[key]
        with np.load(ROOT / (key + ".npz"), allow_pickle=False) as f:
            data = dict(f)
        measured = assess(key, plan[key], data, row["sources"])
        require(
            all(row[k] == value for k, value in measured.items())
            and data["original"].shape == (21, 64, 64)
            and data["guard_valid"].all()
            and row["geometry"]["guard"]["changed"] == 0
            and np.array_equal(data["native"], data["guard"])
            and row["sources"]["guard"]["center_plane"] == 10,
            "Expected intact, fully supported center images with no direction edits",
        )
        left = restore(data["original"])[10]
        right = data["guard"][10]
        yield key, row["origin_rc"], left, right, row["texture"]["guard"]["vs_supplied"]


def ct_panel(a):
    require(a.shape == (256, 256) and a.dtype == np.uint8, "Invalid CT plane")
    lo, hi = WINDOW
    y = np.clip(np.rint((a.astype(float) - lo) * (255 / (hi - lo))), 0, 255)
    return Image.fromarray(y.astype(np.uint8)).resize(
        (SIZE, SIZE), Image.Resampling.BILINEAR
    )


def palette(values):
    """Shared sequential scale. Absolute differences are taken before windowing."""
    colors = np.array(
        [[13, 32, 49], [30, 86, 110], [58, 151, 145], [185, 208, 131], [255, 238, 160]]
    )
    scale = np.linspace(0, DIFF_MAX, len(colors))
    rgb = np.stack([np.interp(values, scale, c) for c in colors.T], axis=-1)
    return Image.fromarray(np.rint(rgb).astype(np.uint8))


def table(p, report, check):
    m = report["methods"]
    gain = 100 * (1 - m["guard"]["reversed"] / m["native"]["reversed"])
    require(m["guard"]["peak"] == 1, "Movement bound differs")
    p.text(
        48,
        24,
        f"DECEMBER GEOMETRY    /    {check['scans']} SCROLLS    ·    {check['grids_with_fields']} GRIDS    ·    {report['fields']} FIELDS    ·    {report['quads']:,} CELLS",
        24,
        TEAL,
        True,
    )
    p.text(
        45,
        64,
        f"{gain:.0f}% fewer orientation failures with a one-voxel cap",
        49,
        INK,
        True,
    )
    p.text(
        48,
        136,
        "A cell counts once if a corner Jacobian falls to zero or below within the tested depth range.",
        27,
        MUTED,
    )
    p.text(48, 195, "Direction rule", 26, MUTED, True)
    for x, s in [
        (858, "Affected cells"),
        (998, "Fields"),
        (1238, "Rays moved"),
        (1592, "Peak shift (voxels)"),
    ]:
        p.text(x, 195, s, 26, MUTED, True, "ra")
    p.rule(236)
    xmax = max(row["reversed"] for row in m.values())
    for i, (key, title) in enumerate(METHODS.items()):
        row = m[key]
        top = 250 + i * 56
        color = TEAL if key == "guard" else INK
        if key == "guard":
            p.pen.rectangle((32, top - 10, 1608, top + 42), fill="#deebe3")
        p.text(48, top, title, 29, color, True)
        p.pen.rectangle((390, top + 11, 718, top + 25), fill="#d4dcd6")
        width = round(328 * row["reversed"] / xmax)
        if width:
            p.pen.rectangle(
                (390, top + 11, 389 + width, top + 25),
                fill=color if key == "guard" else "#537175",
            )
        for x, s in [
            (858, f"{row['reversed']:,}"),
            (998, f"{row['sites_reversed']:,}"),
            (1238, f"{100 * row['changed'] / report['pixels']:.1f}%"),
            (1592, f"{row['peak']:.2f}"),
        ]:
            p.text(x, top, s, 29, color, key == "guard", "ra")
    p.rule(478)


def figure():
    p = Plate(1640, 2018)
    table(p, *geometry())
    p.text(
        48,
        509,
        "PHerc0814    /    MARCH CT    ·    2.399 µm VOXELS    ·    CENTER PLANE 10",
        24,
        TEAL,
        True,
    )
    p.text(46, 552, "Two ways to sample the same field", 43, INK, True)
    p.text(
        48,
        613,
        "The guard changed no rays in these two fields. The images compare sampling densities at the same depth.",
        26,
        MUTED,
    )
    for x, heading in zip(
        PANELS, ("Supplied layer", "Direct CT", "Absolute difference"), strict=True
    ):
        p.text(x, 672, heading, 32, INK, True)
    p.text(PANELS[0], 717, "64 × 64 enlarged bilinearly", 26, MUTED)
    p.text(PANELS[1], 717, "256 × 256 sampled directly", 26, MUTED)
    x = PANELS[2]
    p.text(x, 717, "0", 25, MUTED)
    p.image.paste(
        palette(np.tile(np.linspace(0, DIFF_MAX, 285), (20, 1))), (x + 27, 722)
    )
    p.text(x + 324, 717, f"{DIFF_MAX}+  CT units", 25, MUTED)
    for i, (key, rc, left, right, metrics) in enumerate(examples()):
        y = 765 + 558 * i
        for px, plane in zip(PANELS[:2], (left, right), strict=True):
            p.image.paste(ct_panel(plane), (px, y))
        diff = np.abs(left.astype(np.int16) - right)
        p.image.paste(
            palette(diff).resize((SIZE, SIZE), Image.Resampling.NEAREST), (PANELS[2], y)
        )
        p.text(PANELS[0], y + SIZE + 9, "Segment  " + key, 26, INK, True)
        p.text(
            PANELS[1], y + SIZE + 9, f"Source row {rc[0]}   ·   col {rc[1]}", 26, MUTED
        )
        p.text(
            PANELS[2],
            y + SIZE + 9,
            f"21-plane MAE  {metrics['mae']:.2f}   ·   r  {metrics['r']:.3f}",
            25,
            INK,
            True,
        )
    p.rule(1889)
    p.text(
        48,
        1908,
        "Stack metrics exclude a two-pixel border. The images lack ground-truth labels, so accuracy remains unknown.",
        25,
        MUTED,
    )
    p.text(48, 1960, "Vesuvius Challenge data   ·   CC BY-NC 4.0", 23, MUTED)
    p.text(
        1592, 1960, f"Fixed CT window   {WINDOW[0]}–{WINDOW[1]}", 23, MUTED, False, "ra"
    )
    return p.png()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "comparison.png", help="New PNG file"
    )
    parser.add_argument(
        "--verify", action="store_true", help="Check the existing PNG byte for byte"
    )
    args = parser.parse_args()
    write(args.output, figure(), args.verify)
