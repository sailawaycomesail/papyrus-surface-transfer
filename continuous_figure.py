"""Render two registered fields from the archived comparison maps, offline."""

from __future__ import annotations

import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor, PngImagePlugin

from continuous_metrics import transitions
from continuous_view import CASES, ROOT, check_arrays
from cross_view import INK, MUTED, TEAL, contrast, read, write
from earlier_predict import digest
from replica_figure import Plate

FIELDS = ("w016-reserved-1", "46527-reserved-1")
SCORE = ("#15243b", "#175070", "#127d83", "#49aa95", "#accc82", "#f8df74", "#fff6cf")
SPREAD = ("#1e233c", "#544577", "#a8638a", "#e79c67", "#fff1ad")
TICK = "#a34c24"
PANEL, GAP, LEFT = 384, 28, 48
XS = [LEFT + i * (PANEL + GAP) for i in range(4)]
RIGHT = XS[-1] + PANEL


def colors(a, stops):
    """Mirror the viewer's 1,025 linear-palette steps and JS nearest rounding."""
    anchors = np.array([ImageColor.getrgb(s) for s in stops], dtype=float)
    t = np.linspace(0, len(stops) - 1, 1025)
    i = np.minimum(t.astype(int), len(stops) - 2)
    lut = anchors[i] + (anchors[i + 1] - anchors[i]) * (t - i)[:, None]
    ix = np.floor(1024 * np.asarray(a, float) + 0.5).astype(int)
    return np.floor(lut + 0.5).astype("u1")[ix]


def load(folder, name):
    """Bind both the printed ratios and the display arrays to the frozen field."""
    (row,) = (r for r in read(folder / "index.json") if r["id"] == name)
    (plan,) = (r for r in read(folder / "plan.json")["rows"] if r["id"] == name)
    if any(row[k] != plan[k] for k in ("case", "group", "origin_rc", "shape_rc")):
        raise ValueError("Display crop differs from the plan")
    raw = (folder / (name + ".npz")).read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError("Map archive digest mismatch")
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        arrays = dict(z)
    shape = row["shape_rc"]
    check_arrays(arrays, shape)
    report = read(folder / "reports.json")[name]
    if (
        shape[0] != shape[1]
        or not arrays["support"].all()
        or any(digest(v) != report["outputs"][k] for k, v in arrays.items())
    ):
        raise ValueError("Incomplete or changed display maps")
    ratios = {}
    for k in ("isolated", "blended"):
        stats = report["engineering"][k]["at_128"]
        if transitions(arrays[k], row["origin_rc"]) != stats:
            raise ValueError("Reported transitions differ from the maps")
        ratios[k] = stats["ratio"]
    return row, arrays, ratios


def headers(p):
    p.text(
        48, 30, "SURFACE TRANSFER     /     TWO UNANNOTATED CT CROPS", 23, TEAL, True
    )
    p.text(45, 73, "Hann blending reduces score jumps at tile edges", 50, INK, True)
    p.text(
        48,
        151,
        "The same detector scores each crop in 128 × 128 windows. Arrows show the change from no overlap to 50% overlap.",
        27,
        MUTED,
    )
    p.rule(212)
    gradient = np.tile(np.linspace(0, 1, PANEL), (16, 1))
    for x, title, scale, lo, mid, hi in zip(
        XS,
        ["CT plane 10", "Isolated scores", "Hann blend", "Disagreement"],
        [
            np.rint(gradient * 255).astype("u1"),
            colors(gradient, SCORE),
            colors(gradient, SCORE),
            colors(gradient, SPREAD),
        ],
        ["≤12", "0", "0", "0"],
        ["96", "0.5", "0.5", "0.25"],
        ["≥180", "1", "1", "0.5"],
        strict=True,
    ):
        p.text(x, 234, title, 31, INK, True)
        p.image.paste(Image.fromarray(scale), (x, 290))
        for dx, label, anchor in (
            (0, lo, "la"),
            (PANEL // 2, mid, "ma"),
            (PANEL, hi, "ra"),
        ):
            p.text(x + dx, 312, label, 22, MUTED, False, anchor)


def ticks(p, x, y, row):
    """Keep alignment cues outside the observed data, including CT and spread."""
    side = row["shape_rc"][0]
    for axis, start in enumerate(row["origin_rc"]):
        for t in range(128 - start % 128, side, 128):
            k = round(t * PANEL / side)
            if axis:
                pts = [(x + k, y - 2), (x + k - 7, y - 13), (x + k + 7, y - 13)]
            else:
                pts = [(x - 2, y + k), (x - 13, y + k - 7), (x - 13, y + k + 7)]
            p.pen.polygon(pts, fill=TICK)


def field(p, y, row, m, ratios):
    sample = CASES[row["case"]][0]
    r, c = row["origin_rc"]
    n = row["shape_rc"][0]
    p.text(48, y, f"{sample}  /  {row['case']}", 29, TEAL, True)
    p.text(460, y + 3, f"{n} × {n} px    ·    UV origin ({r}, {c})", 24, MUTED)
    p.text(1112, y + 3, "Seam ratio", 25, MUTED)
    p.text(
        RIGHT,
        y - 4,
        f"{ratios['isolated']:.3f}   →   {ratios['blended']:.3f}",
        34,
        TEAL,
        True,
        "ra",
    )
    panels = (
        contrast(m["ct"]),
        colors(m["isolated"], SCORE),
        colors(m["blended"], SCORE),
        colors(2 * m["spread"], SPREAD),
    )
    for x, a in zip(XS, panels, strict=True):
        # Each field is shown in full, with identical resampling for all four maps.
        im = Image.fromarray(a).resize(
            (PANEL, PANEL),
            Image.Resampling.BOX if n > PANEL else Image.Resampling.NEAREST,
        )
        p.image.paste(im, (x, y + 66))
        ticks(p, x, y + 66, row)


def comparison(folder=ROOT):
    p = Plate(RIGHT + LEFT, 1490)
    headers(p)
    exact = {}
    for name, y in zip(FIELDS, (367, 851), strict=True):
        row, m, ratios = load(folder, name)
        field(p, y, row, m, ratios)
        exact[name] = ratios
    p.rule(1330)
    p.pen.polygon([(56, 1375), (47, 1360), (65, 1360)], fill=TICK)
    p.text(81, 1350, "Seam ratio", 25, INK, True)
    p.text(
        259,
        1350,
        "Mean absolute score jump at marked edges divided by the mean 16 px to either side. Equal jumps give 1.",
        25,
        MUTED,
    )
    p.text(
        48,
        1396,
        "Disagreement is the weighted standard deviation of overlapping scores. Smoother predictions do not establish ink.",
        25,
        MUTED,
    )
    p.text(
        48,
        1447,
        "Vesuvius Challenge data   ·   CC BY-NC 4.0     /     ScrollPrize ink_9um detector     /     Pooled UV coordinates in row, column order",
        20,
        MUTED,
    )
    # Retain the full precision alongside the rounded, readable labels.
    meta = PngImagePlugin.PngInfo()
    meta.add_text(
        "Seam ratios", json.dumps(exact, sort_keys=True, separators=(",", ":"))
    )
    buf = BytesIO()
    p.image.save(buf, format="PNG", pnginfo=meta)
    return buf.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    write(args.output / "comparison.png", comparison(), args.verify)
