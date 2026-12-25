"""Paired surfaces, physical XY sections and raw coarse predictions on two scrolls."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from cross_view import CORAL, INK, MUTED, TEAL, TITLE, contrast, write
from earlier_grid import CASES, ROOT, grid, local, render, scan
from earlier_predict import digest
from ink_patch import assemble, published, request
from ink_split import actual_chunks, lock_or_compare, read
from pooled_grid import sample_xyz
from replica_figure import Plate

METHODS = ("previous", "unchanged", "axial", "smooth")
RADIUS = 162


def trace(surface, center):
    """Intersect bilinear-raster triangles with a constant-z slice at the patch center."""
    xyz = surface.astype(float) - center
    a, b, c, d = xyz[:-1, :-1], xyz[:-1, 1:], xyz[1:, 1:], xyz[1:, :-1]
    v = np.stack([a, b, c, a, c, d], axis=2).reshape(-1, 3, 3)
    v = v[(v[:, :, 2].min(1) < 0) & (v[:, :, 2].max(1) >= 0)]
    nxt = np.roll(v, -1, axis=1)
    hit = (v[:, :, 2] < 0) != (nxt[:, :, 2] < 0)
    anchor = v[hit]
    delta = nxt[hit] - anchor
    xy = anchor[:, :2] - delta[:, :2] * anchor[:, 2:3] / delta[:, 2:3]
    return np.round(xy.reshape(-1, 2, 2) + RADIUS, 5)


def select(case):
    record = read(ROOT / "examples.json")[case]
    shape = tuple(record["blocks_rc"])
    first, blocks = request(case, record["point_rc"], shape)
    eligible = {
        tuple(r["block"])
        for r in read(ROOT / (case + "-plan.json"))["eligible"]
        if r["group"] == "separate"
    }

    def fits(pt):
        return all((pt[0] + r, pt[1] + c) in eligible for r, c in np.ndindex(*shape))

    if not (
        first.tolist() == record["top_left_block"]
        and tuple(first) == min(p for p in eligible if fits(p))
    ):
        raise ValueError("Changed demonstration address")
    return shape, blocks


def build(case, destination):
    shape, blocks = select(case)
    g = grid(case)
    result = {}
    receipt = {}
    yy, xx = np.mgrid[-RADIUS : RADIUS + 1, -RADIUS : RADIUS + 1]
    for m in METHODS:
        batch = np.stack([render(case, g, b, m) for b in blocks])
        score = published(case, m, blocks, batch)
        xyz = np.stack([local(g, b, case, m)[0].transpose(2, 0, 1) for b in blocks])
        surf = assemble(xyz, shape).transpose(1, 2, 0)
        center = surf[192, 192]
        xy = center + np.stack([xx, yy, np.zeros_like(xx)], axis=-1)
        result[m + "_xy"] = sample_xyz(
            scan(case, m), xy.reshape(1, -1, 3), np.ones(xx.shape, bool)
        )[0]
        result[m + "_uv"] = assemble(batch[:, 15], shape)
        result[m + "_logits"] = assemble(score, shape)
        result[m + "_trace"] = trace(surf, center)
        receipt[m] = {
            "center_xyz": center.tolist(),
            "xy_chunks_zyx": sorted(map(list, actual_chunks(xy))),
        }
        if not len(result[m + "_trace"]):
            raise ValueError("Cannot trace this XY plane")
        print(case, m, flush=True)
    record = {"xy": receipt, "arrays": {k: digest(v) for k, v in result.items()}}
    lock_or_compare(ROOT / (case + "-example.json"), record)
    with destination.open("xb") as f:
        np.savez_compressed(f, **result)


def ramp(x):
    """Display the same logistic score transform for every method and scroll."""
    t = 1 / (1 + np.exp(-x.astype(float)))
    palette = np.array(
        [[21, 37, 55], [54, 92, 111], [107, 160, 154], [229, 173, 89], [255, 240, 169]]
    )
    return np.rint(
        np.stack([np.interp(t, np.linspace(0, 1, 5), c) for c in palette.T], axis=-1)
    ).astype("u1")


def draw(case):
    plan = read(ROOT / "examples.json")[case]
    with np.load(ROOT / (case + "-example.npz"), allow_pickle=False) as src:
        data = dict(src)
    if {k: digest(v) for k, v in data.items()} != read(ROOT / (case + "-example.json"))[
        "arrays"
    ]:
        raise ValueError("Different example archive")
    p = Plate(1700, 1450)
    name = {"w016": "PHerc0139   /   w016", "46527": "PHerc0814   /   46527"}[case]
    p.text(
        44,
        31,
        name + "     •     SAME UV PATCH     /     3.04 mm ACROSS",
        22,
        TEAL,
        True,
    )
    p.text(42, 76, "Where the surface lands and what the detector sees", 44, INK, True)
    r, c = plan["point_rc"]
    p.text(
        45,
        142,
        f"Pooled UV point ({r}, {c}) in the first window. Each column covers 36 adjacent inputs at 7.91 µm nominal pitch.",
        25,
        MUTED,
    )
    for j, m in enumerate(METHODS):
        x = 192 + j * 376
        p.text(
            x,
            205,
            TITLE[m] if j == 0 else "Dec  /  " + TITLE[m],
            27,
            TEAL if j == 3 else INK,
            True,
        )
        uv = Image.fromarray(contrast(data[m + "_uv"])).resize(
            (351, 351), Image.Resampling.LANCZOS
        )
        p.image.paste(uv, (x, 260))
        xy = (
            Image.fromarray(contrast(data[m + "_xy"]))
            .convert("RGB")
            .resize((1053, 1053), Image.Resampling.BICUBIC)
        )
        pen = ImageDraw.Draw(xy)
        for seg in data[m + "_trace"]:
            pen.line(
                [tuple((pt + 0.5) * 1053 / 325) for pt in seg], fill=CORAL, width=6
            )
        p.image.paste(xy.resize((351, 351), Image.Resampling.LANCZOS), (x, 631))
        logits = Image.fromarray(ramp(data[m + "_logits"])).resize(
            (351, 351), Image.Resampling.NEAREST
        )
        p.image.paste(logits, (x, 1002))
    for y, title, desc in [
        (260, "Surface", "384 × 384"),
        (631, "XY slice", "325 × 325"),
        (1002, "Detector", "24 × 24"),
    ]:
        p.text(41, y + 7, title, 25, INK, True)
        p.text(41, y + 54, desc, 20, MUTED)
    p.pen.line((45, 375, 161, 375), fill=INK, width=5)
    p.text(45, 389, "1 mm", 19, MUTED)
    p.pen.line((45, 746, 161, 746), fill=CORAL, width=4)
    p.text(45, 758, "Trace", 19, MUTED)
    p.text(43, 1114, "Higher", 18, MUTED)
    p.image.paste(
        Image.fromarray(ramp(np.tile(np.linspace(3, -3, 115)[:, None], (1, 26)))),
        (45, 1145),
    )
    p.text(43, 1269, "Lower", 18, MUTED)
    p.rule(1376)
    p.text(
        44,
        1397,
        "Raw spatial resolution, fixed score colors. GP Scroll 1 model by Youssef Nader. Vesuvius Challenge data · CC BY-NC 4.0",
        22,
        MUTED,
    )
    return p.png()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=CASES)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--measure", type=Path, help="New NPZ for sampled CT and score views"
    )
    mode.add_argument("--verify", action="store_true")
    p.add_argument("--out", type=Path, help="New PNG path, for figure mode")
    a = p.parse_args()
    if a.measure:
        if a.measure.exists():
            p.error("Choose a new archive")
        build(a.case, a.measure)
    else:
        write(a.out or ROOT / (a.case + ".png"), draw(a.case), a.verify)
