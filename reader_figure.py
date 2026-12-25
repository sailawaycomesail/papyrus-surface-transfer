"""Render two fixed reader fields from archived CT arrays and XY intersections."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from cross_view import INK, MUTED, TEAL, read, write
from replica_figure import Plate

ROOT = Path(__file__).resolve().parent / "results" / "reader"
FIELDS = (
    ("w016-reserved-1", "PHerc0139", "20261223220525", 512),
    ("46527-reserved-1", "PHerc0814", "20261223201937", 256),
)
TRACES = {"unchanged": "#ff9936", "smooth": "#36efe1"}
SIDE = 369
LEFT = tuple(40 + 397 * col for col in range(4))
WHITE = 210


def checked(path, hashes):
    with np.load(path, allow_pickle=False) as archive:
        data = {k: archive[k] for k in hashes}
    for k, a in data.items():
        if hashlib.sha256(np.ascontiguousarray(a)).hexdigest() != hashes[k]:
            raise ValueError(f"Changed array {path.name} / {k}")
    return data


def panels(path, key, sample, volume, size, row, report):
    if not (
        key == row["id"] == report["id"]
        and row["sample"] == sample
        and row["volume"] == volume
        and row["shape"] == [size, size]
        and row["case"] == report["case"] == key.split("-")[0]
        and row["group"] == "reserved"
        and report["radius"] == 80
    ):
        raise ValueError("Unexpected reader field or section radius")
    uv = checked(
        path / (key + ".npz"),
        {k: row["arrays"][k] for k in ("stack", "xyz", "support")},
    )
    arrays = checked(path / (key + "-sections.npz"), report["arrays"])
    anchor = report["anchors"][4]
    r, c = anchor["local_rc"]
    h, w = row["shape"]
    xyz = uv["xyz"][:, r, c]
    metrics = report["metrics"]
    if not (
        h == w
        and (r, c) == (h // 2, w // 2)
        and anchor["index"] == 4
        and arrays["xy"].shape[1:] == (161, 161)
        and np.array_equal(xyz, anchor["surface_xyz"])
        and np.array_equal(np.rint(xyz), anchor["center_xyz"])
        and uv["stack"].shape == (21, h, w)
        and uv["xyz"].shape == (3, h, w)
        and hashlib.sha256(
            np.ascontiguousarray(np.moveaxis(uv["xyz"], 0, -1))
        ).hexdigest()
        == report["inputs"]["smooth"]["centers"]
        and row["arrays"]["stack"] == report["inputs"]["smooth"]["stack"]
        and arrays["common"].shape == (h, w)
        and np.all(arrays["common"] == 1)
        and np.all(uv["support"] == 1)
        and metrics["common"] == metrics["total"] == h * w
    ):
        raise ValueError("Expected full support and exact center correspondence")
    planes = (arrays["previous"], arrays["unchanged"], uv["stack"][10])
    if any(a.dtype != np.uint8 or a.shape != (h, w) for a in planes):
        raise ValueError("Invalid plane shape or type")
    lines = {}
    for method, a in zip(TRACES, planes[1:], strict=True):
        # Independently check the plane labels. The 21-plane values below are
        # the recorded full-stack measurements from reader_sections.py.
        r10 = np.corrcoef(planes[0].ravel(), a.ravel())[0, 1]
        if not (
            abs(r10 - metrics[method]["plane_10"]) <= 5.1e-10
            and -1 <= metrics[method]["stack"] <= 1
        ):
            raise ValueError("Recorded plane 10 correlation differs")
        start, count = anchor["segments"][method]
        lines[method] = arrays["trace_" + method][start : start + count]
        if not (
            start >= 0
            and count
            and lines[method].shape == (count, 4)
            and np.isfinite(lines[method]).all()
        ):
            raise ValueError("Missing or malformed trace")
    return planes, arrays["xy"][anchor["index"]], lines, anchor["center_xyz"]


def gray(a):
    """One linear CT display window for all eight views."""
    return Image.fromarray(
        np.clip(np.rint(a.astype(float) * (255 / WHITE)), 0, 255).astype("u1")
    )


def section(xy, lines):
    """Draw the stored XY segments, mapping integer voxels to pixel centers."""
    n = SIDE * 4
    panel = gray(xy).resize((n, n), Image.Resampling.BILINEAR).convert("RGB")
    pen = ImageDraw.Draw(panel)
    for name, color in TRACES.items():
        coords = np.rint((lines[name].astype(float) + 0.5) * n / 161 - 0.5).astype(int)
        for width, fill in ((20, "#132323"), (13, color)):
            for x1, y1, x2, y2 in coords.tolist():
                pen.line((x1, y1, x2, y2), fill=fill, width=width)
                # Cover segment joins without connecting across missing cells.
                d = width // 2
                for x, y in ((x1, y1), (x2, y2)):
                    pen.ellipse((x - d, y - d, x + d, y + d), fill=fill)
    return panel.resize((SIDE, SIDE), Image.Resampling.LANCZOS)


def ticks(p, x, y, n):
    mid = int((n // 2 + 0.5) * SIDE / n)
    for a, b in ((-11, -3), (SIDE + 2, SIDE + 10)):
        p.pen.line((x + a, y + mid, x + b, y + mid), fill=INK, width=4)
        p.pen.line((x + mid, y + a, x + mid, y + b), fill=INK, width=4)


def figure(path):
    rows = {row["id"]: row for row in read(path / "index.json")}
    reports = read(path / "sections.json")
    p = Plate(1640, 1358)
    p.text(40, 24, "SURFACE REGISTRATION     /     TWO PAPYRUS SCROLLS", 23, TEAL, True)
    p.text(37, 64, "Tracing the surface in December CT", 48, INK, True)
    p.text(
        40,
        135,
        "The first three views show plane 10. At right, both grids intersect the same native XY slice.",
        28,
        MUTED,
    )
    for x, title in zip(
        LEFT, ("Earlier CT", "December CT", "December CT", "December XY"), strict=True
    ):
        p.text(x, 203, title, 32, INK, True)
    p.text(LEFT[0], 251, "Reference grid", 26, MUTED)
    for x, color, label in zip(
        LEFT[1:3], TRACES.values(), ("Unchanged grid", "Smooth transfer"), strict=True
    ):
        p.pen.line((x, 268, x + 49, 268), fill=INK, width=12)
        p.pen.line((x, 268, x + 49, 268), fill=color, width=8)
        p.text(x + 66, 251, label, 26, MUTED)
    p.text(LEFT[3], 251, "161 × 161  ·  X right, Y down", 25, MUTED)

    for i, (key, sample, volume, size) in enumerate(FIELDS):
        row, report = rows[key], reports[key]
        planes, xy, lines, xyz = panels(path, key, sample, volume, size, row, report)
        y = 310 + i * 458
        for x, a in zip(LEFT[:3], planes, strict=True):
            p.image.paste(
                gray(a).resize((SIDE, SIDE), Image.Resampling.BILINEAR), (x, y)
            )
            ticks(p, x, y, len(a))
        p.image.paste(section(xy, lines), (LEFT[3], y))
        ticks(p, LEFT[3], y, len(xy))
        base = y + SIDE + 17
        p.text(LEFT[0], base, sample + "  /  " + row["case"], 28, TEAL, True)
        for x, name in zip(LEFT[1:3], TRACES, strict=True):
            p.text(
                x, base, f"r = {report['metrics'][name]['stack']:.3f}", 29, INK, True
            )
        p.text(LEFT[3], base + 3, "XYZ   " + "   ".join(map(str, xyz)), 25, MUTED, True)

    p.rule(1208)
    p.text(
        40,
        1227,
        "Pearson r compares all 21 planes to the earlier CT, with no local shifts. Ticks mark the field centers.",
        27,
        INK,
    )
    p.text(
        40,
        1272,
        "Surface views span 512 × 512 pixels above and 256 × 256 below. All panels use the same CT window.",
        24,
        MUTED,
    )
    p.text(40, 1315, "Vesuvius Challenge data   ·   CC BY-NC 4.0", 21, MUTED)
    p.text(1252, 1315, "CT     0", 21, INK)
    ramp = np.tile(np.linspace(0, WHITE, 192), (20, 1))
    p.image.paste(gray(ramp), (1348, 1319))
    p.text(1554, 1315, str(WHITE), 21, INK)
    return p.png()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader", type=Path, default=ROOT)
    parser.add_argument(
        "--output", type=Path, help="New PNG file, default READER/registration.png"
    )
    parser.add_argument(
        "--verify", action="store_true", help="Compare the existing PNG byte for byte"
    )
    args = parser.parse_args()
    write(
        args.output or args.reader / "registration.png",
        figure(args.reader),
        args.verify,
    )
