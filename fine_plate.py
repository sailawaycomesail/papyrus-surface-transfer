# SPDX-License-Identifier: MIT
"""Pair a single four-cell patch with its XY section in three real scans."""

import argparse
import base64
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import field_return as field
import fine_kit
import fine_native
import fine_projection as fine
import numpy as np
from atlas_figure import SUB, TEAL, Art, S
from field_return import require
from locator_view import lines, surface
from PIL import Image, ImageDraw
from slice_render import ROOT, encode, interpolate, stretch
from slice_view import embedded

OUTPUT = Path(__file__).resolve().parent / "results/fine_field/three.png"


def decode(value):
    with Image.open(BytesIO(base64.b64decode(value, validate=True))) as pic:
        require(pic.mode == "L", "Expected a grayscale image")
        return np.array(pic)


def fine_data():
    with TemporaryDirectory() as tmp, ZipFile(fine_kit.ARCHIVE) as z:
        folder = Path(tmp) / fine.SAMPLE
        for k in fine_native.files():
            entry = fine.SAMPLE + "/" + k
            require(z.getinfo(entry).file_size <= 1024**2, "Oversize field part")
            dest = folder / k
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(z.read(entry))
        target = Path(tmp) / "verified"
        target.mkdir()
        spec = fine_native.stage(folder, target)
        ct = field.volume(target, spec)
        g = field.load_field(target)[3].astype(float)
    points = surface(g, step=78)
    require(
        np.all(points >= 0) and np.all(np.floor(points) + 1 < ct.shape[::-1]),
        "Outside the fixed fine crop",
    )
    flat = interpolate(ct, points)
    z = round(g[2, 2, 2])
    xy = ct[z]
    return (
        decode(encode(flat, stretch([flat]))),
        decode(encode(xy, stretch([xy]))),
        np.asarray(lines(g, z)),
        spec["origin_xyz"][2] + z,
    )


def coarse():
    doc = embedded("surfaces", (ROOT / "surfaces.html").read_bytes())[
        fine.SAMPLE + "/" + fine.SEG
    ]
    require(
        doc["center"] == [85, 75] and doc["scans"] == [fine.HISTORICAL, fine.DECEMBER],
        "Incorrect companion fields",
    )
    for k, side in [(0, 0), (4, 1)]:
        flat = decode(doc["flat"][k])[40:121, 40:121]
        xy = decode(doc["cuts"][side])
        points = np.array(doc["controls"][k]) - [*doc["xy_origin"], 0]
        x, y = np.rint(points[4, 4, :2]).astype(int)
        box = xy[y - 31 : y + 32, x - 43 : x + 44]
        z = doc["zh"][side]
        trace = np.asarray(lines(points[2:7, 2:7], z))
        trace[:, :, 2:] -= [x - 43, y - 31]
        require(
            box.shape == (63, 87) and flat.shape == (81, 81), "Incomplete coarse patch"
        )
        yield flat, box, trace, z


def panel(art, src, segments, x, y, w, h):
    tile = (
        Image.fromarray(src)
        .convert("RGB")
        .resize((w * S, h * S), Image.Resampling.NEAREST)
    )
    pen = ImageDraw.Draw(tile)
    require(len(segments) > 0, "Missing trace")
    for a, b in segments:
        p = (np.stack((a, b)) + 0.5) * np.array(tile.size) / src.shape[::-1]
        pen.line(p.ravel().tolist(), fill="#122a29", width=5 * S)
        pen.line(p.ravel().tolist(), fill="#56ffcf", width=2 * S)
    art.image.paste(tile, (x * S, y * S))


def figure():
    a = Art(1146)
    a.text(
        42,
        30,
        "PHerc0343P    /    SEGMENT 20250902170441    /    ROW 85, COLUMN 75",
        18,
        TEAL,
        "Sans-Bold",
    )
    a.text(42, 68, "One patch of papyrus in three volumes", 43, style="Serif")
    a.text(
        42,
        128,
        "The green trace links each flattened surface to the XY section below it.",
        23,
        SUB,
    )
    titles = (
        "Historical  ·  8.64 µm",
        "December  ·  8.64 µm",
        "Fine scan  ·  2.215 µm",
    )
    notes = ("Original mesh", "Local profile placement", "Official transferred mesh")
    for k, (flat, xy, trace, z) in enumerate([*coarse(), fine_data()]):
        x = 42 + 456 * k
        a.text(x, 188, titles[k], 25, style="Sans-Bold")
        a.text(x, 225, notes[k], 19, SUB)
        panel(a, flat, trace[:, :, :2] * ((flat.shape[0] - 1) / 4), x, 260, 438, 438)
        a.text(x, 715, f"XY   ·   Z {z:,}", 20, TEAL, "Sans-Bold")
        panel(
            a, xy, trace[:, :, 2:], x, 750, 438, round(438 * xy.shape[0] / xy.shape[1])
        )
    a.rule(42, 1089, 1398, 1089)
    a.text(
        42,
        1106,
        "Vesuvius Challenge and contributors  ·  CC BY-NC 4.0  ·  Contrast adjusted for display  ·  Processing by OpenAI Codex agents",
        17,
        SUB,
    )
    return a.bytes()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--verify", action="store_true")
    group.add_argument("--output", type=Path)
    args = p.parse_args()
    data = figure()
    if args.verify:
        require(data == OUTPUT.read_bytes(), "Different comparison figure")
    else:
        with args.output.open("xb") as f:
            f.write(data)
    print(field.h(data))


if __name__ == "__main__":
    main()
