# SPDX-License-Identifier: MIT
"""Draw a native before/after plate at zero depth from the saved 48-push trial."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import field_return as field
import fine_projection as fine
import numpy as np
from atlas_figure import SUB, TEAL, Art, S
from field_return import require
from PIL import Image

import fieldmap_examples as examples
import fieldmap_geometry as geometry
import fieldmap_view as view

DEST = geometry.ROOT / "edit.png"


def inputs():
    with TemporaryDirectory() as temp:
        top = Path(temp)
        trials = examples.unpack(top)
        root = top / examples.FIRST
        trial = trials[examples.FIRST]
        spec, before, after, cycle, _ = view.check_edit(
            root, root / "push-48.tifxyz", trial["field_sha256"], True
        )
        z = trial["z_local"][4]
        require(
            z + spec["origin_xyz"][2] == 10093 and cycle < 0.002014,
            "Changed address or cycle",
        )
        xy = np.fromfile(root / "xy.u8", "u1").reshape(9, 112, 384)[4]
        a, b = [
            np.fromfile(root / (k + ".u8"), "u1").reshape(view.SHAPE)[2]
            for k in ("base", "push-48")
        ]
        require(np.count_nonzero(b != a) == 89357, "Mismatched native views")
        return a, b, xy, intersection(before, z), intersection(after, z)


def intersection(grid, z):
    """At zero depth, Z is affine in row inside each cell for a fixed column."""
    xyz = grid.astype(float)
    lines = []
    for col in np.linspace(0, 4, 513):
        j = min(int(col), 3)
        v = col - j
        points = (1 - v) * xyz[:, j] + v * xyz[:, j + 1]
        zs = points[:, 2]
        require(
            np.all(np.diff(zs) > 0) and zs[0] < z < zs[-1], "Ambiguous intersection"
        )
        lines.append([np.interp(z, zs, points[:, axis]) for axis in (0, 1)])
    return np.array(lines)


def tone(a):
    return Image.fromarray(
        np.rint(np.clip((a.astype(float) - 32) * 255 / 128, 0, 255)).astype("u1")
    ).convert("RGB")


def signed(delta):
    base = np.array([22, 35, 36])
    shade = np.where((delta > 0)[..., None], [255, 182, 68], [65, 174, 255])
    t = np.minimum(1, np.abs(delta) / 32)[..., None]
    return Image.fromarray(np.rint(base + (shade - base) * t).astype("u1"))


def figure():
    a, b, xy, first, last = inputs()
    p = Art(1230)
    p.text(
        60,
        37,
        "PHerc0343P    /    2.215 µm CT    /    20250511003658    /    ROW 93, COLUMN 83",
        20,
        TEAL,
        "Sans-Bold",
    )
    p.text(57, 86, "A saved brush edit on one papyrus surface", 52, style="Serif")
    p.text(
        60,
        164,
        "Peak shift 5.45 µm   ·   Same CT and sample depth   ·   25 controls moved",
        26,
        SUB,
    )
    for k, (label, image) in enumerate(
        [
            ("Before", tone(a)),
            ("After 48 pushes", tone(b)),
            ("After minus before", signed(b.astype(int) - a)),
        ]
    ):
        x = 60 + k * 448
        p.text(x, 229, label, 25, style="Sans-Bold")
        p.image.paste(
            image.resize((424 * S, 424 * S), Image.Resampling.NEAREST), (x * S, 273 * S)
        )
    p.text(
        60, 721, "Stock VC3D · 312 × 312 samples each · shared window 32–160", 20, SUB
    )
    p.text(956, 721, "Blue −32", 20, "#205290", "Sans-Bold")
    p.text(1380, 721, "Orange +32", 20, "#994515", "Sans-Bold", "rt")
    p.text(60, 789, "Native XY section at Z 10,093", 26, style="Sans-Bold")
    p.text(927, 793, "Before", 21, TEAL, "Sans-Bold")
    p.text(1380, 793, "After · dashed", 21, "#994515", "Sans-Bold", "rt")
    width, height = 1152, 336
    x, y = 144, 842
    p.image.paste(
        tone(xy).resize((width * S, height * S), Image.Resampling.NEAREST),
        (x * S, y * S),
    )
    for line, color, dash in [(first, "#4df9d8", False), (last, "#ffb450", True)]:
        points = ((line + 0.5) * 3 + [x, y]) * S
        if dash:
            for k in range(0, 512, 11):
                p.p.line([tuple(v) for v in points[k : k + 7]], fill=color, width=5)
        else:
            p.p.line([tuple(v) for v in points], fill=color, width=5)
    p.text(
        60,
        1195,
        "VC contributors · CC BY-NC 4.0 · scripted test by OpenAI Codex agents · no expert sheet assessment",
        18,
        SUB,
    )
    return p.bytes()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    g = cli.add_mutually_exclusive_group(required=True)
    g.add_argument("--output", type=Path)
    g.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    body = figure()
    if args.verify:
        require(body == field.blob(DEST), "Plate differs from the reference")
    else:
        with fine.new_path(args.output).open("xb") as dest:
            dest.write(body)
    print(field.h(body))


if __name__ == "__main__":
    main()
