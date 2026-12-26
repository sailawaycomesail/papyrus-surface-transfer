# SPDX-License-Identifier: MIT
"""Plot the two primary median errors and every measured interior pair, without CT reads."""

from __future__ import annotations

import argparse
import base64
import json
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent / "results" / "shift"
PINS = {
    "sites": "1d38c74c5cbd65e5620b0892061f88b2c042294cf05217ab55f266474ab6c194",
    "summary": "debcd5b748057ff1369f134a3d1ecbf6c8e300b08c8940d62c23473f4e0537ab",
    "evidence": "bcab6018b9f9606bd93bd47217a2379159a1bae24997e6a8335254435f29640f",
}
FONTS = {
    "DejaVuSans": "b4c632e3cdf9acc7f28758fb5a323c8524d7fc6660d46904d9b6cbe2809c419c",
    "DejaVuSans-Bold": "e1d733afbbfce842a1b43dced0c9885a76a4e67290dc7e690c4e9b76ebfc7d23",
    "DejaVuSerif": "a52c2a69dfc93d0b511b98c1019a57eb3d6a62d328bdf1387f00851b02e3a315",
}
APPROVED = "7db88fcccdaa6a19cce0137c2a97a064ded1c1d3c2a0c28e8586a10cc3875d58"
SCANS = ("PHerc0343", "PHerc0343P")
PAPER, INK, MUTED = "#f7f6f0", "#183934", "#465e58"
GREEN, RUST, RULE = "#0d6a5c", "#a54921", "#b4c4bb"
SCALE = 2
WIDTH, HEIGHT = 1440, 1310


def need(ok, why):
    if not ok:
        raise ValueError(why)


def checked(path, expected):
    b = path.read_bytes()
    need(sha256(b).hexdigest() == expected, "Unexpected bytes for " + path.name)
    return b


@lru_cache
def face(name, size):
    family = "DejaVu" + name
    path = Path(ImageFont.truetype(family + ".ttf", size).path)
    return ImageFont.truetype(
        BytesIO(checked(path, FONTS[family])),
        size * SCALE,
        layout_engine=ImageFont.Layout.BASIC,
    )


def gain(row):
    return row["error"]["affine"] - row["error"]["profile"]


def pairs(sites, summary, sample, group):
    """Use common support and check the displayed medians against the saved study."""
    rows = [r for r in sites[sample] if r["row"]["group"] == group]
    kept = [r for r in rows if r["error"]]
    expected = summary[sample]["group"][group]["error"]
    missing = [r["index"] for r in rows if not r["error"]]
    need(
        len(rows) == (64 if group == "interior" else 48)
        and len(kept) == expected["measured"]
        and missing == expected["missing"],
        "Changed support",
    )
    medians = [
        float(np.median([r["error"][k] for r in kept])) for k in ("affine", "profile")
    ]
    need(
        medians == [expected["median"][k] for k in ("affine", "profile")],
        "Unexpected medians",
    )
    wins = sum(gain(r) > 0 for r in kept)
    need(wins == expected["profile_against"]["affine"]["wins"], "Changed win count")
    return kept, medians, wins


def swarm(rows):
    """Preserve exact horizontal differences. Vertical position only avoids collisions."""
    result = []
    for r in sorted(rows, key=gain):
        value = gain(r)
        need(
            -0.5 <= value <= 1 and value != 0, "A point falls outside the figure design"
        )
        x = 485 + (value + 0.5) * 595
        for offset in range(11):
            dy = (-1 if offset % 2 else 1) * ((offset + 1) // 2) * 14
            if all((x - a) ** 2 + (dy - b) ** 2 >= 14**2 for a, b, _ in result):
                result.append((x, dy, r))
                break
        else:
            raise ValueError("Point collision")
    need(len(result) == len(rows), "Dropped a pair")
    return result


def squares(evidence, sample, index):
    """One shared 1st–99th percentile display range is applied later to all six tiles."""
    source = evidence[sample][index]["panels"]
    return [
        np.frombuffer(base64.b64decode(source[k], validate=True), np.uint8).reshape(
            17, 17
        )
        for k in ("source", "affine", "profile")
    ]


def render(directory=ROOT):
    sites, summary, evidence = [
        json.loads(checked(directory / f"{name}.json", PINS[name]))
        for name in ("sites", "summary", "evidence")
    ]
    data = [pairs(sites, summary, s, "interior") for s in SCANS]
    need(
        [len(d[0]) for d in data] == [64, 63]
        and sites[SCANS[1]][24]["issues"]["error"] == "boundary",
        "Changed primary cases",
    )
    all_pairs = [
        (s, row) for s, (rows, _, _) in zip(SCANS, data, strict=True) for row in rows
    ]
    ordered = sorted(all_pairs, key=lambda p: gain(p[1]))
    examples = [ordered[-1], ordered[0]]
    need(
        [(s, r["index"]) for s, r in examples] == [(SCANS[0], 8), (SCANS[1], 0)],
        "Changed example order",
    )
    raw = np.array([squares(evidence, s, r["index"]) for s, r in examples])
    lo, hi = np.percentile(raw, [1, 99]).round().astype(int)
    pixels = (
        np.rint((raw.astype(float) - lo) * 255 / (hi - lo)).clip(0, 255).astype("u1")
    )
    sheet = Image.new("RGB", (WIDTH * SCALE, HEIGHT * SCALE), PAPER)
    d = ImageDraw.Draw(sheet)

    def label(x, y, txt, size=24, color=INK, style="Sans", align="l", limit=None):
        font = face(style, size)
        anchor = align + "m"
        box = d.textbbox((x * SCALE, y * SCALE), txt, font=font, anchor=anchor)
        need(
            box[0] >= 0
            and box[2] <= WIDTH * SCALE
            and box[1] >= 0
            and box[3] <= HEIGHT * SCALE
            and (limit is None or box[2] - box[0] <= limit * SCALE),
            "Text outside bounds: " + txt,
        )
        d.text((x * SCALE, y * SCALE), txt, fill=color, font=font, anchor=anchor)

    def rect(x, y, w, h, color):
        d.rectangle(
            (x * SCALE, y * SCALE, (x + w) * SCALE, (y + h) * SCALE), fill=color
        )

    def circle(x, y, r, color):
        d.ellipse(
            ((x - r) * SCALE, (y - r) * SCALE, (x + r) * SCALE, (y + r) * SCALE),
            fill=color,
        )

    label(45, 46, "Profile reduced median error on both scans", 54, INK, "Serif")
    label(
        46,
        107,
        "224 sites   /   3D distance to an automatic CT match, in voxels. Lower is better.",
        28,
        MUTED,
    )
    rect(46, 144, 1348, 2, RULE)
    label(46, 184, "INTERIOR   /   PRIMARY", 23, GREEN, "Sans-Bold")
    label(485, 184, "← Affine better", 24, RUST, "Sans-Bold")
    label(1378, 184, "Profile better →", 24, GREEN, "Sans-Bold", "r")
    for a in (215, 395):
        rect(485, a, 297.5, 166, "#f4e9e1")
        rect(782.5, a, 595, 166, "#e5eee8")
        for j in range(7):
            rect(
                485 + 148.75 * j,
                a,
                2 if j == 2 else 1,
                166,
                "#6b7f78" if j == 2 else "#bbcfc5" if j > 2 else "#dfcabc",
            )
    for j in range(7):
        value = j / 4 - 0.5
        label(
            485 + 148.75 * j,
            585,
            "0" if value == 0 else f"{value:+.2f}".replace("-", "−"),
            22,
            MUTED,
            "Sans",
            "m",
        )
    label(
        931,
        625,
        "Paired error reduction   ·   affine − profile (voxels)",
        25,
        INK,
        "Sans-Bold",
        "m",
    )
    for i, (sample, (rows, med, wins)) in enumerate(zip(SCANS, data, strict=True)):
        y = 298 + 180 * i
        label(
            46,
            y - 59,
            sample + "   /   " + ("Scroll" if i == 0 else "Fragment"),
            27,
            INK,
            "Sans-Bold",
            limit=428,
        )
        label(46, y - 12, f"{med[0]:.3f} → {med[1]:.3f}", 43, GREEN, "Sans-Bold")
        label(46, y + 30, "Median, affine → profile", 23, MUTED)
        label(
            46,
            y + 65,
            f"{wins}/{len(rows)} improved" + ("  ·  1 missing" if i else ""),
            24,
            INK,
            "Sans-Bold",
        )
        for x, dy, row in swarm(rows):
            color = GREEN if gain(row) > 0 else RUST
            circle(x, y + dy, 6.0, color)
            if (sample, row) in examples:
                circle(x, y + dy, 14, INK)
                circle(x, y + dy, 11, PAPER)
                circle(x, y + dy, 6.0, color)
                label(x, y + dy - 34, "AB"[i], 24, color, "Sans-Bold", "m")
    rect(46, 659, 1348, 2, RULE)
    label(46, 697, "Edge medians", 25, INK, "Sans-Bold")
    for i, s in enumerate(SCANS):
        rows, med, _ = pairs(sites, summary, s, "edge")
        label(
            275 + 560 * i,
            697,
            ("Scroll" if i == 0 else "Fragment")
            + f"  {med[0]:.3f} → {med[1]:.3f}   ({len(rows)}/48)",
            25,
            MUTED,
            "Sans-Bold",
        )
    rect(46, 731, 1348, 2, RULE)
    for i, (s, r) in enumerate(examples):
        x = 46 + 692 * i
        err = r["error"]
        label(
            x,
            774,
            ("A   Largest gain" if i == 0 else "B   Largest loss"),
            30,
            GREEN if i == 0 else RUST,
            "Sans-Bold",
        )
        label(x + 642, 774, s + " · site " + str(r["index"]), 23, INK, "Sans", "r")
        label(
            x,
            820,
            f"Error   {err['affine']:.3f} → {err['profile']:.3f} voxels",
            26,
            INK,
            "Sans-Bold",
        )
        for j, k in enumerate(("Historical", "Affine", "Profile")):
            label(x + 219 * j + 102, 1085, k, 25, INK, "Sans-Bold", "m")
    rect(46, 1120, 1348, 2, RULE)
    label(
        46,
        1154,
        "127 matched interior pairs, stacked for clarity. One fragment match hit the search boundary.",
        24,
        MUTED,
    )
    label(
        46,
        1196,
        f"A and B are the interior extremes. All 17 × 17 CT tiles use the same byte range ({lo}–{hi}).",
        24,
        MUTED,
    )
    label(
        46,
        1237,
        "The tiles follow surface controls. Error uses nearby block centers. Neither measures ink.",
        24,
        MUTED,
    )
    label(
        46,
        1280,
        "Vesuvius Challenge and contributors  ·  CC BY-NC 4.0  ·  OpenAI Codex analysis",
        20,
        MUTED,
    )
    page = sheet.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    for i, j in np.ndindex(2, 3):
        x, y = 46 + 692 * i + 219 * j, 852
        page.paste(
            Image.fromarray(pixels[i, j]).resize((204, 204), Image.Resampling.NEAREST),
            (x, y),
        )
        need(
            np.array_equal(
                np.asarray(page.crop((x, y, x + 204, y + 204)))[:, :, 0],
                np.repeat(np.repeat(pixels[i, j], 12, axis=0), 12, axis=1),
            ),
            "Tile placement mismatch",
        )
    f = BytesIO()
    page.save(f, format="PNG")
    return f.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "preview.png")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    raw = render(args.data)
    digest = sha256(raw).hexdigest()
    need(
        digest == APPROVED,
        "Different rendered bytes. Check the project dependencies and DejaVu fonts.",
    )
    if args.verify:
        need(
            checked(args.output, APPROVED) == raw,
            "Reconstructed plate differs from release",
        )
    else:
        need(not args.output.is_symlink(), "Refusing a symbolic link")
        args.output.write_bytes(raw)
    print(digest)


if __name__ == "__main__":
    main()
