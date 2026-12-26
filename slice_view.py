# SPDX-License-Identifier: MIT
"""Build or check two independent offline viewers and a matched example plate."""

from __future__ import annotations

import argparse
import base64
import json
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import slice_render as renderer
from local_source import checked, digest
from slice_render import ROOT, need

HERE = Path(__file__).resolve().parent
PAGES = {
    "compare": (
        "@@VIEWS@@",
        "50e581679ad56a4c6d958bb6e7e1bea4000b8e3e659833da8aa5dcc9bda1bee4",
    ),
    "surfaces": (
        "@@DATA@@",
        "684c4c2f0d7b5e0b63165ad36a6b4e8694c13fd518c32866fbb8c89333e2b76e",
    ),
}
PREVIEW = "72437f4cdb7769429f9eec47128d5a988da33b98022d5ca70f632f3f185e14dc"
FONTS = {
    "DejaVuSans": "b4c632e3cdf9acc7f28758fb5a323c8524d7fc6660d46904d9b6cbe2809c419c",
    "DejaVuSans-Bold": "e1d733afbbfce842a1b43dced0c9885a76a4e67290dc7e690c4e9b76ebfc7d23",
    "DejaVuSerif": "a52c2a69dfc93d0b511b98c1019a57eb3d6a62d328bdf1387f00851b02e3a315",
}


def template(name):
    marker, _ = PAGES[name]
    text = (HERE / f"slice_{name}.html.in").read_text(encoding="utf-8")
    need(text.count(marker) == 1, "Expected one embedded data slot")
    return text.split(marker)


def payload(name, rows):
    raw = json.dumps(rows, sort_keys=True, allow_nan=False, separators=(",", ":"))
    need("<" not in raw and ">" not in raw, "Unsafe embedded markup")
    need(digest(raw.encode()) == PAGES[name][1], f"Changed {name} payload")
    return raw


def html(name, rows):
    before, after = template(name)
    return (before + payload(name, rows) + after).encode()


def embedded(name, page):
    """Check the whole document, including its template, before parsing JSON."""
    before, after = template(name)
    raw = page[len(before.encode()) : -len(after.encode())]
    need(
        page == before.encode() + raw + after.encode()
        and digest(raw) == PAGES[name][1],
        f"Unexpected {name} HTML or data",
    )
    return json.loads(raw)


def receipt(held, examples):
    summary = {
        "held_out": {s: d["all"] for s, d in held.items()},
        "surface_order": renderer.PLACEMENTS,
        "surface_fields": {
            k: {
                key: x
                for key, x in v.items()
                if key not in ("lines", "flat", "cuts", "controls")
            }
            for k, v in examples.items()
        },
        "payload_sha256": {name: data[1] for name, data in PAGES.items()},
    }
    return (
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()


def font(kind, size):
    name = "DejaVu" + kind
    path = Path(ImageFont.truetype(name + ".ttf", size).path)
    return ImageFont.truetype(
        BytesIO(checked(path, FONTS[name])), size, layout_engine=ImageFont.Layout.BASIC
    )


def preview(held, examples):
    """First fragment test site and largest fragment profile shortfall vs Z."""
    sample = "PHerc0343P"
    site = held[sample]["rows"][0]
    name = min(
        (k for k in examples if k.startswith(sample + "/")),
        key=lambda k: examples[k]["corr"][4] - examples[k]["corr"][2],
    )
    view = examples[name]
    tiles = np.frombuffer(base64.b64decode(site["bb"]), np.uint8).reshape(4, 3, 33, 33)[
        :, 0
    ]
    lo, hi = site["width"]
    # Match JavaScript Math.round on the nonnegative, unclipped part.
    xy = (
        np.floor((tiles.astype(float) - lo) * 255 / (hi - lo) + 0.5)
        .clip(0, 255)
        .astype(np.uint8)
    )
    paper, ink, muted, accent, rust = (
        "#f7f6f0",
        "#183934",
        "#445b55",
        "#106454",
        "#8e421f",
    )
    page = Image.new("RGB", (1440, 1088), paper)
    d = ImageDraw.Draw(page)
    title = font("Serif", 46)
    header, small, label = (
        font("Sans-Bold", 26),
        font("Sans", 21),
        font("Sans-Bold", 22),
    )
    d.text((41, 23), "PHerc0343P   /   December CT registration", fill=ink, font=title)
    d.text(
        (43, 89),
        "Affine leads Z shift on the pooled held-out cubes. Z shift leads affine on all eight fitting-region surfaces.",
        fill=muted,
        font=small,
    )
    for idx, offset in enumerate((137, 590)):
        if idx == 0:
            subtitle = "Held-out site 01   /   Central XY section"
            aside = "33 × 33 voxels  ·  r over 17³"
            labels = ["Reference", "Same XYZ", "Z shift", "Affine"]
            scores = [None] + site["corr"]
            images = [Image.fromarray(p) for p in xy]
        else:
            subtitle = "Fitting region   /   Surface " + name.split("/")[1]
            aside = "161 × 161 samples  ·  r over surface"
            order = [0, 2, 3, 4]
            labels = ["Reference", "Z shift", "Affine", "Profile"]
            scores = [None] + [view["corr"][k] for k in order[1:]]
            images = [
                Image.open(BytesIO(base64.b64decode(view["flat"][k]))) for k in order
            ]
        d.line((43, offset, 1397, offset), fill="#abc1b7", width=2)
        d.text(
            (42, offset + 14), subtitle, fill=accent if idx == 0 else rust, font=header
        )
        d.text((1397, offset + 17), aside, fill=muted, font=small, anchor="ra")
        for col, (text, img, score) in enumerate(
            zip(labels, images, scores, strict=True)
        ):
            x, y = 43 + 344 * col, offset + 63
            page.paste(img.resize((322, 322), Image.Resampling.NEAREST), (x, y))
            if idx == 0:
                pad = round(322 * 8 / 33)
                d.rectangle(
                    (x + pad, y + pad, x + 321 - pad, y + 321 - pad),
                    outline="#ffcf6d",
                    width=2,
                )
            d.text((x, y + 331), text, fill=ink, font=label)
            if score is not None:
                d.text(
                    (x + 322, y + 331),
                    f"r  {score:.4f}",
                    font=small,
                    fill=ink,
                    anchor="ra",
                )
    d.text(
        (43, 1022),
        "The lower row shows the largest profile loss to Z shift. These examples use different locations and sampling.",
        font=small,
        fill=muted,
    )
    d.text(
        (43, 1054),
        "CT and geometry from Vesuvius Challenge contributors  ·  CC BY-NC 4.0  ·  OpenAI Codex analysis",
        font=font("Sans", 18),
        fill=muted,
    )
    buf = BytesIO()
    page.save(buf, format="PNG")
    return buf.getvalue()


def run(destination, cache=None, *, fetch=False, verify=False):
    """No cache means local integrity check, without acquiring or decoding CT."""
    destination = Path(destination)
    renderer.plan()
    checked(ROOT / "surface_bytes.json", renderer.SURFACE_PIN)
    if cache is None:
        need(verify and not fetch, "Supply --cache to rebuild or fetch CT")
        held, surfaces = [
            embedded(name, (destination / (name + ".html")).read_bytes())
            for name in PAGES
        ]
        plate = checked(destination / "preview.png", PREVIEW)
    else:
        held = renderer.held_out(Path(cache) / "cache-test", fetch=fetch)
        surfaces = renderer.surfaces(Path(cache) / "cache-large", fetch=fetch)
        plate = preview(held, surfaces)
    outputs = {
        "compare.html": html("compare", held),
        "surfaces.html": html("surfaces", surfaces),
        "measurements.json": receipt(held, surfaces),
        "preview.png": plate,
    }
    if not verify:
        destination.mkdir(exist_ok=True, parents=True)
    for name, raw in outputs.items():
        path = destination / name
        if verify:
            need(path.read_bytes() == raw, f"Mismatch in {name}")
        else:
            need(not path.is_symlink(), f"Will not write through a symlink at {name}")
            path.write_bytes(raw)
    return {name: digest(data) for name, data in outputs.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache", type=Path, help="Root containing cache-test and cache-large"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT, help="Directory to build or compare"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Check release files. With --cache also repeat the CT sampling.",
    )
    parser.add_argument(
        "--fetch", action="store_true", help="Allow pinned S3 reads into --cache"
    )
    args = parser.parse_args()
    if args.cache is None and (args.fetch or not args.verify):
        parser.error("Use --verify alone for offline checks, or supply --cache DIR")
    result = run(args.output, args.cache, fetch=args.fetch, verify=args.verify)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
