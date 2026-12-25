"""Render a two-scroll comparison and every 46527 logit map, offline."""

import argparse
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cross_figure import palette
from cross_view import INK, MUTED, PAPER, TEAL, TITLE, read, write
from replica_score import ROOT, VIEWS, load

OTHER = ROOT.parent / "cross"
RULE = "#bdc9c3"
PALE = "#dce1da"


class Plate:
    def __init__(self, w, h):
        self.image = Image.new("RGB", (w, h), PAPER)
        self.pen = ImageDraw.Draw(self.image)

    def text(self, x, y, s, size=22, color=INK, bold=False, anchor="la"):
        font = ImageFont.truetype(
            "DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size
        )
        box = self.pen.textbbox((x, y), s, font=font, anchor=anchor)
        if box[0] < 0 or box[2] > self.image.width or box[3] > self.image.height:
            raise ValueError("Text beyond canvas: " + s)
        self.pen.text((x, y), s, font=font, fill=color, anchor=anchor)

    def rule(self, y):
        self.pen.line((48, y, self.image.width - 48, y), fill=RULE, width=2)

    def png(self):
        buf = BytesIO()
        self.image.save(buf, format="PNG")
        return buf.getvalue()


def detector():
    scores = load(ROOT / "scores.npz", read(ROOT / "scores.json"))
    data = load(ROOT / "validation.npz", read(ROOT / "validation.json")["arrays"])
    if not np.array_equal(data["origin_rc"], scores["origin_rc"]):
        raise ValueError("Different detector and CT regions")
    ap = read(ROOT / "metrics.json")["all"]["original"]
    p = Plate(1632, 1256)
    p.text(
        48,
        37,
        "PHerc0814   /   46527      •      PUBLISHED ONLINE VALIDATION",
        21,
        TEAL,
        True,
    )
    p.text(45, 80, "One detector across six views of the sheet", 43, INK, True)
    p.text(
        48,
        150,
        "All 17 tile outputs in their original positions. Average precision uses only the 161,051 annotated pixels.",
        25,
        MUTED,
    )
    for col, m in enumerate(VIEWS):
        x, y = 48 + (col % 3) * 522, 222 + (col // 3) * 467
        color = TEAL if m == "smooth" else INK
        p.text(x, y, TITLE[m], 27, color, True)
        p.text(x + 480, y + 1, f"AP   {ap[m]['ap']:.3f}", 24, color, True, "ra")
        canvas = np.zeros((512, 640, 3), np.uint8)
        canvas[:] = [220, 225, 218]
        occupied = set()
        for i, (r, c) in enumerate(data["origin_rc"]):
            r, c = int(r) - 1536, int(c) - 256
            if (
                (r, c) in occupied
                or r % 128
                or c % 128
                or not np.isfinite(scores[m][i]).all()
            ):
                raise ValueError("Unexpected prediction or tile origin")
            occupied.add((r, c))
            tile = palette(scores[m][i])
            tile[~data["support"][i]] = [179, 174, 159]
            canvas[r : r + 128, c : c + 128] = tile
        if len(occupied) != 17:
            raise ValueError("Required tile missing")
        p.image.paste(
            Image.fromarray(canvas).resize((480, 384), Image.Resampling.LANCZOS),
            (x, y + 48),
        )
    p.rule(1153)
    p.text(48, 1174, "Logit", 20, INK, True)
    p.text(122, 1174, "−1.4", 20, MUTED)
    p.image.paste(
        Image.fromarray(palette(np.tile(np.linspace(-1.4, 1.6, 190), (20, 1)))),
        (181, 1176),
    )
    p.text(382, 1174, "+1.6", 20, MUTED)
    for x, fill, label in [(520, PALE, "No tile"), (706, "#b3ae9f", "No CT support")]:
        p.pen.rectangle((x, 1177, x + 21, 1196), fill=fill)
        p.text(x + 34, 1174, label, 20, MUTED)
    p.text(1005, 1174, "Raw model scores, without annotation overlays", 20, MUTED)
    p.text(
        48,
        1211,
        "Image derivatives from Vesuvius Challenge data   ·   CC BY-NC 4.0",
        18,
        MUTED,
    )
    return p.png()


def comparison():
    p = Plate(1616, 1080)
    p.text(
        48,
        34,
        "SURFACE TRANSFER     /     DECEMBER 2026 RECONSTRUCTIONS",
        21,
        TEAL,
        True,
    )
    p.text(45, 76, "What changes when the coordinates move?", 44, INK, True)
    p.text(
        48,
        146,
        "CT agreement and ink detection use separate regions on each scroll. Each row uses the same December scan.",
        24,
        MUTED,
    )
    p.text(326, 220, "CT correlation", 27, INK, True)
    p.text(1074, 220, "Ink average precision", 27, INK, True)
    p.text(326, 265, "Every survey site, with a dark line at the median", 21, MUTED)
    p.text(1074, 265, "One pooled score per view", 21, MUTED)
    for j, (name, sub, ct_path, metrics) in enumerate(
        [
            (
                "PHerc0139  /  w016",
                "54 sites at 128 × 128 px   ·   178,146 labelled pixels",
                OTHER / "survey-results.json",
                read(OTHER / "results.json")["metrics"],
            ),
            (
                "PHerc0814  /  46527",
                "24 sites at 48 × 48 px   ·   161,051 labelled pixels",
                ROOT / "survey-ct.json",
                read(ROOT / "metrics.json"),
            ),
        ]
    ):
        y = 318 + j * 317
        p.rule(y)
        p.text(48, y + 20, name, 24, TEAL, True)
        p.text(460, y + 21, sub, 22, MUTED)
        case = read(ct_path)
        ap = metrics["all"]["original"]
        for i, m in enumerate(("unchanged", "axial", "affine", "smooth")):
            base = y + 98 + i * 54
            color = TEAL if m == "smooth" else INK
            p.text(48, base - 15, TITLE[m], 24, color, True)
            v = np.array([r["ncc"]["previous"][m] for r in case["sites"]])
            if not np.isfinite(v).all() or v.min() < -0.25 or v.max() > 1:
                raise ValueError("Missing or out-of-frame correlation")
            med = float(np.median(v))

            def x(value):
                return round(326 + 500 * (value + 0.25))

            p.pen.line((x(-0.25), base, x(1), base), fill=RULE, width=2)
            for t in (0, 0.5, 1):
                p.pen.line((x(t), base - 10, x(t), base + 10), fill=RULE, width=2)
            for k, a in enumerate(v):
                cx, cy = x(a), base + ((k * 7) % 5 - 2) * 4
                p.pen.ellipse(
                    (cx - 4, cy - 4, cx + 4, cy + 4),
                    fill="#62a69a" if m == "smooth" else "#8b9ca1",
                )
            p.pen.line((x(med), base - 15, x(med), base + 15), fill=INK, width=5)
            p.text(1030, base - 14, f"{med:.3f}", 22, color, True, "ra")
            score = ap[m]["ap"]
            p.pen.line((1074, base, 1464, base), fill=PALE, width=11)
            p.pen.line(
                (1074, base, 1074 + 390 * score, base),
                fill=TEAL if m == "smooth" else "#607982",
                width=11,
            )
            p.text(1568, base - 14, f"{score:.3f}", 22, color, True, "ra")
    p.rule(950)
    p.text(
        48,
        973,
        "CT scale   −0.25 to 1   ·   Correlation against the earlier CT, all 21 planes.      Ink scale   0 to 1   ·   Same pretrained detector.",
        21,
        MUTED,
    )
    p.text(
        48,
        1014,
        "Both annotation regions were monitored during training. Nearby sites may share local structure.",
        21,
        MUTED,
    )
    return p.png()


def sections():
    from cross_view import CORAL, contrast
    from replica_view import section

    report = read(ROOT / "survey-ct.json")
    a = load(ROOT / "survey.npz", report["arrays"])
    p = Plate(1570, 1116)
    p.text(
        45, 30, "PHerc0814   /   46527       •       24 SURVEY SITES", 20, TEAL, True
    )
    p.text(43, 75, "Follow the same patch into the new CT", 43, INK, True)
    p.text(
        45,
        143,
        "Each pair shows a surface crop and an XY slice through its center. Orange marks the estimated sheet intersection.",
        24,
        MUTED,
    )
    methods = ("previous", "unchanged", "smooth")
    for j, m in enumerate(methods):
        x = 225 + 439 * j
        p.text(
            x,
            205,
            TITLE[m] if j == 0 else "December  /  " + TITLE[m],
            26,
            TEAL if j == 2 else INK,
            True,
        )
        p.text(x, 247, "Surface", 20, MUTED)
        p.text(x + 211, 247, "XY section", 20, MUTED)
    for i, k in enumerate((0, 12, 23)):
        y = 294 + i * 242
        rec = report["sites"][k]
        p.text(46, y + 9, f"Site {k + 1:02d}", 27, INK, True)
        p.text(47, y + 60, "UV origin", 19, MUTED)
        p.text(47, y + 94, ", ".join(map(str, rec["origin_rc"])), 21, INK, True)
        p.text(47, y + 165, "Correlation", 19, MUTED)
        for j, m in enumerate(methods):
            x = 225 + 439 * j
            surface = a[m][k, 9:12].mean(axis=0)
            uv = Image.fromarray(contrast(surface)).resize(
                (199, 199), Image.Resampling.BICUBIC
            )
            p.image.paste(uv, (x, y))
            xy = (
                Image.fromarray(contrast(a[m + "_xy"][k]))
                .convert("RGB")
                .resize((796, 796), Image.Resampling.BICUBIC)
            )
            overlay = ImageDraw.Draw(xy)
            for seg in section(a[m + "_grid"][k], a[m + "_center"][k]):
                overlay.line(
                    [tuple((v + 0.5) * (796 / 49)) for v in seg], fill=CORAL, width=6
                )
            p.image.paste(xy.resize((199, 199), Image.Resampling.LANCZOS), (x + 211, y))
            score = rec["ncc"]["previous"][m]
            p.text(
                x + 211,
                y + 202,
                "Reference" if j == 0 else f"{score:.3f}",
                20,
                TEAL if j == 2 else MUTED,
                True,
            )
    p.rule(1023)
    p.text(
        47,
        1041,
        "Surface intensity averages planes 9–11. Correlation uses all 21 planes. Each XY slice spans 49 × 49 voxels.",
        22,
        MUTED,
    )
    p.text(
        47,
        1079,
        "CT and surface derivatives from Vesuvius Challenge data   ·   CC BY-NC 4.0",
        18,
        MUTED,
    )
    return p.png()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for name, fn in [
        ("comparison", comparison),
        ("detector", detector),
        ("surface", sections),
    ]:
        write(args.output / (name + ".png"), fn(), args.verify)
