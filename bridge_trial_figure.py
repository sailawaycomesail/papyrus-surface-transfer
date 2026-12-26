"""Rebuild the 32-field PHerc0009B direction figure from the offline pair archive."""

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw

import bridge_pairs as pairs
from bridge_depth import require
from bridge_figure import AMBER, BG, MINT, MUTED, PANEL, PAPER, RULE, font, gray

WIDTH, HEIGHT = 1780, 2820
TOP, STEP = 625, 491
COLS = (514, 930, 1346)
BLUE = "#91ceff"
TEXT = {
    "F": "Forward",
    "R": "Reverse",
    "W": "Weak match",
    "?": "Ambiguous",
    "0": "Zero fill",
}
COLORS = {"F": MINT, "R": BLUE, "W": AMBER, "?": AMBER, "0": MUTED}
FILLS = {"F": "#153933", "R": "#1a354c", "W": "#4b3422", "?": "#4b3422", "0": "#273039"}


def examples(codes):
    """First accepted of each order plus every abstention with a nonempty reference."""
    return [codes.index("F"), codes.index("R")] + [
        i for i, c in enumerate(codes) if c in ("W", "?")
    ]


def decisions(data, protocol, trial, references):
    """Keep protocol order and distinguish absent reference chunks from low scores."""
    recipe = protocol["recipe"]
    require(
        protocol["sample"] == "PHerc0009B"
        and recipe["forward"] == list(range(1, 82, 4))
        and recipe["reverse"] == list(range(80, -1, -4)),
        "Wrong direction protocol",
    )
    codes = []
    for i, (plan, record) in enumerate(
        zip(protocol["fields"], trial["fields"], strict=True)
    ):
        item = record["results"]["paired"]
        ((key, pin),) = record["source"]["layer"].items()
        r, c = plan["origin"]
        require(
            key.endswith(f"/2/0/{r // 128}/{c // 128}")
            and references[key] == pin
            and (pin is None) == (not data["reference"][i].any()),
            "Sparse reference ledger differs",
        )
        if pin is None:
            require(
                item["direction"] is None and item["reason"] == "no contrast",
                "Sparse tile accepted",
            )
            codes.append("0")
        elif item["direction"] is None:
            codes.append(
                {"weak depth match": "W", "ambiguous direction": "?"}[item["reason"]]
            )
        else:
            require(record["outcome"] == "correct", "Unexpected direction error")
            codes.append({"forward": "F", "reverse": "R"}[item["direction"]])
    require(
        len(references) == 32
        and Counter(codes) == Counter({"F": 12, "R": 12, "0": 6, "?": 1, "W": 1}),
        "Unexpected trial breakdown",
    )
    return codes


def fmt(value):
    return "—" if value is None else f"{value:.3f}".replace("-", "−")


class Trial:
    def __init__(self):
        self.image = Image.new("RGB", (WIDTH, HEIGHT), BG)
        self.pen = ImageDraw.Draw(self.image)

    def label(
        self,
        x,
        y,
        text,
        size,
        color=PAPER,
        bold=False,
        limit=None,
        anchor="lt",
        serif=False,
    ):
        face = font(
            "DejaVuSerif" if serif else ("DejaVuSans-Bold" if bold else "DejaVuSans"),
            size,
        )
        l, t, r, b = self.pen.textbbox((x, y), text, font=face, anchor=anchor)
        require(
            l >= 0
            and t >= 0
            and r < WIDTH
            and b < HEIGHT
            and (limit is None or r - l <= limit),
            "Text overflow: " + text,
        )
        self.pen.text((x, y), text, fill=color, font=face, anchor=anchor)

    def rule(self, y):
        self.pen.line((50, y, WIDTH - 50, y), fill=RULE, width=2)

    def header(self, codes, counts):
        self.label(51, 38, "PHerc0009B    /    DEPTH ORDER", 26, MINT, True)
        self.label(
            WIDTH - 50, 38, "VILLA CPU    ·    32 FIELDS", 25, MUTED, True, anchor="rt"
        )
        self.label(47, 90, "Which depth order matches the reference?", 60, serif=True)
        self.label(
            52,
            185,
            f"{counts['correct']} correct     ·     {counts['wrong']} wrong     ·     {counts['abstain']} abstentions",
            36,
            PAPER,
            True,
        )
        self.label(
            WIDTH - 50,
            192,
            f"Always forward   {counts['always_forward']} of 32 correct",
            27,
            MUTED,
            anchor="rt",
        )
        for i, code in enumerate(codes):
            x = 50 + 105 * (i % 16)
            y = 251 + 72 * (i // 16)
            self.pen.rounded_rectangle(
                (x, y, x + 96, y + 61), radius=7, fill=FILLS[code]
            )
            self.label(x + 11, y + 21, f"{i + 1:02d}", 23, PAPER)
            self.label(x + 71, y + 16, code, 30, COLORS[code], True, anchor="mt")
        for x, key, t in [
            (52, "F", "12 forward"),
            (354, "R", "12 reverse"),
            (664, "0", "6 zero-filled references"),
            (1136, "W", "1 weak match"),
            (1464, "?", "1 ambiguous"),
        ]:
            self.label(x, 414, key, 27, COLORS[key], True)
            self.label(x + 43, 415, t, 25, MUTED)
        self.rule(465)
        self.label(
            51,
            491,
            "First accepted field in each direction and both abstentions with nonzero references. Outlines mark the chosen stack.",
            26,
            MUTED,
        )
        for x, title, sub, color in zip(
            (51, *COLS),
            ("Field and decision", "Fine reference", "Forward", "Reverse"),
            (
                "Protocol order",
                "Plane 4   ·   row 64 below",
                "Files 1, 5, …, 81",
                "Files 80, 76, …, 0",
            ),
            (PAPER, PAPER, MINT, BLUE),
            strict=True,
        ):
            self.label(x, 550, title, 31, color, True)
            self.label(x, 591, sub, 24, MUTED)

    def field(self, top, index, code, record, data):
        report = record["results"]["paired"]
        color = COLORS[code]
        self.label(51, top + 15, f"{index + 1:02d}", 52, PAPER, True)
        self.label(156, top + 27, TEXT[code], 34, color, True, limit=335)
        r, c = record["source"]["origin"]
        self.label(52, top + 88, f"Row {r}   ·   Col {c}", 26, MUTED)
        self.label(52, top + 161, "Depth profile score", 26, MUTED)
        f, b = (report["scores"][k]["profile"] for k in ("forward", "reverse"))
        self.label(52, top + 208, "F  " + fmt(f), 29, MINT, True, limit=210)
        self.label(275, top + 208, "R  " + fmt(b), 29, BLUE, True, limit=210)
        if code == "W":
            note = f"Best {max(f, b):.3f} < 0.50"
        elif code == "?":
            note = f"Gap {abs(f - b):.3f} < 0.20"
        else:
            note = "Matches planned order"
        self.label(52, top + 260, note, 25, color)
        self.label(52, top + 344, "Stack r    before → after", 26, MUTED)
        self.label(
            52,
            top + 393,
            f"{fmt(report['before'])}  →  {fmt(report['after'])}",
            37,
            PAPER,
            True,
            limit=438,
        )
        for x, k in zip(COLS, ("reference", "forward", "reverse"), strict=True):
            a = data[k][index]
            self.image.paste(gray(a[4]), (x, top))
            self.image.paste(gray(a[:, 64, :]), (x, top + 398))
            for y in (top + 193, top + 398 + 13):
                self.pen.polygon(
                    [(x - 13, y - 6), (x - 13, y + 6), (x - 4, y)], fill=MUTED
                )
            if report["direction"] == k:
                self.pen.rectangle(
                    (x - 5, top - 5, x + PANEL + 4, top + 464), outline=color, width=4
                )
        self.rule(top + 475)

    def footer(self):
        self.label(
            51,
            2610,
            "No direction chosen for any of the 96 control pairs",
            32,
            PAPER,
            True,
        )
        self.label(
            51,
            2662,
            "Each field was tested against the next reference, a 16-pixel offset and a depth-symmetrized reference.",
            27,
            MUTED,
        )
        self.label(
            51,
            2709,
            "Stack r is Pearson correlation across 21 planes, from forward order to the selection. A dash means no selection.",
            26,
            MUTED,
        )
        self.label(
            51,
            2770,
            "Vesuvius Challenge   ·   CC BY-NC 4.0   ·   CT window 15–200",
            22,
            MUTED,
        )
        self.label(
            WIDTH - 50,
            2770,
            "Reference agreement only   ·   No ink labels",
            22,
            MUTED,
            anchor="rt",
        )


def build():
    data = pairs.arrays(pairs.ROOT / "pairs.npz")
    _, counts = pairs.replay(data)
    trial = pairs.read("trial.json")
    codes = decisions(
        data, pairs.read("protocol.json"), trial, pairs.read("references.json")
    )
    require(
        counts
        == {
            "correct": 24,
            "wrong": 0,
            "abstain": 8,
            "always_forward": 16,
            "other": 0,
            "shifted": 0,
            "symmetric": 0,
        },
        "Trial summary changed",
    )
    page = Trial()
    page.header(codes, counts)
    for row, index in enumerate(examples(codes)):
        page.field(TOP + STEP * row, index, codes[index], trial["fields"][index], data)
    page.footer()
    b = BytesIO()
    page.image.save(b, format="PNG")
    return b.getvalue()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--output", type=Path, help="new PNG file")
    args = p.parse_args()
    raw = build()
    if args.verify:
        require(raw == (pairs.ROOT / "trial.png").read_bytes(), "Changed trial figure")
    else:
        with args.output.open("xb") as f:
            f.write(raw)
    print("trial.png", sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
