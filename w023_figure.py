# SPDX-License-Identifier: MIT
"""Render the signed score map and the distribution of field-level AP changes."""

from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from fragment_figure import EMPTY, MUTED, PAPER, RULE, TEAL, WARM, canvas, colors
from w023_eval import read_maps
from w023_predict import COST, ROOT, TOP, check, sha
from w023_source import historical, new_file, reference

BOLD = "DejaVuSans-Bold"
SERIF = "DejaVuSerif"


def layers(ref, maps):
    """Keep one scale per quantity and one mask across all five panels."""
    x = ref["center"]
    a, b = maps["mirror_byte"], maps["diagonal_byte"]
    delta = b.astype(np.int16) - a
    target = np.where((delta > 0)[..., None], [100, 226, 208], [255, 171, 136])
    base = np.array([29, 40, 53])
    change = np.rint(
        base + (target - base) * np.minimum(1, abs(delta) / 32)[..., None]
    ).astype(np.uint8)
    ct = np.rint(np.clip((x.astype(float) - 25) * 255 / 130, 0, 255)).astype(np.uint8)
    truth = np.where(
        (ref["marks"] > 0)[..., None], [255, 250, 224], [43, 63, 83]
    ).astype(np.uint8)
    lut = colors()
    panels = [np.repeat(ct[..., None], 3, axis=2), lut[a], lut[b], change, truth]
    for p in panels:
        p[~ref["mask"]] = EMPTY
    return panels


def draw():
    ref = reference()
    raw = historical()["byte"]
    fields = sorted(
        (f for f in raw["fields"] if f["ap_change"] is not None),
        key=lambda f: f["ap_change"],
    )
    x = raw["all"]
    a, b = x["mirror"], x["diagonal"]
    mixed = raw["mixed"]
    panels = layers(ref, read_maps())
    im, d, t, bar = canvas((1780, 1512))

    def rule(y):
        d.line([(44, y), (1736, y)], RULE, 2)

    t(
        44,
        44,
        f"PHerc1667    /    w023      •      {len(raw['fields'])} fields      •      {x['n']:,} scored positions",
        25,
        TEAL,
        BOLD,
    )
    t(
        44,
        107,
        "Average precision rose slightly with Diagonal",
        56,
        face=SERIF,
        limit=1670,
    )
    t(
        45,
        169,
        "Mirror put more marked positions in the highest-scoring tenth. Both methods used four views per window.",
        27,
        MUTED,
        limit=1690,
    )
    rule(208)
    t(45, 253, f"AP   {a['ap']:.4f} → {b['ap']:.4f}", 31, PAPER, BOLD)
    t(
        520,
        253,
        f"Top tenth   {a['top_tenth']:.2%} → {b['top_tenth']:.2%}",
        31,
        PAPER,
        BOLD,
    )
    t(1735, 253, f"{COST['mirror']:,} evaluations each", 29, PAPER, BOLD, "rm")
    cols = [44 + i * 342 for i in range(5)]
    for left, key, p in zip(
        cols,
        ["Center CT", "Mirror", "Diagonal", "Diagonal − Mirror", "Published marks"],
        panels,
        strict=True,
    ):
        t(left, 323, key, 26, PAPER, BOLD, limit=320)
        im.paste(
            Image.fromarray(p).resize((324, 252), Image.Resampling.BOX), (left, 353)
        )
    t(44, 643, "CT  25–155", 22, MUTED)
    bar(445, 633)
    t(730, 643, "Score", 22, MUTED)
    t(1070, 643, "−32", 22, WARM, BOLD)
    ramp = np.concatenate(
        [
            np.linspace([255, 171, 136], [29, 40, 53], 104),
            np.linspace([29, 40, 53], [100, 226, 208], 104),
        ]
    )
    im.paste(
        Image.fromarray(np.tile(ramp.astype(np.uint8)[None], (19, 1, 1))), (1127, 633)
    )
    t(1342, 643, "+32", 22, TEAL, BOLD)
    t(1412, 643, "Dark navy is ungraded", 22, MUTED)
    rule(683)
    t(44, 736, "Change in AP by field", 37, face=SERIF)
    t(44, 799, f"{mixed['losses']} losses", 30, WARM, BOLD)
    t(244, 799, f"{mixed['wins']} gains", 30, TEAL, BOLD)
    t(45, 851, f"Median change   {mixed['median']:+.4f}", 25)
    t(45, 900, f"Each bar is one of {len(fields)} mixed fields.", 23, MUTED)
    t(45, 937, f"The other {mixed['undefined']} lack a second class.", 23, MUTED)
    left, width = 618, 1108
    for v in (-0.2, -0.1, 0, 0.1, 0.2):
        y = 840 - round(v * 590)
        d.line(
            [(left, y), (left + width, y)],
            MUTED if not v else RULE,
            width=2 if not v else 1,
        )
        t(left - 14, y, "0" if not v else f"{v:+.1f}", 21, MUTED, anchor="rm")
    for j, field in enumerate(fields):
        diff = field["ap_change"]
        check(abs(diff) <= 0.2, "Change exceeds plotting range")
        pos = left + round((j + 0.5) * width / len(fields))
        edge = 840 - round(diff * 590)
        d.rectangle(
            (pos - 18, min(edge, 840), pos + 18, max(edge, 840)),
            TEAL if diff > 0 else WARM,
        )
    rule(998)
    for left, name, field, color in (
        (44, "Largest loss", fields[0], WARM),
        (929, "Largest gain", fields[-1], TEAL),
    ):
        t(left, 1040, name, 26, color, BOLD)
        t(
            left + 230,
            1040,
            f"AP   {field['mirror']['ap']:.4f} → {field['diagonal']['ap']:.4f}     ({field['ap_change']:+.4f})",
            26,
            limit=573,
        )
        r, c = field["origin"]
        t(
            left,
            1086,
            f"Top left ({r}, {c})     •     {field['n']:,} scored     •     {field['marked']:,} marked",
            22,
            MUTED,
            limit=808,
        )
        i, j = r - TOP[0], c - TOP[1]
        for k, (key, idx) in enumerate((("Mirror", 1), ("Diagonal", 2), ("Marks", 4))):
            xx = left + 274 * k
            t(xx, 1130, key, 22, PAPER, BOLD)
            part = Image.fromarray(panels[idx][i : i + 128, j : j + 128])
            im.paste(part.resize((256, 256), Image.Resampling.NEAREST), (xx, 1156))
    t(
        44,
        1453,
        "Examples selected after grading. Colors encode byte scores. Signed differences clip at ±32. AP is average precision.",
        22,
        MUTED,
        limit=1690,
    )
    t(
        44,
        1488,
        "Vesuvius Challenge  •  CC BY-NC 4.0 data and derivatives  •  OpenAI Codex analysis  •  No new reading claimed",
        19,
        MUTED,
    )
    return im


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    g = cli.add_mutually_exclusive_group(required=True)
    g.add_argument("--verify", action="store_true")
    g.add_argument("--out", type=Path, help="New PNG")
    a = cli.parse_args()
    buf = BytesIO()
    draw().save(buf, format="PNG")
    raw = buf.getvalue()
    if a.verify:
        check(
            (ROOT / "comparison.png").read_bytes() == raw,
            "Different figure. Check the pinned fonts and Pillow.",
        )
    else:
        new_file(a.out)
        with a.out.open("xb") as f:
            f.write(raw)
    print(sha(raw))


if __name__ == "__main__":
    main()
