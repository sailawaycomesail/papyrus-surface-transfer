# SPDX-License-Identifier: MIT
"""Build the portable five-field comparison from resume_study.py --maps output."""

import argparse
import base64
import hashlib
import json
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
BASE = HERE / "results/resume"
ORDER = ("PHerc0814", "PHerc0139", "PHerc0211", "PHerc0009B", "PHerc1447")


def need(ok):
    if not ok:
        raise ValueError("Unrecognized study or differing map values")


def pack(a):
    return base64.b64encode(a.tobytes()).decode("ascii")


def prepare(folder):
    study = json.loads((BASE / "study.json").read_bytes())
    need(tuple(c["sample"] for c in study["cases"]) == ORDER)
    records = []
    for c in study["cases"]:
        name = c["sample"]
        with np.load(folder / (name + ".npz"), allow_pickle=False) as b:
            full, gap, keep, missing, ray, ct = (
                b[n]
                for n in (
                    "full_score",
                    "partial_score",
                    "strict_valid",
                    "missing",
                    "pointwise_valid",
                    "center",
                )
            )
        need(all(a.shape == (161, 161) for a in (full, gap, keep, missing, ray, ct)))
        need(
            full.dtype == gap.dtype == np.dtype("<f4")
            and ct.dtype == np.uint8
            and ray.dtype == missing.dtype == keep.dtype == bool
        )
        for key, a in [("full", full), ("partial", gap)]:
            need(hashlib.sha256(a.tobytes()).hexdigest() == c["scores_sha256"][key])
        need(
            np.array_equal(ray, ~missing) and np.all(~keep | ray) and keep.sum() == 5313
        )
        need(
            np.array_equal(full[keep], gap[keep])
            and c["full_repair_bitwise"]
            and np.isfinite(gap[ray]).all()
        )
        change = np.abs(full - gap)
        peak = np.where(ray, change, -1).argmax()
        m = c["primary_counts"]["pointwise_17"]
        need(list(divmod(int(peak), 161)) == m["max_rc"] and ray.sum() == m["n"])
        byte = lambda a, ray=ray: (a[ray] * np.float32(255)).astype(np.uint8)
        need((byte(gap) != byte(full)).sum() == m["changed_byte"])
        reason = np.where(keep, 0, np.where(missing, 2, 1)).astype("u1")
        records.append(
            {
                "name": name,
                "ct": ct,
                "full": full,
                "gap": gap,
                "state": reason,
                "peak": int(peak),
                "safe": int(np.flatnonzero(keep)[keep.sum() // 2]),
                "hole": int(np.flatnonzero(missing)[missing.sum() // 2]),
                "key": ".".join(map(str, c["block_zyx"])),
                "changed": m["changed_byte"],
                "possible": m["n"],
                "absent": int(missing.sum()),
            }
        )
    return records


def plate(rows):
    width, height = 1050, 1390
    im = Image.new("RGB", (width, height), "#f8f8f2")
    draw = ImageDraw.Draw(im)
    dark = "#173435"
    accent = "#066a62"

    def label(x, y, s, px, fg=dark):
        f = ImageFont.load_default(size=px)
        need(draw.textbbox((x, y), s, font=f, anchor="lt")[2] < width - 10)
        draw.text((x, y), s, font=f, anchor="lt", fill=fg)

    label(
        30,
        24,
        "INK MODEL    /    FIVE SCROLL FIELDS    /    ONE BLOCK WITHHELD PER FIELD",
        21,
        accent,
    )
    label(30, 68, "A complete ray can still get a different score", 43)
    label(
        30,
        131,
        "Small circles mark the largest change on a ray with all 17 CT inputs present.",
        25,
    )
    for i, s in enumerate(["Zero fill", "Full CT", "Change", "Input status"]):
        label(218 + 204 * i, 192, s, 25)
    for j, row in enumerate(rows):
        y = 232 + 205 * j
        state = row["state"]
        diff = np.abs(row["gap"] - row["full"])
        label(30, y + 15, row["name"], 26, accent)
        label(30, y + 65, "Peak change", 21)
        label(30, y + 100, f"{diff.flat[row['peak']]:.3f}", 36)

        def gray(a):
            z = np.nan_to_num(a, nan=0)
            return np.repeat((z[:, :, None] * 255).astype("u1"), 3, axis=2)

        heat = np.array([18, 40, 46]) + np.clip(
            np.nan_to_num(diff, nan=0)[:, :, None] / 0.10, 0, 1
        ) * np.array([231, 153, 27])
        heat[state == 2] = [154, 82, 163]
        colors = np.array([[12, 116, 104], [207, 217, 212], [154, 82, 163]], "u1")
        images = [gray(row["gap"]), gray(row["full"]), heat.astype("u1"), colors[state]]
        for i, a in enumerate(images):
            x = 218 + 204 * i
            im.paste(
                Image.fromarray(a).resize((186, 186), Image.Resampling.NEAREST), (x, y)
            )
            r, c = divmod(row["peak"], 161)
            u = x + int((c + 0.5) * 186 / 161)
            v = y + int((r + 0.5) * 186 / 161)
            for radius, color in [(8, "#162d33"), (6, "#ffffff")]:
                draw.ellipse(
                    (u - radius, v - radius, u + radius, v + radius),
                    outline=color,
                    width=2,
                )
    label(
        29, 1268, "Scores from 0 to 1. Gold marks absolute changes of 0.10 or more.", 24
    )
    for x, color, s in [
        (30, "#0c7468", "Ready"),
        (205, "#cfd9d4", "Wait for context"),
        (530, "#9a52a3", "Missing CT"),
    ]:
        draw.rectangle((x, 1310, x + 21, 1331), fill=color)
        label(x + 32, 1310, s, 22)
    label(
        30,
        1357,
        "Vesuvius Challenge and contributors  /  CC BY-NC 4.0  /  Simulated omissions on real CT",
        18,
        accent,
    )
    out = BytesIO()
    im.save(out, format="PNG")
    return out.getvalue()


def build(folder):
    rows = prepare(folder)
    packed = [
        {k: (pack(v) if isinstance(v, np.ndarray) else v) for k, v in row.items()}
        for row in rows
    ]
    html = (HERE / "resume_view.html.in").read_text()
    need(html.count("@@DATA@@") == 1)
    return {
        "fields.png": plate(rows),
        "inspect.html": html.replace(
            "@@DATA@@", json.dumps(packed, separators=(",", ":"))
        ).encode(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("maps", type=Path)
    p.add_argument(
        "--output",
        type=Path,
        help="Write to a new folder instead of verifying the release",
    )
    a = p.parse_args()
    results = build(a.maps)
    if a.output:
        a.output.mkdir()
    for key, data in results.items():
        if a.output:
            (a.output / key).write_bytes(data)
        else:
            need((BASE / key).read_bytes() == data)
        print(key, len(data), hashlib.sha256(data).hexdigest())
