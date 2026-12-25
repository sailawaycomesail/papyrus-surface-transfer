"""Build the offline CT and detector viewer from the fixed, label-free public arrays."""

from __future__ import annotations

import argparse
import base64
import json
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cross_predict import ROOT, VIEWS, load, sha, validate

PRIMARY = ("previous", "unchanged", "smooth")
TITLE = {
    "pooled": "Pooled source",
    "previous": "Previous CT",
    "unchanged": "Unchanged",
    "axial": "Axial",
    "affine": "Affine",
    "smooth": "Smooth",
}
PAPER = "#f5f2eb"
INK = "#192d31"
MUTED = "#42595c"
TEAL = "#076f62"
CORAL = "#ff985d"
LIME = "#98ffaf"


def read(path):
    return json.loads(path.read_bytes())


def section(q, center):
    """Intersect a local triangular approximation of the grid with a fixed XY plane.

    The plane passes through the UV center. XYZ are in original scan voxels.
    Each cell has the same top-left to bottom-right diagonal. Coordinates are
    emitted relative to the upper-left pixel center of the 81 × 81 CT view.
    """
    if q.ndim != 3 or q.shape[2] != 3 or not np.isfinite(q).all():
        raise ValueError("Expected a finite XYZ grid")
    a, b, c, d = q[:-1, :-1], q[:-1, 1:], q[1:, 1:], q[1:, :-1]
    tri = np.stack([a, b, c, a, c, d], axis=-2).reshape(-1, 3, 3)
    tri = tri[np.all(tri >= 0, axis=(1, 2))] - center
    nxt = np.roll(tri, -1, axis=1)
    crosses = (tri[:, :, 2] < 0) != (nxt[:, :, 2] < 0)
    p = tri[crosses]
    diff = nxt[crosses] - p
    hits = (p[:, :2] - diff[:, :2] * p[:, 2:3] / diff[:, 2:3] + 40).reshape(-1, 2, 2)
    hits = hits[(hits.min(axis=1) <= 80.5).all(-1) & (hits.max(axis=1) >= -0.5).all(-1)]
    return hits.round(4)


def png(a):
    f = BytesIO()
    Image.fromarray(a).save(f, format="PNG", compress_level=6)
    return "data:image/png;base64," + base64.b64encode(f.getvalue()).decode("ascii")


def heat(logits):
    """Uniform display transfer for all uncalibrated score maps."""
    if not np.isfinite(logits).all():
        return None
    return np.rint(255 / (1 + np.exp(-np.clip(logits.astype(float), -80, 80)))).astype(
        "u1"
    )


def survey_data():
    report = read(ROOT / "survey-results.json")
    plan = read(ROOT / "survey.json")["sites"]
    with np.load(ROOT / "survey-views.npz", allow_pickle=False) as z:
        views = dict(z)
    if {key: sha(v) for key, v in views.items()} != report["arrays"]:
        raise ValueError("Survey image archive differs")
    if [r["origin_rc"] for r in plan] != views["origin_rc"].tolist():
        raise ValueError("Survey coordinates differ")
    records = []
    for i, (obs, row) in enumerate(zip(report["sites"], plan, strict=True)):
        if obs["origin_rc"] != row["origin_rc"]:
            raise ValueError("Unmatched report")
        xy = {}
        for m in PRIMARY:
            c = views[m + "_center"][i]
            lines = section(views[m + "_controls"][i], c)
            xy[m] = {
                "image": png(views[m + "_xy"][i]),
                "xyz": c.round(3).tolist(),
                "lines": lines.tolist(),
            }
        records.append(
            {
                "origin": row["origin_rc"],
                "stratum": row["stratum"],
                "ct": obs["ncc"]["previous"],
                "xy": xy,
                "uv": {m: png(views[m + "_surface"][i]) for m in VIEWS},
            }
        )
    return records, views, report


def score_data():
    stacks = load(ROOT / "stacks.npz")
    validate(stacks, read(ROOT / "stacks.json")["arrays"])
    scores = load(ROOT / "scores.npz")
    validate(scores, read(ROOT / "scores.json"), True)
    report = read(ROOT / "results.json")
    records = []
    for i, obs in enumerate(report["sites"]):
        if obs["origin_rc"] != stacks["origin_rc"][i].tolist():
            raise ValueError("Unmatched validation images")
        score = {}
        for m in VIEWS:
            a = heat(scores[m][i])
            score[m] = png(a) if a is not None else None
        records.append(
            {
                "origin": obs["origin_rc"],
                "ct": obs["ncc"]["previous"],
                "scores": score,
                "uv": {
                    m: png(np.rint(stacks[m][i, 9:12].mean(0)).astype("u1"))
                    for m in VIEWS
                },
            }
        )
    return records


def contrast(a):
    return np.clip(np.rint((a.astype(float) - 12) * 255 / 168), 0, 255).astype("u1")


def plate(records, views, report):
    image = Image.new("RGB", (1560, 1120), PAPER)
    draw = ImageDraw.Draw(image)

    def text(x, y, t, size=20, color=INK, bold=False, anchor="la"):
        font = ImageFont.truetype(
            "DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size
        )
        draw.text((x, y), t, font=font, fill=color, anchor=anchor)

    text(
        50,
        33,
        "PHerc0139    /    w016                                  SURFACE TRANSFER     •     9.362 µm CT",
        20,
        TEAL,
        True,
    )
    text(48, 76, "Where does the traced sheet land?", 46, INK, True)
    text(
        50,
        147,
        "Each pair shows a surface crop and the XY section through its center. The orange line follows the mesh.",
        23,
        MUTED,
    )
    count = len(records)
    for j, m in enumerate(PRIMARY):
        x = 238 + j * 431
        text(
            x,
            213,
            TITLE[m]
            if j == 0
            else ("December · unchanged" if j == 1 else "December · smooth"),
            23,
            TEAL if j == 2 else INK,
            True,
        )
        text(x, 250, "Surface", 18, MUTED)
        text(x + 207, 250, "XY section", 18, MUTED)
    for i, k in enumerate([0, count // 2, count - 1]):
        y = 292 + i * 238
        row = records[k]
        text(49, y + 11, f"Site {k + 1:02d}", 27, INK, True)
        text(50, y + 63, "UV origin", 18, MUTED)
        text(50, y + 94, f"{row['origin'][0]}, {row['origin'][1]}", 19, INK, True)
        text(50, y + 156, "Correlation", 18, MUTED)
        for j, m in enumerate(PRIMARY):
            x = 238 + j * 431
            uv = Image.fromarray(contrast(views[m + "_surface"][k])).resize(
                (195, 195), Image.Resampling.BICUBIC
            )
            image.paste(uv, (x, y))
            xy = (
                Image.fromarray(contrast(views[m + "_xy"][k]))
                .resize((780, 780), Image.Resampling.BICUBIC)
                .convert("RGB")
            )
            overlay = ImageDraw.Draw(xy)
            for seg in row["xy"][m]["lines"]:
                pts = [tuple((np.array(v) + 0.5) * (780 / 81)) for v in seg]
                overlay.line(pts, fill=CORAL, width=6)
            image.paste(xy.resize((195, 195), Image.Resampling.LANCZOS), (x + 207, y))
            val = row["ct"][m]
            label = (
                "Reference"
                if j == 0
                else (f"{val:.3f}" if val is not None else "Unavailable")
            )
            text(x + 218, y + 200, label, 18, TEAL if j == 2 else MUTED, True)
    draw.line((50, 1014, 1510, 1014), fill="#b8c6c1", width=2)
    summary = report["summary"]["previous"]
    numbers = [summary[m]["p10_median_p90"][1] for m in ["unchanged", "smooth"]]
    text(
        50,
        1032,
        f"All {count} sites  /  Median 21-plane correlation with previous CT     {numbers[0]:.3f}   →   {numbers[1]:.3f}",
        23,
        TEAL,
        True,
    )
    text(
        50,
        1073,
        "First, middle and last sites in survey order. Each XY view follows its own mapped center.  Vesuvius Challenge data · CC BY-NC 4.0",
        18,
        MUTED,
    )
    out = BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def write(path, data, verify):
    if verify:
        if data != path.read_bytes():
            raise ValueError(f"Changed output {path}")
    else:
        with path.open("xb") as fp:
            fp.write(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--out", type=Path, default=ROOT)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    survey, views, report = survey_data()
    scores = score_data()
    payload = json.dumps(
        {"survey": survey, "validation": scores, "names": TITLE},
        allow_nan=False,
        separators=(",", ":"),
    )
    template = Path(__file__).with_name("cross_view.html.in").read_text()
    if template.count("/*CASES*/{}") != 1 or "</" in payload:
        raise ValueError("Unexpected viewer data")
    write(
        args.out / "inspect.html",
        template.replace("/*CASES*/{}", payload).encode(),
        args.verify,
    )
    write(args.out / "surface.png", plate(survey, views, report), args.verify)
    print(len(survey), "survey sites and", len(scores), "validation patches")


if __name__ == "__main__":
    main()
