# SPDX-License-Identifier: MIT
"""Build or check the offline PHerc0343P crop-edge demonstration."""

import argparse
import base64
import hashlib
import itertools
import json
import re
import zlib
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE / "results/support"
TEMPLATE = HERE / "support_view.html.in"
N = 312
SHAPE = (5, N, N)
Q = 24
LIMIT = 255
NAMES = ("tight", "extended", "shifted", "outside")
META = (
    "segment",
    "center_rc",
    "mode",
    "shift_y",
    "reference_shift_y",
    "status",
    "selection",
)
TITLES = {
    "stress": "Synthetic translation",
    "saved": "Saved center brush",
    "directed": "Directed brush",
}
SOURCE = "4ed3bd652626409526bf634fd360acf3b4e42bcd81cac1cabf0a34bffe273205"
DEPTH = (-51.84, -25.92, 0, 25.92, 51.84)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def clean(row):
    """Allow only the case identifiers used here into the standalone file."""
    require(isinstance(row, dict) and set(META) <= row.keys(), "Incomplete case")
    s, rc, mode, motion, ref, status, selection = (row[k] for k in META)
    require(isinstance(s, str) and re.fullmatch(r"[0-9]{14}", s), "Invalid mesh ID")
    require(
        isinstance(rc, list)
        and len(rc) == 2
        and all(type(i) is int and 0 <= i < 10000 for i in rc),
        "Invalid center",
    )
    require(
        mode in TITLES
        and status in ("extended", "unchanged")
        and selection in ("targeted", "control"),
        "Unknown case",
    )
    require(
        (type(motion) is int and abs(motion) == 3)
        if mode == "stress"
        else motion is None,
        "Invalid motion",
    )
    require(type(ref) is int and 0 < abs(ref) <= 640, "Invalid reference shift")
    return {k: row[k] for k in META}


def validate(stacks):
    require(len(stacks) == 4, "Need all three renders and the support mask")
    for i, a in enumerate(stacks):
        require(
            a.shape == SHAPE and a.dtype == np.dtype(bool if i == 3 else "uint8"),
            "Incorrect dimensions or type",
        )


def peak(error, mask):
    """Maximum absolute original-to-check error on the original outside mask."""
    if not mask.any():
        return None
    return int(np.where(mask, error, -1).argmax())


def summary(stacks):
    validate(stacks)
    a, b, c, m = stacks
    d = np.abs(a.astype("i2") - c)
    e = np.abs(b.astype("i2") - c)

    def metrics(bad, x, y, before, after):
        return {
            "n": int(bad.sum()),
            "changed": int(np.count_nonzero(x[bad])),
            "remaining": int(np.count_nonzero(y[bad])),
            "zeros": int(np.count_nonzero(bad & (before == 0) & (after != 0))),
            "worst": int(x[bad].max(initial=0)),
            "residual": int(y[bad].max(initial=0)),
            "peak": peak(x, bad),
        }

    return {
        **metrics(m, d, e, a, c),
        "maximum": int(e.max()),
        "different": int(np.count_nonzero(e)),
        "planes": [metrics(*row) for row in zip(m, d, e, a, c, strict=True)],
    }


def block(stacks):
    """Row/column differences of the base, two render deltas and a packed mask."""
    validate(stacks)
    a, b, c, m = stacks
    v = np.diff(np.diff(a, axis=2, prepend=np.uint8(0)), axis=1, prepend=np.uint8(0))
    return b"".join(
        d.tobytes() for d in (v, b - a, c - a, np.packbits(m, bitorder="little"))
    )


def unpack(body):
    """Inverse of the browser encoding for independent inspection or replay."""
    n = int(np.prod(SHAPE))
    require(len(body) == 3 * n + n // 8, "Wrong packet length")
    a, b, c = np.frombuffer(body, "u1", 3 * n).reshape(3, *SHAPE)
    a = a.cumsum(axis=1, dtype="u1").cumsum(axis=2, dtype="u1")
    mask = np.unpackbits(np.frombuffer(body, "u1", offset=3 * n), bitorder="little")
    return a, b + a, c + a, mask.reshape(SHAPE).astype(bool)


def load(root=ROOT):
    rows = json.loads((root / "cases.json").read_text(encoding="utf8"))
    require(
        isinstance(rows, list) and 0 < len(rows) <= 64, "Expected 1-64 matched cases"
    )
    rows = [clean(r) for r in rows]
    with np.load(root / "stacks.npz", allow_pickle=False) as data:
        require(
            set(data.files) == set(NAMES) and len(data.files) == 4,
            "Unexpected stack members",
        )
        arrays = [data[k] for k in NAMES]
        require(
            all(x.shape == (len(rows), *SHAPE) for x in arrays),
            "Unpaired stack dimensions",
        )
    return rows, arrays


def prepare(rows, arrays):
    """Retain the input order and open on the directed brush at the featured site."""
    require(len(arrays) == 4 and rows, "Expected matched data")
    cases = []
    for row, *stacks in zip(rows, *arrays, strict=True):
        record = clean(row)
        m = summary(stacks)
        if record["status"] == "unchanged":
            require(
                not m["n"] and np.array_equal(stacks[0], stacks[1]),
                "Inconsistent unchanged case",
            )
        payload = block(stacks)
        rebuilt = unpack(payload)
        require(
            all(np.array_equal(s, b) for s, b in zip(stacks, rebuilt, strict=True)),
            "Lossy packet",
        )
        cases.append(
            {
                **record,
                **m,
                "hash": sha(payload),
                "data": base64.b64encode(zlib.compress(payload, 6)).decode("ascii"),
            }
        )
    featured = {
        p["mode"]: i
        for i, p in enumerate(cases)
        if p["segment"] == "20250902170447" and p["center_rc"] == [108, 69]
    }
    choice = featured.get("directed", 0)
    fingerprint = sha(canonical([[clean(p), p["hash"]] for p in cases]).encode("ascii"))
    return {
        "cases": cases,
        "first": choice,
        "featured": featured,
        "source": fingerprint,
    }


def verify_attempts(rows, arrays, attempts):
    """Cross-check the original footprint, render digests and matched-pair roster."""
    matched = []
    omitted = []
    seen = set()
    for item in attempts:
        key = item["segment"], item["mode"]
        require(key not in seen and key[1] in TITLES, "Duplicate or unknown comparison")
        seen.add(key)
        plan = item["receipt"]["plan"]
        outside = plan["original"]["edited"]
        require(plan["status"] == item["status"], "Plan status mismatch")
        if "hashes" not in item:
            require(
                item["reference_shift_y"] is None and "values" not in item,
                "Unreported comparison",
            )
            # Validate the address against a matched case for this field.
            require(
                any(
                    r["segment"] == key[0] and r["center_rc"] == item["center_rc"]
                    for r in rows
                ),
                "Unexpected unmatched field",
            )
            omitted.append(
                {
                    "segment": key[0],
                    "center_rc": item["center_rc"],
                    "mode": key[1],
                    "blocked": item["status"] == "blocked",
                    "outside": int(outside["outside"]),
                }
            )
            continue
        matched.append(clean(item))
        i = len(matched) - 1
        require(i < len(rows) and rows[i] == matched[-1], "Different comparison order")
        tight, extended, shifted, mask = stacks = [a[i] for a in arrays]
        require(
            item["hashes"]
            == {k: sha(a.tobytes()) for k, a in zip(NAMES, stacks, strict=True)},
            "Array hash mismatch",
        )
        require(
            int(mask.sum()) == outside["outside"]
            and mask.sum(axis=(1, 2)).tolist() == outside["outside_by_depth"],
            "Disagreement on original crop support",
        )
        for source, data in (("tight", tight), ("extended", extended)):
            delta = np.abs(data.astype("i2") - shifted)
            for name, use in (("outside", mask), ("inside", ~mask)):
                report = item["values"][name][source]
                errors = delta[use]
                require(
                    report["samples"] == errors.size
                    and report["different"] == np.count_nonzero(errors)
                    and report["maximum"]
                    == (int(errors.max()) if errors.size else None)
                    and report["absolute_sum"] == int(errors.sum()),
                    "Incorrect mismatch summary",
                )
    require(
        len(matched) == len(rows) == 18
        and len(omitted) == 6
        and len({s for s, _ in seen}) == 8,
        "Incomplete trial ledger",
    )
    return omitted


def release(root=ROOT):
    rows, arrays = load(root)
    attempts = json.loads((root / "measurements.json").read_text(encoding="utf8"))[
        "rows"
    ]
    missing = verify_attempts(rows, arrays, attempts)
    data = prepare(rows, arrays)
    data["omitted"] = missing
    data["source"] = sha(canonical([data["source"], missing]).encode("ascii"))
    return data


def page(model):
    template = TEMPLATE.read_text(encoding="utf8")
    body = canonical(model)
    require(
        template.count("__PACKETS__") == 1 and not any(k in body for k in "<>&"),
        "Unsafe page data",
    )
    return template.replace("__PACKETS__", body).encode("utf8")


def focus(record):
    p = record["peak"]
    return (
        (2, N // 2, N // 2)
        if p is None
        else tuple(map(int, np.unravel_index(p, SHAPE)))
    )


def corner(v):
    return max(0, min(N - Q, v - Q // 2))


def window(v):
    return np.minimum(255, (255 * v.astype("i4") + LIMIT // 2) // LIMIT).astype("u1")


def legend(case):
    if case["mode"] == "stress":
        return f"Synthetic shift of {case['shift_y']:+d} voxels in Y"
    return "VC3D " + TITLES[case["mode"]].lower()


def preview(model):
    """Draw a small fixed-scale readout of the opening case using Pillow's own font."""
    case = model["cases"][model["first"]]
    stacks = unpack(zlib.decompress(base64.b64decode(case["data"], validate=True)))
    layer, r, c = focus(case)
    y, x = corner(r), corner(c)
    arrays = [v[layer] for v in stacks[:3]]
    vals = [int(a[r, c]) for a in arrays]
    p = "#f8f7ef"
    ink = "#102e30"
    muted = "#405f61"
    teal = "#006960"
    orange = "#b63819"
    amber = "#ffc34c"
    rule = "#baccc6"
    board = Image.new("RGB", (1440, 824), p)
    d = ImageDraw.Draw(board)

    def label(x, y, t, size=22, color=ink, bold=False, anchor="lt"):
        f = ImageFont.load_default(size=size)
        args = {"font": f, "anchor": anchor, "stroke_width": int(bold)}
        l, top, right, bottom = d.textbbox((x, y), t, **args)
        require(
            min(l, top) >= 0 and right < board.width and bottom < board.height,
            "Clipped figure text",
        )
        d.text((x, y), t, fill=color, **args)

    def image(px, py, v, side):
        tile = Image.fromarray(window(v)).resize((side, side), Image.Resampling.NEAREST)
        board.paste(tile, (px, py))

    def box(bounds):
        d.rectangle(bounds, outline="#102e30", width=5)
        d.rectangle(bounds, outline=amber, width=3)

    def comma(n):
        return format(n, ",d")

    label(43, 27, "PHerc0343P   /   NATIVE CT", 19, teal, True)
    row, col = case["center_rc"]
    label(
        1395,
        27,
        f"{case['segment']}    /    Control ({row}, {col})    /    {legend(case)}",
        20,
        muted,
        anchor="rt",
    )
    d.line((42, 61, 1398, 61), rule, 2)
    label(42, 84, "CT at the edge of the crop", 46, ink, True)
    label(
        1396,
        97,
        f"Plane {layer}    /    {DEPTH[layer]:+.2f} microns    /    Row {r}, column {c}",
        24,
        muted,
        anchor="rt",
    )
    left, top, whole = 43, 198, 468
    label(left, 157, "Original render", 25, ink, True)
    label(left + whole, 161, "312 by 312", 20, muted, anchor="rt")
    image(left, top, arrays[0], whole)
    box(
        (
            left + round(x * whole / N),
            top + round(y * whole / N),
            left + round((x + Q) * whole / N) - 1,
            top + round((y + Q) * whole / N) - 1,
        )
    )
    x0, w, step = 554, 264, 290
    names = [
        "Original",
        "Extended" if case["status"] == "extended" else "Unchanged",
        "Shifted check",
    ]
    for i, a in enumerate(arrays):
        px = x0 + i * step
        label(px, 157, names[i], 24, ink, True)
        z = a[y : y + Q, x : x + Q]
        image(px, top, z, w)
        k = w // Q
        rx, ry = px + (c - x) * k, top + (r - y) * k
        d.rectangle((rx, ry, rx + k - 1, ry + k - 1), outline=amber, width=2)
        label(px, 482, "Selected byte", 20, muted)
        label(px + w, 476, str(vals[i]), 31, orange if i == 0 else teal, True, "rt")
    # The open circles and both lines show the same row in each native render.
    label(x0, 538, f"Row {r}", 18, muted)
    colors = [orange, teal, ink]
    for i, (px, name) in enumerate(zip((815, 974, 1169), names, strict=True)):
        if i == 2:
            d.ellipse((px, 540, px + 12, 552), outline=ink, width=2)
        else:
            d.line((px, 546, px + 24, 546), fill=colors[i], width=4)
        label(px + 34, 538, name, 18, colors[i])
    series = np.stack([v[r, x : x + Q] for v in arrays])
    ceiling = max(64, 32 * ((int(series.max()) + 31) // 32))
    left2, right2 = x0 + 60, x0 + step * 2 + w - 4
    floor = 654
    for t in [0, ceiling]:
        py = floor - round(t * 76 / ceiling)
        d.line((left2, py, right2, py), fill=rule, width=1)
        label(left2 - 13, py, str(t), 17, muted, False, "rm")

    def point(j, v):
        return (
            left2 + round((right2 - left2) * j / (Q - 1)),
            floor - round(int(v) * 76 / ceiling),
        )

    cursor = point(c - x, 0)[0]
    d.line((cursor, 573, cursor, 658), fill=amber, width=7)
    for i in (1, 0, 2):
        pts = [point(j, t) for j, t in enumerate(series[i])]
        if i == 2:
            for sx, sy in pts:
                d.ellipse(
                    (sx - 4, sy - 4, sx + 4, sy + 4), fill=p, outline=ink, width=2
                )
        elif i == 1:
            d.line(pts, fill=teal, width=6)
        else:
            for a, b in itertools.pairwise(pts):
                d.line(
                    (a, ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)), fill=orange, width=3
                )
    label(left2, 667, f"Column {x}", 17, muted)
    label(right2, 667, str(x + Q - 1), 17, muted, anchor="rt")
    d.rounded_rectangle((42, 704, 1398, 767), 8, fill="#e2eee6")
    label(
        60,
        724,
        f"{comma(case['n'])} outside the original crop across five planes",
        23,
        teal,
        True,
    )
    label(
        1378,
        725,
        f"Different from shifted check at those sites     {comma(case['changed'])} original     /     {comma(case['remaining'])} after",
        20,
        ink,
        False,
        "rt",
    )
    label(
        43,
        788,
        "Vesuvius Challenge and contributors   /   CC BY-NC 4.0   /   Figure by OpenAI Codex",
        17,
        muted,
    )
    label(
        1398,
        788,
        "24 by 24 details   /   Display 0-255   /   Largest outside error in this selected case",
        17,
        muted,
        False,
        "rt",
    )
    out = BytesIO()
    board.save(out, format="PNG", compress_level=7)
    return out.getvalue()


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    g = cli.add_mutually_exclusive_group(required=True)
    g.add_argument("--verify", action="store_true", help="Check both distributed files")
    g.add_argument(
        "--output", type=Path, metavar="NEW.html", help="Write a new standalone viewer"
    )
    g.add_argument(
        "--preview",
        type=Path,
        metavar="NEW.png",
        help="Write the opening comparison as a PNG",
    )
    opts = cli.parse_args()
    try:
        data = release()
        require(
            data["source"] == SOURCE, "Unexpected case identifiers or numerical bytes"
        )
        for path, render, default in (
            (opts.output, page, "view.html"),
            (opts.preview, preview, "preview.png"),
        ):
            if not opts.verify and path is None:
                continue
            result = render(data)
            if opts.verify:
                require((ROOT / default).read_bytes() == result, f"Different {default}")
            else:
                with path.open("xb") as f:
                    f.write(result)
            print(
                "Verified" if opts.verify else "Wrote",
                default if opts.verify else path.name,
                len(result),
                "bytes",
                sha(result),
            )
    except (ValueError, OSError, KeyError, TypeError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
