"""Offline four-scroll replay. Only model scores appear in the illustration."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from cross_view import INK, MUTED, TEAL
from eight_data import ROOT, digest, pin, read, require
from eight_eval import arrays as eight_arrays
from nine_eval import arrays as nine_arrays
from nine_regions import load_overlap
from replica_figure import Plate

RESULTS = ROOT.parent
SQUARE = ((0, 0), (0, 128), (128, 0), (128, 128))


def choose(groups):
    """Input is limited to the field locations and binary eligibility."""
    options = []
    for segment, (origins, eligible) in groups.items():
        require(
            eligible.dtype == bool and eligible.shape == (len(origins), 128, 128),
            "Expected eligibility by field",
        )
        lookup = {tuple(map(int, rc)): i for i, rc in enumerate(origins)}
        require(len(lookup) == len(origins), "Duplicate field")
        counts = eligible.sum(axis=(1, 2))
        for r, c in lookup:
            keys = [(r + y, c + x) for y, x in SQUARE]
            if all(k in lookup for k in keys):
                ids = [lookup[k] for k in keys]
                options.append((-int(counts[ids].sum()), segment, r, c, ids))
    require(bool(options), "No complete square")
    n, seg, r, c, ids = min(options)
    require(n < 0, "No eligible pixels")
    return {
        "segment": seg,
        "origin_rc": [r, c],
        "eligible": -n,
        "candidates": len(options),
        "tied": sum(item[0] == n for item in options),
    }, ids


def mosaic(a, ids):
    return a[ids].reshape(2, 2, 128, 128).transpose(0, 2, 1, 3).reshape(256, 256)


def ap(y, x):
    """Non-interpolated AP. Merge equal score thresholds before integration."""
    require(
        x.shape == y.shape and y.ndim == 1 and np.isfinite(x).all() and y.any(),
        "Unscorable population",
    )
    order = np.argsort(-x, kind="stable")
    sorted_x = x[order]
    ends = np.r_[np.flatnonzero(sorted_x[:-1] != sorted_x[1:]), len(x) - 1]
    tp = np.cumsum(y[order], dtype=np.int64)[ends]
    return float(((tp / (ends + 1)) * np.diff(np.r_[0, tp])).sum() / tp[-1])


def row(sample, status, cases, source, expected):
    # Each case has positions, eligibility, truth, display coverage and two score arrays.
    crop, ids = choose({s: (a[0], a[1]) for s, a in cases.items()})
    y = np.concatenate([a[2][a[1]] for a in cases.values()])
    selected = cases[crop["segment"]]
    visible = mosaic(selected[3], ids)
    crop["available"] = int(visible.sum())
    images = []
    metrics = {}
    for i, (mode, ref) in enumerate(
        zip(("isolated", "overlap"), expected, strict=True)
    ):
        x = np.concatenate([a[4 + i][a[1]] for a in cases.values()])
        require(
            (len(y), int(y.sum())) == (ref["n_supervised"], ref["n_positive"])
            and abs(ap(y, x) - ref["ap"]) < 1e-12,
            "Full-population AP or support differs for " + sample,
        )
        metrics[mode] = ref["ap"]
        z = mosaic(selected[4 + i], ids)
        require(
            np.isfinite(z[visible]).all()
            and np.all((z[visible] >= 0) & (z[visible] <= 1)),
            "Score range",
        )
        images.append(np.where(visible, z, np.nan))
    report = {
        "sample": sample,
        "status": status,
        "source": source,
        "source_sha256": pin(RESULTS / source),
        "annotated": len(y),
        "ap": metrics,
        "crop": crop,
        "display_sha256": digest(np.stack(images)),
    }
    return report, np.stack(images)


def known(path, case, folder, sample):
    with np.load(path, allow_pickle=False) as f:
        rc, t = f["origin_rc"], f["truth"]
    pins = read(RESULTS / folder / "counts.json")["array_sha256"]
    require(
        digest(rc) == pins["origin_rc"]
        and digest(t) == pins["truth"]
        and rc.tolist() == read(RESULTS / folder / "origins.json"),
        "Aligned labels or roster changed",
    )
    base = RESULTS / "continuous"
    filename = case + "-forward.npz"
    keys = ("isolated", "blended")
    pins = read(base / "scores.json")[filename]
    with np.load(base / filename, allow_pickle=False) as f:
        x, b = [f[k] for k in keys]
    require(
        digest(x) == pins["isolated"]
        and digest(b) == pins["blended"]
        and np.array_equal(np.isfinite(x), np.isfinite(b)),
        "Unexpected forward scores",
    )
    source = "continuous/known.json"
    stats = read(RESULTS / source)[case]["all"]
    return row(
        sample,
        "Monitored",
        {case: (rc, t >= 0, t == 1, np.isfinite(x), x, b)},
        source,
        [stats[k]["pooled"] for k in keys],
    )


def nine(directory):
    _, x, gates, y, mask, rc = nine_arrays(directory, False)
    b, _ = load_overlap(mask.shape, gates)
    eligible = mask & np.logical_and.reduce(list(gates.values()))
    source = "nine/regions.json"
    result = read(RESULTS / source)["all"]["common"]
    refs = [
        {**result[k], "ap": result[k]["methods"]["guard"]["ap"]}
        for k in ("fixed", "overlap")
    ]
    return row(
        "PHerc0009B",
        "Exploratory",
        {"20250919125754": (rc, eligible, y, gates["guard"], x["guard"], b["guard"])},
        source,
        refs,
    )


def eight(directory):
    cases = {}
    for seg, a in eight_arrays(directory, False).items():
        v = a["valid"]["guard"]
        cases[seg] = (
            a["origins"],
            a["mask"] & v,
            a["labels"],
            v,
            a["fixed"]["guard"],
            a["overlap"]["guard"],
        )
    source = "eight/metrics.json"
    ref = read(RESULTS / source)["primary"]["pooled"]
    return row(
        "PHerc0841",
        "Protocol fixed first",
        cases,
        source,
        [{**ref, "ap": ref[k]["guard"]["ap"]} for k in ("fixed", "overlap")],
    )


def load(args):
    return [
        known(args.w016, "w016", "cross", "PHerc0139"),
        known(args.replica, "46527", "replica", "PHerc0814"),
        nine(args.nine_cache),
        eight(args.eight_cache),
    ]


def color(values, signed=False):
    """Continuous common scales, with clipping only in the difference display."""
    pale = np.array([255.0, 253.0, 244.0])
    v = np.nan_to_num(values)[..., None]
    if signed:
        end = np.where(v < 0, [177.0, 64.0, 26.0], [0.0, 102.0, 111.0])
        v = np.clip(np.abs(v) / 0.25, 0, 1)
    else:
        end = np.array([12.0, 42.0, 46.0])
    out = np.rint(pale + (end - pale) * v).astype("u1")
    out[~np.isfinite(values)] = [172, 177, 174]
    return Image.fromarray(out)


def figure(data):
    p = Plate(1640, 1980)
    p.text(
        48,
        30,
        "CT INK DETECTION     /     FOUR SCROLLS                                      LATER ILLUSTRATION",
        24,
        TEAL,
        True,
    )
    p.text(46, 74, "How overlap changes the detector’s scores", 55, INK, True)
    p.text(
        48,
        157,
        "Each row shows a 256 × 256 crop. AP uses all eligible annotated pixels for that scroll.",
        27,
        MUTED,
    )
    columns = [447, 836, 1225]
    for x, head, sub in zip(
        [48] + columns,
        ["Full-set AP", "Isolated", "Overlap", "Change"],
        ["Average precision", "128 px steps", "64 px steps", "Overlap − isolated"],
        strict=True,
    ):
        p.text(x, 225, head, 32, INK, True)
        p.text(x, 268, sub, 24, MUTED)
    for i, (report, maps) in enumerate(data):
        top = 322 + 382 * i
        p.rule(top - 10)
        p.text(48, top + 22, report["sample"], 40, INK, True)
        p.text(48, top + 84, report["status"], 28, TEAL, True)
        metrics = report["ap"]
        p.text(
            48,
            top + 150,
            f"{metrics['isolated']:.3f} → {metrics['overlap']:.3f}",
            39,
            INK,
            True,
        )
        p.text(48, top + 210, f"{report['annotated']:,} pixels", 27, MUTED)
        crop = report["crop"]
        r, c = crop["origin_rc"]
        p.text(48, top + 283, crop["segment"], 23, MUTED, True)
        p.text(48, top + 318, f"Row {r}   ·   Col {c}", 23, MUTED)
        x, b = maps
        for j, m in enumerate((x, b, b - x)):
            p.image.paste(
                color(m, j == 2).resize((362, 362), Image.Resampling.NEAREST),
                (columns[j], top),
            )
    p.rule(1840)
    p.text(48, 1863, "Score", 26, INK, True)
    p.text(154, 1863, "0", 26, MUTED)
    p.image.paste(color(np.tile(np.linspace(0, 1, 290), (25, 1))), (189, 1868))
    p.text(496, 1863, "1", 26, MUTED)
    p.text(609, 1863, "Change", 26, INK, True)
    p.text(748, 1863, "−0.25", 26, MUTED)
    p.image.paste(
        color(np.tile(np.linspace(-0.25, 0.25, 355), (25, 1)), True), (843, 1868)
    )
    p.text(1211, 1863, "+0.25", 26, MUTED)
    p.pen.rectangle((1345, 1868, 1370, 1893), fill=(172, 177, 174))
    p.text(1385, 1863, "No score", 26, MUTED)
    p.text(
        48,
        1926,
        "Vesuvius Challenge  ·  CC BY-NC 4.0             Detector responses only. No annotation overlays or cross-scroll pooling.",
        23,
        MUTED,
    )
    return p.png()


def artifacts(data):
    png = figure(data)
    report = {
        "selection": "Complete adjacent 2 by 2 fields, most eligible centers, then segment, row, column.",
        "display": "256 by 256 full model support. Scores 0 to 1. Overlap minus isolated clipped to +/-0.25.",
        "evaluation": "Whole published populations separately. No AP calculated on display crops.",
        "rows": [r for r, _ in data],
    }
    return {
        "comparison.png": png,
        "comparison.json": (
            json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"
        ).encode(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("w016", "replica", "nine-cache", "eight-cache"):
        p.add_argument("--" + name, type=Path, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--verify", action="store_true")
    group.add_argument("--out", type=Path)
    args = p.parse_args()
    result = artifacts(load(args))
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
    for name, content in result.items():
        if args.verify:
            require(content == (ROOT / name).read_bytes(), "Changed " + name)
        else:
            (args.out / name).write_bytes(content)
    print("Checked all eight full-set AP values and four display crops.")


if __name__ == "__main__":
    main()
