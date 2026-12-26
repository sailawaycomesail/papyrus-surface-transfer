# SPDX-License-Identifier: MIT
"""Grade the two native Villa inference schedules on the transferred PHerc0009B grid."""

from __future__ import annotations

import argparse
import json
import io
from hashlib import sha256
from pathlib import Path

import numpy as np
import tifffile
from native_eval import changes, ranking
from nine_eval import arrays
from nine_overlap import windows
from scipy.ndimage import label
from villa_context import check, encoded
from villa_pair import ROIS, grid_spec, output_info, pinned
from villa_transfer import ROOT, SPEC, study

MODES = ("mirror", "weave")
PRIOR = "a7016aef698e080ee0f4261208b63381ac13004fe19bdcc1b90e3ec147dbad17"


def previous(origins):
    path = ROOT / "prior.npz"
    pinned(path, PRIOR)
    with np.load(path, allow_pickle=False) as z:
        check(
            set(z.files) == {"origins", *MODES}
            and np.array_equal(z["origins"], origins),
            "Earlier fields changed",
        )
        old = {k: z[k] for k in MODES}
    check(
        all(x.shape == (78, 128, 128) and x.dtype == np.uint8 for x in old.values()),
        "Earlier score layout changed",
    )
    return old


def compare_previous(folder, save=None):
    from p2_prior import SEGMENT
    from sweep_previous import read_maps

    origins = list(study()[0])
    valid, maps, n = read_maps(folder, SEGMENT, origins)
    check(n == 249 and valid.all(), "Different prior windows")
    ref = previous(origins)
    for m in MODES:
        check(
            np.array_equal((maps[m] * 255).astype(np.uint8), ref[m]),
            "Earlier bytes changed for " + m,
        )

    if save is not None:
        with io.BytesIO() as f:
            np.savez_compressed(
                f,
                origins=np.asarray(origins, dtype="<i4"),
                **{k: (maps[k] * 255).astype(np.uint8) for k in MODES},
            )
            raw = f.getvalue()
        check(sha256(raw).hexdigest() == PRIOR, "Different prior archive compression")
        with save.open("xb") as f:
            f.write(raw)


def placement(origins):
    check(list(map(tuple, origins)) == list(study()[0]), "Different coordinate order")
    places = []
    for r, c in origins:
        hits = [
            (k, r - 128 * y, c - 128 * x)
            for k, (y, x, h, w) in enumerate(SPEC)
            if 128 * y <= r < 128 * (y + h) and 128 * x <= c < 128 * (x + w)
        ]
        check(len(hits) == 1, "Field does not map to exactly one area")
        places.extend(hits)
    check(
        [sum(k == i for k, _, _ in places) for i in range(3)] == [24, 30, 24],
        "Different area counts",
    )
    return places


def classify(origins, places):
    prior = set(windows(origins))
    added = np.zeros((78, 128, 128), bool)
    for i, ((r, c), (k, y, x)) in enumerate(zip(origins, places, strict=True)):
        h, w = SPEC[k][2:]
        for dy in (-64, 0, 64):
            for dx in (-64, 0, 64):
                if not (0 <= y + dy <= 128 * (h - 1) and 0 <= x + dx <= 128 * (w - 1)):
                    continue
                if (r + dy, c + dx) not in prior:
                    added[
                        i,
                        max(0, dy) : min(128, dy + 128),
                        max(0, dx) : min(128, dx + 128),
                    ] = True
    check(
        not np.any(added[[k == 2 for k, _, _ in places]]),
        "Complete rectangle should not gain windows",
    )
    return added


def coverage(origins, places, keep, y, changed):
    """Count windows on 64-square cells before and after completing each box."""
    old = np.zeros((len(origins), 2, 2), np.uint8)
    for pieces in windows(origins).values():
        for i, r, c in pieces:
            old[i, r // 64, c // 64] += 1
    new = np.zeros_like(old)
    for i, (k, r, c) in enumerate(places):
        h, w = SPEC[k][2:]
        for y0 in range(2):
            for x0 in range(2):
                j = r // 64 + y0
                lcol = c // 64 + x0
                new[i, y0, x0] = (1 if j in (0, 2 * h - 1) else 2) * (
                    1 if lcol in (0, 2 * w - 1) else 2
                )
    before, after = [x.repeat(64, 1).repeat(64, 2) for x in (old, new)]
    check(
        (before > 0).all()
        and (after >= before).all()
        and np.array_equal(after > before, changed),
        "Window counts disagree",
    )

    def detail(use):
        return {
            "eligible": int(np.sum(keep & use)),
            "positive": int(np.sum(y & keep & use)),
        }

    return {
        "prior_limited": detail(before < 4),
        "native_limited": detail(after < 4),
        "gained_but_limited": detail(changed & (after < 4)),
    }


def read_native(directory, places):
    files = {}
    maps = {}
    areas = grid_spec("nine")
    for mode in MODES:
        boxes = []
        for i, (area, roi) in enumerate(zip(areas, ROIS["nine"], strict=True), 1):
            path = directory / f"{mode}-area{i}.tif"
            side = path.with_suffix(".tif.roi.json")
            check(
                path.is_file()
                and path.stat().st_size <= 4 * 1024**2
                and side.is_file()
                and side.stat().st_size <= 16384,
                "Missing or oversized output",
            )
            files[path.name] = output_info(path, area, roi)
            boxes.append(tifffile.imread(path, key=0))
        maps[mode] = np.stack(
            [boxes[k][r : r + 128, c : c + 128] for k, r, c in places]
        )
    return maps, files


def inputs(labels, fetch=False, directory=ROOT):
    _, _, gates, y, mask, o = arrays(labels, fetch)
    places = placement(o)
    keep = mask & np.logical_and.reduce(list(gates.values()))
    check(
        mask.sum() == 786840 and keep.sum() == 785607 and y[keep].sum() == 177252,
        "Unexpected annotation support",
    )
    for k, (_, _, h, w) in enumerate(SPEC):
        canvas = np.zeros((128 * h, 128 * w), bool)
        for i, (a, r, c) in enumerate(places):
            if a == k:
                canvas[r : r + 128, c : c + 128] = mask[i]
        check(label(canvas)[1] == 1, "Expected one connected validation area")
    old = previous(o)
    new, files = read_native(directory, places)
    return o, places, y, keep, old, new, files


def evaluate(labels, fetch=False, directory=ROOT):
    origins, places, y, keep, old, new, files = inputs(labels, fetch, directory)
    changed = classify(origins, places)
    audit = {"numeric": 0, "null": 0, "max_error": 0.0}

    def score(use):
        row = {"n": int(use.sum()), "positive": int(y[use].sum())}
        for tag, maps in (("prior", old), ("native", new)):
            q = {m: ranking(y[use], maps[m][use], audit) for m in MODES}
            q["weave_minus_mirror"] = {
                k: q["weave"][k] - q["mirror"][k] if q["weave"][k] is not None else None
                for k in ("ap", "auroc")
            }
            row[tag] = q
        return row

    ids = np.array([k for k, _, _ in places])[:, None, None]
    res = {
        "pooled": score(keep),
        "coverage": coverage(origins, places, keep, y, changed),
        "areas": [score(keep & (ids == i)) for i in range(3)],
        "added_context": score(keep & changed),
        "same_context": score(keep & ~changed),
        "files": files,
        "changes": {},
        "fields": [],
        "audit": audit,
    }
    for name, where in (
        ("all_same", ~changed),
        ("all_added", changed),
        ("eligible_same", keep & ~changed),
        ("eligible_added", keep & changed),
    ):
        res["changes"][name] = {m: changes(old[m], new[m], where) for m in MODES}
    for i, (r, c) in enumerate(origins):
        use = np.zeros_like(keep)
        use[i] = keep[i]
        res["fields"].append(
            {"origin": [int(r), int(c)], "area": int(ids[i, 0, 0]) + 1, **score(use)}
        )
    delta = [r["native"]["weave_minus_mirror"]["ap"] for r in res["fields"]]
    res["native_field_ap"] = {
        "wins": sum(x is not None and x > 0 for x in delta),
        "losses": sum(x is not None and x < 0 for x in delta),
        "ties": delta.count(0.0),
        "single_class": delta.count(None),
    }
    check(
        sum(r["n"] for r in res["areas"]) == 785607
        and sum(r["positive"] for r in res["areas"]) == 177252,
        "Area support missing",
    )
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Fetch missing official annotation objects only",
    )
    p.add_argument(
        "--predictions",
        type=Path,
        help="Optional earlier sweep_previous prediction directory",
    )
    p.add_argument(
        "--maps",
        type=Path,
        help="Local Villa replay directory instead of the release maps",
    )
    p.add_argument("--out", type=Path, help="Save the complete report to a new path")
    p.add_argument(
        "--pack-prior", type=Path, help="Rebuild the earlier byte archive at a new path"
    )
    a = p.parse_args()
    if a.pack_prior and not a.predictions:
        p.error("Use --pack-prior with --predictions")
    if a.predictions:
        compare_previous(a.predictions, a.pack_prior)
    result = evaluate(a.labels, a.fetch, a.maps or ROOT)
    if a.out:
        with a.out.open("xb") as f:
            f.write(encoded(result))
    else:
        fixed = json.loads((ROOT / "metrics.json").read_bytes())
        if a.maps:
            # The local input directory in the ROI JSON will usually differ.
            for k, v in result["files"].items():
                check(
                    v["pixels"] == fixed["files"][k]["pixels"],
                    "Different pixels, use --out to save the regrade",
                )
            fixed["files"] = result["files"]
        check(result == fixed, "Regrade disagrees with published comparison")
    print(json.dumps(result["pooled"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
