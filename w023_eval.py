# SPDX-License-Identifier: MIT
"""Regrade the published PHerc1667 w023 rectangle offline, or test a local prediction."""

from __future__ import annotations

import argparse
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np

from continuous_blend import encode
from p2_rank import rank
from w023_predict import COST, MODES, ROOT, SIZE, check, pinned, sha, validate_maps
from w023_source import GRADE, REFERENCE, historical, new_file, reference, roster, tiles

RECORD = "0799041b00dd1a95444af929c5b3faf9a6a6dc9823b4041ae5c6175822ccb256"
MAPS = "c944e51325040857d35735c320a14b8260f73504f64f162621c82cfc0e3280ad"
TOLERANCE = 2e-14


def history():
    note = json.loads(pinned(ROOT / "record.json", RECORD))
    trace = note["original"]
    hashes = trace["published_files_sha256"]
    for name in ("protocol.md", "grade-plan.md", "input.json"):
        pinned(ROOT / name, hashes[name])
    check(
        hashes["maps.npz"] == MAPS
        and hashes["grade.json"] == GRADE
        and note["publication"]["reference_npz_sha256"] == REFERENCE
        and trace["ledger_sha256"] == historical()["predictions"],
        "Inconsistent history",
    )
    return trace


def read_maps(path=None):
    public = path is None
    data = BytesIO(pinned(ROOT / "maps.npz", MAPS)) if public else path
    with np.load(data, allow_pickle=False) as z:
        check(
            len(set(z.files)) == len(z.files) == 11,
            "Unexpected or repeated archive members",
        )
        result = dict(z)
    validate_maps(result)
    if public:
        trace = history()["predictions"]["results"]
        for name in MODES:
            check(
                trace[name]
                == {
                    "float": sha(result[name]),
                    "bytes": sha(result[name + "_byte"]),
                    "evaluations": COST[name],
                },
                "Changed prediction " + name,
            )
    return result


def candidate(path):
    """A float32 score in [0,1] for every position in the original rectangle."""
    if path.suffix.lower() in (".tif", ".tiff"):
        import tifffile

        with tifffile.TiffFile(path) as tif:
            p = tif.pages[0]
            check(
                len(tif.pages) == 1
                and p.shape == SIZE
                and p.dtype == np.float32
                and p.tags.valueof("Orientation", 1) == 1
                and int(p.photometric) == 1,
                "Use one upright grayscale float32 page",
            )
            a = p.asarray(maxworkers=1)
    else:
        a = np.load(path, allow_pickle=False, mmap_mode="r")
    check(
        isinstance(a, np.ndarray)
        and a.shape == SIZE
        and a.dtype == np.float32
        and np.all((a >= 0) & (a <= 1)),
        "Expected a complete 896 x 1152 float32 score in [0,1]",
    )
    return a


def threshold_check(truth, scores, k):
    """Separate descending-tie calculation, including the correct mass at rank k."""
    order = np.argsort(scores, kind="stable")[::-1]
    x = scores[order]
    ends = np.r_[np.flatnonzero(x[:-1] != x[1:]) + 1, len(x)]
    tp = np.cumsum(truth[order], dtype=np.int64)[ends - 1]
    fp = ends - tp
    gains = np.diff(tp, prepend=0)
    sizes = np.diff(ends, prepend=0)
    # Include every complete group above the cut, then only the needed fraction.
    i = int(np.searchsorted(ends, k))
    before = int(ends[i] - sizes[i])
    top = float(
        (int(tp[i] - gains[i]) + int(gains[i]) * (k - before) / int(sizes[i])) / k
    )
    pos, neg = int(tp[-1]), int(fp[-1])
    if pos and neg:
        ap = math.fsum(gains * (tp / ends)) / pos
        area = int(np.dot(np.diff(fp, prepend=0), 2 * tp - gains))
        auc = area / (2 * pos * neg)
    else:
        ap = auc = None
    return {"ap": ap, "auroc": auc, "top_tenth": top}


def measures(truth, scores):
    check(
        truth.ndim == 1
        and truth.shape == scores.shape
        and len(truth) > 0
        and truth.dtype == bool
        and scores.dtype in (np.float32, np.uint8)
        and np.isfinite(scores).all()
        and not np.ma.isMaskedArray(truth)
        and not np.ma.isMaskedArray(scores),
        "Expected aligned nonempty binary truth and byte or float scores",
    )
    x = scores.astype(np.float32, copy=False)
    out = rank(truth, x)
    n = len(x)
    k = max(1, n // 10)
    cutoff = np.partition(x, n - k)[n - k]
    above = x > cutoff
    partial = truth[x == cutoff].mean() * (k - above.sum())
    out["top_tenth"] = float((truth[above].sum() + partial) / k)
    for key, ref in threshold_check(truth, x, k).items():
        value = out[key]
        check(
            (value is ref is None)
            or (
                ref is not None and value is not None and abs(ref - value) <= TOLERANCE
            ),
            "Independent calculation differs for " + key,
        )
    return out


def panel(truth, mask, maps):
    y = truth[mask]
    row = {"n": len(y), "marked": int(y.sum())}
    for name, a in maps.items():
        row[name] = measures(y, a[mask])
    base = row["mirror"]["ap"]
    for name, key in (
        ("diagonal", "ap_change"),
        ("candidate", "candidate_minus_mirror_ap"),
    ):
        if name in maps:
            row[key] = None if base is None else row[name]["ap"] - base
    return row


def mixed(fields, key="ap_change"):
    values = np.asarray([r[key] for r in fields if r[key] is not None], np.float64)
    return {
        "wins": int((values > 0).sum()),
        "losses": int((values < 0).sum()),
        "ties": int((values == 0).sum()),
        "undefined": len(fields) - len(values),
        "mean": float(values.mean()) if len(values) else None,
        "median": float(np.median(values)) if len(values) else None,
    }


def grade(truth, origins, mask, strict, scores):
    """Grade identical field positions for every mode, with per-field truth indexed explicitly."""
    check(
        truth.dtype == bool
        and truth.shape == mask.shape
        and mask.dtype == bool
        and truth.ndim == 3
        and strict.shape == (len(mask),)
        and strict.dtype == bool
        and origins.shape == (len(mask), 2)
        and np.all(mask.any((1, 2)))
        and strict.any()
        and not strict.all()
        and all(x.shape == mask.shape for x in scores.values()),
        "Incompatible fields or empty subset",
    )
    screened = mask & strict[:, None, None]
    result = {
        "all": panel(truth, mask, scores),
        "clearance": panel(truth, screened, scores),
        "remaining": panel(truth, mask & ~screened, scores),
    }
    fields = []
    for i, origin in enumerate(origins):
        row = panel(truth[i], mask[i], {k: a[i] for k, a in scores.items()})
        fields.append({"origin": origin.tolist(), "strict": bool(strict[i]), **row})
    for quantity in ("n", "marked"):
        check(
            sum(f[quantity] for f in fields)
            == result["all"][quantity]
            == result["clearance"][quantity] + result["remaining"][quantity],
            "Coverage accounting error",
        )
    result.update(fields=fields, mixed=mixed(fields))
    if "candidate" in scores:
        result["candidate_mixed"] = mixed(fields, "candidate_minus_mirror_ap")
    return result


def compare(replay, published):
    out = {}
    for key in published:
        if key == "valid":
            check(np.array_equal(replay[key], published[key]), "Different CT support")
            continue
        d = np.abs(replay[key].astype(np.float64) - published[key])
        out[key] = {
            "changed": int(np.count_nonzero(d)),
            "max_abs": float(d.max()),
            "sha256": sha(replay[key]),
        }
    return out


def run(maps=None, extra=None):
    ref = reference()
    old = historical()
    public = read_maps()
    data = public if maps is None else read_maps(maps)
    diff = compare(data, public) if maps is not None else {}
    changed = any(r["changed"] for r in diff.values())
    origins, masks, strict = roster()
    marks = tiles(ref["marks"], origins)
    truth = marks > 0
    result = {k: old[k] for k in ("protocol", "inputs", "prefix")}
    result["mark_sha256"] = sha(marks[masks])
    result["mark_histogram"] = {
        str(i): int(n) for i, n in enumerate(np.bincount(marks[masks])) if n
    }
    if changed or extra is not None:
        result["published_prediction_ledger"] = old["predictions"]
        if maps is not None:
            result["local_vs_published"] = diff
        if extra is not None:
            a = candidate(extra)
            data = {**data, "candidate": a, "candidate_byte": encode(a)}
            result["candidate_float_sha256"] = sha(a)
    else:
        result["predictions"] = old["predictions"]
    names = MODES if extra is None else (*MODES, "candidate")
    for precision, suffix in (("byte", "_byte"), ("float32", "")):
        vals = {k: tiles(data[k + suffix], origins) for k in names}
        result[precision] = grade(truth, origins, masks, strict, vals)
    if not changed and extra is None:
        check(result == old, "Grading differs from the recorded w023 result")
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--maps", type=Path, help="All five modes from a local w023_predict.py replay"
    )
    cli.add_argument(
        "--candidate",
        type=Path,
        help="One additional aligned float32 .npy or .tif score map",
    )
    cli.add_argument(
        "--out", type=Path, help="New JSON, required for different or additional scores"
    )
    a = cli.parse_args()
    if a.candidate and not a.out:
        cli.error("Use --out to record a separate comparison")
    if a.out:
        new_file(a.out)
    result = run(a.maps, a.candidate)
    if a.out:
        with a.out.open("x", encoding="utf-8") as f:
            print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False), file=f)
    elif "local_vs_published" in result:
        cli.error("Local scores differ. Supply --out to retain their grades.")
    for key in ("byte", "float32"):
        print(
            key,
            json.dumps(
                {k: v for k, v in result[key].items() if k != "fields"}, indent=2
            ),
        )


if __name__ == "__main__":
    main()
