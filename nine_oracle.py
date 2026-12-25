"""Independent, offline rank and denominator audit of the PHerc0009B reports."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "results" / "nine"
SIDE = 128
AREA = SIDE * SIDE
ORDER = (
    "reference",
    "previous",
    "unchanged",
    "axial",
    "native",
    "wide",
    "smooth",
    "guard",
    "raw",
)
VIEWS = ORDER[:-1]
PAIRS = {
    "guard": (
        "native",
        "unchanged",
        "axial",
        "wide",
        "smooth",
        "previous",
        "reference",
        "raw",
    ),
    "native": ("unchanged", "axial", "raw"),
    "wide": ("native",),
    "smooth": ("native",),
    "axial": ("unchanged",),
    "unchanged": ("previous",),
}
SHIFTS = {
    "center": [0, 0],
    "col_plus8": [0, 8],
    "row_plus8": [8, 0],
    "col_minus8": [0, -8],
    "row_minus8": [-8, 0],
}
METRICS = ("ap", "auroc")
TOL = 2e-12


def _check(ok, msg):
    if not ok:
        raise ValueError(msg)


def _ranked(x, y):
    """Ascending scores. Compute one precision and one midrank per positive."""
    where = np.flatnonzero(y)
    p = len(where)
    n = len(y)
    if p == 0 or p == n:
        return {"ap": None, "auroc": None}
    # For each positive, [left,right) contains all instances tied at its score.
    left = np.searchsorted(x, x[where], side="left")
    right = np.searchsorted(x, x[where], side="right")
    positive_below = np.searchsorted(where, left)
    ap = np.mean((p - positive_below) / (n - left))
    # Twice the one-based midrank sum, with the all-positive rank sum removed.
    twice_u = int(np.sum(left + right + 1, dtype=np.int64)) - p * (p + 1)
    return {"ap": float(ap), "auroc": twice_u / (2 * p * (n - p))}


def rank(scores, truth):
    x = np.asarray(scores)
    y = np.asarray(truth)
    _check(
        x.ndim == 1 and x.shape == y.shape and y.dtype == bool and np.isfinite(x).all(),
        "Malformed rank input",
    )
    order = np.argsort(x)
    return _ranked(x[order], y[order])


def _counts(n, p):
    n, p = int(n), int(p)
    return {
        "n_supervised": n,
        "n_positive": p,
        "n_negative": n - p,
        "prevalence": p / n if n else None,
    }


def _delta(a, b):
    return {k: None if a[k] is None or b[k] is None else a[k] - b[k] for k in METRICS}


def _methods(values):
    differences = {
        f"{a}_minus_{b}": _delta(values[a], values[b])
        for a, bases in PAIRS.items()
        for b in bases
        if a in values and b in values
    }
    return {"methods": values, "differences": differences}


def _row(n, p, values):
    status = "no_supervision" if n == 0 else "single_class" if p in (0, n) else "ok"
    return {**_counts(n, p), "status": status, **_methods(values)}


def _groups(scores, truth, groups, origins, deletions):
    """Sort once, then literally remove rows and rerank each remaining sample."""
    n = len(truth)
    p = np.count_nonzero(truth)
    size = np.bincount(groups, minlength=len(origins))
    hits = np.bincount(groups[truth], minlength=len(origins))
    pooled = {}
    fields = [{} for _ in origins]
    omitted = [{} for _ in origins]
    for method, values in scores.items():
        order = np.argsort(values)
        x, y, ids = values[order], truth[order], groups[order]
        pooled[method] = _ranked(x, y)
        for i in range(len(origins)):
            inside = ids == i
            fields[i][method] = _ranked(x[inside], y[inside])
            if deletions:
                rest = ~inside
                omitted[i][method] = _ranked(x[rest], y[rest])
    mixed = [i for i in range(len(origins)) if 0 < hits[i] < size[i]]
    means = {
        m: {
            k: float(np.mean([fields[i][m][k] for i in mixed])) if mixed else None
            for k in METRICS
        }
        for m in scores
    }
    rows = [
        {"origin_rc": o, **_row(size[i], hits[i], fields[i])}
        for i, o in enumerate(origins)
    ]
    result = {
        "fields": rows,
        "pooled": _row(n, p, pooled),
        "macro": {
            "n_fields": len(origins),
            "n_mixed_fields": len(mixed),
            **_methods(means),
        },
    }
    if deletions:
        result["leave_one_out"] = [
            {"omitted_rc": o, **_row(n - size[i], p - hits[i], omitted[i])}
            for i, o in enumerate(origins)
        ]
    return result


def _coverage(y, mask, gates, regions, finite):
    def count(b):
        return _counts(b.sum(), (b & y).sum())

    def eligible(b):
        return {
            **count(b),
            "n_omitted_nonfinite": int((b & ~finite).sum()),
            "n_positive_omitted_nonfinite": int((b & ~finite & y).sum()),
        }

    ordinary = {"n_pixels": mask.size, **count(mask), "by_support": {}}
    for name, b in gates.items():
        ordinary["by_support"][name] = {
            **count(b & mask),
            "n_valid": int(b.sum()),
            "n_omitted": int((mask & ~b).sum()),
            "n_positive_omitted": int((y & mask & ~b).sum()),
        }
    raw = {
        "n_pixels": mask.size,
        "n_nonfinite_raw": int((~finite).sum()),
        **eligible(mask),
        "by_region": {k: eligible(mask & b) for k, b in regions.items()},
    }
    return ordinary, raw


def calculate(scores, valid, labels, mask, origins):
    """Reconstruct panels from an independent table of flat field/pixel indices."""
    origins = np.asarray(origins, dtype=int).tolist()
    shape = (len(origins), len(ORDER), SIDE, SIDE)
    _check(
        scores.shape == valid.shape == shape
        and scores.dtype == np.float32
        and valid.dtype == bool,
        "Wrong score or validity array",
    )
    _check(
        labels.shape == mask.shape == (len(origins), SIDE, SIDE)
        and labels.dtype == mask.dtype == bool,
        "Wrong target array",
    )
    _check(
        not (
            (scores[np.isfinite(scores)] < 0).any()
            or (scores[np.isfinite(scores)] > 1).any()
        ),
        "Invalid probabilities",
    )
    x = {name: scores[:, i].ravel() for i, name in enumerate(ORDER)}
    y = labels.ravel()
    selected = mask.ravel()
    finite = np.isfinite(x["raw"])
    gates = {
        name: (valid[:, i].ravel() & np.isfinite(x[name]))
        for i, name in enumerate(VIEWS)
    }
    common = np.stack(list(gates.values())).all(axis=0)
    g, native = gates["guard"], gates["native"]
    gates.update(common=common, native_guard=g & native)
    regions = {
        "raw_all": np.ones_like(g),
        "guard_rejected": ~g,
        "guard_accepted": g,
        "guard_restored": g & ~native,
        "triple": native & g,
        "common": common,
    }
    c1, c2 = _coverage(y, selected, gates, regions, finite)
    main = {"coverage": {"pooled": c1, "fields": []}}
    raw = {"coverage": {"pooled": c2, "fields": []}}
    for i, origin in enumerate(origins):
        s = slice(i * AREA, (i + 1) * AREA)
        a, b = _coverage(
            y[s],
            selected[s],
            {k: v[s] for k, v in gates.items()},
            {k: v[s] for k, v in regions.items()},
            finite[s],
        )
        for dst, item in ((main, a), (raw, b)):
            dst["coverage"]["fields"].append({"origin_rc": origin, **item})

    def panel(index, methods, delete=False, offset=0):
        return _groups(
            {m: x[m][index + offset] for m in methods},
            y[index],
            index // AREA,
            origins,
            delete,
        )

    shared = np.flatnonzero(selected & common)
    main["common"] = panel(shared, VIEWS, True)
    main["native_guard"] = panel(
        np.flatnonzero(selected & g & native), ("native", "guard"), True
    )
    for name, region in regions.items():
        methods = {
            "raw_all": ("raw",),
            "guard_rejected": ("raw",),
            "guard_accepted": ("raw", "guard"),
            "guard_restored": ("raw", "guard"),
        }.get(name, ("raw", "guard", "native"))
        raw[name] = panel(np.flatnonzero(selected & finite & region), methods)

    # Keep truth fixed. Offsets are displacements of the score's address only.
    row, col = np.divmod(shared % AREA, SIDE)
    interior = shared[(row >= 8) & (row < 120) & (col >= 8) & (col < 120)]
    offsets = {k: r * SIDE + c for k, (r, c) in SHIFTS.items()}
    addresses = interior[
        np.stack([common[interior + d] for d in offsets.values()]).all(axis=0)
    ]
    shifts = {
        k: {"offset_rc": SHIFTS[k], **panel(addresses, VIEWS, offset=d)}
        for k, d in offsets.items()
    }
    center = shifts["center"]["pooled"]["methods"]
    for key, item in shifts.items():
        if key != "center":
            item["pooled_minus_center"] = {
                m: _delta(item["pooled"]["methods"][m], center[m]) for m in VIEWS
            }
    main["shift"] = shifts

    blocks, index, counts = np.unique(
        (np.asarray(origins) // 512) * 512,
        axis=0,
        return_inverse=True,
        return_counts=True,
    )
    block_panel = _groups(
        {m: x[m][shared] for m in VIEWS},
        y[shared],
        index[shared // AREA],
        blocks.tolist(),
        True,
    )
    for row, count in zip(block_panel["fields"], counts, strict=True):
        row["n_fields"] = int(count)
    spatial = {
        "blocks": block_panel["fields"],
        "leave_one_block_out": block_panel["leave_one_out"],
        "strata": {},
    }
    # Strata use only the original geometric mask, before any missing scores.
    risk = (mask & ~valid[:, ORDER.index("native")]).any(axis=(1, 2))
    for name, fields in (("native_excludes", risk), ("native_complete", ~risk)):
        rows = {"n_fields": int(fields.sum())}
        for key, allowed, methods in (
            ("common", common, VIEWS),
            ("guard_accepted", g & finite, ("guard", "raw")),
        ):
            use = selected & allowed & np.repeat(fields, AREA)
            rows[key] = _row(
                use.sum(),
                (use & y).sum(),
                {m: rank(x[m][use], y[use]) for m in methods},
            )
        spatial["strata"][name] = rows
    return {"metrics": main, "ablation": raw, "blocks": spatial}


def _read(name):
    return json.loads((ROOT / name).read_bytes())


def _sha(path):
    return sha256(path.read_bytes()).hexdigest()


def _bytes(a):
    return sha256(np.ascontiguousarray(a)).hexdigest()


def _load(directory):
    """Check frozen files and prediction alignment before requesting cached labels."""
    from nine_classes import classes
    from nine_labels import masks

    base = ROOT.parents[1]
    for file in ("freeze.json", "predictions.json"):
        for relative, h in _read(file).items():
            path = (base / relative).resolve()
            _check(
                path.is_relative_to(base) and _sha(path) == h, "Changed pin " + relative
            )
    plan, study, info = (_read(name + ".json") for name in ("plan", "study", "scores"))
    _check(
        all(row["order"] == list(ORDER) for row in (plan, study, info))
        and info["study"] == _sha(ROOT / "study.json"),
        "Method order or study mismatch",
    )
    with np.load(ROOT / "scores.npz", allow_pickle=False) as data:
        scores = data["scores"]
    _check(
        scores.shape == (78, 9, SIDE, SIDE)
        and scores.dtype == "<f4"
        and _bytes(scores) == info["scores"],
        "Prediction mismatch",
    )
    v, s = masks(directory)
    _check(
        v.shape == s.shape == (6340, 5130)
        and v.dtype == s.dtype == bool
        and not (v & ~s).any()
        and int(v.sum()) == 786840,
        "Invalid support",
    )
    # Derive the complete field set from positive validation coordinates.
    blocks = (v.shape[1] + SIDE - 1) // SIDE
    r, c = np.nonzero(v)
    ids = np.unique((r // SIDE) * blocks + c // SIDE)
    origins = [[int(i // blocks) * SIDE, int(i % blocks) * SIDE] for i in ids]
    _check(len(origins) == 78, "Unexpected field count")
    masks_by_field = []
    valid = []
    for (row, col), f, ref in zip(
        origins, plan["fields"], study["fields"], strict=True
    ):
        key = f"fields/r{row}-c{col}.npz"
        path = ROOT / key
        _check(
            f["origin"] == ref["origin"] == [row, col]
            and f["file"] == ref["file"] == key
            and _sha(path) == ref["sha256"],
            "Field mismatch " + key,
        )
        with np.load(path, allow_pickle=False) as archive:
            gate = archive["valid"]
        _check(
            gate.shape == (len(ORDER), SIDE, SIDE)
            and gate.dtype == bool
            and _bytes(gate) == f["valid"] == ref["valid"],
            "Gate mismatch " + key,
        )
        a = v[row : row + SIDE, col : col + SIDE]
        _check(
            a.shape == (SIDE, SIDE)
            and _bytes(a) == f["mask"]
            and a.sum() == f["validation"],
            "Mask mismatch " + key,
        )
        _check(
            f["validation_omitted"]
            == {m: int((a & ~gate[j]).sum()) for j, m in enumerate(ORDER)}
            and f["validation_restored"]
            == int(
                (a & gate[ORDER.index("guard")] & ~gate[ORDER.index("native")]).sum()
            ),
            "Mask accounting mismatch " + key,
        )
        masks_by_field.append(a)
        valid.append(gate)
    mask = np.stack(masks_by_field)
    _check(mask.sum() == v.sum(), "Validation addresses lost")
    del masks_by_field, v, s
    marked = classes(directory)
    labels = np.stack([marked[r : r + SIDE, c : c + SIDE] for r, c in origins])
    return scores, np.stack(valid), labels, mask, origins


def compare(actual, expected):
    """Require identical trees, counts, flags and nulls. Tolerate only roundoff."""
    receipt = {
        "rows": 0,
        "defined": {m: 0 for m in METRICS},
        "null": {m: 0 for m in METRICS},
        "max_absolute_error": {m: 0.0 for m in METRICS},
    }

    def walk(a, b, path):
        if isinstance(a, dict):
            _check(isinstance(b, dict) and set(a) == set(b), "Keys differ at " + path)
            if "status" in a and "methods" in a:
                receipt["rows"] += 1
            for key, item in a.items():
                full = path + "." + key
                if key not in METRICS:
                    walk(item, b[key], full)
                elif item is None:
                    _check(b[key] is None, "Expected null at " + full)
                    receipt["null"][key] += 1
                else:
                    _check(type(b[key]) in (float, int), "Expected metric at " + full)
                    err = abs(item - b[key])
                    _check(err <= TOL, f"Metric differs at {full}: {item} vs {b[key]}")
                    receipt["defined"][key] += 1
                    receipt["max_absolute_error"][key] = max(
                        err, receipt["max_absolute_error"][key]
                    )
        elif isinstance(a, list):
            _check(isinstance(b, list) and len(a) == len(b), "List differs at " + path)
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                walk(x, y, f"{path}[{i}]")
        else:
            _check(type(a) is type(b) and a == b, "Value differs at " + path)

    walk(actual, expected, "reports")
    return receipt


def run(directory):
    computed = calculate(*_load(directory))
    return compare(computed, {name: _read(name + ".json") for name in computed})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache",
        type=Path,
        required=True,
        help="Existing offline class and mask cache",
    )
    args = parser.parse_args()
    print(json.dumps(run(args.cache), indent=2, sort_keys=True))
