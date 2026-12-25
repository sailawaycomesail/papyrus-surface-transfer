"""Offline paired PHerc0841 rankings on a fixed, supervised tile roster."""

from __future__ import annotations

from collections.abc import Mapping
from math import fsum

import numpy as np
from scipy.ndimage import label
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

METHODS = ("reference", "raw", "native", "wide", "smooth", "guard")
CONTEXTS = ("fixed", "overlap")
PANELS = {
    "primary": ("guard",),
    "common": METHODS,
    "raw_guard": ("raw", "guard"),
    "restored": ("raw", "guard"),
    "lost": ("raw", "native"),
    "edge": ("guard",),
    "interior": ("guard",),
}
SIDE = 128


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _check(case):
    rc = np.asarray(case["origins"])
    _require(
        not np.ma.isMaskedArray(case["origins"])
        and rc.ndim == 2
        and rc.shape[1] == 2
        and len(rc)
        and rc.dtype.kind in "iu"
        and np.all((rc >= 0) & (rc < 2**31 - SIDE)),
        "Expected global nonnegative integer [N,2] origins",
    )
    rc = rc.astype(np.int64)
    _require(
        np.all((rc - rc[0]) % SIDE == 0) and len(set(map(tuple, rc))) == len(rc),
        "Expected distinct tiles on one 128-pixel lattice",
    )
    shape = (len(rc), SIDE, SIDE)

    def validate(a, dtype):
        _require(
            isinstance(a, np.ndarray)
            and not np.ma.isMaskedArray(a)
            and a.dtype.newbyteorder("=") == np.dtype(dtype)
            and a.shape == shape,
            f"Expected {np.dtype(dtype)} arrays shaped {shape}",
        )

    for name in ("mask", "labels"):
        validate(case[name], bool)
    for kind in ("valid", *CONTEXTS):
        _require(
            isinstance(case[kind], Mapping) and set(case[kind]) == set(METHODS),
            f"{kind} requires exactly the six study methods",
        )
        for m in METHODS:
            validate(case[kind][m], bool if kind == "valid" else np.float32)
    return rc


def _components(mask, rc):
    """Four-neighbor connectivity in the original canvas, without a dense canvas."""
    stencil = np.zeros((3, 3, 3), bool)
    stencil[1, :, 1] = stencil[1, 1, :] = True
    local, count = label(mask, structure=stencil)
    lookup = {tuple(origin): i for i, origin in enumerate(rc)}
    links = []
    for (r, c), i in lookup.items():
        j = lookup.get((r + SIDE, c))
        if j is not None:
            links.append((local[i, -1, :], local[j, 0, :]))
        j = lookup.get((r, c + SIDE))
        if j is not None:
            links.append((local[i, :, -1], local[j, :, 0]))
    if links:
        a, b = np.concatenate(links, axis=1)
        both = (a > 0) & (b > 0)
        graph = coo_matrix(
            (np.ones(int(both.sum()), bool), (a[both], b[both])),
            shape=(count + 1, count + 1),
        )
        _, group = connected_components(graph, directed=False)
        component = group[local[mask]]
    else:
        component = local[mask]

    # Use the lexicographically first supervised address to number areas.
    tile, r, c = np.nonzero(mask)
    r += rc[tile, 0]
    c += rc[tile, 1]
    first = np.full(count + 1, np.iinfo(np.int64).max, np.int64)
    np.minimum.at(first, component, (r << 32) + c)
    ids = np.unique(component)
    ids = ids[np.argsort(first[ids])]
    order = np.zeros_like(first, dtype=np.int32)
    order[ids] = np.arange(len(ids), dtype=np.int32)
    starts = [[int(k >> 32), int(k & 0xFFFFFFFF)] for k in first[ids]]
    return order[component], starts


def _counts(y):
    n = len(y)
    p = int(np.count_nonzero(y))
    return {
        "n_supervised": n,
        "n_positive": p,
        "n_negative": n - p,
        "prevalence": p / n if n else None,
        "status": "no_supervision"
        if not n
        else "single_class"
        if p in (0, n)
        else "ok",
    }


def _retained(y, baseline):
    row = _counts(y)
    row["n_omitted"] = baseline["n_supervised"] - row["n_supervised"]
    row["n_positive_omitted"] = baseline["n_positive"] - row["n_positive"]
    row["n_negative_omitted"] = baseline["n_negative"] - row["n_negative"]
    return row


def _rank(y, x, missing, counts):
    """Input is already sorted descending. Keep whole equal-score groups."""
    status = "missing_scores" if missing else counts["status"]
    result = {"status": status, "n_missing": missing, "ap": None, "auroc": None}
    if status != "ok":
        return result
    p, q = counts["n_positive"], counts["n_negative"]
    ends = np.r_[np.flatnonzero(x[1:] != x[:-1]), len(x) - 1]
    tp = np.cumsum(y, dtype=np.int64)[ends]
    fp = ends + 1 - tp
    gain = np.diff(tp, prepend=0)
    twice_credit = 2 * (q - fp) + np.diff(fp, prepend=0)
    result["ap"] = float(np.sum(gain * (tp / (ends + 1))) / p)
    result["auroc"] = int(np.sum(gain * twice_credit)) / (2 * p * q)
    return result


def _minus(a, b):
    return {
        k: a[k] - b[k] if a[k] is not None and b[k] is not None else None
        for k in ("ap", "auroc")
    }


def _contrasts(row, methods):
    for context in CONTEXTS:
        scores = row[context]
        if "guard" in methods:
            for m in methods:
                if m != "guard":
                    scores[f"guard_minus_{m}"] = _minus(scores["guard"], scores[m])
        if "native" in methods and "raw" in methods:
            scores["native_minus_raw"] = _minus(scores["native"], scores["raw"])
    row["overlap_minus_fixed"] = {
        m: _minus(row["overlap"][m], row["fixed"][m]) for m in methods
    }


def _macro(rows, methods):
    result = {
        "n_segments": len(rows),
        "n_mixed_segments": sum(r["status"] == "ok" for r in rows),
    }
    for context in CONTEXTS:
        result[context] = {}
        for method in methods:
            valid = [
                r[context][method] for r in rows if r[context][method]["status"] == "ok"
            ]
            result[context][method] = {
                "n_defined": len(valid),
                **{
                    k: fsum(v[k] for v in valid) / len(rows)
                    if len(valid) == len(rows)
                    else None
                    for k in ("ap", "auroc")
                },
            }
    _contrasts(result, methods)
    return result


def _empty():
    return {"pooled": {}, "segments": {}, "areas": {}, "leave_one_out": {}}


def evaluate(cases):
    """Rank both contexts and compare them on identical support. See EIGHT_METRICS.md."""
    _require(
        isinstance(cases, Mapping)
        and cases
        and all(isinstance(k, str) and k for k in cases),
        "Use nonempty segment IDs",
    )
    ids = sorted(cases)
    parts = [cases[s] for s in ids]
    areas, segments, edges, index = [], [], [], {}
    for i, (s, case) in enumerate(zip(ids, parts, strict=True)):
        rc = _check(case)
        mask = case["mask"]
        area, starts = _components(mask, rc)
        areas.append(area + len(index))
        for j, start in enumerate(starts):
            index[f"{s}/{j + 1}"] = {"segment": s, "first_rc": start}
        segments.append(np.full(len(area), i, np.int32))
        a = np.arange(SIDE)
        edge = (a < 8) | (a >= SIDE - 8)
        edges.append(np.broadcast_to(edge[:, None] | edge, mask.shape)[mask])

    area = np.concatenate(areas)
    segment = np.concatenate(segments)
    edge = np.concatenate(edges)
    y = np.concatenate([case["labels"][case["mask"]] for case in parts])

    def collect(kind, m):
        return np.concatenate([case[kind][m][case["mask"]] for case in parts])

    valid = {m: collect("valid", m) for m in METHODS}
    guard, native = valid["guard"], valid["native"]
    regions = {
        "primary": guard,
        "common": np.logical_and.reduce(list(valid.values())),
        "raw_guard": guard & valid["raw"],
        "restored": guard & ~native,
        "lost": native & ~guard,
        "edge": guard & edge,
        "interior": guard & ~edge,
    }
    groups = [
        ("pooled", None, np.ones(len(y), bool)),
        *(("segments", s, segment == i) for i, s in enumerate(ids)),
        *(("areas", s, area == i) for i, s in enumerate(index)),
        *(("leave_one_out", s, segment != i) for i, s in enumerate(ids)),
    ]
    report = {
        "area_index": index,
        "coverage": _empty(),
        **{k: _empty() for k in PANELS},
    }

    def row(panel, group, name):
        section = report[panel][group]
        return section if name is None else section.setdefault(name, {})

    for group, name, which in groups:
        baseline = row("coverage", group, name)
        baseline.update(_counts(y[which]))
        if group != "areas":
            n_fields = sum(
                len(cases[s]["mask"])
                for s in ids
                if group == "pooled"
                or (group == "segments" and name == s)
                or (group == "leave_one_out" and name != s)
            )
            baseline["n_fields"] = n_fields
            baseline["n_ignored"] = n_fields * SIDE**2 - baseline["n_supervised"]
        baseline["methods"] = {
            m: _retained(y[which & keep], baseline) for m, keep in valid.items()
        }
        for key, keep in regions.items():
            r = row(key, group, name)
            r.update(_retained(y[which & keep], baseline), fixed={}, overlap={})

    # One sort per method and context. Filtering this ordering by group or
    # support preserves exact thresholds, including ties across segment edges.
    for context in CONTEXTS:
        for m in METHODS:
            values = collect(context, m)
            finite = np.isfinite(values)
            _require(
                not np.any(valid[m] & finite & ((values < 0) | (values > 1))),
                f"Probabilities outside [0,1] for {context}/{m}",
            )
            order = np.argsort(values)[::-1]
            x, truth = values[order], y[order]
            unavailable = (~finite | ~valid[m])[order]
            any_missing = unavailable.any()
            filters = [(group, name, which[order]) for group, name, which in groups]
            for key, methods in PANELS.items():
                if m not in methods:
                    continue
                keep = regions[key][order]
                for group, name, which in filters:
                    r = row(key, group, name)
                    take = which & keep
                    missing = (
                        int(np.count_nonzero(take & unavailable)) if any_missing else 0
                    )
                    result = _rank(truth[take], x[take], missing, r)
                    result["n_scored"] = r["n_supervised"] - missing
                    result["n_positive_missing"] = (
                        int(np.count_nonzero(take & unavailable & truth))
                        if missing
                        else 0
                    )
                    r[context][m] = result
    for key, methods in PANELS.items():
        for group, name, _ in groups:
            _contrasts(row(key, group, name), methods)
        report[key]["macro"] = _macro(list(report[key]["segments"].values()), methods)
    return report
