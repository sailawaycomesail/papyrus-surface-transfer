"""Registration and independent-of-match CT measurements for the frozen local sites.

Integer lags are ZYX positions of a 40³ template in a 192 × 64 × 64 volume.
All published geometry and 4 × 4 affine matrices use global XYZ voxel coordinates.
"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from itertools import product

import numpy as np
import register
from local_source import digest, grid
from scipy.ndimage import map_coordinates

METHODS = ("identity", "axial", "affine")
LAGS = np.array([153, 25, 25])


def peak_evidence(src, dst):
    """Run the entire lag search and retain the winning stencil for offline checks."""
    if (
        src.shape != (64,) * 3
        or dst.shape != (192, 64, 64)
        or src.dtype != np.uint8
        or dst.dtype != np.uint8
    ):
        raise ValueError("Invalid CT windows")
    evidence = {
        "src_sha256": digest(src.tobytes()),
        "dest_sha256": digest(dst.tobytes()),
    }
    template = register.highpass(src)[12:52, 12:52, 12:52]
    evidence["ranges"] = [int(np.ptp(src)), int(np.ptp(dst)), float(np.ptp(template))]
    if min(evidence["ranges"]) == 0:
        return evidence
    scores = register.ncc(register.highpass(dst), template)
    if not np.isfinite(scores).all() or not np.array_equal(scores.shape, LAGS):
        raise ValueError("Expected a finite 153 × 25 × 25 correlation map")
    p = np.asarray(np.unravel_index(scores.argmax(), scores.shape))
    boundary = bool(np.any((p == 0) | (p == LAGS - 1)))
    if boundary:
        values = [float(scores[tuple(p)])]
    else:
        values = scores[tuple(slice(k - 1, k + 2) for k in p)].ravel().tolist()
    evidence.update(peak=p.tolist(), ncc=values)
    return evidence


def match(row, evidence):
    """Recover the exact match decision and subvoxel shift from a saved local stencil."""
    result = {k: evidence[k] for k in ("src_sha256", "dest_sha256")}
    result["row"] = row
    ranges = np.asarray(evidence["ranges"])
    if ranges.shape != (3,) or not np.isfinite(ranges).all() or np.any(ranges < 0):
        raise ValueError("Invalid input ranges")
    if min(ranges) == 0:
        if "peak" in evidence or "ncc" in evidence:
            raise ValueError("Unexpected peak on a constant input")
        result.update(reliable=False, reason="constant source or search")
        return result
    p = np.asarray(evidence["peak"])
    if p.shape != (3,) or p.dtype.kind not in "iu" or np.any((p < 0) | (p >= LAGS)):
        raise ValueError("Invalid peak")
    boundary = bool(np.any((p == 0) | (p == LAGS - 1)))
    values = np.asarray(evidence["ncc"], float)
    if (
        values.shape != ((1,) if boundary else (27,))
        or not np.isfinite(values).all()
        or values[len(values) // 2] != values.max()
    ):
        raise ValueError("Invalid peak neighborhood")
    sub = (
        np.zeros(3)
        if boundary
        else register.subvoxel(values.reshape(3, 3, 3), np.ones(3, int))
    )
    if not np.isfinite(sub).all() or np.max(np.abs(sub)) > 1:
        raise ValueError("Invalid peak refinement")
    origin = np.array(row["ijk"]) * 64
    score = float(values.max())
    result.update(
        split=row["split"],
        old_xyz=(origin + 31.5)[::-1].tolist(),
        new_xyz=(origin - [64, 0, 0] + p + sub + 19.5)[::-1].tolist(),
        peak_ncc=score,
        boundary_peak=boundary,
        reliable=not boundary and score >= register.MIN_NCC,
    )
    if not result["reliable"]:
        result["reason"] = "boundary" if boundary else "low NCC"
    return result


def fit(rows):
    """Accept training sites only. Do not select, weight or trim on test residuals."""
    if any(p["row"]["split"] != "train" for p in rows):
        raise ValueError("Fit expects training sites only")
    valid = [(i, p) for i, p in enumerate(rows) if p["reliable"]]
    report = {
        "n_train": len(rows),
        "reliable_indices": [i for i, _ in valid],
        "reliable": len(valid),
        "identity_xyz": np.eye(4).tolist(),
        "affine_xyz": None,
        "axial_xyz": None,
    }
    if len(valid) < 12:
        return report
    x = np.array([r["old_xyz"] + [1.0] for _, r in valid], float)
    y = np.array([r["new_xyz"] for _, r in valid], float)
    t = np.eye(4)
    t[2, 3] = np.median(y[:, 2] - x[:, 2])
    report["axial_xyz"] = t.tolist()
    try:
        reg, keep = register.fit_affine(x, y, np.ones(len(x), bool))
    except ValueError as ex:
        report["fit_error"] = str(ex)
        return report
    report["kept_indices"] = [i for (i, _), k in zip(valid, keep, strict=True) if k]
    matrix = np.eye(4)
    matrix[:3, :] = reg.T
    report["det"] = float(np.linalg.det(matrix[:3, :3]))
    report["rank"] = int(np.linalg.matrix_rank(x[keep]))
    if report["det"] > 0 and report["rank"] == 4 and len(report["kept_indices"]) >= 12:
        report["affine_xyz"] = matrix.tolist()
    return report


def apply_matrix(a, points):
    a = np.array(a, dtype=float)
    if (
        a.shape != (4, 4)
        or not np.isfinite(a).all()
        or not np.array_equal(a[-1], [0, 0, 0, 1])
    ):
        raise ValueError("Expected a finite affine matrix")
    return np.asarray(points, dtype=float) @ a[:3, :3].T + a[:3, 3]


def moments(source, target, ijk, xyz, matrix, missing=False):
    if source.shape != (64,) * 3 or target.shape != (192, 64, 64):
        raise ValueError("Wrong frame")
    if missing:
        return "absent_source_object"
    offsets = np.indices((17, 17, 17), dtype=int).reshape(3, -1).T - 8
    coords = np.rint(np.array(xyz, dtype=float)).astype(int)[::-1] + offsets
    start = np.array(ijk, dtype=int) * 64
    source_idx = coords - start
    if (source_idx < 0).any() or (source_idx >= 64).any():
        raise ValueError("Unsupported source")
    a = source[tuple(source_idx.T)].astype(float)
    if np.ptp(a) == 0:
        return "constant_source"
    transformed = apply_matrix(matrix, coords[:, ::-1])[:, ::-1] - (start - [64, 0, 0])
    if (transformed < 0).any() or (transformed > np.asarray(target.shape) - 1).any():
        return "unsupported_destination"
    b = map_coordinates(
        target,
        transformed.T,
        order=1,
        mode="constant",
        cval=np.nan,
        prefilter=False,
        output=np.float64,
    )
    if not np.isfinite(b).all():
        raise ValueError("Interpolation failed")
    if np.ptp(b) <= 32 * np.spacing(255.0):
        return "constant_destination"
    centered = a - a.mean()
    reference = b - b.mean()

    return [
        float(np.dot(centered, reference)),
        float(np.linalg.norm(centered)),
        float(np.linalg.norm(reference)),
    ]


def texture(e):
    if isinstance(e, str):
        if e not in {
            "absent_source_object",
            "constant_source",
            "constant_destination",
            "unsupported_destination",
            "model_unavailable",
        }:
            raise ValueError("Invalid texture status")
        return None, e
    dot, a, b = e
    if not np.isfinite(e).all() or min(a, b) <= 0:
        raise ValueError("Expected positive centered norms")
    corr = float(dot / (a * b))
    if not np.isfinite(corr) or abs(corr) > 1.0000000001:
        raise ValueError("Invalid correlation")
    return corr, "ok"


@lru_cache(maxsize=9)
def _grid(sample, segment):
    return grid(sample, segment).astype(float)


def control(sample, row):
    xyz = _grid(sample, row["segment"])[tuple(row["rc"])]
    if tuple((xyz[::-1] // 64).astype(int)) != tuple(row["ijk"]):
        raise ValueError("Invalid control address")
    return xyz


def measure(sample, row, src, dst, model=None, *, missing=False):
    evidence = peak_evidence(src, dst)
    if missing and np.any(src):
        raise ValueError("Unexpected nonzero missing object")
    if row["split"] == "test":
        if model is None:
            raise ValueError("Test addresses require a fixed model")
        xyz = control(sample, row)
        evidence["texture"] = {
            k: (
                "model_unavailable"
                if model[k + "_xyz"] is None
                else moments(src, dst, row["ijk"], xyz, model[k + "_xyz"], missing)
            )
            for k in METHODS
        }
    elif row["split"] != "train" or model is not None:
        raise ValueError("Unexpected split or training model")
    return evidence


def site(sample, row, fit, evidence):
    if row["split"] != "test":
        raise ValueError("Expected a held-out address")
    m = match(row, evidence)
    out = {
        "match": m,
        "xyz": control(sample, row).tolist(),
        "shard": "/".join(str(i // 16) for i in row["ijk"]),
        "error": {},
        "correlation": {},
        "texture_status": {},
    }
    for name in METHODS:
        model = fit[name + "_xyz"]
        corr, state = texture(evidence["texture"][name])
        if (state == "model_unavailable") != (model is None):
            raise ValueError("Inconsistent model availability")
        err = None
        if m["reliable"] and model is not None:
            predicted = apply_matrix(model, m["old_xyz"])
            err = float(np.linalg.norm(predicted - m["new_xyz"]))
        out["error"][name] = err
        out["correlation"][name] = corr
        out["texture_status"][name] = state
    return out


def metric(rows, key, methods):
    complete = [r for r in rows if all(r[key][k] is not None for k in methods)]
    report = {
        "common": len(complete),
        "common_shards": len({r["shard"] for r in complete}),
        "available": {k: sum(r[key][k] is not None for r in rows) for k in METHODS},
        "summary": {},
        "comparisons": {},
    }
    if not complete:
        return report
    val = {k: np.array([r[key][k] for r in complete]) for k in methods}
    for method, values in val.items():
        report["summary"][method] = {
            k: float(np.percentile(values, q, method="linear"))
            for k, q in [("p05", 5), ("median", 50), ("p95", 95)]
        }
    for new, base in product(methods, methods):
        if METHODS.index(new) <= METHODS.index(base):
            continue
        diff = (val[new] - val[base]) * (1 if key == "correlation" else -1)
        report["comparisons"][new + "_vs_" + base] = {
            "wins": int((diff > 0).sum()),
            "losses": int((diff < 0).sum()),
            "ties": int((diff == 0).sum()),
            "median_paired_gain": float(np.median(diff)),
            "gain_in_medians": float(
                (np.median(val[new]) - np.median(val[base]))
                * (1 if key == "correlation" else -1)
            ),
        }
    return report


def summary(rows, fit):
    methods = [k for k in METHODS if fit[k + "_xyz"] is not None]

    def calc(cases):
        geo = metric(cases, "error", methods)
        return {
            "sites": len(cases),
            "geometry": geo,
            "texture": metric(cases, "correlation", methods),
            "match_failures": dict(
                Counter(
                    r["match"]["reason"] for r in cases if not r["match"]["reliable"]
                )
            ),
            "texture_counts": {
                k: dict(Counter(r["texture_status"][k] for r in cases)) for k in METHODS
            },
        }

    totals = calc(rows)
    return {
        "overall": totals,
        "methods": methods,
        "insufficient_matches": totals["geometry"]["common"] < 12
        or totals["geometry"]["common_shards"] < 2,
        "by_shard": {
            s: calc([r for r in rows if r["shard"] == s])
            for s in sorted({r["shard"] for r in rows})
        },
        "by_segment": {
            s: calc([r for r in rows if r["match"]["row"]["segment"] == s])
            for s in sorted({r["match"]["row"]["segment"] for r in rows})
        },
    }
