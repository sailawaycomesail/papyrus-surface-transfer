# SPDX-License-Identifier: MIT
"""New-block scores, with separate denominators and paired comparisons."""

from collections import Counter
import numpy as np

from local_eval import match
from shift_measure import METHODS, transfer

METRICS = ("error", "cube", "sheet")


def correlation(values):
    if isinstance(values, str):
        if values not in (
            "unsupported_source",
            "unsupported_target",
            "constant_source",
            "constant_target",
        ):
            raise ValueError("Unknown measurement issue")
        return None
    dot, a, b = values
    if not np.isfinite(values).all() or min(a, b) <= 0:
        raise ValueError("Invalid centered moments")
    result = dot / (a * b)
    if not np.isfinite(result) or abs(result) > 1.0000000001:
        raise ValueError("Invalid correlation")
    return result


def score_site(sample, index, row, evidence):
    if row["split"] != "fresh":
        raise ValueError("Wrong evaluation fold")
    peak = match(row, evidence["peak"])
    issues = {}
    errors = {}
    if peak["reliable"]:
        for method in METHODS:
            pred = transfer(sample, method, peak["old_xyz"])
            errors[method] = float(np.linalg.norm(pred - peak["new_xyz"]))
    else:
        issues["error"] = peak["reason"]
    out = {
        "index": index,
        "row": row,
        "shard": (np.array(row["ijk"]) // 16).tolist(),
        "error": errors,
    }
    for field in ["cube", "sheet"]:
        result = {k: correlation(evidence[field][k]) for k in METHODS}
        failed = {k: evidence[field][k] for k in METHODS if result[k] is None}
        if failed:
            issues[field] = failed
        out[field] = result if not failed else {}
    out["issues"] = issues
    return out


def metric_report(rows, metric):
    complete = [r for r in rows if r[metric]]
    report = {
        "measured": len(complete),
        "missing": [r["index"] for r in rows if not r[metric]],
    }
    if not complete:
        return report
    x = np.array([[r[metric][k] for k in METHODS] for r in complete])
    for name, f in [
        ("median", 0.5),
        ("p95" if metric == "error" else "p05", 0.95 if metric == "error" else 0.05),
    ]:
        report[name] = dict(
            zip(METHODS, np.quantile(x, f, axis=0).tolist(), strict=True)
        )
    gains = (x[:, 3:] - x[:, :3]) * (-1 if metric == "error" else 1)
    report["profile_against"] = {}
    for k, m in enumerate(METHODS[:3]):
        d = gains[:, k]
        report["profile_against"][m] = dict(
            wins=int((d > 0).sum()),
            ties=int((d == 0).sum()),
            losses=int((d < 0).sum()),
            median_gain=float(np.median(d)),
            worst_gain=float(d.min()),
            worst_index=complete[d.argmin()]["index"],
        )
    return report


def group(rows):
    return {"n": len(rows), **{k: metric_report(rows, k) for k in METRICS}}


def summarize(rows):
    reports = {"all": group(rows)}
    for field in ("group", "segment", "shard"):

        def name(r):
            if field == "shard":
                return "/".join(map(str, r["shard"]))
            return r["row"][field]

        counts = Counter(map(name, rows))
        reports[field] = {
            k: group([r for r in rows if name(r) == k]) for k in sorted(counts)
        }
    return reports


def evaluate(plan, evidence):
    if set(plan) != set(evidence):
        raise ValueError("Mismatched samples")
    sites = {}
    for sample, rows in plan.items():
        sites[sample] = [
            score_site(sample, i, r, e)
            for i, (r, e) in enumerate(zip(rows, evidence[sample], strict=True))
        ]
    return sites, {s: summarize(rows) for s, rows in sites.items()}
