"""Score the preselected validation windows, with paired common denominators.

Run --reference to recompute just the benchmark errors from pinned public
transforms. The default analysis uses archived distances and needs no network.
"""

import argparse
import json
from hashlib import sha256

import numpy as np
from expand_measure import public_reference
from field_test import OUT, PER_SEGMENT
from mesh import PAIRS, project
from selection import predictors
from transfer import mapping

EXTRA = ("PHerc0211", "PHerc1447")
SAMPLES = (*PAIRS, *EXTRA)


def read(sample):
    plan = OUT / (sample + "-plan.json")
    meta = json.loads(plan.read_text())
    obs = json.loads((OUT / (sample + "-ct.json")).read_text())
    if sha256(plan.read_bytes()).hexdigest() != obs["plan_sha256"]:
        raise ValueError("Plan mismatch")
    rows = obs["observations"]
    for a, b in zip(meta["sites"], rows, strict=True):
        if a["block_zyx"] != b["block_zyx"]:
            raise ValueError("Window order mismatch")
    x = np.array([p["block_zyx"][::-1] for p in rows]) * 64 + 31.5
    y = np.array([p["match_xyz"] for p in rows])
    return meta, rows, x, y


def reference_errors(sample, x, y, recompute):
    path = OUT / (sample + "-reference-errors.json")
    if recompute:
        ref = public_reference(sample)
        mat = np.linalg.inv(np.vstack([ref["transformation_matrix"], [0, 0, 0, 1]]))[:3]
        dist = np.linalg.norm(project(x, mat) - y, axis=1)
        if path.exists():
            np.testing.assert_allclose(
                dist, json.loads(path.read_text()), atol=1e-6, rtol=0
            )
        else:
            path.write_text(json.dumps(dist.tolist()) + "\n")
    return np.array(json.loads(path.read_text()))


def evaluate(sample, reference=False):
    meta, obs, x, y = read(sample)
    reg, name, f = mapping(sample)
    if name != meta["selection"]["method"]:
        raise ValueError("Selected method changed")
    methods = (
        predictors(reg)
        if sample in PAIRS
        else {"unchanged": lambda q: q, "affine": lambda q: project(q, reg["matrix"])}
    )
    errors = {k: np.linalg.norm(fn(x) - y, axis=1) for k, fn in methods.items()}
    if sample in EXTRA:
        errors["reference"] = reference_errors(sample, x, y, reference)
    errors["selected"] = np.linalg.norm(f(x) - y, axis=1)
    out = []
    for i, (site, row) in enumerate(zip(meta["sites"], obs)):
        t = dict(row["texture"])
        if sample in PAIRS:
            t["selected"] = t[name]
        out.append(
            dict(
                sample=sample,
                segment=site["segment"],
                inside=site["inside_fit_hull"],
                reliable=row["reliable"],
                boundary=row["boundary"],
                texture=t,
                errors={k: float(v[i]) for k, v in errors.items()},
            )
        )
    return out


def summary(items):
    n = len(items)
    good = [p for p in items if p["reliable"]]
    paired = [p for p in items if None not in p["texture"].values()]
    stats = dict(
        attempted=n,
        reliable=len(good),
        boundary=sum(p["boundary"] for p in items),
        texture_paired=len(paired),
        distances={},
        texture_ncc={},
    )
    if n == 0:
        return stats
    for name in items[0]["errors"]:
        if good:
            a = np.array([p["errors"][name] for p in good])
            b = np.array([p["errors"]["selected"] for p in good])
            stats["distances"][name] = dict(
                median=float(np.median(a)),
                p95=float(np.percentile(a, 95)),
                maximum=float(a.max()),
                within_one=int((a <= 1).sum()),
                over_two=int((a > 2).sum()),
                selected_lower=int((b < a - 1e-8).sum()),
            )
        if paired:
            a = np.array([p["texture"][name] for p in paired])
            b = np.array([p["texture"]["selected"] for p in paired])
            stats["texture_ncc"][name] = dict(
                median=float(np.median(a)),
                p05=float(np.percentile(a, 5)),
                selected_higher=int((b > a + 1e-8).sum()),
            )
    return stats


def by_segment(rows):
    groups = {}
    for p in rows:
        groups.setdefault(p["segment"], []).append(p)
    if not all(len(g) == PER_SEGMENT for g in groups.values()):
        raise ValueError("Unequal sampling")
    return {key: summary(group) for key, group in groups.items()}


def report(rows):
    return dict(
        overall=summary(rows),
        inside=summary([p for p in rows if p["inside"]]),
        outside=summary([p for p in rows if not p["inside"]]),
        segments=by_segment(rows),
    )


def compare(rows, baseline):
    """Resample segments within each scan. Never bootstrap individual pixels."""
    groups = [
        by_segment([r for r in rows if r["sample"] == s])
        for s in sorted({r["sample"] for r in rows})
    ]
    rng = np.random.default_rng(81027)
    diffs = []
    samples = []
    for group in groups:
        differences = np.array(
            [
                r["distances"][baseline]["median"]
                - r["distances"]["selected"]["median"]
                for r in group.values()
                if r["reliable"]
            ]
        )
        if not len(differences):
            continue
        diffs.extend(differences.tolist())
        samples.append(
            rng.choice(differences, size=(5000, len(differences)), replace=True)
        )
    x = np.array(diffs)
    return dict(
        baseline=baseline,
        improved=int((x > 1e-8).sum()),
        tied=int((abs(x) <= 1e-8).sum()),
        worse=int((x < -1e-8).sum()),
        measurable_segments=len(x),
        mean_of_paired_segment_median_reductions=float(x.mean()),
        resampled_segment_means_p025_p975=np.percentile(
            np.column_stack(samples).mean(1), [2.5, 97.5]
        ).tolist(),
    )


def all_results(reference=False):
    data = {s: evaluate(s, reference) for s in SAMPLES}
    out = {"samples": {s: report(rows) for s, rows in data.items()}}
    for label, samples, baselines in [
        ("original_three", PAIRS, ["axial", "affine"]),
        ("additional_two", EXTRA, ["reference", "affine"]),
    ]:
        rows = [p for s in samples for p in data[s]]
        out[label] = dict(
            overall=summary(rows), segments=[compare(rows, b) for b in baselines]
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", action="store_true")
    d = all_results(p.parse_args().reference)
    (OUT / "summary.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    for name, r in [*d["samples"].items(), *list(d.items())[1:]]:
        m = r["overall"]
        print(
            name,
            m["reliable"],
            "/",
            m["attempted"],
            {k: round(v["median"], 4) for k, v in m["distances"].items()},
            m["texture_paired"],
            {k: round(v["median"], 4) for k, v in m["texture_ncc"].items()},
        )
