"""Audit expansion results with Villa's own schema, transform loader and evaluator.

Run with --pipeline /path/to/villa/foundation/volume-registration/pipeline
to compare the included transform files against a trusted Villa checkout.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from expand_models import OUTPUT, SOURCES, apply_transform, save
from expand_texture import summary as texture_summary
from register import stats
from scipy.spatial import Delaunay

VILLA_COMMIT = "54e1f07ad8097953035351f4b1db834ee1d59c99"


def check_villa(sample, report):
    from volreg.cores.deformable import correction_from_json, fit_correction
    from volreg.cores.transform_io import read_transform_json

    data = {}
    x = np.asarray([p["old_xyz"] for p in report["points"]])
    y = np.asarray([p["new_xyz"] for p in report["points"]])
    for kind in ("affine", "selected"):
        path = OUTPUT / "transforms" / f"{sample}-{kind}.json"
        doc = json.loads(path.read_text())
        a, fixed, moving = read_transform_json(str(path))
        refit_delta = None
        if "deformation" in doc:
            warp = correction_from_json(a[:3], doc["deformation"])
            check = fit_correction(
                fixed,
                moving,
                a[:3],
                doc["deformation"]["regularisation"],
                with_inverse=True,
            )
            refit_delta = float(
                np.linalg.norm(check.apply(x) - warp.apply(x), axis=1).max()
            )
            if (
                refit_delta > 1e-8
                or abs(
                    3 * check.spline.edf - doc["deformation"]["effective_parameters"]
                )
                > 1e-8
            ):
                raise ValueError("Villa spline refit differs from export")
            fwd = warp.apply(x)
            rev = warp.inverted().apply(y)
            if (
                abs(
                    warp.round_trip_error()
                    - doc["deformation"]["inverse"]["round_trip_max"]
                )
                > 1.0e-8
            ):
                raise ValueError("Round-trip statistic mismatch")
        else:
            fwd = (a @ np.column_stack([x, np.ones(len(x))]).T).T[:, :3]
            rev = (np.linalg.inv(a) @ np.column_stack([y, np.ones(len(y))]).T).T[:, :3]
        d1 = np.linalg.norm(fwd - apply_transform(doc, x), axis=1)
        d2 = np.linalg.norm(rev - apply_transform(doc, y, reverse=True), axis=1)
        data[kind] = {
            "max_forward_difference": float(d1.max()),
            "max_reverse_difference": float(d2.max()),
            "locations": len(x),
            "max_smooth_refit_difference": refit_delta,
        }
        if max(d1.max(), d2.max()) > 1.0e-8:
            raise ValueError(f"Villa interpretation mismatch in {path}")
    return data


def distance_bounds(document, *, reverse=False):
    """Bound how far apart two mapped points can be, globally in real arithmetic.

    Each distance-to-control function is 1-Lipschitz before scale normalization.
    Sum its vector coefficients' Euclidean norms, then add the operator norm of
    the polynomial correction. Translation drops out of differences.
    """
    linear = np.asarray(document["transformation_matrix"])[:, :3]
    field = document.get("deformation")
    if reverse:
        linear = np.linalg.inv(linear)
        field = field["inverse"] if field else None
    singular = np.linalg.svd(linear, compute_uv=False)
    bend = 0.0
    if field:
        weights = np.asarray(field["weights"])
        polynomial = np.asarray(field["affine"])[1:]
        bend = (
            np.linalg.norm(weights, axis=1).sum() + np.linalg.norm(polynomial, ord=2)
        ) / field["scale"]
    return {
        "affine_determinant": float(np.linalg.det(linear)),
        "correction_lipschitz_upper": float(bend),
        "distance_ratio_lower": float(singular.min() - bend),
        "distance_ratio_upper": float(singular.max() + bend),
    }


def aggregate():
    pts = []
    all_images = []
    inside, outside = [], []
    scans = {}
    for sample in SOURCES:
        report = json.loads((OUTPUT / f"{sample}.json").read_text())
        texture = json.loads((OUTPUT / "texture" / f"{sample}.json").read_text())
        tests = [p for p in report["points"] if p["split"] == "test" and p["reliable"]]
        pts.extend(tests)
        train = np.asarray(
            [p["old_xyz"] for p in report["points"] if p["used_for_fit"]]
        )
        held = np.asarray([p["old_xyz"] for p in tests])
        supported = Delaunay(train).find_simplex(held) >= 0
        inside.extend(p for p, yes in zip(tests, supported) if yes)
        outside.extend(p for p, yes in zip(tests, supported) if not yes)
        all_images.extend(texture["sites"])
        document = json.loads(
            (OUTPUT / "transforms" / f"{sample}-selected.json").read_text()
        )
        scans[sample] = {
            "fit": report["selected_model"],
            "training_z_range": [float(train[:, 2].min()), float(train[:, 2].max())],
            "fraction_source_height_spanned": float(
                np.ptp(train[:, 2]) / report["source_shape_zyx"][0]
            ),
            "n_heldout_outside_fit_hull": int((~supported).sum()),
            "forward_bounds": distance_bounds(document),
            "reverse_bounds": distance_bounds(document, reverse=True),
            "test": report["test"],
            "reliable_training": report["train_reliable"],
            "used_training": report["train_used"],
            "attempted_test": report["test_total"],
            "texture": texture["summary"],
            "heldout_heights": {},
        }
        for z in sorted({p["old_xyz"][2] for p in tests}):
            at_height = [p for p in tests if p["old_xyz"][2] == z]
            scans[sample]["heldout_heights"][str(z)] = {
                key: float(np.median([p["errors"][key] for p in at_height]))
                for key in ["published", "affine", "selected"]
            }
    fields = ["identity", "axial", "published", "affine", "smooth", "selected"]
    pooled = {k: stats(np.array([p["errors"][k] for p in pts])) for k in fields}
    p = np.array([v["test"]["published"]["median"] for v in scans.values()])
    q = np.array([v["test"]["selected"]["median"] for v in scans.values()])
    texture = texture_summary(all_images)
    heights = [h for v in scans.values() for h in v["heldout_heights"].values()]
    return {
        "pooled": pooled,
        "support": {
            key: {
                method: stats(np.array([p["errors"][method] for p in group]))
                for method in ["published", "selected"]
            }
            for key, group in [("inside_hull", inside), ("outside_hull", outside)]
        },
        "n_selected_lower": sum(
            row["errors"]["selected"] < row["errors"]["published"] for row in pts
        ),
        "n_heights_lower": sum(h["selected"] < h["published"] for h in heights),
        "n_heights": len(heights),
        "n_scans_lower": int(np.sum(q < p)),
        "n_scans_p95_lower": sum(
            v["test"]["selected"]["p95"] < v["test"]["published"]["p95"]
            for v in scans.values()
        ),
        "n_scans_texture_higher": sum(
            v["texture"]["median_ncc"]["selected"]
            > v["texture"]["median_ncc"]["published"]
            for v in scans.values()
        ),
        "mean_of_scan_medians": {
            "published": float(p.mean()),
            "selected": float(q.mean()),
        },
        "texture": texture,
        "scans": scans,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pipeline", type=Path, help="Optional trusted Villa pipeline directory"
    )
    args = parser.parse_args()
    if args.pipeline:
        sys.path.insert(0, str(args.pipeline.resolve()))
        checks = {
            s: check_villa(s, json.loads((OUTPUT / f"{s}.json").read_text()))
            for s in SOURCES
        }
        save(
            OUTPUT / "villa_check.json",
            {
                "reference_commit": VILLA_COMMIT,
                "tested_schema": "1.1.0 and 1.3.0",
                "results": checks,
            },
        )
        print(
            "Villa loader accepted all 20 exports. Forward and reverse coordinate checks passed."
        )
    report = aggregate()
    save(OUTPUT / "summary.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "scans"}, indent=2))
