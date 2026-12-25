"""Cross-validated Villa transforms and independent comparisons for the ten pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from expand_measure import EXCLUSION, OUTPUT, SOURCES, public_reference
from register import fit_affine, stats
from scipy.spatial.distance import cdist

# Fixed before scoring any test centers. Training-only grouped cross-validation.
PENALTIES = (0.003, 0.03, 0.3, 3.0)
MIN_RELATIVE_GAIN = 0.05


def project(x, matrix):
    a = np.asarray(matrix)
    return np.asarray(x) @ a[:, :3].T + a[:, 3]


def inverse(matrix):
    return np.linalg.inv(np.vstack((matrix, [0, 0, 0, 1])))[:3]


def warp_fit(x, residual, penalty, with_df=False):
    """A regularized 3-D biharmonic displacement, in Villa's normalized XYZ basis."""
    center = x.mean(axis=0)
    scale = np.linalg.norm(x - center, axis=1).max()
    u = (x - center) / scale
    basis = np.column_stack((np.ones(len(u)), u))
    gram = -cdist(u, u)
    gram.flat[:: len(x) + 1] += penalty
    system = np.block([[gram, basis], [basis.T, np.zeros((4, 4))]])
    coef = np.linalg.solve(system, np.vstack((residual, np.zeros((4, 3)))))
    record = {
        "centre": center.tolist(),
        "scale": float(scale),
        "control_points": x.tolist(),
        "weights": coef[:-4].tolist(),
        "affine": coef[-4:].tolist(),
    }

    if with_df:
        # Trace of the smoother H = I - penalty * inv(system)[:n, :n],
        # summed across independent output coordinates. Required by Villa's loader.
        record["effective_parameters"] = float(
            3 * (len(x) - penalty * np.trace(np.linalg.inv(system)[:-4, :-4]))
        )
    return record


def apply_transform(document, xyz, *, reverse=False):
    """Apply an exported affine or Villa 1.3.0 deformation to arbitrary (...,3) XYZ."""
    points = np.asarray(xyz, dtype=float)
    if points.ndim == 0 or points.shape[-1] != 3:
        raise ValueError("Expected (...,3) XYZ")
    x = points.reshape(-1, 3)
    a = np.asarray(document["transformation_matrix"], dtype=float)
    y = project(x, inverse(a) if reverse else a)
    field = document.get("deformation")
    if field:
        if field["model"] != "thin-plate-spline" or field["kernel"] != "-r":
            raise ValueError("Only Villa 3D biharmonic displacements are supported")
        if reverse:
            field = field["inverse"]
        mean = np.asarray(field["centre"])
        scale = field["scale"]
        knots = (np.asarray(field["control_points"]) - mean) / scale
        weights = np.asarray(field["weights"])
        linear = np.asarray(field["affine"])
        for start in range(0, len(x), 8192):
            block = slice(start, start + 8192)
            u = (x[block] - mean) / scale
            y[block] += linear[0] + u @ linear[1:] - cdist(u, knots) @ weights
    return y.reshape(points.shape)


def make_doc(x, y, matrix, penalty=None, *, with_inverse=False):
    doc = {
        "schema_version": "1.1.0",
        "transformation_matrix": matrix.tolist(),
        "moving_landmarks": x.tolist(),
        "fixed_landmarks": y.tolist(),
    }
    if penalty is None:
        return doc
    doc["schema_version"] = "1.3.0" if with_inverse else "1.2.0"
    fwd = warp_fit(x, y - project(x, matrix), penalty, with_df=True)
    fwd.update(model="thin-plate-spline", kernel="-r", regularisation=penalty)
    doc["deformation"] = fwd
    if with_inverse:
        backward = warp_fit(y, x - project(y, inverse(matrix)), penalty)
        fwd["inverse"] = backward
        mapped = apply_transform(doc, x)
        mid = (mapped.min(0) + mapped.max(0)) / 2
        extent = np.ptp(mapped, axis=0) * 0.75
        grid = np.stack(
            np.meshgrid(*np.linspace(mid - extent, mid + extent, 9).T, indexing="ij"),
            axis=-1,
        ).reshape(-1, 3)
        rounded = apply_transform(doc, apply_transform(doc, grid, reverse=True))
        backward["round_trip_max"] = float(np.abs(rounded - grid).max())
    return doc


def fit(x, y):
    basis = np.column_stack((x, np.ones(len(x))))
    a, keep = fit_affine(basis, y, np.ones(len(x), bool))
    return a.T, keep


def grouped_cv(x, y):
    """Remove a complete source height on every fold, then refit and retrim."""
    scores = {p: np.zeros(len(x)) for p in (None, *PENALTIES)}
    for z in np.unique(x[:, 2]):
        test = x[:, 2] == z
        tx, ty = x[~test], y[~test]
        a, kept = fit(tx, ty)
        for penalty, errors in scores.items():
            doc = make_doc(tx[kept], ty[kept], a, penalty)
            errors[test] = np.linalg.norm(
                apply_transform(doc, x[test]) - y[test], axis=1
            )
    cv = []
    for p, values in scores.items():
        p90 = float(np.percentile(values, 90))
        score = float(np.median(values) + 0.25 * p90)
        cv.append({"penalty": p, "score": score, "p90": p90, **stats(values)})
    best = min(cv[1:], key=lambda r: r["score"])
    select = best["score"] < (1 - MIN_RELATIVE_GAIN) * cv[0]["score"]
    return cv, best["penalty"], select


def fit_and_select(train_x, train_y):
    cv, penalty, use_smooth = grouped_cv(train_x, train_y)
    m, kept = fit(train_x, train_y)
    x, y = train_x[kept], train_y[kept]
    affine = make_doc(x, y, m)
    smooth = make_doc(x, y, m, penalty, with_inverse=True)
    return cv, kept, affine, smooth, ("smooth" if use_smooth else "affine")


def assess(sample, report, ref):
    source = SOURCES[sample]
    for field in ("old_id", "new_id"):
        if report[field] != source[field]:
            raise ValueError("Mismatched source volume")
    pts = report["points"]
    x = np.asarray([p["old_xyz"] for p in pts])
    y = np.asarray([p["new_xyz"] for p in pts])
    train = np.asarray([p["split"] == "train" and p["reliable"] for p in pts])
    test = np.asarray([p["split"] == "test" and p["reliable"] for p in pts])
    if train.sum() < 40 or test.sum() < 20 or len(np.unique(x[train, 2])) < 10:
        raise ValueError("Insufficient support for the scan pair")
    if np.abs(x[train, 2, None] - x[test, 2]).min() < 192:
        raise ValueError("Train/test search windows could overlap")
    nearest = cdist(x, ref["fixed_landmarks"]).min(axis=1)
    if nearest.min() <= EXCLUSION:
        raise ValueError("Archive overlaps published landmarks")
    cv, train_keep, affine, smooth, selected = fit_and_select(x[train], y[train])
    used = train.copy()
    used[train] = train_keep
    docs = {"affine": affine, "smooth": smooth}
    # The published fit is new to old, whereas every comparison here predicts new XYZ.
    published = inverse(ref["transformation_matrix"])
    if not ref["fixed_volume"].startswith(report["old_id"] + "-"):
        raise ValueError("Unexpected comparison direction")
    z = np.column_stack((x[:, 2], np.ones(len(x))))
    zfit = np.linalg.lstsq(z[train], y[train, 2], rcond=None)[0]
    xy = (y[train, :2] - x[train, :2]).mean(0)
    predictors = {
        "identity": x,
        "axial": np.column_stack((x[:, :2] + xy, z @ zfit)),
        "published": project(x, published),
        "affine": apply_transform(affine, x),
        "smooth": apply_transform(smooth, x),
    }
    predictors["selected"] = predictors[selected]
    errors = {key: np.linalg.norm(pred - y, axis=1) for key, pred in predictors.items()}
    for name, doc in docs.items():
        doc["fixed_volume"] = report["new_id"]
        doc["fit"] = {
            "method": "landmark-fit",
            "model": name,
            "selection": "training-height-cv",
            "landmark_pairs": int(used.sum()),
            "in_sample_rms": stats(errors[name][used])["rms"],
            "held_out_rms": stats(errors[name][test])["rms"],
        }
    for i, pt in enumerate(pts):
        pt["used_for_fit"] = bool(used[i])
        pt["distance_to_published_landmark"] = float(nearest[i])
        pt["errors"] = {name: float(e[i]) for name, e in errors.items()}
    report.update(
        matrix=affine["transformation_matrix"],
        selected_model=selected,
        best_smooth_penalty=smooth["deformation"]["regularisation"],
        training_height_cv=cv,
        training_heights=len(np.unique(x[train, 2])),
        test_heights=len(np.unique(x[test, 2])),
        train_reliable=int(train.sum()),
        train_used=int(used.sum()),
        test_reliable=int(test.sum()),
        test_total=sum(p["split"] == "test" for p in pts),
        test={name: stats(values[test]) for name, values in errors.items()},
        selected_beats_published=int(
            np.sum(errors["selected"][test] < errors["published"][test])
        ),
        comparison_sha256=source["comparison_sha256"],
        min_distance_to_published_landmark=float(nearest.min()),
        convention="old to new, native XYZ voxel centers",
    )
    return report, {"affine": affine, "selected": docs[selected]}


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def process(sample, validator=None):
    path = OUTPUT / "measurements" / f"{sample}.json"
    archive = OUTPUT / f"{sample}.json"
    report, docs = assess(
        sample,
        json.loads((path if path.exists() else archive).read_text()),
        public_reference(sample),
    )
    for name, doc in docs.items():
        if validator is not None:
            validator.validate(doc)
        save(OUTPUT / "transforms" / f"{sample}-{name}.json", doc)
    save(archive, report)
    print(
        sample,
        report["selected_model"],
        report["train_used"],
        report["test_reliable"],
        {k: round(v["median"], 3) for k, v in report["test"].items()},
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", nargs="*")
    parser.add_argument("--schema", type=Path)
    args = parser.parse_args()
    check = None
    if args.schema:
        from jsonschema import Draft7Validator

        check = Draft7Validator(json.loads(args.schema.read_text()))
    for name in args.samples or SOURCES:
        process(name, check)
