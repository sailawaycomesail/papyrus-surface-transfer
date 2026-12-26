# SPDX-License-Identifier: MIT
"""Post hoc numerical comparison on all ten archived PHerc0343P edits. No CT sampling."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import fieldmap_examples as examples
import fieldmap_geometry as geom
import fieldmap_return as ret
import fine_back
import fine_projection as fine
import numpy as np
from field_return import require

ROOT = geom.ROOT
REFERENCE = ROOT / "compare.json"
METHODS = ("pitch", "linear", "jacobian", "nonlinear")
MEASURES = ("stored", "raw", "cycle")
TIE = 1e-10


def jacobian(points, model):
    """Output-by-input derivative of the complete directed r2 transform."""
    b = model["deformation"]
    require(b["kernel"] == "-r", "Expected negative radial kernel")
    vec = np.asarray(points, float)[:, None, :] - np.asarray(b["control_points"], float)
    lengths = np.linalg.norm(vec, axis=-1)
    direction = np.full_like(vec, np.nan)
    ok = lengths > 0
    direction[ok] = vec[ok] / lengths[ok, None]
    residual = np.asarray(b["affine"], float)[1:].T - np.einsum(
        "kc,nkr->ncr", np.asarray(b["weights"], float), direction
    )
    return (
        np.asarray(model["transformation_matrix"], float)[:, :3] + residual / b["scale"]
    )


def proposals(x, delta, model):
    """Each proposal starts from exactly the same historical controls."""
    linear = np.asarray(model["transformation_matrix"], float)[:, :3]
    jac = jacobian(x, model)
    result = {"pitch": x + delta * (2.215 / 8.64)}
    for key, matrices in [
        ("linear", np.broadcast_to(linear, jac.shape)),
        ("jacobian", jac),
    ]:
        pred = np.full_like(x, np.nan)
        for i, m in enumerate(matrices):
            if not np.isfinite(m).all():
                continue
            try:
                pred[i] = x[i] + np.linalg.solve(m, delta[i])
            except np.linalg.LinAlgError:
                continue
        result[key] = pred
    result["nonlinear"], _ = geom.precise_historical(x, delta, model)
    return result


def errors(x, delta, goal, pred, model):
    """Raw and stored forward-displacement error, then final float32 cycle error."""
    rounded = pred.astype("<f4").astype(float)
    ok = np.ones(len(x), dtype=bool)
    for p in (pred, rounded):
        ok &= (
            np.isfinite(p).all(1)
            & (p >= 0).all(1)
            & (p < geom.DIMS["historical"]).all(1)
        )
    losses = ok & (rounded == x).all(1)
    out = np.full((len(x), len(MEASURES)), np.nan)
    if ok.any():
        base = fine.forward(x[ok], model)
        pos = fine.forward(rounded[ok], model)
        pre = fine.forward(pred[ok], model)
        gaps = [
            pos - base - delta[ok],
            pre - base - delta[ok],
            pos.astype("<f4").astype(float) - goal[ok],
        ]
        out[ok] = np.stack([np.linalg.norm(d, axis=1) for d in gaps], axis=1)
    return out, losses


def metrics(score, lost, identical):
    """Pair each alternative to nonlinear control by control. Wins favor the alternative."""
    data = {}
    for j, name in enumerate(METHODS):
        a = score[:, j]
        ok = np.isfinite(a).all(1)
        item = {
            "n": len(a),
            "same_xyz_as_nonlinear": int(identical[:, j].sum()),
            "invalid": int((~ok).sum()),
            "lost": int(lost[:, j].sum()),
            "cycles_over_limit": int((a[:, 2] > fine_back.TOLERANCE).sum()),
        }
        for col, measure in enumerate(MEASURES):
            v = a[ok, col]
            if len(v) == 0:
                item[measure] = None
                continue
            diff = v - score[ok, -1, col]
            summary = {
                "median": float(np.median(v)),
                "mean": float(np.mean(v)),
                "p95": float(np.percentile(v, 95)),
                "maximum": float(np.max(v)),
            }
            if name != "nonlinear":
                summary["wins_ties_losses"] = [
                    int(np.sum(cond))
                    for cond in (diff < -TIE, np.abs(diff) <= TIE, diff > TIE)
                ]
            item[measure] = summary
        data[name] = item
    return data


def measure(folder, path, segment, trial):
    pin = trial["field_sha256"]
    pushes = int(path.stem.split("-")[1])
    case = trial["cases"][str(pushes)]
    outputs = ret.compute(folder, path, ROOT, pin, "profile", include_rim=True)
    g = geom.geometry(ROOT, segment)
    orig_fine, old = g.original["fine"], g.original["historical"]
    moved, report, *_ = outputs["fine"]
    control_hashes = case["controls_sha256"]
    require(
        control_hashes["store"]
        == control_hashes["stroke"]
        == report["local_edit"]["edit_xyz_sha256"],
        "Export differs from archived store",
    )
    require(trial["center"] == report["center_rc"], "Unexpected center")
    for role in ("fine", "historical"):
        hashes = case["returned_xyz"]
        require(
            hashes["profile"][role]
            == hashes["axial"][role]
            == report["frames"][role]["xyz_sha256"],
            "Mismatched stored production geometry",
        )
    changed = (moved != orig_fine).any(-1)
    rc = np.argwhere(changed)
    require(len(rc) == report["changed"] and len(rc) > 0, "Unexpected moved controls")
    x = old[changed].astype(float)
    start = orig_fine[changed].astype(float)
    goal = moved[changed].astype(float)
    delta = goal - start
    require(
        np.array_equal(fine.forward(x, g.t).astype("<f4"), start),
        "Different historical reference",
    )
    predictions = proposals(x, delta, g.t)
    stored = outputs["historical"][0]
    require(np.array_equal((stored != old).any(-1), changed), "Different changed set")
    require(
        np.array_equal(predictions["nonlinear"].astype("<f4"), stored[changed]),
        "Production inverse differs",
    )
    matrices, failures = zip(
        *(errors(x, delta, goal, predictions[k], g.t) for k in METHODS)
    )
    scores = np.stack(matrices, axis=1)
    present = np.stack(failures, axis=1)
    require(np.isfinite(scores[:, -1]).all(), "Nonfinite production prediction")
    require(
        np.max(scores[:, -1, 2])
        == report["checks"]["max_historical_cycle_fine_voxels"],
        "Inconsistent cycle",
    )
    identical = np.stack(
        [(predictions[k].astype("<f4") == stored[changed]).all(1) for k in METHODS],
        axis=1,
    )
    # Single-coordinate step sizes give context, not an error threshold.
    spacing = {}
    for key, coords in (("historical", x), ("fine", goal)):
        steps = np.spacing(coords.astype("<f4"))
        spacing[key] = [float(steps.min()), float(steps.max())]
    item = {
        "segment": segment,
        "center_rc": report["center_rc"],
        "pushes": pushes,
        "spacing": spacing,
        "moved": len(rc),
        "max_requested": float(np.linalg.norm(delta, axis=1).max()),
        "field_sha256": pin,
        "edit_xyz_sha256": report["local_edit"]["edit_xyz_sha256"],
        "historical_xyz_sha256": report["frames"]["historical"]["xyz_sha256"],
        "results": metrics(scores, present, identical),
    }
    return item, scores, present, x, identical


def run():
    book = examples.manifest()
    records = []
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        trials = examples.unpack(root)
        require(sorted(trials) == list(geom.SEGMENTS), "Incomplete set of segments")
        for segment in geom.SEGMENTS:
            folder = root / segment
            expected = [1, 32, 48] if segment == examples.FIRST else [1]
            files = sorted(folder.glob("push-*.tifxyz"))
            require(
                [p.name for p in files] == [f"push-{v}.tifxyz" for v in expected]
                and set(trials[segment]["cases"]) == set(map(str, expected)),
                "Missing or extra trial",
            )
            records.extend(measure(folder, p, segment, trials[segment]) for p in files)
    out = {
        "format": "fieldmap-inverse-1",
        "units": "fine voxels",
        "tolerance": fine_back.TOLERANCE,
        "tie": TIE,
        "examples_sha256": book["zip_sha256"],
        "transform_sha256": geom.PINS["transform"]["sha256"],
        "credit": "Vesuvius Challenge and contributors, CC BY-NC 4.0. Post hoc engineering test by OpenAI Codex agents.",
        "events": [r[0] for r in records],
    }
    for key, chosen in (
        ("all", records),
        ("one_push", [r for r in records if r[0]["pushes"] == 1]),
    ):
        _, arrays, losses, points, identical = zip(*chosen)
        data = np.concatenate(arrays)
        out[key] = {
            "events": len(chosen),
            "observations": len(data),
            "unique_xyz": len(np.unique(np.concatenate(points), axis=0)),
            "results": metrics(data, np.concatenate(losses), np.concatenate(identical)),
        }
    return out


def compare(actual, expected, at="results"):
    """Require exact records and counts. Allow small roundoff in the reported errors."""
    require(type(actual) is type(expected), f"Wrong value type at {at}")
    if isinstance(actual, dict):
        require(actual.keys() == expected.keys(), f"Different keys at {at}")
        for k, v in actual.items():
            compare(v, expected[k], f"{at}/{k}")
    elif isinstance(actual, list):
        require(len(actual) == len(expected), f"Different lengths at {at}")
        for j, v in enumerate(actual):
            compare(v, expected[j], f"{at}/{j}")
    elif isinstance(actual, float):
        require(abs(actual - expected) <= 1e-11, f"Numerical difference at {at}")
    else:
        require(actual == expected, f"Different value at {at}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--verify", action="store_true", help="Reproduce the shipped comparison offline"
    )
    group.add_argument("--output", type=Path, help="Write a new JSON result")
    args = parser.parse_args()
    try:
        data = run()
        if args.verify:
            compare(data, json.loads(REFERENCE.read_bytes()))
        else:
            raw = json.dumps(data, indent=2, sort_keys=True, allow_nan=False)
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(raw + "\n")
    except (OSError, ValueError, TypeError, KeyError, IndexError, BadZipFile) as e:
        parser.error(str(e))
    print(
        json.dumps(
            {"verified": args.verify, "all": data["all"]},
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
