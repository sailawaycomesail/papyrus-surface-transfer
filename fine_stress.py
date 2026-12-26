# SPDX-License-Identifier: MIT
"""Numerically stress the PHerc0343P inverse on a fixed roster of local motions."""

import argparse
import json
from collections import Counter
from itertools import product
from pathlib import Path
from zipfile import BadZipFile

import field_return as field
import fine_back
import fine_projection as fine
import numpy as np
import shift_return
from field_return import require
from local_source import digest, grid, load
from scipy.linalg import cho_factor, cho_solve

RESULT = Path(__file__).resolve().parent / "results/fine_field/stress.json"
MAGNITUDES = (0.0001, 0.0005, 0.001, 0.01, 0.05, 0.2, 1.0, 3.99, 4.0)
UNIT = np.array([v for v in product((-1, 0, 1), repeat=3) if any(v)], dtype=float)
UNIT /= np.linalg.norm(UNIT, axis=1)[:, None]
METHODS = ("axial", "profile")
PATCH = np.s_[83:88, 73:78]
INVERSE_LIMIT = 1.1e-9


def refusal(stages):
    """First failing check in a whole-field trial, with its implicated points."""
    for stage, message, bad in stages:
        if bad.any():
            return {"stage": stage, "status": message, "points": int(bad.sum())}
    return None


def _equal(a, b):
    return np.all(a == b, axis=-1)


def _long(a, b, limit):
    return np.linalg.norm(a.astype(float) - b, axis=-1) > limit


def peak(a):
    return float(np.linalg.norm(a, axis=-1).max(initial=0))


def directions():
    """Every site sees all 26 signed directions once per magnitude."""
    return UNIT[(np.arange(26)[:, None] + np.arange(25)) % 26]


def radial_model(t):
    """Independent r2 and analytic Jacobian in the original XYZ coordinates."""
    m = np.asarray(t["transformation_matrix"], float)
    b = t["deformation"]
    c = np.asarray(b["control_points"], float)
    a = np.asarray(b["affine"], float)
    weight = np.asarray(b["weights"], float) / b["scale"]
    matrix = m[:, :3] + a[1:].T / b["scale"]
    intercept = m[:, 3] + a[0] - np.asarray(b["centre"]) @ a[1:] / b["scale"]

    def evaluate(x):
        v = np.asarray(x, float)[:, None, :] - c
        r = np.linalg.norm(v, axis=2)
        require((r > 0).all(), "The radial Jacobian is undefined at a knot")
        jac = matrix - np.einsum("pkj,ki->pij", v / r[..., None], weight)
        return x @ matrix.T + intercept - r @ weight, jac

    return evaluate


def december_model(method):
    """Independent reconstruction using centered QR and a Cholesky ridge fit."""
    record = load("training")[fine.SAMPLE]
    if method == "axial":
        m = np.asarray(record["fit"]["axial_xyz"], float)

        def axial(x):
            return x @ m[:3, :3].T + m[:3, 3], np.broadcast_to(
                m[:3, :3], (len(x), 3, 3)
            )

        return axial
    require(method == "profile", "Unknown placement")
    rows = [record["rows"][i] for i in record["fit"]["kept_indices"]]
    x, y = [np.asarray([r[k] for r in rows], float) for k in ("old_xyz", "new_xyz")]
    x0, y0 = x.mean(0), y.mean(0)
    q, r = np.linalg.qr(x - x0)
    linear = np.linalg.solve(r, q.T @ (y - y0))
    widths = np.array([768.0, 768.0, 192.0])

    def kernel(v):
        return np.exp(-0.5 * np.sum((v / widths) ** 2, axis=2))

    gram = kernel(x[:, None, :] - x) + np.eye(len(x)) * 0.25
    weights = cho_solve(cho_factor(gram), y - y0 - (x - x0) @ linear)

    def profile(p):
        v = p[:, None, :] - x
        k = kernel(v)
        jac = linear.T - np.einsum("pk,pkj,ki->pij", k, v / (widths**2), weights)
        return (p - x0) @ linear + y0 + k @ weights, jac

    return profile


def newton(model, x, delta):
    """Solve the displacement equation without the production fixed-point loop."""
    x = np.asarray(x, float)
    target = model(x)[0] + delta
    z = x.copy()
    for _ in range(12):
        value, jac = model(z)
        err = value - target
        if peak(err) <= 1e-11:
            return z
        z -= np.linalg.solve(jac, err[..., None])[..., 0]
    raise ValueError("Newton oracle did not converge")


def _rounded(model, x):
    return model(x.astype(float))[0].astype("<f4")


def _patch(x):
    return x[PATCH].reshape(25, 3)


def _audit_inverse(model, x, delta, t):
    oracle = newton(model, x, delta)
    pos, _ = fine_back.solve(x, delta, t)
    error = peak(pos - oracle)
    require(error <= INVERSE_LIMIT, "Inverse differs from Newton solution")
    return oracle, error


def _directions_check(model, old, t):
    """Generate exact known targets independently of fine-edit storage."""
    x = np.tile(_patch(old).astype(float), (26, 1))
    start = model(x)[0]
    worst = 0.0
    total = 0
    for m in MAGNITUDES:
        known = x + directions().reshape(-1, 3) * (m / 4)
        delta = model(known)[0] - start
        actual, _ = fine_back.solve(x, delta, t)
        worst = max(worst, peak(actual - known))
        total += len(x)
    require(worst <= INVERSE_LIMIT, "Known historical displacement not recovered")
    return {"cases": total, "max_error_historical_voxels": round(worst, 11)}


def _oracle(x, target, base, parent, t, radial, dec):
    """Independent solutions for both cycles. Quantize after every stored grid."""
    xyz = x.astype(float)
    pos, error = _audit_inverse(radial, xyz, target.astype(float) - base, t)
    history = pos.astype("<f4")
    first = _rounded(radial, history)
    december = _rounded(dec, history)
    reverse = newton(dec, xyz, december.astype(float) - parent)
    second = _rounded(radial, reverse.astype("<f4"))
    return history, december, first, second, error, reverse


def _check_group(base, edited, method, t, old, parent, radial, dec):
    goal = _patch(edited)
    hist, winter, first, second, err, reverse = _oracle(
        _patch(old), goal, _patch(base), _patch(parent), t, radial, dec
    )
    first_loss = refusal(
        (
            (
                "historical_storage",
                "Motion lost in historical coordinates",
                _equal(hist, _patch(old)),
            ),
            (
                "historical_cycle_storage",
                "Changed control lost at storage",
                _equal(first, _patch(base)),
            ),
            (
                "historical_cycle_limit",
                "Historical round trip exceeds tolerance",
                _long(first, goal, fine_back.TOLERANCE),
            ),
            (
                "december_storage",
                "Motion lost in December coordinates",
                _equal(winter, _patch(parent)),
            ),
            (
                "december_inverse_storage",
                "Motion lost at historical storage precision",
                _equal(reverse.astype("<f4"), _patch(old)),
            ),
            (
                "full_cycle_storage",
                "Changed control lost at storage",
                _equal(second, _patch(base)),
            ),
            (
                "full_cycle_limit",
                "Full round trip exceeds tolerance",
                _long(second, goal, fine_back.TOLERANCE),
            ),
        )
    )
    try:
        frames, checks = fine_back.project(base, edited, method, t)
    except ValueError as exc:
        if first_loss is None or first_loss["status"] != str(exc):
            raise
        return first_loss
    require(first_loss is None, "Projection accepted a predicted storage failure")
    for role, expected, original in (
        ("historical", hist, old),
        ("december", winter, parent),
    ):
        predicted = original.copy()
        predicted[PATCH] = expected.reshape(5, 5, 3)
        require(
            predicted.tobytes() == frames[role][1].tobytes(),
            "Stored " + role + " grid differs from oracle",
        )
    # Replay only the affected points to expose any final rounding differences
    # that a maximum over the field could obscure.
    back = shift_return.reverse_motion(
        fine.SAMPLE,
        method,
        _patch(old).astype(float),
        winter.astype(float) - _patch(parent),
    )
    err_back = peak(back - reverse)
    require(err_back <= 1.01e-7, "December inverse exceeds promised accuracy")
    actual_first = fine.forward(hist.astype(float), t).astype("<f4")
    actual_second = fine.forward(back.astype("<f4").astype(float), t).astype("<f4")
    require(
        np.array_equal(first, actual_first)
        and np.array_equal(_rounded(radial, back.astype("<f4")), actual_second),
        "Independent radial evaluation disagrees at storage precision",
    )
    direct = peak(first.astype(float) - goal)
    full = peak(actual_second.astype(float) - goal)
    require(
        abs(direct - checks["max_historical_cycle_fine_voxels"]) < 1e-12
        and abs(full - checks["max_december_cycle_fine_voxels"]) < 1e-12,
        "Reported cycle error differs from independent forward projection",
    )
    hashes = {
        "historical": digest(frames["historical"][1].tobytes()),
        "december": digest(frames["december"][1].tobytes()),
        "fine": digest(edited.tobytes()),
    }
    for tag, patch in (("historical_cycle", first), ("full_cycle", actual_second)):
        out = base.copy()
        out[PATCH] = patch.reshape(5, 5, 3)
        hashes[tag] = digest(out.tobytes())
    return {
        "status": "accepted",
        "xyz_sha256": hashes,
        "historical_inverse_error": err,
        "december_inverse_error": err_back,
        "nonidentical_direct": int(np.any(first != goal, axis=-1).sum()),
        "nonidentical_full": int(np.any(actual_second != goal, axis=-1).sum()),
        "direct_fine_error": direct,
        "cycle_fine_error": full,
        "newton_cycle_fine_error": peak(second.astype(float) - goal),
        "cycle_vs_newton": peak(actual_second.astype(float) - second),
        "cycle_rounding_differences": int(
            np.any(actual_second != second, axis=-1).sum()
        ),
    }


def summarize(rows):
    ok = [r for r in rows if r["status"] == "accepted"]
    result = {
        "groups": len(rows),
        "accepted": len(ok),
        "refusals": dict(
            Counter(r["status"] for r in rows if r["status"] != "accepted")
        ),
    }
    points = Counter()
    for row in rows:
        if row["status"] != "accepted":
            points[row["stage"]] += row["points"]
    result["points_at_first_failure"] = dict(points)
    if ok:
        for name in (
            "nonidentical_direct",
            "nonidentical_full",
            "cycle_rounding_differences",
        ):
            result[name] = sum(r[name] for r in ok)
        for k in (
            "historical_inverse_error",
            "december_inverse_error",
            "direct_fine_error",
            "cycle_fine_error",
            "newton_cycle_fine_error",
            "cycle_vs_newton",
        ):
            result["max_" + k] = round(max(r[k] for r in ok), 11)
    return result


def _run_level(m, spec, base, local, attrs, t, old, parents, radial, dec):
    by_method = {k: [] for k in METHODS}
    for direction in directions():
        moved = (local.astype(float) + m * direction.reshape(5, 5, 3)).astype("<f4")
        require(
            np.any(moved != local, axis=-1).all(),
            "Synthetic local displacement disappeared",
        )
        target = (moved.astype(float) + spec["origin_xyz"]).astype("<f4")
        first_loss = refusal(
            (
                ("local_limit", "Motion exceeds four voxels", _long(moved, local, 4.0)),
                (
                    "fine_storage",
                    "An edit disappears at parent float32 precision",
                    _equal(target, base[PATCH]),
                ),
                (
                    "fine_limit",
                    "Rounded motion exceeds four voxels",
                    _long(target, base[PATCH], 4.0),
                ),
            )
        )
        try:
            edited, _ = field.apply(spec, base, local, moved, attrs, include_rim=True)
        except ValueError as exc:
            if first_loss is None or str(exc) != first_loss["status"]:
                raise
            for rows in by_method.values():
                rows.append(first_loss)
            continue
        require(
            first_loss is None and np.array_equal(edited[PATCH], target),
            "Unexpected local storage result",
        )
        for method, rows in by_method.items():
            rows.append(
                _check_group(
                    base, edited, method, t, old, parents[method], radial, dec[method]
                )
            )
    return by_method


def run(kit):
    kit = fine.check_path(kit)
    root = fine.check_path(kit / fine.SAMPLE)
    export = fine.check_path(root / "example-edit.tifxyz")
    require(
        all(
            (export / k).is_file()
            and not (export / k).is_symlink()
            and (export / k).stat().st_size <= 1024**2
            for k in field.COMPONENTS
        ),
        "Expect four small original edit files",
    )
    require(
        digest(b"".join(field.blob(export / k) for k in field.COMPONENTS))
        == fine_back.STROKE_PIN,
        "Use the original fine kit test stroke",
    )
    base, saved, info = fine_back.read(root, export, True)
    spec, _, _, local = field.load_field(root)
    attrs = {
        k: v
        for k, v in field.read_doc(export / "meta.json").items()
        if k in {"uuid", "name", "scale", "tiff_dimensions", "coordinates"}
    }
    source, _, t = fine.inputs(kit / "geometry")
    require(source.tobytes() == base.tobytes() and info["changed"] == 25, "Wrong field")
    old = grid(fine.SAMPLE, fine.SEG)
    radial = radial_model(t)
    dec = {m: december_model(m) for m in METHODS}
    parents = {m: fine_back.december_parent(m)[0] for m in METHODS}
    for model, ref in [(radial, base), *((dec[m], parents[m]) for m in METHODS)]:
        require(
            np.array_equal(_rounded(model, _patch(old)), _patch(ref)),
            "Wrong baseline coordinates",
        )
    receipt = {
        "format": "fine-stress-1",
        "sample": fine.SAMPLE,
        "segment": fine.SEG,
        "field_sha256": fine_back.FIELD_PIN,
        "stroke_sha256": fine_back.STROKE_PIN,
        "r2_sha256": fine.PINS["r2-transform.json"],
        "controls_rc_start_stop_exclusive": [[83, 73], [88, 78]],
        "tolerance_fine_voxels": fine_back.TOLERANCE,
        "known_historical_displacements": _directions_check(radial, old, t),
        "recorded_stroke": {},
        "synthetic": [],
        "credit": fine.CREDIT,
    }
    for method in METHODS:
        row = _check_group(
            base, saved, method, t, old, parents[method], radial, dec[method]
        )
        require(row["status"] == "accepted", "Saved stroke refused")
        receipt["recorded_stroke"][method] = summarize([row]) | {
            "xyz_sha256": row["xyz_sha256"]
        }
    totals = {m: [] for m in METHODS}
    for m in MAGNITUDES:
        records = _run_level(m, spec, base, local, attrs, t, old, parents, radial, dec)
        item = {"requested_fine_voxels": m}
        for method, rows in records.items():
            totals[method].extend(rows)
            item[method] = summarize(rows)
            item[method]["accepted_offsets"] = [
                i for i, r in enumerate(rows) if r["status"] == "accepted"
            ]
        receipt["synthetic"].append(item)
    receipt["synthetic_totals"] = {m: summarize(rows) for m, rows in totals.items()}
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "kit", type=Path, help="Extracted fine kit root with PHerc0343P/ and geometry/"
    )
    p.add_argument(
        "--verify",
        action="store_true",
        help="Compare with the published numerical receipt",
    )
    a = p.parse_args()
    try:
        report = run(a.kit)
        if a.verify:
            require(field.read_doc(RESULT) == report, "Numerical receipt differs")
        print(json.dumps(report, allow_nan=False, sort_keys=True, indent=2))
    except (OSError, ValueError, BadZipFile) as err:
        p.error(str(err))


if __name__ == "__main__":
    main()
