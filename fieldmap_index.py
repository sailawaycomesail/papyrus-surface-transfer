# SPDX-License-Identifier: MIT
"""Rebuild or verify the offline PHerc0343P fine-field planning index."""

import argparse
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import field_return as field
import fine_projection as fp
import local_source
import numpy as np
from field_return import require
from fieldmap_geometry import ROOT, SEGMENTS, geometry
from local_source import digest
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.spatial import ConvexHull, Delaunay
from shift_measure import transfer

INDEX_PIN = "d69f3094cc7fee5e02980f8badcedbfb31033437d2ac4a702e2d890a1ef46942"
SOURCE_PIN = "033f2efa9aa8d77ce9d14fe2a2f27760213a7b74859f812143c42fd4bffc83cb"
CLEARANCE = 1.113
SAMPLE = "PHerc0343P"
ROLES = ("historical", "axial", "profile", "fine")
DIMS = np.array([20714, 13155, 13155])
SHAPE_LIMIT = 640
SIZE_LIMIT = 64 * 1024**2
EDIT = np.s_[2:-2, 2:-2]
INNER = np.s_[4:-4, 4:-4]
FLAGS = {
    1: "no_9x9_lattice",
    2: "historical_missing",
    4: "axial_missing",
    8: "profile_missing",
    16: "fine_missing",
    32: "t2_mismatch",
    64: "r2_outside",
    128: "historical_face",
    256: "axial_face",
    512: "profile_face",
    1024: "fine_face",
    2048: "ct_outside",
    4096: "logical_size",
    8192: "axis_size",
}


def transform():
    """Load the unmodified historical-to-fine transform after checking its SHA."""
    return json.loads(fp.pinned(ROOT / "r2-transform.json"))


def grids(segment):
    """Return the four authenticated, unedited native grids as float32 XYZ."""
    return geometry(ROOT, segment).original


def valid(g):
    mask = np.all(g >= 0, axis=-1)
    require(np.isfinite(g).all() and (g[~mask] == -1).all(), "Invalid missing control")
    return mask


def bad_cells(old, arr):
    """Mark degenerate or opposing triangle normals on either diagonal."""
    n = field.normals(arr)
    q = field.normals(old)
    dot = lambda a, b: np.sum(a * b, axis=-1)
    ok = (dot(n, n) > 1e-4).all(axis=0) & (dot(n, q) > 0).all(axis=0)
    for i in range(4):
        for j in range(i):
            ok &= dot(n[i], n[j]) > 0
    return ~ok


def any_in(a, size):
    return sliding_window_view(a, (size, size)).any(axis=(-1, -2))


def boxes(fine, mask):
    """Return the original five-by-five patch envelope, in absolute integer ZYX."""
    xyz = fine[..., ::-1]
    size = (5, 5, 1)
    lo = np.floor(minimum_filter(xyz, size, mode="nearest")).astype("<i4") - 24
    hi = np.ceil(maximum_filter(xyz, size, mode="nearest")).astype("<i4") + 25
    span = hi - lo
    shape = ((span + 15) // 16) * 16
    lo -= (shape - span) // 2
    have = np.zeros(mask.shape, bool)
    have[EDIT] = ~any_in(~mask, 5)
    lo[~have] = -1
    shape[~have] = 0
    return lo, shape, have


def classify(gs, hull, t):
    old = gs["historical"]
    masks = {k: valid(g) for k, g in gs.items()}
    shape = old.shape[:2]
    flags = np.full(shape, 1, dtype="<u2")
    flags[INNER] = 0
    inner = flags[INNER]

    for j, role in enumerate(ROLES):
        complete = ~any_in(~masks[role], 9)
        inner[~complete] |= 2 << j
        bad = any_in(bad_cells(old, gs[role]), 8)
        inner[complete & bad] |= 128 << j
    seen = masks["historical"]
    paired = seen & masks["fine"]
    diff = seen != masks["fine"]
    diff[paired] = np.any(
        fp.forward(old[paired], t).astype("<f4") != gs["fine"][paired], axis=1
    )
    inner[any_in(diff, 9)] |= 32
    outside = np.zeros(shape, bool)
    outside[seen] = hull.find_simplex(old[seen].astype(float)) < 0
    inner[any_in(outside, 9)] |= 64
    low, dims, have = boxes(gs["fine"], masks["fine"])
    eligible = have & (flags != 1)
    out = np.any((low < 0) | (low + dims > DIMS), axis=-1)
    flags[eligible & out] |= 2048
    total = dims.prod(axis=-1, dtype=np.int64)
    flags[eligible & (total > SIZE_LIMIT)] |= 4096
    flags[eligible & (dims > SHAPE_LIMIT).any(axis=-1)] |= 8192
    return (
        flags,
        low,
        dims,
        {
            "matched_t2": int((paired & ~diff).sum()),
            "mismatched_controls": int(diff.sum()),
            "r2_outside_controls": int(outside.sum()),
        },
    )


def cautions(old, low, dims, eligible, training_hull):
    """Count exact native Zarr chunks and screen hull clearance and storage costs."""
    faces = training_hull.equations
    support = valid(old)
    clearance = np.full(support.shape, np.inf)
    clearance[support] = -(
        old[support].astype(float) @ faces[:, :3].T + faces[:, 3]
    ).max(axis=1)
    near = minimum_filter(clearance, 5, mode="nearest") <= CLEARANCE
    padded = (((dims + 63) // 64) * 64).prod(axis=-1, dtype=np.int64)
    chunks = ((low + dims - 1) // 128 - low // 128 + 1).prod(axis=-1, dtype=np.int64)
    warning = near.astype("u1") | ((padded > SIZE_LIMIT).astype("u1") << 1)
    return np.where(eligible, chunks, 0).astype("<u2"), np.where(
        eligible, warning, 0
    ).astype("u1")


def _check(gs, source):
    old = gs["historical"]
    for role in ROLES:
        g = gs[role]
        require(
            g.dtype == np.dtype("<f4")
            and g.shape == old.shape
            and digest(g.tobytes()) == source["xyz_sha256"][role],
            f"Unexpected {role} parent or support",
        )
        bound = DIMS[::-1] if role == "fine" else [5057, 5057, 5398]
        require((g[valid(g)] < bound).all(), "Out-of-bounds control")
    require(
        np.array_equal(valid(gs["axial"]), valid(gs["profile"])), "Clipping changed"
    )
    for method in ("axial", "profile"):
        take = valid(gs[method])
        require(valid(old)[take].all(), "No historical support for a December point")
        image = transfer(SAMPLE, method, old[take].astype(float)).astype("<f4")
        require(np.array_equal(gs[method][take], image), "Unexpected placement")


def _span(a):
    return [int(a.min()), int(a.max())] if a.size else None


def _row(flags, dims, chunks, caution):
    ok = flags == 0
    first = {
        name: int(np.count_nonzero((flags & (2 * bit - 1)) == bit))
        for bit, name in FLAGS.items()
    }
    any_gate = {name: int(np.count_nonzero(flags & bit)) for bit, name in FLAGS.items()}
    require(sum(first.values()) == int((~ok).sum()), "Unknown flag")
    size = dims[ok].prod(axis=1, dtype=np.int64)
    padded = (((dims[ok] + 63) // 64) * 64).prod(axis=1, dtype=np.int64)
    return {
        "shape_rc": list(flags.shape),
        "addresses": flags.size,
        "eligible": int(ok.sum()),
        "refused": int((~ok).sum()),
        "first_reason": first,
        "any_reason": any_gate,
        "near_hull": int(np.count_nonzero(caution & 1)),
        "padded_over_limit": int(np.count_nonzero(caution & 2)),
        "neither_caution": int(np.count_nonzero(ok & (caution == 0))),
        "logical_ct_bytes": _span(size),
        "padded_ct_bytes": _span(padded),
        "source_chunks": _span(chunks[ok]),
    }


def describe(arrays):
    return {
        k: {"dtype": v.dtype.str, "shape": list(v.shape), "sha256": digest(v.tobytes())}
        for k, v in arrays.items()
    }


def build():
    """Regenerate all logical arrays using geometry only. No reads of CT."""
    t = transform()
    sources = json.loads(
        local_source.checked(ROOT / "return_sources.json", SOURCE_PIN)
    )["grid"]
    segments = sorted(SEGMENTS)
    require(
        segments == sorted(sources) and len(segments) == 8,
        "Unexpected segment inventory",
    )
    fit = local_source.load("training")[SAMPLE]
    training = ConvexHull(
        np.asarray([fit["rows"][i]["old_xyz"] for i in fit["fit"]["kept_indices"]])
    )
    hull = Delaunay(np.asarray(t["deformation"]["control_points"]))
    arrays = {"segments": np.array(segments, dtype="<U14")}
    rows = {}
    for s in segments:
        gs = grids(s)
        _check(gs, sources[s])
        flags, low, dims, comparison = classify(gs, hull, t)
        ok = flags == 0
        chunks, warnings = cautions(gs["historical"], low, dims, ok, training)
        low[~ok] = 0
        dims[~ok] = 0
        for key, a in (
            ("flags", flags),
            ("lower_zyx", low),
            ("shape_zyx", dims),
            ("chunks", chunks),
            ("caution", warnings),
        ):
            arrays[f"{key}_{s}"] = a
        rows[s] = (
            _row(flags, dims, chunks, warnings)
            | comparison
            | {"fine_xyz_sha256": sources[s]["xyz_sha256"]["fine"]}
        )
    totals = {
        k: sum(r[k] for r in rows.values())
        for k in (
            "addresses",
            "eligible",
            "refused",
            "matched_t2",
            "mismatched_controls",
            "near_hull",
            "padded_over_limit",
            "neither_caution",
        )
    }
    for key in ("first_reason", "any_reason"):
        totals[key] = {
            label: sum(r[key][label] for r in rows.values()) for label in FLAGS.values()
        }
    info = {
        "format": "fine-field-index-1",
        "sample": SAMPLE,
        "volume": fp.FINE,
        "r2_sha256": fp.PINS["r2-transform.json"],
        "return_sources_sha256": SOURCE_PIN,
        "training_sha256": local_source.PINS["training.json"],
        "pitch_um": 2.215,
        "clearance_historical_voxels": CLEARANCE,
        "limit_bytes": SIZE_LIMIT,
        "chunk_bytes": 128**3,
        "header_bytes": 241,
        "flags": {str(k): v for k, v in FLAGS.items()},
        "caution": {"1": "near_training_hull", "2": "padded_over_limit"},
        "segments": rows,
        "totals": totals,
        "arrays": describe(arrays),
        "credit": "Vesuvius Challenge contributors, CC BY-NC 4.0. Derived geometry index and checks by OpenAI Codex agents.",
    }
    return arrays, info


def _encoded(info):
    return (json.dumps(info, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def metadata():
    """Authenticate the logical array manifest, independent of ZIP compression."""
    return json.loads(local_source.checked(ROOT / "index.json", INDEX_PIN))


def _decode(raw, descriptors):
    require(len(raw) < 3_000_000, "Unexpectedly large index")
    with ZipFile(io.BytesIO(raw)) as z:
        require(
            sorted(z.namelist()) == sorted(k + ".npy" for k in descriptors)
            and sum(f.file_size for f in z.infolist()) <= 8 * 1024**2,
            "Unexpected index members or size",
        )
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        arrays = {k: z[k] for k in descriptors}
    require(
        describe(arrays) == descriptors, "Planning array digest, shape or type changed"
    )
    return arrays


def load():
    """Load authenticated arrays. Only flags == 0 is an eligible center."""
    return _decode(field.blob(ROOT / "index.npz"), metadata()["arrays"])


def verify():
    saved = load()
    actual, info = build()
    require(
        info == metadata()
        and set(saved) == set(actual)
        and all(np.array_equal(saved[k], actual[k]) for k in saved),
        "Planning index differs from the pinned grids",
    )
    return info["totals"]


def write(destination):
    dest = fp.new_path(destination)
    arrays, info = build()
    text = _encoded(info)
    require(digest(text) == INDEX_PIN, "Recomputed index does not match this version")
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    raw = buffer.getvalue()
    _decode(raw, info["arrays"])
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)
        (stage / "index.npz").write_bytes(raw)
        (stage / "index.json").write_bytes(text)
        fp.publish(stage, dest)
    return info["totals"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument(
        "--verify",
        action="store_true",
        help="Rebuild in memory and compare every stored value",
    )
    options.add_argument(
        "--output",
        type=Path,
        metavar="NEW",
        help="Write the verified array pair in a new directory",
    )
    args = parser.parse_args()
    try:
        result = verify() if args.verify else write(args.output)
        print(json.dumps(result, sort_keys=True, indent=2))
    except (ValueError, OSError, BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
