# SPDX-License-Identifier: MIT
"""Regrade the PHerc1667 native byte TIFFs on the original w029 support.

No model or CT is required. Reads verified local annotation objects by default.
See NATIVE_SCORES.md for the optional reconstruction from v2.14.0 predictions.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import io
import json
import math
from pathlib import Path, PureWindowsPath
import zipfile

import numpy as np
import tifffile
from scipy.ndimage import label

from ink_metrics import binary_metrics
from nine_overlap import digest
from p2_rank import rank
from villa_context import read_manifest
from w029_ct import plan
from w029_eval import load, targets
from w029_support import ROOT as W029

ROOT = Path(__file__).resolve().parent / "results" / "native"
AREAS = ((3072, 6912, 768, 384), (4352, 4864, 896, 512))
SHAPE = (42, 128, 128)
MODES = ("mirror", "weave")
METRICS = ("ap", "auroc")

W029_PINS = {
    "ct.json": "896ddc96831532b5c030f2dfb9609f96b42c74973f2503e6f993650761e63d18",
    "protocol.json": "2ba3c2eceee9ea50686888648d3c204459f370a75ea5a3fac6abc8b6dd2de1d2",
    "support.json": "4594885e0035f7739a9afd15c63421c160092c50693d6ef1b3be5654970b3187",
    "scores.json": "59582367fd2c1a5552591d52aa579ec841f32f2cea1acb35022034763066fecf",
    "marks.json": "9227e6f3a743b24b458c67ba16a96747a546f531639eba787f7c8faf8f936db1",
}
TIFF_PINS = {
    "mirror-area1.tif": "89805410b731e1ea9566c996b1c5ac7b2af999f0bef5a6243a8a209c841ec158",
    "mirror-area2.tif": "3d257a6c3e9d76fa81212502c798ab29cf6b82dde560e8f16e622b22c3d1d0b2",
    "weave-area1.tif": "466f6872c0d9e45a09bffc75e7e3923c49486ceb3ab15e7113411320e4106403",
    "weave-area2.tif": "555260dc934020a4a3a27f18130c7b2d1bcee0648fd33d2ef3d1ca3a26b57612",
}
PRIOR_SHA = "f8a118b2f1689fc7196676828b29cb4c6eec27dcbccf8fd386b24916c6438dbb"
PRIOR_ARRAYS = {
    "origins": "4343453c114a3c456dc3ccb7c4bb76d9b1dca8edac7b734991a069b424f5e72f",
    "mirror": "de127dd1a5fdc0f5bab79420a94436cae6f388019e367b60542a90bc56a3d0cc",
    "weave": "852039712546efb7d5b80097595f85234b9a0f36dac1a908c9704c5413d3d541",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _bytes(path, expected):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected, f"Unexpected SHA-256 for {path.name}")
    return raw


def address(origins):
    """Map disjoint global field origins to (rectangle index, local row, local column)."""
    require(len(origins) == SHAPE[0], "Expected 42 fields")
    locations = []
    for r, c in origins:
        require(
            all(
                isinstance(x, (int, np.integer))
                and not isinstance(x, (bool, np.bool_))
                and int(x) % 128 == 0
                for x in (r, c)
            ),
            "Use integer addresses on the 128-pixel lattice",
        )
        r, c = int(r), int(c)
        hit = [
            (k, r - y, c - x)
            for k, (y, x, h, w) in enumerate(AREAS)
            if 0 <= r - y <= h - 128 and 0 <= c - x <= w - 128
        ]
        require(len(hit) == 1, "Field outside both outputs")
        locations.extend(hit)
    require(len(set(locations)) == len(locations), "Duplicate field")
    require(
        [sum(i == k for i, _, _ in locations) for k in range(2)] == [17, 25],
        "Unexpected area population",
    )
    return locations


def coverage(locations):
    """Count all old complete 128-square windows on each area's 64-pixel lattice."""
    count = np.zeros(SHAPE, np.uint8)
    for k, (_, _, h, w) in enumerate(AREAS):
        occupied = np.zeros((h // 64, w // 64), bool)
        fields = [(i, r, c) for i, (j, r, c) in enumerate(locations) if j == k]
        for _, r, c in fields:
            occupied[r // 64 : r // 64 + 2, c // 64 : c // 64 + 2] = True
        observed = np.zeros_like(occupied, dtype=np.uint8)
        for r, c in np.ndindex(occupied.shape[0] - 1, occupied.shape[1] - 1):
            if occupied[r : r + 2, c : c + 2].all():
                observed[r : r + 2, c : c + 2] += 1
        full = observed.repeat(64, 0).repeat(64, 1)
        for i, r, c in fields:
            count[i] = full[r : r + 128, c : c + 128]
    return count


def layout():
    """Verify old field order, validity and coverage without loading detector inputs."""
    rows = {k: json.loads(_bytes(W029 / k, h)) for k, h in W029_PINS.items()}
    origins = plan()
    ct = rows["ct.json"]
    scores = rows["scores.json"]
    require([list(pt) for pt in origins] == ct["origins"], "w029 origin mismatch")
    # Every position was valid in this release. Verify that fact, including
    # positions outside supervision, against the original validity hash.
    valid = np.ones(SHAPE, bool)
    count = coverage(address(origins))
    require(
        digest(valid) == ct["valid"] and digest(count) == scores["count"],
        "Original signal mask or context counts changed",
    )
    return origins, valid, count


def quantize(scores):
    """Use float32 multiplication and byte truncation, including at 1.0."""
    require(
        scores.dtype == np.float32
        and not np.ma.isMaskedArray(scores)
        and np.all((scores >= 0) & (scores <= 1)),
        "Expected unmasked float32 scores between 0 and 1",
    )
    return (scores * np.float32(255)).astype(np.uint8)


def from_predictions(folder):
    """Replay the old per-view blends and recover their two byte comparisons."""
    origins, valid, count = layout()
    order, old_valid, maps, old_count = load(folder)
    require(
        order == origins
        and np.array_equal(valid, old_valid)
        and np.array_equal(count, old_count),
        "Original predictions are on a different grid",
    )
    return {
        "origins": np.asarray(origins, dtype="<i4"),
        **{k: quantize(maps[k]) for k in MODES},
    }


def pack(arrays):
    """Fixed member order, timestamps and NPY layout for the two byte maps."""
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as archive:
        for key in ("origins", *MODES):
            stream = io.BytesIO()
            np.lib.format.write_array(
                stream, arrays[key], version=(1, 0), allow_pickle=False
            )
            info = zipfile.ZipInfo(key + ".npy", (1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(
                info,
                stream.getvalue(),
                compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=9,
            )
    return payload.getvalue()


def prior_maps(origins, predictions=None):
    """The public byte archive is small enough to regrade every original position."""
    buf = _bytes(ROOT / "prior.npz", PRIOR_SHA)
    with np.load(io.BytesIO(buf), allow_pickle=False) as data:
        require(data.files == ["origins", *MODES], "Unexpected prior archive entries")
        arrays = {key: data[key] for key in data.files}
    require(
        arrays["origins"].dtype == np.dtype("<i4")
        and np.array_equal(arrays["origins"], origins)
        and all(arrays[m].dtype == np.uint8 and arrays[m].shape == SHAPE for m in MODES)
        and {k: digest(v) for k, v in arrays.items()} == PRIOR_ARRAYS,
        "Incorrect prior arrays",
    )
    if predictions is not None:
        rebuilt = from_predictions(predictions)
        require(
            all(np.array_equal(rebuilt[k], a) for k, a in arrays.items()),
            "Different old quantized predictions",
        )
    return {m: arrays[m] for m in MODES}


def decode(raw, shape):
    with tifffile.TiffFile(io.BytesIO(raw)) as f:
        p = f.pages[0]
        require(
            len(f.pages) == 1
            and p.shape == shape
            and p.dtype == np.uint8
            and int(p.compression) == 5
            and int(p.photometric) == 1
            and int(p.tags.valueof("Orientation", 1)) == 1
            and p.is_tiled
            and p.tilewidth == p.tilelength == 128,
            "Expected one upright, grayscale, LZW byte image with 128-square tiles",
        )
        return p.asarray(maxworkers=1)


def check_roi(sidecar, parent, area):
    """Only the input basename is compared. Never follow a path from the metadata."""
    r, c, h, w = area
    name = PureWindowsPath(sidecar["input"]).name
    require(
        name == parent["name"]
        and parent["origin_rc"] == [r - 128, c - 128]
        and parent["shape_zyx"] == [21, h + 256, w + 256]
        and sidecar["input_resolution"] == "0"
        and sidecar["parent_shape_yx"] == [h + 256, w + 256]
        and sidecar["roi_row_start_stop_col_start_stop"] == [128, h + 128, 128, w + 128]
        and sidecar["patch_size"] == 128
        and sidecar["stride"] == 64
        and sidecar["parent_grid_retained"] is True
        and sidecar["blend_mode"] == "hann"
        and sidecar["direction"] == "forward"
        and sidecar["layer_indices"] == list(range(2, 19)),
        "Different Villa input geometry, sampling or blending",
    )


def read_native(directory, locations, *, replay=None):
    """Check TIFF bytes before decoding, then crop only the 42 original fields."""
    parents = read_manifest(directory / "inputs.json")
    images = {}
    files = {}
    for mode in MODES:
        for k, (_, _, h, w) in enumerate(AREAS):
            name = f"{mode}-area{k + 1}.tif"
            image = decode(_bytes(directory / name, TIFF_PINS[name]), (h, w))
            sidecar = name + ".roi.json"
            check_roi(
                json.loads((directory / sidecar).read_bytes()), parents[k], AREAS[k]
            )
            info = {
                "sha256": TIFF_PINS[name],
                "pixels_sha256": digest(image),
                "shape": [h, w],
            }
            if replay is not None:
                check_roi(
                    json.loads((replay / sidecar).read_bytes()), parents[k], AREAS[k]
                )
                raw = (replay / name).read_bytes()
                candidate = decode(raw, (h, w))
                info = {
                    "sha256": sha256(raw).hexdigest(),
                    "pixels_sha256": digest(candidate),
                    "shape": [h, w],
                    "vs_published": changes(image, candidate, slice(None)),
                }
                image = candidate
            files[name] = info
            images[mode, k] = image
    return {
        mode: np.stack(
            [images[mode, k][r : r + 128, c : c + 128] for k, r, c in locations]
        )
        for mode in MODES
    }, files


def _areas(locations, mask):
    """Confirm that each rectangle holds exactly one four-connected region."""
    for k, (_, _, h, w) in enumerate(AREAS):
        support = np.zeros((h, w), bool)
        for i, (j, r, c) in enumerate(locations):
            if j == k:
                support[r : r + 128, c : c + 128] = mask[i]
        require(label(support)[1] == 1, "Expected one connected region per rectangle")
    return np.array([k for k, _, _ in locations])


def ranking(y, byte, audit):
    """Independently calculate tied AP and AUC using the 256 possible thresholds."""
    require(
        y.ndim == 1
        and y.shape == byte.shape
        and y.dtype == bool
        and byte.dtype == np.uint8,
        "Expected aligned Boolean targets and byte scores",
    )
    x = byte.astype(np.float32)
    a = rank(y, x)
    b = binary_metrics(y.astype(np.int8), x)
    pos = np.bincount(byte[y], minlength=256)[::-1]
    neg = np.bincount(byte[~y], minlength=256)[::-1]
    tp, fp = pos.cumsum(), neg.cumsum()
    require(
        len(y) == b["n_supervised"] and int(tp[-1]) == b["n_positive"],
        "Rank support mismatch",
    )
    if not tp[-1] or not fp[-1]:
        require(all(a[key] is b[key] is None for key in METRICS), "Single-class ranks")
        audit["null"] += 2
        return a
    keep = pos != 0
    ap = math.fsum(pos[keep] * tp[keep] / (tp[keep] + fp[keep])) / int(tp[-1])
    auc = int(pos @ (2 * (fp[-1] - fp) + neg)) / (2 * int(tp[-1]) * int(fp[-1]))
    for metric, z in zip(METRICS, [ap, auc], strict=True):
        error = max(abs(z - a[metric]), abs(z - b[metric]), abs(a[metric] - b[metric]))
        require(
            error <= 2e-14, "Class ranks, threshold blocks and byte counts disagree"
        )
        audit["max_error"] = max(audit["max_error"], error)
        audit["numeric"] += 1
    return a


def changes(a, b, where):
    d = b[where].astype(np.int16) - a[where].astype(np.int16)
    hist = np.bincount(abs(d).ravel(), minlength=2)
    return {
        "n": int(d.size),
        "equal": int(hist[0]),
        "one_byte": int(hist[1]),
        "over_one": int(hist[2:].sum()),
        "max_abs": int(abs(d).max(initial=0)),
        "mae": float(abs(d).mean()) if d.size else None,
        "higher": int((d > 0).sum()),
        "lower": int((d < 0).sum()),
    }


def evaluate(origins, y, mask, count, old, native, *, replay=False):
    """Grade the same frozen sites twice, using paired byte scores throughout."""
    loc = address(origins)
    for x, dtype in [(y, bool), (mask, bool), (count, np.uint8)]:
        require(
            x.dtype == dtype and x.shape == SHAPE and not np.ma.isMaskedArray(x),
            "Support, target or coverage dtype or shape mismatch",
        )
    require(np.array_equal(count, coverage(loc)), "Wrong prior count")
    ids = _areas(loc, mask)
    for maps in (old, native):
        require(
            set(maps) == set(MODES)
            and all(
                x.shape == SHAPE and x.dtype == np.uint8 and not np.ma.isMaskedArray(x)
                for x in maps.values()
            ),
            "Expected mirror and weave byte maps in field order",
        )
    audit = {"max_error": 0.0, "numeric": 0, "null": 0}

    def panel(where):
        row = {"n": int(where.sum()), "positives": int(y[where].sum())}
        for name, maps in [("prior_byte", old), ("native", native)]:
            result = {m: ranking(y[where], maps[m][where], audit) for m in MODES}
            result["weave_minus_mirror"] = {
                key: result["weave"][key] - result["mirror"][key]
                if result["mirror"][key] is not None
                else None
                for key in METRICS
            }
            row[name] = result
        row["native_minus_prior"] = {
            m: {
                key: row["native"][m][key] - row["prior_byte"][m][key]
                if row["native"][m][key] is not None
                else None
                for key in METRICS
            }
            for m in MODES
        }
        return row

    groups = {
        "pooled": mask,
        "count4": mask & (count == 4),
        "count_lt4": mask & (count < 4),
    }
    groups.update({f"area{k + 1}": mask & (ids == k)[:, None, None] for k in range(2)})
    result = {name: panel(keep) for name, keep in groups.items()}
    for a, b in [("area1", "area2"), ("count4", "count_lt4")]:
        for key in ("n", "positives"):
            require(
                result["pooled"][key] == result[a][key] + result[b][key],
                "Broken partitions",
            )
    fields = []
    for i, (r, c) in enumerate(origins):
        where = np.zeros_like(mask)
        where[i] = mask[i]
        fields.append(
            {"origin": [int(r), int(c)], "area": int(ids[i]) + 1, **panel(where)}
        )
    result["fields"] = fields
    within = {}
    for source in ["prior_byte", "native"]:
        within[source] = {}
        for key in METRICS:
            deltas = [
                row[source]["weave_minus_mirror"][key]
                for row in fields
                if row[source]["mirror"][key] is not None
            ]
            within[source][key] = {
                "mixed": len(deltas),
                "wins": sum(x > 0 for x in deltas),
                "ties": sum(x == 0 for x in deltas),
                "losses": sum(x < 0 for x in deltas),
                "mean_delta": math.fsum(deltas) / len(deltas) if deltas else None,
            }
    result["within"] = within
    groups.update(
        {
            "all_old_fields": np.ones_like(mask),
            "all_old_fields_count4": count == 4,
            "all_old_fields_count_lt4": count < 4,
        }
    )
    result["byte_comparison"] = {
        name: {m: changes(old[m], native[m], where) for m in MODES}
        for name, where in groups.items()
    }
    audit["all_unchanged_context_within_one_byte"] = all(
        result["byte_comparison"]["all_old_fields_count4"][m]["over_one"] == 0
        for m in MODES
    )
    # Show all changed coordinates in the shared contexts of this release.
    # Only counts are reported for contexts that acquired additional neighbors.
    require(
        replay or audit["all_unchanged_context_within_one_byte"],
        "Shared-context byte discrepancy exceeds one",
    )
    differences = []
    for mode in MODES:
        for i, r, c in np.argwhere((count == 4) & (native[mode] != old[mode])):
            if replay and len(differences) >= 16:
                break
            y0, x0 = origins[i]
            differences.append(
                {
                    "mode": mode,
                    "rc": [int(y0) + int(r), int(x0) + int(c)],
                    "prior": int(old[mode][i, r, c]),
                    "native": int(native[mode][i, r, c]),
                    "eligible": bool(mask[i, r, c]),
                }
            )
    result["shared_differences"] = differences
    result["audit"] = audit
    return result


def run(labels, *, fetch=False, maps=None, predictions=None):
    origins, valid, count = layout()
    old = prior_maps(origins, predictions)
    native, files = read_native(ROOT, address(origins), replay=maps)
    y, mask, _, marks = targets(labels, origins, valid, fetch=fetch)
    require(int(mask.sum()) == 380810, "Different w029 scoring support")
    result = evaluate(origins, y, mask, count, old, native, replay=maps is not None)
    result.update(
        files=files,
        marks=marks,
        rectangles_rc_hw=[list(a) for a in AREAS],
        prior={
            "release": "v2.14.0",
            "w029": W029_PINS,
            "archive_sha256": PRIOR_SHA,
            "decoded_sha256": PRIOR_ARRAYS,
        },
    )
    return result


def verify(result):
    """For local replays, permit different encodings of identical decoded pixels."""
    expected = json.loads((ROOT / "metrics.json").read_bytes())
    for name, row in result["files"].items():
        if "vs_published" in row:
            require(
                row["vs_published"]["max_abs"] == 0,
                f"Different pixels in {name}. Use --out to save the comparison",
            )
            require(
                row["pixels_sha256"] == expected["files"][name]["pixels_sha256"],
                "Decoded pixel hash changed",
            )
        else:
            require(row == expected["files"][name], "Different published TIFF receipt")
    require(
        result["files"].keys() == expected["files"].keys()
        and {**result, "files": expected["files"]} == expected,
        "Different metrics",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--labels", type=Path, help="Local w029 annotation cache")
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Download missing pinned annotation objects from the official S3 collection",
    )
    p.add_argument(
        "--predictions",
        type=Path,
        help="Also verify old bytes against a v2.14.0 CPU prediction directory",
    )
    p.add_argument(
        "--maps",
        type=Path,
        help="Regrade four local replay TIFFs with their .tif.roi.json sidecars",
    )
    p.add_argument(
        "--out",
        type=Path,
        help="Write a new JSON file instead of comparing with the published metrics",
    )
    p.add_argument(
        "--pack-prior",
        type=Path,
        help="Rebuild the byte archive from --predictions and stop",
    )
    a = p.parse_args()
    if a.pack_prior:
        if not a.predictions or a.out or a.labels or a.maps or a.fetch:
            p.error("Use --pack-prior with --predictions alone")
        buf = pack(from_predictions(a.predictions))
        require(
            sha256(buf).hexdigest() == PRIOR_SHA,
            "Archive differs from the release encoding",
        )
        with a.pack_prior.open("xb") as f:
            f.write(buf)
        print(PRIOR_SHA)
        return
    if not a.labels:
        p.error("--labels is required to recompute the metrics")
    result = run(a.labels, fetch=a.fetch, maps=a.maps, predictions=a.predictions)
    if a.out:
        with a.out.open("x", encoding="utf-8") as f:
            print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), file=f)
    else:
        verify(result)
    print(
        json.dumps(
            {k: result[k] for k in ("pooled", "within", "shared_differences")}, indent=2
        )
    )


if __name__ == "__main__":
    main()
