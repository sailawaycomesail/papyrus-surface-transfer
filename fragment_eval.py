# SPDX-License-Identifier: MIT
"""Grade the PHerc0500P2 parent-canvas maps and the earlier field maps in bytes.

The default replay uses only the checkout. See FRAGMENT_SCORES.md for the
optional source annotations, old floating-point predictions and local TIFFs.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
import math
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
import tifffile
from scipy.ndimage import label

from continuous_blend import windows
from eight_data import digest, require, write
from native_eval import changes, quantize
from nine_overlap import windows as old_windows
from p2_eval import targets
from p2_labels import ROOT as P2, masks
from p2_rank import rank

ROOT = Path(__file__).resolve().parent / "results/fragment"
SHAPE = (6190, 3470)
MODES = ("mirror", "full")
METRICS = ("ap", "auroc")
ARCHIVE = "861b7eeb73b4f7918f6207b0cd81a881e720cc461bd73d6abb7192e05ba5842c"
ORIGINAL = {
    "plan.json": "3bb703c8092bf17fd6d3c17ac8810f06fd41338428c742237665b6543bd83133",
    "classes.json": "24689619999f170b1fa460f82fcbc1cf75252ad7dc72220acc6435f77e276e86",
    "maps-fine.zip": "0eef35caa5de31238c35df14adc9473a39515021fbce46a7948f0a62c2ab49aa",
    "maps-mid.zip": "80f1edfc7c909dcf07e7089eeb2c7a823b7b520cad042e584b76d51d4c48f276",
    "maps-point.zip": "b76d9bfacdb1e7470ede5f56656ad36258767ea9e7afe888f23f3b5f3fa0507b",
    "maps-coarse.zip": "975c84bcec56945405256cea786dfa97dfaef1c872c6d2ac182a1849f54c95fb",
}
PREVIOUS = "849555e674a107e4752fea9e2f9757b58442b21aa830811baedd9610dfc6e79d"
FLOATS = {
    "mirror": "09f9b39942a273e121b2e751c907f278136d3670e6d9842a0443f9825d97e99d",
    "full": "694642fa5a7fbabd542dbc67ffa4dc70d5769e18a14973d8d259e7a8a3fbf5ba",
}
VALID = "01d2a6e0f2e1eccc9d92bbe3df78c53a5d0a15861f079d69702f6d64fcb5a7d8"
COUNTS = "a7d03e54cbea3668b1e6c8982d5bf76acf4deb62a1cbe3b58b6191aed4d5fb73"
# SHA-256 of the concatenated 32-byte v2.14.0 CT batch digests in roster order.
BATCHES = "fd8be45a100f863c56e19bf5f5a1e4f81ba342f000928965a310129bb1d76998"
TIFFS = {
    "center.tif": "d973a13bed049e86d8f48aa6f8a75f7bba5f22ae9810ad28a72631ec901d28a1",
    "valid.tif": "70ff087149a0870692fdc7867a79ff49b9ae355ae34a4d6629ce6987e61ef354",
    "coverage.tif": "378a9540ed8db5b1ac412a60339e1e093946f57c2bce3b2e46c49af2961cbb8e",
    "mirror.tif": "24a50e0b148f33bdca4a0dc252887fc3aee65f89e8df53b6e5c300d5021f477a",
    "full.tif": "f1d17f5a3e3fa3209b7fd3da8c71f70e5962d6ad1b33efd70db15324bd58936a",
}
PIXELS = {
    "center": "f62286b2a31b9a70c98f23a15d38c663853d029f3d5bf4659dd98ea8a6711267",
    "valid": "52982deda2db13bd89e2075dc23565e7c04db3a3376d7c77197917fe12d54812",
    "coverage": "124a74d51ecb78ba319b57576e81abd22f41c56a340ab002ad3637cced912cd4",
}


def pinned(path, h):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == h, "Unexpected SHA-256 for " + path.name)
    return raw


def cut(x, origins):
    return np.stack([x[r : r + 128, c : c + 128] for r, c in origins])


def original(name, *keys):
    filename = f"maps-{name}.zip"
    with ZipFile(BytesIO(pinned(P2 / filename, ORIGINAL[filename]))) as z:
        out = []
        for key in keys:
            a = tifffile.imread(BytesIO(z.read(key + ".tif")), maxworkers=1)
            require(a.dtype == np.uint8 and a.shape == SHAPE, "Different old TIFF")
            if key != "contexts":
                require(((a == 0) | (a == 255)).all(), "Expected binary mask")
                a = a == 255
            out.append(a)
    return out


def starts(n):
    """List stride-64 starts, appending the final legal start once if needed."""
    require(n >= 128, "Short axis")
    return sorted(set(range(0, n - 127, 64)) | {n - 128})


def axis_count(n):
    x = np.zeros(n, np.uint8)
    for i in starts(n):
        x[i : i + 128] += 1
    return x


def old_coverage(origins):
    """Reconstruct the earlier complete-window grid and prove lattice inclusion."""
    old = old_windows(origins)
    planned = list(product(*(starts(n) for n in SHAPE)))
    require(
        planned == windows(SHAPE, (0, 0), SHAPE)
        and len(planned) == 5184
        and len(old) == 842
        and set(old) <= set(planned),
        "Unexpected parent or former windows",
    )
    count = np.zeros((len(origins), 128, 128), np.uint8)
    for parts in old.values():
        for k, r, c in parts:
            count[k, r : r + 64, c : c + 64] += 1
    require(digest(count) == COUNTS, "Earlier window coverage mismatch")
    return count


def support(labels=None, fetch=False):
    """Restore the fine and common masks without consulting new predictions."""
    plan = json.loads(pinned(P2 / "plan.json", ORIGINAL["plan.json"]))
    rows = plan["fields"]
    origins = [tuple(f["origin"]) for f in rows]
    regions = np.asarray([f["region"] for f in rows])
    require(len(origins) == len(set(origins)) == 248, "Original fields changed")
    v, s, y, counts = original("fine", "valid", "support", "marks", "contexts")
    require(
        not (y & ~s).any() and not (s & ~v).any() and np.array_equal(v, counts > 0),
        "Old fine support changed",
    )
    eligible = cut(s, origins)
    truth = cut(y, origins)
    valid = cut(v, origins)
    previous = cut(counts, origins)
    require(
        s.sum() == eligible.sum() == 2830770
        and y.sum() == truth.sum() == 602587
        and v.sum() == valid.sum() == 4055040
        and digest(valid) == VALID
        and np.array_equal(previous, old_coverage(origins) * valid),
        "Fine support or earlier count changed",
    )
    labels_4, n = label(s)
    require(n == 4, "Expected four connected annotation areas")
    for row, m, ids in zip(rows, eligible, cut(labels_4, origins), strict=True):
        require(
            digest(m) == row["mask"] and np.all(ids[m] == row["region"]),
            "Different per-area support",
        )
    matched = eligible.copy()
    for name in ("mid", "coarse", "point"):
        (gate,) = original(name, "valid")
        matched &= cut(gate, origins)
    require(
        matched.sum() == 2809338
        and truth[matched].sum() == 597955
        and matched.sum((1, 2)).tolist() == [row["shared"] for row in rows],
        "Earlier matched support changed",
    )
    if labels is not None:
        pinned(P2 / "classes.json", ORIGINAL["classes.json"])
        val, supervised = masks(labels, fetch=fetch)
        require(
            np.array_equal(supervised, s) and not np.any(supervised & ~val),
            "Different supervision or validation",
        )
        del val, supervised
        y2, m2, _ = targets(labels, plan, fetch=fetch)
        require(
            np.array_equal(m2, eligible) and np.array_equal(y2 & m2, truth),
            "Different source annotations",
        )
    return origins, regions, truth, eligible, matched, previous


def prior_floats(directory, data):
    """Check the historical floating-point inputs against both hashes and ranks."""
    origins, regions, y, _, matched, count = data
    with np.load(directory / "fine.npz", allow_pickle=False) as z:
        require(
            np.array_equal(z["origins"], origins)
            and np.array_equal(z["valid"], count > 0)
            and digest(z["count"]) == COUNTS,
            "Different prior geometry",
        )
        x = {m: z[m] for m in MODES}
    ref = json.loads(pinned(P2.parent / "w029/previous.json", PREVIOUS))[
        "PHerc0500P2-fine"
    ]
    require(ref["windows"] == 842, "Unexpected window roster")
    for name, score in x.items():
        require(
            score.shape == y.shape
            and score.dtype == np.float32
            and digest(score) == FLOATS[name],
            "Different prior " + name,
        )
        for i, row in enumerate([ref["pooled"], *ref["regions"]]):
            keep = matched if i == 0 else matched & (regions == i)[:, None, None]
            require(
                int(keep.sum()) == row["n"] and int(y[keep].sum()) == row["positives"],
                "Different v2.14 population",
            )
            pair = rank(y[keep], score[keep])
            require(
                all(abs(pair[k] - row[name][k]) <= 2e-14 for k in METRICS),
                "Different earlier ranks",
            )
    return {
        "origins": np.asarray(origins, dtype="<i4"),
        **{m: quantize(x[m]) for m in MODES},
    }


def pack(arrays):
    buf = BytesIO()
    with ZipFile(buf, "w") as archive:
        for key in ("origins", *MODES):
            stream = BytesIO()
            np.lib.format.write_array(
                stream, arrays[key], version=(1, 0), allow_pickle=False
            )
            info = ZipInfo(key + ".npy", (1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(
                info, stream.getvalue(), compress_type=ZIP_DEFLATED, compresslevel=9
            )
    return buf.getvalue()


def previous(data, predictions=None):
    origins, _, y, _, _, count = data
    with np.load(BytesIO(pinned(ROOT / "prior.npz", ARCHIVE)), allow_pickle=False) as z:
        require(
            z.files == ["origins", *MODES] and np.array_equal(z["origins"], origins),
            "Reordered prior maps",
        )
        old = {m: z[m] for m in MODES}
    require(
        all(
            x.dtype == np.uint8 and x.shape == y.shape and not x[count == 0].any()
            for x in old.values()
        ),
        "Invalid prior map",
    )
    if predictions is not None:
        rebuilt = prior_floats(predictions, data)
        require(
            all(np.array_equal(old[m], rebuilt[m]) for m in MODES),
            "Quantized prior changed",
        )
    return old


def raster(raw, shape=SHAPE):
    """Read a single upright LZW plane, preserving byte values including zero."""
    with tifffile.TiffFile(BytesIO(raw)) as f:
        p = f.pages[0]
        require(
            len(f.pages) == 1
            and p.shape == shape
            and p.dtype == np.uint8
            and int(p.compression) == 5
            and int(p.photometric) == 1
            and p.is_tiled
            and p.tilewidth == p.tilelength == 128
            and int(p.tags.valueof("Orientation", 1)) == 1,
            "Expected one upright grayscale byte TIFF with 128-square LZW tiles",
        )
        return p.asarray(maxworkers=1)


def verify_parent(path, origins):
    """Direct CT slices must reproduce all 211 original four-window batch hashes."""
    ct = np.load(path, allow_pickle=False, mmap_mode="r")
    require(
        ct.dtype == np.uint8
        and ct.shape == (21, *SHAPE)
        and digest(ct)
        == "9ec0ced646e90e7e2389963e60aadf4ca01f00758c3b0dab9f51be1372ed211a",
        "Different parent CT",
    )
    valid = np.zeros(SHAPE, bool)
    for page in ct[2:19]:
        valid |= page != 0
    require(
        digest(ct[10]) == PIXELS["center"]
        and digest(valid.astype(np.uint8) * 255) == PIXELS["valid"],
        "Different CT center or validity",
    )
    points = sorted(old_windows(origins))
    batches = []
    for i in range(0, len(points), 4):
        stack = np.stack(
            [ct[:, r : r + 128, c : c + 128] for r, c in points[i : i + 4]]
        )
        batches.append(sha256(stack).digest())
    require(
        len(batches) == 211 and sha256(b"".join(batches)).hexdigest() == BATCHES,
        "Parent changed earlier model inputs",
    )


def new_maps(origins, previous_count, *, maps=None):
    """Check geometry and crop the entire release back to the scored field roster."""
    files = {}

    def read(key):
        name = key + ".tif"
        raw = pinned(ROOT / name, TIFFS[name])
        a = raster(raw)
        if key in PIXELS:
            require(digest(a) == PIXELS[key], "Changed " + name)
        info = {"sha256": TIFFS[name], "pixels": digest(a)}
        if maps is not None:
            raw = (maps / name).read_bytes()
            b = raster(raw)
            info = {"sha256": sha256(raw).hexdigest(), "pixels": digest(b)}
            if key in MODES:
                info["vs_published"] = changes(a, b, slice(None))
            else:
                require(np.array_equal(a, b), "Replay uses a different " + name)
            a = b
        files[name] = info
        return a

    read("center")
    raw = read("valid")
    require(np.all((raw == 0) | (raw == 255)), "Nonbinary validity mask")
    valid = raw > 0
    del raw
    coverage = read("coverage")
    require(
        np.array_equal(coverage, np.outer(*(axis_count(n) for n in SHAPE)) * valid),
        "Invalid coverage on the end-aligned lattice",
    )
    active = sum(
        valid[r : r + 128, c : c + 128].any()
        for r, c in product(*(starts(n) for n in SHAPE))
    )
    require(
        active == 3748 and int(valid.sum()) == 14024871,
        "Unexpected usable parent extent",
    )
    count = cut(coverage, origins)
    require(
        np.array_equal(count > 0, previous_count > 0)
        and np.all(count >= previous_count),
        "Lost or added prior signal positions",
    )
    scores = {}
    for name in MODES:
        a = read(name)
        require(not a[~valid].any(), "Nonzero scores outside valid.tif")
        scores[name] = cut(a, origins)
    return scores, count, files


def inputs(labels=None, *, maps=None, predictions=None, fetch=False, ct=None):
    """Return aligned [field,row,column] arrays in original P2 plan order."""
    data = support(labels, fetch)
    origins, regions, y, eligible, matched, old_count = data
    if ct is not None:
        verify_parent(ct, origins)
    old = previous(data, predictions)
    new, new_count, files = new_maps(origins, old_count, maps=maps)
    return origins, regions, y, eligible, matched, old, new, old_count, new_count, files


def ranks(y, x, audit):
    """AP at tied thresholds, AUROC by pair counts. Cross-check insertion ranks."""
    require(
        y.dtype == bool and x.dtype == np.uint8 and x.ndim == 1 and x.shape == y.shape,
        "Expected aligned target and score vectors",
    )
    p = np.bincount(x[y], minlength=256)
    n = np.bincount(x[~y], minlength=256)
    a = int(p.sum())
    b = int(n.sum())
    direct = rank(y, x.astype(np.float32))
    if not a or not b:
        require(direct == {"ap": None, "auroc": None}, "Undefined comparison reported")
        audit["null"] += 2
        return direct
    # Include every member of a byte tie at its threshold. Count wins against
    # lower-scoring negatives and award half a win for each tied pair.
    tp = np.cumsum(p[::-1])[::-1]
    total = np.cumsum((p + n)[::-1])[::-1]
    i = p > 0
    ap = math.fsum(p[i] * (tp[i] / total[i])) / a
    auc = int(p @ (2 * np.cumsum(n) - n)) / (2 * a * b)
    gap = max(abs(ap - direct["ap"]), abs(auc - direct["auroc"]))
    require(gap <= 2e-14, "Different AP or AUROC")
    audit["numeric"] += 2
    audit["max_error"] = max(audit["max_error"], gap)
    return direct


def delta(left, right):
    return {m: right[m] - left[m] if left[m] is not None else None for m in METRICS}


def panel(y, keep, old, new, audit):
    truth = y[keep]
    out = {"n": int(truth.size), "positives": int(truth.sum())}
    for tag, maps in (("prior", old), ("native", new)):
        row = {m: ranks(truth, maps[m][keep], audit) for m in MODES}
        row["full_minus_mirror"] = delta(row["mirror"], row["full"])
        out[tag] = row
    out["native_minus_prior"] = {
        m: delta(out["prior"][m], out["native"][m]) for m in MODES
    }
    return out


def within(fields, tag, metric, contrast="full_minus_mirror"):
    values = [f[tag][contrast][metric] for f in fields]
    d = [z for z in values if z is not None]
    return {
        "mixed": len(d),
        "undefined": len(values) - len(d),
        "wins": sum(z > 0 for z in d),
        "ties": sum(z == 0 for z in d),
        "losses": sum(z < 0 for z in d),
        "mean_delta": math.fsum(d) / len(d) if d else None,
    }


def summary(origins, regions, y, keep, old, new, same, audit):
    def grade(mask):
        return panel(y, mask, old, new, audit)

    fields = []
    for i, origin in enumerate(origins):
        row = panel(
            y[i],
            keep[i],
            {m: old[m][i] for m in MODES},
            {m: new[m][i] for m in MODES},
            audit,
        )
        fields.append({"origin": list(origin), "area": int(regions[i]), **row})
    out = {
        "pooled": grade(keep),
        "areas": [grade(keep & (regions == i)[:, None, None]) for i in range(1, 5)],
        "same_context": grade(keep & same),
        "added_context": grade(keep & ~same),
        "fields": fields,
        "within": {
            tag: {metric: within(fields, tag, metric) for metric in METRICS}
            for tag in ("prior", "native")
        },
    }
    out["within_context"] = {
        m: {k: within(fields, "native_minus_prior", k, m) for k in METRICS}
        for m in MODES
    }
    for pieces in (out["areas"], fields, [out["added_context"], out["same_context"]]):
        for key in ("n", "positives"):
            require(
                sum(item[key] for item in pieces) == out["pooled"][key],
                "Unbalanced support",
            )
    return out


def evaluate(
    origins, regions, y, eligible, matched, old, new, old_count, new_count, files
):
    shape = (len(origins), 128, 128)
    require(
        all(
            x.shape == shape and x.dtype == bool and not np.ma.isMaskedArray(x)
            for x in (y, eligible, matched)
        )
        and not np.any(matched & ~eligible)
        and len(set(map(tuple, origins))) == len(origins)
        and regions.shape == (len(origins),)
        and set(regions) == {1, 2, 3, 4},
        "Misaligned support or region identifiers",
    )
    require(
        all(set(maps) == set(MODES) for maps in (old, new))
        and all(
            x.dtype == np.uint8 and x.shape == shape and not np.ma.isMaskedArray(x)
            for x in [old_count, new_count, *old.values(), *new.values()]
        ),
        "Misaligned byte maps",
    )
    valid = old_count > 0
    require(
        np.all(new_count >= old_count)
        and np.array_equal(valid, new_count > 0)
        and np.all(valid[eligible])
        and old_count.max() <= 4
        and new_count.max() <= 9,
        "Lost support or invalid context counts",
    )
    same = old_count == new_count
    audit = {"numeric": 0, "null": 0, "max_error": 0.0}
    out = {"files": files, "audit": audit, "prior_sha256": ARCHIVE}
    for name, keep in (("matched", matched), ("fine", eligible)):
        out[name] = summary(origins, regions, y, keep, old, new, same, audit)
    out["fine_only"] = panel(y, eligible & ~matched, old, new, audit)
    out["coverage"] = {
        "prior_signal": int(valid.sum()),
        "parent_signal_in_fields": int((new_count > 0).sum()),
        "invalid_in_fields": int((~valid).sum()),
        "gained_signal": int(((new_count > 0) & ~valid).sum()),
        "lost_signal": int(((new_count == 0) & valid).sum()),
        "transitions": [
            {
                "prior": int(i),
                "parent": int(j),
                "fine": int((eligible & (old_count == i) & (new_count == j)).sum()),
                "matched": int((matched & (old_count == i) & (new_count == j)).sum()),
            }
            for i, j in product(
                np.unique(old_count[eligible]), np.unique(new_count[eligible])
            )
            if np.any(eligible & (old_count == i) & (new_count == j))
        ],
    }
    out["changes"] = {
        cohort + "_" + group: {m: changes(old[m], new[m], keep & where) for m in MODES}
        for cohort, keep in (
            ("all_valid", valid),
            ("matched", matched),
            ("fine", eligible),
        )
        for group, where in (("same", same), ("added", ~same))
    }
    audit["all_unchanged_context_within_one_byte"] = all(
        out["changes"]["all_valid_same"][m]["over_one"] == 0 for m in MODES
    )
    return out


def run(labels=None, **kwargs):
    result = evaluate(*inputs(labels, **kwargs))
    result["coverage"].update(
        parent_signal=14024871,
        parent_signal_outside_fields=14024871
        - result["coverage"]["parent_signal_in_fields"],
        parent_positions=math.prod(SHAPE),
        prior_windows=842,
        parent_windows=5184,
        active_parent_windows=3748,
    )
    result["source"] = {
        "old_float_sha256": FLOATS,
        "old_results_sha256": PREVIOUS,
        "old_ct_batches_sha256": BATCHES,
        "p2": ORIGINAL,
    }
    return result


def verify(answer):
    expected = json.loads((ROOT / "metrics.json").read_bytes())
    require(set(answer["files"]) == set(expected["files"]), "Different file roster")
    for name, row in answer["files"].items():
        require(
            row["pixels"] == expected["files"][name]["pixels"],
            f"Different decoded {name}. Use --out to save a local comparison",
        )
    require({**answer, "files": expected["files"]} == expected, "Different metrics")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--labels", type=Path, help="Also check original annotation cache")
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Allow missing pinned annotation objects to be retrieved for --labels",
    )
    p.add_argument(
        "--ct", type=Path, help="Also check parent CT and 842 earlier input windows"
    )
    p.add_argument(
        "--predictions", type=Path, help="Verify v2.14.0 fine.npz from this folder"
    )
    p.add_argument(
        "--pack-prior",
        type=Path,
        help="Rebuild the earlier maps from --predictions and stop",
    )
    p.add_argument(
        "--maps", type=Path, help="Compare a local directory of five replay TIFFs"
    )
    p.add_argument(
        "--out",
        type=Path,
        help="Write a new JSON instead of checking the published report",
    )
    a = p.parse_args()
    if a.pack_prior:
        if not a.predictions or a.fetch or a.labels or a.ct or a.maps or a.out:
            p.error("Use --pack-prior with --predictions alone")
        raw = pack(prior_floats(a.predictions, support()))
        require(sha256(raw).hexdigest() == ARCHIVE, "Unexpected archive encoding")
        with a.pack_prior.open("xb") as f:
            f.write(raw)
        print(ARCHIVE)
        return
    if a.fetch and not a.labels:
        p.error("Use --fetch only with an annotation cache")
    result = run(
        a.labels, fetch=a.fetch, maps=a.maps, predictions=a.predictions, ct=a.ct
    )
    if a.out:
        write(a.out, result)
    else:
        verify(result)
    for key in ("matched", "fine"):
        print(key, json.dumps(result[key]["pooled"], indent=2))


if __name__ == "__main__":
    main()
