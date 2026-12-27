# SPDX-License-Identifier: MIT
"""Replay previously studied fields and optional synthetic layouts with a CPU Villa reader.

A verified local cache supplies all real pixels. The optional layout exercise uses
real headers and generated values only. Omission tests modify disposable copies.
"""

import argparse
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import google_crc32c
import numpy as np
from numcodecs import blosc

from canvas_guard import Refused, index
import historical_crop as prior
from historical_reader import cases, local_assets, require
import mirror_decode as md
from mirror_index import CREDIT, DEMO, text
import paired_patch as pp

RESULT = Path(__file__).resolve().parent / "results" / "mirror" / "trial.json"
TEST = (5423, 3153, 97, 129)
BLANK = (5248, 3200, 128, 128)
EXTRA = (
    (5632, 2304, 128, 128),
    BLANK,
    (4736, 3968, 128, 128),
    (5503, 3199, 2, 2),
    (5504, 3200, 1, 1),
    (5423, 3153, 81, 47),
    (5376, 3072, 256, 256),
)


def equal(a, b):
    return a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)


def _write(root, key, data):
    p = root / key
    p.parent.mkdir(exist_ok=True, parents=True)
    with p.open("xb") as f:
        f.write(data)


def reference(root, fields, labels, window):
    """Gather each coordinate from raw image tiles and separately decoded level 2."""
    y, x, h, w = window
    yy, xx = np.indices((h, w))
    yy += y
    xx += x
    src_y = yy // 128 * 128
    src_x = xx // 128 * 128
    out = {
        k: np.empty(((109,) if k == "image" else ()) + (h, w), dtype="u1")
        for k in prior.ROLES
    }
    for key in set(zip(src_y.ravel(), src_x.ravel())):
        y0, x0 = key
        use = (src_y == y0) & (src_x == x0)
        tiles = prior._direct(root, fields[key], labels)
        for name, tile in tiles.items():
            out[name][..., use] = tile[..., yy[use] - y0, xx[use] - x0]
    return out


def _sparse(root, fields, labels):
    """Check level-0 inner fill declarations against the complete level-2 read."""
    counts = {}
    for role in prior.ANNOTATIONS:
        data = (root / prior.annotation(role) / "0/c/0/0").read_bytes()
        trailer = data[-4 - 16 * 50 * 41 : -4]
        require(
            google_crc32c.value(trailer) == int.from_bytes(data[-4:], "little"),
            "Changed shard index.",
        )
        entries = np.frombuffer(trailer, dtype="<u8").reshape(50, 41, 2)
        fill = {
            p for p in fields if (entries[p[0] // 128, p[1] // 128] == md.FILL).all()
        }
        zero = {p for p in fields if not labels[p][role].any()}
        require(fill == zero, "Sparse and blank sets differ.")
        counts[role] = len(fill)
    return counts


def _unchecked(root, window):
    """Control only. Deliberately bypass the byte guard on a temporary copy."""
    label, image, _ = local_assets(root, DEMO)
    with label.open_paired(image=image, level=2) as reader:
        targets = reader.read(window[:2], window[2:]).targets
        im, lab = targets["image"], targets["label"]
        require(im.valid.all() and lab.valid.all(), "Validity behavior changed.")
        return {
            "image": im.data[0].copy(),
            "label": lab.data[0].copy(),
            **{k: lab.masks[k][0].copy() for k in prior.ANNOTATIONS[1:]},
        }


def _omit(root, window):
    """Leave out each required object, restore and test against both readers."""
    with TemporaryDirectory() as tmp:
        target = Path(tmp)
        doc = pp.stage(pp.plan(DEMO, window), root, target)
        original = pp.arrays(target, doc, "compare")
        items = doc["objects"]
        controls = {}
        for obj in items:
            p = target / obj["key"]
            saved = p.read_bytes()
            p.unlink()
            damaged = pp.stage(pp.plan(DEMO, window), target, None)
            require(
                not damaged["summary"]["complete"]
                and damaged["summary"]["verified"] == len(items) - 1,
                "Dropped file was missed.",
            )
            if obj["role"] != "header":
                values = _unchecked(target, window)
                changes = {
                    k: int(np.count_nonzero(a != values[k]))
                    for k, a in original.items()
                }
                role = obj["role"]
                field = "label" if role == "inklabels" else role
                require(
                    all(v == 0 for k, v in changes.items() if k != field),
                    "Other arrays changed.",
                )
                key = role
                if role == "image":
                    key += " " + ",".join(map(str, obj["tile"]))
                controls[key] = changes[field]
            _write(target, obj["key"], saved)
            restored = pp.stage(pp.plan(DEMO, window), target, None)
            require(
                equal(original, pp.arrays(target, restored, "compare")),
                "Restoration mismatch.",
            )
        return {
            "window": window,
            "objects": len(items),
            "bytes": doc["summary"]["listed_bytes"],
            "single_omissions_refused": len(items),
            "restored_matches": len(items),
            "complete": pp.measure(original),
            "valid_label_positions_per_unchecked_read": window[2] * window[3],
            "changed_values_by_missing_payload": controls,
        }


def real(cache):
    fields = {tuple(r["origin"]): r for r in prior.choose(None)}
    cross = [
        (y + 47, x + 81, 97, 129)
        for y, x in sorted(fields)
        if all((y + i, x + j) in fields for i in (0, 128) for j in (0, 128))
    ]
    require(
        len(fields) == 78 and len(cross) == 48 and TEST in cross, "Unexpected sample."
    )
    with TemporaryDirectory() as temp:
        root = Path(temp)
        sources = prior._stage(pp.base_path(cache), list(fields.values()), False, root)
        labels = prior._direct_labels(root, list(fields.values()))
        filled = _sparse(root, fields, labels)
        marks = []
        for window in [*cross, *EXTRA]:
            truth = reference(root, fields, labels, window)
            # Stage a minimal verified copy so unrelated neighbors cannot mask errors.
            with TemporaryDirectory() as room:
                out = Path(room)
                doc = pp.stage(pp.plan(DEMO, window), root, out)
                values = pp.arrays(out, doc, "compare")
                require(equal(truth, values), "Independent crop mismatch.")
                marks.append([*window, int(np.count_nonzero(values["label"]))])
        return {
            "cache": sources,
            "segment": DEMO,
            "fields": len(fields),
            "sparse_inner_fields": filled,
            "crossing_count": len(cross),
            "other_count": len(EXTRA),
            "comparisons": "The first 48 windows overlap. All use previously examined pixels. Each direct read matched Villa and the separate level-2 reference.",
            "windows_row_column_height_width_marked": marks,
            "missing": [_omit(root, TEST), _omit(root, BLANK)],
        }


def _compress(a):
    return blosc.compress(
        np.ascontiguousarray(a).ravel(),
        cname=b"zstd",
        clevel=3,
        shuffle=blosc.BITSHUFFLE,
    )


def shard(canvas, tiles):
    """Generate a complete v3 enclosing shard, including sparse inner entries."""
    nr, nc = ((n + 511) // 512 for n in canvas)
    table = np.full((nr, nc, 2), md.FILL, dtype="<u8")
    payload = bytearray()
    for pos, data in tiles.items():
        a = np.zeros((512, 512), dtype="u1")
        a[::4, ::4] = data
        buf = _compress(a)
        table[pos] = len(payload), len(buf)
        payload.extend(buf)
    trailer = table.tobytes()
    return bytes(payload) + trailer + struct.pack("<I", google_crc32c.value(trailer))


def _generated(row, root):
    """An asymmetric pattern distinguishes origin, shape, axis and mask errors."""
    sid = row["segment"]
    d, ny, nx = row["target"]["shape_zyx"]
    base = row["target"]["key"] + "/2/"
    compressed = sid == "20240304141531"
    sep = "." if compressed else "/"
    expected = {"image": np.empty((d, 256, 256), dtype="u1")}
    for r, c in np.ndindex(2, 2):
        z, y, x = np.ogrid[:d, :128, :128]
        tile = ((z * 3 + y * 5 + x + (8 + r * 2 + c) * 91) % 249).astype("u1")
        expected["image"][:, r * 128 : r * 128 + 128, c * 128 : c * 128 + 128] = tile
        _write(
            root,
            base + sep.join(("0", str(r), str(c))),
            _compress(tile) if compressed else tile.tobytes(),
        )
    for j, name in enumerate(cases()[sid]["arrays"]):
        prefix = row["labels"]["key"].rsplit("/", 1)[0] + "/" + name + ".zarr/0/c/0/0"
        tiles = {}
        a = np.zeros((256, 256), dtype="u1")
        for r, c in np.ndindex(2, 2):
            if j == 0 and (r, c) == (0, 1):
                continue
            y, x = np.indices((128, 128))
            data = (((y * (j + 1) + x + r + c * 3) % (j + 7)) < j + 2).astype(
                "u1"
            ) * 255
            a[r * 128 : r * 128 + 128, c * 128 : c * 128 + 128] = data
            tiles[r, c] = data
        _write(root, prefix, shard((ny, nx), tiles))
        expected["label" if j == 0 else name] = a
    return {k: a[..., 47:144, 81:210] for k, a in expected.items()}


def synthetic(headers, fetch=False):
    if fetch:
        require(not headers.is_symlink(), "Use a dedicated descriptor folder.")
        headers.mkdir(parents=True, exist_ok=True)
    headers = pp.base_path(headers)
    rows = []
    for row in index():
        sid = row["segment"]
        specs = [
            s
            for s in pp.plan(sid, (47, 81, 97, 129))["objects"]
            if s["role"] == "header"
        ]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for s in specs:
                key = s["key"]
                state, data = pp.check_item(s, headers, False, False)
                if state == "missing" and fetch:
                    _, data = pp.check_item(s, None, True, True)
                    _write(headers, key, data)
                require(data is not None, "Missing or changed local headers.")
                _write(root, key, data)
            truth = _generated(row, root)
            result = md.compare(root, row, (47, 81), (97, 129))
            require(equal(truth, result), "Synthetic layout failed.")
            rows.append(
                {"segment": sid, "descriptors": len(specs), "layers": sorted(result)}
            )
    return {
        "inputs": "Public descriptors, generated pixels only. No measured image or label payloads.",
        "descriptors": sum(k["descriptors"] for k in rows),
        "verified": rows,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cache",
        type=Path,
        required=True,
        help="Complete 110-object historical_crop cache",
    )
    p.add_argument(
        "--headers",
        type=Path,
        help="Optionally exercise all 16 layouts with synthetic pixels and real headers",
    )
    p.add_argument(
        "--fetch-headers",
        action="store_true",
        help="Fetch only missing public descriptors in a dedicated folder",
    )
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    if args.fetch_headers and args.headers is None:
        p.error("Use --headers with --fetch-headers.")
    try:
        if args.fetch_headers:
            h = args.headers.resolve()
            c = args.cache.resolve()
            require(
                not h.is_relative_to(c) and not c.is_relative_to(h),
                "Use separate cache and header folders.",
            )
        want = json.loads(RESULT.read_bytes())
        doc = {"credit": CREDIT, "real": real(args.cache)}
        if args.headers is not None:
            doc["synthetic"] = synthetic(args.headers, args.fetch_headers)
        for k, val in doc.items():
            require(
                text(val) == text(want[k]), "Replay changed. Check the input versions."
            )
        if args.json:
            print(text(doc), end="")
        else:
            print(
                "48 crossing windows and 7 controls matched. All 63 single-file omissions were refused and all restorations matched."
            )
            if args.headers is not None:
                print(
                    "16 synthetic layouts matched with 374 public descriptors and generated pixels."
                )
    except Refused as e:
        p.exit(1, "STOP. " + str(e) + "\n")
    except Exception:  # noqa: BLE001 - Villa errors can include private file paths.
        p.exit(
            1,
            "STOP. Check the cache, native Villa build, dependencies and requested source access.\n",
        )


if __name__ == "__main__":
    main()
