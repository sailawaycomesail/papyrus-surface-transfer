# SPDX-License-Identifier: MIT
"""Replay ten native edits, regenerate the field planner, or compare with cached CT."""

import argparse
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import field_return as field
import fine_projection as fine
import fine_reader as scan
import numpy as np
from field_return import require
from local_source import checked, digest

import fieldmap_build as builder
import fieldmap_geometry as geom
import fieldmap_index as census
import fieldmap_view as view

ROOT = geom.ROOT
PIN = "b4cfc80fc03590d3df0dcf530879dfedfda92840837316663994ed82595cd4cf"
PAGE = ROOT / "fields.html"
FIRST = "20250511003658"


def manifest():
    return json.loads(checked(ROOT / "examples.json", PIN))


def unpack(dest):
    """Read only the fixed, hash-verified members into a new location."""
    info = manifest()
    archive = checked(ROOT / "examples.zip", info["zip_sha256"])
    with ZipFile(io.BytesIO(archive)) as z:
        require(z.namelist() == sorted(info["files"]), "Unexpected case inventory")
        for key, h in info["files"].items():
            name = Path(key)
            require(
                not name.is_absolute()
                and ".." not in name.parts
                and z.getinfo(key).file_size < 2_000_000,
                "Invalid member",
            )
            raw = z.read(key)
            require(digest(raw) == h, "Incorrect example file")
            target = dest / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as f:
                f.write(raw)
    return info["trials"]


def published_count(lo, hi):
    """Exact intersection with the 699 published payload hashes, independent of local cache."""
    counts = np.zeros(len(lo), dtype=int)
    for key in builder.known_pins():
        if key == scan.HEADER:
            continue
        p = np.array(list(map(int, key.split("/")[-3:])))
        counts += np.all((p >= lo) & (p < hi), axis=1)
    return counts


def pack(index, label):
    f = index["flags_" + label]
    allowed = f == 0
    a = index["lower_zyx_" + label][allowed]
    extent = index["shape_zyx_" + label][allowed]
    lo = a // 128
    hi = (a + extent + 127) // 128
    n = index["chunks_" + label][allowed]
    known = published_count(lo, hi)
    caution = index["caution_" + label][allowed]
    require(
        np.array_equal(n, (hi - lo).prod(axis=1)) and np.all(known <= n),
        "Incorrect payload count",
    )
    records = np.column_stack((a, extent, n, known, caution))
    require(np.all((records >= 0) & (records < 65536)), "Invalid plan")
    data = np.concatenate((f.ravel(), records.ravel())).astype("<u2")
    return {
        "rows": f.shape[0],
        "cols": f.shape[1],
        "grid": view.encode(data),
        "passed": int(allowed.sum()),
        "fullyPinned": int((known == n).sum()),
    }


def _array(path, shape):
    a = np.frombuffer(field.blob(path), dtype=np.uint8)
    return a.reshape(shape)


def check_raster(ct, grid, native, record):
    image = view.raster(ct, grid)
    diff = np.abs(image.astype(int) - native)
    require(
        digest(image.tobytes()) == record["sha256"]
        and np.count_nonzero(diff) == record["mismatch"]
        and diff.max() <= 1,
        "Portable and native rendering comparison changed",
    )
    return int(np.count_nonzero(diff))


def inspect(root, label, trial, index, ct=None):
    fid = trial["field_sha256"]
    base = _array(root / "base.u8", view.SHAPE)
    data = None
    check = {"cases": 0, "different": 0, "stock_changes": {}}
    for k, record in trial["cases"].items():
        edit = root / ("push-" + k + ".tifxyz")
        spec, ref, moved, cycle, reports = view.check_edit(root, edit, fid, True)
        rc = tuple(spec["center_rc"])
        require(
            label == spec["segment"]
            and spec["center_rc"] == trial["center"]
            and trial["ct_sha256"] == spec["ct_sha256"]
            and index["flags_" + label][rc] == 0
            and index["lower_zyx_" + label][rc].tolist() == spec["origin_xyz"][::-1]
            and index["shape_zyx_" + label][rc].tolist() == spec["shape_zyx"],
            "Example address mismatch",
        )
        for report in reports:
            pins = record["returned_xyz"][report["placement"]]
            require(
                report["changed"] == 25
                and report["boundary_moved"]
                and {r: frame["xyz_sha256"] for r, frame in report["frames"].items()}
                == pins,
                "Returned grid mismatch",
            )
        after = _array(root / ("push-" + k + ".u8"), view.SHAPE)
        for hashes, before, stroke in [
            (record["native_pixels_sha256"], base, after),
            (record["controls_sha256"], ref, moved),
        ]:
            require(
                digest(before.tobytes()) == hashes["base"]
                and digest(stroke.tobytes()) == hashes["stroke"] == hashes["store"],
                "Native evidence mismatch",
            )
        change = after.astype(int) - base
        counts = np.count_nonzero(change, axis=(1, 2)).tolist()
        require(
            counts == record["stock_change"]["changed_by_page"]
            and [change.min(), change.max()] == record["stock_change"]["range"],
            "Stock change mismatch",
        )
        check["stock_changes"][k] = sum(counts)
        check["cases"] += 1
        if data is None:
            zs = trial["z_local"]
            planes = _array(root / "xy.u8", (9, *spec["shape_zyx"][1:]))
            data = view.site(spec, ref, base, zs, planes)
            data.update(pack(index, label), fullDriver=trial["driver_completed"])
            if ct is not None:
                require(
                    digest(ct.tobytes()) == spec["ct_sha256"]
                    and np.array_equal(planes, ct[zs]),
                    "Unexpected CT section",
                )
                check["different"] += check_raster(
                    ct, ref, base, record["portable"]["base"]
                )
        if ct is not None:
            check["different"] += check_raster(
                ct, moved, after, record["portable"]["stroke"]
            )
        view.add_edit(data, k, ref, moved, base, after, cycle)
    return data, check


def run(cache=None):
    frames = {}
    index = census.load()
    with TemporaryDirectory() as td:
        scratch = Path(td)
        trials = unpack(scratch)
        require(
            sorted(trials) == index["segments"].tolist(), "Unexpected segment order"
        )
        cases = 0
        mismatch = 0
        changes = {}
        for label, trial in trials.items():
            ct = None
            if cache is not None:
                target = scratch / ("crop-" + label)
                rec = builder.build(label, trial["center"], cache=cache, output=target)
                require(
                    rec["field_sha256"] == trial["field_sha256"],
                    "Rebuilt field differs",
                )
                ct = field.volume(target, field.read_doc(target / "field.json"))
            data, stats = inspect(scratch / label, label, trial, index, ct)
            frames[label] = data
            cases += stats["cases"]
            mismatch += stats["different"]
            for key, n in stats["stock_changes"].items():
                changes[key] = changes.get(key, 0) + n
    require(
        cases == 10 and changes == {"1": 672028, "32": 424776, "48": 441835},
        "Trial counts changed",
    )
    body = view.page(frames)
    return body, {
        "meshes": len(frames),
        "edits": cases,
        "placements": 2 * cases,
        "geometry_pass": sum(v["passed"] for v in frames.values()),
        "fully_pinned": sum(v["fullyPinned"] for v in frames.values()),
        "changed_by_push_count": changes,
        "compared_with_ct": cache is not None,
        "different_by_one": mismatch if cache is not None else None,
        "bytes": len(body),
        "sha256": digest(body),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--verify", action="store_true", help="Compare with the released HTML"
    )
    group.add_argument("--output", type=Path, help="Write a new offline HTML map")
    group.add_argument(
        "--extract", type=Path, help="Extract reference geometry, strokes and images"
    )
    cli.add_argument(
        "--cache",
        type=Path,
        help="Also verify all images against an existing offline fine CT cache",
    )
    a = cli.parse_args()
    try:
        if a.extract:
            require(a.cache is None, "Use --cache with --verify or --output")
            dest = fine.new_path(a.extract)
            with TemporaryDirectory(dir=dest.parent) as td:
                stage = Path(td) / "inputs"
                trials = unpack(stage)
                fine.publish(stage, dest)
            print(json.dumps({"extracted": len(trials)}))
            return
        if a.output:
            path = fine.new_path(a.output)
            require(path.suffix == ".html", "Choose a new HTML file")
            if a.cache:
                require(
                    not path.resolve().is_relative_to(a.cache.resolve()),
                    "Keep output outside the cache",
                )
        body, report = run(a.cache)
        if a.verify:
            require(body == field.blob(PAGE), "Offline field map differs")
        else:
            with path.open("xb") as out:
                out.write(body)
        print(json.dumps(report, indent=2))
    except (BadZipFile, OSError, ValueError, TypeError, KeyError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
