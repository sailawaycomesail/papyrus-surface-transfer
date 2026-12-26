# SPDX-License-Identifier: MIT
"""Plan or build a local PHerc0343P fine field at one parent-grid control."""

from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

import field_desktop
import field_project
import field_return as field
import fine_projection as fine
import fine_reader as raw
import numpy as np
import requests
from field_return import require
from fieldmap_geometry import FINE, ROOT, SEGMENTS, geometry, square
from local_source import checked, digest

MIB = 1024**2
PANEL_PIN = "b5309c30de4968bc0b0b0d585ba049bec0468a6682d72ba87e3266c4c712ca9b"
SOURCES_PIN = "5c34bc6b706de18c0909705cf7b2a1e5994e4013205af71f59cbda1b846a1daa"
KNOWN_PIN = "6270ab7d06cab2cf31694167e2101bc8977f41cbbc3927d61ae85189f2fea6d5"
PRIOR = Path(raw.__file__).resolve().parent / "results"
CREDIT = "Vesuvius Challenge and contributors. CC BY-NC 4.0. Crops and processing by OpenAI Codex agents."


def published():
    """Authenticate the mapping alone, independent of other trial metadata."""
    pins = field.read_doc(ROOT / "trials.json")["sha256"]
    body = json.dumps(pins, sort_keys=True, separators=(",", ":")).encode()
    require(
        digest(body) == SOURCES_PIN
        and len(pins) == 101
        and pins.get(raw.HEADER) == raw.HEADER_PIN,
        "Changed trial source pins",
    )
    return pins


def known_pins():
    """Combine the panel, earlier paired comparisons and bundled fine crop by exact key."""
    pins = published()
    for name, pin, crop in [
        (
            "fine_compare/manifest.json",
            "d98173b61ecf563f68e2f1f77a4d5d4773e6e8a22947d3a5d874c4973ad771cd",
            False,
        ),
        (
            "fine_field/crop.json",
            "1adbc1a194576b1210679c96b03eedfe5fb536a52e53c696e65569e135688e02",
            True,
        ),
    ]:
        record = json.loads(checked(PRIOR / name, pin))
        earlier = record["source_objects"]["sha256"] if crop else record["sources"]
        for key, value in earlier.items():
            require(
                pins.setdefault(key, value) == value,
                "Inconsistent published CT receipts",
            )
    body = json.dumps(pins, sort_keys=True, separators=(",", ":")).encode()
    require(
        len(pins) == 700 and digest(body) == KNOWN_PIN, "Wrong merged scan inventory"
    )
    return pins


def plan(segment, center):
    """Return integer origin XYZ, shape ZYX and scale XY. No cache or network."""
    origin, shape = geometry(ROOT, segment).envelope(center)
    return origin, shape, list(FINE)


def _separate(a, b):
    x, y = a.resolve(), b.resolve()
    require(
        not x.is_relative_to(y) and not y.is_relative_to(x),
        "Separate cache, source and output directories",
    )


def _paths(cache, output, appimage):
    require(cache is not None or output is None, "Supply --cache to build a field")
    require(appimage is None or output is not None, "Use --appimage with --output")
    if cache is not None:
        cache = fine.check_path(cache)
        require(
            not cache.exists() or cache.is_dir(), "Use a directory for the CT cache"
        )
        _separate(cache, ROOT)
    if output is not None:
        output = fine.new_path(output)
        _separate(output, cache)
        _separate(output, ROOT)
    if appimage is not None:
        # Fail before requesting CT on a wrong image. field_desktop also authenticates
        # the exact private snapshot it extracts, eliminating a path-replacement race.
        appimage = fine.check_path(appimage)
        require(
            appimage.is_file() and appimage.stat().st_size == field_desktop.IMAGE_BYTES,
            "Supply the verified Linux VC3D AppImage",
        )
        with appimage.open("rb") as stream:
            require(
                file_digest(stream, "sha256").hexdigest() == field_desktop.IMAGE_SHA256,
                "Wrong VC3D AppImage SHA-256",
            )
    return cache, output, appimage


class _Reader(raw.Reader):
    """Require published hashes wherever known. Use reader sidecars for all others."""

    def __init__(self, cache, budget, pins):
        super().__init__(cache, budget=budget, workers=1)
        self.published = pins

    def _pin(self, key):
        return self.published.get(key, super()._pin(key))


def _inspect(reader, source, pins):
    missing = []
    unobserved = []
    for key in source["objects"]:
        if reader is None:
            data, expected = None, pins.get(key)
        else:
            # A corrupt existing entry is never classified as a download candidate.
            data, expected = reader._cached(key)
        if data is None:
            missing.append(key)
            if expected is None:
                unobserved.append(key)
    return missing, unobserved


def _mib(n):
    return (n + MIB - 1) // MIB


def _prepare(segment, center, cache, fetch, max_mib):
    origin, shape, scale = plan(segment, center)
    lo = origin[::-1]
    box = [lo, np.add(lo, shape).tolist()]
    require(
        (np.array(lo) >= 0).all() and (np.array(box[1]) <= raw.SHAPE).all(),
        "Crop would need padding beyond the scan",
    )
    source = raw.prepare([box])
    panel = published()
    pins = known_pins()
    budget = max_mib * MIB if fetch else 0
    reader = None if cache is None else _Reader(cache, budget, pins)
    missing, unobserved = _inspect(reader, source, pins)
    needed = sum(raw._size(k) for k in missing)
    keys = source["objects"]
    unpublished = [key for key in keys if key not in pins]
    row, col = center
    command = (
        f"python fieldmap_build.py {segment} {row} {col} --cache fine-cache "
        f"--fetch --max-mib {_mib(source['bytes_upper'])} --output field-{segment}-r{row}-c{col}"
    )
    result = {
        "format": "pherc0343p-field-build-1",
        "sample": fine.SAMPLE,
        "segment": segment,
        "center_rc": list(center),
        "grid_origin_rc": [row - 2, col - 2],
        "scale": scale,
        "origin_xyz": origin,
        "shape_zyx": shape,
        "box_zyx": box,
        "ct_voxels": int(np.prod(shape)),
        "padded_bytes": int(np.prod(((np.array(shape) + 63) // 64) * 64)),
        "source_plan": source,
        "source_pins_sha256": SOURCES_PIN,
        "published_chunks": source["chunk_count"] - len(unpublished),
        "known_pins_sha256": KNOWN_PIN,
        "panel_chunks": sum(key in panel for key in keys[1:]),
        "outside_panel": [key for key in keys if key not in panel],
        "outside_published": unpublished,
        "missing_before": missing,
        "missing_bytes_before": needed,
        "required_mib": _mib(needed),
        "cache_checked": reader is not None,
        "example_command": command,
        "budget_bytes": budget,
        "credit": CREDIT,
        "built": False,
    }
    if fetch:
        require(
            needed <= budget,
            f"Need {needed} payload bytes including any missing header. Use --max-mib {_mib(needed)} or more. No requests sent.",
        )
        if missing:
            # Reject unusable target paths before the first request, including
            # the reader's final receipt directory.
            destinations = {reader._path(key).parent for key in missing}
            destinations.add(reader.cache / "receipts")
            folders = {p for target in destinations for p in (target, *target.parents)}
            require(
                all(
                    not p.is_symlink() and (not p.exists() or p.is_dir())
                    for p in folders
                ),
                "Invalid cache directory or symbolic link",
            )
            receipt = reader.fetch([box])
            require(
                receipt["plan"] == source and receipt["sha256"] == reader.reads,
                "Unexpected download receipt",
            )
    result["charged_bytes"] = budget - reader.remaining if reader else 0
    result["sha256"] = dict(reader.reads) if reader else {}
    result["first_observed"] = [k for k in unobserved if k in result["sha256"]]
    result["verified"] = set(result["sha256"]) == set(keys)
    require(not fetch or result["verified"], "Incomplete download")
    return reader, result


def _write(dest, report, ct):
    segment = report["segment"]
    parent = geometry(ROOT, segment).original["fine"]
    center = report["center_rc"]
    patch = parent[square(parent.shape[:2], center, 2)]
    r, c = center
    origin = report["origin_xyz"]
    scale = report["scale"]
    local = (patch.astype(float) - origin).astype("<f4")
    require(
        np.array_equal(local.astype(float) + origin, patch), "Lossy XYZ translation"
    )
    sha = digest(ct.tobytes())
    parent_sha = digest(parent.tobytes())
    x, y, z = origin
    vol = f"ct-{fine.SAMPLE}-{raw.VOLUME}-x{x}-y{y}-z{z}-{sha[:12]}"
    title = f"fine-base-{segment}-{parent_sha[:12]}-r{r}-c{c}"
    dest.mkdir()
    pitch = report["source_plan"]["pitch_um"]
    field_project.write_volume(ct, dest / "ct.zarr", vol, pitch)
    field_project.grid_files(dest / "local.tifxyz", local, scale, title)
    meta = fine.write_grid(
        dest / "parent.tifxyz",
        parent,
        f"{segment}-base-on-{raw.VOLUME}",
        raw.VOLUME,
        scale,
    )
    spec = {
        "format": "villa-field-1",
        "sample": fine.SAMPLE,
        "segment": segment,
        "target": raw.VOLUME,
        "level": 0,
        "method": "base",
        "voxel_um": pitch,
        "shape_zyx": list(ct.shape),
        "origin_xyz": origin,
        "ct_sha256": sha,
        "grid_origin_rc": report["grid_origin_rc"],
        "center_rc": center,
        "scale": scale,
        "volume": vol,
        "surface": title,
        "parent_directory": meta["uuid"] + ".tifxyz",
        "local_shape_rc": [5, 5],
        "parent_shape_rc": list(parent.shape[:2]),
        "parent_files": field_project.files(dest / "parent.tifxyz"),
        "local_files": field_project.files(dest / "local.tifxyz"),
        "credit": CREDIT,
    }
    field.store_doc(dest / "field.json", spec)
    report.update(
        ct_sha256=sha,
        volume=vol,
        surface=title,
        surface_uuid=field.numeric_id(spec),
        parent_sha256=parent_sha,
        local_sha256=digest(local.tobytes()),
        field_sha256=digest(field.blob(dest / "field.json")),
    )
    return spec


def _validate(folder, report, spec, ct):
    saved, grid, _, controls = field.load_field(folder)
    require(
        saved == spec
        and digest(field.blob(folder / "field.json")) == report["field_sha256"]
        and digest(controls.tobytes()) == report["local_sha256"]
        and digest(grid.tobytes()) == report["parent_sha256"]
        and np.array_equal(ct, field.volume(folder, saved)),
        "Field round trip failed",
    )
    if "desktop" in report:
        stored, meta = field.read_store(folder / "surfaces.vcobj", spec)
        require(stored.tobytes() == controls.tobytes(), "Stored controls differ")
        _, proof = field.apply(spec, grid, controls, stored, meta)
        require(proof["changed"] == 0, "Unexpected initial edit")


def build(
    segment,
    center,
    *,
    cache=None,
    fetch=False,
    max_mib=None,
    output=None,
    appimage=None,
):
    """Plan, populate a bounded cache, or build a field. Network is strictly opt-in."""
    require(type(fetch) is bool, "Use a Boolean fetch flag")
    require(not fetch or cache is not None, "Supply --cache with --fetch")
    require(
        (fetch and type(max_mib) is int and max_mib > 0)
        or (not fetch and max_mib is None),
        "Use --fetch and a positive integer --max-mib together",
    )
    cache, output, appimage = _paths(cache, output, appimage)
    reader, report = _prepare(segment, center, cache, fetch, max_mib)
    if output is None:
        return report
    require(
        report["verified"],
        f"Missing {len(report['missing_before'])} objects. Use --fetch --max-mib {report['required_mib']} or populate the cache first.",
    )
    ct = reader.read(*report["box_zyx"])
    require(
        reader.reads == report["sha256"]
        and list(ct.shape) == report["shape_zyx"]
        and ct.dtype == np.uint8,
        "Unexpected source data",
    )
    report["ct_nonzero"] = int(np.count_nonzero(ct))
    require(report["ct_nonzero"] > 0, "The entire CT crop is zero")
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "field"
        spec = _write(stage, report, ct)
        if appimage is not None:
            desktop = Path(temp) / "project"
            report["desktop"] = field_desktop.build(stage, desktop, appimage)
            stage = desktop
        _validate(stage, report, spec, ct)
        fine.publish(stage, output)
    report["built"] = True
    return report


def verify_panel(cache, appimage=None):
    """Rebuild all eight reference fields offline and compare their immutable identities."""
    book = json.loads(checked(ROOT / "build.json", PANEL_PIN))
    require(
        book["source_pins_sha256"] == SOURCES_PIN
        and set(book["fields"]) == set(SEGMENTS)
        and book["appimage_sha256"] == field_desktop.IMAGE_SHA256,
        "Unexpected trial panel",
    )
    used = set()
    fields = {}
    for segment, row in sorted(book["fields"].items()):
        with TemporaryDirectory() as tmp:
            report = build(
                segment,
                row["center_rc"],
                cache=cache,
                output=Path(tmp) / "field",
                appimage=appimage,
            )
        for name, value in row.items():
            if name == "desktop":
                if appimage is not None:
                    require(
                        all(report[name][k] == v for k, v in value.items()),
                        "Desktop check differs for " + segment,
                    )
            else:
                require(report[name] == value, f"{segment} differs at {name}")
        require(
            not report["outside_panel"] and not report["missing_before"],
            "Unpinned panel input",
        )
        used.update(report["sha256"])
        fields[segment] = report["field_sha256"]
    require(used == set(published()), "Incomplete trial coverage")
    return {
        "fields": fields,
        "verified_chunks": len(used) - 1,
        "verified_header": True,
        "desktop_checked": appimage is not None,
        "credit": CREDIT,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("segment", nargs="?", help="PHerc0343P segment ID")
    cli.add_argument("row", nargs="?", type=int, help="Zero-based control row")
    cli.add_argument("col", nargs="?", type=int, help="Zero-based control column")
    cli.add_argument(
        "--cache",
        type=Path,
        help="Separate fine_reader CT cache. Offline unless --fetch.",
    )
    cli.add_argument(
        "--fetch",
        action="store_true",
        help="Allow missing public level-zero objects to be downloaded",
    )
    cli.add_argument(
        "--max-mib", type=int, help="Maximum new payload MiB including the header"
    )
    cli.add_argument(
        "--output",
        type=Path,
        metavar="NEW",
        help="Build in a new directory. Omit to plan or populate the cache.",
    )
    cli.add_argument(
        "--appimage",
        type=Path,
        help="Build a stock VC3D project with this verified Linux image",
    )
    cli.add_argument(
        "--verify-panel",
        action="store_true",
        help="Rebuild and check all eight published fields offline",
    )
    a = cli.parse_args()
    try:
        address = (a.segment, a.row, a.col)
        if a.verify_panel:
            require(
                a.cache is not None
                and all(x is None for x in address)
                and a.max_mib is None
                and not a.fetch
                and a.output is None,
                "Use --verify-panel --cache DIR [--appimage FILE] alone",
            )
            result = verify_panel(a.cache, a.appimage)
        else:
            require(
                None not in address, "Supply SEGMENT ROW COL, or use --verify-panel"
            )
            result = build(
                a.segment,
                [a.row, a.col],
                cache=a.cache,
                fetch=a.fetch,
                max_mib=a.max_mib,
                output=a.output,
                appimage=a.appimage,
            )
    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        RuntimeError,
        requests.RequestException,
        sqlite3.Error,
        subprocess.SubprocessError,
    ) as error:
        cli.error(str(error))
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
