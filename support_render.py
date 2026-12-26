# SPDX-License-Identifier: MIT
"""Check a saved PHerc0343P edit and render two supported depth stacks offline."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import tifffile

import compact_field
import compact_return
import field_desktop
import field_project
import field_return as field
import fieldmap_build as builder
import fieldmap_geometry as geo
import fieldmap_return
import fine_native as native
import fine_projection as fine
import fine_reader as raw
import fine_return
from field_return import require
from local_source import checked, digest
import support_plan as support

CREDIT = (
    "PHerc0343P, Vesuvius Challenge and contributors, CC BY-NC 4.0. "
    "Render recovery by OpenAI Codex agents. No inference of ink or sheet identity."
)


def _unique(pairs):
    require(len(pairs) == len(dict(pairs)), "Duplicate JSON field")
    return dict(pairs)


def load_report(path):
    """Use a separate trusted build report, saved when creating the pristine field."""
    path = fine.check_path(path)
    fine_return._small(path)
    doc = json.loads(field.blob(path), object_pairs_hook=_unique)
    require(
        isinstance(doc, dict)
        and doc.get("built") is True
        and doc.get("verified") is True,
        "Use the JSON from a verified build with --output",
    )
    return doc


def _box(origin_xyz, shape_zyx):
    start = list(origin_xyz)[::-1]
    return [start, np.add(start, shape_zyx).tolist()]


def _pins(report, spec, expected):
    require(
        report.get("field_sha256") == expected,
        "Build report belongs to a different project",
    )
    for key in ("segment", "center_rc", "shape_zyx", "origin_xyz"):
        require(report[key] == spec[key], "Wrong build " + key)
    box = _box(spec["origin_xyz"], spec["shape_zyx"])
    source = raw.prepare([box])
    require(
        report["source_plan"] == source and report["box_zyx"] == box,
        "Wrong source plan",
    )
    pins = report["sha256"]
    require(
        isinstance(pins, dict)
        and set(pins) == set(source["objects"])
        and pins.get(raw.HEADER) == raw.HEADER_PIN,
        "Incomplete source pins",
    )
    # Only the full checkout accepts external build receipts. The offline
    # starter uses its own manifest and does not need these trial records.
    known = dict(builder.known_pins())
    for extra in (
        compact_field.history()["sha256"],
        json.loads(
            checked(compact_field.ROOT / "trial/objects.json", compact_field.TRIAL)
        )["sha256"],
        json.loads(
            checked(
                Path(__file__).resolve().parent / "results/support/trial/objects.json",
                "7a0218aa5afa8ef67088c7383364c7d0d54c6299bbb2a30d5c2f53c2d6c34d38",
            )
        )["sha256"],
    ):
        for k, v in extra.items():
            require(known.setdefault(k, v) == v, "Conflicting published pins")
    for k, v in pins.items():
        require(
            isinstance(v, str)
            and len(v) == 64
            and all(ch in "0123456789abcdef" for ch in v)
            and v == known.get(k, v),
            "Invalid or conflicting source pin",
        )
    return pins


def _standard(root, pin):
    g, spec, parent, base = fieldmap_return.read(root, geo.ROOT, pin)
    for f in fine.check_path(root / "ct.zarr").iterdir():
        fine_return._small(f)
    volume = field.volume(root, spec)
    require(volume.any(), "Empty source crop")
    rep = builder.build(spec["segment"], spec["center_rc"])
    with TemporaryDirectory() as tmp:
        dest = Path(tmp) / "clean"
        made = builder._write(dest, rep, volume)
        require(
            made == spec and rep["field_sha256"] == pin,
            "Expected an original fieldmap_build project",
        )
        q = dest / "ct.zarr"
        z = root / "ct.zarr"
        require(
            sorted(p.name for p in q.iterdir()) == sorted(p.name for p in z.iterdir())
            and all(field.blob(p) == field.blob(z / p.name) for p in q.iterdir()),
            "Changed CT layout or padding",
        )
    return g, spec, parent, base


@dataclass
class Case:
    spec: dict
    base: np.ndarray
    edited: np.ndarray
    original_ct: np.ndarray
    pins: dict | None
    receipt: dict

    def crop(self, cache=None):
        """Return a supported local CT and two rebased fields. Never contacts the network."""
        proposal = self.receipt["plan"]
        require(
            proposal["status"] != "blocked", "No supported crop. " + proposal["reason"]
        )
        new = proposal["origin_xyz"]
        original = self.spec["origin_xyz"]
        shape = proposal["shape_zyx"]
        enlarged = proposal["status"] == "extended"
        if enlarged or cache is not None:
            require(
                cache is not None and self.pins is not None,
                "Supply --cache and the original --build-report to read native blocks",
            )
            box = _box(new, shape)
            require(
                set(raw.prepare([box])["objects"]) == set(self.pins),
                "Source set changed",
            )
            reader = raw.Reader(
                fine.check_path(cache), budget=0, workers=1, pins=self.pins
            )
            ct = reader.read(*box)
            require(reader.reads == self.pins, "Incomplete source read")
            off = (np.subtract(original, new))[::-1]
            require((off >= 0).all(), "Unexpected loss of the original crop")
            crop = tuple(
                slice(i, i + n)
                for i, n in zip(off, self.original_ct.shape, strict=True)
            )
            require(
                np.array_equal(ct[crop], self.original_ct),
                "Native data and original CT differ",
            )
        else:
            ct = self.original_ct
        grids = tuple(
            support.rebase(q, original, new) for q in (self.base, self.edited)
        )
        require(list(ct.shape) == shape and ct.dtype == np.uint8, "Incorrect output CT")
        return ct, grids


def inspect(root, edit, *, expected=None, build_report=None, include_rim=False):
    """Require a pinned field, a closed store or complete export, and both geometry checks."""
    require(type(include_rim) is bool, "Invalid rim flag")
    root = fine.check_path(root)
    source = fine.check_path(edit)
    report = load_report(build_report) if build_report is not None else None
    if expected is None and report is not None:
        expected = report["field_sha256"]
    manifest = root / "field.json"
    fine_return._small(manifest)
    require(
        digest(field.blob(manifest)) == expected,
        "Supply the original project pin or trusted build report",
    )
    meta = field.read_doc(manifest)
    normal = compact_field.plan(meta["segment"], meta["center_rc"])
    if meta["origin_xyz"] == normal["canonical_box_zyx"][0][::-1]:
        g, spec, parent, base = _standard(root, expected)
        source_kind = "standard"
    else:
        g, spec, parent, base = compact_return.read(root, expected)
        source_kind = "compact"
    pins = _pins(report, spec, expected) if report is not None else None
    edited, header, mode = fine_return.local_edit(spec, source)
    result, info = field.apply(
        spec, parent, base, edited, header, include_rim=include_rim
    )
    hashes = {}
    for method in geo.METHODS:
        frames, _ = geo.project(g, spec["center_rc"], result, method)
        hashes[method] = {role: digest(data.tobytes()) for role, data in frames.items()}
    require(digest(field.blob(manifest)) == expected, "Field manifest changed")
    ct = field.volume(root, spec)
    receipt = {
        "format": "pherc0343p-support-1",
        "segment": spec["segment"],
        "center_rc": spec["center_rc"],
        "input_mode": mode,
        "source_kind": source_kind,
        "field_sha256": expected,
        "edit_sha256": digest(edited.tobytes()),
        "original_origin_xyz": spec["origin_xyz"],
        "original_shape_zyx": spec["shape_zyx"],
        "changed_controls": info["changed"],
        "max_motion_voxels": info["max_motion_voxels"],
        "returned_xyz_sha256": hashes,
        "plan": support.plan(base, edited, spec["origin_xyz"], spec["shape_zyx"]),
        "credit": CREDIT,
    }
    return Case(spec, base, edited, ct, pins, receipt)


def render(ct, grids, image):
    """Use a disposable, network-isolated VC3D working copy. Never open a live project."""
    require(1 <= len(grids) <= 2, "Expected one or two render grids")
    with TemporaryDirectory() as td:
        work = Path(td) / "work"
        work.mkdir()
        cmd = native.app_command(fine.check_path(image), work)
        volume = "render-" + digest(ct.tobytes())[:16]
        field_project.write_volume(ct, work / "ct.zarr", volume, 2.215)
        result = []
        for name, folder, grid in zip(
            ("base", "stroke")[: len(grids)],
            ("local", "example-edit")[: len(grids)],
            grids,
            strict=True,
        ):
            fine.write_grid(
                work / (folder + ".tifxyz"), grid, "render-" + name, volume, geo.FINE
            )
            stack = native.render(cmd, work, {"volume": volume}, name)
            require(
                stack.shape == native.SHAPE and stack.dtype == np.uint8,
                "Wrong native stack",
            )
            result.append(stack)
        return tuple(result)


def _store(stage, name, stack):
    require(stack.dtype == np.uint8 and stack.shape == native.SHAPE, "Bad stack")
    f = stage / (name + ".tif")
    tifffile.imwrite(
        f,
        stack,
        photometric="minisblack",
        metadata=None,
        software=False,
        datetime=False,
    )
    require(np.array_equal(tifffile.imread(f), stack), "TIFF did not round trip")
    for num, arr in enumerate(stack):
        p = stage / f"{name}-{num}.png"
        Image.fromarray(arr).save(p)
        with Image.open(p) as img:
            require(np.array_equal(arr, np.asarray(img)), "PNG did not round trip")


def run(
    root,
    edit,
    *,
    expected=None,
    build_report=None,
    include_rim=False,
    cache=None,
    appimage=None,
    output=None,
):
    sources = [
        fine.check_path(k)
        for k in (root, edit, build_report, appimage)
        if k is not None
    ]
    require(appimage is None or output is not None, "Use --output with --appimage")
    if cache is not None:
        cache = fine.check_path(cache)
        for p in sources:
            builder._separate(cache, p)
        sources.append(cache)
    if output is not None:
        output = fine.new_path(output)
        for p in sources:
            builder._separate(output, p)
    case = inspect(
        root,
        edit,
        expected=expected,
        build_report=build_report,
        include_rim=include_rim,
    )
    rec = dict(case.receipt, rendered=False, source_cache_checked=False)
    if rec["plan"]["status"] == "blocked":
        require(output is None, "Cannot render. " + rec["plan"]["reason"])
        return rec
    if output is None and cache is None:
        return rec
    ct, _ = case.crop(cache)
    rec.update(
        source_cache_checked=cache is not None, render_ct_sha256=digest(ct.tobytes())
    )
    if output is None:
        return rec
    return write_stacks(case, ct, output, appimage, cache_checked=cache is not None)


def portable(ct, grid):
    """Five uint8 slices from explicit trilinear weights. Refuse values outside the sampled volume."""
    require(ct.ndim == 3 and ct.dtype == np.uint8, "Use uint8 ZYX native CT")
    xyz = support.coordinates(grid)
    require(
        (xyz > support.MARGIN).all()
        and (xyz < np.asarray(ct.shape[::-1]) - 1 - support.MARGIN).all(),
        "Not enough real CT for all five offsets",
    )
    data = np.empty(xyz.shape[:-1], dtype="u1")
    for i, plane in enumerate(xyz):
        low = np.floor(plane).astype(int)
        a, b, c = np.moveaxis(low, -1, 0)
        u, v, w = np.moveaxis(plane - low, -1, 0)

        def lerp(x, y, f):
            return x * (1 - f) + y * f

        def line(y, z, a=a, u=u):
            return lerp(ct[z, y, a], ct[z, y, a + 1], u)

        def interp(z, line=line, b=b, v=v):
            return lerp(line(b, z), line(b + 1, z), v)

        data[i] = np.rint(lerp(interp(c), interp(c + 1), w)).astype("u1")
    return data


def write_stacks(case, ct, output, appimage=None, *, cache_checked=False):
    """Write the checked CT and geometry result only to a new directory.

    The caller supplies a volume authenticated by Case.crop or by the demo pins.
    Recheck its overlap, source grid, local bounds and the render-only coordinates.
    """
    output = fine.new_path(output)
    if appimage is not None:
        appimage = fine.check_path(appimage)
        builder._separate(output, appimage)
    p = case.receipt["plan"]
    require(p["status"] in {"extended", "unchanged"}, "Cannot write unsupported data")
    require(
        list(ct.shape) == p["shape_zyx"] and ct.dtype == np.uint8,
        "Wrong recovery volume",
    )
    old = case.spec["origin_xyz"]
    new = p["origin_xyz"]
    offset = np.subtract(old, new)[::-1]
    keep = tuple(
        slice(i, i + n) for i, n in zip(offset, case.original_ct.shape, strict=True)
    )
    require(
        (offset >= 0).all() and np.array_equal(ct[keep], case.original_ct),
        "Original volume changed",
    )
    require(
        digest(case.original_ct.tobytes()) == case.spec["ct_sha256"]
        and digest(case.edited.tobytes()) == case.receipt["edit_sha256"],
        "Input changed after validation",
    )
    require(
        support.plan(case.base, case.edited, old, case.spec["shape_zyx"]) == p,
        "Plan changed",
    )
    grids = tuple(support.rebase(q, old, new) for q in (case.base, case.edited))
    rec = dict(
        case.receipt,
        source_cache_checked=cache_checked,
        render_ct_sha256=digest(ct.tobytes()),
    )
    if appimage is None:
        before, after = (portable(ct, q) for q in grids)
    else:
        before, after = render(ct, grids, appimage)
    with TemporaryDirectory(dir=output.parent) as td:
        stage = Path(td)
        _store(stage, "before", before)
        _store(stage, "after", after)
        _store(
            stage,
            "outside-original",
            support.mask(case.edited, case.spec["shape_zyx"]).astype("u1") * 255,
        )
        rec.update(
            rendered=True,
            engine="portable" if appimage is None else "vc3d",
            appimage_sha256=None if appimage is None else field_desktop.IMAGE_SHA256,
            files={p.name: digest(p.read_bytes()) for p in sorted(stage.iterdir())},
        )
        field.store_doc(stage / "report.json", rec)
        fine.publish(stage, output)
    return rec


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument(
        "root", type=Path, help="Unmodified fieldmap_build or compact_field project"
    )
    cli.add_argument(
        "edit", type=Path, help="Complete TIFXYZ export or closed VC3D store"
    )
    cli.add_argument("--expected", help="Original field.json SHA-256")
    cli.add_argument(
        "--build-report",
        type=Path,
        help="Original trusted JSON build receipt with native block pins",
    )
    cli.add_argument(
        "--include-rim",
        action="store_true",
        help="Check moved rim against surrounding parent cells",
    )
    cli.add_argument("--cache", type=Path, help="Original offline fine-reader cache")
    cli.add_argument(
        "--appimage",
        type=Path,
        help="Optional pinned VC3D Linux image. Default is portable linear sampling",
    )
    cli.add_argument(
        "--output",
        type=Path,
        help="A new folder for both stacks and the original support mask",
    )
    args = cli.parse_args()
    try:
        report = run(**vars(args))
    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        RuntimeError,
        sqlite3.Error,
        IndexError,
    ) as exc:
        cli.error(str(exc))
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    if report["plan"]["status"] == "blocked":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
