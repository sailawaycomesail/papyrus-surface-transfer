# SPDX-License-Identifier: MIT
"""Repack or verify a clean PHerc0343P field map starter from this checkout."""

import argparse
import json
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo

import field_return as field
import fine_kit
import fine_projection as fine
from field_return import require
from local_source import digest

import fieldmap_examples as examples
import fieldmap_geometry as geo

HERE = Path(__file__).resolve().parent
ARCHIVE = geo.ROOT / "PHerc0343P-fields.zip"
WITNESS = "9e2fee4206baf35936bba766b3c3aa40f61d658dffd68852f13944913a0fff8d"
MODULES = [
    "bridge_cli",
    "bundle_sources",
    "bundles",
    "coarse",
    "ct",
    "expand_measure",
    "field_desktop",
    "field_locator",
    "field_project",
    "field_return",
    "field_starter",
    "fieldmap_build",
    "fieldmap_compare",
    "fieldmap_demo",
    "fieldmap_examples",
    "fieldmap_geometry",
    "fieldmap_index",
    "fieldmap_return",
    "fieldmap_stock",
    "fieldmap_view",
    "fine_back",
    "fine_crop",
    "fine_native",
    "fine_projection",
    "fine_reader",
    "fine_return",
    "fine_view",
    "inspect_surface",
    "local_eval",
    "local_source",
    "local_v2",
    "locator_view",
    "mesh",
    "refine",
    "region_grids",
    "register",
    "selected_support",
    "selection",
    "shift_measure",
    "shift_profile",
    "shift_return",
    "support",
    "transfer",
]


def dependencies():
    """Keep code and input metadata in their original relative layout."""
    for m in MODULES:
        yield m + ".py"
    yield from ("requirements.txt", "LICENSE", "DATA.md", "fieldmap.html.in")
    for k in [
        "expansion/sources",
        "selected/sources",
        "local/scans",
        "local/source",
        "local/inventory",
        "local/training",
        "fine_field/crop",
        "fine_compare/manifest",
    ]:
        yield f"results/{k}.json"
    for seg, part in product(geo.SEGMENTS, field.COMPONENTS):
        yield f"results/local/source/{fine.SAMPLE}/{seg}/{part}"
    for name in (
        "index.json",
        "index.npz",
        "build.json",
        "trials.json",
        "return_sources.json",
        "r2-transform.json",
        "examples.json",
        "examples.zip",
        "fields.html",
        "compare.json",
    ):
        yield "results/fieldmap/" + name


def project():
    yield from (
        "PHerc0343P.vcproj",
        "field.json",
        "surfaces.vcobj",
        "ct.zarr/.zarray",
        "ct.zarr/.zattrs",
        "ct.zarr/meta.json",
    )
    for label, part in product(("parent", "local"), field.COMPONENTS):
        yield f"{label}.tifxyz/{part}"
    for z, y, x in product(range(6), range(2), range(6)):
        yield f"ct.zarr/{z}.{y}.{x}"


def regular(path, size):
    x = fine.check_path(path)
    require(
        x.is_file() and x.stat().st_size <= size, "Missing or oversized input " + x.name
    )
    return field.blob(x)


def payloads(source, checkout=HERE):
    """Read only fixed filenames. Never package a live store, sidecars or user outputs."""
    source = fine.check_path(source)
    field.closed_store(source / "surfaces.vcobj")
    pack = {k: regular(source / k, 1 << 20) for k in project()}
    signatures = {k: digest(b) for k, b in pack.items()}
    require(
        digest(json.dumps(signatures, sort_keys=True, separators=(",", ":")).encode())
        == WITNESS,
        "Use the untouched original project, before opening it in VC3D",
    )
    data = {fine.SAMPLE + "/" + k: b for k, b in pack.items()}
    with TemporaryDirectory() as td:
        scratch = Path(td)
        examples.unpack(scratch)
        for part in field.COMPONENTS:
            b = field.blob(scratch / examples.FIRST / "push-48.tifxyz" / part)
            data[f"{fine.SAMPLE}/saved.tifxyz/{part}"] = b
    for k in dependencies():
        require(k not in data, "Duplicate kit path")
        data[k] = regular(checkout / k, 20_000_000)
    data["README.md"] = regular(checkout / "FIELDMAP_QUICK.md", 100_000)
    data["SHA256SUMS"] = "".join(
        digest(b) + "  " + k + "\n" for k, b in sorted(data.items())
    ).encode()
    return data


def build(source, output=None, *, checkout=HERE):
    data = payloads(source, checkout)
    if output is None:
        dest = ARCHIVE
        fine_kit.verify(dest, data)
    else:
        dest = fine.new_path(output)
        require(
            dest.suffix == ".zip"
            and not dest.resolve().is_relative_to(source.resolve()),
            "Choose a new ZIP outside the field",
        )
        with TemporaryDirectory(dir=dest.parent) as td:
            path = Path(td) / "bundle.zip"
            with ZipFile(path, "x") as z:
                for k, b in sorted(data.items()):
                    info = ZipInfo(k, (2026, 12, 26, 0, 0, 0))
                    info.create_system = 3
                    info.external_attr = 0o100644 << 16
                    z.writestr(info, b, compress_type=ZIP_DEFLATED, compresslevel=6)
            fine_kit.verify(path, data)
            dest.hardlink_to(path)
    return {
        "bytes": dest.stat().st_size,
        "files": len(data),
        "sha256": digest(dest.read_bytes()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "project", type=Path, help="Unopened PHerc0343P directory from the starter"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--verify", action="store_true")
    group.add_argument("--output", type=Path)
    a = parser.parse_args()
    try:
        print(json.dumps(build(a.project, a.output), indent=2))
    except (BadZipFile, OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
