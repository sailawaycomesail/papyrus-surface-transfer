# SPDX-License-Identifier: MIT
"""Build or audit a self-contained three-frame VC3D kit from one release."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo

import field_return as field
import fine_native
import fine_projection as fine
from field_return import require

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "results/fine_field/PHerc0343P-fine.zip"
NESTED = "results/region/PHerc0343P-offline.zip"
OLD_PIN = "6fd4889bf67b7a2790185d70caa6fc13b0fbd52fcdcd1c9fa35e2c4dbdbdf420"
MODULES = [
    "bridge_cli",
    "coarse",
    "ct",
    "expand_measure",
    "field_desktop",
    "field_locator",
    "field_project",
    "field_return",
    "field_starter",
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
    "locator_view",
    "mesh",
    "register",
    "selected_support",
    "shift_measure",
    "shift_profile",
    "shift_return",
    "support",
]


def tools():
    """Portable command dependencies, plus both unmodified December projects."""
    yield from (k + ".py" for k in MODULES)
    yield "fine_view.html.in"
    yield "results/expansion/sources.json"
    yield "results/fine_field/native.json"
    yield "results/fine_field/crop.json"
    yield "results/fine_field/edit.html"
    yield NESTED
    for name in ("scans", "training", "source"):
        yield "results/local/" + name + ".json"
    for k in field.COMPONENTS:
        yield f"results/local/source/{fine.SAMPLE}/{fine.SEG}/{k}"


def files(source, checkout):
    """Only these named inputs can enter the archive. Ignore other local files."""
    source = fine.check_path(source)
    with TemporaryDirectory() as stage:
        fine_native.stage(source / fine.SAMPLE, Path(stage))
    fine.inputs(source / "geometry")
    for name in fine_native.files():
        key = fine.SAMPLE + "/" + name
        yield key, source / key
    for name in fine.PINS:
        key = "geometry/" + name
        yield key, source / key
    yield "README.md", checkout / "FINE_QUICK.md"
    for key in ("DATA.md", "FINE_DATA.md", "LICENSE", "requirements.txt"):
        yield key, checkout / key
    for name in tools():
        yield "tools/" + name, checkout / name


def contents(source, checkout):
    data = {}
    for key, path in files(source, checkout):
        fine.check_path(path)
        require(
            key not in data and path.is_file() and path.stat().st_size <= 10_000_000,
            "Unexpected, duplicate or missing file " + key,
        )
        data[key] = field.blob(path)
    # Recheck the exact bytes now in memory, including the project and the CT.
    pins = {k: field.h(data[fine.SAMPLE + "/" + k]) for k in fine_native.files()}
    require(
        field.h(json.dumps(pins, sort_keys=True, separators=(",", ":")).encode())
        == fine_native.INPUTS,
        "Changed field or project",
    )
    require(
        all(field.h(data["geometry/" + k]) == v for k, v in fine.PINS.items()),
        "Changed geometry",
    )
    require(field.h(data["tools/" + NESTED]) == OLD_PIN, "Wrong December kit")
    data["SHA256SUMS"] = "".join(
        field.h(body) + "  " + k + "\n" for k, body in sorted(data.items())
    ).encode()
    return data


def verify(path, expected):
    with ZipFile(path) as z:
        require(
            not z.comment and z.namelist() == sorted(expected),
            "Unexpected ZIP inventory",
        )
        for name, body in expected.items():
            info = z.getinfo(name)
            require(
                info.file_size == len(body)
                and info.external_attr == 0o100644 << 16
                and not info.extra
                and not info.comment
                and z.read(name) == body,
                "Incorrect archive member " + name,
            )


def build(source, output=None, *, checkout=HERE):
    data = contents(source, checkout)
    if output is None:
        verify(ARCHIVE, data)
        path = ARCHIVE
    else:
        path = fine.new_path(output)
        require(
            path.suffix == ".zip"
            and not path.resolve().is_relative_to(source.resolve()),
            "Choose a separate new ZIP",
        )
        with TemporaryDirectory(dir=path.parent) as temp:
            stage = Path(temp) / "kit.zip"
            with ZipFile(stage, "x") as z:
                for key, body in sorted(data.items()):
                    entry = ZipInfo(key, (2026, 12, 26, 0, 0, 0))
                    entry.create_system = 3
                    entry.external_attr = 0o100644 << 16
                    z.writestr(entry, body, compress_type=ZIP_DEFLATED, compresslevel=6)
            verify(stage, data)
            path.hardlink_to(stage)
    return {
        "files": len(data),
        "bytes": path.stat().st_size,
        "sha256": field.h(path.read_bytes()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "kit", type=Path, help="pristine extraction containing PHerc0343P and geometry"
    )
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--verify", action="store_true")
    group.add_argument("--output", type=Path)
    a = p.parse_args()
    try:
        print(json.dumps(build(a.kit, a.output), indent=2))
    except (OSError, BadZipFile, ValueError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
