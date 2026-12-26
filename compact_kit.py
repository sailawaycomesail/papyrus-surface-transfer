# SPDX-License-Identifier: MIT
"""Verify or rebuild the two compact PHerc0343P starter projects. Offline."""

import argparse
import json
import shutil
import sqlite3
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

import compact_example as example
import compact_field as compact
import field_return as field
import fieldmap_kit
import fine_projection as fine
import paired_kit
from field_return import require
from local_source import digest

HERE = Path(__file__).resolve().parent
ARCHIVE = compact.ROOT / "PHerc0343P-compact.zip"


def sources():
    data = {}
    for name in fieldmap_kit.dependencies():
        if name not in paired_kit.OMIT:
            data[name] = fieldmap_kit.regular(fieldmap_kit.HERE / name, 20_000_000)
    for name in (
        "compact_field.py",
        "compact_return.py",
        "compact_example.py",
        "results/compact/history.json",
        "results/compact/trial/objects.json",
        "results/compact/examples.json",
        "COMPACT_QUICK.md",
    ):
        data["README.md" if name.endswith(".md") else name] = fieldmap_kit.regular(
            HERE / name, 1_000_000
        )
    return data


def projects():
    return {
        f"row-{row}/{k}": h
        for row, site in example.info()["sites"].items()
        for k, h in site["files"].items()
    }


def checksums(hashes):
    return "".join(f"{h}  {k}\n" for k, h in sorted(hashes.items())).encode()


def native(root, row, image):
    """Compare decoded pixels from both the pristine store and exported geometry."""
    import fine_native

    spec = field.read_doc(root / "field.json")
    expected = example.info()["sites"][row]["stock"]
    with TemporaryDirectory() as temp:
        work = Path(temp) / "work"
        work.mkdir()
        cmd = fine_native.app_command(fine.check_path(image), work)
        for src, dst in (
            ("ct.zarr", "ct.zarr"),
            ("local.tifxyz", "local.tifxyz"),
            ("saved.tifxyz", "example-edit.tifxyz"),
        ):
            shutil.copytree(root / src, work / dst)
        shutil.copyfile(root / "surfaces.vcobj", work / "surfaces.vcobj")
        for k in ("base", "store", "stroke"):
            stack = fine_native.render(cmd, work, spec, k)
            require(
                digest(stack.tobytes())
                == expected["base" if k == "store" else k]["sha256"],
                "Stock CT render differs for " + row + " " + k,
            )


def verify(archive=ARCHIVE, *, cache=None, appimage=None):
    path = fine.check_path(archive)
    require(
        path.is_file() and path.stat().st_size < 64 * 1024**2,
        "Missing or oversized archive",
    )
    src = sources()
    pins = projects()
    names = sorted([*pins, *src, "SHA256SUMS"])
    reports = {}
    with TemporaryDirectory() as tmp, ZipFile(path) as z:
        folder = Path(tmp)
        require(
            not z.comment and z.namelist() == names, "Unexpected inventory or order"
        )
        hashes = {}
        for m in z.infolist():
            k = m.filename
            limit = len(src[k]) if k in src else 1024**2
            require(
                m.file_size <= limit
                and m.orig_filename == k
                and m.compress_type == ZIP_DEFLATED
                and m.date_time == paired_kit.STAMP
                and m.create_system == 3
                and m.external_attr == 0o100644 << 16
                and not any((m.comment, m.extra, m.flag_bits)),
                "Invalid ZIP metadata",
            )
            if k == "SHA256SUMS":
                continue
            body = z.read(m)
            hashes[k] = digest(body)
            if k in pins:
                require(hashes[k] == pins[k], "Changed project file " + k)
                dest = folder / k
                dest.parent.mkdir(parents=True, exist_ok=True)
                with dest.open("xb") as f:
                    f.write(body)
            else:
                require(src[k] == body, "Changed software or documentation " + k)
        require(z.read("SHA256SUMS") == checksums(hashes), "Invalid checksum list")
        for row in example.ROWS:
            reports[row] = example.run(folder, row, cache=cache)
            root, _ = example.pristine(folder, row)
            report = example.run(folder, row, edit=root / "surfaces.vcobj")
            require(
                all(not p["changed"] for p in report["placements"].values()),
                "Changed starting store",
            )
            if appimage is not None:
                native(root, row, appimage)
    return {
        "bytes": path.stat().st_size,
        "sha256": digest(path.read_bytes()),
        "files": len(names),
        "source_checked": cache is not None,
        "stock_checked": appimage is not None,
        "fields": reports,
    }


def pack(folder, output):
    folder = fine.check_path(folder)
    output = fine.new_path(output)
    require(
        output.suffix == ".zip"
        and not output.resolve().is_relative_to(folder.resolve()),
        "Choose a new ZIP outside the kit",
    )
    for row in example.ROWS:
        example.pristine(folder, row)
    data = sources()
    for k, h in projects().items():
        body = fieldmap_kit.regular(folder / k, 1024**2)
        require(digest(body) == h, "Original changed during read")
        data[k] = body
    data["SHA256SUMS"] = checksums({k: digest(v) for k, v in data.items()})
    with TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp) / "kit.zip"
        paired_kit._pack(dest, data)
        result = verify(dest)
        output.hardlink_to(dest)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--repack", type=Path, help="Extracted untouched kit")
    cli.add_argument("--output", type=Path)
    cli.add_argument("--cache", type=Path)
    cli.add_argument("--appimage", type=Path)
    a = cli.parse_args()
    try:
        if a.verify:
            require(a.output is None, "Do not supply output for verification")
            report = verify(cache=a.cache, appimage=a.appimage)
        else:
            require(
                a.output is not None and a.cache is None and a.appimage is None,
                "Use --repack DIR --output NEW.zip",
            )
            report = pack(a.repack, a.output)
    except (
        ValueError,
        KeyError,
        TypeError,
        OSError,
        RuntimeError,
        BadZipFile,
        sqlite3.Error,
        subprocess.SubprocessError,
    ) as exc:
        cli.error(str(exc))
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
