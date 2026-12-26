# SPDX-License-Identifier: MIT
"""Verify or repack the offline PHerc0343P render rescue kit in a full checkout."""

import argparse
import json
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

import fieldmap_kit
import fine_projection as fine
import fine_reader as raw
import paired_kit
import support_demo as demo
import support_render as tool
from compact_kit import checksums
from field_return import require
from local_source import digest

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "results/support/PHerc0343P-rescue.zip"


def sources():
    """Exact release code and metadata. No CT caches, trial logs or live project inputs."""
    files = {}
    skip = paired_kit.OMIT - {"fine_native.py", "bridge_cli.py"}
    for name in fieldmap_kit.dependencies():
        if name not in skip:
            files[name] = fieldmap_kit.regular(fieldmap_kit.HERE / name, 20_000_000)
    for name in (
        "compact_field.py",
        "compact_return.py",
        "results/compact/history.json",
        "results/compact/trial/objects.json",
    ):
        files[name] = fieldmap_kit.regular(fieldmap_kit.HERE / name, 1_000_000)
    for name, path in (
        ("support_plan.py", Path(tool.support.__file__)),
        ("support_render.py", Path(tool.__file__)),
        ("support_demo.py", HERE / "support_demo.py"),
        ("README.md", HERE / "SUPPORT_QUICK.md"),
        (demo.MANIFEST, HERE / demo.MANIFEST),
    ):
        files[name] = fieldmap_kit.regular(path, 1_000_000)
    return files


def check_cache(cache, site):
    """Check every native object offline and the exact volume reconstructed from this kit."""
    ctx = site["context"]
    keys = ctx["raw_sha256"]
    box = ctx["box_zyx"]
    require(set(raw.prepare([box])["objects"]) == set(keys), "Wrong source inventory")
    reader = raw.Reader(fine.check_path(cache), pins=keys, workers=1, budget=0)
    volume = reader.read(*box)
    require(
        reader.reads == keys and digest(volume.tobytes()) == ctx["full_ct_sha256"],
        "Different native context",
    )


def verify(archive=ARCHIVE, *, cache=None):
    """Audit every member and independently exercise both saved edits and the clean store."""
    path = fine.check_path(archive)
    require(
        path.is_file() and path.stat().st_size < 32 * 1024**2,
        "Missing or oversized archive",
    )
    src = sources()
    site = demo.info()
    pins = site["files"]
    names = sorted([*src, *pins, "SHA256SUMS"])
    with ZipFile(path) as z, TemporaryDirectory() as td:
        root = Path(td)
        require(
            not z.comment and z.namelist() == names,
            "Unexpected manifest or member order",
        )
        sums = {}
        for member in z.infolist():
            k = member.filename
            limit = len(src[k]) if k in src else 3 * 1024**2
            require(
                member.file_size <= limit
                and member.orig_filename == k
                and member.compress_type == ZIP_DEFLATED
                and member.date_time == paired_kit.STAMP
                and member.create_system == 3
                and member.external_attr == 0o100644 << 16
                and not any((member.comment, member.extra, member.flag_bits)),
                "Invalid ZIP metadata",
            )
            if k == "SHA256SUMS":
                continue
            body = z.read(member)
            sums[k] = digest(body)
            if k in src:
                require(src[k] == body, "Changed release file " + k)
            else:
                require(pins[k] == sums[k], "Changed field data " + k)
                p = root / k
                p.parent.mkdir(parents=True, exist_ok=True)
                with p.open("xb") as f:
                    f.write(body)
        require(z.read("SHA256SUMS") == checksums(sums), "Wrong checksum list")
        if cache is not None:
            check_cache(cache, site)
        clean = demo.run(root, edit=root / "project/surfaces.vcobj")
        require(
            clean["changed_controls"] == 0 and clean["plan"]["status"] == "unchanged",
            "Modified original store",
        )
        cases = {}
        for name in ("directed", "saved"):
            report = demo.run(root, example=name, output=root / ("render-" + name))
            cases[name] = {
                "outside_original": report["plan"]["original"]["edited"]["outside"],
                "outside_extended": report["plan"]["result"]["edited"]["outside"],
                "after_tif_sha256": report["files"]["after.tif"],
            }
    return {
        "bytes": path.stat().st_size,
        "sha256": digest(path.read_bytes()),
        "files": len(names),
        "source_cache_checked": cache is not None,
        "examples": cases,
    }


def pack(folder, output):
    """Reload fixed source files from this checkout. Copy only the pinned original data."""
    root = fine.check_path(folder)
    dest = fine.new_path(output)
    require(
        dest.suffix == ".zip" and not dest.resolve().is_relative_to(root.resolve()),
        "Use a new ZIP outside the extracted kit",
    )
    site, _ = demo.pristine(root)
    files = sources()
    for k, pin in site["files"].items():
        body = fieldmap_kit.regular(root / k, 3 * 1024**2)
        require(digest(body) == pin, "Original changed during packing")
        files[k] = body
    files["SHA256SUMS"] = checksums({k: digest(v) for k, v in files.items()})
    with TemporaryDirectory(dir=dest.parent) as td:
        stage = Path(td) / "rescue.zip"
        paired_kit._pack(stage, files)
        result = verify(stage)
        dest.hardlink_to(stage)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    task = cli.add_mutually_exclusive_group(required=True)
    task.add_argument("--verify", action="store_true")
    task.add_argument("--repack", type=Path, help="Path to an extracted, untouched kit")
    cli.add_argument("--output", type=Path, help="New ZIP for --repack")
    cli.add_argument(
        "--cache", type=Path, help="Optional existing fine CT cache for --verify"
    )
    args = cli.parse_args()
    try:
        if args.verify:
            require(args.output is None, "Omit output for --verify")
            result = verify(cache=args.cache)
        else:
            require(
                args.output is not None and args.cache is None,
                "Use --repack FOLDER --output NEW.zip",
            )
            result = pack(args.repack, args.output)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        IndexError,
        BadZipFile,
        sqlite3.Error,
    ) as exc:
        cli.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
