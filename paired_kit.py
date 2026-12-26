# SPDX-License-Identifier: MIT
"""Build or independently verify the paired starter from the repository root."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo

import field_return as field
import fieldmap_kit
import fine_projection as fine
import paired_start as start
from field_return import require
from local_source import digest

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "PHerc0343P-paired.zip"
LIMIT = 48 * 1024**2
STAMP = (2026, 12, 26, 0, 0, 0)
OMIT = {
    "bridge_cli.py",
    "fine_native.py",
    "fieldmap_compare.py",
    "fieldmap_demo.py",
    "fieldmap_examples.py",
    "fieldmap_stock.py",
    "results/fieldmap/examples.zip",
    "results/fieldmap/examples.json",
    "results/fieldmap/fields.html",
}


def dependencies():
    """The earlier kit's checked-in dependencies minus the separate example collection."""
    for name in fieldmap_kit.dependencies():
        if name not in OMIT:
            yield name, fieldmap_kit.HERE / name
    yield "local_ct.py", fieldmap_kit.HERE / "local_ct.py"
    for name in (
        "paired_review.py",
        "paired_gap.py",
        "paired_ct.py",
        "paired_samples.py",
        "paired_start.py",
        "paired.html.in",
        "PAIRED_CT.md",
        "results/paired/gap.json",
        "results/paired/coarse.json",
        "results/paired/samples.zip",
        "results/paired/samples.json",
    ):
        yield name, HERE / name
    yield "README.md", HERE / "PAIRED_QUICK.md"


def shared():
    data = {}
    for name, source in dependencies():
        p = Path(name)
        require(
            not p.is_absolute()
            and p.as_posix() == name
            and ".." not in p.parts
            and "\\" not in name
            and name not in data,
            "Invalid member inventory",
        )
        data[name] = fieldmap_kit.regular(source, 20_000_000)
    return data


def _project_names():
    names = {f"{start.SAMPLE}/{k}": k for k in start.project_names()}
    names.update(
        {
            f"{start.SAMPLE}/saved.tifxyz/{k}": f"saved.tifxyz/{k}"
            for k in field.COMPONENTS
        }
    )
    return names


def _members(data, original, saved):
    start.verify_bytes(original, saved)
    extra = {**original, **{"saved.tifxyz/" + k: b for k, b in saved.items()}}
    for key, relative in _project_names().items():
        require(key not in data, "Duplicate project member")
        data[key] = extra[relative]
    require("SHA256SUMS" not in data, "Digest file cannot refer to itself")
    data["SHA256SUMS"] = "".join(
        f"{digest(value)}  {key}\n" for key, value in sorted(data.items())
    ).encode()
    return data


def _audit(path, data):
    """Read fixed names only. Authenticate project bytes before consulting any metadata."""
    require(path.is_file() and path.stat().st_size <= LIMIT, "Missing or oversized kit")
    project = _project_names()
    inventory = sorted(set(data) | set(project) | {"SHA256SUMS"})
    with ZipFile(path) as z:
        require(
            not z.comment and z.namelist() == inventory,
            "Changed ZIP inventory or order",
        )
        for item in z.infolist():
            name = item.filename
            require(
                item.date_time == STAMP
                and item.create_system == 3
                and item.external_attr == 0o100644 << 16
                and item.compress_type == ZIP_DEFLATED
                and not item.comment
                and not item.extra
                and not item.flag_bits
                and item.orig_filename == name,
                "Unexpected ZIP metadata for " + name,
            )
            if name in data:
                require(item.file_size == len(data[name]), "Wrong source size " + name)
            else:
                require(item.file_size <= 1024**2, "Unexpected project member size")
        original = {k: z.read(f"{start.SAMPLE}/{k}") for k in start.project_names()}
        saved = {
            k: z.read(f"{start.SAMPLE}/saved.tifxyz/{k}") for k in field.COMPONENTS
        }
        expected = _members(data, original, saved)
        for key, value in expected.items():
            require(z.read(key) == value, "Different kit member " + key)
    return {
        "bytes": path.stat().st_size,
        "files": len(inventory),
        "sha256": digest(path.read_bytes()),
    }


def verify(archive=ARCHIVE):
    """Verify shipped data against the two hard pins and code against this checkout."""
    return _audit(fine.check_path(archive), shared())


def _pack(path, data):
    with ZipFile(path, "x") as z:
        for name, body in sorted(data.items()):
            entry = ZipInfo(name, STAMP)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            # On these high-entropy CT chunks level 1 gives a smaller ZIP than level 6.
            level = 1 if name.startswith("PHerc0343P/ct.zarr/") else 6
            z.writestr(entry, body, compress_type=ZIP_DEFLATED, compresslevel=level)


def build(project, output, *, saved=None):
    root = fine.check_path(project)
    edit = fine.check_path(saved if saved is not None else root / "saved.tifxyz")
    dest = fine.new_path(output)
    require(
        dest.suffix == ".zip"
        and not any(
            dest.resolve().is_relative_to(src.resolve()) for src in (root, edit)
        ),
        "Choose a new ZIP outside the project and exported grid",
    )
    original, change = start.project_bytes(root, edit)
    contents = _members(shared(), original, change)
    with TemporaryDirectory(dir=dest.parent) as d:
        stage = Path(d) / "paired.zip"
        _pack(stage, contents)
        record = verify(stage)
        dest.hardlink_to(stage)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--verify", action="store_true", help="Check every shipped member offline"
    )
    action.add_argument("--output", type=Path, help="New ZIP to create")
    parser.add_argument("--archive", type=Path, help="Alternate path for --verify")
    parser.add_argument(
        "--project", type=Path, help="Pristine extracted PHerc0343P folder"
    )
    parser.add_argument(
        "--saved", type=Path, help="Exact saved export if supplied separately"
    )
    args = parser.parse_args()
    try:
        if args.verify:
            if args.project is not None or args.saved is not None:
                parser.error("Verification reads the pinned project from the ZIP")
            result = verify(args.archive or ARCHIVE)
        else:
            if args.project is None or args.archive is not None:
                parser.error("Use --project and --output to build a new archive")
            result = build(args.project, args.output, saved=args.saved)
        print(json.dumps(result, indent=2))
    except (ValueError, OSError, RuntimeError, BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
