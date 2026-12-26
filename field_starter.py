# SPDX-License-Identifier: MIT
"""Build one of 94 fixed, editable VC3D fields from its pinned template and CT."""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

ARCHIVE = Path(__file__).resolve().parent / "results/locator/starters.zip"
PIN = "44eb0e9537f158b1f11fdee4ff3e094a551272a26b9051dff42e9790e2fb7ffe"
SAMPLES = ("PHerc0009B", "PHerc0139", "PHerc0211", "PHerc0814", "PHerc1447")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _open():
    # Read and authenticate the same bytes we decode. No user-supplied archives.
    require(
        ARCHIVE.is_file()
        and not ARCHIVE.is_symlink()
        and ARCHIVE.stat().st_size < 3_000_000,
        "Expected the original results/locator/starters.zip in this checkout",
    )
    raw = ARCHIVE.read_bytes()
    require(sha256(raw).hexdigest() == PIN, "Wrong starters.zip for this release")
    return ZipFile(BytesIO(raw))


def _field(z, sample, segment):
    require(
        sample in SAMPLES and re.fullmatch("[0-9]{14}", segment or ""),
        "Unknown field address. Use --list to see the available pairs.",
    )
    key = f"{sample}/{segment}/field.json"
    if key not in z.namelist():
        raise ValueError(f"No such field. Try --list {sample}")
    data = json.loads(z.read(key))
    require(
        (data["sample"], data["segment"]) == (sample, segment), "Wrong field address"
    )
    return data


def _inventory(z):
    names = set(z.namelist())
    expect = {"LICENSE", "DATA.md", "README.md", "SHA256SUMS"}
    rows = []
    for key in sorted(names):
        if key.endswith("/field.json"):
            sample, segment, _ = key.split("/")
            rows.append(_field(z, sample, segment))
            expect.update(
                f"{sample}/{segment}/{name}"
                for name in ("field.json", sample + ".vcproj", "surfaces.vcobj")
            )
    require(
        len(rows) == 94 and names == expect and len(names) == len(z.namelist()),
        "Incomplete starter inventory",
    )
    return rows


def list_starters(sample=None):
    """Return the fixed field descriptions without any CT or native dependencies."""
    require(sample is None or sample in SAMPLES, "Unknown sample. Try --list")
    with _open() as z:
        return [
            row for row in _inventory(z) if sample is None or row["sample"] == sample
        ]


def verify():
    """Verify the complete archive and internal SHA256SUMS offline."""
    with _open() as z:
        rows = _inventory(z)
        pins = "".join(
            sha256(z.read(name)).hexdigest() + "  " + name + "\n"
            for name in sorted(set(z.namelist()) - {"SHA256SUMS"})
        )
        require(z.read("SHA256SUMS") == pins.encode(), "Member checksum mismatch")
    return len(rows)


def _destination(out, cache):
    out = Path(out)
    require(
        out.name not in ("", ".", "..") and not os.path.lexists(out),
        "Choose a new output directory",
    )
    require(out.parent.is_dir(), "Create the parent directory first")
    target = out.parent.resolve() / out.name
    require(
        not cache.resolve().is_relative_to(target),
        "Keep the CT cache outside the new project",
    )
    require(not os.path.lexists(cache) or cache.is_dir(), "Expected a cache directory")
    return target


def build(sample, segment, out, cache, fetch=False):
    """Materialize one starter in a new directory. Never open an existing project."""
    import field_project as fp
    import field_return as fr
    from project_check import project

    cache = Path(cache)
    out = _destination(out, cache)
    with _open() as z, TemporaryDirectory(dir=out.parent) as tmp:
        spec = _field(z, sample, segment)
        center = spec["center_rc"]
        n = spec["local_shape_rc"][0]
        require(
            n in (5, 9) and spec["local_shape_rc"] == [n, n], "Unsupported field size"
        )
        radius = n // 2
        # Check the complete surrounding ring at this exact address, not a substitute.
        info, _, _, _, _ = fp.source(sample, segment, center, radius + 1)
        require(
            info["directory"] == spec["parent_directory"]
            and info["target"] == spec["target"],
            "Different grid or target scan",
        )
        source, pitch = fp.address(sample, spec["target"])
        require(
            fp.ct.BASE + source == spec["source_url"] and pitch == spec["voxel_um"],
            "Different CT source or voxel size",
        )
        root = Path(tmp) / "field"
        data = fp.build(sample, segment, center, radius, root, cache, fetch)
        prefix = f"{sample}/{segment}/"
        require(
            data["ct_sha256"] == spec["ct_sha256"],
            "CT differs from the pinned crop. Check the cache and source version.",
        )
        require(
            data == spec
            and (root / "field.json").read_bytes() == z.read(prefix + "field.json"),
            "Different geometry or field files. Use the matching checkout and pinned dependencies.",
        )
        for name in (sample + ".vcproj", "surfaces.vcobj", "DATA.md", "LICENSE"):
            key = name if name in ("DATA.md", "LICENSE") else prefix + name
            with (root / name).open("xb") as f:
                f.write(z.read(key))
        project(root, sample, "ct.zarr", spec["volume"], False)
        _, parent, _, local = fr.load_field(root)
        fr.volume(root, spec)
        xyz, meta = fr.read_store(root / "surfaces.vcobj", spec)
        require(
            xyz.tobytes() == local.tobytes(),
            "Stored controls disagree with local TIFXYZ",
        )
        rebuilt, report = fr.apply(spec, parent, local, xyz, meta)
        require(
            report["changed"] == 0 and rebuilt.tobytes() == parent.tobytes(),
            "Unexpected change to the parent grid",
        )
        require(
            not os.path.lexists(out),
            "Output appeared during setup. Choose another name.",
        )
        root.rename(out)
    return spec


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--list", action="store_true", help="List all starters or one sample"
    )
    group.add_argument(
        "--verify", action="store_true", help="Check the template archive offline"
    )
    p.add_argument("sample", nargs="?", choices=SAMPLES)
    p.add_argument("segment", nargs="?")
    p.add_argument("out", nargs="?", type=Path, metavar="NEW")
    p.add_argument("--cache", type=Path, help="Raw CT object and byte-range cache")
    p.add_argument(
        "--fetch", action="store_true", help="Download any missing public CT ranges"
    )
    a = p.parse_args(argv)
    try:
        if a.list or a.verify:
            if a.segment or a.out or a.cache or a.fetch or (a.verify and a.sample):
                p.error("Use --list [SAMPLE] or --verify alone")
            if a.verify:
                print(f"Verified {verify()} templates and all archive member hashes.")
            else:
                print("Sample     Segment         Row   Col   Grid   CT bytes")
                for item in list_starters(a.sample):
                    r, c = item["center_rc"]
                    n = item["local_shape_rc"][0]
                    z, y, x = item["shape_zyx"]
                    print(
                        f"{item['sample']:<10} {item['segment']}  {r:4d}  {c:4d}   {n}x{n}  {z * y * x:9d}"
                    )
            return
        if not (a.sample and a.segment and a.out and a.cache):
            p.error("Use SAMPLE SEGMENT NEW --cache DIR [--fetch] or --list [SAMPLE]")
        d = build(a.sample, a.segment, a.out, a.cache, a.fetch)
        r, c = d["center_rc"]
        n = d["local_shape_rc"][0]
        print(f"{a.segment} at parent row {r}, column {c} · {n} × {n} controls")
        print(f"Open {a.out / (a.sample + '.vcproj')} in VC3D")
    except ImportError as exc:
        p.error(
            f"{exc}. Install the checkout's requirements.txt in a clean Python environment."
        )
    except (
        ValueError,
        OSError,
        KeyError,
        RuntimeError,
        BadZipFile,
        sqlite3.Error,
    ) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
