# SPDX-License-Identifier: MIT
"""Recreate the paired gallery from saved VC3D grids and native section bytes."""

import argparse
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import field_return as field
import fine_projection as fine
import numpy as np
import paired_review as review
from field_return import require
from local_source import checked, digest

ROOT = review.ROOT
PIN = "610b91f75bf4d4131059d469a484a7b53850c8c60c315c8671221a5c923eae0e"


def manifest():
    return json.loads(checked(ROOT / "samples.json", PIN))


def members(info):
    b = checked(ROOT / "samples.zip", info["zip_sha256"])
    out = {}
    with ZipFile(io.BytesIO(b)) as z:
        require(z.namelist() == sorted(info["files"]), "Unexpected member inventory")
        for name, rec in info["files"].items():
            require(
                not Path(name).is_absolute()
                and ".." not in Path(name).parts
                and "\\" not in name
                and z.getinfo(name).file_size == rec["size"] < 2_000_000,
                "Unsafe sample member",
            )
            data = z.read(name)
            require(digest(data) == rec["sha256"], "Changed sample member")
            out[name] = data
    return out


def unpack(dest, data):
    for name, raw in data.items():
        path = dest / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(raw)


def planes(data, site):
    return {
        k: np.frombuffer(data[site["id"] + "/" + k + ".u8"], dtype=np.uint8).reshape(
            3, *t["shape"]
        )
        for k, t in site["planes"].items()
    }


def saved_sections(expected):
    info = manifest()
    sites = [s for s in info["sites"] if s["field_sha256"] == expected]
    require(
        len(sites) == 1,
        "Use --cache for this project. No bundled sections at that field hash.",
    )
    site = sites[0]
    return planes(members(info), site), site["coarse"]


def check_inputs(site, arrays, coarse_cache, fine_cache):
    if coarse_cache is not None:
        import paired_ct

        live, receipt = paired_ct.read(site["segment"], site["center"], coarse_cache)
        require(
            set(live) == {"historical", "december"}
            and all(np.array_equal(a, arrays[k]) for k, a in live.items())
            and all(receipt[k] == v for k, v in site["coarse"].items()),
            "Published coarse CT differs",
        )
    if fine_cache is not None:
        import fieldmap_build

        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "project"
            fieldmap_build.build(
                site["segment"], site["center"], cache=fine_cache, output=root
            )
            require(
                digest(field.blob(root / "field.json")) == site["field_sha256"],
                "Rebuilt field differs",
            )
            block = field.volume(root, field.read_doc(root / "field.json"))
            require(
                digest(block.tobytes()) == site["ct_sha256"], "Incorrect CT rebuild"
            )
            return block
    return None


def cases(*, coarse_cache=None, fine_cache=None):
    info = manifest()
    data = members(info)
    with TemporaryDirectory() as tmp:
        tree = Path(tmp)
        unpack(tree, data)
        for site in sorted(
            info["sites"], key=lambda s: s["id"] != "20250904233748-21-70"
        ):
            root = tree / site["id"]
            arrays = planes(data, site)
            block = check_inputs(site, arrays, coarse_cache, fine_cache)
            for row in site["edits"]:
                pairs = row["pairs"]
                tag = f"push-{pairs}"
                q = review.prepare(
                    root,
                    root / (tag + ".tifxyz"),
                    site["field_sha256"],
                    include_rim=True,
                )
                spec, ref, local, before, rec, reports = q
                require(
                    rec["segment"] == site["segment"]
                    and rec["center"] == site["center"]
                    and digest(local.tobytes()) == row["xyz_sha256"],
                    "Edit source mismatch",
                )
                for method, report in reports.items():
                    require(
                        {k: v["xyz_sha256"] for k, v in report["frames"].items()}
                        == row["frames"][method],
                        "Returned full grid changed",
                    )
                images = [
                    np.frombuffer(
                        field.blob(root / (name + ".u8")), dtype=np.uint8
                    ).reshape(312, 312)
                    for name in ["base", tag]
                ]
                require(
                    np.count_nonzero(images[0] != images[1]) == row["changed_pixels"],
                    "Changed surface statistic",
                )
                if block is not None:
                    require(
                        np.array_equal(
                            review.fine_section(block, spec, before["fine"]),
                            arrays["fine"],
                        )
                        and all(
                            np.array_equal(review.surface_image(block, g), im)
                            for g, im in zip([ref, local], images, strict=True)
                        ),
                        "Rebuilt fine section or surface differs",
                    )
                neighborhoods = [
                    np.frombuffer(
                        field.blob(root / (name + "-cubes.u8")), dtype=np.uint8
                    ).reshape(25, 13, 13, 13)
                    for name in ["base", tag]
                ]
                if block is not None:
                    require(
                        all(
                            np.array_equal(review.cubes(block, g), sample)
                            for g, sample in zip(
                                [ref, local], neighborhoods, strict=True
                            )
                        ),
                        "Control neighborhoods differ",
                    )
                case = review.finish(q, arrays, images, neighborhoods)
                review.verify_sections(site["coarse"], case["planes"])
                require(
                    {
                        k: {a: b for a, b in v.items() if a != "bytes"}
                        for k, v in case["planes"].items()
                    }
                    == site["planes"],
                    "Native address mismatch",
                )
                case["pulse"] = pairs
                yield case


def generate(*, coarse_cache=None, fine_cache=None):
    rows = list(cases(coarse_cache=coarse_cache, fine_cache=fine_cache))
    sites = {a["field"] for a in rows}
    require(
        len(rows) == 12
        and len(sites) == 10
        and sum(a["gap"]["above_both"] > 0 for a in rows) == 2,
        "Study inventory changed",
    )
    b = review.page(rows)
    return b, {
        "fields": len(sites),
        "edits": len(rows),
        "packages": 2 * len(rows),
        "native_sections": 9 * len(sites),
        "max_cycle_fine_voxels": max(r["cycle"] for r in rows),
        "sha256": digest(b),
        "compared_fine": fine_cache is not None,
        "compared_coarse": coarse_cache is not None,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--verify",
        action="store_true",
        help="Recreate the bundled HTML and compare bytes",
    )
    action.add_argument("--output", type=Path, help="New gallery HTML file")
    action.add_argument(
        "--extract", type=Path, help="New directory for small geometry and image inputs"
    )
    cli.add_argument(
        "--fine-cache",
        type=Path,
        help="Additionally rebuild full fine projects from a local cache",
    )
    cli.add_argument(
        "--coarse-cache",
        type=Path,
        help="Additionally read and compare both native coarse scans",
    )
    args = cli.parse_args()
    if args.extract is not None:
        if args.fine_cache or args.coarse_cache:
            cli.error("Use --output or --verify with cache checks")
        dest = fine.new_path(args.extract)
        with TemporaryDirectory(dir=dest.parent) as tmp:
            root = Path(tmp) / "samples"
            unpack(root, members(manifest()))
            fine.publish(root, dest)
        return
    b, summary = generate(coarse_cache=args.coarse_cache, fine_cache=args.fine_cache)
    if args.verify:
        require(
            field.blob(ROOT / "review.html") == b,
            "Gallery bytes differ. Check the pinned environment and ZIP compressor.",
        )
    else:
        with fine.new_path(args.output).open("xb") as f:
            f.write(b)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
