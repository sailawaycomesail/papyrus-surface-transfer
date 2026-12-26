# SPDX-License-Identifier: MIT
"""Build or check a portable, full-surface VC3D kit. Network reads require --live."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

RESULTS = Path(__file__).resolve().parent / "results"
PIN = "6733570847667a7d1bfb401e9f7198fc7cca7fa457b6c04c557e9e0e2be1426e"
SAMPLES = ("PHerc0009B", "PHerc0139", "PHerc0211", "PHerc0814", "PHerc1447")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check_file(path, expected):
    with path.open("rb") as f:
        value = hashlib.file_digest(f, "sha256").hexdigest()
    require(value == expected, "Different input " + path.name)


def stage(sample, root):
    spec = RESULTS / "projects/remote.json"
    check_file(spec, PIN)
    binding = json.loads(spec.read_bytes())["samples"][sample]
    source = RESULTS / "selected" / (sample + ".json")
    check_file(source, binding["manifest_sha256"])
    manifest = json.loads(source.read_bytes())
    archive = source.parent / manifest["archive"]
    check_file(archive, binding["source_zip_sha256"])
    kit = root / "kit"
    kit.mkdir()
    (root / "binding.json").write_text(
        json.dumps(binding, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    with ZipFile(archive) as z:
        require(json.loads(z.read("manifest.json")) == manifest, "Manifest mismatch")
        (kit / "manifest.json").write_bytes(z.read("manifest.json"))
        shutil.copyfile(RESULTS.parent / "DATA.md", kit / "DATA.md")
        for row in manifest["grids"]:
            name = row["directory"]
            require(
                Path(name).name == name and name.endswith(".tifxyz"),
                "Invalid grid directory",
            )
            folder = root / "input" / name
            folder.mkdir(parents=True)
            for key in ("meta.json", "x.tif", "y.tif", "z.tif"):
                raw = z.read(name + "/" + key)
                require(digest(raw) == row["sha256"][key], "Changed grid " + name)
                (folder / key).write_bytes(raw)
    return binding


def copy_kit(sample, source, kit):
    """Stage only the closed, released kit. Do not use this to copy a working store."""
    for suffix in ("-wal", "-shm", "-journal", "-owner"):
        require(
            not os.path.lexists(source / ("surfaces.vcobj" + suffix)),
            "Use a freshly extracted copy of the kit, free of database sidecars",
        )
    for name in ("manifest.json", "DATA.md", sample + ".vcproj", "surfaces.vcobj"):
        item = source / name
        require(item.is_file() and not item.is_symlink(), "Missing or linked " + name)
        if name in ("manifest.json", "DATA.md"):
            require(item.read_bytes() == (kit / name).read_bytes(), "Different " + name)
        else:
            shutil.copyfile(item, kit / name)


def stage_return(root, binding, field, edit, include_rim=False):
    """Validate the parent against the release, then add a separate edited grid."""
    from field_return import read_doc, return_edit, store_doc

    spec = read_doc(field / "field.json")
    source = read_doc(root / "kit" / "manifest.json")
    original = [
        r for r in source["grids"] if r["directory"] == spec["parent_directory"]
    ]
    require(
        len(original) == 1
        and spec["sample"] == binding["sample"]
        and spec["target"] == binding["volume"]
        and spec["voxel_um"] == binding["pitch_um"]
        and spec["source_url"] == binding["url"] + "/",
        "Field is from a different scan or surface",
    )
    row = original[0]
    require(
        spec["segment"] == row["segment"]
        and spec["parent_files"] == row["sha256"]
        and spec["parent_shape_rc"] == row["shape_rc"]
        and spec["scale"] == row["scale"],
        "Field does not match the published parent",
    )
    out = root / "returned"
    report = return_edit(field, edit, out, include_rim=include_rim)
    require(report["changed"] > 0, "No changed controls to compare")
    require(
        report["sample"] == binding["sample"]
        and report["target"] == binding["volume"]
        and report["parent_files"] == row["sha256"]
        and report["segment"] == row["segment"],
        "Parent changed during return",
    )
    title = (
        row["directory"].removesuffix(".tifxyz") + "-field-" + report["xyz_sha256"][:12]
    )
    name = title + ".tifxyz"
    require(
        Path(name).name == name and not os.path.lexists(root / "input" / name),
        "Name conflict",
    )
    shutil.copytree(out / name, root / "input" / name)
    result = {
        "parent_directory": row["directory"],
        "directory": name,
        "retained": row["retained"],
        "shape_rc": row["shape_rc"],
        "scale": row["scale"],
        "changed": report["changed"],
        "xyz_sha256": report["xyz_sha256"],
    }
    store_doc(root / "returned-grid.json", result)
    return result


def stage_join(root, binding, parts):
    """Recheck the inputs, then import a separate combined surface for review."""
    from field_join import join
    from field_return import read_doc, store_doc

    out = root / "returned"
    report = join(parts, out, results=RESULTS)
    require(
        report["status"] == "ok",
        "Join refused. Run field_join.py without --output for details.",
    )
    source = read_doc(root / "kit" / "manifest.json")
    original = [
        row for row in source["grids"] if row["directory"] == report["parent_directory"]
    ]
    require(
        len(original) == 1 and report["sample"] == binding["sample"],
        "Different scan or parent",
    )
    row = original[0]
    require(
        1 <= report["changed"] <= 625,
        "Native review requires 1 to 625 changed controls",
    )
    name = report["directory"]
    require(
        name
        == Path(row["directory"]).stem
        + "-field-"
        + report["xyz_sha256"][:12]
        + ".tifxyz"
        and Path(name).name == name
        and not os.path.lexists(root / "input" / name),
        "Unexpected joined grid",
    )
    shutil.copytree(out / name, root / "input" / name)
    result = {
        "parent_directory": row["directory"],
        "directory": name,
        "retained": row["retained"],
        "shape_rc": row["shape_rc"],
        "scale": row["scale"],
        "changed": report["changed"],
        "xyz_sha256": report["xyz_sha256"],
    }
    store_doc(root / "returned-grid.json", result)
    return result


def run(
    sample,
    out,
    binary,
    *,
    check_kit=None,
    live=False,
    comparison=False,
    return_field=None,
    parts=None,
    include_rim=False,
):
    """Leave a checked kit in a new folder and keep native runtime files separate."""
    require(
        not (comparison and check_kit is not None),
        "Build the comparison in a new project",
    )
    require(
        not include_rim or return_field is not None,
        "Use --include-rim with --return-field",
    )
    if parts is not None:
        require(
            len(parts) >= 2 and all(len(part) == 3 for part in parts),
            "Supply at least two FIELD RETURN EDIT triples",
        )
        require(
            not (
                live
                or comparison
                or check_kit is not None
                or return_field is not None
                or include_rim
            ),
            "Use --part on its own for a new offline project",
        )
        require(
            all(
                not out.resolve().is_relative_to(p.resolve())
                for part in parts
                for p in part
            ),
            "Keep output outside every input",
        )
    if return_field is not None:
        require(
            not (live or comparison or check_kit is not None),
            "Return to a fresh offline build only",
        )
        require(
            not out.resolve().is_relative_to(return_field[0].resolve()),
            "Keep the new project outside your field",
        )
    if os.path.lexists(out):
        raise FileExistsError(out)
    binary = binary.resolve(strict=True)
    if check_kit is not None:
        require(
            not out.resolve().is_relative_to(check_kit.resolve()),
            "Keep the output separate",
        )
    with TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp).resolve() / "project"
        root.mkdir()
        binding = stage(sample, root)
        kit = root / "kit"
        if check_kit is not None:
            copy_kit(sample, check_kit, kit)
        actions = ["check"] if check_kit is not None else ["create"]
        returned = None
        expected = binding.copy()
        if return_field is not None or parts is not None:
            if parts is not None:
                returned = stage_join(root, binding, parts)
            else:
                returned = stage_return(
                    root, binding, *return_field, include_rim=include_rim
                )
            expected["stored_surfaces"] += 1
            expected["valid_controls"] += returned["retained"]
            actions = ["rejoin"]
        if comparison:
            actions = ["compare"]
        if live:
            actions += ["direct", "live"]
        env = os.environ.copy()
        # The native reader may create caches or settings even in a library test.
        scratch = Path(tmp).resolve() / "runtime"
        scratch.mkdir()
        for name in (
            "HOME",
            "TMPDIR",
            "XDG_CACHE_HOME",
            "XDG_CONFIG_HOME",
            "VC3D_CONFIG_DIR",
        ):
            env[name] = str(scratch)
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        (scratch / "VC3D.ini").write_text(
            "[perf]\nremote_download_automatic=false\nremote_download_parallelism=1\n",
            encoding="ascii",
        )
        for mode in actions:
            result = subprocess.run(
                [str(binary), mode, str(root)],
                cwd=scratch,
                env=env,
                stdout=subprocess.PIPE,
                check=True,
            )
            receipt = json.loads(result.stdout)
            require(
                receipt["mode"] == mode
                and receipt["sample"] == sample
                and receipt["surfaces"] == expected["stored_surfaces"]
                and receipt["valid_controls"] == expected["valid_controls"],
                "Native result mismatch",
            )
            if returned is not None:
                require(
                    receipt["returned_surface"] + ".tifxyz" == returned["directory"]
                    and receipt["wrong_ids_rejected"] == expected["stored_surfaces"],
                    "Wrong returned surface",
                )
            if mode == "compare":
                control = root / "control"
                file = sample + ".vcproj"
                require(
                    receipt["unlinked_catalog_surfaces"] == receipt["surfaces"]
                    and receipt["unlinked_url_surfaces"] == 0
                    and (control / file).read_bytes() == (kit / file).read_bytes()
                    and {p.name for p in control.iterdir()} == {file, "surfaces.vcobj"},
                    "Invalid unlinked comparison",
                )
            (root / (mode + ".json")).write_bytes(result.stdout)
        # Only the tool's own, now-closed staging DB can have sidecars here.
        # Refuse to publish or recover a main file with an outstanding journal.
        for path in kit.glob("surfaces.vcobj-*"):
            require(
                path.name
                in ("surfaces.vcobj-owner", "surfaces.vcobj-shm", "surfaces.vcobj-wal"),
                "Unexpected staged store sidecar",
            )
            if path.name.endswith("-wal"):
                require(
                    path.stat().st_size == 0,
                    "Native store still has uncheckpointed data",
                )
            path.rename(scratch / path.name)
        require(
            {p.name for p in kit.iterdir()}
            == {sample + ".vcproj", "surfaces.vcobj", "manifest.json", "DATA.md"},
            "Unexpected kit contents",
        )
        if returned is not None:
            # Re-open the closed store independently of the C++ reader.
            from project_check import full

            result = full(kit, sample, binding, extra=returned)
            require(
                result["surfaces"] == expected["stored_surfaces"]
                and result["valid"] == expected["valid_controls"]
                and result["valid"] + result["holes"] == receipt["slots"],
                "Returned store disagrees with native readback",
            )
        if os.path.lexists(out):
            raise FileExistsError(out)
        root.rename(out)
    return expected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", choices=SAMPLES)
    parser.add_argument(
        "out", type=Path, help="New working directory with a kit/ subfolder"
    )
    parser.add_argument(
        "--binary",
        type=Path,
        default=Path("remote_store"),
        help="Trusted locally compiled remote_store executable (default ./remote_store)",
    )
    parser.add_argument(
        "--check-kit",
        type=Path,
        help="Check a freshly extracted, unopened full project directory",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Also use anonymous HTTPS for the catalog, metadata and a nonblank level-0 chunk",
    )
    parser.add_argument(
        "--comparison",
        action="store_true",
        help="Also keep an unlinked control and test both volume IDs before registration",
    )
    parser.add_argument(
        "--return-field",
        type=Path,
        nargs=2,
        metavar=("FIELD", "EDIT"),
        help="Rebuild the original collection with an additional grid from a closed local field and its store or native export",
    )
    parser.add_argument(
        "--part",
        type=Path,
        nargs=3,
        action="append",
        metavar=("FIELD", "RETURN", "EDIT"),
        help="Repeat for each verified field, its separate return directory and the export or closed store. Up to 625 changes in a new review grid.",
    )
    parser.add_argument(
        "--include-rim",
        action="store_true",
        help="With --return-field only, check adjacent parent cells if the boundary moved",
    )
    args = parser.parse_args(argv)
    try:
        row = run(
            args.sample,
            args.out,
            args.binary,
            check_kit=args.check_kit,
            live=args.live,
            comparison=args.comparison,
            return_field=args.return_field,
            parts=args.part,
            include_rim=args.include_rim,
        )
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    print(
        f"{args.sample} · {row['stored_surfaces']} surfaces · {row['valid_controls']:,} valid controls"
    )
    if args.return_field is not None or args.part is not None:
        q = json.loads((args.out / "returned-grid.json").read_bytes())
        print(q["directory"].removesuffix(".tifxyz"), q["changed"], "changed controls")
    print(args.out / "kit" / (args.sample + ".vcproj"))


if __name__ == "__main__":
    main()
