# SPDX-License-Identifier: MIT
"""Render the unedited store, original grid and saved stroke with Villa on temporary copies."""

import argparse
from itertools import product
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import tifffile

from bridge_cli import numbered
import field_return as field
from field_return import require

INPUTS = "9f4f36b63d8fa7ed7c11d4bf1c61d3077daaa53de351622836f89dbfa8b0bf9f"
RECEIPT = Path(__file__).resolve().parent / "results/fine_field/native.json"
STEP = 3 * 8.64 / 2.215
SIDE = 312
SHAPE = (5, SIDE, SIDE)


def files():
    yield from ("field.json", "PHerc0343P.vcproj", "surfaces.vcobj")
    for name in ("local", "parent", "example-edit"):
        for part in field.COMPONENTS:
            yield f"{name}.tifxyz/{part}"
    yield from ("ct.zarr/.zarray", "ct.zarr/.zattrs", "ct.zarr/meta.json")
    for z, y, x in product(range(6), range(4), range(6)):
        yield f"ct.zarr/{z}.{y}.{x}"


def stage(source, work):
    """Copy only known files. Authenticate all of them before opening the project."""
    require(
        source.is_dir() and not source.is_symlink(),
        "Use the extracted PHerc0343P directory",
    )
    require(
        not any(
            os.path.lexists(source / ("surfaces.vcobj" + suffix))
            for suffix in ("-owner", "-wal", "-shm", "-journal")
        ),
        "Use a fresh extraction without store sidecars. Do not delete live files.",
    )
    pins = {}
    for name in files():
        src, dest = source / name, work / name
        require(
            not src.parent.is_symlink()
            and not src.is_symlink()
            and src.is_file()
            and src.stat().st_size <= 1 << 20,
            "Use a pristine kit. Missing or unexpected file " + name,
        )
        data = field.blob(src)
        pins[name] = field.h(data)
        dest.parent.mkdir(exist_ok=True)
        with dest.open("xb") as f:
            f.write(data)
    canonical = json.dumps(pins, sort_keys=True, separators=(",", ":")).encode()
    require(
        field.h(canonical) == INPUTS,
        "Kit differs. Extract a clean copy before editing.",
    )
    spec, parent, _, base = field.load_field(work)
    field.volume(work, spec)
    stored, _ = field.read_store(work / "surfaces.vcobj", spec)
    require(base.tobytes() == stored.tobytes(), "Original and store geometry differ")
    edited, meta = field.read_grid(work / "example-edit.tifxyz", [5, 5])
    _, info = field.apply(spec, parent, base, edited, meta, include_rim=True)
    require(info["changed"] == 25, "Unexpected demonstration edit")
    return spec


def app_command(image, work):
    """Extract the verified Linux image once, then run each stock tool offline."""
    from field_desktop import _image

    _image(image, work.parent)
    args = [
        "/usr/bin/bwrap",
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--ro-bind",
        "/usr",
        "/usr",
    ]
    for directory in ("bin", "sbin", "lib", "lib64"):
        args += ["--symlink", "usr/" + directory, "/" + directory]
    return args + [
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--tmpfs",
        "/run",
        "--ro-bind",
        str(work.parent / "app"),
        "/app",
        "--bind",
        str(work),
        "/work",
        "--chdir",
        "/work",
        "/app/AppRun",
        "vc_render_tifxyz",
    ]


def render(command, work, spec, name):
    out = work / name
    if name == "store":
        source = [
            "--store",
            "surfaces.vcobj",
            "--volume-uuid",
            spec["volume"],
            "--surface",
            field.numeric_id(spec),
        ]
    else:
        source = [
            "--segmentation",
            {"base": "local.tifxyz", "stroke": "example-edit.tifxyz"}[name],
        ]
    args = [
        *command,
        "--volume",
        "ct.zarr",
        "--group-idx",
        "0",
        "--scale",
        "1",
        "--cache-gb",
        "1",
        "--surface-interpolation",
        "linear",
        "--strict-scale",
        "--crop-x",
        "0",
        "--crop-y",
        "0",
        "--crop-width",
        str(SIDE),
        "--crop-height",
        str(SIDE),
        "--num-slices",
        "5",
        "--slice-step",
        str(STEP),
        "--voxel-size",
        "2.215",
        "--voxel-unit",
        "micrometer",
        "--pyramid",
        "0",
        *source,
        "--tif-output",
        name,
    ]
    env = (
        os.environ
        if len(command) == 1
        else {
            "PATH": "/usr/bin:/bin",
            "HOME": "/tmp",
            "TMPDIR": "/tmp",
            "LC_ALL": "C.UTF-8",
        }
    )
    result = subprocess.run(
        args,
        cwd=work,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=dict(env, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"),
        timeout=120,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(
            "Villa render failed. " + result.stdout[-1200:].decode(errors="replace")
        )
    return numbered(out, SHAPE[0], SHAPE[1:])


def compare(base, store, stroke):
    for x in (base, store, stroke):
        require(
            x.shape == SHAPE and x.dtype == np.uint8 and x.min() > 0,
            "Unexpected CT stack",
        )
    require(
        np.array_equal(base, store),
        "Store and original TIFXYZ produced different pixels",
    )
    delta = stroke.astype("<i2") - base
    require(np.any(delta), "No changed pixels")
    stacks = {"base": base, "stroke": stroke, "stroke-minus-base": delta}
    info = {
        "credit": "CT and geometry by Vesuvius Challenge contributors, CC BY-NC 4.0. Demonstration and checks by OpenAI Codex agents.",
        "input_manifest_sha256": INPUTS,
        "shape_page_row_col": list(SHAPE),
        "slice_step_voxels": STEP,
        "depth_um": [-51.84, -25.92, 0, 25.92, 51.84],
        "store_matches_base": True,
        "sha256_decoded": {name: field.h(x.tobytes()) for name, x in stacks.items()},
        "changed": int(np.count_nonzero(delta)),
        "changed_by_page": np.count_nonzero(delta, axis=(1, 2)).tolist(),
        "increase": int((delta > 0).sum()),
        "decrease": int((delta < 0).sum()),
        "range": [int(delta.min()), int(delta.max())],
    }
    return info, stacks


def run(source, renderer=None, output=None, *, verify=False, appimage=None):
    require((renderer is None) != (appimage is None), "Choose a renderer or AppImage")
    if output is not None:
        require(
            not os.path.lexists(output)
            and output.parent.is_dir()
            and not output.resolve().is_relative_to(source.resolve()),
            "Choose a new output directory outside the field",
        )
    with TemporaryDirectory() as temp:
        work = Path(temp).resolve() / "field"
        work.mkdir()
        spec = stage(source, work)
        if appimage is not None:
            command = app_command(appimage, work)
        else:
            path = shutil.which(renderer)
            require(
                path, "Provide a trusted vc_render_tifxyz executable with --renderer"
            )
            command = [str(Path(path).absolute())]
        report, stacks = compare(
            *(render(command, work, spec, k) for k in ("base", "store", "stroke"))
        )
    if verify:
        require(
            report == field.read_doc(RECEIPT),
            "Decoded pixels or counts differ from the reference build",
        )
    if output is not None:
        output.mkdir()
        for name, x in stacks.items():
            path = output / (name + ".tif")
            tifffile.imwrite(
                path,
                x,
                photometric="minisblack",
                metadata=None,
                software=False,
                datetime=False,
            )
            require(np.array_equal(tifffile.imread(path), x), "TIFF readback failed")
        field.store_doc(output / "metrics.json", report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("field", type=Path)
    tool = p.add_mutually_exclusive_group(required=True)
    tool.add_argument("--renderer", help="Trusted installed vc_render_tifxyz")
    tool.add_argument(
        "--appimage", type=Path, help="Verified Linux x86-64 Villa AppImage"
    )
    p.add_argument(
        "--output", type=Path, help="New directory for TIFFs and metrics.json"
    )
    p.add_argument(
        "--verify",
        action="store_true",
        help="Also require the exact published pixel hashes and counts",
    )
    args = p.parse_args()
    print(
        json.dumps(
            run(
                args.field,
                args.renderer,
                args.output,
                verify=args.verify,
                appimage=args.appimage,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
