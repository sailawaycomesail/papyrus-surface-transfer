"""Match a Villa CT stack to the signed depths of an aligned reference crop."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import tifffile

from bridge_cli import numbered, render
from bridge_depth import plan, require, select
from bridge_volume import MODES, correlation, digest, load, read


def read_tiffs(path, count):
    if path.is_dir():
        return numbered(path, count)
    with tifffile.TiffFile(path) as t:
        require(len(t.pages) == count, "Check the number of pages in the TIFF stack")
        require(
            all(
                len(page.shape) == 2
                and page.shape == t.pages[0].shape
                and page.dtype == t.pages[0].dtype
                and page.dtype.kind == "u"
                and page.dtype.itemsize in (1, 2)
                and int(page.photometric) == 1
                for page in t.pages
            ),
            "Use equal, grayscale uint8 or uint16 pages, black at zero",
        )
        return np.stack([page.asarray() for page in t.pages])


def write_stack(path, a):
    tifffile.imwrite(path, a, photometric="minisblack", metadata=None)
    got = read_tiffs(path, len(a)) if a.ndim == 3 else tifffile.imread(path)
    require(
        a.dtype == got.dtype and np.array_equal(a, got),
        "Output TIFF did not round-trip",
    )


def align(source, ref, recipe, out, mask=None, context=None):
    """Write a decision record for every complete evaluation, including refusals."""
    require(
        source.dtype.kind == "u" and ref.dtype.kind == "u",
        "Unsigned image input required",
    )
    aligned, decision = select(source, ref, recipe, valid=mask)
    chosen = decision["direction"]
    valid = np.ones(ref.shape[1:], bool) if mask is None else mask
    info = {
        "plan": recipe,
        "decision": decision,
        "reference_shape": list(ref.shape),
        "source_shape": list(source.shape),
        "source_dtype": source.dtype.str,
        "reference_dtype": ref.dtype.str,
        "reference_sha256": digest(ref),
        "source_sha256": digest(source),
        "valid_sha256": digest(valid),
        "source_indices": recipe[chosen] if chosen else None,
        "support": "Supplied mask"
        if mask is not None
        else "Full input assumed supported",
        "context": context,
        "aligned_sha256": digest(aligned) if chosen else None,
    }
    if chosen:
        info["reference_correlations"] = {
            k: correlation(ref[:, valid], source[recipe[k]][:, valid])
            for k in ("forward", "reverse")
        }
        write_stack(out / "aligned.tif", aligned)
        write_stack(out / "valid.tif", valid.astype(np.uint8) * 255)
    with (out / "match.json").open("x") as f:
        print(json.dumps(info, sort_keys=True, indent=2, allow_nan=False), file=f)
    return info


def get_mask(path, ref):
    if path is None:
        return None
    a = tifffile.imread(path)
    require(
        a.shape == ref.shape[1:]
        and a.dtype.kind in "bu"
        and np.isin(a, (0, 1, 255)).all(),
        "Use an aligned 0/1 or 0/255 support TIFF",
    )
    return a != 0


def check_files(field):
    data = read(field / "example.json")
    for key in ("crop.json", "reference.tif", "source.tif"):
        require(
            sha256((field / key).read_bytes()).hexdigest() == data["files"][key],
            "Changed example file " + key,
        )
    return data


def demo(field, out, cli=None, mode="bicubic"):
    example = check_files(field)
    m, _, ref = load(field)
    require(example["site"] == m["site"], "Wrong named field")
    recipe = plan()
    if cli is None:
        require(
            mode == "bicubic", "Linear interpolation requires --cli for a new render"
        )
        source = read_tiffs(field / "source.tif", recipe["num_slices"])
    else:
        source = render(
            cli,
            field / "crop.zarr",
            field / "surface.tifxyz",
            m["local_rc"],
            m["shape_rc"],
            mode,
            recipe["num_slices"],
            recipe["slice_step"],
            False,
            out / "native",
        )
    context = {
        "site": m["site"],
        "segment": m["segment"],
        "origin_rc": m["field_rc"],
        "interpolation": mode,
        "source": "fresh CPU render" if cli else "supplied CPU render",
    }
    result = align(source, ref, recipe, out, context=context)
    require(
        result["decision"]["direction"] == "reverse",
        "Example failed the reference check",
    )
    expected = example["scores"][mode]
    require(
        result["source_sha256"] == expected["source"]
        and result["aligned_sha256"] == expected["aligned"],
        "Pixels differ from the tested build. Compare the retained outputs and renderer version.",
    )
    return result


def add_recipe(p):
    p.add_argument(
        "--first-um", default="-94.9185", help="Signed offset of reference plane zero"
    )
    p.add_argument("--pitch-um", default="9.612", help="Positive target spacing")
    p.add_argument("--count", type=int, default=21, help="Number of reference planes")
    p.add_argument(
        "--voxel-um", default="9.366", help="Isotropic level-zero donor voxel size"
    )


def add_work(p):
    p.add_argument(
        "reference",
        type=Path,
        help="Aligned reference TIFF stack or numbered directory",
    )
    p.add_argument("output", type=Path, help="A new folder")
    p.add_argument(
        "--valid",
        type=Path,
        help="Common spatial support, grayscale TIFF with 0 and 1 or 255",
    )
    add_recipe(p)


def parser():
    p = argparse.ArgumentParser(
        description=__doc__,
        epilog="Default depths belong to the PHerc0841 examples. Supply your own physical parameters for other scans.",
    )
    sp = p.add_subparsers(dest="command", required=True)
    q = sp.add_parser("plan", help="Print a centered render plan and both index lists")
    add_recipe(q)
    q = sp.add_parser(
        "demo", help="Run an included example and verify the expected pixels"
    )
    q.add_argument("field", type=Path)
    q.add_argument("output", type=Path)
    q.add_argument(
        "--cli", help="Rerender with the official local vc_render_tifxyz program"
    )
    q.add_argument("--mode", choices=MODES, default="bicubic")
    q = sp.add_parser(
        "align", help="Recover depth order from a single existing dense render"
    )
    q.add_argument(
        "source",
        type=Path,
        help="Centered dense stack or directory of zero-based TIFFs",
    )
    add_work(q)
    q = sp.add_parser(
        "render", help="Run one local unflipped Villa crop and recover reference order"
    )
    q.add_argument("volume", type=Path, help="Local level-zero OME-Zarr group")
    q.add_argument("surface", type=Path, help="Local TIFXYZ directory")
    add_work(q)
    q.add_argument("--row", type=int, required=True)
    q.add_argument("--col", type=int, required=True)
    q.add_argument(
        "--cli", default=os.environ.get("VC_RENDER_TIFXYZ", "vc_render_tifxyz")
    )
    q.add_argument("--mode", choices=MODES, default="bicubic")
    return p


def main(argv=None):
    p = parser()
    a = p.parse_args(argv)
    if a.command != "demo":
        recipe = plan(a.first_um, a.pitch_um, a.count, a.voxel_um)
        if a.command == "plan":
            print(json.dumps(recipe, indent=2))
            return 0
        require(
            a.count >= 5, "Use at least five reference planes for automatic direction"
        )
        ref = read_tiffs(a.reference, a.count)
        mask = get_mask(a.valid, ref)
    a.output.mkdir(parents=True)
    if a.command == "demo":
        result = demo(a.field, a.output, a.cli, a.mode)
    elif a.command == "render":
        require(a.row >= 0 and a.col >= 0, "Use nonnegative output coordinates")
        source = render(
            a.cli,
            a.volume,
            a.surface,
            (a.row, a.col),
            list(ref.shape[1:]),
            a.mode,
            recipe["num_slices"],
            recipe["slice_step"],
            False,
            a.output / "native",
        )
        result = align(
            source,
            ref,
            recipe,
            a.output,
            mask,
            {"interpolation": a.mode, "origin_rc": [a.row, a.col]},
        )
    else:
        result = align(
            read_tiffs(a.source, recipe["num_slices"]), ref, recipe, a.output, mask
        )
    decision = result["decision"]
    print("Decision record", a.output / "match.json")
    if decision["direction"] is None:
        print("No stack exported.", decision["reason"])
        return 2
    print("Selected", decision["direction"], "pages", *result["source_indices"])
    print("Exported", a.output / "aligned.tif", "and valid.tif")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError, subprocess.SubprocessError) as exc:
        print("Cannot complete alignment.", exc, file=sys.stderr)
        sys.exit(1)
