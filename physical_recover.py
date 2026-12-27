# SPDX-License-Identifier: MIT
"""Recover a candidate depth vector from a layer stack and its known CT and grid."""

import argparse
import json
from pathlib import Path

import numpy as np

from physical import CREDIT, EXAMPLE, VOXEL, catalog, example, require, reslice
from physical_identify import identify
from physical_import import load_stack


def probe(data, stack, valid=None):
    return identify(
        data["ct"],
        data["origin_zyx"],
        data["xyz"],
        data["normals"],
        stack,
        voxel_um=VOXEL,
        valid=valid,
    )


def write_replay(path, data, result, site):
    """Sample the inferred locations directly in CT. Never change the input."""
    require(result["selected"] is not None, "No unique supported depth sequence.")
    require(path.suffix == ".npz", "Use a new .npz file for the replay.")
    depth = np.asarray(result["depth_um"])
    image, mask = reslice(
        data["ct"],
        data["origin_zyx"],
        data["xyz"],
        data["normals"],
        voxel_um=VOXEL,
        depth_um=depth,
    )
    with path.open("xb") as f:
        np.savez(
            f,
            site=site,
            image=image,
            valid=mask,
            depth_um=depth,
            voxel_um=VOXEL,
            origin_zyx=data["origin_zyx"],
            xyz=data["xyz"],
            normals=data["normals"],
            report=json.dumps(result, allow_nan=False),
            credit=CREDIT,
        )


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", default=EXAMPLE)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--stack",
        type=Path,
        help="Local uint8 stack, patch folder or browser archive at the selected site.",
    )
    group.add_argument("--demo", choices=("published", "reversed", "wrong-place"))
    parser.add_argument(
        "--out",
        type=Path,
        help="Save CT resampled in the inferred order, including any mismatch warning.",
    )
    args = parser.parse_args()
    data = example(args.site)
    if args.stack is not None:
        rec = catalog()[args.site]
        stack, source = load_stack(
            args.stack,
            site=args.site,
            origin_rc=rec["origin_rc"],
            xyz=data["xyz"],
            normals=data["normals"],
            stack_sha256=rec["aligned_sha256"],
        )
    else:
        source = {"demo": args.demo}
        stack = data["layers"]
        if args.demo == "reversed":
            stack = stack[::-1]
        elif args.demo == "wrong-place":
            stack = stack[:, ::-1, ::-1]
    result = probe(data, stack)
    result.update(
        site=args.site,
        source=source,
        warning="Candidate depth only. A mismatch or changed digest remains unresolved. No claim about unsupported positions.",
    )
    print(json.dumps(result, indent=2, allow_nan=False))
    if result["selected"] is None:
        raise SystemExit(1)
    if args.out:
        write_replay(args.out, data, result, args.site)


if __name__ == "__main__":
    try:
        run()
    except FileExistsError:
        raise SystemExit("Output exists. Choose a new file.")
    except (OSError, ValueError) as e:
        raise SystemExit(str(e)) from None
