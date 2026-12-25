"""Pack or verify one portable 6 by 6 window example from ink_patch.py."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
import tifffile

from earlier_grid import CASES, DEPTH, ROOT, block_index, registration
from earlier_predict import digest
from ink_patch import HERE, assemble, prediction_indices, published, request

LAYOUT = {
    "stack": ((26, 384, 384), "uint8", "ZYX"),
    "xyz": ((3, 384, 384), "float32", "CYX"),
    "logits": ((24, 24), "float32", "YX"),
}
FILES = ("DATA.md", "logits.tif", "patch.json", "stack.tif", "xyz.tif")
MEMBERS = sorted((*FILES, "manifest.json"))
STAMP = (2026, 12, 25, 0, 0, 0)
# SHA-256 of the decoded CYX rasters. Tests independently interpolate all
# 147,456 addresses per case on the published December control lattices.
XYZ = {
    "w016": "8f2e0f6443bd1301478d274d80aeb25dda4a1ff894220d1a3934bbe0091f31d1",
    "46527": "c4c32d4b819ba1a5c4fd392fba8c367f9b9f70edf16b31bba774b5e5e5eebeaf",
}


def default_path(case):
    if case not in CASES:
        raise ValueError("Unknown case")
    return ROOT / f"{case}.zip"


def decode(name, raw):
    shape, dtype, axes = LAYOUT[name]
    with tifffile.TiffFile(BytesIO(raw)) as tf:
        if (
            tf.byteorder != "<"
            or len(tf.series) != 1
            or tf.series[0].shape != shape
            or tf.series[0].axes != axes
            or tf.series[0].dtype != np.dtype(dtype)
            or len(tf.pages) != (shape[0] if len(shape) == 3 else 1)
            or any(p.shape != shape[-2:] or p.compression != 1 for p in tf.pages)
        ):
            raise ValueError(f"Wrong TIFF layout for {name}")
        a = tf.asarray()
    if not np.isfinite(a).all():
        raise ValueError(f"Nonfinite {name}")
    return a


def check(case, files):
    """Check local receipts and the published score archive, without CT access."""
    if set(files) != set(FILES) or files["DATA.md"] != (HERE / "DATA.md").read_bytes():
        raise ValueError("Unexpected export files or outdated DATA.md")
    example = json.loads((ROOT / "examples.json").read_bytes())[case]
    point, shape = example["point_rc"], example["blocks_rc"]
    first, blocks = request(case, point, shape)
    if shape != [6, 6] or first.tolist() != example["top_left_block"]:
        raise ValueError("Unexpected example area")
    ids = prediction_indices(case, blocks)
    plan = json.loads((ROOT / f"{case}-plan.json").read_bytes())
    if any(plan["eligible"][i]["group"] != "separate" for i in ids):
        raise ValueError("Example falls outside the supplementary group")
    a = {k: decode(k, files[k + ".tif"]) for k in LAYOUT}
    if digest(a["xyz"]) != XYZ[case]:
        raise ValueError("Changed surface XYZ")
    # Reverse the window concatenation in row-major order, then verify every
    # 26-plane input against its digest before looking up its native 4 by 4 map.
    x = a["stack"].reshape(26, 6, 64, 6, 64).transpose(1, 3, 0, 2, 4)
    scores = published(case, "smooth", blocks, x.reshape(36, 26, 64, 64))
    if digest(assemble(scores, shape)) != digest(a["logits"]):
        raise ValueError("Logits differ from the published example")
    reg = registration(case)
    ij = block_index(point, 1) - 64 * first
    expected = {
        "case": case,
        "sample": reg["sample"],
        "volume": reg["new_id"],
        "view": "smooth",
        "annotation_point_rc": point,
        "first_model_block_rc": first.tolist(),
        "block_shape_rc": shape,
        "point_in_stack_rc": ij.tolist(),
        "point_in_scores_rc": (ij // 16).tolist(),
        "nearest_sample_xyz_voxels": a["xyz"][:, ij[0], ij[1]].tolist(),
        "pooled_origin_edge_rc": (first * (64 * 7910 / 9596)).tolist(),
        "nominal_pitch_nm": {
            "input": 7910,
            "pooled": 9596,
            "score": 126560,
            "volume": 9362,
        },
        "plane_offsets_voxels": DEPTH.tolist(),
        "surface_plane": 15,
        "score_source": "published",
        "source": "Vesuvius Challenge CT and segmentation contributors. Derived CT and geometry CC BY-NC 4.0. See DATA.md.",
        "detector": "Youssef Nader, ScrollPrize GP Scroll 1. Native 4 by 4 logits per window. No interpolation.",
        "arrays": {
            k: {"shape": list(s), "dtype": d, "axes": ax, "array_sha256": digest(a[k])}
            for k, (s, d, ax) in LAYOUT.items()
        },
    }
    if (
        files["patch.json"]
        != (json.dumps(expected, indent=2, allow_nan=False) + "\n").encode()
    ):
        raise ValueError("Patch metadata differs from the recorded area or arrays")
    return expected


def manifest(case, files):
    info = check(case, files)
    r, c = info["annotation_point_rc"]
    record = {
        "case": case,
        "sample": info["sample"],
        "volume": info["volume"],
        "view": "smooth",
        "group": "separate",
        "instructions": [
            "Extract all six files into one directory. Open stack.tif as 26 grayscale planes. Plane 15 is the traced surface. All indices start at zero.",
            "xyz.tif stores X, Y, Z coordinates in December volume voxels at the same surface row and column as stack.tif.",
            "logits.tif holds uncalibrated detector scores. Cell (r, c) spans stack rows 16r through 16r+15 and columns 16c through 16c+15. No interpolation or annotation overlay.",
            "patch.json records shapes, physical offsets and the example point. Inspect sheet identity before interpretation. High scores do not establish writing.",
        ],
        "reproduce_from_project": f"python ink_patch.py {case} {r} {c} new-{case} --blocks 6 6 --view smooth --published",
        "verify_from_project": f"python earlier_bundle.py verify {case}",
        "credit": info["source"],
        "detector": info["detector"],
        "model_source": "https://huggingface.co/scrollprize/timesformer_GP_scroll1",
        "source": "https://scrollprize.org/data",
        "license": "https://creativecommons.org/licenses/by-nc/4.0/",
        "sha256": {k: sha256(raw).hexdigest() for k, raw in files.items()},
    }
    return (
        json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()


def receipt(raw):
    return {"bytes": len(raw), "sha256": sha256(raw).hexdigest()}


def pack(case, folder, path=None):
    path = default_path(case) if path is None else Path(path)
    folder = Path(folder)
    if sorted(p.name for p in folder.iterdir()) != sorted(FILES) or any(
        (folder / name).is_symlink() or not (folder / name).is_file() for name in FILES
    ):
        raise ValueError("Expected exactly five regular files from ink_patch.py")
    files = {name: (folder / name).read_bytes() for name in FILES}
    files["manifest.json"] = manifest(case, files)
    buffer = BytesIO()
    with ZipFile(buffer, "w") as z:
        for name in MEMBERS:
            info = ZipInfo(name, STAMP)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, files[name], compress_type=ZIP_DEFLATED, compresslevel=6)
    raw = buffer.getvalue()
    with path.open("xb") as f:
        f.write(raw)
    return receipt(raw)


def verify(case, path=None):
    path = default_path(case) if path is None else Path(path)
    if path.stat().st_size > 6_000_000:
        raise ValueError("Oversized example archive")
    raw = path.read_bytes()
    with ZipFile(BytesIO(raw)) as z:
        if (
            z.namelist() != MEMBERS
            or z.comment
            or any(
                p.date_time != STAMP
                or p.create_system != 3
                or p.external_attr != 0o100644 << 16
                or p.compress_type != ZIP_DEFLATED
                or p.flag_bits
                or p.extra
                or p.comment
                for p in z.infolist()
            )
            or sum(p.file_size for p in z.infolist()) > 6_000_000
        ):
            raise ValueError("Unexpected ZIP members or metadata")
        files = {k: z.read(k) for k in FILES}
        if z.read("manifest.json") != manifest(case, files):
            raise ValueError("Unmatched bundle manifest or hashes")
    return receipt(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ["pack", "verify"]:
        p = modes.add_parser(mode)
        p.add_argument("case", choices=CASES)
        if mode == "pack":
            p.add_argument("folder", type=Path, help="Existing 6 by 6 ink_patch export")
        p.add_argument("--zip", type=Path, help="Defaults to results/earlier/CASE.zip")
    args = parser.parse_args()
    if args.mode == "pack":
        pack(args.case, args.folder, args.zip)
    print(json.dumps(verify(args.case, args.zip), sort_keys=True))


if __name__ == "__main__":
    main()
