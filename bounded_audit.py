# SPDX-License-Identifier: MIT
"""Repeat the 13-site stock CPU Villa audit with local original blocks and ranges.

Starter: python bounded_audit.py --starter
Full: python bounded_audit.py --cache SLABS --reference ORIGINALS
ORIGINALS contains PHerc0343P/volumes/.../0/Z/Y/X. The full project supplies
results/local/source/PHerc0343P/SEGMENT/{x,y,z}.tif. Use a writable temp dir.
Neither the NumPy renderer nor the starter tests require these extras.
"""

import argparse
import importlib.metadata
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import bounded_ct as bc
import bounded_render as br
import numpy as np
import range_recovery as rr

RECEIPT = Path(__file__).resolve().parent / "results/bounded/render.json"
RECEIPT_PIN = "88bb097a96dc49abe338eb72aa53fdfa785438f3ddd942ba2586cadaa44b321f"
VILLA = "54e1f07ad8097953035351f4b1db834ee1d59c99"


def verify_meshes(root, doc):
    """Check every coordinate against stock Villa reading the original TIFXYZ."""
    from vc_reader import tifxyz

    for seg, source in doc["sources"].items():
        folder = root / seg
        for name, digest in source["sha256"].items():
            rr.require(
                rr.sha((folder / name).read_bytes()) == digest, "Mesh input changed."
            )
        rr.require(
            json.loads((folder / "meta.json").read_bytes())["scale"] == doc["scale"],
            "Wrong scale.",
        )
        mesh = tifxyz.read(folder, mask=False)
        for win in doc["windows"].values():
            if win["segment"] == seg:
                r, c = win["rc"]
                patch = mesh.xyz[r - 2 : r + 3, c - 2 : c + 3]
                rr.require(patch.tolist() == win["xyz"], "Cutout mismatch.")


def stock(raw, side, stack, start):
    """Read one isolated array. start locates the authenticated octant in XYZ."""
    from vc_reader.reader import open_zarr

    rr.require(len(raw) == side**3, "Wrong temporary array size.")
    xyz = (stack["xyz"] - stack["origin_zyx"][::-1] + start).astype(np.float32)
    unit = stack["normals"].astype(np.float32)
    descriptor = {
        "zarr_format": 2,
        "shape": [side] * 3,
        "chunks": [side] * 3,
        "compressor": None,
        "filters": None,
        "order": "C",
        "dtype": "|u1",
        "fill_value": 0,
        "dimension_separator": ".",
    }
    arrays = []
    with TemporaryDirectory() as folder:
        root = Path(folder)
        (root / ".zarray").write_text(json.dumps(descriptor), encoding="ascii")
        (root / "0.0.0").write_bytes(raw)
        with open_zarr(root, threads=1, cache_writes=False, auth="anonymous") as reader:
            # render_points composites multiple offsets. Call once per plane.
            for offset, mask in zip(br.OFFSETS, stack["valid"], strict=True):
                # Verify the actual float32 geometry also stays in the crop,
                # including both fused and separately rounded displacement.
                combined = xyz + offset * unit.astype(np.float64)
                for t in (xyz + offset * unit, combined, combined.astype(np.float32)):
                    inside = ((t >= start) & (t < start + bc.SIDE - 1)).all(axis=-1)
                    rr.require(
                        np.array_equal(inside, mask), "Reader footprint changed."
                    )
                layer = reader.render_points(xyz, unit, mask, offsets=(offset,))
                rr.require(
                    np.array_equal(np.isfinite(layer), mask), "Reader mask mismatch."
                )
                arrays.append(layer.copy())
    return np.stack(arrays)


def measure(cube, native, row):
    stack = br.render(cube)
    expected = np.array(row["xyz"])
    rr.require(np.array_equal(stack["xyz"][32, 32], expected), "Shifted mesh center.")
    start = stack["origin_zyx"] % 128
    window = tuple(slice(int(x), int(x) + bc.SIDE) for x in start)
    crop = np.frombuffer(native, dtype=np.uint8).reshape((128,) * 3)[window].tobytes()
    rr.require(crop == cube.data, "Different original bytes.")
    valid = stack["valid"]
    local = stock(cube.data, bc.SIDE, stack, np.zeros(3))[valid]
    control = stock(crop, bc.SIDE, stack, np.zeros(3))[valid]
    original = stock(native, 128, stack, start[::-1])[valid]
    rr.require(local.tobytes() == control.tobytes(), "Same-frame stock mismatch.")
    rendered = stack["image"][valid]
    d_local = np.abs(rendered - local)
    d_native = np.abs(rendered - original)
    d_translate = np.abs(local - original)
    rr.require(
        max(d_local.max(), d_native.max(), d_translate.max()) < 0.005,
        "Unexpected cross-frame or NumPy discrepancy.",
    )
    return {
        "train_index": row["train_index"],
        "segment": row["segment"],
        "whole": row["whole"],
        "supported": int(valid.sum()),
        "unsupported": int((~valid).sum()),
        "invalid_normal_pixels": int((~np.isfinite(stack["normals"][..., 0])).sum()),
        "all_layers": int(valid.all(axis=0).sum()),
        "any_layer": int(valid.any(axis=0).sum()),
        "supported_by_layer": valid.sum(axis=(1, 2)).tolist(),
        "zero_intensities": int((rendered == 0).sum()),
        "numpy_center": float(stack["image"][4, 32, 32]),
        "same_frame_exact": int(local.size),
        "translated_exact": int((local == original).sum()),
        "max_abs_stock_shift": float(d_translate.max()),
        "max_abs_numpy_to_stock_crop": float(d_local.max()),
        "max_abs_numpy_to_stock_native": float(d_native.max()),
        "support_sha256": rr.sha(valid.astype("u1").tobytes()),
        "stock_crop_sha256": rr.sha(local.astype("<f4").tobytes()),
        "stock_native_sha256": rr.sha(original.astype("<f4").tobytes()),
    }


def summarize(rows):
    total = {
        k: sum(r[k] for r in rows)
        for k in (
            "supported",
            "unsupported",
            "all_layers",
            "any_layer",
            "invalid_normal_pixels",
            "zero_intensities",
            "same_frame_exact",
            "translated_exact",
        )
    }
    peaks = {
        k: max(r[k] for r in rows)
        for k in (
            "max_abs_stock_shift",
            "max_abs_numpy_to_stock_crop",
            "max_abs_numpy_to_stock_native",
        )
    }
    return dict(
        cubes=len(rows),
        segments=len({r["segment"] for r in rows}),
        requested=total["supported"] + total["unsupported"],
        **total,
        **peaks,
    )


def audit(cache, reference, meshes):
    doc = br.mesh()
    verify_meshes(meshes, doc)
    rows = {k: v for k, v in bc.cases().items() if v["available"]}
    rr.require(set(doc["windows"]) == set(rows) and len(rows) == 13, "Changed sites.")
    pins = {
        rr.key(c["q"]): c["reference_sha256"] for s in rr.plan() for c in s["cases"]
    }
    result = {}
    for key, row in sorted(rows.items()):
        native = rr.local(reference / rr.PREFIX / key, rr.N, pins[key])
        cube = bc.recover(cache, key)
        result[key] = measure(cube, native, row)
    all_rows = list(result.values())
    return {
        "credit": bc.CREDIT,
        "scope": "PHerc0343P 20250521134555. Repeated CT samples inside the same 13 training cubes. No new validation, ink labels or extrapolation.",
        "method": "Bilinear XYZ. Column tangent cross row tangent. Eight in-cube taps. One render_points call per offset in each of three isolated local Zarr arrays. Same-frame compares the recovered 64 cube with an independently cropped native 64 cube. Translated compares stock 64 and native 128 local frames, subject to float32 rounding.",
        "hashes": "C order offset,row,column. Support uses one byte per location. Each stock digest covers only supported values as little-endian float32.",
        "sample": doc["sample"],
        "volume": doc["volume"],
        "mesh_sha256": br.MESH_PIN,
        "cases_sha256": bc.PIN,
        "recovery_sha256": rr.PIN,
        "runtime": {
            "reference_villa_commit": VILLA,
            "vc_reader": importlib.metadata.version("vc_reader"),
            "numpy": np.__version__,
            "threads": 1,
        },
        "offsets": list(br.OFFSETS),
        "shape": [len(br.OFFSETS), 65, 65],
        "summary": summarize(all_rows),
        "crop_only": summarize([r for r in all_rows if not r["whole"]]),
        "cases": result,
    }


def receipt():
    raw = RECEIPT.read_bytes().replace(b"\r\n", b"\n")
    rr.require(rr.sha(raw) == RECEIPT_PIN, "Changed audit record.")
    doc = json.loads(raw)
    rr.require(
        doc["mesh_sha256"] == br.MESH_PIN and doc["cases_sha256"] == bc.PIN,
        "Mismatched audit inputs.",
    )
    return doc


def starter(folder=None):
    """Check the recorded same-frame digests with the installed CPU reader."""
    doc = receipt()
    mismatches = []
    count = 0
    maximum = 0.0
    for key, row in doc["cases"].items():
        cube = bc.load(folder / key.replace("/", "-")) if folder else bc.fixture(key)
        rr.require(cube.key == key, "Unexpected cube for this key.")
        stack = br.render(cube)
        valid = stack["valid"]
        rr.require(
            rr.sha(valid.astype("u1").tobytes()) == row["support_sha256"],
            "Mask changed.",
        )
        image = stock(cube.data, bc.SIDE, stack, np.zeros(3))[valid]
        if rr.sha(image.astype("<f4").tobytes()) != row["stock_crop_sha256"]:
            mismatches.append(key)
        count += image.size
        maximum = max(maximum, float(np.abs(image - stack["image"][valid]).max()))
    return {
        "recorded": doc["runtime"],
        "installed_vc_reader": importlib.metadata.version("vc_reader"),
        "cubes": len(doc["cases"]),
        "supported": int(count),
        "max_abs_numpy_to_stock_crop": maximum,
        "stock_digest_mismatches": mismatches,
        "note": "A different CPU build may change float32 rounding. An exact match checks only the stored render inside this crop.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--starter",
        type=Path,
        nargs="?",
        const=True,
        help="Read the packed cubes or give an extracted bounded directory",
    )
    parser.add_argument("--cache", type=Path, help="Local range cache for full replay")
    parser.add_argument(
        "--reference", type=Path, help="Local original block tree for full replay"
    )
    parser.add_argument(
        "--meshes", type=Path, help="Override the full project's TIFXYZ directory"
    )
    args = parser.parse_args()
    try:
        if args.starter is not None:
            if args.cache or args.reference or args.meshes:
                parser.error("--starter takes no full replay options.")
            result = starter(None if args.starter is True else args.starter)
        else:
            if not (args.cache and args.reference):
                parser.error("Use --starter or supply both --cache and --reference.")
            root = args.meshes or rr.ROOT / "results/local/source/PHerc0343P"
            result = audit(args.cache, args.reference, root)
    except (ImportError, OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    if result.get("stock_digest_mismatches"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
