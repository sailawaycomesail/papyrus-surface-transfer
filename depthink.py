# SPDX-License-Identifier: MIT
"""Restore the exact plane order of local uint8 CT data without changing pixels.

Trust the reference order separately. A card records it. It does not establish
which direction faces ink, verify the operator, or recover missing pixels.
Requires NumPy. TIFF input and output also use tifffile.
"""

import argparse
import base64
import hashlib
import json
import math
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

FORMAT = "papyrus-pages-1"
LIMIT = 256 * 1024**2
CARD_LIMIT = 24 * 1024**2
ROOT = Path(__file__).resolve().parent / "results/depthink"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def check_shape(shape):
    require(
        type(shape) is list
        and len(shape) == 3
        and all(type(x) is int and x > 0 for x in shape)
        and 2 <= shape[0] <= 256
        and math.prod(shape) <= LIMIT,
        "Use 2–256 nonempty pages and at most 256 MiB of uint8 pixels.",
    )


def stack_check(stack):
    require(
        isinstance(stack, np.ndarray) and stack.dtype == np.uint8,
        "Use a uint8 array in depth, row, column order.",
    )
    check_shape(list(stack.shape))


def decode(card):
    keys = {
        "format",
        "shape",
        "planes",
        "stack_sha256",
        "valid_bits",
        "valid_sha256",
        "depth_um",
    }
    require(
        type(card) is dict and set(card) == keys and card["format"] == FORMAT,
        "Unknown order card.",
    )
    shape = card["shape"]
    check_shape(shape)
    pages = card["planes"]
    require(type(pages) is list and len(pages) == shape[0], "Wrong page count on card.")
    for h in [*pages, card["stack_sha256"]]:
        require(
            type(h) is str and re.fullmatch("[0-9a-f]{64}", h),
            "Malformed page or stack digest.",
        )
    require(len(set(pages)) == shape[0], "Repeated pages have ambiguous identities.")
    d = card["depth_um"]
    if d is not None:
        require(
            type(d) is list
            and len(d) == shape[0]
            and all(type(x) in (float, int) and -1e12 <= x <= 1e12 for x in d)
            and len(set(d)) == len(d),
            "Use one distinct, finite signed depth per plane.",
        )
    bits = card["valid_bits"]
    if bits is None:
        require(card["valid_sha256"] is None, "Missing mask.")
        return None
    n = shape[1] * shape[2]
    require(
        type(bits) is str and len(bits) == 4 * ((n + 23) // 24), "Wrong mask length."
    )
    raw = base64.b64decode(bits, validate=True)
    require(
        len(raw) == (n + 7) // 8 and base64.b64encode(raw).decode() == bits,
        "Malformed mask.",
    )
    v = np.unpackbits(np.frombuffer(raw, np.uint8))
    require(not v[n:].any() and v[:n].any(), "Invalid padding or empty mask.")
    mask = v[:n].reshape(shape[1:]).astype(bool)
    require(digest(mask) == card["valid_sha256"], "Mask digest mismatch.")
    return mask


def order_card(trusted, *, valid=None, depth_um=None):
    """Record a trusted sequence. Optional validity applies to every plane."""
    stack_check(trusted)
    bits = mask_hash = None
    if valid is not None:
        require(
            isinstance(valid, np.ndarray)
            and valid.dtype == bool
            and valid.shape == trusted.shape[1:],
            "Expected a matching 2D boolean mask.",
        )
        bits = base64.b64encode(np.packbits(valid)).decode()
        mask_hash = digest(valid)
    card = {
        "format": FORMAT,
        "shape": list(trusted.shape),
        "planes": [digest(a) for a in trusted],
        "stack_sha256": digest(trusted),
        "valid_bits": bits,
        "valid_sha256": mask_hash,
        "depth_um": None if depth_um is None else np.asarray(depth_um).tolist(),
    }
    decode(card)
    return card


def restore(observed, card):
    """Return an exact copy in reference order, input indices and optional mask."""
    stack_check(observed)
    mask = decode(card)
    require(list(observed.shape) == card["shape"], "Stack shape differs from the card.")
    lookup = {}
    for i, page in enumerate(observed):
        h = digest(page)
        require(h not in lookup, f"Duplicate input page at index {i}.")
        lookup[h] = i
    take = []
    for j, h in enumerate(card["planes"]):
        require(h in lookup, f"Reference page {j} is missing or has changed pixels.")
        take.append(lookup[h])
    ordered = np.ascontiguousarray(observed[take])
    require(
        digest(ordered) == card["stack_sha256"], "Reassembled stack digest mismatch."
    )
    return ordered, take, mask


def load(path):
    """Read a single grayscale stack. No object arrays, external links or sidecars."""
    path = Path(path)
    require(
        path.is_file() and path.stat().st_size <= LIMIT + 4 * 1024**2,
        "Missing or oversized local stack.",
    )
    if path.suffix.lower() == ".npy":
        with path.open("rb") as f:
            version = np.lib.format.read_magic(f)
            require(version in ((1, 0), (2, 0)), "Use a v1 or v2 NumPy array.")
            header = (
                np.lib.format.read_array_header_1_0
                if version == (1, 0)
                else np.lib.format.read_array_header_2_0
            )
            shape, column_major, dtype = header(f)
            check_shape(list(shape))
            require(dtype == np.dtype("u1") and not column_major, "Use C-order uint8.")
            require(
                path.stat().st_size - f.tell() == math.prod(shape),
                "Unexpected NumPy payload length.",
            )
            a = np.fromfile(f, dtype=np.uint8, count=math.prod(shape)).reshape(shape)
    else:
        require(
            path.suffix.lower() in (".tif", ".tiff"), "Use a .npy, .tif or .tiff file."
        )
        import tifffile

        with tifffile.TiffFile(path, is_ome=False) as tf:
            require(2 <= len(tf.pages) <= 256, "Expected 2–256 grayscale TIFF pages.")
            h, w = tf.pages[0].shape
            shape = [len(tf.pages), h, w]
            check_shape(shape)
            a = np.empty(shape, np.uint8)
            for k, p in enumerate(tf.pages):
                require(
                    p.axes == "YX"
                    and p.shape == (h, w)
                    and p.dtype == np.uint8
                    and not p.subifds
                    and p.photometric == tifffile.PHOTOMETRIC.MINISBLACK
                    and p.tags.valueof("Orientation", 1) == 1
                    and p.samplesperpixel == 1,
                    f"Page {k} must be top-left grayscale uint8 at the original size.",
                )
                a[k] = p.asarray(maxworkers=1)
    stack_check(a)
    return a


def from_geometry(file):
    """Make a reference from known geometry and a block with explicit source coverage."""
    from depthink_geometry import geometry_reference

    keys = (
        "ct",
        "ct_valid",
        "origin_zyx",
        "xyz",
        "normals",
        "voxel_um",
        "depth_um",
        "valid",
    )
    with np.load(file, allow_pickle=False) as z:
        require(
            all(k in z.files for k in keys), "Incomplete geometry. See DEPTHINK.md."
        )
        a = {k: z[k] for k in keys}
    require(
        a["voxel_um"].ndim == 0 and a["voxel_um"].dtype.kind in "iuf",
        "Expected scalar voxel size.",
    )
    a["voxel_um"] = a["voxel_um"].item()
    stack = geometry_reference(**a)
    return order_card(stack, valid=a["valid"], depth_um=a["depth_um"])


def example(name):
    from depthink_geometry import geometry_reference

    require(name in tuple("ABCD"), "Choose A, B, C or D.")
    base = ROOT / "reference"
    meta = json.loads((base / "index.json").read_bytes())
    rec = meta["examples"][name]
    with np.load(ROOT / (name + ".npz"), allow_pickle=False) as f:
        stack, valid = f["ct"], f["valid"]
    require(
        digest(stack) == rec["layers_sha256"] and digest(valid) == rec["valid_sha256"],
        "Example mismatch.",
    )
    path = base / (name + ".npz")
    require(
        hashlib.sha256(path.read_bytes()).hexdigest() == rec["sha256"],
        "Changed CT reference.",
    )
    with np.load(path, allow_pickle=False) as z:
        ct = geometry_reference(
            z["ct"],
            z["ct_valid"],
            z["origin_zyx"],
            z["xyz"],
            z["normals"],
            meta["voxel_um"],
            meta["depth_um"],
            valid,
        )
    require(np.array_equal(stack, ct), "CT and layer bytes disagree.")
    return stack, order_card(ct, valid=valid, depth_um=meta["depth_um"])


def save_json(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def load_card(path):
    def distinct(pairs):
        require(len(dict(pairs)) == len(pairs), "Repeated JSON key.")
        return dict(pairs)

    require(path.stat().st_size <= CARD_LIMIT, "Oversized order card.")
    return json.loads(path.read_bytes(), object_pairs_hook=distinct)


def deliver(folder, observed, card, *, tiff=False, demo=False):
    ordered, take, mask = restore(observed, card)
    report = {
        "status": "already_ordered" if take == list(range(len(take))) else "restored",
        "output_to_input": take,
        "shape": list(ordered.shape),
        "input_sha256": digest(observed),
        "stack_sha256": digest(ordered),
        "depth_um": card["depth_um"],
        "supported_rays": None if mask is None else int(mask.sum()),
        "unsupported_rays": None if mask is None else int((~mask).sum()),
        "valid_sha256": card["valid_sha256"],
    }
    folder = Path(folder)
    require(
        not folder.exists() and not folder.is_symlink() and folder.parent.is_dir(),
        "Choose a new output directory.",
    )
    with TemporaryDirectory(dir=folder.parent) as tmp:
        stage = Path(tmp)

        def save(out, name, a):
            np.save(out / (name + ".npy"), a, allow_pickle=False)
            if tiff:
                import tifffile

                tifffile.imwrite(
                    out / (name + ".tif"), a, photometric="minisblack", metadata=None
                )

        save(stage, "ordered", ordered)
        if mask is not None:
            save(stage, "valid", mask.astype(np.uint8))
        if demo:
            save(stage, "received", observed)
        save_json(stage / "order.json", card)
        save_json(stage / "report.json", report)
        require(
            np.array_equal(load(stage / "ordered.npy"), ordered), "NPY readback failed."
        )
        if tiff:
            require(
                np.array_equal(load(stage / "ordered.tif"), ordered),
                "TIFF readback failed.",
            )
        folder.mkdir()
        for p in sorted(stage.iterdir()):
            p.rename(folder / p.name)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    for name in ("record", "geometry", "restore", "demo"):
        p = sub.add_parser(name)
        if name == "demo":
            p.add_argument("site", choices=list("ABCD"))
        else:
            p.add_argument("source", type=Path)
        if name == "restore":
            p.add_argument("card", type=Path)
        p.add_argument("output", type=Path)
        if name in ("restore", "demo"):
            p.add_argument(
                "--tiff",
                action="store_true",
                help="Also write uncompressed grayscale TIFFs.",
            )
    a = ap.parse_args(argv)
    try:
        if a.action in ("record", "geometry"):
            c = (
                order_card(load(a.source))
                if a.action == "record"
                else from_geometry(a.source)
            )
            save_json(a.output, c)
            print("Saved", len(c["planes"]), "page digests in the supplied order.")
            return 0
        if a.action == "demo":
            original, c = example(a.site)
            stack = original[::-1]
        else:
            c = load_card(a.card)
            stack = load(a.source)
        result = deliver(a.output, stack, c, tiff=a.tiff, demo=a.action == "demo")
        print(json.dumps(result, indent=2))
        return 0
    except (
        ValueError,
        OSError,
        ImportError,
        KeyError,
        TypeError,
        OverflowError,
        EOFError,
    ) as e:
        ap.exit(1, f"Stopped: {e}\n")


if __name__ == "__main__":
    main()
