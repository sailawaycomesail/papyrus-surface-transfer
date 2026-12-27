# SPDX-License-Identifier: MIT
"""Read a PHerc0814 pitch export or a single local uint8 layer stack offline.

Only the 65 × 65 center window is compared for plane order. Files are never
extracted, repaired or resampled. Array equality alone cannot establish where
a stack came from. The signed normals and offsets are those of pitch_patch.
"""

import json
import struct
import zlib
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

CROP = slice(32, 97)
SHAPE = (21, 65, 65)
FULL = (21, 128, 128)
LIMIT = 2 * 1024**2
DEPTH = 1.1995 + (np.arange(21) - 10) * 9.596


class _Invalid(ValueError):
    pass


def _require(ok, message):
    if not ok:
        raise _Invalid(message)


def _bytes(path, limit=LIMIT):
    _require(path.is_file() and not path.is_symlink(), "Expected a regular local file.")
    with path.open("rb") as f:
        data = f.read(limit + 1)
    _require(len(data) <= limit, "File too large for one pitch patch.")
    return data


def _npy(raw):
    # Validate type and dimensions before allocating. Never unpickle a file.
    f = BytesIO(raw)
    fmt = np.lib.format
    version = fmt.read_magic(f)
    _require(version in ((1, 0), (2, 0), (3, 0)), "Unexpected NPY version.")
    reader = (
        fmt.read_array_header_1_0 if version == (1, 0) else fmt.read_array_header_2_0
    )
    shape, fortran, dtype = reader(f)
    _require(
        shape in (SHAPE, FULL) and dtype == np.uint8,
        "Expected uint8 NPY shaped (21,65,65) or (21,128,128).",
    )
    _require(f.tell() + np.prod(shape) == len(raw), "Wrong NPY payload length.")
    return np.frombuffer(raw, dtype=dtype, offset=f.tell()).reshape(
        shape, order="F" if fortran else "C"
    )


def _tiff(raw, *, vector=False):
    try:
        import tifffile
    except ImportError:
        raise _Invalid(
            "Install tifffile for pitch exports and TIFF input, or supply an NPY."
        ) from None
    count, dtype = (3, np.float32) if vector else (21, np.uint8)
    planes = []
    # Use the individual pages, ignoring series metadata and external files.
    with tifffile.TiffFile(BytesIO(raw)) as tif:
        for p in tif.pages:
            _require(
                len(planes) < count
                and p.shape in ((65, 65), (128, 128))
                and (not planes or planes[0].shape == p.shape)
                and p.dtype == dtype
                and p.samplesperpixel == 1
                and p.photometric == 1
                and p.tags.valueof("Orientation", 1) == 1
                and not p.is_tiled,
                "Expected top-left grayscale TIFF pages of the same size, 65 or 128 square. "
                "Use 21 uint8 pages for layers or three float32 pages for XYZ and normals.",
            )
            _require(
                len(p.dataoffsets) == len(p.databytecounts) > 0
                and all(
                    start > 0 and n > 0 and start + n <= len(raw)
                    for start, n in zip(p.dataoffsets, p.databytecounts, strict=True)
                ),
                "Missing or truncated TIFF strip.",
            )
            planes.append(p.asarray(maxworkers=1))
    _require(len(planes) == count, f"Expected {count} TIFF pages.")
    return np.stack(planes)


def _export(path):
    names = ("map.json", "stack.tif", "xyz.tif", "normal.tif")
    required = names[:-1]
    if path.is_dir():
        _require(
            all((path / k).is_file() for k in required),
            "Expected map.json, stack.tif and xyz.tif.",
        )
        return {k: _bytes(path / k) for k in names if (path / k).is_file()}
    with ZipFile(BytesIO(_bytes(path, 8 * LIMIT))) as z:
        members = z.namelist()
        _require(
            len(members) <= 64
            and len(set(members)) == len(members)
            and all(k in members for k in required),
            "Expected one pitch ZIP with map.json, stack.tif and xyz.tif at its root.",
        )
        data = {}
        for name in names:
            if name in members:
                member = z.getinfo(name)
                _require(
                    member.file_size <= LIMIT and member.compress_type in (0, 8),
                    "Use stored or deflated ZIP members up to 2 MiB each.",
                )
                with z.open(name) as f:
                    data[name] = f.read(LIMIT + 1)
                _require(len(data[name]) <= LIMIT, "Oversized export member.")
        return data


def _digest(a):
    return sha256(a.tobytes(order="C")).hexdigest()


def _registration(data, site, origin_rc, xyz, normals):
    m = json.loads(data["map.json"])
    level = 2 if site.split("-")[0] == "20260226000000" else 0
    _require(
        m.get("sample") == "PHerc0814"
        and m.get("volume") == "20261223201937"
        and m.get("site") == site
        and m.get("segment") == site.split("-")[0]
        and m.get("origin_rc") == list(origin_rc)
        and m.get("shape_rc") == [128, 128]
        and m.get("voxel_um") == 9.362
        and m.get("surface_plane") == 10
        and m.get("fine_layer_level") == level
        and m.get("aligned_step") == 0.05 * 2**level,
        "Wrong patch address, scan or frame. Check the selected site and export.",
    )
    for key, expected in (("depth_um", DEPTH), ("depth_voxels", DEPTH / 9.362)):
        offsets = np.asarray(m.get(key))
        _require(
            offsets.shape == (21,)
            and offsets.dtype.kind in "fiu"
            and np.allclose(offsets, expected, rtol=0, atol=1e-10),
            "Wrong signed layer offsets in map.json.",
        )
    if "files" in m:
        hashes = {
            k: m["files"][k + ".tif"]["array_sha256"]
            for k in ("stack", "xyz", "normal")
        }
        _require("normal.tif" in data, "The Python patch export requires normal.tif.")
    else:
        hashes = m["array_sha256"]
    for key, source in (("xyz", xyz), ("normal", normals)):
        if key == "normal" and "normal.tif" not in data:
            _require("normal" not in hashes, "Missing normal.tif.")
            continue
        a = _tiff(data[key + ".tif"], vector=True)
        _require(
            a.shape == (3, 128, 128)
            and _digest(a.astype("<f4", copy=False)) == hashes.get(key)
            and np.array_equal(
                a[:, CROP, CROP].transpose(1, 2, 0), np.asarray(source, np.float32)
            ),
            f"Exported {key}.tif differs from its digest or the selected float32 reference.",
        )
    return hashes["stack"]


def load_stack(path, *, site, origin_rc, xyz, normals, stack_sha256=None):
    """Return (uint8 stack, JSON-safe receipt). Use the full patch origin in row, column order.

    An inconsistent stack digest is reported so the pixels can still be
    inspected. Inconsistent sidecar registration or geometry stops import.
    """
    try:
        path = Path(path)
        _require(not path.is_symlink(), "Select the original file or folder.")
        ext = path.suffix.lower()
        digest = None
        has_normal = False
        if path.is_dir() or ext == ".zip":
            kind = "directory" if path.is_dir() else "zip"
            data = _export(path)
            digest = _registration(data, site, origin_rc, xyz, normals)
            _require(
                isinstance(digest, str)
                and len(digest) == 64
                and all(c in "0123456789abcdef" for c in digest),
                "Missing or malformed stack digest in map.json.",
            )
            has_normal = "normal.tif" in data
            a = _tiff(data["stack.tif"])
            _require(a.shape == FULL, "Pitch exports require 21 pages of 128 by 128.")
        elif ext == ".npy":
            kind, a = "npy", _npy(_bytes(path))
        else:
            _require(
                ext in (".tif", ".tiff"), "Choose a pitch folder, ZIP, TIFF or NPY."
            )
            kind, a = "tiff", _tiff(_bytes(path))
    except _Invalid:
        raise
    except (
        AttributeError,
        BadZipFile,
        EOFError,
        LookupError,
        OSError,
        OverflowError,
        RuntimeError,
        TypeError,
        ValueError,
        struct.error,
        zlib.error,
    ):
        raise ValueError(
            "Cannot read patch. Check map.json, ZIP, NPY or TIFF format and permissions."
        ) from None

    full = a.shape == FULL
    cut = np.ascontiguousarray(a[:, CROP, CROP] if full else a)
    actual = _digest(a)
    registered = digest is not None
    return cut, {
        "format": kind,
        "input_shape": list(a.shape),
        "crop_rc": [32, 32] if full else [0, 0],
        "registration_checked": registered,
        "xyz_checked": registered,
        "normals_checked": has_normal,
        "stack_digest_matches": actual == digest if registered else None,
        "full_stack_matches": actual == stack_sha256
        if full and stack_sha256 is not None
        else None,
        "crop_sha256": _digest(cut),
        "scope": (
            "Matched sidecar address, signed offsets and center XYZ at float32 precision."
            if registered
            else "Bare stack. Placement and scan are unverified."
        ),
    }


def compare_stack(stack, reference):
    """Look only for exact plane relationships. Never infer orientation from a best score."""
    for a in (stack, reference):
        _require(
            isinstance(a, np.ndarray) and a.shape == SHAPE and a.dtype == np.uint8,
            "Pass two 21 by 65 by 65 uint8 stacks.",
        )
    diff = stack != reference
    count = int(diff.sum())
    hits = []
    if not count:
        hits.append(("exact", None, "All 21 planes match the reference window."))
    if np.array_equal(stack[::-1], reference):
        hits.append(("reversed", None, "All 21 planes match in reverse order."))
    for d in (-1, 1):
        a, b = (stack[1:], reference[:-1]) if d < 0 else (stack[:-1], reference[1:])
        if np.array_equal(a, b):
            hits.append(
                (
                    "shifted",
                    d,
                    f"20 overlapping planes match. Input k matches reference k{d:+d}. The other plane was excluded.",
                )
            )
    if len(hits) == 1:
        status, shift, detail = hits[0]
    elif hits:
        status, shift, detail = (
            "ambiguous",
            None,
            "Multiple plane orders agree. Cannot distinguish orientation.",
        )
    else:
        status, shift, detail = (
            "different",
            None,
            "No exact match in the tested orders. Check the scan, location, sampling and precision.",
        )
    return {
        "status": status,
        "reference_minus_input": shift,
        "compared_planes": 20 if shift is not None else 21,
        "equal_pixels": stack.size - count,
        "total_pixels": stack.size,
        "first_difference_krc": np.argwhere(diff)[0].tolist() if count else None,
        "detail": detail,
    }
