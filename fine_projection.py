# SPDX-License-Identifier: MIT
"""Project a PHerc0343P historical returned brush onto its 2.215 µm mesh."""

import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import field_return as field
import numpy as np
import tifffile
from field_return import require
from local_source import digest
from scipy.spatial import Delaunay
from scipy.spatial.distance import cdist
from shift_return import motion_norm

SEG = "20250902170441"
SAMPLE = "PHerc0343P"
FINE = "20260304131111"
PINS = {
    "r2-transform.json": "dfefce43bcd99e7d6cd818aefb8a838a1bd267205ed0226c886712fb6d867887",
    SEG
    + "-t2-meta.json": "3f0cff64fd8af10845e0ec88192fbde3f9de4e3dc89b57e56466d7eb0cbb8a65",
    SEG
    + "-t2-x.tif": "83c8973296b0418e98bf8a19f2ea8a93aaa3812ad57c61c36c121e1489a0d627",
    SEG
    + "-t2-y.tif": "5c7a64012f6d9a990411c2c9fbce0ccb116a0659d292d89da4a95a7696a2936f",
    SEG
    + "-t2-z.tif": "1b08121ff23544530cfa07224b63954d38c5941b622ff255345896aff433b809",
}


HISTORICAL = "20250521134555"
DECEMBER = "20261223151716"
SIZES = {
    "r2-transform.json": 93331,
    SEG + "-t2-meta.json": 322,
    **{f"{SEG}-t2-{k}.tif": 83432 for k in "xyz"},
}
RIM = np.s_[81:90, 71:80]
FIELD = np.s_[82:89, 72:79]
CREDIT = (
    "Vesuvius Challenge contributors, CC BY-NC 4.0. "
    "Test edits and transfer by OpenAI Codex agents."
)


def check_path(path):
    """Reject symbolic links, including dangling and intermediate links."""
    path = Path(path).absolute()
    require(
        not any(p.is_symlink() for p in (path, *path.parents)),
        "Use ordinary paths without symbolic links",
    )
    return path


def new_path(path):
    dest = check_path(path)
    require(
        dest.parent.is_dir() and not dest.exists(),
        "Choose a new path in an existing directory",
    )
    return dest


def publish(stage, dest):
    """Reserve a new directory exclusively after every child has been verified."""
    dest = new_path(dest)
    dest.mkdir(mode=0o700)
    # No replace-by-rename of an existing empty destination. Each child is
    # already complete on this filesystem. Use a private parent directory.
    for child in sorted(stage.iterdir()):
        child.rename(dest / child.name)


def pinned(path):
    require(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size == SIZES[path.name],
        f"Missing or incorrect size for {path.name}",
    )
    raw = path.read_bytes()
    require(digest(raw) == PINS[path.name], f"Unexpected SHA-256 for {path.name}")
    return raw


def inputs(root):
    """Verify all five supplied files before decoding any of them. No requests."""
    root = check_path(root)
    bodies = {k: pinned(root / k) for k in PINS}
    t = json.loads(bodies["r2-transform.json"])
    meta = json.loads(bodies[SEG + "-t2-meta.json"])
    g = np.stack(
        [tifffile.imread(BytesIO(bodies[SEG + "-t2-" + s + ".tif"])) for s in "xyz"], -1
    )
    return g, meta, t


def forward(x, t):
    """Apply the directed r2 map to an N×3 array of historical level-zero XYZ."""
    x = np.asarray(x, dtype="f8")
    require(
        x.ndim == 2 and x.shape[1] == 3 and np.isfinite(x).all(),
        "Expected finite XYZ rows",
    )
    m = np.asarray(t["transformation_matrix"])
    b = t["deformation"]
    z = (x - b["centre"]) / b["scale"]
    u = (np.asarray(b["control_points"]) - b["centre"]) / b["scale"]
    # Official 3-D spline kernel is -r. The matrix alone omits the residual.
    return (
        x @ m[:, :3].T
        + m[:, 3]
        + np.c_[np.ones(len(x)), z] @ np.asarray(b["affine"])
        - cdist(z, u) @ np.asarray(b["weights"])
    )


def support(xyz, bounds):
    require(
        xyz.shape == (165, 126, 3) and xyz.dtype == np.dtype("<f4"),
        "Expected a 165 × 126 × 3 little-endian float32 grid",
    )
    mask = (xyz >= 0).all(-1)
    require(
        np.all(xyz[~mask] == -1) and np.all(xyz[mask] < bounds),
        "Invalid hole or out-of-volume control",
    )
    return mask


def place(before, after, base, t):
    """Check full-grid reproduction, then move only edited historical controls."""
    mask = support(before, [5057, 5057, 5398])
    require(
        np.array_equal(mask, support(after, [5057, 5057, 5398]))
        and np.array_equal(mask, support(base, [13155, 13155, 20714])),
        "A support mask changed",
    )
    require(
        np.array_equal(forward(before[mask], t).astype("<f4"), base[mask]),
        "Reprojection disagrees with fine mesh",
    )
    changed = (after != before).any(-1)
    require(changed.sum() == changed[FIELD].sum(), "Outside supported field")
    old, new = before[changed].astype(float), after[changed].astype(float)
    delta = new - old
    require(motion_norm(delta) <= field.LIMIT, "Excessive motion")
    require(mask[RIM].all(), "Missing surrounding support")
    field.check_faces(before[RIM], after[RIM])
    region = Delaunay(np.asarray(t["deformation"]["control_points"]))
    require(
        (region.find_simplex(np.stack([before[RIM], after[RIM]])) >= 0).all(),
        "Outside registration hull",
    )
    out = base.copy()
    target = forward(new, t)
    out[changed] = target
    require(
        np.array_equal(mask, support(out, [13155, 13155, 20714])),
        "Fine coverage changed",
    )
    require(
        np.array_equal(changed, np.any(base != out, axis=-1)),
        "Changed control lost at storage",
    )
    field.check_faces(base[RIM], out[RIM])
    disp = out[changed].astype(float) - base[changed]
    report = {
        "format": "third-view-1",
        "segment": SEG,
        "sample": SAMPLE,
        "target": FINE,
        "source": HISTORICAL,
        "method": "official-r2",
        "changed": int(changed.sum()),
        "retained": int(mask.sum()),
        "cells_checked": 64,
        "max_motion_fine_voxels": motion_norm(disp),
        "max_motion_um": motion_norm(disp) * 2.215,
        "max_rounding_error_fine_voxels": motion_norm(target - out[changed]),
        "max_motion_vs_scale_only": motion_norm(disp - delta * (8.64 / 2.215)),
        "source_grid": digest(before.tobytes()),
        "source_edit": digest(after.tobytes()),
        "fine_parent": digest(base.tobytes()),
        "xyz_sha256": digest(out.tobytes()),
        "credit": CREDIT,
    }
    return out, report


def write_grid(dest, xyz, label, volume, scale):
    """Write one verified TIFXYZ. The VC3D object UUID is distinct from its name."""
    dest = new_path(dest)
    require(dest.suffix == ".tifxyz", "Use a fresh .tifxyz directory")
    require(
        isinstance(label, str)
        and label.strip()
        and not any(s in label for s in ("/", "\\", "\x00"))
        and isinstance(volume, str)
        and volume.strip(),
        "Invalid surface or volume identity",
    )
    scale = np.asarray(scale, dtype=float)
    require(
        scale.shape == (2,) and np.isfinite(scale).all() and (scale > 0).all(),
        "Use two positive finite grid scales",
    )
    require(
        xyz.ndim == 3
        and xyz.shape[2] == 3
        and xyz.dtype == np.dtype("<f4")
        and np.isfinite(xyz).all(),
        "Expected a finite float32 XYZ grid",
    )
    mask = (xyz >= 0).all(-1)
    require(mask.any() and (xyz[~mask] == -1).all(), "Invalid grid or hole")
    good = xyz[mask]
    header = {
        "name": label,
        "format": "tifxyz",
        "type": "seg",
        "uuid": field.numeric_id({"volume": volume, "surface": label}),
        "scale": scale.tolist(),
        "bbox": [good.min(0).tolist(), good.max(0).tolist()],
        "tiff_dimensions": list(xyz.shape[1::-1]),
        "coordinates": {"volume_uuid": volume, "scale_factor": 1.0},
    }
    with TemporaryDirectory(dir=dest.parent) as tmp:
        target = Path(tmp)
        for i, k in enumerate("xyz"):
            tifffile.imwrite(
                target / (k + ".tif"),
                xyz[..., i].copy(),
                photometric="minisblack",
                metadata=None,
                software=False,
                datetime=False,
            )
        field.store_doc(target / "meta.json", header)
        check, meta = field.read_grid(target, list(xyz.shape[:2]))
        require(
            check.tobytes() == xyz.tobytes() and meta == header,
            "Output verification failed",
        )
        publish(target, dest)
    return header
