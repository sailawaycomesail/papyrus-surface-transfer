# SPDX-License-Identifier: MIT
"""Inspect local VC3D edits on a shared fine CT crop, including signed changes."""

import argparse
import base64
import json
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import field_return as field
import fine_back
import fine_projection as fine
import fine_return
import numpy as np
from field_return import require
from local_source import digest
from scipy.ndimage import map_coordinates

HERE = Path(__file__).resolve().parent
PAGE = HERE / "results/fine_field/edit.html"
DEPTHS = [-51.84, -25.92, 0, 25.92, 51.84]
SIDE = 312
SCALE = float(np.float32(2.215 / (20 * 8.64)))
PHASE = float(np.float32(2.5 / SCALE)) - (390 - 1) / 2


def unit(x):
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    require((norms > 1e-8).all(), "Degenerate surface")
    return x / norms


def normals(g):
    """Centered differences, using a one-sided chord along a free edge."""
    p = np.pad(g, ((1, 1), (1, 1), (0, 0)), mode="edge")
    return unit(np.cross(p[1:-1, 2:] - p[1:-1, :-2], p[2:, 1:-1] - p[:-2, 1:-1]))


def interpolate(g, rc):
    i, j = np.floor(rc).astype(int)
    require(np.all(rc >= 0) and np.all(rc < 4), "Incomplete quad")
    v, u = (rc - np.stack([i, j]))[..., None]
    return (g[i, j] * (1 - u) + g[i, j + 1] * u) * (1 - v) + (
        g[i + 1, j] * (1 - u) + g[i + 1, j + 1] * u
    ) * v


def rays(g):
    """Reproduce the 312 × 312 interior of the 390 × 390 linear raster."""
    require(g.shape == (5, 5, 3) and np.isfinite(g).all(), "Expected 25 controls")
    rc = (np.indices((SIDE, SIDE)) + PHASE) * SCALE
    n = normals(g)
    point = interpolate(g, rc)
    normal = unit(interpolate(n, rc))
    return n, np.stack([point + d / 2.215 * normal for d in DEPTHS])


def sample(ct, xyz):
    require(
        np.all(xyz >= 0) and np.all(np.floor(xyz) + 1 < ct.shape[::-1]),
        "A depth leaves the CT crop",
    )
    values = map_coordinates(
        ct,
        np.moveaxis(xyz[..., ::-1], -1, 0),
        order=1,
        output=np.float64,
        mode="constant",
        cval=np.nan,
        prefilter=False,
    )
    require(
        np.isfinite(values).all() and (values >= 0).all() and (values <= 255).all(),
        "Invalid CT samples",
    )
    return np.rint(values).astype("u1")


def grids(kit, edit, include_rim):
    root, cache = kit / fine.SAMPLE, kit / "geometry"
    src = root / "example-edit.tifxyz" if edit is None else edit
    fine_return._paths(cache, None, root, src)
    parent, _, detail = fine_back.read(root, src, edit is None or include_rim)
    spec, base, _, ref = field.load_field(root)
    if edit is None:
        require(
            digest(b"".join(field.blob(src / k) for k in field.COMPONENTS))
            == fine_back.STROKE_PIN,
            "Changed example stroke",
        )
    official, _, _ = fine.inputs(cache)
    require(official.tobytes() == parent.tobytes() == base.tobytes(), "Wrong parent")
    require(
        [float(np.float32(x)) for x in spec["scale"]] == [SCALE, SCALE], "Wrong pitch"
    )
    data = (
        field.read_grid(src, [5, 5])[0]
        if src.is_dir()
        else field.read_store(src, spec)[0]
    )
    require(
        digest(data.tobytes()) == detail["edit_xyz_sha256"], "Edit changed during read"
    )
    result = {"base": ref.astype(float), "stroke": data.astype(float)}
    with TemporaryDirectory() as tmp, ZipFile(fine_return.ARCHIVE) as archive:
        for method in fine_back.OPTIONS:
            seed = Path(tmp).resolve() / method
            stroke = fine_return._example(archive, seed, method)
            frames = fine_return._compute(seed, stroke, cache, True, False)
            xyz = frames["fine"][0]
            require(
                digest(xyz.tobytes()) == fine_return.EXPECTED[method]["fine"],
                "Wrong projected example",
            )
            result[method] = xyz[fine_back.PATCH].astype(float) - spec["origin_xyz"]
    return spec, field.volume(root, spec), result, detail["changed"]


def pack(a):
    return base64.b64encode(a.tobytes()).decode("ascii")


def render(kit, edit=None, include_rim=False):
    spec, ct, arrays, changed = grids(kit, edit, include_rim)
    origin = spec["origin_xyz"]
    zs = list(range(9866, 10187, 20))
    planes = ct[np.asarray(zs) - origin[2]]
    payload = {
        "zs": zs,
        "xy": pack(planes),
        "origin": origin,
        "depths": DEPTHS,
        "scale": SCALE,
        "phase": PHASE,
        "custom": edit is not None,
        "changed": changed,
        "surf": {},
        "controls": {},
        "stats": {},
    }
    hashes = {"xy": digest(planes.tobytes())}
    for key, g in arrays.items():
        n, xyz = rays(g)
        require(np.all(np.diff(xyz[..., 2], axis=1) > 0), "Folded XY trace")
        raw = sample(ct, xyz)
        payload["controls"][key] = [g.tolist(), n.tolist()]
        payload["surf"][key] = pack(raw)
        hashes[key] = digest(raw.tobytes())
        if key == "base":
            original = raw.astype(np.int16)
            continue
        diff = raw - original
        payload["stats"][key] = [
            {
                "changed": int(np.count_nonzero(v)),
                "min": int(v.min()),
                "max": int(v.max()),
                "peak": int(np.abs(v).argmax()),
            }
            for v in diff
        ]
    template = (HERE / "fine_view.html.in").read_text(encoding="utf-8")
    require(template.count("%%PAYLOAD%%") == 1, "Unexpected template")
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    return template.replace("%%PAYLOAD%%", data).encode("utf-8"), hashes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kit", type=Path, help="directory with PHerc0343P and geometry")
    p.add_argument("--edit", type=Path, help="your local fine export or closed .vcobj")
    p.add_argument("--include-rim", action="store_true")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--verify", action="store_true", help="rebuild the published examples"
    )
    group.add_argument("--output", type=Path, help="new offline HTML file")
    args = p.parse_args()
    try:
        require(not args.verify or args.edit is None, "Use --output for a new edit")
        if args.output:
            dest = fine.new_path(args.output)
            require(dest.suffix == ".html", "Choose a new .html file")
            for source in [args.kit, args.edit]:
                if source is not None:
                    require(
                        not dest.resolve().is_relative_to(source.resolve()),
                        "Use a separate destination",
                    )
        body, hashes = render(fine.check_path(args.kit), args.edit, args.include_rim)
        if args.verify:
            require(
                body == PAGE.read_bytes(), "Viewer disagrees with the stored version"
            )
        else:
            with dest.open("xb") as f:
                f.write(body)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        sqlite3.Error,
        BadZipFile,
    ) as exc:
        p.error(str(exc))
    print(json.dumps({"html_sha256": digest(body), "pixel_sha256": hashes}, indent=2))


if __name__ == "__main__":
    main()
