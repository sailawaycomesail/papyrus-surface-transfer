"""Make ready-to-import TIFXYZ archives with deterministic metadata and a source manifest."""

import argparse
import json
import tempfile
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import numpy as np
from bundle_sources import EXTRA, download
from mesh import (
    CACHE,
    FILES,
    HERE,
    PAIRS,
    RESULTS,
    fetch,
    load_grid,
    save_grid,
    valid_mask,
)
from scipy.spatial import Delaunay
from transfer import mapping, move

BUNDLES = RESULTS / "selected"
AVAILABLE = sorted(
    set(PAIRS) | {p.split("/")[0] for p in json.loads(EXTRA.read_text())}
)


def shape_checks(old, new):
    """Measure local distortion of valid edges and orientation of two triangles per quad."""
    ok = valid_mask(new)
    largest = 0.0
    n_edges = 0
    for axis in (0, 1):
        active = np.take(ok, range(ok.shape[axis] - 1), axis=axis) & np.take(
            ok, range(1, ok.shape[axis]), axis=axis
        )
        a, b = [
            np.linalg.norm(np.diff(m.astype(float), axis=axis)[active], axis=-1)
            for m in [old, new]
        ]
        use = a > 1e-4
        n_edges += int(use.sum())
        largest = max(largest, float(np.max(abs(b[use] / a[use] - 1), initial=0.0)))
    flat = ok[:-1, :-1] & ok[1:, :-1] & ok[:-1, 1:] & ok[1:, 1:]

    def normals(m):
        p, q, r, s = [
            x[flat].astype(float)
            for x in (m[:-1, :-1], m[:-1, 1:], m[1:, :-1], m[1:, 1:])
        ]
        return np.vstack([np.cross(q - p, r - p), np.cross(r - s, q - s)])

    n1, n2 = normals(old), normals(new)
    use = np.linalg.norm(n1, axis=1) > 1e-4
    flips = np.sum(np.sum(n1[use] * n2[use], axis=1) <= 0)
    return dict(
        edges=n_edges,
        max_relative_edge_change=largest,
        triangles=int(use.sum()),
        degenerate_source_triangles=int((~use).sum()),
        opposed_or_collapsed_normals=int(flips),
    )


def add(archive, key, data):
    info = ZipInfo(key, date_time=(2026, 12, 25, 0, 0, 0))
    info.external_attr = 0o100644 << 16
    info.create_system = 3
    archive.writestr(info, data)


def build(sample):
    reg, method, model = mapping(sample)
    if sample in PAIRS:
        records = fetch([sample])
    else:
        records = download(
            {
                k: v
                for k, v in json.loads(EXTRA.read_text()).items()
                if k.startswith(sample + "/")
            }
        )
    train = np.array([p["old_xyz"] for p in reg["points"] if p["used_for_fit"]])
    hull = Delaunay(train)
    grids = []
    name = f"{sample}-on-{reg['new_id']}.zip"
    with tempfile.TemporaryDirectory(dir=BUNDLES) as tmp:
        folder = Path(tmp)
        with ZipFile(folder / name, "w") as arc:
            for key in sorted(records):
                segment = key.split("/")[1]
                grid, meta = load_grid(CACHE / key)
                moved, info = move(grid, reg, model)
                dst = folder / f"{segment}-{method}-on-{reg['new_id']}.tifxyz"
                save_grid(
                    dst,
                    moved,
                    {k: meta[k] for k in ("format", "type", "scale") if k in meta},
                    info,
                )
                support = hull.find_simplex(grid[valid_mask(moved)]) >= 0
                record = dict(
                    segment=segment,
                    source_path=records[key]["path"],
                    directory=dst.name,
                    shape_rc=list(grid.shape[:2]),
                    scale=meta["scale"],
                    outside_fit_hull=int((~support).sum()),
                    **info,
                    **shape_checks(grid, moved),
                    sha256={},
                )
                for fn in FILES:
                    raw = (dst / fn).read_bytes()
                    record["sha256"][fn] = sha256(raw).hexdigest()
                    add(arc, dst.name + "/" + fn, raw)
                grids.append(record)
            counts = {
                key: sum(g[key] for g in grids)
                for key in (
                    "source_valid",
                    "outside_source",
                    "outside_target",
                    "retained",
                    "outside_fit_hull",
                    "edges",
                    "triangles",
                    "opposed_or_collapsed_normals",
                    "degenerate_source_triangles",
                )
            }
            counts["grids"] = len(grids)
            counts["max_relative_edge_change"] = max(
                g["max_relative_edge_change"] for g in grids
            )
            report = dict(
                sample=sample,
                source=reg["old_id"],
                target=reg["new_id"],
                method=method,
                archive=name,
                counts=counts,
                grids=grids,
            )
            manifest = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
            add(arc, "manifest.json", manifest)
            add(arc, "DATA.md", (HERE / "DATA.md").read_bytes())
            add(
                arc,
                "README.txt",
                (
                    f"Papyrus surface transfer  |  {sample}\n\nOpen the extracted .tifxyz directories on volume {reg['new_id']}. The {method} transform has already been applied to geometry from {reg['old_id']}. Do not apply a second transform. Use local CT for verification before annotating. Visibility, layer identity and ink are not certified.\n\nAll data are CC BY-NC 4.0. See DATA.md and manifest.json in this archive. Each source_path is relative to https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/ .\n\nhttps://github.com/sailawaycomesail/papyrus-surface-transfer\n"
                ).encode(),
            )
        with ZipFile(folder / name) as arc:
            if arc.testzip() is not None:
                raise ValueError("Bad ZIP member")
        (folder / name).replace(BUNDLES / name)
        (BUNDLES / (sample + ".json")).write_bytes(manifest)
    print(sample, method, counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", choices=AVAILABLE)
    args = parser.parse_args()
    for sample in [args.sample] if args.sample else AVAILABLE:
        build(sample)
