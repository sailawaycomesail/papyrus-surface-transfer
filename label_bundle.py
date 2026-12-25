"""Transfer five native UV canvases with their historical geometry, and query the result."""

import argparse
import io
import json
import tempfile
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import tifffile
from bundles import add
from ink import CACHE, MANIFEST, SAMPLE, Segment
from mesh import HERE, RESULTS, save_grid, valid_mask
from PIL import Image
from transfer import mapping, move

OUT = RESULTS / "labels"
PACK = OUT / "PHerc0139-native-UV-on-20261223220525.zip"
STEP = 20


def supported(grid, shape_zyx):
    """Keep cells with room for our depth stack and a well-defined surface normal."""
    ok = (
        valid_mask(grid)
        & (grid >= 12).all(-1)
        & (grid < np.array(shape_zyx)[::-1] - 12).all(-1)
    )
    good = ok[:-1, :-1] & ok[1:, :-1] & ok[:-1, 1:] & ok[1:, 1:]
    a, b, c, d = grid[:-1, :-1], grid[:-1, 1:], grid[1:, :-1], grid[1:, 1:]
    reference = np.cross(c - a, b - a)
    for dy in (c - a, d - b):
        for dx in (b - a, d - c):
            good &= (np.linalg.norm(dy, axis=-1) <= 27) & (
                np.linalg.norm(dx, axis=-1) <= 27
            )
            normal = np.cross(dy, dx)
            good &= (np.linalg.norm(normal, axis=-1) > 1e-3) & (
                (normal * reference).sum(-1) > 0
            )
    return good


def labels(ink, supervision, cells):
    expected = tuple((np.array(cells.shape) + 1) * STEP)
    if ink.shape != expected or supervision.shape != expected:
        raise ValueError("Canvas and historical grid disagree")
    codes = np.full(expected, 255, np.uint8)
    for i, supported_row in enumerate(cells):
        sl = np.s_[i * STEP : (i + 1) * STEP, :-STEP]
        keep = supervision[sl] & np.repeat(supported_row, STEP)[None, :]
        codes[sl] = np.where(keep, ink[sl], 255)
    return codes


def build():
    reg, method, f = mapping(SAMPLE)
    if method != "smooth" or reg["new_id"] != MANIFEST["target"]:
        raise ValueError("Unexpected selected transfer")
    OUT.mkdir(exist_ok=True)
    manifest = dict(
        source=reg["old_id"],
        target=reg["new_id"],
        method=method,
        label_set=MANIFEST["label_set"],
        sample=SAMPLE,
        license="CC BY-NC 4.0",
        codes={"0": "supervised background", "1": "supervised ink", "255": "ignore"},
        spacing=STEP,
        segments={},
    )
    with tempfile.TemporaryDirectory(dir=OUT) as temp:
        folder = Path(temp)
        with ZipFile(folder / PACK.name, "w") as arc:
            for ident in MANIFEST["segments"]:
                seg = Segment(ident)
                meta = json.loads(
                    (CACHE / seg.src["grid_path"] / "meta.json").read_text()
                )
                moved, info = move(seg.grid, reg, f)
                cells = supported(seg.grid, reg["source_shape_zyx"]) & supported(
                    moved, reg["target_shape_zyx"]
                )
                codes = labels(seg.ink, seg.supervision, cells)
                dest = folder / f"{ident}-native-UV-on-{reg['new_id']}.tifxyz"
                save_grid(
                    dest,
                    moved,
                    {k: meta[k] for k in ("type", "format", "scale") if k in meta},
                    info,
                )
                png = folder / f"{ident}-labels.png"
                Image.fromarray(codes).save(png)
                with Image.open(png) as im:
                    if not np.array_equal(np.asarray(im), codes):
                        raise ValueError("Mask readback mismatch")
                hashes = {}
                for path in [*sorted(dest.iterdir()), png]:
                    k = path.relative_to(folder).as_posix()
                    data = path.read_bytes()
                    hashes[k] = sha256(data).hexdigest()
                    add(arc, k, data)
                row = dict(
                    directory=dest.name,
                    mask=png.name,
                    shape_rc=codes.shape,
                    source_grid=seg.src["grid_path"],
                    native_labels=seg.src["label_path"],
                    source_supervised=int(seg.supervision.sum()),
                    excluded_ink_outside_supervision=int(
                        np.count_nonzero(seg.ink & ~seg.supervision)
                    ),
                    dropped_supervised=int(
                        seg.supervision.sum() - np.count_nonzero(codes != 255)
                    ),
                    ink=int(np.count_nonzero(codes == 1)),
                    background=int(np.count_nonzero(codes == 0)),
                    sha256=hashes,
                )
                manifest["segments"][ident] = row
                print(
                    ident,
                    row["ink"],
                    row["background"],
                    row["dropped_supervised"],
                    flush=True,
                )
                del seg, codes
            raw = (json.dumps(manifest, indent=2) + "\n").encode()
            add(arc, "manifest.json", raw)
            add(arc, "inputs.json", (RESULTS / "ink" / "inputs.json").read_bytes())
            add(arc, "DATA.md", (HERE / "DATA.md").read_bytes())
            add(
                arc,
                "README.txt",
                b"""PHerc0139 native label canvas, transferred to 20261223220525
Pair each mask only with the matching historical-UV TIFXYZ here.
The coordinates are already in the December volume. Do not transform twice.
Interpolate the grid at ((row+0.5)/20, (col+0.5)/20).
Mask codes are 0 for supervised background, 1 for ink and 255 for ignore.
These are transferred labels. Check the layer on local CT before use.
For credit, original label sources, licensing and modifications see DATA.md and inputs.json.
https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.0.0/LABELS.md
""",
            )
        with ZipFile(folder / PACK.name) as arc:
            if arc.testzip() is not None:
                raise ValueError("Archive integrity failure")
        (folder / PACK.name).replace(PACK)
        (OUT / "manifest.json").write_bytes(raw)


def locate(ident, row, col):
    """Read a supervised pixel at its bilinearly interpolated surface position."""
    with ZipFile(PACK) as z:
        meta = json.loads(z.read("manifest.json"))
        rec = meta["segments"][ident]
        h, w = rec["shape_rc"]
        if not (0 <= row < h and 0 <= col < w):
            raise ValueError("Pixel outside canvas")
        with Image.open(io.BytesIO(z.read(rec["mask"]))) as mask:
            code = mask.getpixel((col, row))
        if code == 255:
            raise ValueError("Ignored or unsupported pixel")
        r, c = row // STEP, col // STEP
        v, u = ((row % STEP) + 0.5) / STEP, ((col % STEP) + 0.5) / STEP
        grid = np.stack(
            [
                tifffile.imread(
                    io.BytesIO(z.read(rec["directory"] + "/" + a + ".tif"))
                )[r : r + 2, c : c + 2]
                for a in "xyz"
            ],
            axis=-1,
        )
        if grid.shape != (2, 2, 3) or not valid_mask(grid).all():
            raise ValueError("Incomplete grid cell")
        xyz = np.einsum("i,j,ijk->k", [1 - v, v], [1 - u, u], grid)
        return dict(
            volume=meta["target"],
            segment=ident,
            row_col=[row, col],
            label=code,
            xyz=xyz.tolist(),
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    sub.add_parser("build", help="Rebuild from hash-pinned public files")
    query = sub.add_parser("point", help="Read target XYZ for a supervised UV pixel")
    query.add_argument("segment", choices=list(MANIFEST["segments"]))
    query.add_argument("row", type=int)
    query.add_argument("col", type=int)
    args = ap.parse_args()
    if args.action == "build":
        build()
    else:
        print(json.dumps(locate(args.segment, args.row, args.col), indent=2))
