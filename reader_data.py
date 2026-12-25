"""Package and check six existing CT fields without sampling a scan or running a model.

The 21 planes are surface-normal depths, rows and columns. XYZ is the
unshifted surface in level-0 December voxels. Support is stored as 0 or 1.
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile

import continuous_region as cr

ROOT = Path(__file__).resolve().parent / "results" / "reader"
STUDY = cr.ROOT
KEYS = ("stack", "xyz", "blended", "isolated", "spread", "support", "count")
EDGE = "46527-edge"
REPORTS_SHA = "2310e19f321d811470efd218b90f958d1eec941ac8fbeab316b00a94cfc148a2"
INDEX_SHA = "f866eba4797c8c64dc6116b9d81d1bca9f4808e29593582eadf9519ff7507a1b"
EDGE_SHA = "7ce128ac91f2d5b40491dd1b9de924a03b3a92c66372cf32efc06c69943d7c5e"
# Independent crops of the original v2.6.0 study contexts, including 46527-known.
STACK_SHA = {
    "w016-reserved-1": "4d5ed90ee29f6de376cff81068d5addfa6de2bdd1387fece8a45bc84a0e8af72",
    "w016-reserved-2": "71a4715231dd8f9406725646427a27367c2bb4476762313ec0c7915a9e73e0ee",
    "w016-fresh-1": "1523388b20b82bf3ddc93489848427b919315d50ac72b9780835525ac313dce8",
    "w016-fresh-2": "93eaae7581234f08beb78f047c95277844364c86af50896dd9e7c544f59032b2",
    "46527-reserved-1": "1624b5de5c7f6b8a86111dcedba6e4db22ea1be7331f3f1fea584c807380685d",
    "46527-edge": "f5a3caa04a3492781e37d331c8412c5cc3ddf10d9bd3edb26c4af72a8a7562b2",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(a):
    return sha256(np.ascontiguousarray(a)).hexdigest()


def read(file, pin=None):
    raw = file.read_bytes()
    require(
        pin is None or sha256(raw).hexdigest() == pin, "Source changed: " + file.name
    )
    return json.loads(raw)


def fields():
    rows = read(STUDY / "index.json", INDEX_SHA)
    rows.append(
        {
            "id": EDGE,
            "case": "46527",
            "group": "edge",
            "origin_rc": [1920, 640],
            "shape_rc": [128, 128],
        }
    )
    return rows


def check(a, shape):
    require(set(a) == set(KEYS), "Wrong array names")
    for k in KEYS:
        lead = {"stack": (21,), "xyz": (3,)}.get(k, ())
        dtype = "u1" if k in ("stack", "support", "count") else "<f4"
        require(
            a[k].shape == lead + tuple(shape) and a[k].dtype == np.dtype(dtype),
            f"Bad shape or type of {k}",
        )
    mask = a["support"] == 1
    require(
        mask.any() and np.array_equal(mask, a["support"]), "Nonbinary or empty support"
    )
    require(
        np.array_equal(a["count"] > 0, mask) and a["count"].max() <= 9,
        "Coverage disagrees",
    )
    for k in ("xyz", "blended", "isolated", "spread"):
        require(
            np.isfinite(a[k][..., mask]).all() and np.isnan(a[k][..., ~mask]).all(),
            f"Invalid {k} support",
        )
    for k in ("blended", "isolated", "spread"):
        v = a[k][mask]
        require(
            v.min() >= 0 and v.max() <= (0.5 if k == "spread" else 1),
            "Out of range " + k,
        )
    require(not a["stack"][:, ~mask].any(), "Nonzero CT in gap")
    return mask


def crop(stack, context, origin, shape):
    y, x, h, w = context
    r, c = np.subtract(origin, (y, x))
    n, m = shape
    require(
        tuple(stack.shape[-2:]) == (h, w) and 0 <= r <= h - n and 0 <= c <= w - m,
        "Bad CT crop",
    )
    return np.ascontiguousarray(stack[..., r : r + n, c : c + m])


def prior(row, reports, build):
    key = row["id"]
    source = "46527-known" if key == EDGE else key
    folder = build / source
    receipt = reports[source]
    original = receipt["inputs"]
    stack = np.load(folder / "stack.npy", allow_pickle=False, mmap_mode="r")
    require(
        stack.dtype == np.uint8 and digest(stack) == original["arrays"]["stack"],
        "Original CT mismatch",
    )
    rc, hw = row["origin_rc"], row["shape_rc"]
    a = {"stack": crop(stack, original["context_rc"], rc, hw)}
    with np.load(folder / "maps.npz", allow_pickle=False) as z:
        for name in (*KEYS[1:], "ct"):
            field = z[name]
            require(
                digest(field) == receipt["outputs"][name],
                "Original map mismatch: " + name,
            )
            if key == EDGE:
                field = crop(field, [1536, 256, 512, 640], rc, hw)
            a[name] = field
    require(np.array_equal(a.pop("ct"), a["stack"][10]), "Wrong CT plane")
    a["support"] = a["support"].astype("u1")
    return a


def edge_data(folder):
    m = read(folder / "map.json", EDGE_SHA)

    def t(name):
        v = tifffile.imread(folder / (name + ".tif"))
        require(
            digest(v) == m["arrays"][name]["array_sha256"],
            "Edge source changed: " + name,
        )
        return v

    rc, hw = m["origin_rc"], m["shape_rc"]
    context = m["input"]["context_rc"]
    stack = crop(t("context"), context, rc, hw)
    require(np.array_equal(stack[10], t("surface")), "Edge surface mismatch")
    s = t("support")
    require(
        np.array_equal(s, crop(t("context-support"), context, rc, hw))
        and np.isin(s, [0, 255]).all(),
        "Edge mask mismatch",
    )
    return {
        "stack": stack,
        "xyz": t("xyz"),
        "blended": t("score"),
        "isolated": t("isolated"),
        "spread": t("spread"),
        "support": s // 255,
        "count": t("coverage"),
    }, m["input"]


def write(file, arrays):
    """Stable ZIP timestamps, order and attributes. Hash array bytes separately."""
    with zipfile.ZipFile(file, "x") as z:
        for name in KEYS:
            buf = io.BytesIO()
            np.lib.format.write_array(
                buf,
                np.ascontiguousarray(arrays[name]),
                version=(1, 0),
                allow_pickle=False,
            )
            member = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            member.create_system = 3
            member.external_attr = 0o100644 << 16
            z.writestr(
                member,
                buf.getvalue(),
                compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=6,
            )


def entry(row, reports, a, path, extra=None):
    name = row["id"]
    shape = row["shape_rc"]
    mask = check(a, shape)
    _, sample, ident = cr.CASES[row["case"]]
    source = "46527-known" if name == EDGE else name
    inputs = reports[source]["inputs"]
    keys = {k: digest(a[k]) for k in KEYS}
    require(keys["stack"] == STACK_SHA[name], "Wrong cropped CT")
    d = {
        "id": name,
        "case": row["case"],
        "sample": sample,
        "volume": ident,
        "origin": row["origin_rc"],
        "shape": shape,
        "group": row["group"],
        "sha256": sha256(path.read_bytes()).hexdigest(),
        "arrays": keys,
        "bytes": path.stat().st_size,
        "supported": int(mask.sum()),
        "plane10_sha256": digest(a["stack"][10]),
        "source_field": source,
        "source_stack_sha256": inputs["arrays"]["stack"],
        "context_rc": inputs["context_rc"],
    }
    if name == EDGE:
        d.update(
            {
                "source_export_sha256": EDGE_SHA,
                "context_rc": extra["context_rc"],
                "chunks_zyx": extra["chunks_zyx"],
                "context_stack_sha256": extra["arrays"]["stack"],
            }
        )
    else:
        d["source_archive_sha256"] = row["sha256"]
    return d


def rebuild(build, edge, out):
    require(not out.exists() and not out.is_symlink(), "Choose a new destination")
    reports = read(STUDY / "reports.json", REPORTS_SHA)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as scratch:
        dest = Path(scratch) / "fields"
        dest.mkdir()
        index = []
        for row in fields():
            path = dest / (row["id"] + ".npz")
            a = prior(row, reports, build)
            extra = None
            if row["id"] == EDGE:
                actual, extra = edge_data(edge)
                require(
                    all(digest(a[k]) == digest(actual[k]) for k in KEYS),
                    "Edge differs from study",
                )
                a = actual
            write(path, a)
            index.append(entry(row, reports, a, path, extra))
        (dest / "index.json").write_text(
            json.dumps(index, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        verify(dest)
        require(not out.exists() and not out.is_symlink(), "Destination appeared")
        dest.rename(out)
    return index


def load(path):
    """Read one field without allowing pickled members."""
    with np.load(path, allow_pickle=False) as z:
        require(tuple(z.files) == KEYS, "Unexpected archive members")
        return {k: z[k] for k in KEYS}


def geometry(row, grid, a):
    """Verify registration and the exact count of positive-weight parent windows."""
    origin, shape = row["origin_rc"], row["shape_rc"]
    xyz, _, valid = cr.geometry(grid, origin, shape)
    require(np.array_equal(valid, a["support"]), "Unexpected geometry mask")
    require(
        np.array_equal(xyz[valid].astype("<f4"), a["xyz"][:, valid].T),
        "XYZ differs from the released grid",
    )
    plans = cr.schedules(row["case"], origin, shape)
    count = np.zeros(shape, dtype="u1")
    for top, left in plans["blended"]:
        r, c = top - origin[0], left - origin[1]
        count[max(0, r) : r + 128, max(0, c) : c + 128] += 1
    require(np.array_equal(count * valid, a["count"]), "Wrong overlap count")
    if row["id"] != EDGE:
        return None
    # Reconstruct the smaller, unshifted export footprint without touching the CT.
    top, size = cr.rectangle(cr.union(plans))
    dims = read(STUDY.parent / "PHerc0814.json")["target_shape_zyx"]
    chunks = cr.footprint(*cr.geometry(grid, top, size), dims)
    return {
        "context_rc": [*top, *size],
        "chunks_zyx": [list(c) for c in chunks],
        "arrays": {
            "stack": "2d74987767ed688a374b16fdd71e8fb2d3262d815fe33c2725fd26781815a101"
        },
    }


def check_prior(row, reports, a):
    """Check exposed crops against the already released v2.6.0 outputs."""
    key = row["id"]
    if key == EDGE:
        origins = read(STUDY.parent / "replica" / "origins.json")
        tile = origins.index(row["origin_rc"])
        source = STUDY / "46527-forward.npz"
        require(
            sha256(source.read_bytes()).hexdigest()
            == "d53b551fe4dcd5660e781c9e875cafbde275ac1d00b541f941cbee5184f7d36c",
            "Wrong reference scores",
        )
        with np.load(source, allow_pickle=False) as z:
            for k in ("isolated", "blended"):
                require(
                    digest(z[k][tile]) == digest(a[k]),
                    "Edge differs from the prior " + k + " scores",
                )
        # The old release has no standalone edge spread or surface image.
        # These are the exact array hashes in the separate --context export.
        require(
            digest(a["spread"])
            == "ae134a7c8d01e43f36d29e94c5dbbf52417a1d211c90dbb97f8d10b06126e591",
            "Wrong edge spread",
        )
        require(
            digest(a["stack"][10])
            == "12f7df0c1a42ba5bf46a8993d0eb5714a703bb99702ffeefc9760050ff21587d",
            "Wrong edge CT plane",
        )
        return
    source = STUDY / (key + ".npz")
    require(
        sha256(source.read_bytes()).hexdigest() == row["sha256"], "Wrong source map"
    )
    out = reports[key]["outputs"]
    for k in KEYS[1:]:
        require(digest(a[k]) == out[k], "Map hash differs from study: " + k)
    with np.load(source, allow_pickle=False) as z:
        for k in ("ct", "isolated", "blended", "spread", "support"):
            field = a["stack"][10] if k == "ct" else a[k]
            require(digest(z[k]) == out[k] == digest(field), "Wrong archived " + k)


def verify(directory=ROOT):
    """Check archives and metadata, using only the local release. Return the index."""
    directory = Path(directory)
    index = read(directory / "index.json")
    rows = fields()
    require(
        isinstance(index, list) and len(index) == len(rows), "Wrong number of fields"
    )
    reports = read(STUDY / "reports.json", REPORTS_SHA)
    case = None
    for row, record in zip(rows, index, strict=True):
        name = row["id"]
        path = directory / (name + ".npz")
        require(
            record["id"] == name
            and sha256(path.read_bytes()).hexdigest() == record["sha256"],
            "File mismatch: " + name,
        )
        a = load(path)
        check(a, row["shape_rc"])
        if row["case"] != case:
            case = row["case"]
            grid = cr.released(case)
        extra = geometry(row, grid, a)
        check_prior(row, reports, a)
        require(
            record == entry(row, reports, a, path, extra), "Manifest mismatch: " + name
        )
    return index


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--verify", action="store_true", help="Validate local release files (default)"
    )
    mode.add_argument(
        "--rebuild",
        type=Path,
        nargs=2,
        metavar=("STUDY", "EDGE"),
        help="Repack a full continuous_study.py run and a continuous.py --context export",
    )
    p.add_argument(
        "--out",
        type=Path,
        help="Custom directory to inspect or a new destination for --rebuild",
    )
    args = p.parse_args()
    if args.rebuild:
        if not args.out:
            p.error("--rebuild requires --out with a new directory")
        rows = rebuild(*args.rebuild, args.out)
    else:
        rows = verify(args.out or ROOT)
    print(
        f"Verified {len(rows)} fields, {sum(r['supported'] for r in rows):,} supported centers and {sum(r['bytes'] for r in rows):,} archive bytes."
    )


if __name__ == "__main__":
    main()
