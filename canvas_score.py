"""Compare the original and -t2 PHerc0009B layer images. No label pixels."""

from pathlib import Path
from hashlib import sha256
import argparse
import json

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

DATA = Path(__file__).resolve().parent / "results" / "canvas"
KEYS = ("copy", "resize", "shift", "affine", "villa")
SIDE = 128
INNER = np.s_[32:96, 32:96]
BLOCK = 109 * SIDE**2


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def pinned(path, expected, length=None):
    if length is not None:
        require(path.stat().st_size == length, "Incorrect byte count")
    b = path.read_bytes()
    require(sha256(b).hexdigest() == expected, "Input digest mismatch")
    return b


def sources():
    doc = json.loads(
        pinned(
            DATA / "sources.json",
            "c5e2593477a274f0b0f59ba3f387a639efea6ef42602e6fd0730c1b8752a76c9",
        )
    )
    ids = [tuple(t["origin"]) for t in doc["tiles"]]
    require(len(ids) == len(set(ids)) == 78, "Expected all 78 distinct fields")
    return doc


def rebuild(doc, original, replacement):
    """The arguments point to the two .zarr roots. No network reads."""
    for j, folder in enumerate((original, replacement)):
        pinned(folder / "2/.zarray", doc["level2_headers"][j])
    for tile in doc["tiles"]:
        r, c = tile["origin"]
        path = f"2/0/{r // SIDE}/{c // SIDE}"
        for k, root in (("original", original), ("replacement", replacement)):
            raw = pinned(root / path, tile[k], BLOCK)
            array = np.frombuffer(raw, dtype=np.uint8).reshape(109, SIDE, SIDE)
            yield array.sum(axis=0, dtype=np.uint16).astype("<u2").tobytes()


def images(doc, mirrors=None):
    expected = "c23a4a70d98c69b0f9e1d56a9b84e0cf62f844c8d049d4c6a4fa4fe1bd49e41b"
    n = len(doc["tiles"])
    if mirrors:
        b = b"".join(rebuild(doc, *mirrors))
        require(sha256(b).hexdigest() == expected, "Projection mismatch")
    else:
        b = pinned(DATA / "sum.u16", expected, n * 4 * SIDE**2)
    return np.frombuffer(b, "<u2").reshape(n, 2, SIDE, SIDE) / 109.0


def sample(image, rc):
    return map_coordinates(
        image,
        np.moveaxis(rc, -1, 0),
        order=1,
        prefilter=False,
        mode="constant",
        cval=np.nan,
        output=np.float64,
    )


class Pull:
    """Continuous coordinates, before a label rasterizer's offset or flooring."""

    def __init__(self):
        path = DATA / "uv.npz"
        pinned(path, "b03bf6ffe54493bc8749cc001f5024ad5b83db276a1e39385fe9bcae45a75222")
        with np.load(path, allow_pickle=False) as z:
            self.valid = z["valid"]
            self.target = z["target_full"] / z["target_stored"]
            self.ratio = z["source_full"] / z["target_full"]
            self.old = np.stack([z["rows"], z["cols"]], -1) * (
                z["source_full"] / z["source_stored"]
            )
        require(
            self.valid.shape == (352, 285) and self.valid.sum() == 87961, "UV support"
        )
        src = self.old[self.valid]
        dst = np.argwhere(self.valid) * self.target
        require(np.isfinite(src).all(), "Nonfinite valid coordinate")
        self.shift = np.median(src - dst, axis=0)
        self.fit = np.linalg.lstsq(np.c_[dst, np.ones(len(dst))], src, rcond=None)[0]

    def local(self, dst):
        uv = dst / self.target
        indices = np.floor(uv).astype(np.int64)
        inside = ((indices >= 0) & (indices < np.array(self.valid.shape) - 1)).all(-1)
        r, c = np.moveaxis(np.clip(indices, 0, np.array(self.valid.shape) - 2), -1, 0)
        keep = (
            inside
            & self.valid[r, c]
            & self.valid[r + 1, c]
            & self.valid[r, c + 1]
            & self.valid[r + 1, c + 1]
        )
        pos = np.stack(
            [sample(plane, uv) for plane in np.moveaxis(self.old, -1, 0)], -1
        )
        return np.where(keep[..., None], pos, np.nan)

    def coordinates(self, origin):
        rc = np.moveaxis(np.indices((SIDE, SIDE)), 0, -1)[INNER]
        dst = 4 * (rc + origin + 0.5)
        positions = (
            dst,
            dst * self.ratio,
            dst + self.shift,
            dst @ self.fit[:2] + self.fit[2],
            self.local(dst),
        )
        return {k: p / 4 - origin - 0.5 for k, p in zip(KEYS, positions, strict=True)}


def pearson(x, y):
    x = x - x.mean()
    y = y - y.mean()
    den = np.sqrt(np.sum(x * x) * np.sum(y * y))
    return float(np.sum(x * y) / den) if den else None


def evaluate(pair, coords):
    views = {}
    support = np.ones((64, 64), bool)
    for kind, planes in (
        ("mean", pair),
        ("detail", pair - gaussian_filter(pair, (0, 3, 3), mode="reflect")),
    ):
        old, new = planes
        views[kind] = {"target": new[INNER]}
        for name, grid in coords.items():
            views[kind][name] = sample(old, grid)
        for image in views[kind].values():
            support &= np.isfinite(image)
    n = int(support.sum())
    info = {"supported": n}
    if n < 3072:
        return dict(info, failure="support below 3072"), views
    for kind, fields in views.items():
        vals = {k: pearson(fields["target"][support], fields[k][support]) for k in KEYS}
        if None in vals.values():
            return {"supported": n, "failure": "constant image"}, views
        info[kind] = vals
    return info, views


def summary(rows, kind):
    keep = [r[kind] for r in rows if "failure" not in r]
    if not keep:
        return {"scored": 0}
    a = {k: np.array([r[k] for r in keep]) for k in KEYS}
    stats = {}
    for k, v in a.items():
        s = {"median": float(np.median(v))}
        if k != "villa":
            diff = a["villa"] - v
            s.update(
                wins=int((diff > 0).sum()),
                ties=int((diff == 0).sum()),
                losses=int((diff < 0).sum()),
                median_difference=float(np.median(diff)),
            )
        stats[k] = s
    return {"scored": len(keep), "methods": stats}


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return round(x, 8) if isinstance(x, float) else x


def compare(mirrors=None):
    doc = sources()
    method = Pull()
    rows, pictures = [], []
    for row, pair in zip(doc["tiles"], images(doc, mirrors), strict=True):
        origin = row["origin"]
        coords = method.coordinates(origin)
        stats, views = evaluate(pair, coords)
        rows.append(dict(origin=origin, **stats))
        pictures.append(views["detail"])
    return rounded(
        {
            "shift_rc": method.shift.tolist(),
            "affine_rc": method.fit.tolist(),
            "detail": summary(rows, "detail"),
            "mean": summary(rows, "mean"),
            "fields": rows,
        }
    ), pictures


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument(
        "--cache", type=Path, help="example folder created by canvas_fetch.py --windows"
    )
    g.add_argument(
        "--stores",
        type=Path,
        nargs=2,
        metavar=("ORIGINAL.zarr", "NEW-t2.zarr"),
        help="recompute projections from the two local public layer stores",
    )
    p.add_argument("--all", action="store_true", help="print per-window results too")
    args = p.parse_args()
    if args.cache:
        doc = sources()
        args.stores = [args.cache / doc[k] for k in ("original", "replacement")]
    data, _ = compare(args.stores)
    require(data == json.loads((DATA / "scores.json").read_bytes()), "Replay mismatch")
    if not args.all:
        del data["fields"]
    print(json.dumps(data, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
