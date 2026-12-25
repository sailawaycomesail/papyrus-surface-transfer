"""Cross-check layer pooling, center addresses and CT values without SciPy sampling."""

import argparse
from itertools import product

import numpy as np

import ct
from nine_render import (
    DEC,
    DEPTH,
    META,
    OLD,
    ORDER,
    ROOT,
    access,
    geometry,
    grids,
    require,
    scan,
)
from nine_study import read, verify


def pool_integer(raw):
    a = np.frombuffer(raw, dtype=np.uint8).reshape(109, 128, 128)
    q = np.zeros((21, 128, 128), dtype=np.int16)
    for i in range(4):
        q += a[13 + i : 97 : 4]
    base = q // 4
    extra = ((q % 4) > 2) | (((q % 4) == 2) & ((base % 2) == 1))
    return (base + extra).astype(np.uint8)


def surface(x, origin):
    r, c = origin
    # Independent rational formulation using tenths of a control interval.
    i, j = np.indices((128, 128))
    y, u = np.divmod(2 * (i + r) + 1, 10)
    z, v = np.divmod(2 * (j + c) + 1, 10)
    total = np.zeros((128, 128, 3))
    for a, b in product(range(2), repeat=2):
        weight = (u if a else 10 - u) * (v if b else 10 - v)
        total += x[y + a, z + b] * weight[..., None]
    return total / 100


def lerp(block, points):
    base = np.floor(points).astype(np.int64)
    frac = points - base
    y = np.zeros(points.shape[:-1])
    for delta in product(range(2), repeat=3):
        valid = np.where(np.array(delta), frac, 1 - frac)
        value = block[tuple(np.moveaxis(base + delta, -1, 0))]
        y += value * valid.prod(axis=-1)
    return np.rint(y.astype(np.float32)).astype(np.uint8)


def probe(a):
    points = np.zeros((128, 128), bool)
    grid = [0, 1, 17, 40, 63, 64, 87, 110, 126, 127]
    points[np.ix_(grid, grid)] = True
    points |= ~a.all(axis=0)
    return points


def check(fetch=False):
    valid = verify()
    plan = read(ROOT / "plan.json")
    result = {
        "layer_values": 0,
        "centers": 0,
        "trilinear": {k: 0 for k in ORDER[1:]},
        "fields": len(valid),
    }
    g = grids(fetch)
    with access(fetch):
        volumes = {k: scan(k) for k in (OLD, DEC)}
        for item, mask in zip(plan["fields"], valid, strict=True):
            r, c = item["origin"]
            with np.load(ROOT / item["file"], allow_pickle=False) as data:
                stacks = data["ct"]
            raw = ct.fetch(META["layers"] + f"2/0/{r // 128}/{c // 128}")
            require(
                np.array_equal(stacks[0], pool_integer(raw)), "Mismatched fine layers"
            )
            result["layer_values"] += int(stacks[0].size)
            views = geometry(g, [r, c])
            for key, name in (
                ("previous", "previous"),
                ("axial", "axial"),
                ("smooth", "guard"),
            ):
                require(
                    np.max(abs(surface(g[key], [r, c]) - views[name][0])) < 1e-8,
                    "Wrong XYZ address",
                )
                result["centers"] += 128**2
            probes = probe(mask)
            for key, v in volumes.items():
                left, right = np.array(item["boxes"][key])
                start = left * 64
                block = v.box(start, (right + 1) * 64 - start)
                for i, name in enumerate(ORDER[1:], 1):
                    if (key == OLD) != (name == "previous"):
                        continue
                    p, n, _, supported = views[name]
                    use = probes & supported
                    zyx = (p[use] + DEPTH[:, None, None] * n[use])[..., ::-1] - start
                    values = lerp(block, zyx)
                    require(
                        np.array_equal(stacks[i][:, use], values),
                        "Wrong CT interpolation " + name,
                    )
                    result["trilinear"][name] += int(values.size)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true")
    a = p.parse_args()
    report = check(a.fetch)
    require(report == read(ROOT / "checks.json"), "Check totals changed")
    print(report)
