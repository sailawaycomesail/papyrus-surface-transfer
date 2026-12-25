"""Follow-up on PHerc0841. Contrast overlapping predictions with simple map smoothing."""

import argparse
from pathlib import Path

import numpy as np

from continuous_metrics import filtered
from eight_data import ROOT, digest, read, read_maps, require, write
from eight_eval import arrays
from eight_metrics import _counts, _rank
from test_eight_metrics import oracle

NAMES = ("isolated", "blur", "uniform", "hann")


def blur(origins, array, valid):
    """Filter across the original seams, without exposing validation or mark locations."""
    rc = np.asarray(origins)
    top = rc.min(0)
    shape = rc.max(0) - top + 128
    full = np.full(shape, np.nan, "f4")
    for (r, c), tile, keep in zip(rc - top, array, valid, strict=True):
        full[r : r + 128, c : c + 128] = np.where(keep, tile, np.nan)
    whole = filtered(full)
    return np.stack([whole[r : r + 128, c : c + 128] for r, c in rc - top])


def jumps(origins, mask, maps):
    """Restrict all six samples of each across-edge comparison to shared support."""
    index = {tuple(k): i for i, k in enumerate(origins)}
    sums = np.zeros((len(maps), 3), float)
    samples = 0
    for (r, c), i in index.items():
        for axis, neighbor in enumerate(((r + 128, c), (r, c + 128))):
            if neighbor not in index:
                continue
            j = index[neighbor]

            def cut(a, i=i, j=j, axis=axis):
                l = np.swapaxes(a[i], axis, 0)
                h = np.swapaxes(a[j], axis, 0)
                return np.stack((l[-17], l[-16], l[-1], h[0], h[15], h[16]))

            use = cut(mask).all(0)
            samples += int(use.sum())
            for k, x in enumerate(maps.values()):
                a = cut(x)[:, use].astype(float)
                sums[k] += np.abs(a[1::2] - a[::2]).sum(1)
    return samples, sums


def ratios(count, sums):
    require(
        count > 0 and np.isfinite(sums).all(), "No valid cross-boundary comparisons"
    )
    table = {}
    for name, (a, b, c) in zip(NAMES, sums / count, strict=True):
        table[name] = {
            "seam": float(b),
            "offset": float((a + c) / 2),
            "ratio": float(2 * b / (a + c)) if a + c else None,
        }
    return {"pairs": count, "jumps": table}


def rank(y, x):
    a, b = oracle(y, x)
    order = np.argsort(x)[::-1]
    row = _rank(y[order], x[order], 0, _counts(y))
    for k, v in (("ap", a), ("auroc", b)):
        require(
            row[k] == v
            or (row[k] is not None and v is not None and abs(row[k] - v) < 1e-12),
            "Independent ranks disagree",
        )
    return {"ap": row["ap"], "auroc": row["auroc"]}


def report(y, values, counts, sums, entry):
    ranks = {k: rank(y, a) for k, a in values.items()}
    for key, base in (("isolated", "fixed"), ("hann", "overlap")):
        require(
            all(x == entry[base]["guard"][k] for k, x in ranks[key].items()),
            "Primary comparison changed",
        )
    require(
        len(y) == entry["n_supervised"] and int(y.sum()) == entry["n_positive"],
        "Support changed",
    )
    return {"scores": ranks, **ratios(counts, sums), **_counts(y)}


def local(origins, mask, marks, values):
    rows = []
    for i, (rc, v, y) in enumerate(zip(origins, mask, marks, strict=True)):
        result = {k: rank(y[v], a[i][v]) for k, a in values.items()}
        rows.append({"origin": list(map(int, rc)), "scores": result, **_counts(y[v])})
    return rows


def summary(rows):
    mixed = [r for r in rows if r["status"] == "ok"]
    out = {
        "fields": len(rows),
        "mixed": len(mixed),
        "undefined": len(rows) - len(mixed),
    }
    for metric in ("ap", "auroc"):
        v = {key: np.array([r["scores"][key][metric] for r in mixed]) for key in NAMES}
        gain = v["hann"] - v["isolated"]
        out[metric] = {
            "better": int((gain > 0).sum()),
            "worse": int((gain < 0).sum()),
            "equal": int((gain == 0).sum()),
            "means": {k: float(a.mean()) if a.size else None for k, a in v.items()},
        }
    return out


def run(cache):
    cases = arrays(cache)
    primary = read(ROOT / "metrics.json")["primary"]
    pins = read(ROOT / "uniform.json")
    equal = read_maps(ROOT / "uniform.npz", **{k: v["equal"] for k, v in pins.items()})
    segments = {}
    scores = {k: [] for k in NAMES}
    target = []
    count = 0
    sums = np.zeros((4, 3), float)
    rows = []
    for seg, a in cases.items():
        valid = a["valid"]["guard"]
        origins = a["origins"]
        mask = a["mask"] & valid
        y = a["labels"][mask]
        fixed = a["fixed"]["guard"]
        same = equal[seg]
        blend = a["overlap"]["guard"]
        h = pins[seg]
        require(
            same.dtype == np.float32
            and same.shape == mask.shape
            and np.isfinite(same).all()
            and 0 <= same.min() <= same.max() <= 1
            and not same[~valid].any(),
            "Wrong uniform maps",
        )
        require(
            (digest(valid), digest(fixed), digest(blend))
            == (h["valid"], h["isolated"], h["hann"]),
            "Wrong study view",
        )
        data = {
            "isolated": fixed,
            "blur": blur(origins, fixed, valid),
            "uniform": same,
            "hann": blend,
        }
        n, delta = jumps(origins, mask, data)
        count += n
        sums += delta
        values = {k: a[mask] for k, a in data.items()}
        fields = local(origins, mask, a["labels"], data)
        rows.extend(fields)
        result = report(y, values, n, delta, primary["segments"][seg])
        segments[seg] = {**result, "fields": fields, "by_field": summary(fields)}
        target.append(y)
        for k, x in values.items():
            scores[k].append(x)
        print(seg, result["scores"], flush=True)
    pooled = report(
        np.concatenate(target),
        {k: np.concatenate(v) for k, v in scores.items()},
        count,
        sums,
        primary["pooled"],
    )
    return {
        "scope": "Post-outcome comparison on the same masked centers. No additional test data.",
        "pooled": pooled,
        "by_field": summary(rows),
        "segments": segments,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    data = run(a.cache)
    if a.out:
        write(a.out, data)
    else:
        require(data == read(ROOT / "controls.json"), "Control results differ")
    print(data["pooled"], data["by_field"])
