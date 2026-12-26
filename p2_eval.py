"""Rank the frozen three-scan responses against the released marks."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from eight_data import digest, pin, read, require, write
from ink_metrics import binary_metrics
from nine_plan import tiles

from p2_cpu import VARIANTS, field
from p2_labels import classes, masks
from p2_render import ORDER, ROOT
from p2_study import frozen


def audit_scores(folder):
    plan = frozen()
    for k, h in read(ROOT / "predictions.json").items():
        require(pin(ROOT.parents[1] / k) == h, "Changed prediction receipt " + k)
    info = read(ROOT / "scores.json")
    study = read(ROOT / "study.json")
    require(
        info == read(folder / "scores.json")
        and info["study"] == pin(ROOT / "study.json")
        and study["plan"] == pin(ROOT / "plan.json"),
        "Mismatched CT and output",
    )
    require(
        info["order"] == study["order"] == plan["order"] == list(ORDER),
        "View order changed",
    )
    arrays = {}
    require(set(info["hashes"]) == {"valid", "count", *VARIANTS}, "Unexpected maps")
    for name, h in info["hashes"].items():
        with np.load(folder / (name + ".npz"), allow_pickle=False) as f:
            a = f[name]
        require(digest(a) == h, "Changed array " + name)
        arrays[name] = a
    gate = arrays.pop("valid")
    count = arrays.pop("count")
    n = len(plan["fields"])
    require(gate.dtype == bool and gate.shape == (n, 4, 128, 128), "Bad support")
    require(
        count.dtype == np.uint8
        and count.shape == (n, 128, 128)
        and count.min() >= 1
        and count.max() <= 4,
        "Bad overlap counts",
    )
    for k, v in arrays.items():
        require(
            v.shape == gate.shape
            and v.dtype == np.float32
            and np.all((v >= 0) & (v <= 1))
            and not v[~gate].any(),
            "Unsupported score " + k,
        )
    require(
        np.array_equal(
            arrays["paired"], (arrays["base"] + arrays["turn"]) * np.float32(0.5)
        ),
        "Unequal mixture",
    )
    require(
        all(
            (r["origin"] == q["origin"] and digest(g) == q["valid"])
            for r, q, g in zip(plan["fields"], study["fields"], gate, strict=True)
        ),
        "Field identity or support changed",
    )
    return plan, arrays, gate, count


def table(y, methods, keep):
    target = y[keep].astype(np.int8)
    out = {"n": len(target), "positives": int(target.sum())}
    for key, p in methods.items():
        s = binary_metrics(target, p[keep])
        out[key] = {m: s[m] for m in ("ap", "auroc")}
    return out


def panel(y, methods, mask, regions, origins):
    require(
        y.shape == mask.shape and y.dtype == mask.dtype == bool,
        "Need Boolean supervision",
    )
    require(
        set(regions) == {1, 2, 3, 4} and len(regions) == len(y) == len(origins),
        "Incorrect region mapping",
    )
    require(
        set(methods) == set(VARIANTS)
        and all(v.shape == mask.shape for v in methods.values()),
        "Inconsistent variants",
    )
    pooled = table(y, methods, mask)
    keys = regions[:, None, None]
    rows = []
    for i, o in enumerate(origins):
        row = table(y[i], {k: v[i] for k, v in methods.items()}, mask[i])
        rows.append({"origin": list(o), "region": int(regions[i]), **row})
    tests = {}
    for metric in ("ap", "auroc"):
        diffs = np.array(
            [
                r["paired"][metric] - r["base"][metric]
                for r in rows
                if r["base"][metric] is not None
            ],
            float,
        )
        tests[metric] = {
            "up": int((diffs > 0).sum()),
            "down": int((diffs < 0).sum()),
            "same": int((diffs == 0).sum()),
            "mixed": len(diffs),
            "mean_change": float(diffs.mean()) if len(diffs) else None,
        }
    return {
        "pooled": pooled,
        "regions": [table(y, methods, mask & (keys == i)) for i in range(1, 5)],
        "omitting": [table(y, methods, mask & (keys != i)) for i in range(1, 5)],
        "within": tests,
        "fields": rows,
    }


def measure(y, m, plan, maps, valid, count):
    origins = [x["origin"] for x in plan["fields"]]
    regions = np.array([x["region"] for x in plan["fields"]])
    shared = m & valid.all(axis=1)
    support = {}
    for i, name in enumerate(ORDER):
        good = m & valid[:, i]
        support[name] = {
            "kept": int(good.sum()),
            "omitted": int((m & ~good).sum()),
            "marks": int(y[good].sum()),
        }
    result = {
        "eligible": int(m.sum()),
        "positive": int(y[m].sum()),
        "coverage": support,
        "shared": int(shared.sum()),
        "shared_positive": int(y[shared].sum()),
        "contexts": [int((m & (count == j)).sum()) for j in range(1, 5)],
        "common": {},
    }
    for name, which in (("coarse", "primary"), *((k, "common") for k in ORDER)):
        i = ORDER.index(name)
        keep = m & valid[:, i] if which == "primary" else shared
        row = panel(y, {k: a[:, i] for k, a in maps.items()}, keep, regions, origins)
        print(which, name, row["pooled"], row["within"]["ap"], flush=True)
        if which == "primary":
            result[which] = row
        else:
            result[which][name] = row
    return result


def examples(root, folder, plan, known, target, maps, valid):
    root.mkdir(parents=True, exist_ok=False)
    rows = read(ROOT / "study.json")["fields"]
    for letter, origin in zip("ABCD", plan["examples"], strict=True):
        i = next(j for j, r in enumerate(rows) if r["origin"] == origin)
        ct, g = field(folder, i, rows[i])
        require(np.array_equal(g, valid[i]), "Support mismatch")
        with (root / (letter + ".npz")).open("xb") as stream:
            np.savez_compressed(
                stream,
                ct=ct[:3],
                valid=g[:3],
                origin=np.array(origin, dtype="<i8"),
                baseline=maps["base"][i, :3],
                paired=maps["paired"][i, :3],
                labels=target[i] & known[i],
                support=known[i],
            )


def targets(directory, plan, fetch=False):
    origins = [q["origin"] for q in plan["fields"]]
    v, s = masks(directory)
    mask = tiles(v & s, origins)
    require(
        mask.sum() == (v & s).sum() == 2830770
        and [digest(x) for x in mask] == [q["mask"] for q in plan["fields"]],
        "Mask mismatch",
    )
    known = read(ROOT / "classes.json") if (ROOT / "classes.json").is_file() else None
    raw, stamp = classes(
        directory,
        allow_classes=True,
        fetch=fetch,
        expected_sha256=known["sha256"] if known else None,
    )
    require(raw.shape == v.shape and raw.dtype == np.uint8, "Unexpected mark canvas")
    stamp.update(
        histogram={
            str(i): int(n)
            for i, n in enumerate(np.bincount(raw[v & s], minlength=256))
            if n
        }
    )
    if known:
        require(stamp == known, "Class census changed")
    return tiles(raw > 0, origins), mask, stamp


def run(scores, folder, directory, out, fetch):
    plan, arrays, valid, count = audit_scores(scores)
    require(
        read(folder / "study.json") == read(ROOT / "study.json"), "CT trial changed"
    )
    out.mkdir(parents=True, exist_ok=False)
    y, m, stamp = targets(directory, plan, fetch)
    write(out / "classes.json", stamp)
    examples(out / "examples", folder, plan, m, y, arrays, valid)
    result = measure(y, m, plan, arrays, valid, count)
    write(out / "metrics.json", result)
    if (ROOT / "metrics.json").exists():
        require(result == read(ROOT / "metrics.json"), "Rankings differ")
        for p in (out / "examples").glob("*.npz"):
            with (
                np.load(p, allow_pickle=False) as a,
                np.load(ROOT / "examples" / p.name, allow_pickle=False) as b,
            ):
                require(
                    set(a.files) == set(b.files)
                    and all(np.array_equal(a[k], b[k]) for k in a.files),
                    "Different example",
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores", required=True, type=Path)
    p.add_argument("--ct", required=True, type=Path)
    p.add_argument("--label-cache", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    run(args.scores, args.ct, args.label_cache, args.out, args.fetch)
