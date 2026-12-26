"""Retrospective use of the same nine schedules on the three earlier specimens."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
from eight_data import ROOT as EIGHT, digest, read, require, write
from nine_overlap import assemble, windows
from p2_cpu import ROOT as P2, field
from p2_prior import SEGMENT, source
from sweep_predict import ROOT, combine
from sweep_views import MODES

SCANS = ("coarse", "mid", "fine")


def cohort_names():
    return (*SCANS, SEGMENT, *read(EIGHT / "plan.json")["segments"])


def inputs(name, fragment, scroll):
    if name in SCANS:
        study = read(P2 / "study.json")
        require(study == read(fragment / "study.json"), "Changed PHerc0500P2 roster")
        j = study["order"].index(name)
        ct, mask, origins = [], [], []
        for i, row in enumerate(study["fields"]):
            x, v = field(fragment, i, row)
            ct.append(x[j].copy())
            mask.append(v[j].copy())
            origins.append(tuple(row["origin"]))
        return origins, ct, np.stack(mask)
    origins, x, v = source(name, scroll)
    return origins, [a[0] for a in x], v[:, 0]


def predict(name, fragment, scroll, folder, engine, batch):
    """A restart can reuse batches with matching source and content digests."""
    from continuous_cpu import hann, sigmoid

    origins, ct, valid = inputs(name, fragment, scroll)
    directory = folder / name
    directory.mkdir(exist_ok=True, parents=True)
    rows = list(windows(origins).items())
    probs = np.empty((len(rows), 8, 128, 128), np.float32)
    hashes = []
    for start in range(0, len(rows), batch):
        subset = rows[start : start + batch]
        keys = [k for k, _ in subset]
        stack = np.stack([assemble(ct, parts) for _, parts in subset])
        src = digest(stack)
        file = directory / f"b{start // batch:04}.npz"
        if not file.exists():
            logits = engine.logits(stack)
            with file.with_suffix(".part").open("wb") as f:
                np.savez(
                    f, keys=np.array(keys), logits=logits, sha=digest(logits), src=src
                )
            file.with_suffix(".part").replace(file)
        with np.load(file, allow_pickle=False) as z:
            logits = z["logits"]
            require(
                str(z["src"]) == src
                and np.array_equal(z["keys"], keys)
                and digest(logits) == str(z["sha"])
                and logits.dtype == np.float32
                and logits.shape == (len(keys), 8, 128, 128)
                and np.isfinite(logits).all(),
                "Wrong batch",
            )
        hashes.append(src)
        probs[start : start + len(keys)] = sigmoid(logits)
    maps, count = combine(origins, valid, probs, hann())
    out = folder / (name + ".npz")
    with out.open("xb") as f:
        np.savez(f, origins=np.array(origins), valid=valid, count=count, **maps)
    write(
        folder / (name + ".json"),
        {
            "windows": len(rows),
            "origins": [list(o) for o in origins],
            "inputs": hashes,
            "valid": digest(valid),
            "count": digest(count),
            "probabilities": digest(probs),
            "maps": {m: digest(a) for m, a in maps.items()},
        },
    )
    print(name, len(rows), digest(probs), flush=True)


def read_maps(folder, name, origins):
    rec = read(folder / (name + ".json"))
    require(
        np.array_equal(origins, rec["origins"])
        and len(windows(origins)) == rec["windows"],
        "Wrong field geometry",
    )
    with np.load(folder / (name + ".npz"), allow_pickle=False) as f:
        require(np.array_equal(origins, f["origins"]), "Reordered fields")
        maps = {mode: f[mode] for mode in MODES}
        valid = f["valid"]
        require(
            digest(valid) == rec["valid"]
            and digest(f["count"]) == rec["count"]
            and {m: digest(a) for m, a in maps.items()} == rec["maps"],
            "Different input data",
        )
    return valid, maps, rec["windows"]


def rank_all(y, maps):
    from p2_rank import rank

    return {
        "n": len(y),
        "positives": int(y.sum()),
        **{mode: rank(y, x) for mode, x in maps.items()},
    }


def verify_previous(row, ref):
    require(
        row["n"] == ref["n"] and row["positives"] == ref["positives"],
        "Different prior support",
    )
    for new, old in [("single", "base"), ("pair", "paired")]:
        for k in ("ap", "auroc"):
            require(
                abs(row[new][k] - ref[old][k]) < 1e-5, "Prior CPU score not reproduced"
            )


def panel(name, origins, selected, maps, y, components, nwin):
    x = {m: a[selected] for m, a in maps.items()}
    truth = y[selected]
    rows = []
    ids = components[selected]
    for key in sorted(np.unique(ids)):
        use = ids == key
        rows.append(
            {
                "source": name,
                "id": int(key),
                **rank_all(truth[use], {m: a[use] for m, a in x.items()}),
            }
        )
    return truth, x, rows, nwin


def pool(pieces, ref):
    y = np.concatenate([q[0] for q in pieces])
    a = {k: np.concatenate([q[1][k] for q in pieces]) for k in MODES}
    row = rank_all(y, a)
    verify_previous(row, ref)
    return {
        "pooled": row,
        "regions": [r for q in pieces for r in q[2]],
        "windows": sum(q[3] for q in pieces),
    }


def evaluate(folder, p2_cache, nine_cache, eight_cache):
    import eight_eval
    import nine_eval
    from eight_metrics import _components
    from p2_eval import targets

    result = {}
    plan = read(P2 / "plan.json")
    y, m, _ = targets(p2_cache, plan)
    origins = [tuple(f["origin"]) for f in plan["fields"]]
    ids = np.broadcast_to(
        np.array([r["region"] for r in plan["fields"]])[:, None, None], m.shape
    )
    previous = read(P2 / "metrics.json")
    shared = m.copy()
    for name in SCANS:
        with np.load(folder / (name + ".npz"), allow_pickle=False) as f:
            shared &= f["valid"]
    # The earlier intersection was a subset of these positions because
    # it additionally required the point control. Equal sizes imply equality.
    require(
        int(shared.sum()) == previous["shared"],
        "The earlier shared support includes the point control. Use its recorded validity.",
    )
    for name in SCANS:
        valid, maps, n = read_maps(folder, name, origins)
        key = "PHerc0500P2-" + name
        result[key] = pool(
            [panel(name, origins, shared, maps, y, ids, n)],
            previous["common"][name]["pooled"],
        )
        if name == "coarse":
            result["primary-coarse"] = pool(
                [panel(name, origins, m & valid, maps, y, ids, n)],
                previous["primary"]["pooled"],
            )
        del maps
    prior = read(P2 / "prior.json")
    _, _, gates, y, m, o = nine_eval.arrays(nine_cache, False)
    nine = {SEGMENT: {"mask": m, "valid": gates, "labels": y, "origins": o}}
    for title, group in (
        ("PHerc0009B", nine),
        ("PHerc0841", eight_eval.arrays(eight_cache, False)),
    ):
        pieces = []
        for name, data in group.items():
            origins = list(map(tuple, data["origins"]))
            valid, maps, n = read_maps(folder, name, origins)
            require(np.array_equal(valid, data["valid"]["guard"]), "Different guard")
            support = data["mask"]
            selected = support & np.logical_and.reduce(list(data["valid"].values()))
            ids = np.zeros(support.shape, dtype=np.int32)
            ids[support] = _components(support, np.asarray(origins))[0] + 1
            pieces.append(panel(name, origins, selected, maps, data["labels"], ids, n))
            del maps
        result[title] = pool(pieces, prior[title]["pooled"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="action", required=True)
    p = cmd.add_parser("predict")
    p.add_argument("--p2-ct", type=Path, required=True)
    p.add_argument("--eight-ct", type=Path, required=True)
    p.add_argument(
        "--checkpoint", type=Path, default=os.getenv("INK_REFERENCE_CHECKPOINT")
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    p.add_argument("--batch-size", choices=(1, 2, 4), type=int, default=1)
    ev = cmd.add_parser("evaluate")
    for k in ("inputs", "p2-cache", "nine-cache", "eight-cache"):
        ev.add_argument("--" + k, type=Path, required=True)
    ev.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.action == "predict":
        import torch
        from ink_orient import Detector
        from ink_reference import WEIGHTS_SHA256

        engine = Detector(args.checkpoint, args.device, args.batch_size)
        identity = {
            "device": args.device,
            "batch": args.batch_size,
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "model": WEIGHTS_SHA256,
            "order": [0, 2, 1, 3, 0, 2, 1, 3],
            "reflect_from": 4,
        }
        meta = args.out / "runtime.json"
        if args.out.exists():
            require(
                meta.is_file() and read(meta) == identity,
                "Resume with the original device and batch configuration, or choose a new folder",
            )
        else:
            args.out.mkdir(parents=True)
            write(meta, identity)
        for name in cohort_names():
            record = args.out / (name + ".json")
            if record.is_file():
                read_maps(args.out, name, list(map(tuple, read(record)["origins"])))
                print("Verified existing maps", name)
                continue
            predict(name, args.p2_ct, args.eight_ct, args.out, engine, args.batch_size)
    else:
        result = evaluate(args.inputs, args.p2_cache, args.nine_cache, args.eight_cache)
        if args.out:
            write(args.out, result)
        else:
            previous = read(ROOT / "previous.json")
            require(result.keys() == previous.keys(), "Changed cohorts")
            for name, table in result.items():
                expected = previous[name]
                require(table["windows"] == expected["windows"], "Changed window count")
                for r, s in zip(
                    [table["pooled"], *table["regions"]],
                    [expected["pooled"], *expected["regions"]],
                    strict=True,
                ):
                    for k in ("n", "positives", "source", "id"):
                        require(
                            r.get(k) == s.get(k), "Changed region, labels or counts"
                        )
                    for mode in MODES:
                        for metric in ("ap", "auroc"):
                            a, b = r[mode][metric], s[mode][metric]
                            require(
                                a == b
                                or (
                                    a is not None
                                    and b is not None
                                    and abs(a - b) < 1e-5
                                ),
                                "Changed regional or pooled ranks",
                            )
        for name, table in result.items():
            print(name, " ".join(f"{m} {table['pooled'][m]['ap']:.5f}" for m in MODES))


if __name__ == "__main__":
    main()
