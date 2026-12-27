"""Reverse only the depth axis on the frozen PHerc0500P2 coarse study. Offline."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from eight_data import digest, pin, read, require
from p2_cpu import ROOT as P2
from p2_cpu import assemble, blend, field, predict, windows

HERE = Path(__file__).resolve().parent / "results" / "depthink"
INDEX = "3a61fbba98587c224ebe385985e893062a3fa2a81eb6dcf8a62fd4dca491b124"
REFERENCE = "b01e4ab79640eb41af7b5b0e4df32ea1a2de83539fc32f8fa1813bacc0372aa5"
CLASSES = "24689619999f170b1fa460f82fcbc1cf75252ad7dc72220acc6435f77e276e86"
METHODS = ("base", "turn", "paired")


def inputs():
    require(pin(HERE / "windows.json") == INDEX, "Changed reversal receipt")
    idx = read(HERE / "windows.json")
    require(pin(P2 / "scores.json") == idx["scores_sha256"], "Changed forward receipt")
    original = read(P2 / "scores.json")
    require(pin(P2 / "study.json") == original["study"], "Changed study")
    study = read(P2 / "study.json")
    require(
        study["order"] == original["order"] == ["fine", "mid", "coarse", "point"],
        "Unexpected view order",
    )
    origins = [tuple(r["origin"]) for r in study["fields"]]
    roster = windows(origins)
    require(
        len(origins) == 248
        and len(roster) == 842
        and list(roster)
        == [tuple(r["origin"]) for r in idx["windows"]]
        == [tuple(r["origin"]) for r in original["windows"]],
        "Wrong window roster",
    )
    return idx, original, study, roster


def reverse(a):
    """Select coarse, reverse depth, preserve row and column indices."""
    require(
        a.dtype == np.uint8 and a.shape == (4, 21, 128, 128),
        "Expected the four P2 stacks",
    )
    return np.ascontiguousarray(a[2:3, ::-1])


def checked(path, shape, expected, make=None):
    """Read or atomically add one digest-checked float32 array. Never replace a file."""

    def verify(a):
        require(
            isinstance(a, np.ndarray)
            and a.shape == shape
            and a.dtype == np.float32
            and digest(a) == expected,
            "Different result for " + path.name,
        )
        return a

    if path.exists() or make is None:
        return verify(np.load(path, allow_pickle=False))
    a = verify(make())
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = Path(tmp.name)
        try:
            np.save(tmp, a, allow_pickle=False)
            tmp.close()
            os.link(name, path)
        finally:
            name.unlink(missing_ok=True)
    return a


def infer(folder, out, checkpoint, limit):
    from continuous_cpu import hann

    idx, s, study, roster = inputs()
    require(pin(checkpoint) == s["checkpoint"], "Wrong detector checkpoint")
    require(pin(folder / "study.json") == s["study"], "Different CT study")
    require(0 < limit <= len(roster), "Limit must be from 1 to 842")
    stacks = [field(folder, i, r)[0] for i, r in enumerate(study["fields"])]
    out.mkdir(parents=True, exist_ok=True)
    checked(out / "taper.npy", (128, 128), s["taper"], hann)
    for j, (rc, parts) in enumerate(roster.items()):
        if j == limit:
            break
        data = assemble(stacks, parts)
        require(digest(data) == s["windows"][j]["ct"], "Different forward window")
        block = reverse(data)
        row = idx["windows"][j]
        require(digest(block) == row["ct"], "Different reversed window")
        checked(
            out / f"{rc[0]}-{rc[1]}.npy",
            (2, 128, 128),
            row["probabilities"],
            lambda b=block: predict(b, checkpoint)[0],
        )
        if (j + 1) % 64 == 0 or j + 1 == limit:
            print(f"{j + 1} of {len(roster)} reverse windows verified", flush=True)


def table(y, known, valid, maps, ref):
    from p2_rank import TOLERANCE, rank

    require(
        y.shape == known.shape == valid.shape
        and y.dtype == known.dtype == valid.dtype == bool,
        "Expected aligned Boolean masks",
    )
    mask = known & valid
    labels = y[mask]
    n, pos = len(labels), int(labels.sum())
    require((n, pos) == (ref["n"], ref["positives"]), "Baseline support changed")
    result = {
        "eligible": int(known.sum()),
        "eligible_positives": int(y[known].sum()),
        "n": n,
        "positives": pos,
        "negatives": n - pos,
        "excluded": int(known.sum()) - n,
        "excluded_positives": int(y[known].sum()) - pos,
    }
    for k in METHODS:
        a, b = (rank(labels, maps[name][k][mask]) for name in ("forward", "reverse"))
        row = {"forward": a, "reverse": b}
        for metric, v in a.items():
            expected = ref[k][metric]
            require(
                (expected is None and v is None)
                or (
                    v is not None
                    and expected is not None
                    and abs(v - expected) <= TOLERANCE
                ),
                "Forward metric disagrees with P2",
            )
            row[metric + "_change"] = None if v is None else b[metric] - v
        result[k] = row
    return result


def evaluate(folder, scores, cache):
    from p2_eval import audit_scores, targets
    from p2_rank import layout, within

    idx, s, study, roster = inputs()
    require(pin(P2 / "metrics.json") == REFERENCE, "Changed P2 baseline")
    require(pin(P2 / "classes.json") == CLASSES, "Changed P2 classes")
    reference = read(P2 / "metrics.json")["primary"]
    plan, fwd, valid, count = audit_scores(scores)
    origins = [tuple(r["origin"]) for r in study["fields"]]
    taper = checked(folder / "taper.npy", (128, 128), s["taper"])
    values = {
        rc: checked(
            folder / f"{rc[0]}-{rc[1]}.npy", (2, 128, 128), row["probabilities"]
        )[None]
        for rc, row in zip(roster, idx["windows"], strict=True)
    }
    rev, contexts = blend(origins, valid[:, 2:3], values, taper)
    require(np.array_equal(contexts, count), "Context coverage changed")
    maps = {
        "forward": {k: fwd[k][:, 2] for k in METHODS},
        "reverse": {k: rev[k][:, 0] for k in METHODS},
    }
    y, known, stamp = targets(cache, plan, fetch=False)
    layout(plan, known, count)
    region = np.array([row["region"] for row in plan["fields"]])
    gate = valid[:, 2]
    keep = known & gate

    def part(sel, ref):
        views = {d: {k: v[sel] for k, v in rows.items()} for d, rows in maps.items()}
        return table(y[sel], known[sel], gate[sel], views, ref)

    fields = []
    for i, (origin, ref) in enumerate(zip(origins, reference["fields"], strict=True)):
        require(
            list(origin) == ref["origin"] and region[i] == ref["region"],
            "Different field identity",
        )
        fields.append(dict(origin=list(origin), region=int(region[i]), **part(i, ref)))
    return {
        "credit": idx["credit"],
        "scope": "PHerc0500P2 20250825181859--1, 9.362 um. Retrospective sensitivity to depth reversal on previously examined marks. Training exposure and original marking scan unknown. No training gain or direction selection established.",
        "primary": "Pooled base AP. All changes are reverse minus forward. Null AP and AUROC denote fewer than two classes.",
        "index_sha256": INDEX,
        "baseline_sha256": REFERENCE,
        "checkpoint": s["checkpoint"],
        "class_sha256": stamp["sha256"],
        "maps": {
            d: {k: digest(v) for k, v in rows.items()} for d, rows in maps.items()
        },
        "support": digest(keep),
        "positive_mask": digest(y & keep),
        "contexts_1_to_4": np.bincount(count[keep], minlength=5)[1:].tolist(),
        "windows": len(roster),
        "pooled": part(slice(None), reference["pooled"]),
        "regions": [
            dict(region=i, **part(region == i, reference["regions"][i - 1]))
            for i in range(1, 5)
        ],
        "omitting": [
            dict(omitted_region=i, **part(region != i, reference["omitting"][i - 1]))
            for i in range(1, 5)
        ],
        "within": {
            k: within(
                [{m: r[k][m + "_change"] for m in ("ap", "auroc")} for r in fields]
            )
            for k in METHODS
        },
        "fields": fields,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("predict", help="Replay or resume in the P2 CPU environment")
    p.add_argument("study", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--checkpoint", type=Path, default=os.getenv("INK_REFERENCE_CHECKPOINT")
    )
    p.add_argument(
        "--limit", type=int, default=842, help="Check only a prefix of the 842 windows"
    )
    p = sub.add_parser(
        "evaluate",
        help="Use complete predictions and local P2 caches in the core environment",
    )
    p.add_argument("predictions", type=Path)
    p.add_argument("scores", type=Path)
    p.add_argument("label_cache", type=Path)
    a = parser.parse_args()
    if a.action == "predict":
        if not a.checkpoint:
            parser.error("Set INK_REFERENCE_CHECKPOINT or use --checkpoint")
        infer(a.study, a.output, a.checkpoint, a.limit)
    else:
        print(
            json.dumps(
                evaluate(a.predictions, a.scores, a.label_cache),
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
        )
