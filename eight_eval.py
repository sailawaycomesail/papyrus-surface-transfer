"""Evaluate pinned maps on the intersection of supervision and validation only."""

import argparse
from pathlib import Path

from eight_classes import classes
from eight_data import ROOT, check, digest, read, require, scores, write
from eight_metrics import METHODS, evaluate
from eight_plan import support
from nine_plan import tiles


def arrays(directory, fetch=False):
    check("freeze.json")
    check("predictions.json")
    plan = read(ROOT / "plan.json")
    require(list(METHODS) == plan["order"], "Method order changed")
    cases = {}
    for seg, part in plan["segments"].items():
        origins, valid, maps, _ = scores(ROOT, seg)
        ordered, m = support(directory, seg, fetch)
        require(
            list(map(tuple, ordered)) == origins
            and [digest(a) for a in m] == [x["mask"] for x in part["fields"]],
            "Evaluation support changed",
        )
        labels = tiles(classes(directory, seg, fetch), origins)
        args = {"origins": origins, "mask": m, "labels": labels}
        for k, a in {"valid": valid, **maps}.items():
            args[k] = {key: a[:, j] for j, key in enumerate(METHODS)}
        cases[seg] = args
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = evaluate(arrays(args.cache, args.fetch))
    if args.out:
        write(args.out, result)
    else:
        require(result == read(ROOT / "metrics.json"), "Different rankings")
    for key in ("pooled", "macro"):
        print(key, result["primary"][key]["overlap_minus_fixed"]["guard"])
