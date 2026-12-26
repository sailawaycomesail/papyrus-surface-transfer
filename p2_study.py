"""Run the PHerc0500P2 protocol on three acquisitions. No access to labels."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from eight_data import digest, pin, read, write
from nine_render import access
from p2_grid import grids, require
from p2_pilot import check as pilot_check
from p2_render import ORDER, ROOT, render, scan


def frozen():
    for key, sha in read(ROOT / "freeze.json").items():
        path = Path(__file__).resolve().parent / key
        require(pin(path) == sha, "Study input differs: " + key)
    pilot_check(read(ROOT / "pilot.json"))
    plan = read(ROOT / "plan.json")
    require(
        plan["order"] == list(ORDER) and len(plan["fields"]) == 248, "Different study"
    )
    return plan


def run(folder, grid_cache, workers, fetch):
    plan = frozen()
    g = grids(grid_cache, fetch)
    require({k: digest(a) for k, a in g.items()} == plan["grids"], "Grid drift")
    folder.mkdir(parents=True, exist_ok=False)
    target = folder / "fields"
    target.mkdir()
    record = []
    counts = {k: {} for k in ("mid", "coarse")}
    with access(fetch), ThreadPoolExecutor(max_workers=workers) as pool:
        vols = {k: scan(k) for k in counts}
        for i, row in enumerate(plan["fields"]):
            stacks, gates, entry = render(g, row["origin"], vols, pool, row)
            for k, seen in counts.items():
                for key, h in entry.pop(k).items():
                    require(seen.setdefault(key, h) == h, "Inconsistent native chunk")
            with (target / f"{i:03d}.npz").open("xb") as f:
                np.savez(f, ct=stacks, valid=gates)
            entry.update(usable=[int(x.sum()) for x in gates])
            write(target / f"{i:03d}.json", entry)
            record.append(entry)
            print(
                i + 1,
                row["origin"],
                entry["usable"],
                *[len(a) for a in counts.values()],
                flush=True,
            )
    require(
        {k: len(v) for k, v in counts.items()} == plan["keys"],
        "Wrong number of source cubes",
    )
    result = {
        "order": list(ORDER),
        "fields": record,
        "native": counts,
        "plan": pin(ROOT / "plan.json"),
    }
    write(folder / "study.json", result)
    if (ROOT / "study.json").exists():
        require(result == read(ROOT / "study.json"), "Replayed CT differs")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--grid-cache", required=True, type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    a = p.parse_args()
    run(a.out, a.grid_cache, a.workers, a.fetch)
