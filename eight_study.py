"""Rebuild the 323 pairs of PHerc0841 CT fields without using any ink labels."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from eight_data import ROOT, check, digest, inputs, read, require, save, write
from eight_grid import SEGMENTS, grids
from eight_render import ORDER, access, layer, render, scan
from nine_render import chunks
from nine_study import warm


def run(folder, fetch=False, workers=3, segments=SEGMENTS):
    check("freeze.json")
    plan = read(ROOT / "plan.json")
    surfaces = grids(fetch)
    require(tuple(plan["order"]) == ORDER, "Wrong method order")
    folder.mkdir(parents=True, exist_ok=True)
    with access(fetch), ThreadPoolExecutor(workers) as pool:
        vol = scan()
        pending = {}
        refs = {}
        for seg in segments:
            for i, row in enumerate(plan["segments"][seg]["fields"]):
                refs[seg, i] = pool.submit(layer, seg, row["origin"])
                for k in chunks(row["box"]):
                    if k not in pending:
                        pending[k] = pool.submit(warm, vol, k)
        for seg in segments:
            out = folder / "fields" / seg
            out.mkdir(parents=True, exist_ok=False)
            data = {
                "order": list(ORDER),
                "segment": seg,
                "fields": [],
                "donor": {},
                "layers": {},
            }
            gates = []
            for i, row in enumerate(plan["segments"][seg]["fields"]):
                ref, pins = refs.pop((seg, i)).result()
                for k in chunks(row["box"]):
                    pending[k].result()
                a, v, h = render(surfaces[seg], row, vol, ref)
                require(
                    all(data["donor"].get(k, d) == d for k, d in h.items()),
                    "Inconsistent chunk",
                )
                data["donor"].update(h)
                data["layers"].update(pins)
                gates.append(v)
                data["fields"].append({"origin": row["origin"], "ct": digest(a)})
                with (out / f"{i:03d}.npy").open("xb") as f:
                    np.save(f, a, allow_pickle=False)
                if i % 10 == 0:
                    print(
                        seg,
                        i + 1,
                        "fields,",
                        len(data["donor"]),
                        "donor chunks",
                        flush=True,
                    )
            valid = np.stack(gates)
            data["valid"] = digest(valid)
            save(folder / (seg + "-valid.npz"), valid=valid)
            write(folder / (seg + "-study.json"), data)
            inputs(folder, seg)
            print(seg, "validated", flush=True)
        if set(segments) == set(SEGMENTS):
            require(len(pending) == plan["chunks"], "Unique donor count differs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--segment", choices=SEGMENTS)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    a = p.parse_args()
    run(a.output, a.fetch, a.workers, [a.segment] if a.segment else SEGMENTS)
