"""Verify each predicted location from full pinned Villa geometry fields."""

import argparse
import json
from pathlib import Path

import numpy as np

from crosscanvas_villa import pairs, read_map
from paired_coords import check, footprints, predict, prediction_digest, target_pixels

DATA = Path(__file__).resolve().parent / "results" / "paired"


class Field:
    def __init__(self, maps, item):
        data = read_map(maps / (item["segment"] + ".npz"), item)
        self.valid = data["valid"]
        self.distance = data["distance"]
        self.coord = np.stack([data["rows"], data["cols"]], axis=-1).astype(np.float64)
        self.scale = data["target_stored"] / data["target_full"]
        dst = np.argwhere(self.valid) * (data["target_full"] / data["target_stored"])
        src = self.coord[self.valid] * (data["source_full"] / data["source_stored"])
        fit = np.linalg.lstsq(np.c_[dst, np.ones(len(dst))], src, rcond=None)[0]
        self.model = {
            key: data[key].tolist()
            for key in ("source_full", "target_full", "source_stored", "target_stored")
        }
        self.model["shift"] = np.median(src - dst, axis=0).tolist()
        self.model["affine"] = fit.tolist()

    def patch(self, tile):
        lattice = (target_pixels(tile) + 0.5) * 4 * self.scale
        r, c = np.floor(lattice[0, 0]).astype(int)
        end = np.floor(lattice[-1, -1]).astype(int) + 2
        if np.any(end > self.valid.shape):
            return None
        sl = np.s_[r : end[0], c : end[1]]
        if not self.valid[sl].all():
            return None
        return {
            "tile": list(map(int, tile)),
            "corner": [int(r), int(c)],
            "source_rc": self.coord[sl].tolist(),
            "max_control_distance_voxels": float(self.distance[sl].max()),
        }


def verify(record, field):
    m = field.model
    for k, v in record["model"].items():
        np.testing.assert_allclose(m[k], v, rtol=1e-12, atol=1e-9)
    for window in record["windows"]:
        patch = field.patch(window["tile"])
        check(
            patch is not None and all(window[k] == v for k, v in patch.items()),
            "Changed correspondence patch",
        )
        grids = predict(record["model"], patch)
        check(footprints(grids) == window["chunks"], "Different chunk set")
        check(prediction_digest(grids) == window["prediction"], "Prediction changed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maps", type=Path, required=True)
    p.add_argument("--segment")
    args = p.parse_args()
    items = pairs()
    plan = json.loads((DATA / "plan.json").read_bytes())
    count = 0
    for record in plan["segments"]:
        sid = record["segment"]
        if args.segment and sid != args.segment:
            continue
        verify(record, Field(args.maps, items[sid]))
        print(sid, len(record["windows"]), "location grids verified")
        count += len(record["windows"])
    check(count > 0, "No planned windows for this selection")


if __name__ == "__main__":
    main()
