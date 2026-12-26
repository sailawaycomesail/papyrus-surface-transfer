"""Check frozen PHerc1667 predictions before evaluating the released marks."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter
from eight_data import digest, pin, read, require, write
from nine_labels import strided
from nine_overlap import windows
from sweep_views import MODES
from w029_check import replay
from w029_ct import get, plan
from w029_metrics import evaluate
from w029_support import PREFIX, ROOT, masks, _read

MARKS = "inklabels.zarr/2/c/0/0"


def load(folder):
    """Require a match to the published CPU receipts before loading mark values."""
    receipt = read(ROOT / "scores.json")
    meta = read(ROOT / "ct.json")
    origins = plan()
    require(
        receipt == read(folder / "scores.json")
        and receipt["source"] == pin(ROOT / "ct.json")
        and receipt["protocol"] == pin(ROOT / "protocol.json"),
        "Wrong study or prediction ledger",
    )
    with np.load(folder / "windows.npz", allow_pickle=False) as f:
        v, p = f["valid"], f["probabilities"]
        require(
            f["origins"].tolist() == meta["origins"] == [list(o) for o in origins]
            and np.array_equal(f["keys"], list(windows(origins))),
            "Mismatched fields or windows",
        )
        require(
            digest(v) == meta["valid"]
            and digest(p) == receipt["probabilities"]
            and digest(f["taper"]) == receipt["taper"],
            "Wrong per-view data",
        )
        for k, a, row in zip(f["keys"].tolist(), p, receipt["windows"], strict=True):
            require(
                k == row["origin"] and digest(a) == row["probabilities"],
                "Changed window",
            )
    with np.load(folder / "maps.npz", allow_pickle=False) as f:
        maps = {name: f[name] for name in MODES}
        count = f["count"]
    require(
        receipt["count"] == digest(count)
        and receipt["maps"] == {k: digest(a) for k, a in maps.items()},
        "Changed maps or coverage",
    )
    replay(folder)
    return origins, v, maps, count


def tiles(x, origins):
    return np.stack([x[r : r + 128, c : c + 128] for r, c in origins])


def targets(cache, origins, valid, fetch=False):
    """Decode only after the prediction lock. Use released coordinates directly."""
    require(
        list(map(tuple, origins)) == plan()
        and digest(valid) == read(ROOT / "ct.json")["valid"],
        "Unknown grid",
    )
    v, s = masks(cache, fetch)
    mask = tiles(v & s, origins)
    require(int(mask.sum()) == 380810, "Unexpected joint support")
    # Radius 127 bounds every 128-square context containing the target pixel.
    near = maximum_filter(s & ~v, size=255, mode="constant", cval=0)
    keep = mask & valid
    safe = keep & ~tiles(near, origins)
    known = ROOT / "marks.json"
    expected = read(known)["sha256"] if known.is_file() else None
    header = _read(cache, "inklabels.zarr/2/zarr.json", fetch)
    data, stamp = get(cache, PREFIX + MARKS, expected, None, fetch)
    a = tiles(strided(header, data), origins)
    counts = np.bincount(a[mask], minlength=256)
    receipt = {
        "key": PREFIX + MARKS,
        "sha256": stamp,
        "support_histogram": {str(i): int(n) for i, n in enumerate(counts) if n},
        "kept": int(keep.sum()),
        "safe": int(safe.sum()),
        "mask": digest(keep),
        "marks_on_support": sha256(a[mask].tobytes()).hexdigest(),
        "excluded_marks": int((a[mask & ~valid] > 0).sum()),
    }
    require(not known.is_file() or receipt == read(known), "Changed annotation receipt")
    return a > 0, keep, safe, receipt


def run(folder, cache, fetch=False):
    origins, valid, maps, count = load(folder)
    y, keep, safe, receipt = targets(cache, origins, valid, fetch)
    stats = evaluate(origins, y, keep, safe, maps, count)
    return stats, receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Fetch missing support and annotation objects",
    )
    p.add_argument(
        "--out",
        type=Path,
        help="Write to a new directory instead of checking the published tables",
    )
    a = p.parse_args()
    stats, receipt = run(a.predictions, a.labels, a.fetch)
    if a.out:
        a.out.mkdir(parents=True, exist_ok=False)
        write(a.out / "marks.json", receipt)
        write(a.out / "metrics.json", stats)
    else:
        require(
            receipt == read(ROOT / "marks.json")
            and stats == read(ROOT / "metrics.json"),
            "Different statistics",
        )
    print(json.dumps(stats["pooled"], indent=2))
