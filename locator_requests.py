# SPDX-License-Identifier: MIT
"""Regenerate the frozen request roster, independently of placement results."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from inspect_surface import BUNDLES, REQUIRED, get_grid


def draw(sample, segment, group, mask, count):
    pool = np.flatnonzero(mask).tolist()
    for i in range(min(count, len(pool))):
        key = f"field-locator-v1|{sample}|{segment}|{group}|{i}"
        pos = int.from_bytes(sha256(key.encode()).digest(), "big") % len(pool)
        yield list(divmod(pool.pop(pos), mask.shape[1]))


def reserve(mask, center, k):
    r, c = center
    mask[r - k : r + k + 1, c - k : c + k + 1] = False


def generate():
    root = BUNDLES.parent
    inventory = json.loads((root / "inspection/index.json").read_bytes())
    published = json.loads((root / "projects/checks.json").read_bytes())
    rows = []
    for record in inventory["rows"]:
        s, seg = record["sample"], record["segment"]
        cells = 10 if record["largest_even_cells"] >= 10 else 6
        info, _, flags, codes = get_grid(s, seg, cells=cells)
        # Reserve the 94 known editable windows (the extra context is not edited).
        center = info["patch"]["center"]["rc"]
        k = cells // 2 - 1
        available = np.ones_like(flags, dtype=bool)
        reserve(available, center, k)
        old = published[s]["field"]
        if old["segment"] == seg:
            reserve(available, old["center_rc"], 4)
        if record["center_rc"] is not None:
            reserve(available, record["center_rc"], 0)
        reserve(available, [(n - 1) // 2 for n in flags.shape], 0)
        # The exact old nearest 8-cell comparison center is also development.
        from inspect_surface import summed, windows

        starts = np.argwhere(windows(summed(codes), 8))
        if len(starts):
            delta = starts + 4 - (np.array(flags.shape) - 1) // 2
            reserve(available, starts[np.argmin((delta**2).sum(axis=1))] + 4, 0)
        queries = []
        counts = []
        for group, mask, n in [
            ("supported", flags == REQUIRED, 32),
            ("excluded", (flags != 0) & (flags != REQUIRED), 8),
            ("hole", flags == 0, 8),
        ]:
            chosen = list(draw(s, seg, group, available & mask, n))
            queries.extend(chosen)
            counts.append(len(chosen))
        rows.append(
            {
                "sample": s,
                "segment": seg,
                "starter": [k, *center],
                "counts": counts,
                "queries": queries,
            }
        )
    return {"groups": ["supported", "excluded", "hole"], "rows": rows}


def save(path, record):
    with path.open("x", encoding="utf-8") as f:
        print(json.dumps(record, separators=(",", ":"), allow_nan=False), file=f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    save(p.parse_args().output, generate())
