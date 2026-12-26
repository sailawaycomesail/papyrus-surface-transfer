# SPDX-License-Identifier: MIT
"""Post hoc nearest-center checks for a targeted supervision-presence subset."""

from __future__ import annotations

from itertools import product

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from clearance_geometry import bounds, contains, coordinates, lookup
from clearance_sources import CASES, PITCH, SURFACES, presence, require, sources


def selected(fields):
    """Every possible tile containing one of the unexpanded <=250 µm endpoints."""
    chosen = set()
    for q, row in sources().items():
        ledger = row["training"]
        proxies = [
            a["tile"]["dist"][q] for a in fields if a["tile"]["dist"][q]["um"] <= 250
        ]
        for r, c, _ in ledger["potential"]:
            box = bounds((r, c), 0, ledger["shape"])
            if any(contains(p["other_rc"], box) for p in proxies):
                chosen.add((q, r, c))
    pinned = {
        (q, r, c) for q in SURFACES for r, c, _ in sources()[q]["training"]["presence"]
    }
    require(chosen == pinned and len(chosen) == 29, "Historical selection changed")
    return chosen


def phases(table, rc):
    """Independent SciPy interpolation at nine integer level-2 origin phases."""
    loc = (np.asarray(rc) + np.asarray(list(product((0, -1, 1), repeat=2))) + 0.5) / 5
    start = loc.min(axis=0).astype(int)
    size = loc.max(axis=0).astype(int) + 2 - start
    pts = np.indices(size).transpose(1, 2, 0) + start
    patch = lookup(table, pts).astype("d")
    require((patch > 0).all(), "Incomplete witness geometry")
    return np.column_stack(
        [
            map_coordinates(plane, (loc - start).T, order=1, prefilter=False)
            for plane in np.moveaxis(patch, 2, 0)
        ]
    )


def examples(controls, roi, fields, published):
    """Recalculate pair geometry and phase ranges, without implying historical presence."""
    chosen = selected(fields)
    total = 0
    for case in CASES:
        origins, mask, _ = roi[case]
        result = published["candidates"][case]
        require(result["n"] == int(mask.sum()), "Unexpected witness population")
        for source, w in result["witnesses"].items():
            r, c = w["candidate"]
            hit = np.flatnonzero((origins == [r // 128 * 128, c // 128 * 128]).all(1))
            require(
                len(hit) == 1 and mask[hit[0], r % 128, c % 128],
                "Outside September mask",
            )
            y, x = w["old"]
            require(
                source != case and (source, y // 128 * 128, x // 128 * 128) in chosen,
                "Outside presence subset",
            )
            a = phases(controls[case], w["candidate"])
            b = phases(controls[source], w["old"])
            d = np.linalg.norm(a[:, None] - b[None, :], axis=2) * PITCH
            require(
                np.allclose(
                    [a[0], b[0]],
                    [w["candidate_xyz"], w["other_xyz"]],
                    atol=1e-7,
                    rtol=0,
                )
                and np.allclose(
                    [d[0, 0], d.min(), d.max()],
                    [w["nearest"], w["phase_low"], w["phase_high"]],
                    rtol=0,
                    atol=1e-7,
                ),
                "Wrong witness geometry",
            )
            total += 1
    require(total == 4, "Incomplete geometric witness list")
    return chosen


def replay(cache, fetch, controls, roi, chosen, published):
    """Re-score every pair within 250 µm using 29 supervision blocks, no classes."""
    refs = {}
    for q, record in published["references"].items():
        parts = []
        for source, r, c in sorted(chosen):
            if q == source:
                m = presence(cache, q, r, c, fetch=fetch)
                parts.append(np.argwhere(m) + (r, c))
        rc = np.vstack(parts)
        require(record == {"n": len(rc), "missing": 0}, "Different historical presence")
        refs[q] = rc, cKDTree(coordinates(controls[q], rc) * PITCH)
    require({q for q, _, _ in chosen} == set(refs), "Missing reference")
    for q, (origins, mask, _) in roi.items():
        ids, r, c = np.nonzero(mask)
        rc = origins[ids] + np.column_stack((r, c))
        found = published["candidates"][q]
        require(
            found["missing"] == 0 and found["n"] == len(rc),
            "Different candidate geometry",
        )
        xyz = coordinates(controls[q], rc) * PITCH
        observed = set()
        for name, (old, tree) in refs.items():
            if name == q:
                continue
            d, j = tree.query(xyz, distance_upper_bound=250.001)
            k = int(d.argmin())
            if d[k] > 250:
                continue
            observed.add(name)
            result = found["witnesses"][name]
            require(
                abs(d[k] - result["nearest"]) < 1e-7
                and np.array_equal(rc[k], result["candidate"])
                and np.array_equal(old[j[k]], result["old"]),
                "Different nearest presence",
            )
            for val in (25, 50, 100, 250):
                hits = d <= val
                require(
                    result["thresholds"][str(val)]
                    == {"n": int(hits.sum()), "fields": len(np.unique(ids[hits]))},
                    "Different witness counts",
                )
        require(observed == set(found["witnesses"]), "Different witness pairs")
    print(
        "Confirmed all reported thresholds using 29 historical presence blocks.",
        flush=True,
    )
