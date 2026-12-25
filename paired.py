"""Build and evaluate a small paired, segment-separated PHerc0139 benchmark."""

import argparse
import json
from hashlib import sha256

import numpy as np
from ink import MANIFEST, METHODS, OUT, digest
from ink_eval import GROUPS, SITES, load_training_arrays, ranking, score

PAIRED = OUT.parent / "paired"
GROUP_IDS = sorted(MANIFEST["segments"])
FIELDS = (*METHODS, "ink", "supervision")


def build():
    """Read the original audited tile cache and materialize one NPZ per segment."""
    data = load_training_arrays()
    PAIRED.mkdir(exist_ok=True)
    index = {}
    for ident in GROUP_IDS:
        take = GROUPS == ident
        path = PAIRED / (ident + ".npz")
        desc = {k: MANIFEST[k] for k in ("sample", "label_set", "volume", "target")}
        desc.update(
            license="CC BY-NC 4.0",
            attribution=(OUT.parents[1] / "DATA.md").read_text(),
            source=MANIFEST["segments"][ident],
            depths=list(range(4, 25)),
            repository="https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.0.0",
        )
        np.savez_compressed(
            path,
            segment=ident,
            meta_json=json.dumps(desc),
            index=np.flatnonzero(take),
            tile_rc=np.array([s["tile"] for s in SITES])[take],
            **{k: data[k][take] for k in FIELDS},
        )
        index[path.name] = sha256(path.read_bytes()).hexdigest()
    (PAIRED / "sha256.json").write_text(json.dumps(index, indent=2) + "\n")


def read():
    """Verify file hashes and every array against the independent CT rendering audit."""
    pinned = json.loads((PAIRED / "sha256.json").read_text())
    audit = json.loads((OUT / "audit.json").read_text())
    hashes = {
        (a["segment"], *t["tile"]): t["array_sha256"] for a in audit for t in a["tiles"]
    }
    rows = [None] * len(SITES)
    for ident in GROUP_IDS:
        path = PAIRED / (ident + ".npz")
        if sha256(path.read_bytes()).hexdigest() != pinned[path.name]:
            raise ValueError(f"File changed: {path.name}")
        with np.load(path, allow_pickle=False) as z:
            if str(z["segment"]) != ident or not np.array_equal(
                z["index"], np.flatnonzero(GROUPS == ident)
            ):
                raise ValueError("Wrong segment or fold order")
            data = {k: z[k] for k in FIELDS}
            for j, (i, ij) in enumerate(zip(z["index"], z["tile_rc"], strict=True)):
                rec = {k: v[j] for k, v in data.items()}
                if (
                    SITES[i]["tile"] != list(ij)
                    or {k: digest(a) for k, a in rec.items()} != hashes[ident, *ij]
                ):
                    raise ValueError("Different crop contents or location")
                rows[i] = rec
    return {k: np.stack([r[k] for r in rows]) for k in FIELDS}


def fixed_model(data):
    """Apply the *same* native fold weights to each rendition of its held-out segment."""
    mask = data["supervision"]
    y = data["ink"]
    with np.load(OUT / "heldout.npz", allow_pickle=False) as z:
        original = z["native"]
        if not np.array_equal(z["labels"], np.where(mask, y, 255)):
            raise ValueError("Inconsistent labels")
    results = {}
    for k in METHODS:
        pred = np.stack(
            [score(x, "native", s) for x, s in zip(data[k], GROUPS, strict=True)]
        )
        if k == "native":
            np.testing.assert_allclose(pred[mask], original[mask], atol=1e-5, rtol=0)
        by_tile = []
        for i, site in enumerate(SITES):
            p, q = pred[i][mask[i]], original[i][mask[i]]
            by_tile.append(
                dict(
                    segment=site["segment"],
                    tile=site["tile"],
                    n=len(p),
                    correlation=float(np.corrcoef(p, q)[0, 1]),
                    mae=float(np.mean(np.abs(p - q))),
                )
            )
        by_segment = {}
        for ident in GROUP_IDS:
            m = mask & (GROUPS == ident)[:, None, None]
            by_segment[ident] = ranking(y[m], pred[m])
        totals = dict(
            **ranking(y[mask], pred[mask]),
            median_tile_correlation=float(
                np.median([t["correlation"] for t in by_tile])
            ),
            mean_absolute_score_change=float(
                np.mean(np.abs(pred[mask] - original[mask]))
            ),
        )
        results[k] = dict(overall=totals, segments=by_segment, tiles=by_tile)
        print(k, totals, flush=True)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--build",
        action="store_true",
        help="Package the original ink.py tile cache first",
    )
    ap.add_argument("--save", action="store_true", help="Save new score summaries")
    args = ap.parse_args()
    if args.build:
        build()
    results = fixed_model(read())
    out = PAIRED / "fixed.json"
    if args.save:
        out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    else:
        ref = json.loads(out.read_text())
        for k, result in results.items():
            for metric, v in result["overall"].items():
                np.testing.assert_allclose(
                    v, ref[k]["overall"][metric], rtol=0, atol=1e-5
                )
