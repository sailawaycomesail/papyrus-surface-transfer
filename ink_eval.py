"""Train one simple ink ranker per reconstruction method and held-out segment."""

from __future__ import annotations

import argparse
import json

import numpy as np
from ink import CACHE, MANIFEST, METHODS, OUT, SIZE, digest, filename, separate
from mesh import read_registration
from scipy.ndimage import gaussian_filter

RIDGE = 0.05
STRIDE = 4
SITES = MANIFEST["tiles"]
GROUPS = np.array([s["segment"] for s in SITES])
FEATS = ("raw", "mean_2", "mean_6", "mean_12", "sd_2", "sd_6", "sd_12", "depth_edge_6")


def features(stack):
    """Per-plane intensity, in-plane local moments and normal-direction contrast."""
    x = np.asarray(stack, dtype=np.float32)

    def blur(v, s):
        return gaussian_filter(v, s, axes=(1, 2), mode="reflect")

    sq = x * x
    scales = [2, 6, 12]
    mean = [blur(x, s) for s in scales]
    std = [np.sqrt(np.maximum(0, blur(sq, s) - mu * mu)) for s, mu in zip(scales, mean)]
    edge = blur(np.abs(np.gradient(x, axis=0)), 6)
    return np.concatenate([x, *mean, *std, edge], axis=0)


def fit_ridge(x, y):
    """Least-squares ranking with a training-only intercept and feature scaling."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-8] = 1.0
    design = (x - center) / scale
    matrix = design.T @ design + len(y) * RIDGE * np.eye(x.shape[1])
    weights = np.linalg.solve(matrix, design.T @ (y - y.mean())) / scale
    return weights, float(y.mean() - center @ weights)


def predict(x, model):
    w, b = model
    return np.asarray(w @ x.reshape(x.shape[0], -1) + b, dtype=np.float32).reshape(
        x.shape[1:]
    )


def score(stack, method, held_out):
    """Use the stored fold that saw no training labels from this segment."""
    archive = json.loads((OUT / "models.json").read_text())
    if tuple(archive["feature_order"]) != FEATS or stack.shape != (21, SIZE, SIZE):
        raise ValueError("Expected a compatible fold and 21 by 128 by 128 stack")
    item = archive["models"][method][held_out]
    return predict(features(stack), (np.asarray(item["weights"]), item["bias"]))


def ranking(y, s):
    """Noninterpolated average precision and ROC AUC, grouping equal scores."""
    y = np.asarray(y, bool).ravel()
    s = np.asarray(s, dtype=np.float64).ravel()
    if len(y) != len(s) or not np.isfinite(s).all():
        raise ValueError("Expected finite paired labels and scores")
    p = int(y.sum())
    n = len(y) - p
    if not p or not n:
        return {"ap": None, "auc": None}
    idx = np.argsort(-s, kind="stable")
    end = np.r_[np.flatnonzero(np.diff(s[idx]) != 0), len(y) - 1]
    tp = np.cumsum(y[idx])[end].astype(float)
    fp = end + 1 - tp
    ap = np.sum(np.diff(tp, prepend=0) * tp / (tp + fp)) / p
    auc = np.trapezoid(np.r_[0.0, tp] / p, np.r_[0.0, fp] / n)
    return {"ap": float(ap), "auc": float(auc)}


def fold_masks(groups, supervision, test_id):
    test = groups == test_id
    train = supervision.copy()
    train[test] = False
    stride = np.zeros_like(train)
    stride[:, 2::STRIDE, 2::STRIDE] = True
    return train & stride, test


def check_sites(sites):
    for i, e in enumerate(sites):
        if any(not separate(e, f) for f in sites[:i]):
            raise ValueError("Overlapping sampled CT neighbourhoods")
    if len({(s["segment"], *s["tile"]) for s in sites}) != len(sites):
        raise ValueError("Duplicate tile")


def geometry_summary():
    """Summarize physical separation from other tiles and CT fitting windows."""
    report = read_registration(MANIFEST["sample"])
    centres = np.array([p["old_xyz"] for p in report["points"] if p["used_for_fit"]])
    lo = np.array([e["lo"] for e in SITES])
    hi = np.array([e["hi"] for e in SITES])
    gaps = np.maximum(
        0, np.maximum(lo[:, None] - centres[None], centres[None] - hi[:, None])
    )
    gap = min(
        int(np.max(np.maximum(a - b, c - d)))
        for i, (a, d) in enumerate(zip(lo, hi))
        for c, b in zip(lo[:i], hi[:i])
    )
    audit = json.loads((OUT / "audit.json").read_text())
    tiles = [t for segment in audit for t in segment["tiles"]]
    texture = {}
    for method in METHODS[1:]:
        vals = [s["ncc_to_native"][method] for s in tiles]
        texture[method] = {
            "median_ncc": float(np.median(vals)),
            "better_than_identity": sum(
                e["ncc_to_native"][method] > e["ncc_to_native"]["identity"]
                for e in tiles
            ),
        }
    return {
        "min_box_gap_on_best_separating_axis": gap,
        "min_box_distance_to_source_fit_centre": float(
            np.linalg.norm(gaps, axis=2).min()
        ),
        "ct_agreement": texture,
    }


def load_training_arrays():
    audit = json.loads((OUT / "audit.json").read_text())
    hashes = {
        (a["segment"], *t["tile"]): t["array_sha256"] for a in audit for t in a["tiles"]
    }
    tiles = []
    for e in SITES:
        k, ij = e["segment"], e["tile"]
        with np.load(CACHE / "tiles" / filename(k, ij), allow_pickle=False) as data:
            tile = {key: data[key] for key in (*METHODS, "ink", "supervision")}
        if {key: digest(v) for key, v in tile.items()} != hashes[k, *ij]:
            raise ValueError("Tile cache differs from audit. Rebuild it with ink.py.")
        tiles.append(tile)
    return {key: np.stack([tile[key] for tile in tiles]) for key in tiles[0]}


def train():
    check_sites(SITES)
    data = load_training_arrays()
    mask, ink = data["supervision"], data["ink"]
    ids = np.unique(GROUPS)
    labels = np.where(mask, ink, 255).astype(np.uint8)
    out = {
        "labels": labels,
        "segment": GROUPS,
        "tile_rc": np.array([s["tile"] for s in SITES]),
        "method": np.array(METHODS),
    }
    # Retain only a small display sample of the 21-plane inputs. The first
    # pass through the deterministic selector visits each segment once.
    for name in ("native", "identity", "smooth"):
        out[name + "_display"] = data[name][: len(ids), 9:12].sum(
            axis=1, dtype=np.uint16
        )
    models = {}
    for method in METHODS:
        stack = data[method]
        xx = np.empty((len(stack), len(FEATS) * stack.shape[1], SIZE, SIZE), dtype="f")
        for i, tile in enumerate(stack):
            xx[i] = features(tile)
        heldout = np.full(mask.shape, np.nan, dtype="f")
        models[method] = {}
        for ident in ids:
            train_mask, held = fold_masks(GROUPS, mask, ident)
            model = fit_ridge(np.moveaxis(xx, 1, -1)[train_mask], ink[train_mask])
            w, b = model
            models[method][ident] = {
                "weights": w.tolist(),
                "bias": b,
                "n_train": int(train_mask.sum()),
            }
            for i in np.flatnonzero(held):
                heldout[i] = predict(xx[i], model)
        if not np.isfinite(heldout).all():
            raise ValueError("Invalid or missing predictions")
        out[method] = np.where(mask, heldout, 0).astype(np.float32)
        print(method, ranking(ink[mask], heldout[mask]), flush=True)
        del xx
    np.savez_compressed(OUT / "heldout.npz", **out)
    (OUT / "models.json").write_text(
        json.dumps(
            {
                "feature_order": FEATS,
                "ridge": RIDGE,
                "stride": STRIDE,
                "models": models,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


def evaluate():
    check_sites(SITES)
    with np.load(OUT / "heldout.npz", allow_pickle=False) as z:
        if (
            list(z["method"]) != list(METHODS)
            or not np.array_equal(z["segment"], GROUPS)
            or not np.array_equal(z["tile_rc"], [s["tile"] for s in SITES])
        ):
            raise ValueError("Archive order differs from pinned sites")
        codes = z["labels"]
        if not np.isin(codes, [0, 1, 255]).all():
            raise ValueError("Invalid label in archive")
        ink = codes == 1
        mask = codes != 255
        scores = {m: z[m] for m in METHODS}

    def measure(selected):
        keep = mask & selected[:, None, None]
        obs = ink[keep]
        return {
            "n_supervised": int(obs.size),
            "n_positive": int(obs.sum()),
            "prevalence": float(obs.mean()),
            "metrics": {k: ranking(obs, s[keep]) for k, s in scores.items()},
        }

    by_segment = {k: measure(GROUPS == k) for k in np.unique(GROUPS)}
    by_tile = []
    for i, site in enumerate(SITES):
        stats = measure(np.arange(len(SITES)) == i)
        if stats["n_supervised"] != site["n_supervised"]:
            raise ValueError("Supervision count differs from manifest")
        by_tile.append({"segment": site["segment"], "tile": site["tile"], **stats})

    def means(rows):
        return {
            method: {
                metric: float(np.mean([r["metrics"][method][metric] for r in rows]))
                for metric in ("ap", "auc")
            }
            for method in METHODS
        }

    mixed = [e for e in by_tile if 0 < e["n_positive"] < e["n_supervised"]]
    report = {
        "sample": MANIFEST["sample"],
        "source_volume": MANIFEST["volume"],
        "target_volume": MANIFEST["target"],
        "protocol": "Leave one entire segment out at a time. Fit a new ridge ranker for every method and every fold.",
        "metric": "Average precision groups equal scores. ROC AUC gives ties half credit. A single-class tile has undefined AP and AUC.",
        "n_segments": len(by_segment),
        "n_tiles": len(by_tile),
        "n_two_class_tiles": len(mixed),
        "geometry": geometry_summary(),
        "mean_segment_prevalence": float(
            np.mean([d["prevalence"] for d in by_segment.values()])
        ),
        "segment_macro": means(list(by_segment.values())),
        "two_class_tile_macro": means(mixed),
        "pooled": measure(np.ones(len(SITES), bool)),
        "segments": by_segment,
        "tiles": by_tile,
    }
    print("macro", report["segment_macro"], flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--check",
        action="store_true",
        help="Offline re-score of bundled held-out predictions",
    )
    args = p.parse_args()
    if not args.check:
        train()
    report = evaluate()
    path = OUT / "scores.json"
    if args.check:
        if report != json.loads(path.read_text()):
            raise ValueError("Scores do not reproduce from bundled archive")
        print("Held-out metrics verified")
    else:
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
