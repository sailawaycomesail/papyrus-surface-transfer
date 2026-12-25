"""Choose an old-to-new map using only the accepted training landmarks."""

import numpy as np
from mesh import project
from refine import fit
from register import stats


def affine_fit(pts):
    x = np.array([p["old_xyz"] for p in pts])
    y = np.array([p["new_xyz"] for p in pts])
    a, _, rank, _ = np.linalg.lstsq(
        np.column_stack((x, np.ones(len(x)))), y, rcond=None
    )
    if rank != 4:
        raise ValueError("Degenerate training geometry")
    return a.T


def choose(reg):
    """Omit one full source height per fold. Ties go to the affine."""
    train = [p for p in reg["points"] if p["used_for_fit"]]
    if any(p["split"] != "train" for p in train):
        raise ValueError("Refusing to select a model with non-training points")
    heights = sorted({p["old_xyz"][2] for p in train})
    scores = {"affine": [], "smooth": []}
    for z in heights:
        other = [p for p in train if p["old_xyz"][2] != z]
        held = [p for p in train if p["old_xyz"][2] == z]
        x, y = [np.array([p[k] for p in held]) for k in ("old_xyz", "new_xyz")]
        preds = [project(x, affine_fit(other)), fit({"points": other})(x)]
        for key, pred in zip(scores, preds):
            scores[key].extend(np.linalg.norm(pred - y, axis=1))
    metrics = {key: stats(np.array(v)) for key, v in scores.items()}
    chosen = (
        "smooth"
        if metrics["smooth"]["median"] < metrics["affine"]["median"]
        else "affine"
    )
    return dict(method=chosen, n_heights=len(heights), left_out_height_errors=metrics)


def predictors(reg):
    pts = [p for p in reg["points"] if p["used_for_fit"]]
    x, y = [np.array([p[k] for p in pts]) for k in ("old_xyz", "new_xyz")]
    scale, offset = np.linalg.lstsq(
        np.column_stack((x[:, 2], np.ones(len(x)))), y[:, 2], rcond=None
    )[0]
    constant = np.r_[np.mean(y[:, :2] - x[:, :2], axis=0), offset]
    return {
        "unchanged": lambda p: np.asarray(p, dtype=float),
        "axial": lambda p: np.asarray(p) * [1, 1, scale] + constant,
        "affine": lambda p: project(p, reg["matrix"]),
        "smooth": fit(reg),
    }
