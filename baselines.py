"""Compare fitted axial scaling with translation and full affine on identical tests."""

import json

import numpy as np
from coarse import PAIRS
from register import OUT, stats


def evaluate(report):
    pairs = report["points"]
    train = np.array([p["used_for_fit"] for p in pairs])
    test = np.array([p["split"] == "test" and p["reliable"] for p in pairs])
    x = np.array([p["old_xyz"] for p in pairs])
    y = np.array([p["new_xyz"] for p in pairs])
    tr = np.asarray(report["training_median_translation_xyz"])
    # Restrict movement to a constant translation in X,Y plus a linear
    # rescaling and translation in Z. All four parameters are least squares.
    z = np.column_stack((x[:, 2], np.ones(len(x))))
    a, b = np.linalg.lstsq(z[train], y[train, 2], rcond=None)[0]
    shift_xy = np.mean(y[train, :2] - x[train, :2], axis=0)
    matrix = np.asarray(report["matrix"])
    predictions = {
        "identity": x,
        "median_translation": x + tr,
        "axial_scale_and_translation": np.column_stack(
            (x[:, :2] + shift_xy, a * x[:, 2] + b)
        ),
        "affine": x @ matrix[:, :3].T + matrix[:, 3],
    }
    err = {
        name: np.linalg.norm((pred - y)[test], axis=1)
        for name, pred in predictions.items()
    }
    return {
        "z_scale": float(a),
        "z_shift": float(b),
        "xy_shift": shift_xy.tolist(),
    }, err


def summarize(errors):
    return {
        key: {
            **stats(values),
            "p90": float(np.percentile(values, 90)),
            "n_affine_lower": int((errors["affine"] < values).sum()),
        }
        for key, values in errors.items()
    }


if __name__ == "__main__":
    scores = {}
    pooled = {}
    for sample in PAIRS:
        report = json.loads((OUT / f"{sample}.json").read_text())
        model, errors = evaluate(report)
        scores[sample] = {"axial_model": model, "test": summarize(errors)}
        for key, values in errors.items():
            pooled.setdefault(key, []).extend(values.tolist())
    scores["pooled"] = {"test": summarize({k: np.array(v) for k, v in pooled.items()})}
    for sample, item in scores.items():
        print(sample, [round(m["median"], 3) for m in item["test"].values()])
    (OUT / "baselines.json").write_text(
        json.dumps(scores, indent=2, allow_nan=False) + "\n"
    )
