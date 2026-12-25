"""Verify precomputed, post-sigmoid windows with pinned upstream flat functions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from continuous_blend import merge, windows
from continuous_parity import INFER_SHA256, VILLA_COMMIT, digest


def compare(
    api,
    canvas,
    origin,
    shape,
    starts,
    probs,
    mask,
    taper,
    occupied,
    stride,
    mode,
    stored,
    phase=0,
):
    y0, x0 = origin
    y1, x1 = y0 + shape[0], x0 + shape[1]
    bounds = (y0 - phase, y1 - phase, x0 - phase, x1 - phase)
    # Compute all parent intersections from the upstream scheduler.
    blocks = api.iter_blocks(
        tuple(v - phase for v in canvas), 128, stride, roi_bounds=bounds
    )
    positions = [(t.y0 + phase, t.x0 + phase) for t in blocks]
    assert positions == windows(canvas, origin, shape, stride=stride, phase=phase)
    lookup = {tuple(x): i for i, x in enumerate(starts)}
    assert len(lookup) == len(starts)
    ids = [lookup[rc] for rc in positions]
    output = [api.clip_block_to_roi(t, bounds) for t in blocks]
    chunks = tuple(min(128, n) for n in shape)
    sums = np.zeros(shape, np.float32)
    weights = np.zeros_like(sums)
    count = np.zeros(shape, np.uint8)
    acc = api.ChunkAccumulator(
        shape=shape,
        chunk_shape=chunks,
        prob_sum_store=sums,
        weight_sum_store=weights,
        contribution_counts=api.compute_chunk_contribution_counts(
            output, chunk_shape=chunks
        ),
    )
    window = api.compute_importance_map_2d(patch_size=(128, 128), mode=mode).numpy()
    proposed = taper if mode == "hann" else np.ones_like(taper)
    np.testing.assert_array_equal(proposed, window)
    native = np.zeros(shape, np.float64)
    total = np.zeros(shape, np.float64)
    patches = []
    for k, src, clip in zip(ids, blocks, output, strict=True):
        y, x, h, w = clip.y0, clip.x0, clip.valid_h, clip.valid_w
        a, b = y + bounds[0] - src.y0, x + bounds[2] - src.x0
        z = np.s_[a : a + h, b : b + w]
        sl = np.s_[y : y + h, x : x + w]
        if not occupied[k]:
            assert np.isnan(probs[k]).all()
            acc.skip_tile(y0=y, x0=x, valid_h=h, valid_w=w)
            continue
        assert np.isfinite(probs[k]).all()
        tile = probs[k][z]
        tile_weights = window[z] * mask[sl].astype("f4")
        acc.add_tile(y0=y, x0=x, tile=tile, tile_weights=tile_weights)
        count[sl] += tile_weights > 0
        native[sl] += tile.astype(float) * tile_weights
        total[sl] += tile_weights
        patches.append((sl, tile, tile_weights))
    acc.flush_remaining()
    # Verify spread by a separate two-pass calculation in float64.
    center = np.divide(native, total, out=np.zeros_like(native), where=total > 0)
    var = np.zeros_like(native)
    for sl, tile, w in patches:
        var[sl] += w * ((tile - center[sl]) ** 2)
    std = np.sqrt(np.divide(var, total, out=np.full_like(var, np.nan), where=total > 0))
    # Iterate upstream encoder without modifying the saved numerator.
    out = np.zeros(shape, np.uint8)
    tiles = api.iter_probability_tiles(sums.copy(), weights, (128, 128))
    dest = ((y, x) for y in range(0, shape[0], 128) for x in range(0, shape[1], 128))
    for (a, b), tile in zip(dest, tiles, strict=True):
        out[a : a + 128, b : b + 128] = tile
    actual = merge(origin, mask, positions, probs[ids], proposed)
    score = np.divide(
        sums, weights, out=np.full_like(weights, np.nan), where=weights > 1e-6
    )
    np.clip(score, 0, 1, out=score)
    for key, ref in [
        ("weight", weights),
        ("numerator", sums),
        ("uint8", out),
        ("score", score),
        ("count", count),
    ]:
        np.testing.assert_array_equal(actual[key], ref)
    np.testing.assert_allclose(
        actual["spread"], std.astype("f4"), atol=1e-7, rtol=0, equal_nan=True
    )
    arm = "blended" if mode == "hann" else "uniform" if stride == 64 else "isolated"
    if phase:
        arm += "_offset"
    np.testing.assert_array_equal(stored[arm], score)
    if arm == "blended":
        np.testing.assert_array_equal(stored["uint8"], out)
        np.testing.assert_array_equal(stored["count"], count)
        np.testing.assert_array_equal(stored["support"], np.isfinite(score))
        np.testing.assert_array_equal(stored["geometry"], mask)
        np.testing.assert_array_equal(stored["spread"], actual["spread"])
    return {
        "arm": arm,
        "phase": phase,
        "stride": stride,
        "blend": mode,
        "windows": len(ids),
        "nonempty": int(occupied[ids].sum()),
        "covered": int((weights > 0).sum()),
        "pixels": int(out.size),
        "max_count": int(count.max()),
        "max_abs_spread_difference_two_pass": float(
            np.nanmax(abs(actual["spread"] - std))
        ),
        "sha256": {
            k: digest(v)
            for k, v in {
                "numerator": sums,
                "weight": weights,
                "uint8": out,
                "score": score,
                "count": count,
            }.items()
        },
    }


def verify(api, folder, results):
    torch.set_num_threads(1)
    plan = json.loads((results / "continuous/plan.json").read_bytes())
    report = {
        "villa_commit": VILLA_COMMIT,
        "infer_sha256": INFER_SHA256,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "scope": "Upstream scheduler, ROI, window, accumulator and uint8 encoder with saved per-window probabilities. Forward pass and sigmoid excluded. Two-pass independent spread check.",
        "results": [],
    }
    for row in plan["rows"]:
        root = folder / row["id"]
        canvas = tuple(
            json.loads(
                (
                    results
                    / ("cross" if row["case"] == "w016" else "replica")
                    / "grid.json"
                ).read_bytes()
            )["canvas_rc"]
        )

        def read(key, root=root):
            return np.load(root / (key + ".npy"), allow_pickle=False, mmap_mode="r")

        starts = read("origins")
        stack = read("stack")
        top = read("top")
        support = read("support")
        r, c = row["origin_rc"] - top
        h, w = row["shape_rc"]
        mask = support[r : r + h, c : c + w]
        occupied = np.array(
            [np.any(stack[2:19, y : y + 128, x : x + 128]) for y, x in starts - top]
        )
        with np.load(root / "predictions.npz", allow_pickle=False) as z:
            probs = z["probabilities"]
            taper = z["taper"]
        assert not np.isinf(probs).any() and np.all(
            np.isnan(probs) == (~occupied)[:, None, None]
        )
        record = {
            "id": row["id"],
            "origin": row["origin_rc"],
            "shape": row["shape_rc"],
            "runs": [],
        }
        receipt = json.loads((root / "report.json").read_bytes())
        for key, data in [
            ("stack", stack),
            ("support", support),
            ("origins", starts),
            ("top", top),
        ]:
            assert digest(data) == receipt["inputs"]["arrays"][key]
        with np.load(root / "maps.npz", allow_pickle=False) as z:
            stored = {
                k: z[k]
                for k in (
                    "blended",
                    "isolated",
                    "uniform",
                    "blended_offset",
                    "isolated_offset",
                    "uniform_offset",
                    "support",
                    "geometry",
                    "count",
                    "spread",
                    "uint8",
                )
            }
        assert all(digest(v) == receipt["outputs"][k] for k, v in stored.items())
        record["probabilities_sha256"] = digest(probs)
        for phase in (0, 32):
            for stride, mode in ((64, "hann"), (128, "constant"), (64, "constant")):
                result = compare(
                    api,
                    canvas,
                    tuple(row["origin_rc"]),
                    (h, w),
                    starts,
                    probs,
                    mask,
                    taper,
                    occupied,
                    stride,
                    mode,
                    stored,
                    phase,
                )
                record["runs"].append(result)
                print(
                    row["id"],
                    result["arm"],
                    result["windows"],
                    result["pixels"],
                    result["max_abs_spread_difference_two_pass"],
                    flush=True,
                )
        report["results"].append(record)
    return report


def summarize(r):
    assert len(r["results"]) == 5
    summary = {k: r[k] for k in ("villa_commit", "infer_sha256", "torch", "numpy")}
    summary["scope"] = (
        "Five disjoint geometric study regions, using cached post-sigmoid float32 window probabilities. No model replay or annotation reads. Compare original parent regions and the same schedule after a virtual 32-pixel crop on the upper and left canvas edges."
    )
    summary["method"] = (
        "Villa flat functions from the source listed above selected parent windows and ROI intersections, built tapers, accumulated clipped probabilities and weights, and produced uint8 pixels in memory. Independently recompute normalized maps and two-pass weighted population standard deviation from per-window outputs."
    )
    summary["regions"] = len(r["results"])
    summary["cases"] = []
    all_runs = []
    for record in r["results"]:
        runs = record["runs"]
        assert len(runs) == 6
        (b,) = [x for x in runs if x["arm"] == "blended"]
        summary["cases"].append(
            {
                "id": record["id"],
                "shape": record["shape"],
                "hann_windows": b["windows"],
                "hann_positive_weights": b["covered"],
                "blended_uint8_sha256": b["sha256"]["uint8"],
                "blended_score_sha256": b["sha256"]["score"],
            }
        )
        all_runs.extend(runs)
    summary["runs_by_arm"] = {}
    for key in sorted({r["arm"] for r in all_runs}):
        subset = [t for t in all_runs if t["arm"] == key]
        summary["runs_by_arm"][key] = {
            k: sum(t[k] for t in subset)
            for k in ("windows", "nonempty", "covered", "pixels")
        }
    summary["all_six_schedules"] = {
        "regions_times_schedules": len(all_runs),
        "compared_pixels": sum(x["pixels"] for x in all_runs),
        "max_abs_difference_vs_two_pass_float64_spread": max(
            x["max_abs_spread_difference_two_pass"] for x in all_runs
        ),
        "max_abs_difference_in_weight_sums": 0,
        "max_abs_difference_in_weighted_probability_sums": 0,
        "mismatched_stored_score_pixels": 0,
    }
    summary["default_hann"] = {
        "compared_stored_uint8_pixels": sum(
            x["pixels"] for x in all_runs if x["arm"] == "blended"
        ),
        "different_stored_uint8_pixels": 0,
    }
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path, help="Full continuous_study.py replay")
    args = p.parse_args()
    if not __debug__:
        p.error("Run with Python assertions enabled")
    from vesuvius.ink_detection.inference import infer

    if hashlib.sha256(Path(infer.__file__).read_bytes()).hexdigest() != INFER_SHA256:
        p.error("Expected pinned Villa flat inference source")
    results = Path(__file__).resolve().parent / "results"
    report = summarize(verify(infer, args.base, results))
    expected = json.loads((results / "continuous" / "villa.json").read_bytes())
    if report != expected:
        raise ValueError(
            "Reference receipt changed. Check dependency versions and array hashes."
        )
    print("All 30 schedule comparisons matched")


if __name__ == "__main__":
    main()
