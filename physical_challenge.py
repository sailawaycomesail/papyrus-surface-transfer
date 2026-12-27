# SPDX-License-Identifier: MIT
"""Make controlled 21-layer inputs with Villa's native CPU renderer.

Use a Python environment with the stock vc_reader bindings. No network,
source data edits or inference about sheet identity. Each geometry is evaluated
under all twelve listed schedules plus four rejection controls.
"""

import json
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from physical import CREDIT, ROOT, digest, require
from physical_identify import identify


def volume(path, block):
    from vc_reader.reader import open_zarr

    require(
        block.shape == (64, 64, 64) and block.dtype == np.uint8,
        "Expected native uint8 cube.",
    )
    descriptor = {
        "zarr_format": 2,
        "shape": [64] * 3,
        "chunks": [64] * 3,
        "compressor": None,
        "filters": None,
        "order": "C",
        "dtype": "|u1",
        "fill_value": 0,
        "dimension_separator": ".",
    }
    (path / ".zarray").write_text(json.dumps(descriptor), encoding="ascii")
    (path / "0.0.0").write_bytes(block.tobytes())
    return open_zarr(path, threads=1, cache_writes=False, auth="anonymous")


def impose(reader, a, center, step):
    """Generate truth independently. One physical plane per native call."""
    grid = a["xyz"] - a["origin_zyx"][::-1]
    n = a["normals"]
    images = []
    valid = []
    for k in range(21):
        pos = grid + n * ((center + (k - 10) * step) / 9.362)
        local = pos.astype(np.float32)
        mask = ((pos >= 0) & (pos < 63) & (local >= 0) & (local < 63)).all(axis=-1)
        image = reader.render_points(local, n, mask, offsets=(0,))
        require(np.array_equal(np.isfinite(image), mask), "Stock support disagreement.")
        images.append(np.rint(np.where(mask, image, 0)).astype(np.uint8))
        valid.append(mask)
    return np.stack(images), np.stack(valid)


def evaluate(a):
    """Only the generated array and mask travel to the estimator with the geometry."""
    records = []
    with TemporaryDirectory() as tmp, volume(Path(tmp), a["ct"]) as reader:
        for center, step in product(
            (-1.1995, 0.0, 1.1995), (-9.596, -9.362, 9.362, 9.596)
        ):
            stack, mask = impose(reader, a, center, step)
            result = probe(a, stack, mask)
            answer = result["depth_um"]
            expected = center + np.arange(-10, 11) * step
            score = (
                "refused"
                if answer is None
                else (
                    "correct"
                    if np.allclose(answer, expected, rtol=0, atol=1e-7)
                    else "wrong"
                )
            )
            records.append(
                {"center_um": center, "step_um": step, "score": score, **result}
            )

        def negative(name, pair):
            result = probe(a, *pair)
            records.append(
                {
                    "control": name,
                    "score": "rejected" if result["selected"] is None else "accepted",
                    **result,
                }
            )

        negative("flip_both_spatial_axes", (stack[:, ::-1, ::-1], mask[:, ::-1, ::-1]))
        negative("step_8_center_0", impose(reader, a, 0.0, 8.0))
        negative("step_9.596_center_5", impose(reader, a, 5.0, 9.596))
        mask[np.arange(21) != 10] = False
        negative("only_plane_10", (stack, mask))
    return records


def probe(a, stack, mask):
    result = identify(
        a["ct"],
        a["origin_zyx"],
        a["xyz"],
        a["normals"],
        stack,
        voxel_um=9.362,
        valid=mask,
    )
    # Store raw target and mask digests so independent runs can detect arithmetic differences.
    return {
        "stack_sha256": digest(stack.tobytes()),
        "mask_sha256": digest(mask.tobytes()),
        **{k: v for k, v in result.items() if k not in ("scope", "ranking")},
    }


def summarize(sites):
    rows = [row for records in sites.values() for row in records]
    ok = [row for row in rows if row["score"] == "correct"]
    return {
        "credit": CREDIT,
        "scope": "Controlled depth settings applied to real CT by the native CPU renderer. Same scroll and grids. Results concern depth conventions only.",
        "summary": {
            "sites": len(sites),
            **{
                name: sum(r["score"] == name for r in rows)
                for name in ("correct", "wrong", "refused", "accepted", "rejected")
            },
            "correct_exact": sum(r["status"] == "exact_on_footprint" for r in ok),
            "correct_off_stencil": sum(r["outside_stencil"] for r in ok),
            "correct_off_stencil_different": sum(
                r["outside_stencil_different"] for r in ok
            ),
            "correct_max_off_stencil_mae": max(
                (r["outside_stencil_mae"] for r in ok), default=None
            ),
            "correct_available": sum(r["available"] for r in ok),
            "correct_source_valid": sum(r["source_valid"] for r in ok),
            "correct_different": sum(r["different"] for r in ok),
        },
        "sites": sites,
    }


def evaluate_file(path, sha256):
    raw = path.read_bytes()
    require(digest(raw) == sha256, "Unexpected control case.")
    from io import BytesIO

    with np.load(BytesIO(raw), allow_pickle=False) as source:
        return evaluate(
            {name: source[name] for name in ["origin_zyx", "xyz", "normals", "ct"]}
        )


def run():
    records = json.loads((ROOT / "challenge.json").read_text(encoding="utf-8"))
    return summarize(
        {
            name: evaluate_file(ROOT / "challenge" / (name + ".npz"), pin)
            for name, pin in records["cases"].items()
        }
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
