"""Synthetic oracle for the 128-pixel Villa flat overlap and TIFF conversion.

The optional upstream run needs the pinned Villa installation. No checkpoint,
CT, annotations or inference network is involved. The supplied values stand in
for the ink head's raw logits.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

VILLA_COMMIT = "54e1f07ad8097953035351f4b1db834ee1d59c99"
INFER_SHA256 = "32d1fcb5900a38a10103e6162e8dd8a97d9ab0f2f791e8e251fcdbaa55285522"
SHAPE = (257, 323)
ROI = (88, 199, 132, 314)


def fixture(name):
    """Uneven end steps, including a one-pixel shift between the last two rows."""
    origins = [(y, x) for y in (0, 64, 128, 129) for x in (0, 64, 128, 192, 195)]
    k, i, j = np.indices((len(origins), 128, 128), dtype=np.int32)
    if name == "ramp":
        logits = (7 * i - 5 * j + 31 * k - 390).astype(np.float32) / 128
    elif name == "seed":
        rng = np.random.Generator(np.random.PCG64(46527))
        logits = (
            rng.integers(-4096, 4096, size=i.shape, dtype=np.int32).astype(np.float32)
            / 1024
        )
    else:
        raise ValueError("Unknown synthetic input")
    mask = np.ones(SHAPE, dtype=bool)
    mask[171:178, 203:220] = False
    present = np.ones(len(origins), dtype=bool)
    present[0] = False
    return origins, logits, present, mask


def digest(a):
    raw = np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("<"))
    return hashlib.sha256(raw).hexdigest()


def upstream(villa, name, bounds=None, mode="hann"):
    """Call the installed reference's scheduler, accumulator and uint8 encoder."""
    import torch

    origins, logits, present, mask = fixture(name)
    blocks = villa.iter_blocks(SHAPE, 128, 64, roi_bounds=bounds)
    kept = [origins.index((b.y0, b.x0)) for b in blocks]
    if bounds is None:
        assert kept == list(range(len(origins)))
        shape = SHAPE
        output = blocks
    else:
        r0, r1, c0, c1 = bounds
        shape = (r1 - r0, c1 - c0)
        output = [villa.clip_block_to_roi(b, bounds) for b in blocks]
    sums = np.zeros(shape, dtype=np.float32)
    weights = np.zeros_like(sums)
    chunks = tuple(min(128, n) for n in shape)
    acc = villa.ChunkAccumulator(
        shape=shape,
        chunk_shape=chunks,
        prob_sum_store=sums,
        weight_sum_store=weights,
        contribution_counts=villa.compute_chunk_contribution_counts(
            output, chunk_shape=chunks
        ),
    )
    taper = villa.compute_importance_map_2d(patch_size=(128, 128), mode=mode).numpy()
    # Feed fixed logits one at a time through the normal post-forward path.
    loader = [
        (
            torch.from_numpy(logits[k][None, None]),
            torch.tensor([[*origins[k], 128, 128, int(present[k])]]),
        )
        for k in kept
    ]
    villa.run_block_inference(
        loader=loader,
        model=lambda tensor: tensor,
        accumulator=acc,
        weight_map=taper,
        mask=mask,
        device=torch.device("cpu"),
        amp_dtype=None,
        tta_axes=(),
        tta_batch_size=None,
        roi_bounds=bounds,
    )
    acc.flush_remaining()
    encoded = np.empty(shape, dtype=np.uint8)
    # The reference encoder can modify its numerator via a NumPy view.
    tiles = villa.iter_probability_tiles(sums.copy(), weights, (128, 128))
    positions = (
        (r, c) for r in range(0, shape[0], 128) for c in range(0, shape[1], 128)
    )
    for (r, c), tile in zip(positions, tiles, strict=True):
        encoded[r : r + 128, c : c + 128] = tile
    return {"window": taper, "numerator": sums, "weight": weights, "uint8": encoded}


def reference(villa):
    import torch

    torch.set_num_threads(1)
    report = {
        "villa_commit": VILLA_COMMIT,
        "infer_sha256": INFER_SHA256,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "shape": SHAPE,
        "roi": ROI,
        "fixtures": {},
    }
    for name in ("ramp", "seed"):
        origins, logits, _, _ = fixture(name)
        full = upstream(villa, name)
        roi = upstream(villa, name, ROI)
        r0, r1, c0, c1 = ROI
        for key in ("numerator", "weight", "uint8"):
            np.testing.assert_array_equal(roi[key], full[key][r0:r1, c0:c1])
        report["fixtures"][name] = {
            "windows": len(origins),
            "logits": digest(logits),
            "full": {k: digest(v) for k, v in full.items()},
            "roi": {k: digest(v) for k, v in roi.items()},
            "positive_weight_pixels": int((full["weight"] > 0).sum()),
            "probe_yx_uint8": [
                [y, x, int(full["uint8"][y, x])]
                for y, x in [
                    (0, 0),
                    (0, 127),
                    (63, 64),
                    (127, 128),
                    (128, 192),
                    (128, 194),
                    (129, 195),
                    (170, 207),
                    (171, 207),
                    (256, 322),
                ]
            ],
        }
    return report


if __name__ == "__main__":
    from vesuvius.ink_detection.inference import infer

    if hashlib.sha256(Path(infer.__file__).read_bytes()).hexdigest() != INFER_SHA256:
        raise ValueError("Expected the pinned Villa flat inference source")
    print(json.dumps(reference(infer), indent=2))
