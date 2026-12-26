# SPDX-License-Identifier: MIT
"""CPU replay of the patched Villa flat inference path on a bounded local ROI.

Read three hash-checked files from an already patched Villa checkout. Execute
only the listed definitions, with explicit numerical adapters for the input
volume, robust normalization, model construction and output tile sink. No
Villa package import, checkpoint deserialization, network or TIFF codec.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import io
import itertools
import json
import logging
import math
import os
import shutil
import sys
import tempfile
import threading
import types
from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import ink_reference as reference
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent / "results" / "w029"
COMMIT = "54e1f07ad8097953035351f4b1db834ee1d59c99"
PATCH = "f1e88c5e01587b6cab4d05394587d4fde1836f867f7c9744caf0db24de68ef54"
INFER = "ink_detection/inference/infer.py"
RUNTIME = "ink_detection/inference/inference_runtime.py"
CLI = "utils/cli.py"
PINS = {
    INFER: "b3aa7ba3ef64377902e08dae34e75133fc74b38287e52d2d94c906cc8bf013f3",
    RUNTIME: "930643650b3b35a30e239842366eab360d6d1c003fcf90fc8337e81421f01147",
    CLI: "950b29edf8b9eda4e841be10f8a13f50dfe2b3a73401e4bb00f5cda2da293e8f",
}
NAMES = {
    CLI: "_alternate _HideAutoAliases HyphenUnderscoreParser",
    RUNTIME: "iter_mirror_axes flip_spatial parse_gpu_ids",
    INFER: """
        Block ChunkKey ConfiguredModel compute_equal_length_mirror_axes
        compute_importance_map_2d resolve_patch_stride center_crop_layer_indices
        select_layer_indices _sliding_positions_1d resolve_roi_bounds clip_block_to_roi
        iter_blocks build_lowres_block_mask FlatPatchReader FlatBlockDataset
        normalize_flat_patch unflip_spatial_output_for_patch_axes logits_to_probabilities
        predict_with_mirror_tta predict_with_xy_tta iter_overlapping_chunks
        compute_chunk_contribution_counts ChunkAccumulator run_block_inference
        iter_probability_tiles _volume_axes infer_single_zarr parse_args
    """,
}
MODES = ("single", "mirror", "diagonal", "weave", "full")
LIMIT = 2e-6


def require(ok, why):
    if not ok:
        raise ValueError(why)


def checked(file, digest):
    raw = Path(file).read_bytes()
    require(sha256(raw).hexdigest() == digest, "Expected exact source " + file.name)
    return raw


def load(villa):
    """Verify all bytes before compiling any reviewed definition. Ignore imports."""
    base = Path(villa) / "vesuvius" / "src" / "vesuvius"
    checked(ROOT / "villa-xy.patch", PATCH)
    files = {key: checked(base / key, pin) for key, pin in PINS.items()}
    module = types.ModuleType("_pinned_villa_flat")
    module.__dict__.update(
        argparse=argparse,
        dataclass=dataclass,
        Dataset=torch.utils.data.Dataset,
        DataLoader=torch.utils.data.DataLoader,
        torch=torch,
        F=torch.nn.functional,
        np=np,
        Path=Path,
        OrderedDict=OrderedDict,
        threading=threading,
        tempfile=tempfile,
        shutil=shutil,
        itertools=itertools,
        math=math,
        json=json,
        nullcontext=contextlib.nullcontext,
        LOGGER=logging.getLogger(module.__name__),
        DEFAULT_OVERLAP=0.5,
        DEVICE_CHOICES=("auto", "cpu", "mps", "cuda"),
    )
    selected = []
    for path, text in NAMES.items():
        keys = set(text.split())
        nodes = [
            n
            for n in ast.parse(files[path]).body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in keys
        ]
        require(
            len(nodes) == len(keys) and {n.name for n in nodes} == keys,
            "Missing or repeated Villa definitions",
        )
        selected.append((path, ast.Module(body=nodes, type_ignores=[])))
    # Dataclasses resolve postponed type annotations through the module registry.
    require(module.__name__ not in sys.modules, "Module name already in use")
    sys.modules[module.__name__] = module
    try:
        for path, tree in selected:
            # Only allowlisted definitions parsed from the three exact verified
            # byte strings above. No import, filename lookup or source re-read.
            exec(compile(tree, path, "exec"), module.__dict__)  # noqa: S102
    finally:
        del sys.modules[module.__name__]
    return module


def flags(mode, underscore=False):
    option = "--tta_" if underscore else "--tta-"
    if mode == "single":
        return []
    if mode == "mirror":
        return [option + "mirror"]
    return [option + "xy", mode]


def parser_check(api):
    require(
        api.compute_equal_length_mirror_axes((17, 128, 128)) == (1, 2)
        and api.iter_mirror_axes((1, 2)) == [(), (1,), (2,), (1, 2)],
        "Mirror axes",
    )
    for mode in MODES:
        for underscore in (True, False):
            args = api.parse_args(flags(mode, underscore))
            require(
                args.tta_mirror == (mode == "mirror")
                and args.tta_xy == (mode if mode not in ("mirror", "single") else None),
                "Unexpected TTA options",
            )
    for invalid in (
        ["--tta_mirror", "--tta-xy", "weave"],
        ["--tta-xy", "bad"],
        ["--tta_xy", "diagonal", "--tta_batch_size", "0"],
    ):
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                api.parse_args(invalid)
            except SystemExit as e:
                require(e.code == 2, "Unexpected exit")
            else:
                raise ValueError("Expected bad CLI options to fail")


class Volume:
    """Array-only input. Just the slicing and shape used by the level-0 reader."""

    def __init__(self, image):
        self.shape = image.shape
        self.chunks = (21, 128, 128)
        self.data = image

    def __getitem__(self, item):
        return self.data[item]


def normalize(patch, config):
    require(
        config.mode == "robust_mad"
        and patch.dtype == np.float32
        and np.array_equal(patch, patch.astype(np.uint8)),
        "Unexpected input to normalization",
    )
    return reference.normalize17(patch.astype(np.uint8))


def predict(api, image, roi, model, mode, *, synthetic):
    """Run Villa's flat driver, substituting only local data and model interfaces."""
    volume = Volume(image)
    api.open_volume_root = lambda path: volume
    api.select_volume_level = lambda root, resolution, source: root
    api.open_volume = lambda path, resolution: volume
    api.NormalizationConfig = types.SimpleNamespace
    api.normalize_image = normalize
    result = {}

    def save(sums, weights, path, shape):
        require(
            sums.shape == weights.shape == (roi[1] - roi[0], roi[3] - roi[2]),
            "Wrong output frame",
        )
        # iter_probability_tiles divides and scales the numerator in place.
        result["float"] = np.divide(
            sums, weights, out=np.zeros_like(sums), where=weights > 1e-6
        )
        result["bytes"] = np.zeros_like(sums, dtype=np.uint8)
        result["weight"] = weights.copy()
        stream = api.iter_probability_tiles(sums.copy(), weights, shape)
        for r in range(0, sums.shape[0], shape[0]):
            for c in range(0, sums.shape[1], shape[1]):
                result["bytes"][r : r + shape[0], c : c + shape[1]] = next(stream)
        require(next(stream, None) is None, "Extra output tile")

    api.write_output_tiff = save
    batch, tta = (6, 3) if synthetic else (1, 1)
    args = api.parse_args(
        [
            "--device",
            "cpu",
            "--num-workers",
            "0",
            "--no-compile",
            "--batch-size",
            str(batch),
            "--tta-batch-size",
            str(tta),
            "--roi",
            *map(str, roi),
            *flags(mode),
        ]
    )
    config = api.ConfiguredModel(
        model=model,
        patch_size=128,
        input_depth=17,
        preprocessing="divide_255" if synthetic else "tifxyz_robust",
        amp_dtype=None,
    )
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "test.tif"
        api.infer_single_zarr(
            args=args,
            input_zarr="memory",
            configured_model=config,
            device=torch.device("cpu"),
            output_tiff=out,
        )
        sidecar = json.loads(out.with_suffix(".tif.roi.json").read_bytes())
    require(
        sidecar["layer_indices"] == list(range(2, 19))
        and sidecar["stride"] == 64
        and sidecar["parent_shape_yx"] == list(image.shape[1:])
        and sidecar["blend_mode"] == "hann"
        and sidecar["roi_row_start_stop_col_start_stop"] == list(roi)
        and sidecar["parent_grid_retained"],
        "Incorrect ROI metadata",
    )
    return result


def compare(got, expected):
    delta = np.abs(got["float"].astype(np.float64) - expected)
    require(float(delta.max()) <= LIMIT, "Numerical disagreement")
    encoded = np.clip(expected * 255, 0, 255).astype(np.uint8)
    change = np.abs(encoded.astype(np.int16) - got["bytes"])
    require(change.max() <= 1, "Byte encoding disagreement")
    # A one-byte change can occur only very close to a truncation boundary.
    shifted = change != 0
    scaled = expected[shifted] * 255
    require(
        np.all(np.abs(scaled - np.rint(scaled)) <= (LIMIT + 1e-7) * 255),
        "Unexplained byte change",
    )
    return {
        "pixels": int(delta.size),
        "max_abs_error": float(delta.max()),
        "different_bytes": int(shifted.sum()),
        "max_byte_error": int(change.max()),
        "uint8_sha256": sha256(got["bytes"]).hexdigest(),
    }


def inputs(ct_path, maps_path):
    known = json.loads(
        checked(
            ROOT / "ct.json",
            "896ddc96831532b5c030f2dfb9609f96b42c74973f2503e6f993650761e63d18",
        )
    )
    scores = json.loads(
        checked(
            ROOT / "scores.json",
            "59582367fd2c1a5552591d52aa579ec841f32f2cea1acb35022034763066fecf",
        )
    )
    with np.load(ct_path, allow_pickle=False) as z:
        ct, valid, origins = z["ct"], z["valid"], z["origins"]
    require(
        ct.dtype == np.uint8
        and ct.shape == (42, 21, 128, 128)
        and sha256(ct).hexdigest() == known["ct"]
        and valid.dtype == bool
        and valid.shape == (42, 128, 128)
        and sha256(valid).hexdigest() == known["valid"]
        and origins.tolist() == known["origins"]
        and origins[7].tolist() == [3328, 7040]
        and valid[7].all(),
        "Wrong CT study inputs",
    )
    index = {tuple(o): i for i, o in enumerate(known["origins"])}
    image = np.concatenate(
        [
            np.concatenate([ct[index[r, c]] for c in (6912, 7040, 7168)], axis=2)
            for r in (3200, 3328, 3456)
        ],
        axis=1,
    )
    maps = {}
    with np.load(maps_path, allow_pickle=False) as z:
        counts = z["count"]
        require(
            sha256(counts).hexdigest() == scores["count"] and np.all(counts[7] == 4),
            "Missing overlap",
        )
        for name in MODES:
            a = z[name]
            require(
                a.dtype == np.float32
                and a.shape == (42, 128, 128)
                and sha256(a).hexdigest() == scores["maps"][name],
                "Unverified response map",
            )
            maps[name] = a[7].copy()
    return image, maps


def real(api, ct, maps, checkpoint):
    image, baseline = inputs(ct, maps)
    weights = reference._load(Path(checkpoint).resolve())

    def model(x):
        return reference._forward(x, weights)[:, None]

    out = {}
    # The crop begins at even 64-step ordinals on both axes. Its central
    # field sees exactly the nine original parent windows affecting that ROI.
    for name in MODES:
        got = predict(api, image, (128, 256, 128, 256), model, name, synthetic=False)
        require((got["weight"] > 0).all(), "Missing ROI contribution")
        out[name] = compare(got, baseline[name])
        print(
            name, out[name]["max_abs_error"], out[name]["different_bytes"], flush=True
        )
    return out


def _probe(x):
    # Depend on both depth endpoints, the direction of a shift and an edge.
    return (
        x[:, :, 0] * 0.375
        + torch.roll(x[:, :, 16], (2, -3), (-2, -1)) * 1.75
        - x[:, :, 5, :1, :] * 0.875
        + x[:, :, 9, :, :1] * 0.5
        - 0.75
    )


def _expected(image, roi):
    """Independent NumPy view algebra and direct whole-canvas overlap-add."""
    h, w = image.shape[1:]
    require((h, w) == (257, 323), "Synthetic shape")
    blend = np.outer(np.hanning(128), np.hanning(128))
    blend = np.maximum(blend / blend.max(), 0.001)
    weight = np.zeros((h, w), np.float64)
    sums = {k: np.zeros_like(weight) for k in MODES}
    for iy, r in enumerate([0, 64, 128, 129]):
        for ix, c in enumerate([0, 64, 128, 192, 195]):
            sl = np.s_[r : r + 128, c : c + 128]
            patch = image[2:19, r : r + 128, c : c + 128].astype(np.float64) / 255
            if not patch.any():
                require((iy, ix) == (0, 0), "Unexpected blank")
                continue
            # Write each D4 transform as transpose followed by row/column
            # reversals. This enumeration uses neither torch.rot90 nor IDs.
            mirror = []
            across = []
            diag = []
            for transpose, y, x in itertools.product((False, True), repeat=3):
                a = patch.transpose(0, 2, 1) if transpose else patch
                row = slice(None, None, -1 if y else 1)
                col = slice(None, None, -1 if x else 1)
                a = a[:, row, col]
                logits = (
                    a[0] * 0.375
                    + np.roll(a[16], (2, -3), (0, 1)) * 1.75
                    - a[5, :1, :] * 0.875
                    + a[9, :, :1] * 0.5
                    - 0.75
                )
                restored = (1 / (1 + np.exp(-logits)))[row, col]
                if transpose:
                    restored = restored.T
                (across if transpose else mirror).append(restored)
                if y == x:
                    diag.append(restored)
            by_mode = {
                "single": mirror[:1],
                "mirror": mirror,
                "diagonal": diag,
                "weave": across if (iy + ix) % 2 else mirror,
                "full": mirror + across,
            }
            for name, rows in by_mode.items():
                sums[name][sl] += blend * np.mean(rows, axis=0)
            weight[sl] += blend
    r0, r1, c0, c1 = roi
    total = weight[r0:r1, c0:c1]
    result = {}
    for name, a in sums.items():
        result[name] = np.divide(
            a[r0:r1, c0:c1], total, out=np.zeros_like(total), where=total > 0
        )
    return result, total


def synthetic(api):
    """Twenty parent starts, short last steps, a blank and mixed even/odd batches."""
    parser_check(api)
    rng = np.random.Generator(np.random.PCG64(1667))
    image = rng.integers(0, 256, size=(21, 257, 323), dtype=np.uint8)
    image[2:19, :128, :128] = 0
    roi = (43, 251, 49, 319)
    expected, weight = _expected(image, roi)
    require((weight == 0).any() and (weight > 0).any(), "Test requires a gap")
    out = {}
    for name in MODES:
        got = predict(api, image, roi, _probe, name, synthetic=True)
        require(
            np.max(np.abs(got["weight"] - weight)) < LIMIT, "Wrong overlapping windows"
        )
        out[name] = compare(got, expected[name])
    require(
        len({entry["uint8_sha256"] for entry in out.values()}) == len(MODES),
        "Fixture failed to distinguish the five modes",
    )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--villa",
        type=Path,
        required=True,
        help="Villa checkout after applying villa-xy.patch",
    )
    p.add_argument("--ct", type=Path, help="Private 42-field archive from w029_ct.py")
    p.add_argument("--maps", type=Path, help="maps.npz from sweep_predict.py")
    p.add_argument(
        "--checkpoint", type=Path, default=os.environ.get("INK_REFERENCE_CHECKPOINT")
    )
    g = p.add_mutually_exclusive_group()
    g.add_argument(
        "--synthetic", action="store_true", help="Check options and synthetic data only"
    )
    g.add_argument(
        "--record", type=Path, help="Write a new full receipt instead of comparing"
    )
    a = p.parse_args()
    if not a.synthetic and not (a.ct and a.maps and a.checkpoint):
        p.error("Supply --ct, --maps and --checkpoint or INK_REFERENCE_CHECKPOINT")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    api = load(a.villa)
    theory = synthetic(api)
    print("Synthetic checks passed")
    if a.synthetic:
        return
    observation = real(api, a.ct, a.maps, a.checkpoint)
    receipt = {
        "villa_base": COMMIT,
        "patched_checkout_sha256": PINS,
        "patch_sha256": PATCH,
        "adapters": [
            "NumPy volume",
            "normalize17",
            "data-only CPU model",
            "in-memory byte sink",
        ],
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "max_allowed_abs_error": LIMIT,
        "checkpoint_sha256": reference.WEIGHTS_SHA256,
        "synthetic": {
            "shape_zyx": [21, 257, 323],
            "roi": [43, 251, 49, 319],
            "batch_size": 6,
            "tta_batch_size": 3,
            "modes": theory,
        },
        "study": {
            "parent_origin_rc": [3200, 6912],
            "shape_zyx": [21, 384, 384],
            "roi": [128, 256, 128, 256],
            "field_index": 7,
            "origin_rc": [3328, 7040],
            "batch_size": 1,
            "tta_batch_size": 1,
            "modes": observation,
        },
    }
    raw = (
        json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()
    if a.record:
        with a.record.open("xb") as f:
            f.write(raw)
    else:
        require(
            raw == (ROOT / "villa-check.json").read_bytes(),
            "Different CPU replay or runtime",
        )
    print("Verified CPU comparison", sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
