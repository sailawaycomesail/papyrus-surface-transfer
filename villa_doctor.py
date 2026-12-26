# SPDX-License-Identifier: MIT
"""Offline CPU smoke test for the two documented Villa flat-inference drivers.

Only synthetic CT and initialized parameters are used. No checkpoint is opened.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import io
import json
import logging
import os
import sys
import tempfile
from hashlib import sha256
from pathlib import Path

DRIVERS = {
    "stock": "32d1fcb5900a38a10103e6162e8dd8a97d9ab0f2f791e8e251fcdbaa55285522",
    "patched": "b3aa7ba3ef64377902e08dae34e75133fc74b38287e52d2d94c906cc8bf013f3",
}
LAYOUT = "b3bc57fbc33c9489badd6533bd3fcef8cfc2317d205f38daa8c83c35ae33e839"
CONFIG_SHA = "bb2d4d0cab4ae8bb064e0fbd6a1fb84e86de0c4bf07af2c2c54c47b507e44106"
PINS = Path(__file__).with_name("requirements-native.txt")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def identify(digest, expected=None):
    driver = next((k for k, v in DRIVERS.items() if v == digest), None)
    check(driver, "Unknown infer.py. Use the pinned Villa source and documented patch.")
    check(
        not expected or driver == expected,
        f"Expected {expected}, loaded {driver}. Check PYTHONPATH and start a new process.",
    )
    return driver


def packages():
    differences = []
    for line in PINS.read_text(encoding="utf-8").splitlines():
        name, pinned = line.split("==")
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            actual = "missing"
        if actual != pinned:
            differences.append(f"{name} expected {pinned}, found {actual}")
    return differences


def structure(state):
    """Hash names, shared objects, dtypes, sizes and strides independent of addresses."""
    names = {}
    schema = []
    for key, tensor in sorted(state.items()):
        alias = names.setdefault(id(tensor), key)
        schema.append(
            [key, alias, str(tensor.dtype), list(tensor.shape), list(tensor.stride())]
        )
    return sha256(json.dumps(schema, separators=(",", ":")).encode()).hexdigest(), len(
        names
    )


def synthetic(root):
    import numpy as np

    # Two model windows, both of which cross a storage chunk boundary.
    z, y, x = np.ogrid[:21, :128, :192]
    data = ((11 * z + 3 * y + 7 * x + y * x % 37) % 251).astype("u1")
    attrs = {
        "zarr_format": 2,
        "shape": list(data.shape),
        "chunks": [21, 128, 96],
        "order": "C",
        "compressor": None,
        "filters": None,
        "dtype": "|u1",
        "fill_value": 0,
        "dimension_separator": ".",
    }
    root.mkdir()
    (root / ".zarray").write_text(json.dumps(attrs), encoding="utf-8")
    for i in range(2):
        (root / f"0.0.{i}").write_bytes(data[:, :, 96 * i : 96 * (i + 1)].tobytes())
    return data


def smoke(root, expected):
    import numpy as np
    import tifffile
    import torch
    from vesuvius.ink_detection.config import InkConfig
    from vesuvius.ink_detection.inference import infer
    from villa_checkpoint import CONFIG

    driver = identify(sha256(Path(infer.__file__).read_bytes()).hexdigest(), expected)
    cfg = json.dumps(CONFIG, sort_keys=True, separators=(",", ":"))
    check(
        sha256(cfg.encode()).hexdigest() == CONFIG_SHA, "Unexpected model configuration"
    )
    config = InkConfig.from_mapping(json.loads(json.dumps(CONFIG)))
    torch.set_num_threads(1)
    torch.manual_seed(100)
    model = infer.make_model(config).eval()
    layout, count = structure(model.state_dict(keep_vars=True))
    check(
        layout == LAYOUT and count == 264,
        "Unexpected model layout or shared parameters",
    )
    target = infer.TargetModel(
        model, input_pad_depth_to=config.model.input_pad_depth_to
    ).eval()
    calls = []

    def observe(_model, inputs, output):
        check(tuple(inputs[0].shape) == (1, 1, 17, 128, 128), "Wrong model input shape")
        check(torch.isfinite(output).all().item(), "Nonfinite model output")
        calls.append(1)

    target.register_forward_hook(observe)
    preprocessing = infer.flat_preprocessing_from_config(config.data.normalization)
    check(preprocessing == "tifxyz_robust", "Unexpected preprocessing")
    configured = infer.ConfiguredModel(
        model=target,
        patch_size=128,
        input_depth=17,
        preprocessing=preprocessing,
        amp_dtype=None,
    )
    source = root / "local.zarr"
    raw = synthetic(source)
    volume = infer.open_volume(source, "0")
    check(
        np.array_equal(np.asarray(volume[:, :, :]), raw), "Native Zarr readback changed"
    )
    out = root / "result.tif"
    roi = [7, 110, 64, 125]
    flags = ["--tta-mirror"] if driver == "stock" else ["--tta-xy", "weave"]
    args = infer.parse_args(
        [
            str(source),
            "unused",
            str(out),
            "--device",
            "cpu",
            "--no-compile",
            "--num-workers",
            "0",
            "--stride",
            "64",
            "--batch-size",
            "1",
            "--tta-batch-size",
            "1",
            "--roi",
            *map(str, roi),
            *flags,
        ]
    )
    infer.infer_single_zarr(
        args=args,
        input_zarr=source,
        configured_model=configured,
        device=torch.device("cpu"),
        output_tiff=out,
    )
    check(len(calls) == 8, "Expected two windows and four evaluations per window")
    with tifffile.TiffFile(out) as tf:
        page = tf.pages[0]
        check(page.is_tiled and int(page.compression) == 5, "Expected tiled LZW TIFF")
        pixels = page.asarray()
    check(
        pixels.shape == (103, 61) and pixels.dtype == np.uint8 and np.ptp(pixels) > 0,
        "Invalid or constant TIFF output",
    )
    meta = json.loads(out.with_suffix(".tif.roi.json").read_text(encoding="utf-8"))
    check(
        meta["roi_row_start_stop_col_start_stop"] == roi
        and meta["parent_grid_retained"]
        and meta["parent_shape_yx"] == [128, 192]
        and meta["layer_indices"] == list(range(2, 19))
        and meta["stride"] == 64
        and meta["blend_mode"] == "hann",
        "Unexpected ROI, layer order or overlap metadata",
    )
    return f"{driver} driver, {count} distinct tensors, {len(calls)} CPU evaluations, tiled LZW TIFF"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--expect", choices=tuple(DRIVERS), help="fail on the other driver"
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="require every package version in requirements-native.txt",
    )
    args = parser.parse_args(argv)
    try:
        check(
            sys.version_info[:2] == (3, 14), "Use Python 3.14 for this Villa revision"
        )
        differences = packages()
        if differences:
            text = "Package differences: " + "; ".join(differences)
            check(not args.strict, text)
            print(text, file=sys.stderr)
        os.environ.update(
            HF_HUB_OFFLINE="1",
            CUDA_VISIBLE_DEVICES="",
            TORCH_FORCE_WEIGHTS_ONLY_LOAD="1",
        )
        logging.disable(logging.WARNING)
        with (
            tempfile.TemporaryDirectory() as folder,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            outcome = smoke(Path(folder), args.expect)
    except (
        ImportError,
        OSError,
        RuntimeError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
    ) as e:
        parser.exit(
            1, f"Preflight failed ({type(e).__name__}): {e}\nSee NATIVE_SETUP.md.\n"
        )
    print(f"PASS — {outcome}. Synthetic input only.")


if __name__ == "__main__":
    main()
