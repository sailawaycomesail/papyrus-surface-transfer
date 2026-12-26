# SPDX-License-Identifier: MIT
"""Prepare the pinned ink_9um model for Villa using only its numeric ZIP entries.

Create this derivative privately, outside the repository. Do not redistribute it.
Requires the pinned Villa source and the local ink_reference module.
"""

from __future__ import annotations

import argparse
import io
import json
import os
from hashlib import sha256
from pathlib import Path

# Architecture and normalization from the inspected flat checkpoint. The inert
# dataset record satisfies the training schema. It is never read at inference.
CONFIG = {
    "mode": "flat",
    "model_type": "vesuvius_unet_3d_stem_2d",
    "model_config": {
        "autoconfigure": True,
        "basic_decoder_block": "ConvBlock",
        "basic_encoder_block": "BasicBlockD",
        "stem_channels": 16,
        "z_projection_mode": "none",
    },
    "targets": {
        "ink": {"activation": "none", "out_channels": 1, "z_projection_mode": "none"}
    },
    "patch_size": [17, 128, 128],
    "crop_size": [17, 128, 128],
    "in_channels": 1,
    "batch_size": 64,
    "image_normalization": {
        "mode": "robust_mad",
        "percentile_lower": 1.0,
        "percentile_upper": 99.0,
    },
    "patch_overlap": 0.25,
    "patch_min_labeled_coverage": 0.0,
    "mixed_precision": "fp16",
    "datasets": [{"segments_path": "unused-inference-only", "volume_scale": 0}],
}
# Digest of the sorted, compact alias-name to canonical-name JSON checked
# independently against the storage numbers, offsets, dimensions and strides
# of the source checkpoint. Each duplicate name must be the very same Parameter.
ALIAS_SHA = "e805dc6843b32742588265c061e679ea4701684c5949e87ca76ff305528adbfa"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def canonical_key(a):
    return (
        id(a),
        a.untyped_storage().data_ptr(),
        a.storage_offset(),
        a.shape,
        a.stride(),
        a.dtype,
    )


def expand(state, weights):
    check(
        len(weights) == 264 and len(state) == 508 and weights.keys() <= state.keys(),
        "Unexpected Villa model layout",
    )
    table = {canonical_key(state[name]): name for name in weights}
    check(len(table) == 264, "Unexpected parameter sharing")
    mapping = {}
    for name, p in state.items():
        key = table.get(canonical_key(p))
        check(key is not None, "Unmatched parameter " + name)
        w = weights[key]
        check(
            w.shape == p.shape
            and w.stride() == p.stride()
            and w.dtype == p.dtype
            and w.storage_offset() == p.storage_offset(),
            "Incompatible tensor " + name,
        )
        mapping[name] = key
    aliases = {k: v for k, v in mapping.items() if k != v}
    raw = json.dumps(aliases, sort_keys=True, separators=(",", ":")).encode()
    check(
        len(aliases) == 244 and sha256(raw).hexdigest() == ALIAS_SHA,
        "Unexpected aliases",
    )
    return mapping


def convert(source):
    import ink_reference
    import torch
    from vesuvius.ink_detection.config import InkConfig
    from vesuvius.ink_detection.models.model import make_model

    # Only the exact released numeric tensors are accepted by this reader.
    weights = ink_reference._load(source)
    cfg = json.loads(json.dumps(CONFIG))
    model = make_model(InkConfig.from_mapping(cfg)).eval()
    mapping = expand(model.state_dict(keep_vars=True), weights)
    stream = io.BytesIO()
    torch.save(
        {"config": cfg, "model": {k: weights[v] for k, v in mapping.items()}}, stream
    )
    stream.seek(0)
    # This restricted read is of our own freshly serialized buffer.
    local = torch.load(stream, weights_only=True, map_location="cpu")
    check(local["config"] == cfg, "Configuration changed")
    state = local["model"]
    check(set(state) == set(mapping), "Missing or extra state entries")
    for name, key in mapping.items():
        check(
            state[name] is state[key] and torch.equal(state[name], weights[key]),
            "Invalid local value or alias " + name,
        )
    inc = model.load_state_dict(state, strict=True)
    check(not inc.missing_keys and not inc.unexpected_keys, "Incomplete model")
    for name, t in model.state_dict().items():
        check(torch.equal(t, weights[mapping[name]]), "Loaded value changed " + name)
    return stream.getvalue()


def run(source, out):
    check(not out.exists() and not out.is_symlink(), "Choose a new output path")
    check(out.parent.is_dir(), "Create the output directory first")
    blob = convert(source)
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(blob)
    check(sha256(out.read_bytes()).digest() == sha256(blob).digest(), "Output changed")
    print("Verified 264 learned tensors and 244 duplicate names.")
    print(sha256(blob).hexdigest(), out.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    run(a.source, a.output)
