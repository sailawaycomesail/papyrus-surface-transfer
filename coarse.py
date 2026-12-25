"""Locate paper-rich regions and estimate initial axial shift from low-resolution CT."""

import itertools
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from ct import Volume

PAIRS = {
    "PHerc0139": ("20250728140407", "20261223220525"),
    "PHerc0814": ("20250804134230", "20261223201937"),
    "PHerc0009B": ("20250521125136", "20261223152530"),
}


def preview(sample, volume):
    v = Volume(sample, volume, 5)
    blocks = list(itertools.product(*(range((d + 63) // 64) for d in v.shape)))
    out = np.zeros(v.shape, np.uint8)
    with ThreadPoolExecutor(3) as pool:
        for idx, a in zip(blocks, pool.map(v.chunk, blocks)):
            dest = out[tuple(slice(i * 64, i * 64 + 64) for i in idx)]
            dest[:] = a[tuple(slice(n) for n in dest.shape)]
    return out


def initial_shift(a, b, heights):
    """Median axial displacement from independent low-resolution training planes."""
    offsets = []
    for z in heights:
        if z < 28 or z + 28 >= len(b):
            continue
        source = a[z, ::3, ::3].astype(float).ravel()
        source -= source.mean()
        target = b[z - 25 : z + 26, ::3, ::3].astype(float).reshape(51, -1)
        target -= target.mean(axis=1, keepdims=True)
        score = (target @ source) / np.maximum(np.linalg.norm(target, axis=1), 1e-8)
        offsets.append(int(np.argmax(score)) - 25)
    return int(np.median(offsets) * 32)
