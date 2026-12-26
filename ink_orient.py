# SPDX-License-Identifier: MIT
"""Aligned float32 detector logits for any ordered subset of eight XY views.

The CPU default uses the same pinned local weights and normalization as
ink_reference.score. CUDA is opt-in. Set CUBLAS_WORKSPACE_CONFIG=:4096:8
before starting Python for CUDA. Construction selects one CPU thread and
deterministic PyTorch algorithms for this process. CUDA also disables TF32
and cuDNN benchmarking. Reproduce with the same runtime, device and batch
size. Different backends or batch shapes may change low-order bits.
"""

import os
from pathlib import Path

import numpy as np
import torch

import ink_reference as ref

VIEWS = tuple(range(8))
TURNS = (0, 2, 1, 3)


def _views(ids):
    message = "Expected an ordered, nonempty sequence of distinct view IDs 0 through 7"
    try:
        ids = () if isinstance(ids, (bytes, str, dict, set, frozenset)) else tuple(ids)
    except TypeError as exc:
        raise ValueError(message) from exc
    if (
        not ids
        or not all(
            isinstance(i, (int, np.integer)) and not isinstance(i, bool) and 0 <= i < 8
            for i in ids
        )
        or len(set(ids)) != len(ids)
    ):
        raise ValueError(message)
    return tuple(map(int, ids))


class Detector:
    """One local checkpoint. CPU tensors stay in the reference's verified cache."""

    def __init__(self, checkpoint, device="cpu", batch_size=1):
        if device not in ("cpu", "cuda"):
            raise ValueError("Choose device='cpu' or device='cuda'")
        if (
            not isinstance(batch_size, (int, np.integer))
            or isinstance(batch_size, bool)
            or batch_size < 1
        ):
            raise ValueError("batch_size must be a positive integer")
        if (
            not isinstance(checkpoint, (str, os.PathLike))
            or not Path(checkpoint).is_file()
        ):
            raise ValueError(
                "Supply a local path to the pinned step-075000.pth checkpoint"
            )
        if device == "cuda":
            if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
                raise RuntimeError(
                    "Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting Python"
                )
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA requested but unavailable in this PyTorch environment"
                )
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        try:
            source = ref._load(Path(checkpoint).resolve())
        except (OSError, ValueError) as exc:
            raise ValueError(
                f"Check the pinned checkpoint and layout.json: {exc}"
            ) from exc
        if len(source) != 264 or any(
            t.device.type != "cpu" or t.dtype != torch.float32 for t in source.values()
        ):
            raise RuntimeError("Unexpected layout or modified reference CPU cache")
        self.device = device
        self.batch_size = int(batch_size)
        self._weights = (
            source if device == "cpu" else {k: t.to(device) for k, t in source.items()}
        )

    @torch.inference_mode()
    def logits(self, x, views=VIEWS):
        """Return [N,len(views),128,128] logits in the input coordinates.

        IDs 0..3 turn counterclockwise by 0, 180, 90, 270 degrees respectively.
        IDs 4..7 reverse columns first, then apply the same turns. Depth never
        changes. View 0 matches score(d4=False). The float64 mean of all views
        in reference order (0,2,1,3,4,6,5,7), cast to float32, corresponds to
        score(d4=True). Apply sigmoid per view instead for probability pooling.
        """
        ids = _views(views)
        if (
            not isinstance(x, np.ndarray)
            or x.dtype != np.uint8
            or x.ndim != 4
            or x.shape[1:] != (21, 128, 128)
            or not len(x)
        ):
            raise ValueError("Expected nonempty uint8 [N,21,128,128]")
        src = x[:, 2:19]
        blank = np.flatnonzero(~np.any(src, axis=(1, 2, 3)))
        if blank.size:
            raise ValueError(
                f"Blank input at index {blank[0]} on zero-based planes 2 through 18"
            )
        out = np.empty((len(x), len(ids), 128, 128), np.float32)
        with torch.autocast(device_type=self.device, enabled=False):
            for start in range(0, len(x), self.batch_size):
                rows = slice(start, start + self.batch_size)
                host = np.stack([ref.normalize17(patch) for patch in src[rows]])
                batch = torch.from_numpy(host[:, None]).to(self.device)
                for column, view in enumerate(ids):
                    turns = TURNS[view % 4]
                    a = batch.flip(-1) if view >= 4 else batch
                    a = torch.rot90(a, turns, (-2, -1)).contiguous()
                    y = ref._forward(a, self._weights)
                    back = torch.rot90(y, -turns, (-2, -1))
                    if view >= 4:
                        back = back.flip(-1)
                    out[rows, column] = back.cpu().numpy()
                if not np.isfinite(out[rows]).all():
                    raise ValueError(
                        f"Nonfinite detector logits in batch starting at index {start}"
                    )
        return out
