# Check the earlier isolated predictions

Compare the 40 previously monitored 128-square tiles only. The original smooth predictions use eight-way logit averaging. Apply CPU float32 sigmoid to the earlier logits before comparing with the new isolated probabilities. The new predictions use the same averaging convention and freshly sampled inputs. Counts below use exact float32 inequality.

| Region | Changed of common supported scores | Maximum absolute change | Changed of supervised scores | Maximum supervised change | Changed CT values, 21 planes | Changed CT values, middle 17 |
|---|---:|---:|---:|---:|---:|---:|
| w016 left | 160,911 / 180,224 | 0.01326308 | 75,170 / 90,367 | 0.00244373 | 5,022 | 3,739 |
| w016 right | 193,725 / 196,608 | 0.00210279 | 86,604 / 87,779 | 0.00054136 | 5,566 | 4,151 |
| 46527 | 255,763 / 255,910 | 0.00401181 | 160,947 / 161,051 | 0.00366375 | 19,947 | 13,839 |

All 339,197 supervised centers are present in both runs. The 46527 support count rises from 255,910 to 255,920. The ten extra positions are outside supervision. Comparing pooled AP after sigmoid, w016 moves from 0.71726409 to 0.71729389 and 46527 from 0.77687583 to 0.77692177. The original raw-logit values were 0.71726411 and 0.77687586. Float32 sigmoid can create additional ties.

Every changed CT value is on the outermost row or column of an original window. The earlier renderer took one-sided derivatives at window boundaries. The new renderer uses neighboring surface points across boundaries. On common support, surface centers agree to within 2.73 × 10⁻¹² voxel per component. Every ray with a changed CT sample has a changed normal. All ten additional supported 46527 points gain a usable tangent from the neighbor. Context influences normalization and inference throughout the patch. The only unchanged 17-plane input reproduced its entire probability map exactly.

To reproduce the table from the release root, use the CPU environment. Set `D4_RUN` to the eight-symmetry replay directory and `W016_LABELS` and `REPLICA_LABELS` to the private local label NPZ files. The code prints counts and maxima only.

```python
from pathlib import Path
import os
import numpy as np
import torch

torch.set_num_threads(1)
for case, source, tiles, labels, names in [
    ("w016", "cross", "stacks", "W016_LABELS", ["w016-left", "w016-right"]),
    ("46527", "replica", "validation", "REPLICA_LABELS", ["46527-known"]),
]:
    root = Path("results") / source
    with np.load(root / "scores.npz") as z:
        rc = z["origin_rc"]
        old = torch.from_numpy(z["smooth"]).sigmoid().numpy()
    with np.load(root / (tiles + ".npz")) as z:
        assert np.array_equal(rc, z["origin_rc"])
        x = z["smooth"]
        ok = z["support"] if "support" in z else np.ones(old.shape, bool)
    with np.load(os.environ[labels]) as z:
        assert np.array_equal(rc, z["origin_rc"])
        supervised = z["truth"] >= 0
    visits = np.zeros(len(rc), int)
    for name in names:
        f = Path(os.environ["D4_RUN"]) / name
        start = np.load(f / "top.npy")
        stack = np.load(f / "stack.npy", mmap_mode="r")
        with np.load(f / "maps.npz") as z:
            isolated = z["isolated"]
        changes, labeled = [], []
        ct21 = ct17 = 0
        for k, (r, c) in enumerate(rc - start - 64):
            if min(r, c) < 0 or r+128 > len(isolated) or c+128 > isolated.shape[1]:
                continue
            visits[k] += 1
            field = isolated[r:r+128, c:c+128]
            shared = ok[k] & np.isfinite(field)
            assert not np.any(supervised[k] & ~shared)
            delta = np.abs(old[k].astype(float) - field)
            changes.extend(delta[shared])
            labeled.extend(delta[supervised[k]])
            diff = x[k] != stack[:, r+64:r+192, c+64:c+192]
            assert not diff[:, 1:-1, 1:-1].any()
            ct21 += np.count_nonzero(diff)
            ct17 += np.count_nonzero(diff[2:19])
        print(name, [(np.count_nonzero(v), len(v), max(v)) for v in (changes, labeled)], ct21, ct17)
    assert (visits == 1).all()
```
