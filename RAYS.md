# Follow a curved sheet through CT depth

A grid can sit on the papyrus at its center and still give a distorted stack. When neighboring directions converge, moving outward even a few voxels can reverse their local ordering. The renderer checks for that failure, adjusts directions near the affected cells and masks the rays it cannot clear. **The traced surface stays in place.**

[Five December examples · 3.44 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.9.0/results/rays/examples.zip) · [Offline geometry atlas · 9.62 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.9.0/results/rays/atlas.html) · [Seven March fields · 30.7 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.9.0/results/rays/fine.html) · [Study and replay](RAY_METHODS.md)

## Try a real field

1. Unpack the five examples. In `PHerc0139`, open `plane10.tif` and `valid.tif`. Inspect the horizontal and vertical gaps. Each black pixel of the mask excludes a whole depth profile. A black CT value by itself can be real.
2. Open the matching `.tifxyz` on December volume `20261223220525` in Villa. The stored vertices are the surface at zero. The nearest sampled plane is 1.1995 µm along the positive direction. Use `stack.tif` and `normal.tif` for the exact rendered depths. [See how Villa interpolates next to holes](RAY_VILLA.md).
3. Save the [atlas](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.9.0/results/rays/atlas.html) and open it locally. It starts on the same field at row 1280, column 2336. Inspect movement and masks for all four methods. Select another field to get a render command. The [atlas guide](RAY_ATLAS.md) also points to a reversal that occurs between recorded planes.

![Five selected CT fields comparing original, locally corrected and wider tangents with identical depth tests, and their corresponding scanner XY sections](results/rays/sections.png)

These examples deliberately show the largest reduction in reversed cells on each scroll. The displayed image is always plane 10. Orange shows where a full 21-plane profile fails the geometry test. The source surface in green is shared by all three methods. It is the intersection of the triangulated zero surface with a single raw axial slice, including positions excluded for depth sampling. One cross-section cannot rule out sheet jumps elsewhere.

## Choose a direction rule

| For this use | Try | Tradeoff in 279 fields |
|---|---|---|
| Stay close to the original rays | `guard`, the default | Moved 17.0% of rays, by at most one voxel at the farthest plane. Masked 8,938 pixels. |
| Keep the most area under this test | `wide` | Left the fewest reversed cells and masked 2,792 pixels. Moved 66.4% of rays by up to 4.86 voxels. |
| Use a smoothed direction field throughout | `smooth` | Moved every ray. Peak movement was 3.89 voxels. Masked 6,378 pixels. |
| Retain one-pixel tangents | `native` | No adjustment. Masked 89,541 pixels using the same safety test. |

A wider tangent is a useful, simple alternative. In the five illustrated fields it produced the largest accepted area or tied for it. The local rule disturbed the original CT less on rays that passed all three tests. Neither measure identifies the most accurate image. The [complete results](RAY_METHODS.md) include all methods, new failures and unsupported locations.

## Render a different December patch

[Install from the repository root](USAGE.md#install). No GPU or scan login is required. The first two commands read only the released grid, support mask and plan. Inspect `chunks_zyx` before downloading. Each entry identifies one 64³ CT block. Compressed and index reads depend on the scan layout.

```sh
python ray_render.py --list
python ray_render.py PHerc0139 20260422000000 1280 2336 --check
python ray_render.py PHerc0139 20260422000000 1280 2336 ../local --fetch
python ray_render.py PHerc0139 20260422000000 1280 2336 ../wider --method wide --fetch
python ray_render.py PHerc0139 20260422000000 1280 2336 ../repeat --cache-only
```

Use a new output directory each time. `--fetch` permits missing public scan reads. `--cache-only` prohibits downloads. Set `SCROLL_CACHE` to a writable cache directory to control where CT objects are stored. Up to four workers are allowed. The default is two.

The first two arguments identify a grid in the [selected transfers](USAGE.md#download-a-scroll). Supply an integer **row then column** on its physical-pitch canvas. Arbitrary origins work when the 128 × 128 crop and its 14-pixel halo fit within supported cells. The nominal 9.596 µm step is a grid-level calibration. Local spacing varies. Do not substitute indices from the old UV raster, another scan or the March tool. The [plan](results/rays/plan.json) holds each step and study address. In control-grid units the center is `(origin_rc + local_rc + 0.5) * step_rc`.

Read the exported CT on common support when comparing methods.

```python
from pathlib import Path
import numpy as np
import tifffile

def load(folder):
    path = Path(folder)
    return (tifffile.imread(path / "stack.tif"),
            tifffile.imread(path / "valid.tif").astype(bool))

a, va = load("../local")
b, vb = load("../wider")
both = va & vb
print("common rays", both.sum(), "newly usable with wide", (vb & ~va).sum())
if both.any():
    print("mean absolute change", np.abs(a[:, both].astype(float) - b[:, both]).mean())
```

The TIFF pages are ordered by increasing signed depth, from −94.7605 to +97.1595 µm. `xyz.tif` and `normal.tif` each have three float32 pages in X, Y, Z order. `quad_ok.tif` marks accepted internal cells. `valid.tif` also accounts for cells just outside the crop. A mask value of one means the geometry passed. It cannot certify signal or ink. The [metadata](ray_render.py) include the inputs, geometry measures, depth list and decoded scan hashes.

## Inspect a second acquisition

Save the [March viewer](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.9.0/results/rays/fine.html) and open it offline. It compares the supplied layers with dense CT sampled through the original PHerc0814 grids. The depth range here is ±23.99 µm. Plane 10 is at zero. Six fields have four times as many samples along each axis. The control has the same sampling density on both sides.

* **Inspect a restored ray** takes you to a masked location. In native mode the two views share dense sampling positions, so changes come from direction and support.
* **Save guarded field** exports all 21 planes, the surface, geometry, masks and Villa grid. Display settings have no effect on the arrays.
* For other locations, see [the fine renderer](RAY_FINE.md). To apply the direction rule to your own position and normal arrays, see [the standalone NumPy and SciPy implementation](RAY_GUARD.md).

All CT, surface and image derivatives retain [Vesuvius Challenge contributor credit and CC BY-NC 4.0 terms](DATA.md). OpenAI Codex agents performed the work. No new transcription or independent human reading is claimed.
