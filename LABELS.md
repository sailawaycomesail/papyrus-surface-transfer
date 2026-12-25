# Use the PHerc0139 annotations on the December CT

For the separate aligned 7,020 × 7,220 w016 annotation canvas, use [the pooled-grid transfer](CROSS.md). The five native cases below use a different rendering convention.

For a ready-made evaluation set, [download 59 separate patches](INK_TRANSFER.md) with matched source and December CT, labels and convolutional model scores. Keep these test locations out of any training data extracted from the larger canvases below.

**Use the [five label-compatible grids and masks](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.0.0/results/labels/PHerc0139-native-UV-on-20261223220525.zip) for supervised work.** Each geometry preserves the UV pixels of the 18 September annotations. The [94-grid release](USAGE.md) uses current geometries, including five replacements whose dimensions differ. These five historical versions describe the same segments.

The [archive manifest](results/labels/manifest.json) pairs each TIFXYZ with one lossless, single-channel PNG. Read the raw integer values. Most image viewers display the two supervised classes as nearly identical shades of black.

| Code | Meaning | Pixel count |
|---|---|---:|
| 0 | Supervised background | 3,108,641 |
| 1 | Supervised ink | 1,914,370 |
| 255 | Ignore | All remaining pixels |

The archive preserves all **5,023,011 supervised pixels** in their native locations. The source includes 99,289 additional ink marks outside the supervision mask. Those pixels stay ignored. The labels were made on the source volume. No one has independently verified the transferred labels against the new volume.

## Find one marked pixel in the target volume

Run from a checkout with the [Python environment](USAGE.md) installed. This query reads the local ZIP without extracting any files.

```sh
python label_bundle.py point 20250831000000 768 6670
```

The first two numbers after the segment ID are **row, column**, zero-based. This returns code 1 at approximately XYZ **(2036.410, 3132.275, 3203.448)** on volume `20261223220525`. This is the centre of the interpolated surface, before applying the offset of a particular rendering layer. The query rejects ignored or out-of-range pixels.

We applied the selected PHerc0139 warp to the historical control points and checked TIFF readback. Pixel centres are at `((row + 0.5) / 20, (col + 0.5) / 20)` on the grid. Bilinear interpolation needs four valid corners. The last 20 rows and columns have no complete enclosing cell. In both reconstructions we require 12 voxels of boundary clearance and edges at most 27 voxels long. We also check that each corner normal has positive dot product with the cell's first normal. This screen catches discontinuities and degenerate cells. It cannot distinguish adjacent sheets or guarantee the correct material. See the [native pixel convention test](INK.md) and [source hashes](results/ink/inputs.json).

## Try another detector offline

The [paired crops](results/paired/) provide 40 disjoint examples, eight from each segment. Each file contains all five versions of the same eight patches, including the source, and the two original label channels. To download only one fold, choose [w040](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.0.0/results/paired/20250831000000.npz), [w041](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.0.0/results/paired/20260108000000.npz), [w044](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.0.0/results/paired/20260115000000.npz), [w039](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.0.0/results/paired/20260302000000.npz) or [w035](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.0.0/results/paired/20260317000000.npz).

```python
import numpy as np
with np.load("results/paired/20250831000000.npz", allow_pickle=False) as fold:
    x = fold["smooth"]                       # uint8, 8 × 21 × 128 × 128
    y = np.where(fold["supervision"], fold["ink"], 255).astype("uint8")
    origins = 128 * fold["tile_rc"]           # top left in native UV pixels
    print(x.shape, (y == 1).sum(), origins[0])
```

The stack axes are tile, depth, row and column. Stack keys are `native`, `identity`, `axial`, `affine` and `smooth`. Use **one whole segment per validation fold**. Never put two renderings of the same tissue into different splits. The sample was chosen for label coverage and spatial separation. Its ink prevalence is specific to these tiles. Each file includes the source paths, changes, credits and license in `meta_json`. [Checksums](results/paired/sha256.json) and the [tile audit](results/ink/audit.json) cover the files and decoded arrays.

## Can a frozen model reproduce its original scores?

As a secondary diagnostic we took each segment's original ridge model, trained only on the other four segments' native crops. We held those weights fixed while swapping CT inputs on the held-out segment. We measured Pearson correlation between native and transferred score maps on supervised pixels within each tile, then took the median across tiles. The absolute score change is averaged across supervised pixels. Scores are uncalibrated. The AP and ROC columns below pool all 523,928 supervised pixels, so they differ from the [primary experiment](INK.md) that retrains each method and averages metrics across segments.

| Input | Median score correlation | Absolute change | Pooled AP | Pooled ROC AUC |
|---|---:|---:|---:|---:|
| Source | 1.000 | 0.000 | 0.359 | 0.506 |
| Unchanged coordinates | 0.301 | 0.135 | 0.350 | 0.495 |
| Axial | 0.827 | 0.079 | 0.355 | 0.506 |
| Affine | 0.765 | 0.096 | 0.343 | 0.493 |
| Smooth | 0.864 | 0.075 | 0.356 | 0.509 |

The smooth transfer best preserves this model's scores. The native model itself barely separates the classes. Similar scores can mean similar mistakes. **Neither test establishes better ink detection.** [All folds and tiles](results/paired/fixed.json) are included.

```sh
# Verify all paired arrays, rerun frozen inference, compare pooled metrics offline
OPENBLAS_NUM_THREADS=1 python paired.py

# Rebuild the full UV package from the original public objects
python label_bundle.py build

# After rebuilding the 40-tile cache as described in INK.md
OPENBLAS_NUM_THREADS=1 python paired.py --build --save
```

Use and redistribution of the scan derivatives are subject to [CC BY-NC 4.0 and the source attribution](DATA.md).
