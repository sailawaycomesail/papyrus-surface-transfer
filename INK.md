# Does better surface alignment help ink prediction?

This is the original 40-tile pilot. For the later cross-resolution workflow, see [w016 with a public detector](CROSS.md). The [59-patch follow-up](INK_TRANSFER.md) holds the network fixed while changing CT inputs on separate regions. It includes a [new evaluation split](INK_SELECTION.md), model weights and an offline viewer.

On five PHerc0139 segments, **smooth registration improved CT texture agreement on all 40 tiles. The ink classifier showed no corresponding gain.** Its average precision, averaged over the five held-out segments, fell from 0.391 at the original coordinates to 0.369 after the smooth warp. The experiment provides a reproducible way to test a stronger detector on exactly the same annotations.

| Input to the detector | Median CT correlation | Tiles above unchanged XYZ | Mean segment AP | Mean segment ROC AUC |
|---|---:|---:|---:|---:|
| Original published CT layers | Reference | — | 0.371 | 0.516 |
| December CT at unchanged XYZ | 0.290 | — | 0.391 | 0.544 |
| December CT with axial scaling and translation | 0.879 | 40/40 | 0.366 | 0.514 |
| December CT with affine registration | 0.806 | 38/40 | 0.370 | 0.523 |
| December CT with smooth registration | 0.914 | 40/40 | 0.369 | 0.521 |

The classifier had weak discrimination even on the original published CT layers. Mean ink prevalence across segments was 0.357. A constant score gives that same mean average precision (AP) and a receiver operating characteristic area under the curve (ROC AUC) of 0.5. The smooth warp beat unchanged XYZ on AP in two of five segments. Estimates are sensitive to the small number of surfaces and clustered labels. These results do not establish a preferred geometry for ink detection or demonstrate recovered writing.

![Original and transferred CT, supplied labels, and scores from held-out ink models](results/ink/comparison.png)

## Try a real tile offline

Run from the project directory with the [existing Python environment](USAGE.md#install). [example.npz](results/ink/example.npz) contains all five 21 × 128 × 128 uint8 stacks for the same region, the supplied labels, supervision, tile coordinates and a conservative XYZ bounding box. This example runs the saved model fitted on the other four segments.

```python
import numpy as np
from ink_eval import score

with np.load("results/ink/example.npz", allow_pickle=False) as tile:
    stack = tile["smooth"]
    usable = tile["supervision"]
    labels = tile["ink"][usable]
    ranks = score(stack, "smooth", str(tile["segment"]))[usable]
    print(stack.shape, labels.size, labels.sum())  # (21, 128, 128) 16384 4359
```

Higher rank scores indicate a stronger prediction. The scores can fall outside the unit interval. To re-score the entire held-out archive and regenerate the comparison figure without downloading any data, run the commands below.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest -v test_ink
python ink_eval.py --check
python ink_figure.py
```

## Load a supervised tile from public CT

```python
from ink import Segment

segment = Segment("20250831000000")
tile = segment.load((6, 52), methods=("identity", "axial", "affine", "smooth"))
x = tile["affine"]                 # depth, row, column
supervision = tile["supervision"]  # Boolean mask for training and evaluation
y = tile["ink"]                    # Boolean ink annotation
print(x.shape, y[supervision].sum())
```

The tile index is zero-based. Tile (6, 52) begins at pixel (768, 6656) in row, column order. A valid tile needs complete geometry, including the control points used for interpolation. Use `segment.candidates()` to list tiles with at least half their pixels supervised. Methods default to all five inputs, including the published `native` reference pinned for the 40 test tiles. For other valid tiles, specify one or more of the four methods in the example above. Never treat an unsupervised pixel as a negative annotation.

## Resolve the correct label geometry

The [public catalog](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/metadata.min.json) identifies five label sets from 18 September 2026 marked native to PHerc0139 volume `20250728140407`. All use the older 9.362 µm TIFXYZ grids. **The later `-t2` replacements have different UV dimensions.** Resizing the labels to fit those grids would change their geometry. The loader checks the actual historical grids, the two label arrays and the original 28-layer surface volumes against one another.

| Segment | Wrap | Historical grid | Native label canvas | Replacement grid | Supervised pixels in test tiles |
|---|---|---:|---:|---:|---:|
| 20250831000000 | w040 | 320 × 399 | 6,400 × 7,980 | 311 × 388 | 115,881 |
| 20260108000000 | w041 | 310 × 401 | 6,200 × 8,020 | 301 × 390 | 112,439 |
| 20260115000000 | w044 | 302 × 408 | 6,040 × 8,160 | 294 × 397 | 104,777 |
| 20260302000000 | w039 | 428 × 386 | 8,560 × 7,720 | 416 × 375 | 100,273 |
| 20260317000000 | w035 | 291 × 262 | 5,820 × 5,240 | 283 × 255 | 90,558 |

Dimensions are rows × columns. Each historical control lattice has scale 0.05 in both directions. The level-0 ink and supervision arrays are exactly 20 times the grid dimensions. Their metadata identifies plane 14 in the original 28-layer reference. The five full canvases contain 2,013,659 marked ink pixels, including 99,289 outside supervision. Only the intersection with supervision counts as positive.

**Pixel alignment check.** A matching shape alone leaves the pixel origin ambiguous. We compared independent samples from the old 3D CT with the archived surface render at the first selected tile per segment. Sampling UV pixel centres at `(row + 0.5, column + 0.5) / 20` reproduced the archived stacks with normalized cross-correlation (NCC) from 0.9965 to 0.9986, versus 0.9771 to 0.9867 at integer corners. Every peak in a ±4-pixel translation check was at zero shift. These source-only checks established the rendering convention before fitting the classifiers. They cannot verify the correctness of the supplied ink annotations.

**Sampling.** Transform historical control points to volume `20261223220525`, interpolate bilinearly in UV and compute the normalized cross product of the row and column tangents in that order. Sample trilinearly along this normal at layer indices 4 through 24, with offset `layer − 13.5` in voxels. Round to uint8. The axial baseline fits one Z scale, one Z shift and two lateral translations. The affine and [smooth warp](REFINEMENT.md) use the same accepted registration landmarks. The CT metric is zero-mean NCC over each complete 21-plane stack against the corresponding archived native layers.

## Hold out entire segments

1. Consider non-overlapping 128 × 128 tiles with at least 50% supervision and complete, continuous local geometry. Traverse segments in identifier order, selecting one tile per pass. Start with maximal supervision. On later passes maximize distance in UV from the closest selected tile in that segment. Break ties by supervision count and then row-major order. Selection uses no ink class values, CT scores or predictions.
2. Enclose all four mappings in a common XYZ box per tile. Expand each bound by 12 voxels for the depth stack and interpolation. Reject a tile unless its box is separated from every prior box by more than 12 voxels on at least one axis. The smallest observed gap was 40 voxels. Every box was at least 226.5 voxels from a source landmark used to fit the registration.
3. Hold out all eight selected tiles of one segment at a time. Train a separate ridge ranker for every method and split. The 168 features comprise each of 21 intensities, in-plane Gaussian means and standard deviations at scales 2, 6 and 12 pixels, and absolute depth gradients smoothed at scale 6. Filtering stays within each tile. Train on supervised pixels at positions `[2::4, 2::4]`, with training-only standardization, an intercept and an L2 penalty of 0.05 on mean squared loss.
4. Score every supervised pixel in the held-out segment. Pool its predictions for AP and ROC AUC, then average the five segment scores equally. Equal scores enter one precision-recall step and receive half credit for ROC ties. The [full report](results/ink/scores.json) also provides pooled metrics and a separate within-tile analysis. Four all-negative tiles remain in their segment and pooled evaluations. Their individual AP and AUC are undefined.

The 40 test tiles contribute **523,928 supervised pixels, including 187,813 positives**. Nearby pixels are correlated, and all segments belong to one scroll. The [Vesuvius Challenge label guide](https://scrollprize.org/data/datasets/ink-labels-README.md) describes hand annotation and iterative pseudo-labeling for scrolls, where infrared ground truth is unavailable. Treat this as agreement with the released masks. Neither statistical independence of pixels nor independence of earlier label-generation models is assumed.

## Rebuild from source

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python ink.py
python ink_eval.py
python ink_figure.py
python ink.py --example results/ink/example.npz
python ink_eval.py --check
```

The rebuild uses the included registration report and public HTTP objects. In the reference run the CT cache occupied about 180 MiB and the extracted tiles about 67 MiB. Allow about 350 MiB for both caches and intermediate data. Override `SCROLL_CACHE` for 3D scans and `INK_CACHE` for labels, grids, surface layers and sampled tiles. The four target stacks are created directly from the new CT. No GPU or pretrained model is needed.

- [inputs.json](results/ink/inputs.json) pins source paths, metadata, label shards, grid files, native layer chunks and tile boxes. The [audit](results/ink/audit.json) records source comparisons, exact counts, correlations and SHA-256 digests of the rendered arrays.
- [heldout.npz](results/ink/heldout.npz) stores the five score arrays in tile order. In its `labels` array, 0 is supervised background, 1 is supervised ink and 255 means excluded. Scores outside supervision are zero-filled. The `*_display` arrays store sums of three central layers for the five example views.
- [models.json](results/ink/models.json) gives the 25 fitted models, with train-time scaling folded into the weights and bias. Each model key names its held-out segment.

The CT, annotations, historical grids, archived renders and derived research outputs use [Vesuvius Challenge data](https://scrollprize.org/data) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [DATA.md](DATA.md) for full attribution. The original loader, scoring code and tests use the project software license.
