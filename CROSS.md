# Use the w016 ink coordinates on the December CT

A point in the published PHerc0139 w016 annotations does not identify the same point in a standard December render. Even the canvas sizes differ. This download puts the traced sheet into December volume **20261223220525** and keeps the original **7,020 × 7,220** annotation coordinates. If you have the w016 labels, you can look up a pixel without resizing the mask, copying UV indices between unrelated grids or fitting another registration.

[Download the Villa grid · 15.9 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.3.0/results/cross/w016.zip) · [Offline comparison · 8.0 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.3.0/results/cross/inspect.html) · [Six matched inputs · 38.9 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.3.0/results/cross/stacks.npz) · [Detector outputs · 7.4 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.3.0/results/cross/scores.npz)

**What changed for the detector?** On the published online validation region, moving the sampling coordinates raised ink average precision from **0.613 to 0.717**. A simple axial correction reached **0.716**. The smooth model recovered more similar CT texture across the surface, with little evidence of a ranking advantage over axial for ink. The model developers monitored this region during training. This is one surface, with no claim of a new reading or generalization to other scrolls.

## Open a patch

1. Unzip the grid. Open `PHerc0139-w016-20261223220525.tifxyz` on the 9.362 µm **December** volume, without another transform. The scale is 0.2 on both axes. Keep the original mask at its published size.
2. Save the HTML comparison locally and open it in a browser. If you see HTML source, use **Save link as** or open `results/cross/inspect.html` in the [release](USAGE.md#install). The CT survey lets you turn the trace off to check the underlying sheet. **Ink scores** lets you choose any three inputs for the same tile.
3. To export a stack, use the [project environment](USAGE.md#install) from the repository root. The first command unpacks the bundled grid into its default location. Skip it if you already unpacked there. The second fetches only the necessary CT chunks and writes a 21-plane uint8 TIFF in depth, row, column order.

```sh
python cross_bundle.py unpack
python cross_render.py patch 4992 1792 w016-example.tif
```

The two integers are the zero-based top row and left column on the pooled canvas. Use `--grid PATH` for an extracted grid elsewhere. The default side is 128 pixels. Use `--size` for a square from 2 to 512. A window that touches a hole, lacks a complete interpolation cell or has a control edge longer than eight voxels is refused. The TIFF command requires a new file. The default example was checked pixel for pixel against the smooth view in the archive.

![First, middle and last survey sites with the same UV image and a marked XY slice on the previous scan, unchanged December coordinates and corrected December coordinates](results/cross/surface.png)

**Start with site 1 if you are checking failure modes.** Its correlation fell from 0.605 to 0.584, while the axial model reached 0.841. At site 28 it rose from 0.196 to 0.972. Each XY section spans 81 voxels around its own mapped center. The line intersects a triangulation of the local controls with that plane. It approximates the bilinear surface used for sampling. Inspect the sheet locally before reusing a crop.

## Check the coordinates

The original segment is `20250108000004-w029_2025010827`. The aligned dataset calls it **w016**. The high-resolution mesh, its later coarse version and the other [native annotation grids](LABELS.md) have different UV conventions.

- Start with the [2.399 µm grid](results/cross/sources.json) on volume 20260102150214, a separate acquisition. Apply the published [revision 2 calibration](CROSS_GEOMETRY.md), including nonlinear correction, to reach 9.362 µm volume 20250728140407. This calibration already accounts for the scale change.
- Apply the existing [smooth correction](REFINEMENT.md) from that previous volume to its December reconstruction. Preserve the 1,404 × 1,444 lattice and the 313,824 missing vertices. **All 1,713,552 valid vertices** survived both steps. The same segment is represented elsewhere at lower resolution. This adds a coordinate mapping for its annotations, with no increase in the count of distinct traced sheets.
- One pooled UV step equals four fine pixels. Evaluate the grid at `((row + 0.5) / 5, (column + 0.5) / 5)`. Use the cross product of row and column tangents for depth. The reference averages source planes 13–96 in groups of four at XY pyramid level 2. The coarse CT samples each group once at its physical midpoint, so plane 10 is offset by +0.5 **fine** voxel from the surface. This preserves the sampling phase. Different acquisition, reconstruction, interpolation and averaging still affect intensities.

[Villa’s native reader](results/cross/native.json) agreed on all coordinates and holes. For 147,456 pooled pixel centers across nine patches, the maximum discrepancy was 0.00108 voxel. The [calibration check](results/cross/geometry.json) and [reader check](cross_native.py) test implementation consistency. Neither independently identifies a sheet.

## Does the transfer preserve texture across the surface?

The [fixed survey](results/cross/survey.json) used one eligible 128 × 128 crop nearest the middle of each of 64 spatial strata, skipping incomplete cells and previously sampled regions. Ten strata had no eligible crop. The other 54 sites share no recorded 64³ CT chunk position with prior local measurements, the 23 validation tiles or one another. We evaluated every chosen site. The table reports median Pearson correlation of all 21 planes together.

| Input | Against previous CT | Against pooled high-resolution source | Higher than unchanged against previous CT |
|---|---:|---:|---:|
| Pooled source | 0.944 | 1.000 | 54 / 54 |
| Previous CT | 1.000 | 0.944 | 54 / 54 |
| December, unchanged | 0.254 | 0.238 | Reference |
| December, axial | 0.898 | 0.907 | 54 / 54 |
| December, affine | 0.817 | 0.833 | 51 / 54 |
| December, smooth | **0.938** | **0.942** | **53 / 54** |

Smooth outperformed axial on 42 of 54 sites against previous CT. Reversing the smooth stack in depth dropped its median correlation with the pooled source to 0.007. These are automatic texture checks on a limited sample of one surface. [See all comparisons and hashes](results/cross/survey-results.json).

## How well does the detector follow the annotations?

We fixed [one ScrollPrize detector](CROSS_MODEL.md), seed 42 at step 75,000, and changed only the CT input. All six views use the same center 17 planes, patch normalization and eight-way average of aligned logits. The model scored the 23 patches separately. Edge discontinuities are possible. This differs from Villa's overlapping whole-surface inference.

![All 23 separately scored patch predictions assembled at their original positions in two regions, using one display scale across six CT inputs](results/cross/detector.png)

Each column displays the same two UV neighborhoods. The score images cover the entire crop. We evaluated only the **178,146** annotated validation pixels, including **41,253** marked ink. Higher scores rank as more likely ink. Average precision (AP) and area under the ROC curve pool those pixels. The within-tile column averages ROC area on the 12 tiles containing both classes. The final column shifts the score map 64 pixels in both axes with wraparound as a location control.

| Input | AP | ROC area | Within-tile ROC area | Shifted AP |
|---|---:|---:|---:|---:|
| Pooled source | 0.716 | 0.884 | 0.854 | 0.202 |
| Previous CT | 0.735 | 0.900 | 0.857 | 0.203 |
| December, unchanged | 0.613 | 0.818 | 0.774 | 0.231 |
| December, axial | 0.716 | 0.892 | 0.864 | 0.203 |
| December, affine | 0.693 | 0.874 | 0.870 | 0.195 |
| December, smooth | 0.717 | 0.887 | 0.847 | 0.194 |

The smooth transfer recovered much of the detector's agreement lost at unchanged coordinates. It stayed below the previous CT on AP. The earlier [59-patch experiment](INK_TRANSFER.md) used newly trained, weaker models on other segments and found mixed results. Neither experiment establishes that this correction improves ink detection generally.

### How sensitive is the comparison?

| Validation subset | Pixels | Unchanged AP | Axial AP | Smooth AP |
|---|---:|---:|---:|---:|
| Entire published mask | 178,146 | 0.613 | 0.716 | 0.717 |
| At least 128 pixels from training supervision | 56,085 | 0.573 | 0.717 | 0.736 |
| Ten tiles with no pre-run CT overlap | 89,373 | 0.686 | 0.849 | 0.820 |
| Both restrictions | 15,209 | 0.696 | 0.818 | 0.833 |
| Left neighborhood | 90,367 | 0.513 | 0.632 | 0.633 |
| Right neighborhood | 87,779 | 0.740 | 0.827 | 0.820 |

We used Chebyshev distance on the UV canvas. The 23 sites touched 289 distinct CT chunk positions, 15 of which had appeared in prior local measurements. The ten sites without prior overlap still share context with adjacent tiles in this run. The subsets overlap, and the smallest includes only two two-class tiles. The public validation mask was monitored during model development. These measurements describe a known case.

A [second ranking implementation](CROSS_SENSITIVITY.md) reproduced the 72 pooled records and 1,656 tile records, including controls. In a post hoc check, the smooth AP gain over unchanged coordinates remained positive after omitting any one tile. Its small advantage over axial reversed in 6 of 23 omissions. Axial also had higher pooled ROC area. [Full metrics](results/cross/results.json) · [Omission checks](results/cross/sensitivity.json) · [Site footprints](results/cross/plan.json).

## Reproduce the work

The [local protocol commit](https://github.com/sailawaycomesail/papyrus-surface-transfer/commit/1aee7788b1a0fc672fd9cc906a1e11a4e3782999) fixed the [study](results/cross/protocol.json), [locations](results/cross/origins.json), scoring and [input hashes](results/cross/freeze.json) before the new CT windows were read. The commit was published with the results. The original annotations and their counts were already known.

**Explore offline.** With the [project environment](USAGE.md#install), open the HTML directly or run these checks. They use the released arrays without fetching the annotations or the detector.

```sh
python cross_view.py --verify
python cross_figure.py --verify
python -m unittest -v test_cross_surface
```

The following example selects the same origin as the TIFF command. Every stack has axes depth, row, column. The detector archive contains uncalibrated float32 logits in tile, row, column order.

```python
import numpy as np

with np.load("results/cross/stacks.npz", allow_pickle=False) as data:
    i = data["origin_rc"].tolist().index([4992, 1792])
    source = data["pooled"][i]
    december = data["smooth"][i]
    assert source.shape == december.shape == (21, 128, 128)
```

**Recheck the labels and AP.** Obtain the original annotations using [the label instructions](W016_LABELS.md). The following uses a new cache directory. The masks stay local.

```sh
cache="$HOME/.cache/pherc0139-w016"
python cross_labels.py "$cache" --fetch --write "$cache/local-labels.npz"
python cross_benchmark.py "$cache/local-labels.npz"
python cross_sensitivity.py "$cache/local-labels.npz" --check results/cross/sensitivity.json
```

**Run the detector.** Use the [separate CPU environment](INK_TRANSFER.md#reproduce-or-compare-a-new-detector) and set `INK_REFERENCE_CHECKPOINT` as shown in the [model guide](CROSS_MODEL.md). The replay compares all 138 logit maps with the archive at absolute tolerance 0.0001. The two CPU runs on the reference machine matched exactly.

```sh
.ink-env/bin/python cross_predict.py "$INK_REFERENCE_CHECKPOINT" my-scores.npz
```

**Rebuild the geometry and CT.** From a clean checkout, choose new output paths. The 2.399 µm grid and transforms come from the [pinned sources](results/cross/sources.json). The planning code also fetches earlier historical grids to check exclusion zones. The scan and layer cache used about 590 MiB here. [Build the optional Villa bridge](DEMO.md#native-villa-compatibility) to repeat the last check after unpacking the supplied grid.

```sh
python cross_geometry_check.py --fetch
python cross_surface.py rebuilt.tifxyz
python cross_render.py stacks my-stacks.npz
python cross_survey.py --measure my-survey.npz
python cross_bundle.py unpack
python cross_native.py /path/to/demo-villa
```

Credits and scan terms are in [DATA.md](DATA.md). The [annotation source](W016_LABELS.md) and [model](CROSS_MODEL.md) are separate downloads. OpenAI Codex agents carried out the work and automated checks. There has been no independent human review.
