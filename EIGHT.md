# Keep the same ink coordinates across two PHerc0841 scans

A reader can now take three fine surfaces, inspect the same positions on a second acquisition, and follow a detector response back through 21 CT planes. The added grids preserve the historical annotation canvas. No retracing or label rescaling is required.

[Start with one field](EIGHT_QUICKSTART.md) · [Open the offline atlas](results/eight/view.html) · [Get the grids](results/eight/grids.zip) · [Inspect the CT examples](results/eight/examples.zip) · [Reproduce the study](EIGHT_METHODS.md)

**When both scans are available, look at the fine reference first.** Its detector scores agree better with published marks. On the second scan, inspect a continuous map together with the original tiles. Overlap improves average precision in all seven areas, but some local predictions get worse.

## Try the full-size overlays

| Surface and segment | Canvas, rows × columns | Fields | Download |
|---|---:|---:|---|
| A · `20260220213127` | 4,115 × 4,640 | 132 | [TIFF set A · 10.1 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.11.0/results/eight/maps-20260220213127.zip) |
| B · `20260220214732` | 4,520 × 4,600 | 86 | [TIFF set B · 6.8 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.11.0/results/eight/maps-20260220214732.zip) |
| C · `20260221022814` | 3,665 × 4,775 | 105 | [TIFF set C · 7.6 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.11.0/results/eight/maps-20260221022814.zip) |

Open set A at row **640**, column **3328**. Toggle `fixed-guard.tif` and `overlap-guard.tif` on a 0–255 display range. Use `valid-guard.tif` to see where the geometry passes. Open `overlap-reference.tif` at the same location for the other acquisition. The TIFFs preserve the entire canvas with empty margins. Check `contexts.tif` before treating a zero as a low score. These exports include unsupervised parts of the 323 fields and contain no annotation arrays.

![A real CT plane, disagreement between windows and isolated versus overlapping detector scores for two neighboring fields](results/eight/workflow.png)

[Export this rectangle](EIGHT_QUICKSTART.md) or choose a different one. At an accepted pixel you can inspect the response, variation across four windows, signed sampling direction and donor XYZ. The position export uses a zero-depth surface. The picture shows the eleventh CT plane, 1.2015 µm along the normal.

## Primary comparison

We fixed [the detector, field roster and scoring rules](results/eight/protocol.json) before opening the CT and [saved the predictions](results/eight/predictions.json) before opening the class values. The comparison keeps the scan, surface, orientation, sampling geometry, model and evaluated positions identical. One setting applies the detector to individual 128 × 128 tiles. The other moves the same window by 64 pixels and weights predictions near its center more heavily.

| Guarded donor map | Accepted centers | Marked | Isolated AP | Overlap AP | Change |
|---|---:|---:|---:|---:|---:|
| A | 1,513,146 | 336,259 | 0.4791 | 0.5767 | +0.0975 |
| B | 932,846 | 301,993 | 0.5422 | 0.5948 | +0.0527 |
| C | 1,209,481 | 273,785 | 0.5092 | 0.5478 | +0.0387 |
| **All centers pooled** | **3,655,473** | **912,037** | **0.5079** | **0.5721** | **+0.0642** |
| Equal weight per segment | | | 0.5102 | 0.5731 | +0.0629 |

Average precision (AP) measures how well high scores concentrate on marked pixels. Pooled AUROC rose from 0.7202 to 0.7576. At the outer eight pixels of each tile, AP gained 0.0949. The interior gained 0.0549. Removing any one segment left a pooled AP gain of 0.0478 to 0.0758. All differences use unrounded values.

![All seven supervised areas of PHerc0841 showing published marks, isolated donor scores, overlapping donor scores and the overlapping fine reference](results/eight/atlas.png)

Compare **A1**, where a dark stroke continues through a former tile edge, with **C2**, where the detector misses much of the mark. In **C1**, AP rose from 0.5483 to 0.5823 while AUROC **fell** from 0.7656 to 0.7636. This is the single area where that second measure declined. [Inspect the seven areas](EIGHT_VIEW.md) or see [all results](results/eight/metrics.json).

## What the geometry changed

Only the intersection of validation and supervision was eligible. [The label audit](EIGHT_LABELS.md) found 3,669,681 such positions with 914,943 marked. Restricting the comparison to positions accepted in **all six views** leaves 3,595,544 positions with 902,543 marked. These totals differ from the primary comparison above.

| Input and sampling direction | Isolated AP | Overlap AP | Overlap AUROC | Excluded before intersection | Marked among excluded |
|---|---:|---:|---:|---:|---:|
| Published fine layers | 0.63365 | 0.69416 | 0.84046 | 0 | 0 |
| Donor, unmasked one-pixel tangent | 0.51139 | 0.57364 | 0.75728 | 0 | 0 |
| Donor, checked one-pixel tangent | 0.49472 | 0.55171 | 0.74231 | 69,151 | 11,850 |
| Donor, checked four-pixel tangent | 0.51161 | 0.57351 | 0.75814 | 13,076 | 1,711 |
| Donor, Gaussian directions | 0.51184 | 0.57457 | 0.76003 | 14,858 | 2,705 |
| Donor, local guard | 0.50952 | 0.57354 | 0.75777 | 14,208 | 2,906 |

The [local guard](RAY_GUARD.md) restored **55,708** positions rejected by the checked one-pixel tangent, including 9,068 marked positions. It newly rejected **765**, including 124 marked positions. On restored positions alone, overlap AP was 0.4630 with guarding and 0.4507 without masking. On **all** guard-accepted positions the difference from unmasked transfer was just +0.00012. The guard mainly changes geometric coverage. Four-pixel tangents retained more positions overall.

## Follow-up controls and local failures

After seeing the primary results, we tried two simpler changes. First we blurred the isolated scores across seams. Then we averaged every available overlapping window equally. The table uses the same 3,655,473 centers as the primary comparison.

| Operation | Pooled AP | Pooled AUROC | Boundary jump relative to nearby pixels |
|---|---:|---:|---:|
| Isolated tiles | 0.50786 | 0.72017 | 21.60× |
| Blur the isolated map | 0.51815 | 0.72602 | 6.96× |
| Equal overlap | 0.57153 | 0.76146 | 13.35× |
| Center-weighted overlap | 0.57206 | 0.75758 | 1.02× |

**Overlap accounted for most of the ranking gain.** The two overlap rules had similar pooled AP. Equal weights had slightly higher pooled AUROC and higher AP on A and C. Center weighting made the largest difference at grid lines. Across 53,336 matched positions, the mean absolute score change at a tile edge was 0.00545, close to 0.00535 on parallel lines 16 pixels away.

![Four maps of the same crop with boundary ratios and three deliberately selected cases where average precision fell](results/eight/controls.png)

Of the **184** fields containing both classes, AP rose in **116** and fell in **68**. The other 139 contained only unmarked centers and stay in the pooled comparison. In the largest local drop, row 1408 and column 2304 on C, AP fell from 0.762 to 0.198. Inspect both outputs and the underlying CT before following a weak response across a seam. [Full field results](results/eight/controls.json) · [How the controls were computed](EIGHT_METHODS.md#follow-up-controls-and-local-failures)

## Limits

The three surfaces come from **one** physical roll. Nearby pixels and overlapping windows are correlated. These are descriptive comparisons against released, transferred marks. Their full provenance and the detector's training lineage cannot establish an untouched manual benchmark. A local orientation check cannot detect every sheet jump. The fine scan remains the stronger reference, and these experiments make no claim of a new reading.

[Compare the earlier evidence on three other scrolls](EIGHT_COMPARISON.md). Keep [data credits and terms](DATA.md) with all derivatives. OpenAI Codex agents performed the research, implementation and automated checks.
