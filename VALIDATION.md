# How well do the transfers work near traced surfaces?

This page preserves the original v2.0.0 evaluation. The [later two-way study](PROSPECTIVE.md) used a new site plan and kept failures in its primary denominator.

We chose 40 additional sites on each of 94 current grids. This tests a different population from the bright landmarks used to fit the maps. The two panels have different baselines. The first compares against our [original three affine fits](AFFINE.md). The second compares against [published work on two other scrolls](EXPANSION.md).

![Changes in median error by surface on five scrolls](results/validation/segments.png)

## 75 original grids

At 2,944 of 3,000 sites the CT search yielded an interior match with peak normalized cross-correlation (NCC) at least 0.60. The selected map reduced pooled median distance to those matches by **50.9%** compared with our original affine. The number of distances above two voxels fell from **97 to 10**. The maximum went from 2.450 to 2.484. Errors are 3-D Euclidean distances in native destination voxels.

| Scroll | Grids | Accepted / planned | Unchanged median | Axial median | Affine median | Selected median | Affine p95 | Selected p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PHerc0139 | 38 | 1,516 / 1,520 | 12.106 | 0.998 | 1.383 | **0.458** | 2.031 | 1.380 |
| PHerc0814 | 19 | 760 / 760 | 42.462 | 0.698 | 0.423 | **0.204** | 0.843 | 0.402 |
| PHerc0009B | 18 | 668 / 720 | 12.050 | 0.668 | 0.541 | **0.541** | 0.986 | 0.986 |
| Pooled | 75 | 2,944 / 3,000 | 15.158 | 0.799 | 0.771 | **0.378** | 1.920 | 1.183 |

[Training-only selection](selection.py) compares the two candidate models by predicting the accepted landmarks at each of 16 training heights from all other heights. The lower median residual wins, with ties going to the affine. The training set had already been screened by the original affine fit. This validation freezes that set. It does not repeat outlier selection inside each fold. We knew the results of an [earlier smooth-fit experiment](REFINEMENT.md) when designing this test. The 3,000 evaluation sites were new and played no role in choosing the maps.

The smooth map won on PHerc0139 and PHerc0814. All 57 affected grids improved their individual medians. PHerc0009B kept the original affine, so its 18 ties are by design. In hindsight, using smooth on all three would score 0.375 median and 1.210 p95, a slightly better median and a worse upper tail. We retained the original choices. All 75 selected medians beat the fitted axial baseline. On PHerc0139 the axial map also beats our earlier affine.

## 19 additional grids

Here the comparator is the inverse of [campbelltron1’s published affine](https://github.com/ScrollPrize/villa/issues/3139). The [ten-pair experiment](EXPANSION.md) measures different locations, chosen on high-contrast CT. Only two of those ten source volumes have qualifying current grids in this snapshot.

| Scroll | Grids | Accepted / planned | Published median | Selected median | Published p95 | Selected p95 |
|---|---:|---:|---:|---:|---:|---:|
| PHerc0211 | 1 | 40 / 40 | **0.253** | 0.263 | 0.422 | 0.454 |
| PHerc1447 | 18 | 502 / 720 | 0.590 | **0.571** | 1.247 | 1.063 |
| Pooled | 19 | 542 / 760 | 0.558 | **0.550** | 1.220 | 1.033 |

This is a mixed result. Ten individual grid medians improved and nine got worse. The extra mesh sample gives little reason to prefer either transfer across the board. Missing matches are concentrated outside the training region. On PHerc1447 the matcher accepted **442/444** sites whose vertex fell inside the training convex hull and only **60/276** outside it. Of the 218 rejected locations, 216 peaked at the search boundary.

### A failure worth inspecting

On PHerc1447 grid `20250502180708`, only four sites passed the nominal match check. At grid row 41, column 133 the peak was 0.635 and the selected prediction lay 52.30 voxels away. The published map disagreed by 52.40. At row 37, column 119 those distances were 48.19 and 48.22. Both sites lie outside the training hull. At the first vertex, directly sampled texture NCC was −0.088. At the second it was undefined. Neither map can be trusted there without inspection. A [follow-up test](FAILURE.md) reproduced high scores after removing positive intensity variation, implicating a mask edge. Both observations remain in the table, and the median for this grid is 24.42 voxels. Use the [coverage screen](COVERAGE.md) when selecting work areas.

The [site plan](results/validation/PHerc1447-plan.json) and [measured windows](results/validation/PHerc1447-ct.json) share the same order. The two sites are at zero-based offsets 14 and 35. The screen is evaluated retrospectively. None of the main numbers above use it as an exclusion rule.

## How to read the evidence

1. **Sampling.** Order the pinned source grids by ID. Shuffle eligible vertices per scroll with NumPy's default generator seeded with `78390213 + int(sample[5:], 16)`. A vertex must be within 10 voxels per axis of its 64³ block centre and have space for the scan windows. Block centres must be over 320 voxels from earlier centres. These include earlier landmarks and refinement and mesh probes for the first three scans, and our landmarks plus the comparator's published source landmarks for the two additional scans. The distance check is centre to centre. The hull flag refers to the vertex. No brightness threshold enters vertex selection.
2. **Separation.** For equal XY chunk indices exclude Z chunk offsets 0, ±1 and ±2 after accepting a site. This keeps sampled CT windows disjoint within each pair. Nearby tissue can still be correlated. The [visual plates](DEMO.md) are illustrative. Some of their blocks overlap the evaluation and they add no independent observations.
3. **Matching.** Use a 64³ source block and a 192 × 64 × 64 destination search in ZYX, with matching XY origin and room for one extra block on each end in Z. At native resolution subtract Gaussian smoothings with σ 0.75 and 4. Search for the central 40³ source template by normalized cross-correlation. Refine interior peaks with a bounded local quadratic fit. The search receives no candidate prediction. Report distance from the predicted **block centre** to the automatic match. Low or boundary peaks remain in the archive and outside the distance summaries. Automatic peaks can correspond to the wrong material even when they pass these checks.
4. **Direct vertex texture.** Separately sample a 19³ cube by trilinear interpolation around the actual source vertex and around each predicted position. This is a local translation check without peak search or rotation. Keep sites measurable under every method, independently of match acceptance. Median NCC rose from 0.896 for affine to 0.936 for selected on 2,956 original sites. For the other 543 comparable sites it went from 0.942 for the published transfer to 0.946 for selected. Constant or out-of-window samples are undefined.
5. **Weighting.** Pooled metrics give each accepted site one vote. The plot compares medians within each grid. With each grid equally weighted, the mean reduction in paired medians was 0.523 voxels for the original three and 0.023 for the additional two. Resampling grids with replacement inside each scroll 5,000 times gives descriptive 2.5–97.5 percentile ranges of 0.482–0.563 and −0.007–0.053 respectively. Scrolls are fixed and neighbouring surfaces are dependent. These ranges do not predict performance on new scrolls. A single-grid stratum has no resampling variation.

## Reproduce the measurements

The [summary](results/validation/summary.json) includes every grid, both hull strata, counts, tail errors, texture and all alternatives. The archived observations include hashes of decoded CT windows. Install the [environment](USAGE.md) and run from the repository root. These scripts can write to the results directory, so use a fresh checkout for reproduction.

```sh
# Offline, using the included observations and stored distances to the comparator
OPENBLAS_NUM_THREADS=1 python score_field.py
python field_figure.py  # requires DejaVu Sans regular and bold

# With public scan access, reconstruct plans and compare measurements with the archive
export OPENBLAS_NUM_THREADS=1
python field_test.py --plan --measure --workers 3
python field_extra.py --workers 3
python score_field.py --reference
```

Replay checks the sampling plan, decoded window hashes, peak quality flags, peak value, position and all recorded texture scores. The comparator rerun fetches the pinned public matrices separately and verifies the stored distances. The [input credits and license](DATA.md) apply to all derived results.
