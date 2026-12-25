# Which transferred regions should I inspect first?

Start with the [strict mask](COVERAGE.md) if you need a conservative crop. Use the [surface atlas](INSPECTION.md) to check that a complete patch fits. If that leaves too little surface, inspect the regions with signal in both scans but outside the training hull. **221 of 242** such primary sites passed our local CT check. The other 21 show why we keep these regions separate.

[Download the offline CT browser · 21 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.1.0/results/prospective/inspect.html) · [Summary by scan and grid](results/prospective/summary.json) · [All plans and observations](results/prospective/) · [Protocol](results/prospective/protocol.json)

Save the download as `inspect.html` and open that file in a browser. If GitHub displays code, use **Save link as** or open the copy in the [release ZIP](USAGE.md#install). The browser includes every pass, rejection and blank window. Select a scroll and enter a zero-based plan index to visit a particular example. The six images show XY and XZ sections through the original vertex, the same coordinates in the December CT and the transferred vertex. Each uses 37 × 37 trilinear samples at native spacing, rounded to the same 0–255 scale. The contrast slider affects display only.

![The strict rule keeps 1,814 passes and four failures, while filtering out 397 of 2,215 sites. The broader signal rule keeps 2,035 passes and 25 failures.](results/prospective/coverage.png)

## What the filter costs

We sampled 2,215 primary sites across the same five scan pairs and all 94 grids. A pass requires a local CT match that returns to its source and agrees with the selected transform within two voxels. **Every retained site counts**, even if the search fails or the window is blank. The table compares four rules fixed before measurement. Each line starts over from the same primary sample.

| Rule | Mapped vertices kept in full grids | Primary sites kept | Passed / kept | Pass rate | Passing sites excluded | Failing sites excluded |
|---|---:|---:|---:|---:|---:|---:|
| All mapped vertices | 7,496,586 | 2,215 | 2,035 / 2,215 | 91.87% | 0 | 0 |
| Inside training hull | 6,595,147 | 1,823 | 1,814 / 1,823 | 99.51% | 221 | 171 |
| Coarse signal in both scans | 7,347,412 | 2,060 | 2,035 / 2,060 | 98.79% | 0 | 155 |
| Both requirements (strict) | 6,586,167 | 1,818 | 1,814 / 1,818 | 99.78% | 221 | 176 |

Strict screening kept **89.14% of the 2,035 passing sites**. The two-signal rule kept all of them in this primary sample. Its extra 242 sites are code 13 in the [mask files](COVERAGE.md). The strict exporter continues to require code 15. The sample gives similar weight to small and large grids. It cannot estimate a pixel-weighted pass rate for a whole scroll.

| Scroll | All passes / tested | Signal passes / kept | Strict passes / kept | Passes lost to strict |
|---|---:|---:|---:|---:|
| PHerc0009B | 384 / 432 | 384 / 397 | 251 / 251 | 133 |
| PHerc0139 | 903 / 912 | 903 / 912 | 858 / 862 | 45 |
| PHerc0211 | 24 / 24 | 24 / 24 | 24 / 24 | 0 |
| PHerc0814 | 416 / 417 | 416 / 417 | 402 / 402 | 14 |
| PHerc1447 | 308 / 430 | 308 / 310 | 279 / 279 | 29 |

## Where the check breaks down

- **PHerc0139** accounts for all four failures retained by the strict mask. At indices 152, 166 and 298 the forward peak was too weak to localize. At 529 the match returned to the original block, but the prediction missed the peak by 2.042 voxels. These are different reasons to investigate a site.
- **PHerc0139 index 293** has coarse signal in both scans outside the hull. The distance was 2.333 voxels. Correlation on the surface fell from 0.847 at unchanged coordinates to −0.793 after transfer. Signal alone can admit a poor local result.
- **PHerc1447 index 146** on grid `20250502184201` had a forward peak of 0.992, yet it lay 45.60 voxels from the prediction. The reverse search missed the source by 6.77 voxels. This is a different site from the [two earlier outliers](FAILURE.md), where an experiment removing all positive intensity variation implicated mask boundaries.
- **Blank windows dominate many failures.** Of the 180 primary failures, 109 had entirely zero windows on both sides, 18 on the source alone and 16 on the target alone. An unsupported result can mean there is nothing to compare. A pass does not establish sheet identity, continuous coverage or ink.

## Check against possible earlier blank reads

The [known prior exclusions](results/prospective/prior-chunks.json) are a union of 15,304 level-0 chunk locations reconstructed from earlier cached byte ranges, shard indices and documented windows. No planned three-chunk window intersects this union in either volume. A prior request for an implicit zero may leave only a shard index or a record that a shard was absent. Such a request can be indistinguishable from a cell never requested. We flagged [334 potentially affected sites](results/prospective/possible-blank.json) across both draws before measurement. Their inclusion is uncertain, and removing them favors areas rich in material.

Dropping the 157 flagged primary sites left **2,031 / 2,058** passes without filtering, **2,031 / 2,052** with both signals and **1,814 / 1,818** with either the hull or strict rule. On PHerc1447 this removed **all 122 failures**. The remaining 308 sites all passed even without a filter. Strict screening still discarded 29 of them. On this scroll the higher observed pass rate depends completely on those potentially blank regions.

## What the CT measured

The two-way check localized 2,041 of the 2,215 primary sites. Of these, six missed the two-voxel tolerance. We report distances only when the corresponding search succeeded. A search failure still counts against the pass rate above.

| Rule | Forward peaks | Returned matches | Median distance | 95th percentile | Maximum | Over 2 voxels |
|---|---:|---:|---:|---:|---:|---:|
| All | 2,045 | 2,041 | 0.394 | 1.116 | 2.472 | 6 |
| Hull | 1,815 | 1,815 | 0.375 | 1.046 | 2.042 | 1 |
| Signal | 2,044 | 2,041 | 0.394 | 1.116 | 2.472 | 6 |
| Strict | 1,815 | 1,815 | 0.375 | 1.046 | 2.042 | 1 |

Distances are in native voxels among returned matches. The browser's **Over 2 voxels** filter also shows forward peaks rejected on the return trip.

We separately measured Pearson correlation of raw CT texture at the **actual grid vertex**. Each comparison uses the same measurable sites for both alternatives. Medians are computed separately on those pairs. Neither measurement contributes to the pass criterion.

| Sampling region | Paired | Missing | Unchanged median | Transferred median | Higher after transfer |
|---|---:|---:|---:|---:|---:|
| 19 × 19 × 19 cube | 2,054 | 161 | 0.100 | 0.940 | 2,035 |
| 19 × 19 surface pixels | 1,851 | 364 | 0.039 | 0.904 | 1,824 |

Surface pixels use bilinear UV interpolation at the grid metadata scale and trilinear CT sampling. Holes, missing neighborhoods, out-of-window samples and constant intensities can prevent scoring. Correlation can reflect shared mask edges. These results measure local resemblance only. Our [separate ink experiment](INK.md) found no improvement in detection.

## Additional sites chosen for difficulty

After the primary selection we sampled up to eight additional sites per grid from each of two groups. Among sites with both signals outside the hull, **415 / 441** passed. Among sites missing at least one signal, **3 / 217** passed. None of those three had a measurable pair of surface textures. Even a strong two-way match can be misleading here. At PHerc0139 index 1100 the return distance was 0.553 voxel, but the prediction missed by 14.65 voxels and no surface texture comparison was available. These 658 observations are separate from every primary estimate.

## How the study was fixed and run

1. We used the published [v2.0.0 maps and masks](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.0.0) without refitting. The masks already use coarse previews from both scans. In a geometry-only feasibility check, requiring 192 voxels from earlier field centres left five grids without a candidate. We set the threshold to more than 96 before measuring new windows. The complete veto on shared known chunks stayed in place.
2. The [sampling code](coverage_plan.py) visits seeded, shuffled candidates on each grid. Eligible vertices are within 10 voxels per axis of a 64³ block centre. The surrounding three Z chunks must fit in both scans. We require over 320 voxels from earlier landmark or probe locations, at least 128 between new centres and disjoint windows. The minimum observed separations were 321.74, 128 and 110.85 voxels for prior landmarks, other new centres and prior field centres respectively. The plan contains 8,619 distinct chunk positions per side across five pairs. Ninety grids reached the target of 24 primary sites. Four had 10, 9, 14 and 22. We never replaced a failed match.
3. The [local premeasurement commit](https://github.com/sailawaycomesail/papyrus-surface-transfer/commit/91cc6fff3e73cf767493d6994feaf05cd76860d5) recorded the plans, [protocol](results/prospective/protocol.json), [input hashes](results/prospective/freeze.json) and [measurement code](coverage_measure.py) before opening the new full-resolution windows. It was published with the results. There was no independent preregistration. Summary and display code came later.
4. Each scan contributes a 192 × 64 × 64 ZYX window at identical indices. Filter with a difference of Gaussians at 0.75 and 4 voxels. Search for the central source 40³ template throughout the target by normalized cross-correlation. Search back with the target crop at the winning integer location. Both maxima must be interior with correlation at least 0.60. The reverse search includes the original template, so the two scores are dependent. The useful reverse check is where the maximum occurs. After quadratic refinement it must return within 1.5 voxels of the starting centre.
5. The map stays out of the search. Compare the predicted **block centre** with the refined forward location by Euclidean distance in 3-D. Require at most 2.0 voxels. Sites on the same grids and scans are correlated. We report descriptive counts and distances without claiming statistical independence, human validation or performance on a new scroll.

## Reproduce

With the [project environment](USAGE.md#install), verify the frozen files, recompute all scores from the archived records and check every embedded view offline.

```sh
python coverage_score.py
python -m unittest test_prospective
```

To replay the raw measurements in a separate checkout, first populate the pinned original grid and reference caches. The first command checks the plans against their frozen bytes. The second bypasses derived checkpoints and verifies both decoded window hashes, every decision and numerical measurements to absolute tolerance 0.0001. The native CT range cache used about 2.1 GiB here, in addition to the original grids. The last two commands regenerate the browser and figure. Figure labels use DejaVu Sans.

```sh
export SCROLL_CACHE="$PWD/../work/prospective-ct"
python coverage_plan.py --freeze
python coverage_measure.py --replay --workers 2
python coverage_gallery.py
python coverage_figure.py
```

Credit for the CT and segmentation goes to the [Vesuvius Challenge contributors](DATA.md). The measurements, resampled CT views and other scan derivatives are [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). OpenAI Codex agents performed the research, implementation and automated checks.
