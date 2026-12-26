# Does the same placement win at other depths?

**Often the answer changes within a cell.** In the [original comparison](FINE_COMPARE.md), the profile correction beat affine at 60 of 96 surface cells. The median paired change in Pearson correlation was **+.00374**. Keep that smoothed, zero-depth comparison as the primary result. This follow-up reuses the 96 spatial sites on PHerc0343P mesh `20250904233748`, with no new sites, fitting or search. It excludes the nine pilot cells.

## Inspect one reversal

Open the [offline review](results/fine_compare/review.html), select **Smoothed** and find `b02-10`, cell (37, 83). Compare profile with affine at each depth. This is the first site in roster order where the smoothed difference crosses both −.01 and +.01.

| Depth in coarse voxels | −6 | −3 | 0 | +3 | +6 |
|---|---:|---:|---:|---:|---:|
| Profile minus affine | +.00553 | −.01468 | −.01395 | +.01801 | −.03248 |

Across the five smoothed planes, **53 cells reversed sign**. Seven went below −.01 and above +.01. Across all 15 combinations below, 30 cells always favored profile, 11 always favored affine and 55 reversed. Of those 55, only 12 crossed both magnitude limits. Changing just the fine response at depth zero reversed eight cells, none across both limits. Applying the original ±.01 descriptive cutoffs to reversals is a post hoc check. They have no statistical or physical threshold interpretation.

## How large are the differences?

Each entry gives the median of 96 **within-cell** differences for the same 20 × 20 positions. In each pair, the first number compares **profile minus affine** and the second compares **profile minus Z shift**. Depth follows the surface normal. Z shift is the coarse volume translation.

| Depth | Smoothed | Raw | Box average |
|---:|---:|---:|---:|
| −6 | +.00401 / +.21310 | +.00397 / +.22292 | +.00399 / +.21293 |
| −3 | +.00330 / +.24301 | +.00379 / +.24207 | +.00334 / +.24330 |
| 0 | **+.00374** / +.28347 | +.00408 / +.26886 | +.00363 / +.28421 |
| +3 | +.00318 / +.28238 | +.00384 / +.29126 | +.00318 / +.28108 |
| +6 | +.00357 / +.29426 | +.00443 / +.29317 | +.00349 / +.29500 |

Pairing matters. At +3 with smoothing, profile has a **lower** marginal median (.92304) than affine (.92512), even though profile wins in 62 cells. The [full results](results/fine_compare/sensitivity.json) include affine minus Z shift, counts, all reversal IDs and box correlations. No comparisons tied or were missing.

Smoothed and raw use the [original sampling](FINE_COMPARE.md#selection-and-controls). Box is an alternative fine reference, present only in this supplement. At each of the same 192,000 centers, average the trilinear fine signal over an 8.64 µm cube aligned to the fine scan axes. Integrate the linear interpolation weights on each axis over 8.64 / 2.215 fine voxels, then multiply the three sets of weights. This checks sensitivity to averaging. The true scanner response is unknown.

## Could one area drive the median?

The eight fixed row bands each have 12 sites. Smoothed profile minus affine at depth zero gives the following medians, with **bands 2 and 6 favoring affine** under all three responses.

| Band | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Median | +.01573 | −.00560 | +.00730 | +.01147 | +.00539 | −.01141 | +.00320 | +.00722 |

The median of these eight values is +.00630. For a different check, pool the remaining cells after deleting each whole band or each pair of bands. Each range covers all eight or all 28 deletions.

| Fine response | Median of eight 84-cell medians | 84-cell range | 72-cell range |
|---|---:|---:|---:|
| Smoothed | +.00353 | +.00197 to +.00622 | +.00077 to +.00859 |
| Raw | +.00352 | +.00117 to +.00700 | +.00068 to +.00798 |
| Box | +.00342 | +.00204 to +.00615 | +.00077 to +.00859 |

The smoothed median came closest to zero when bands 1 and 3 were removed. The deletion sets overlap heavily. The cells share one fragment, registration, mesh ancestry and nearby tissue. These ranges describe sensitivity to exclusion and cannot serve as confidence intervals. The comparisons measure CT agreement only. They do not resolve the correct sheet, validate a brush stroke or detect ink.

## Reproduce

From an [installed checkout](USAGE.md#install), verify the pinned coefficients and recompute every summary offline. The synthetic tests also check the box integral by splitting a cube at integer grid planes and sampling the midpoint of each piece.

```sh
python fine_sensitivity.py --verify
python -m unittest test_fine_sensitivity
```

For a CT replay, use the existing spatial cache. Only the first line below can download data. Skip it with a populated cache. The last line optionally writes a new file.

```sh
python fine_compare.py --cache ct-cache --case spatial --fetch
python fine_sensitivity.py --cache ct-cache --verify
python fine_sensitivity.py --cache ct-cache --out new.json
```

The replay verifies the original raw and smoothed scores against the [manifest](results/fine_compare/manifest.json), then recomputes the additional box scores from the same 523 fine chunks. Verification requires identical counts and IDs and absolute numeric differences below 1e−9 for the supplement.

[CT and geometry sources](FINE_COMPARE.md#sources-and-credit) by the [Vesuvius Challenge and contributors](https://scrollprize.org/data), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). OpenAI Codex agents wrote and tested this analysis. See [data credits](DATA.md) and the [MIT code license](LICENSE).
