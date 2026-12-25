# Test a transferred surface against published ink marks

The independent fine surface of **PHerc0009B 20250919125754** is now available in the December 8.64 µm reconstruction. The new TIFXYZ grid keeps the annotation canvas, so a reviewer can ask how a change in the CT sampling affects ink scores at the same locations.

[Try one Villa field](results/nine/example.zip) · [Download the full grid](results/nine/grid.zip) · [Inspect 78 fields offline](results/nine/view.html) · [Compare full areas as TIFFs](results/nine/maps.zip) · [Reproduce the study](NINE_METHODS.md)

**What to try first.** Open the [area maps](NINE_MAPS.md) for area 3 and compare unchanged coordinates with the axial correction. Then repeat on area 2, where unchanged coordinates score better. For the original CT, [export a stack and signed directions](NINE_GRID.md#export-a-complete-field-offline) or inspect the [offline field viewer](NINE_VIEW.md). Preserve the validity masks. The 9 µm detector scores indicate agreement with known annotations. They do not establish a new reading.

## Fixed comparison

The [protocol](results/nine/protocol.json) fixed eight views, an unmasked control and all 78 fields. The project [saved the predictions](results/nine/predictions.json) before it accessed this segment's ink classes. All 786,840 validation pixels were included in the roster. Of those, 177,666 were marked as ink. The primary comparison uses the **same 785,607 pixels** for every method, with 177,252 positives. Each 128 × 128 field was scored in isolation.

![Three areas of published validation with marks and matched maps for unchanged coordinates, axial correction, the registered guard and the reference scan. The middle area favors unchanged coordinates.](results/nine/fixed.png)

The figure shows all three connected areas of validation. Grouping into areas was a later visualization choice. Each row gives the top and left bounds in zero-based level-2 coordinates. Each column uses the same points within the row. Thin gray gaps inside the shapes mark geometrically excluded centers.

| CT and direction rule | Average precision | AUROC | Mean field AP | Validation pixels excluded by this rule |
|---|---:|---:|---:|---:|
| Published fine layers | 0.7200 | 0.8621 | 0.6564 | 0 |
| May CT, historical grid | 0.6304 | 0.7985 | 0.6029 | 1,233 |
| December, unchanged historical XYZ | 0.6762 | 0.8453 | 0.6865 | 1,233 |
| December, axial correction | **0.7007** | 0.8403 | 0.6550 | 1,179 |
| December, smooth registration, one-pixel tangent | 0.6963 | 0.8368 | 0.6522 | 1,169 |
| Same registration, four-pixel tangent | 0.6873 | 0.8258 | 0.6573 | 0 |
| Same registration, Gaussian directions | 0.6878 | 0.8274 | 0.6565 | 0 |
| Same registration, local guard | 0.6950 | 0.8346 | 0.6546 | 0 |

Average precision (AP) measures how well higher scores concentrate on marked pixels. AUROC measures the probability that a positive outranks a negative with half credit for ties. The last column is measured **before** taking the shared intersection. The fine layers are a detector input from another acquisition. Only the released marks supply the target.

- **Transfer depends on location.** Guard minus unchanged gave +0.01885 pooled AP and −0.01070 AUROC. Guard was ahead on AP in 20 of 37 two-class fields. Equal field weighting reversed the AP result to −0.03190. The remaining 41 fields contained only negatives and still contributed to the pooled comparison.
- **The simpler fit matters.** Axial correction led on pooled AP among December views. Its advantage over guard persisted through all 78 single-field and all 12 spatial-block deletions. On the 19 fields with a native exclusion, guard beat axial by 0.0086 AP but trailed unchanged by 0.0282.
- **The pooled gain is sensitive to larger omissions.** Guard beat unchanged after each single-field omission. Omitting the 512-square block starting at row 5120, column 3072 reversed the result to −0.02315 AP. Only eight of twelve blocks had both classes. These diagnostics describe one segment and cannot supply independent trials.
- **Precise alignment is uncertain.** On the 601,138-pixel shared interior, guard AP was 0.7137 at the supplied addresses and 0.7153 with the scores shifted eight columns to the right. The other three offsets scored lower. Even the original fine layers scored slightly higher at +8 columns. All reported comparisons keep the published addresses.

[Paired rankings and shifts](results/nine/metrics.json) · [Spatial deletions and risk groups](results/nine/blocks.json) · [Definitions](NINE_METRICS.md) · [Independent arithmetic check](NINE_ORACLE.md)

## What the guard buys

The local correction changed 32,292 of 1,277,952 ray directions, with endpoint movement at most one coarse voxel. Before masking, the independent corner test found 642 locally reversed cells with native directions and zero with the guard. The wide and Gaussian alternatives also reached zero but changed every direction. This is a local property. None of the tests rules out a jump to another sheet.

The guard retained all 1,169 validation pixels excluded by the registered native tangent, including **404 marked pixels**. A conventional unmasked render also produces a score there. To separate coverage from ranking, compare those scores with guard on matching centers.

| Guard versus unmasked registered native | Pixels | Marked | Guard AP | Unmasked AP |
|---|---:|---:|---:|---:|
| All guard-accepted centers in validation | 786,840 | 177,666 | 0.69458 | 0.69497 |
| Restored centers only | 1,169 | 404 | 0.56531 | 0.56953 |

Only three fields have both classes within the restored subset. The [unmasked comparison](results/nine/ablation.json) supports using the guard for checked coverage. It shows no overall ink-ranking advantage over conventional registered sampling.

## Exploratory replay with overlapping windows

The fixed maps show discontinuities at patch boundaries. After viewing those results, we reapplied the project's [existing overlap method](continuous_blend.py) to the same inputs. All nine views used all 249 complete 128-square windows on a 64-pixel lattice wholly inside the released fields. This reused 78 original predictions per view and added 171 contexts per view. Each center takes a weighted mean of sigmoid scores under a separable Hann window, normalized to peak one and floored at 0.001. No padding, label input, threshold search, offset selection or model update was used.

![The same three areas with overlap. The third improves across all four views, while the second still favors unchanged coordinates over both corrections.](results/nine/overlap.png)

| AP on the same shared pixels | Fixed | Overlap | Overlap AUROC |
|---|---:|---:|---:|
| Fine reference | 0.7200 | 0.7782 | 0.8981 |
| May | 0.6304 | 0.7068 | 0.8344 |
| Unchanged | 0.6762 | 0.7199 | 0.8524 |
| Axial | 0.7007 | 0.8023 | 0.9004 |
| Registered native | 0.6963 | 0.7997 | 0.8976 |
| Wide | 0.6873 | 0.7896 | 0.8893 |
| Gaussian | 0.6878 | 0.7906 | 0.8897 |
| Guard | 0.6950 | 0.7934 | 0.8910 |
| Unmasked registered native | 0.6954 | 0.7934 | 0.8912 |

Overlap raised guard AP in **all three areas**. The increase was larger within eight pixels of a field edge (0.6400 to 0.8121) than in the interior (0.7124 to 0.7872). On restored centers alone, guard AP fell from 0.5653 to 0.5483. See [every region, deletion and boundary result](results/nine/regions.json). On this sample, patch context had a larger effect on pooled AP than the choice of direction rule. Overlap costs additional inference and still leaves gaps in the predicted strokes. A prospective replication on different material is needed.

### Rebuild the exploratory maps

In the [CPU environment](CROSS_MODEL.md) with Python 3.12 or later, run the first command with the checkpoint configured. Use the project environment for the remaining commands and the local annotation cache from the [replay instructions](NINE_METHODS.md). The TIFF exporter needs only released files.

```sh
python nine_overlap.py --workers 2 --replay ../nine-context
python nine_regions.py --cache ../nine-labels
python nine_figure.py --cache ../nine-labels
python nine_maps.py --verify
```

The [overlap receipt](results/nine/overlap.json) gives a score hash for every window. [Bundled maps](results/nine/overlap.npz) contain float32 scores and context counts in the same field order as [the fixed study](results/nine/study.json). Use the corresponding field validity masks. Excluded centers in the overlap archive store zero.

Source scans, surfaces and annotations are from the [Vesuvius Challenge](https://scrollprize.org/data) and contributors. Figures crop and rescale published marks and derived score maps for noncommercial research under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See the [original credits, software terms and AI disclosure](DATA.md).
