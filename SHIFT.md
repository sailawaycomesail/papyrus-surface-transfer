# Does a smooth correction improve alignment?

**On two pairs of scans, yes at most measured sites.** On the scroll, median distance to an automatic CT match fell from 0.553 to 0.190 voxel in the interior of the fitted region. On a separate fragment, it fell from 0.273 to 0.127. The correction lost to affine at 17 of the 127 measurable interior sites. Start with the clipped grids and inspect the actual layer before drawing.

[Save the 224-site viewer · 3.31 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.22.0/results/shift/review.html) · [Open an offline VC3D field](LOCAL_DEMO.md) · [Download the grids](LOCAL_GRIDS.md) · [Bring an edit back to both scans](SHIFT_RETURN.md)

Save the HTML and open it locally. Each point compares the same CT block under both placements. Select a point to see the corresponding XY sections and surface patches. Change **December line** to inspect different predictions against the same slice. Under **Control coordinates** the lookup command identifies the original control in the full local kit.

- Try **PHerc0343P → Interior → Largest loss**. At site 0, profile error is 0.589 voxel, versus 0.140 for affine. Try **Missing** for site 24. The best template match hit the search boundary, even though the control patches still have measurable correlations.
- Change **Interior** to **Edge** and choose **Missing** again. The viewer retains empty CT windows. Changing the metric changes the set of measured sites.
- For a wider view of the tissue, [compare the nine larger surfaces](LOCAL_VIEW.md). Those regions come from the fitting part of the first study. They are illustrative.

![Interior outcomes on the two scans, edge results and surface examples of a gain and a loss](results/shift/preview.png)

## Why a second test?

The [first registration](LOCAL_METHOD.md) beat a single Z shift in the pooled comparison on both acquisitions. But on the scroll's largest held-out region the simpler Z shift won. A global affine transform can leave different residuals at different heights. We used the old training landmarks to fit a smooth correction, then tested it on different input blocks.

The two studies answer different questions. The initial 128 reserved sites compared unchanged XYZ, the median Z shift and the fitted affine transform. We already knew those results. The [new protocol](results/shift/protocol.md) fixes a second comparison, including the profile, at 224 different addresses on the same surfaces. **This is local evidence on familiar scans.** It cannot establish performance on an unseen scroll or the correctness of a traced layer.

## Primary comparison

Lower is better. Units are level-zero voxels of 8.64 µm. The reference is an interior normalized cross-correlation peak of at least 0.60, refined to subvoxel precision. All accepted peaks count even when a method disagrees strongly.

| Acquisition and region | Usable / drawn | Same XYZ | Z shift | Affine | Profile | Profile wins vs affine |
|---|---:|---:|---:|---:|---:|---:|
| PHerc0343 scroll, interior | 64/64 | 22.170 | 1.290 | 0.553 | **0.190** | 59/64 |
| PHerc0343P fragment, interior | 63/64 | 7.858 | 1.869 | 0.273 | **0.127** | 51/63 |
| Scroll, edge | 48/48 | 22.029 | 0.720 | 0.630 | **0.231** | 45/48 |
| Fragment, edge | 42/48 | 5.640 | 2.896 | 0.345 | **0.139** | 36/42 |

Cells show separate medians. The last column compares predictions site by site. The two interior rows are the prespecified primary comparison. Interior 95th-percentile errors fell from 1.008 to 0.533 voxel on the scroll and from 0.740 to 0.396 on the fragment. Across both strata the profile won at 191 of 217 accepted matches. All seven unscored centers were on the fragment. Three peaks hit the boundary, two fell below threshold and two had constant input.

**Spatial dependence matters.** A follow-up check dropped each occupied 1024³ interior center block in turn. The difference between affine and profile medians stayed positive, ranging from 0.321 to 0.388 voxel on the scroll and 0.106 to 0.192 on the fragment. These ranges describe sensitivity to omission. They are not confidence intervals. The scroll's block 10/3/4 still needs attention. On its three new interior matches the median worsened from 0.320 to 0.380. Small groups and repeated tissue make individual sites poor independent replicates. [Omission results](results/shift/checks.json)

## What happens on the actual grid?

For a second check, sample unwindowed CT on a 17 × 17 surface patch around the selected control. A separate 17³ cube around the same control tests nearby volumetric texture. These locations generally differ from the template center. Neither check uses the match decision. Higher Pearson correlation is better.

| Measurement and interior sample | Usable | Same XYZ | Z shift | Affine | Profile | Profile wins vs affine |
|---|---:|---:|---:|---:|---:|---:|
| Surface, scroll | 64/64 | 0.018 | 0.834 | 0.919 | **0.945** | 48/64 |
| Surface, fragment | 64/64 | 0.158 | 0.689 | 0.929 | **0.940** | 47/64 |
| Cube, scroll | 64/64 | 0.031 | 0.865 | 0.944 | **0.974** | 56/64 |
| Cube, fragment | 64/64 | 0.304 | 0.815 | 0.955 | **0.961** | 54/64 |

On the edge sites, median surface correlation rose from 0.888 to 0.941 on the scroll (48/48 measured) and 0.923 to 0.936 on the fragment (43/48). Five fragment surface patches and four cube patches lacked common support. [All site scores and failure reasons](results/shift/sites.json) · [Breakdowns by segment, group and block](results/shift/summary.json)

The texture checks share anatomy and interpolation effects with the matching experiment. They cannot distinguish every adjacent layer and do not measure ink recovery. The 161 × 161 panels in the [larger examples](LOCAL_VIEW.md) use a different footprint. A simple Z shift still wins on two of the nine larger panels.

## What was fixed before opening the CT?

1. Fit an affine map to the retained training landmarks, 128 on the scroll and 121 on the fragment. Fit a three-component residual with a Gaussian kernel and ridge regularization. The **profile** varies in X, Y and Z. It can move controls within each horizontal plane.
2. Compare affine alone and 54 choices of kernel lengths and penalties using only these training correspondences. Refit within groups withheld by exact height, 1024³ block and 256-voxel Z band. Average the median, mean and 95th percentile errors over the three schemes. The original inlier set is fixed across folds, so these are development scores. The selected lengths are 256 in Z and 1,024 in XY with penalty 0.05 on the scroll, and 192 in Z and 768 in XY with penalty 0.25 on the fragment. [All candidates](results/shift/selection.json)
3. Exclude all earlier source 128³ blocks and destination 64³ CT payloads, including search margins and the nine earlier larger boxes. Select 64 interior and 48 edge sites per scan using only geometry, the legacy object listing and a deterministic ranking. The interior rule covers all nine controls in a 3 × 3 neighborhood. The edge group includes mixed neighborhoods. [Exact addresses](results/shift/requests.json)
4. Save the code, draw and model choices before the fresh reads. The [local lock](results/shift/lock.json) lists the public inputs to check. It is a local record, without third-party timestamping. Compare every range in the [download ledger](results/shift/payloads.json) against earlier ranges. There was no shared CT payload. The new reads reused 38 shard indexes. Spatial regions and nearby tissue still overlap.

## Replay

Use the [repository environment](USAGE.md#install). These commands run offline from the checkout. They reconstruct the draw and parameter selection, check disjoint byte ranges, recompute matches from the saved peak stencils, score the stored centered moments and check both the omission results and the saved VC3D edits.

```sh
python local_replay.py --verify
python shift_replay.py
python shift_check.py
python shift_figure.py --verify
python -m unittest test_shift
```

To remeasure all 224 blocks, fetch about 353 MB into a dedicated cache. Remove `--fetch` on a complete cache. Only the first command below can use the network. The second writes a new standalone viewer and requires a fresh output path.

```sh
python shift_replay.py --cache ct-new --fetch --workers 2
python shift_view.py review-new.html --cache ct-new
```

[Retained peak evidence, moments and display patches](results/shift/evidence.json) · [Model code](shift_profile.py) · [Measurement code](shift_measure.py) · [Primary scoring code](shift_score.py)

A separate CPU implementation checked all 224 locations using a different residual solver, an independent correlation calculation and explicit eight-corner interpolation. It agreed on every integer peak, exclusion and paired error winner. The largest error discrepancy was under 0.000005 voxel. Both implementations used the same underlying data and Delta3D codec. This is a numerical cross-check by OpenAI Codex agents, without independent human validation.

Use these registrations only near the listed surfaces. Original code is MIT licensed. Keep the [Vesuvius Challenge and contributor attribution](DATA.md) and [CC BY-NC 4.0 terms](https://creativecommons.org/licenses/by-nc/4.0/) with the scans, derivatives and examples.
