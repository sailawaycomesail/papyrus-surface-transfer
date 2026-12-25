# Reuse traced papyrus surfaces on the December CT scans

A surface traced in one reconstruction can miss its sheet by tens of voxels in another reconstruction of the same scan. This project moves the surface into the new volume while preserving its UV layout. Researchers can **load 94 existing surfaces on five scrolls**, convert another grid on any of **13 scan pairs**, or work with five historical grids matched to their original ink annotations.

[Download the grids](USAGE.md#download-a-scroll) · [Inspect the surface comparisons](DEMO.md) · [Try the labeled crops](LABELS.md) · [Review the measurements](VALIDATION.md)

![Papyrus fibers and cross sections in the original reconstruction, at unchanged coordinates and after transfer on three scrolls](results/demo/overview.png)

The same source patches appear in each column, sampled at their respective coordinates. [Full-resolution plates](DEMO.md) add axial, affine and smooth alternatives, orthogonal sections and the corresponding XY planes. [Download the offline comparison](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.0.0/results/compare.html) and open the saved HTML file in a browser to move the divider, swap models and inspect the layers. GitHub may show the HTML source if you open it directly.

## What improved?

| Question | Result | Evidence |
|---|---|---|
| Can we improve our initial affine transfers? | Median error fell **0.771 → 0.378 voxels** on 2,944 accepted matches near 75 surfaces. All 57 grids where the model changed improved their medians. The other 18 retained the affine. | [3,000 planned sites](VALIDATION.md) |
| How do the new fits compare with published work? | On ten other scans, median error fell **0.460 → 0.344 voxels** over 540 held-out CT landmarks. Two scan medians worsened and one gain was below 0.001 voxel. The 95th percentile improved on all ten. | [Comparison with the published transforms](EXPANSION.md) |
| Does that advantage carry over to actual surfaces on those ten scans? | On the two with qualifying grids, **10 medians improved and 9 worsened**. Only 542 of 760 locations had usable matches. | [Coverage and failures](VALIDATION.md#19-additional-grids) |
| Can the community software read the output? | Villa's native CPU reader verified **94 grids and 7,496,586 valid vertices**. Its registration code also loaded and evaluated all 20 exports for the ten additional pairs. | [Grid readback](DEMO.md#native-villa-compatibility) · [Transform checks](results/expansion/villa_check.json) |
| Does alignment improve ink prediction? | Median CT correlation rose **0.290 → 0.914** on 40 PHerc0139 tiles. Mean held-out segment average precision fell **0.391 → 0.369** with a weak classifier. We found no evidence of improved ink detection. | [Ink experiment](INK.md) · [Frozen-model check](LABELS.md) |

Error here is distance to a local automatic CT match. The tests use different locations and baselines. They cannot establish sheet identity everywhere. On one PHerc1447 grid, two ostensibly usable matches disagreed with both methods by about 50 voxels. The [coverage filter](COVERAGE.md) helps identify regions to inspect or omit. No new text is claimed.

## Start with one surface

1. Download the [PHerc0139 grids](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.0.0/results/selected/PHerc0139-on-20261223220525.zip) or choose [another scroll](USAGE.md#download-a-scroll).
2. Extract the archive. Open the directory beginning with `20260311000000` on December volume `20261223220525`. It is already transformed.
3. Compare grid row 186, column 90 with [this plate](results/demo/PHerc0139/plate.png). Check the surrounding layers in your local CT before annotating. The [usage guide](USAGE.md) also shows how to restrict the grid to supported areas and transfer your own data.

For ink work, use the [historical UV package](LABELS.md). It preserves all 5,023,011 supervised source pixels. The latest meshes for those segments use different UV layouts. Five [paired data files](results/paired/) contain all 40 test patches, their labels and the original and transferred 21-layer CT stacks. No CT server is required to try them.

## Reproduce or extend

- [Install and run the tools](USAGE.md) or [inspect the version history](CHANGELOG.md).
- [Original affine method](AFFINE.md) · [Original mesh checks](README_mesh.md) · [Smooth correction](REFINEMENT.md) · [Training-only selection](selection.py)
- [All 94 surface comparisons](VALIDATION.md) · [Ten additional scan pairs](EXPANSION.md) · [Large render and Villa integration](DEMO.md)
- [Source pins, credits and data terms](DATA.md) · [Citation](CITATION.cff)

[campbelltron1's report of axial stretch](https://github.com/ScrollPrize/villa/issues/3139) and [published transforms](https://github.com/campbelltron1/villa/tree/2c0d964e8919718f4cad0d76d32ce554c2900ac2/transforms-20261223) motivated this work. We independently measured CT correspondences, added three scan pairs, compared new fits on the ten previously covered pairs and transferred the grids. Credit for the CT, original segmentation and ink annotations belongs to the **Vesuvius Challenge contributors**.

OpenAI Codex agents conducted the research, implementation, computation and automated checks. There has been no independent human verification or endorsement. Original software and explanatory text use the [MIT license](LICENSE). The scan data and derived research artifacts are [CC BY-NC 4.0](DATA.md).
