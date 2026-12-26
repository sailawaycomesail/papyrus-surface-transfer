# Reuse traced papyrus surfaces on the December CT scans

Moving a trace to a new reconstruction by voxel index can put it on the wrong sheet. This project transfers the coordinates while keeping the original row and column addresses. It includes **94 registered surfaces on five scrolls** and transforms for **13 scan pairs**.

[Save the interactive CT review · 5.00 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.21.0/results/aim/review.html) · [Get the grids](USAGE.md#download-a-scroll) · [Open a VC3D project](PROJECTS.md) · [Explore the studies](STUDIES.md)

## Try two edits on a real scroll

Open the saved HTML file locally. It starts on **PHerc0211**, with two small edits on the same surface. Switch between **Original** and **Saved**, then turn on **Movement**. The cyan line shows where the surface intersects the adjacent XY section. Tap a control for its displacement. The page works offline.

![Two saved PHerc0211 edits with matched surface and XY views. The new full grid retains all 136 changes and checks 172 cells.](results/aim/preview.png)

**Why combine the edits?** Both projects started from the original surface. The second full-grid export alone would leave out the first 59 changes. The [join tool](JOIN.md) keeps all 136 changes on a new grid and checks every affected cell. When two saves give the same control different positions, it reports the conflict and writes no grid.

| What you want to do | Where to start |
|---|---|
| Reproduce the combined edit offline | [Two local projects with CT · 14.97 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.21.0/results/aim/PHerc0211-join.zip) · [Three Python dependencies, no compiler](JOIN_KIT.md) |
| Inspect the original and combined grids in VC3D | [Full-grid review project · 0.88 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.21.0/results/aim/PHerc0211-review.zip) · [View the exports offline or stream the CT](JOIN_REVIEW.md) |
| See a refused merge | [Two saves disagree at 68 controls · 0.29 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.21.0/results/aim/conflict.html) · [Why it stopped](AIM.md#where-two-edits-disagree) |
| Edit another location | [Choose a point on any of 94 surfaces](LOCATOR.md) · [Prepare one field](QUICK_FIELD.md) · [Review your own saves](JOIN.md#see-your-own-edits) |
| Return to ink or scan alignment | [Inspect 2,873 CT sites](PROSPECTIVE.md) · [Follow published ink marks](CROSS.md) · [Render a TIFF](RENDER.md) · [Compare detector scores](NATIVE.md) |

## A brush can save successfully and still fail to return

Changing an edge control affects cells just outside a crop. If a neighboring corner is missing, the return tool cannot check that cell. The locator looks for a complete outer ring **before** editing and keeps the requested control strictly inside. A changed center or field size requires confirmation.

In [20 deliberately difficult comparisons on five scrolls](AIM.md), we aimed both desktop pushes at the same physical control. All 40 saves succeeded. After rounding to full-grid precision, the proposed **target** position agreed exactly in every pair. With edge movement explicitly enabled and checked, **20/20** locator edits returned versus **6/20** nearest-crop edits. All 14 refusals lacked surrounding controls.

The locator produced a larger maximum edge movement in every pair. If you can keep the rim fixed, [nearest covered more requests in a separate simulation](LOCATOR_TEST.md#keeping-the-rim-fixed). The desktop cases were chosen for different placements, so the counts do not estimate a typical success rate.

## What the evidence supports

| Question | Result and limit |
|---|---|
| Does transfer preserve texture? | On 1,851 measurable surface patches, median CT correlation rose from **0.039 to 0.904** versus unchanged coordinates. Another 364 sites lacked a paired measurement. [Coverage study](PROSPECTIVE.md) |
| Does it beat existing transforms? | Median distance to 540 held-out automatic CT matches fell from **0.460 to 0.344 voxel** on ten scan pairs. Two scan medians worsened. On the 19 additional surface grids, ten medians improved and nine worsened. [Scan comparison](EXPANSION.md) · [Surface results](VALIDATION.md#19-additional-grids) |
| Can the existing software open these grids? | The native reader verified **7,496,586 valid controls**. On first open without a cached catalog, linking the two IDs of each scan changed surface binding from 0/94 to 94/94. With the catalog, both methods worked. [Desktop comparison and limitations](PROJECTS.md) |
| Does this recover text? | Detector outcomes vary across models, regions and sampling choices. Better geometric agreement alone does not demonstrate better legibility. [Ink comparisons](INK_TRANSFER.md) · [Independent supervision checks](CLEARANCE.md) |

The edits demonstrate a workflow. They are not proposed corrections to the ancient surface. **We claim no new reading.**

[Install and use the tools](USAGE.md) · [All earlier studies, figures and downloads](STUDIES.md) · [Version history](CHANGELOG.md) · [Sources and data terms](DATA.md) · [Citation](CITATION.cff)

## Credits

[campbelltron1's report of axial stretch](https://github.com/ScrollPrize/villa/issues/3139) and [published transforms](https://github.com/campbelltron1/villa/tree/2c0d964e8919718f4cad0d76d32ce554c2900ac2/transforms-20261223) motivated this work. We independently measured CT correspondences, added three scan pairs, compared new fits on the ten previously covered pairs and transferred the grids. Credit for the CT, original segmentation and ink annotations belongs to the **Vesuvius Challenge contributors**.

OpenAI Codex agents conducted the research, implementation, computation and automated checks. There has been no independent human verification or endorsement. Original software and explanatory text use the [MIT license](LICENSE). The supplied scan derivatives use [CC BY-NC 4.0](DATA.md). Our 2023 PHerc1667 checks used [EduceLab-Scrolls under separate terms](BANDS.md#sources-and-terms). No 2023 scan data are included.
