# Reuse the 46527 annotation coordinates on PHerc0814

The 46527 surface lets you look up a pixel from the original **2,130 × 3,455** annotation canvas in the December 9.362 µm CT. The grid preserves missing areas. The renderer exports a mask so that a hole in the trace cannot be mistaken for a dark voxel.

[Download the Villa grid · 1.67 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.4.0/results/replica/PHerc0814-46527.zip) · [Save the offline viewer · 9.17 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.4.0/results/replica/review.html) · [Reproduce the study](REPLICA_METHODS.md)

**What carried over to a second scroll?** On both [PHerc0139 w016](CROSS.md) and PHerc0814, correcting the coordinates improved CT agreement and a fixed detector’s average precision over reusing old coordinates. The smooth correction gave the best median CT agreement on both surveys. For ink detection, a simpler axial correction essentially tied it on w016 and scored higher on 46527. Both annotation regions were monitored during model development. These are results on known data. No new reading is claimed.

![Every survey site and all four December comparisons on each of the two scrolls](results/replica/comparison.png)

## Open a patch

Extract the ZIP and open `PHerc0814-46527-20261223201937.tifxyz` on PHerc0814 volume **20261223201937** in Villa. Keep the credits and manifest. The viewer works independently of Villa. Save the linked HTML file locally and open it in a browser. Select a site, move the depth slider and click a fiber to compare all six values and depth profiles at one UV location. Use the XY overlay to check which layer the trace follows.

For a small example with a missing edge, download the [21-plane TIFF](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.4.0/results/replica/example/stack.tif) and its [support TIFF](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.4.0/results/replica/example/support.tif). With the [project environment](USAGE.md#install), these commands reproduce the two files from the grid and public CT. Use a new destination for each command.

```sh
python replica_bundle.py unpack --grid ../46527.tifxyz
python pooled_grid.py 46527 ../46527.tifxyz 1920 640 ../edge
python pooled_grid.py 46527 ../46527.tifxyz 144 1872 ../site01 --size 48 48
```

Origins are zero-based **row, column** on the pooled canvas. The default is 128 × 128 pixels. Use `--size HEIGHT WIDTH` for rectangles with each side from 2 to 2,048. The renderer fetches the required public CT chunks. In `edge/support.tif`, 9,845 white pixels have sampled depth profiles. The remaining 6,539 are black, with zero placeholders in `stack.tif`. Use the mask even when a sampled voxel is itself zero. All 7,570 annotated pixels in this tile have support.

The same renderer accepts `w016` and the [w016 grid](CROSS.md#open-a-patch). It computes tangents across internal processing blocks. When exact tile reproduction matters, use the original crop bounds because the outer edge uses one-sided differences.

## Compare the same sheet on two scans

![The first, middle and last PHerc0814 survey patches with surface views and XY sections through each mapped center](results/replica/surface.png)

Each of the **24 survey sites** uses a different 48 × 48 patch. All were chosen using geometry and prior access records. The orange lines approximate the surface with triangles. Use the full 21-plane profiles to check the neighboring sheets. The figures use one contrast window throughout.

| Input | Median correlation with earlier 9.362 µm CT | Median correlation with pooled 2.399 µm source |
|---|---:|---:|
| Pooled source | 0.934 | 1.000 |
| Earlier CT | 1.000 | 0.934 |
| December, unchanged coordinates | 0.004 | 0.009 |
| December, axial | 0.868 | 0.863 |
| December, affine | 0.937 | 0.931 |
| December, smooth | **0.953** | **0.945** |

Smooth improved on unchanged and axial at all 24 sites. Affine narrowly led smooth at **site 21**, row 1152, column 2416, by 0.9363 to 0.9349 against the earlier CT. Reversing smooth depth order reduced median correlation with the pooled source to −0.005. All sites had measurable texture. [Site values, reversed comparisons and input hashes](results/replica/survey-ct.json) · [Survey stacks and XY sections · 6.23 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.4.0/results/replica/survey.npz)

## Compare ink detection

We held the [public detector](CROSS_MODEL.md), crop origins, plane offsets, normalization and eight-orientation averaging fixed. All six inputs cover the same 161,051 annotated pixels, including 60,127 marked ink. AUROC is the area under the ROC curve. The within-tile column gives each of the 11 tiles with both classes equal weight. AP pools the annotated pixels with ties preserved.

| Input | Average precision | AUROC | Within-tile AUROC | AP after shifting 64 pixels in both axes |
|---|---:|---:|---:|---:|
| Pooled source | 0.783 | 0.846 | 0.839 | 0.536 |
| Earlier CT | 0.766 | 0.804 | 0.767 | 0.561 |
| December, unchanged | 0.326 | 0.453 | 0.438 | 0.371 |
| December, axial | **0.786** | 0.837 | 0.835 | 0.516 |
| December, affine | 0.776 | 0.814 | 0.814 | 0.519 |
| December, smooth | 0.777 | 0.825 | 0.824 | 0.526 |

![All 17 score maps per condition in the original layout, with holes distinguished from unselected tiles](results/replica/detector.png)

The smooth gain over unchanged coordinates was **+0.451 AP**. Removing any single tile left a gain of 0.391 to 0.513. Smooth improved 10 of 11 individual two-class tiles. At row 1664, column 512 it fell from 0.249 to 0.213 on 11,160 annotated pixels. All 17 single-tile omissions favored axial over smooth on pooled AP. Smooth led axial on four of the eleven individual two-class tiles.

| Annotation subset | Pixels | Unchanged AP | Axial AP | Affine AP | Smooth AP |
|---|---:|---:|---:|---:|---:|
| All 17 tiles | 161,051 | 0.326 | 0.786 | 0.776 | 0.777 |
| At least 128 pixels from training supervision | 77,225 | 0.411 | 0.786 | 0.766 | 0.774 |
| 12 complete tiles | 123,217 | 0.319 | 0.822 | 0.827 | 0.826 |
| 5 tiles touching holes | 37,834 | 0.356 | 0.658 | 0.616 | 0.624 |
| Complete and distant | 40,134 | 0.470 | 0.850 | 0.841 | 0.852 |

**Which correction should I use?** Start with smooth to reproduce the earlier texture. Compare axial when working with the ink model. The ranking changes between complete and partial tiles. Their location, ink prevalence and surrounding tissue also differ, so this comparison cannot assign the change to missing context alone. [Create the alternatives and compare a patch](REPLICA_METHODS.md#compare-corrections).

Every label tile touches previous local CT requests. Neighboring tiles also share context. Keep these results separate from the survey and the [earlier held-out segment experiment](INK_TRANSFER.md), which gave mixed results. AP depends on prevalence, so compare methods **within** a scroll.

[All scores and omissions](results/replica/metrics.json) · [Six matched stacks per tile](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.4.0/results/replica/validation.npz) · [Detector logits](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.4.0/results/replica/scores.npz) · [Original label instructions](REPLICA_LABELS.md)

## Do the scores line up within tiles?

The shifted smooth AP of 0.526 exceeds the positive fraction of 0.373. Circular shifts preserve between-tile differences, and 8,693 shifted positions fall at unsupported input centers. A single shift is a diagnostic and cannot define chance performance.

We added an **exploratory** check after seeing the main results. We kept only complete tiles with both classes, ranked all 16,384 scores within each tile and scaled the ranks to the unit interval. We subtracted the mean rank on annotated background from the mean on marked ink, then averaged these differences equally across tiles. We repeated this calculation at every shared circular shift, holding the annotations fixed. A constant offset in every score on one tile has no effect.

| Case | Complete two-class tiles | Unchanged contrast | Smooth contrast | Other shifts equaling or exceeding smooth at the original position |
|---|---:|---:|---:|---:|
| PHerc0139 w016 | 12 | 0.258 | 0.349 | 3 of 16,383 |
| PHerc0814 46527 | 8 | 0.012 | 0.362 | 20 of 16,383 |

These results support local alignment beyond tile-wide score differences. Neighboring shifts are highly dependent, and wrapping at the tile edges is artificial. The counts are descriptive. We did not move the labels or pick a new offset for evaluation. [All six conditions](results/replica/shifts.json) · [Calculation and direct checks](replica_shift.py)

## Credit and scope

The Vesuvius Challenge segmentation contributors traced `20260226000000-46527_2um_try2`. The scan team, calibration authors, annotation contributors and public detector developers supplied the source material. We transferred the coordinates, rendered the comparisons, produced the detector outputs and wrote the evaluation tools. See [data credits and reuse terms](DATA.md), [source hashes](results/replica/sources.json), [annotation provenance](REPLICA_LABELS.md) and [model provenance](CROSS_MODEL.md). Scan and surface derivatives are [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Original code is MIT. OpenAI Codex agents performed this work and its automated checks. No independent human verification is claimed.
