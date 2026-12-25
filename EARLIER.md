# Follow a detector score back to the CT

A score map can suggest where to look. To check the sheet underneath it, you need the original surface position, neighboring fibers and the depth of each sampled plane. These tools let you follow one detector cell from a 2D annotation canvas into a December CT volume on **PHerc0814** or **PHerc0139**.

[Save the offline score browser · 246 KiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.5.0/results/earlier/review.html) · [Study results](#what-changed-on-the-two-scrolls) · [Reproduce the study](EARLIER_METHODS.md) · [Model and scan history](GP_PROVENANCE.md)

## Open a patch

Each download contains 36 adjoining windows on the smooth transfer. Extract the ZIP and open `stack.tif` in a multipage TIFF reader. The **16th page** is the traced surface. Move through the other 25 pages to inspect the layers above and below it. No software installation, model weights or scan server are required to use these files with an existing reader.

| December CT | Download | Pooled row, column | Local stack row, column | Raw score row, column |
|---|---|---|---|---|
| PHerc0814 · 46527 | [4.53 MiB ZIP](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.5.0/results/earlier/46527.zip) | 1134, 1081 | 32, 32 | 2, 2 |
| PHerc0139 · w016 | [4.23 MiB ZIP](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.5.0/results/earlier/w016.zip) | 4985, 2294 | 32, 31 | 2, 1 |

All array indices start at zero. Try the PHerc0814 example. The point at stack row 32 and column 32 lies in score cell (2, 2). That cell covers rows 32–47 and columns 32–47 inclusive. Reading the three channels of `xyz.tif` at the point gives **X 1698.96, Y 3275.53, Z 3484.90** in voxels of volume `20261223201937`. The detector uses the entire 64 × 64 window for context.

| File | Contents |
|---|---|
| `stack.tif` | 26 × 384 × 384 uint8 CT samples. Depth index 15 lies on the surface. Adjacent planes are 7.91 µm apart. |
| `xyz.tif` | 3 × 384 × 384 float32 coordinates at the surface in X, Y, Z order. |
| `logits.tif` | 24 × 24 float32 raw scores. Each entry spans a nominal 126.56 µm square on the UV canvas. |
| `patch.json` | Acquisition, view, point lookup, spatial pitches, signed depth offsets and array hashes. |
| `manifest.json`, `DATA.md` | File checksums, instructions, provenance and data credits. |

The [examples](results/earlier/examples.json) use the largest square available on both supplementary rosters. On each scroll the first qualifying origin in row-major order was chosen before looking at score maps. Both patches measure 3.04 mm across at nominal UV pitch. They illustrate the workflow. They do not summarize validation performance.

![PHerc0814, with the earlier fibers recovered by the two corrections and a gap at unchanged coordinates](results/earlier/46527.png)

![PHerc0139, with a low-density gap across the surface and disagreement between coarse predictions](results/earlier/w016.png)

**Reading the images.** The top row shows the surface in flattened UV coordinates. The middle row cuts the physical volume in XY through the center sample of each mapped patch. The orange line intersects the sampled surface with that plane. Each view follows its own center in 3D, so the underlying Z coordinates differ. Grayscale maps 12–180 to black–white throughout. The bottom row uses one fixed sigmoid color scale for the original, unblended scores. Bright cells cannot establish that a letter is present.

## Sample another location

Save the [browser](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.5.0/results/earlier/review.html) as an HTML file and open it locally. Set the view, tap a cell or enter a pooled row and column. The panel lists all six raw scores, the covered coordinates and a command to render that window. Hatching marks gaps in the selection. The browser includes all 6,848 cells, including 1,119 with no annotated center. It works without a network connection.

To run the command, [install the core tools](USAGE.md#install) in a complete checkout. Set `SCROLL_CACHE` to a writable cache. The first render downloads the necessary public CT ranges. The smooth and opposite views use the released grid. The other four also need the original geometry and calibration data.

```sh
export SCROLL_CACHE=../ct-cache
python ink_patch.py 46527 1134 1081 my-patch --blocks 6 6 --published
python ink_patch.py w016 4985 2294 my-w016 --blocks 6 6 --published
python ink_patch.py 46527 1134 1081 my-axial --view axial
```

The requested point selects the first window of a rectangle aligned to the global model grid. Rows extend down, columns extend right. Each side may contain 1–12 complete windows. Unsupported corners, broken edges and missing tangents can prevent export. Choose a smaller region or use the [21-plane renderer with a support mask](REPLICA.md#open-a-patch) for partial coverage. Always choose a new output folder.

- **CT and XYZ only** are the default. Use any fully supported area of either released canvas.
- **Saved scores** with `--published` are limited to the 428 measured windows. The exporter checks each newly rendered input against its recorded SHA-256 before returning the matching 4 × 4 scores. This mode requires no neural network.
- **New predictions** use the [verified checkpoint and CPU environment](EARLIER_METHODS.md#regenerate-all-six-score-maps). Point `--python` to the interpreter in that environment. The first command below uses the variables from the replay guide. The second verifies the supplied ZIP offline.

```sh
python ink_patch.py 46527 1134 1081 my-inference --checkpoint "$EARLIER_CHECKPOINT" --python "$T"
python earlier_bundle.py verify 46527
```

The exporter writes the three TIFFs when scores are requested, plus `patch.json` and `DATA.md`. To reproduce a ZIP from the first example, run `python earlier_bundle.py pack 46527 my-patch --zip my-copy.zip`. Compare with the [published sizes and hashes](results/earlier/bundles.json).

## What changed on the two scrolls

The [earlier 9 µm comparison](REPLICA.md) used a detector whose developers monitored the two validation regions. Here we ask whether the same direction of change survives a different detector. Youssef Nader’s [GP Scroll 1 weights](EARLIER_MODEL.md) were published in December 2024, before either scroll’s earliest catalogued acquisition in July 2025. These particular scan files could not have informed those weights. We already knew the validation regions and earlier results. The [protocol and window rosters](https://github.com/sailawaycomesail/papyrus-surface-transfer/commit/559b5354acf77f95dcefe8f9d1f4b176bc541d50) were fixed locally before this inference and published with the results.

**Smooth transfer recovered the CT texture in both validation regions. Only PHerc0814 showed a gain in ink average precision.** Its axial correction performed almost as well. A separate set of locations on the same scroll lost 0.0242 AP. On PHerc0139, the detector struggled even on the previous CT. The evidence supports checking the location of a sheet separately from checking ink detection.

![Four comparisons of median CT correlation and detector average precision for unchanged and smooth coordinates](results/earlier/comparison.png)

The primary comparison uses each scroll’s published validation mask. Additional rows use the supervision mask at separate locations, with a gap around the validation windows and no shared CT chunk indices with validation or prior survey sites on that surface. Windows inside a group can still be adjacent. All six inputs share the same support. Nine PHerc0814 validation windows with 9,153 annotated centers failed the geometry check. All w016 validation centers were retained.

| Scroll and region | Windows | Scored cells | Ink / annotated centers | Ink fraction | Median CT correlation, unchanged → smooth |
|---|---:|---:|---:|---:|---:|
| PHerc0814 validation | 70 | 926 | 57,196 / 151,898 | 0.377 | −0.023 → 0.945 |
| PHerc0139 validation | 91 | 1,138 | 41,253 / 178,146 | 0.232 | 0.062 → 0.959 |
| PHerc0814 separate | 107 | 1,518 | 84,842 / 252,966 | 0.335 | −0.010 → 0.938 |
| PHerc0139 separate | 160 | 2,147 | 81,732 / 354,535 | 0.231 | 0.014 → 0.969 |

**Average precision by input.** Each supervised center contributes once to the score cell that covers it. Centers in one cell share a score. The detector produced just 16 scores per input. The calculation groups tied scores without interpolating or normalizing images. Compare columns within each row because ink prevalence varies.

| Scroll and region | Unchanged | Smooth | Axial | Affine | Previous CT | Opposite normal |
|---|---:|---:|---:|---:|---:|---:|
| PHerc0814 validation | 0.3200 | 0.5296 | 0.5280 | 0.5140 | 0.5249 | 0.3521 |
| PHerc0139 validation | 0.2081 | 0.1936 | 0.1981 | 0.1972 | 0.2134 | 0.2206 |
| PHerc0814 separate | 0.4080 | 0.3838 | 0.3580 | 0.3778 | 0.3764 | 0.3422 |
| PHerc0139 separate | 0.1887 | 0.1881 | 0.1936 | 0.1962 | 0.1944 | 0.3641 |

**Where the result is fragile**

- Removing any one validation window preserves the direction of the pooled difference on both scrolls. Inside individual windows containing both classes, smooth AP beats unchanged in only 18 of 33 on PHerc0814 and 17 of 40 on PHerc0139. Pooled ranking also captures differences between regions.
- Moving scores by half a window on both axes still gives 0.4914 AP on PHerc0814 validation for smooth transfer. On the separate PHerc0814 set, shifting the unchanged scores raises AP from 0.4080 to 0.4232. These results limit claims about precise localization.
- Reversing the smooth normal raises PHerc0139 supplementary AP from 0.1881 to 0.3641. This also changes which depths the detector sees. It was a prespecified sensitivity check. Choosing a sign on these results would need a fresh evaluation.
- The model was designed for a different acquisition. Sampling at 7.91 µm pitch cannot recover detail absent from the 9.362 µm CT. These are nonoverlapping inputs with native output cells. The original display pipeline overlaps and blends crops. The prior 9 µm study uses different support and resolution. Neither comparison establishes a new reading.

## Verify the evidence

The [methods](EARLIER_METHODS.md) cover sampling, normalization, labels, the exact model revision, hashes and fresh prediction commands. Two implementations reproduced the same **41,088 float32 logits** on the tested CPU using the same batch order. The [upstream replay](results/earlier/replay.json) records all twelve array hashes. Local single-window predictions can differ by a few floating-point rounding units from paired batches.

| Scroll | Roster and exclusions | CT checks | Scores | Full metrics including AUROC, shifts and majority votes |
|---|---|---|---|---|
| PHerc0814 | [Plan](results/earlier/46527-plan.json) | [Correlations](results/earlier/46527-inputs.json) · [Windows](results/earlier/46527-blocks.json) | [NPZ](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.5.0/results/earlier/46527-scores.npz) | [JSON](results/earlier/46527-metrics.json) |
| PHerc0139 | [Plan](results/earlier/w016-plan.json) | [Correlations](results/earlier/w016-inputs.json) · [Windows](results/earlier/w016-blocks.json) | [NPZ](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.5.0/results/earlier/w016-scores.npz) | [JSON](results/earlier/w016-metrics.json) |

Credit the [Vesuvius Challenge data contributors](DATA.md), the ScrollPrize annotation and alignment teams and Youssef Nader’s Grand Prize team. The derived CT and geometry use CC BY-NC 4.0. Original project code uses MIT. The model weights and annotation masks are obtained separately. OpenAI Codex agents carried out the research and automated checks. There has been no independent human verification.
