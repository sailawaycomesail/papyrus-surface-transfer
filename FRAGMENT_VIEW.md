# Explore the full fine scan offline

[Download the standalone explorer](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.16.0/results/fragment/explore.html) · [Study and maps](FRAGMENT.md) · [Source surface](P2_GRID.md) · [Annotation support](P2_LABELS.md)

Save the HTML file and open it locally in a modern browser with JavaScript and built-in deflate decompression. The file contains the complete level-2 footprint of PHerc0500P2 segment `20250825181859--1`, fine scan `20250526151718`. No other files, model or network connection are needed.

## Try a known field and an ungraded area

1. Start at **C**, the same 384 × 384 neighborhood as the [standalone example](FRAGMENT_EXAMPLE.md). The shared probe starts at row **4416**, column **1088**. The CT panel shows pooled plane 10. Choose **Mirror / Full** to compare four views with eight at the same position. **Swap** exchanges the detail layers without moving the probe.
2. Choose **CT / Change**. Orange means Full is lower, green means higher. The display clips at ±32. The readout shows the exact signed difference in bytes. Toggle **Mark outlines** to see the boundaries of published positives over CT or either score.
3. Select **Ungraded**. This opens a 256 × 256 square centered at (2944, 2048), outside the graded mask. Choose **Reference** from a layer menu. The gray area has no reference answer. A bright response there may be a detector error.
4. Tap or drag in the overview to move. Drag either detail to pan or click to hold a point. Use **1:1** to see one source pixel per CSS pixel. With a map focused, arrows step one pixel, Shift with arrows steps 16, **+** and **−** zoom, **0** resets the width to 384 pixels and **Esc** resumes mouse tracking. Enter any zero-based row and column, then press **Go**.

A–D use the original four [preset fields](results/p2/plan.json). The ungraded preset uses the closest intact 256-square block to the canvas center, with corners on the 128 lattice. Selection uses signal and annotation availability only. The overview averages the available CT and scores in 6 × 6 bins. It samples a single address for reference and coverage. Use the detailed probe for measurements.

## What each pixel means

There are **14,024,871 locations with signal** on the 6,190 × 3,470 canvas. Of these, **2,830,770 are graded**, including 602,587 with a positive mark. The remaining 11,194,101 have signal and no grade. Only original annotation support with usable CT can be graded. Missing signal has no interpretable score.

- **CT** shows pooled 8-bit intensity on a display range of 25–155. The export retains all bytes. The export includes only this center plane.
- **Mirror** and **Full** use the same 0–255 display. Each byte is 255 times the detector response, truncated. The two schedules share four views. Differences reflect a change of views on the same acquisition. Higher detector scores alone do not establish ink or greater accuracy.
- **Coverage** counts contributing 128 × 128 windows at each usable pixel. Terminal windows are flush with the last row or column. Orange represents two windows, blue four, and yellow six near the canvas edge.
- **Reference** separates published positives, unmarked graded positions, ungraded positions and missing signal. Outlines stop at the boundary of known marks. They do not fill gaps in the annotations.

## Export original bytes and coordinates

Select **C**, keep the probe at **Center**, set the side to **128** and download the crop. The resulting square starts at (4352, 1024), matching the [standalone example](FRAGMENT_EXAMPLE.md). The 384 setting covers the example’s entire CT input footprint. Choose **Top left** to start a crop at an entered coordinate. Crops shift inward at the edges. Check the inclusive bounds shown above the review list.

Each ZIP contains eight aligned, single-page grayscale TIFFs and `crop.json`. Add the recorded row and column origin to a local TIFF index to recover the global level-2 position. The crop is a direct slice of the already blended maps. The display palette, zoom and mark outlines never affect these files.

| TIFF | Stored values |
|---|---|
| `center.tif`, `mirror.tif`, `full.tif` | Original unsigned 8-bit CT and score bytes |
| `change.tif` | Signed 16-bit Full minus Mirror, without clipping |
| `valid.tif`, `coverage.tif` | Signal mask, 255 when usable, and contributing window count |
| `graded.tif`, `marks.tif` | 255 for known class support and 255 for a positive mark. Ignore marks wherever graded is zero |

**Save point** collects observations until reload or close. **Download CSV** exports global addresses, fractional control positions, original values, counts and grade status. Missing scores and unknown marks have empty cells. Zero is a measured value only where the matching mask permits it.

For each level-2 index `i`, the nominal level-0 surface bin is `[4i, 4i + 4)` and the continuous mesh coordinate is `(i + 0.5) / 5`. These are surface addresses. They are distinct from scanner XYZ. The supervision pyramid samples the first address of the bin. The historical publication offset has already been applied.

## Rebuild the page

From the complete release with the [standard dependencies](requirements.txt), run

```sh
python fragment_view.py --verify
python -m unittest -v test_fragment_view
```

To save another copy use `python fragment_view.py --output ../explore-local.html` with a new filename. The generator uses the five released [fragment TIFFs](results/fragment/), the prior [fine overlay ZIP](results/p2/maps-fine.zip) for its pinned support and marks, and the original field plan. It checks coverage and masking, then packs four lossless byte planes in independently compressed blocks. Verification compares the complete HTML bytes, which can depend on the zlib version. No inference or downloads occur.

The [Vesuvius Challenge contributors](DATA.md) provided the scans, surface and annotations. Keep their attribution and the change description with any redistributed crops. Data and derived images use [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Original software uses the [MIT license](LICENSE). OpenAI Codex agents implemented and tested the explorer. No upstream endorsement is implied.
