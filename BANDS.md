# Check a blank CT band against the original scan

**A check for missing files overlooks 40.4% of the blank positions in the 36 crops that passed our test.** Some chunks are present and contain valid slices next to a long run of zeros. On PHerc1667, the blank bands start two or four slices before a chunk boundary.

[Try the offline inspector · 4.27 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.18.0/results/bands/review.html) · [Download the CPU kit](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.18.0/results/bands/band-kit.zip) · [Use it on your own crop](BAND_KIT.md) · [Check the results](BAND_REPLAY.md)

[Villa issue #3146](https://github.com/ScrollPrize/villa/issues/3146) reported blank slabs in two masked 2023 volumes and pointed to the originals. We measured the slice boundaries, inferred the intensity conversion and built a tool to inspect the missing span in a separate, registered copy. It never edits the published volume. **The original 16-bit reconstruction of the same acquisition supplies the values.** A separate support volume records every replacement, even when its value is zero.

![Real PHerc0841 cross section with 96 slices deliberately concealed and restored. Two separate PHerc1667 tables show accepted and declined crops in each of five bands.](results/bands/comparison.png)

## Inspect one boundary

Save the [single HTML file](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.18.0/results/bands/review.html), open it locally and choose **Before**. Move forward one slice to Z 12849. Both sections show the same coordinates. Turn on **Tint replacements** to see where the alternate begins. [Export a slice or a full stack](BAND_VIEW.md), or [open the local volumes in VC3D](BAND_PROJECT.md).

The image and viewer use **PHerc0841 with a deliberately inserted gap**, cropped from [the earlier CC BY-NC example](BRIDGE_START.md). The intact copy shows how the workflow behaves when the answer is known. The two PHerc1667 scans in the study below are from EduceLab-Scrolls. Their data are not redistributed.

## Five real outages

Coordinates are zero-based, level zero. The stop slice is excluded. At the central tile of each band, we checked every slice in the gap and the 64 slices on each side. The table reports **eight other tiles per band**, chosen on a fixed perimeter. Each crop is 128 × 128 in XY.

| Band | Scan pitch | Z interval | Blank slices | Passed | Newly nonzero positions in outputs |
|---|---:|---:|---:|---:|---:|
| A | 7.910 µm | [4222, 4606) | 384 | 8/8 | 49,904,406 |
| B | 3.240 µm | [1788, 2300) | 512 | 5/8 | 40,851,480 |
| C | 3.240 µm | [2428, 2812) | 384 | 7/8 | 42,730,292 |
| D | 3.240 µm | [11132, 11260) | 128 | 8/8 | 16,288,165 |
| E | 3.240 µm | [19324, 19580) | 256 | 8/8 | 32,943,063 |
| **Total** | | | | **36/40** | **182,717,406** |

Across the 36 accepted crops, the empty spans covered 186,646,528 positions. **75,497,472 fell inside files that existed.** Band D is the clearest example. Every missing position in its eight accepted crops came from a file that returned successfully. See the [exact chunk statuses](results/bands/sources.json).

The other four cases failed the comparison to the surrounding slices. All 4,030,462 discrepancies were at masked zeros. An intensity conversion cannot reconstruct which tissue the publisher intended to exclude. The tool refuses those crops. Even when the surroundings agree, the mask inside an outage remains unknown. A recovered nonzero value need not be papyrus or ink.

## Check against intact slices

We planned 30 tests in separate columns of the same two EduceLab-Scrolls scans. **29 had a stored reference.** We hid 64 consecutive slices in a copy and withheld the reference from the decision. The tool declined two stored cases. All **27 emitted crops matched exactly** over 28,311,552 positions. The remaining planned case (B, tile 27, 35) returned HTTP 404. The tool declined it as well. We exclude this all-fill case from accuracy claims.

| Method on the same 27 cases | Mean absolute error, 8-bit levels | Completely exact crops |
|---|---:|---:|
| Leave the gap at zero | 53.95 | 0 |
| Take the upper byte of the original | 34.28 | 0 |
| Interpolate between the two bordering planes | 22.39 | 0 |
| Apply the measured intensity conversion | **0.00** | **27** |

These locations test the same scan products and conversion. Generalization to a new acquisition remains untested. They do not provide the missing masked reference for the real gaps. We make no claim about legibility. [Review every result and refusal](results/bands/study.json), [replay the tests](BAND_REPLAY.md) or [fit another intensity conversion](BAND_CALIBRATION.md).

## Sources and terms

Data used for the PHerc1667 study were obtained from **EduceLab-Scrolls**, copyright EduceLab / The University of Kentucky. See Parsons, S., Parker, C. S., Chapman, C., Hayashida, M., & Seales, W. B. (2023), [EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT](https://doi.org/10.48550/arXiv.2304.02084). The [dataset terms](https://dl.ash2txt.org/LICENSE.txt) apply separately to those downloads and local outputs. Keep those materials private. This repository supplies original code and non-image aggregate comparisons for PHerc1667’s 2023 scans.

The PHerc0841 example retains the [Vesuvius Challenge credits and CC BY-NC 4.0 terms](DATA.md). The original software and explanatory text are [MIT](LICENSE). OpenAI Codex agents performed the implementation, research and checks. No independent human verification or endorsement.
