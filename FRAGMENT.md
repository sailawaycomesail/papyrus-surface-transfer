# PHerc0500P2 from edge to edge

[Save the explorer · 20.7 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.16.0/results/fragment/explore.html) · [Get the eight-view TIFF](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.16.0/results/fragment/full.tif) · [Try one field on CPU](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.16.0/results/fragment/example.zip) · [Rebuild all maps](FRAGMENT_REPLAY.md)

The previous comparison scored only 248 fields that intersected supervised validation regions. That left most of this fragment blank. This release covers **all 14,024,871 positions with CT signal** on the published fine-scan surface. It adds 9,969,831 scores at locations that the previous field maps did not reach. The input CT, both detector outputs and supervision mask share the same coordinates.

![Central CT layer, earlier coverage and complete eight-view map for PHerc0500P2](results/fragment/surface.png)

**A score is a place to inspect.** The published annotations cover 2,830,770 positions. The remaining 11,194,101 with CT signal have no reference class in this comparison. A bright response there could be ink, texture or an artifact. The map provides no new transcription.

## Find a location and take it back to your tools

1. Save the [single-file explorer](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.16.0/results/fragment/explore.html) and open it locally. Select **C**. At row 4416, column 1088, the CT value is 55, the mirror score is 86 and the eight-view score is 91. The published mark is positive.
2. Download the 128-square crop and compare it with the [small example](FRAGMENT_EXAMPLE.md). Its top left is row 4352, column 1024. The example also contains the neighboring CT and a one-field CPU replay.
3. Select **Ungraded**. A missing reference class must stay unknown. Zoom, record points and [export matching TIFF crops or coordinates](FRAGMENT_VIEW.md). The inspector runs offline.

For a full-resolution overlay, load these tiled LZW TIFFs together, keeping the native orientation. Every file has 6,190 rows and 3,470 columns. Coordinates are zero-based on the level-2 surface of `20250825181859--1`. The in-plane sampling pitch is 8.86 µm.

| Download | Values |
|---|---|
| [Center CT](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.16.0/results/fragment/center.tif) | Central pooled plane of the 21-layer input |
| [Mirror](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.16.0/results/fragment/mirror.tif) | Four views, using axial flips |
| [Full](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.16.0/results/fragment/full.tif) | All eight in-plane symmetries |
| [Signal mask](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.16.0/results/fragment/valid.tif) | 255 where any input layer used by the detector has signal |
| [Window count](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.16.0/results/fragment/coverage.tif) | 2, 4 or 6 contributions on valid positions, zero elsewhere |

Set both score displays to 0–255 and use the signal mask. Zero can mean either a very low score or no prediction. The extra overlap near an edge follows from retaining the last end-aligned window. The [physical transfer grids](P2_GRID.md) link these surface addresses to two other acquisitions of the same fragment.

## What accuracy can we check?

There are two separate comparisons. **Expanding coverage barely moved average precision at known locations.** On the same 2,809,338 positions used in the three-acquisition study, the earlier eight-view score was 0.77955 after conversion to bytes. It became 0.77937 with the surrounding CT. The mirror score changed from 0.76156 to 0.76200. The principal benefit of the larger map is its reach.

**Running eight views instead of four improved the pooled ranking at twice the evaluation count.** On those same positions, average precision (AP) rose from 0.76200 to 0.77937. AP fell in Area 2 and in 47 of 119 fields containing both classes. Inference on the other 129 fields still contributes to the pooled result. A reader planning a local run should inspect the relevant area.

The plate below uses **all** 2,830,770 supervised positions on the fine scan, including another 21,432 outside the common mask. Here AP rose from 0.76302 to 0.78039. The [regrading guide](FRAGMENT_SCORES.md) separates the two populations and reports the change due to added context. [Every field and area](results/fragment/metrics.json) is included.

![Four annotated regions with the same masks for mirror scores, eight-view scores and published marks](results/fragment/regions.png)

## How the maps were checked

- A complete list of [943 stored source tiles](results/fragment/source.json) agreed across independent downloads. The 429 absent addresses use the declared Zarr fill value. Both reconstructions agreed on all 21 pooled CT planes. Every supplied input window from the earlier field study matched.
- We used the published 9 µm detector, a 128-pixel patch, stride 64 and weighted overlap. Of 5,184 possible windows, 3,748 have signal. Eight views take 29,984 model evaluations including the 14,992 also used for Mirror. Both maps reuse shared predictions.
- On 39 CPU control windows spanning earlier fields, new areas and the boundary, individual GPU probabilities differed from CPU by at most 0.0000075. Independently assembling the stored predictions reproduced all five TIFFs pixel for pixel. On [Field C](FRAGMENT_EXAMPLE.md), the CPU example reproduced all 16,384 score bytes for each method.
- These are retrospective results. The marks were already known and adjacent positions are correlated. The work describes one fragment and a specific model. Other scrolls can favor a different schedule, as the [two-scroll comparison](NATIVE.md) shows.

Credit the [Vesuvius Challenge contributors](https://scrollprize.org/data#how-to-cite), [detector authors](https://huggingface.co/scrollprize/ink_9um/tree/7109667e2607db1b90c37c8b09cb876ea7fe7bb1) and [Villa developers](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99). Retain [DATA.md](DATA.md) and this account of the pooling, inference and rendering changes. Derived data and displays use [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Original code is [MIT licensed](LICENSE). OpenAI Codex agents performed the research, implementation and automated verification. No independent human review or endorsement is implied.
