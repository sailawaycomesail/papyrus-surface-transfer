# Continuous detector maps on two scrolls

[Download the offline viewer · 10.4 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.6.0/results/continuous/review.html) · [Export a rectangle](#export-a-rectangle) · [Reproduce the study](CONTINUOUS_METHODS.md)

A detector can give the same sheet two very different scores on opposite sides of a tile boundary. On five fields, the average jump was **19 to 45 times** the nearby change. With overlapping windows and Villa’s Hann weights the ratio was **0.90 to 1.07**. A ratio of 1 means the grid line looks ordinary by this measure.

![Matched CT, isolated scores, overlapping predictions and their spread at the first reserved location on each scroll](results/continuous/comparison.png)

The arrows mark the original boundaries. In the upper row, a bright response stops abruptly at a tile edge. After blending, the high scores form a connected region across that edge. The rightmost panel shows where the overlapping predictions differ most. All score panels use the same scale. These are uncalibrated responses. A smooth map can still follow a fiber or the wrong sheet.

## See it at a single pixel

Save the linked HTML file and open it locally. Start at **PHerc0139 w016, row 4224, column 3584**, where two tile boundaries meet. Turn off the grid and compare the line profiles. Switch to **CT and blend** to check the underlying sheet. **Change and spread** shows the effect of blending and where context matters. Tap the overview to move the cursor. The arrow keys work when a map has focus. No server, model or internet connection is needed.

Each link in the first column downloads an 8-bit TIFF of the blended detector response. The original float scores, CT, support and spread are in the [map archives](results/continuous/index.json). The row and column are the upper-left pixel on the pooled annotation canvas, starting at zero. Every pixel in these five fields has four contributing windows.

| Score TIFF | Row, column | Size | Isolated | Equal overlap | Blur | Hann overlap | CT |
|---|---|---|---:|---:|---:|---:|---:|
| [w016 reserved 1](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.6.0/results/continuous/w016-reserved-1.tif) | 3968, 3328 | 512 × 512 | 31.09 | 18.79 | 8.42 | **0.90** | 0.93 |
| [w016 reserved 2](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.6.0/results/continuous/w016-reserved-2.tif) | 1792, 4352 | 512 × 512 | 18.95 | 11.03 | 6.06 | **0.94** | 1.00 |
| [w016 fresh 1](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.6.0/results/continuous/w016-fresh-1.tif) | 960, 1600 | 128 × 128 | 21.73 | 13.97 | 5.31 | **0.91** | 0.91 |
| [w016 fresh 2](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.6.0/results/continuous/w016-fresh-2.tif) | 960, 1984 | 128 × 128 | 45.09 | 24.79 | 16.39 | **1.07** | 0.95 |
| [46527 reserved 1](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.6.0/results/continuous/46527-reserved-1.tif) | 640, 896 | 256 × 256 | 18.88 | 12.43 | 7.64 | **0.97** | 1.27 |

The last five columns are ratios. For each field, measure the mean absolute one-pixel change across the original 128-pixel grid and divide it by the mean on the parallel lines 16 pixels away on both sides. Include horizontal and vertical lines, weighted by length. At the second fresh location the absolute jump fell from 0.31690 to 0.00781. The matched nearby change went from 0.00703 to 0.00727.

All 622,592 field pixels were included. The three larger regions avoid earlier same-surface detector and survey sites, although some CT chunks were accessed previously. The two small regions avoid all indexed CT history and share a single trace. No labels entered this test. The [selection audit](CONTINUOUS_HISTORY.md) explains what the records can establish. These are five locations, with substantial spatial dependence inside each one.

## Export a rectangle

Install the [core environment](USAGE.md#install) once. For a rectangle wholly inside any field above, use its case, global row and column, a new output directory and the desired height and width. Both examples work offline.

```sh
python continuous.py w016 1013 1654 ../crossing --size 27 29 --published
python continuous.py 46527 640 896 ../pherc0814 --size 256 256 --published
```

Open `review.html` from your export. To inspect a point in the volume, add its local row and column to `origin_rc` in `map.json` for the pooled coordinates. Read the three pages of `xyz.tif` at the same local pixel for X, Y, Z in voxels on the named December CT. Use [PHerc0139 w016](CROSS.md) volume **20261223220525** or [PHerc0814 46527](REPLICA.md) volume **20261223201937**. These are different from the original 2.399 µm scans.

| Export | Meaning |
|---|---|
| `ink.tif` and `score.tif` | 8-bit intensity for display and the original blended float32 scores. Intensity truncates 255 times the score. |
| `support.tif` and `coverage.tif` | 255 marks a supported prediction. Coverage counts contributing windows. Zero intensity alone is ambiguous. |
| `surface.tif` and `xyz.tif` | Plane 10 of the 21 sampled CT planes and the surface coordinates. Zero fills missing CT. Missing geometry is NaN in XYZ. |
| `isolated.tif` and `spread.tif` | One prediction per pixel and the weighted population standard deviation across overlapping predictions. Missing float scores are NaN. |
| `map.json` and `DATA.md` | Origin, axes, array hashes, volume identifiers, sampling, model, terms and credits. |

For a new location, [set up CPU inference](CONTINUOUS_METHODS.md#run-the-detector) and use `--checkpoint`. The maximum request is 1024 × 1024 within the 7020 × 7220 w016 or 2130 × 3455 46527 canvas. The renderer keeps surrounding window context even for a tiny crop. An area without supported predictions returns an error. At partial edges the viewer compares only points supported by both methods. The TIFFs keep the entire available blend.

## Do the maps agree better with ink annotations?

In a separate check, we rescored all **40 previously monitored tiles** on the two scrolls. The same 9 µm hybrid, CT, orientation and scoring rule were used on each side of a comparison. The table gives pooled average precision (AP), where higher means annotated ink ranks nearer the top. The detector authors used these validation regions during development. These numbers cannot establish accuracy on unseen material.

| Scroll | Supervised pixels | Isolated | Equal overlap | Blur | Hann overlap |
|---|---:|---:|---:|---:|---:|
| PHerc0139 w016 | 178,146 | 0.6225 | 0.6627 | 0.6339 | **0.6750** |
| PHerc0814 46527 | 161,051 | 0.7413 | 0.8094 | 0.7434 | **0.8193** |

The largest gains occurred near tile edges. On PHerc0814, AP within eight pixels of an edge rose from 0.6053 to 0.7866. Elsewhere it rose from 0.7718 to 0.8280. The result depends on the metric. On w016, equal weights did better at the edge, and Hann blending lowered the mean within-tile ROC area from 0.7861 to 0.7777.

An **exploratory** run used the earlier eight rotations and reflections per window. With this more expensive inference rule, pooled AP went from 0.7173 to 0.7851 on w016 and from 0.7769 to 0.8231 on 46527. This run reused known regions after we saw the first results. The [full comparison](CONTINUOUS_METHODS.md) includes label counts, phase sensitivity, blur controls and checks against Villa.

The [older 2024 model study](EARLIER.md) tested a different detector and a different question. It found mixed ink results after surface transfer. The present experiment keeps the transferred surface fixed and changes how its detector predictions are combined. Neither study identifies new text.

Credit goes to Vesuvius Challenge contributors for the scans and segmentations, the [ScrollPrize detector authors](CROSS_MODEL.md) and [Villa developers](CONTINUOUS_REFERENCE.md). See [DATA.md](DATA.md) for provenance and CC BY-NC 4.0 data terms. Original software is MIT licensed. OpenAI Codex agents carried out the research, implementation and automated checks. There has been no independent human review.
