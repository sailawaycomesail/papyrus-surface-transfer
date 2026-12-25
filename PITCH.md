# Choose a surface pixel size for the scan

The same pixel step in two surface files can mean **9 µm on one sheet and 37 µm on another**. On the coarser grid, a renderer can skip most of the papyrus texture available in the CT. This matters when a researcher reuses the grid to make a detector input or to line up two scans.

## Try a real field

[Save the first comparison · 5.47 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.8.0/results/pitch/20260225160055.html) · [Get six Villa grids · 803 KiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.8.0/results/pitch/grids.zip) · [Check your own grid](PITCH_TOOL.md)

1. Save the HTML file and open it locally in a browser with JavaScript enabled. It includes three PHerc0814 fields. All inspection and export functions run offline.
2. In field 1, follow the diagonal fibers in the fine scan across the upper half of plane 10. The middle panel shows the December CT enlarged from the native raster. The right panel samples that CT directly at matched positions. Tap a point to line up the crosshairs. Move through depth or select a point on a strip.
3. Select **Detector scores** to see what the same single-window model does on each stack. Each map stays fixed as you change depth. Scores can respond to sheet edges, gaps and other structure. See the [window-boundary comparison](CONTINUOUS.md) before interpreting a response near the edge.
4. Select **Export matched patch**. Extract the ZIP and open its `.tifxyz` directory against **PHerc0814 volume 20261223201937**. The ZIP contains the matched 21-plane CT, plane 10, float XYZ, float detector output, grid, `map.json` and credits. Compare a different region with the [patch exporter](PITCH_PATCH.md), which also supplies signed surface normals.

![Two fields on different PHerc0814 surfaces, with fine-scan reference, enlarged native samples and directly matched December CT, then the paired changes for all 21 fields](results/pitch/comparison.png)

The examples are the first field on each of the two segments with no earlier CT chunk flags. Images use a shared 0–220 gray window. The browser starts at 10–190 and also offers raw 0–255. Both compare the **full 21-plane stacks** using Pearson correlation. The image window never enters the calculation.

## Which grid should I use?

| Need | Use | What stays fixed |
|---|---|---|
| Reopen a saved mask or a tracing | [Original transferred grids](USAGE.md#download-a-scroll) | Existing UV indices and original scale |
| Match one of the six fine-scan layer canvases | [Six TIFXYZ copies](PITCH_GRIDS.md) and [centered sampler](PITCH_PATCH.md) | Stored XYZ and holes, with 20 output pixels per control interval |
| Work with the 46527 annotations | [46527 pooled grid and patch tools](REPLICA.md) | The existing five-pixel convention |
| Choose a physical spacing on another surface | [Standalone Python command](PITCH_TOOL.md) | Original coordinate TIFFs, with a separate scale and UUID on output |

**Do not paste an old annotation straight onto a resized raster.** Use the physical coordinates or convert the UV addresses as described in the [tool guide](PITCH_TOOL.md). Villa's native full raster begins at integer zero. The published layer comparisons sample pixel centers, half a pixel farther on both axes. The dense browser export bakes in that offset. The six full-size grids retain their original control locations. Use the centered sampler to reproduce the exact comparison.

## Inspect every field

Each file is about 5.47 MiB. Each cell below gives the upper-left row and column on the matched canvas. The middle row marked 46527 is the ordinary-spacing control. The reference acquisition has 2.399 µm voxels. Its surface layers can have much larger lateral steps than its voxels.

| Download an offline comparison | Field 1 | Field 2 | Field 3 | Earlier CT flags |
|---|---:|---:|---:|---|
| [20250928235954](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.8.0/results/pitch/20250928235954.html) | 256, 1792 | 128, 2560 | 384, 2048 | Some |
| [20260225160055](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.8.0/results/pitch/20260225160055.html) | 128, 896 | 1536, 384 | 1152, 768 | None found |
| [20260226000000 · 46527](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.8.0/results/pitch/20260226000000.html) | 384, 2944 | 384, 2176 | 768, 2560 | Some |
| [20260226110425](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.8.0/results/pitch/20260226110425.html) | 768, 3200 | 256, 1280 | 640, 1792 | Some |
| [20260226113324](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.8.0/results/pitch/20260226113324.html) | 384, 1536 | 128, 1664 | 256, 2944 | Some |
| [20260226121302](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.8.0/results/pitch/20260226121302.html) | 1536, 2048 | 1536, 1536 | 896, 640 | Some |
| [20260226123353](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.8.0/results/pitch/20260226123353.html) | 128, 512 | 1152, 3712 | 1408, 1920 | None found |

## What improves, and where?

We compared two ways of rendering the same 128 × 128 fields. Both use the same transferred controls, signed normal convention, 21 physical depths and trilinear CT sampling. One samples the native lattice and enlarges it with bilinear interpolation. The other samples directly at the reference addresses. Changing the sampling also changes the finite differences used to estimate normals. We fixed the [sites](results/pitch/plan.json) and [comparison](results/pitch/protocol.json) before requesting the new reference layers.

| Comparison with fine-scan reference | Native median r | Direct median r | Median paired change | Higher at |
|---|---:|---:|---:|---:|
| CT, six coarse grids | 0.8746 | 0.9212 | +0.0503 | 18 / 18 |
| CT, subset without prior CT chunk flags | 0.8576 | 0.9126 | +0.0556 | 6 / 6 |
| CT, ordinary-pitch control | 0.9608 | 0.9576 | −0.0035 | 0 / 3 |
| Detector scores, six coarse grids | 0.3342 | 0.5662 | +0.2655 | 15 / 18 |
| Detector scores, subset without prior CT chunk flags | 0.4825 | 0.6363 | +0.2265 | 4 / 6 |
| Detector scores, ordinary-pitch control | 0.7184 | 0.7714 | +0.0195 | 3 / 3 |

On the six coarse grids, **horizontal first differences** also matched more closely at all 18 sites. Median correlation rose from 0.4203 to 0.6272. Enlarging the native raster with cubic interpolation gave a full-stack median of 0.8672. Choosing a physical pitch from the grid alone and then sampling back to the comparison centers gave 0.9229. This last approach works without knowing the fine-layer lattice. The direct method has the benefit of returning the desired pixel addresses without a second interpolation.

**Keep the failures in view.** On 46527 the native pitch was already near the requested scale. CT agreement fell slightly at every control site. Detector agreement on the six coarse grids fell at `20250928235954-2`, `20260226123353-1` and `20260226123353-2`. In the second illustrated field it fell from 0.679 to 0.424 despite the visibly sharper CT. No independent ink labels were used. These scores cannot establish detection accuracy, writing, sheet identity or a new reading.

## How far does this generalize?

- **Five scrolls, geometry only.** [Paired edge measurements](PITCH_PAIRS.md) show that the six unusual pitches were already present before the December transfer. Their authors may have intended coarse output. The [native Villa test](PITCH_VILLA.md) read 94 separate copies at a requested 9.596 µm. Across two directions per grid, 188 of 188 local medians were within 5% of that target, up from 104. The test used selected windows. Local stretching still varies.
- **One scroll, CT and scores.** All 21 fine reference tiles were absent from the retained history. The geometry was explored earlier. Fifteen sites have some prior CT chunk flags. The six without flags come from two segments. Nearby fields, repeated scans and algorithms sharing geometry are dependent. The counts describe this comparison and should not be extrapolated to other scrolls.
- **Two scans, same physical papyrus.** The fine scan supplies a separate texture reference. The earlier and December 9.362 µm volumes are reconstructions of the same acquisition. All three coordinate systems are linked through the published alignment. See the [replay instructions, control methods and exposure limits](PITCH_METHODS.md).

## Verify offline

In a full [installed checkout](USAGE.md#install), these commands recompute comparisons from the attached arrays and verify the downloads without requesting any CT or weights.

```sh
python pitch_study.py
python pitch_score.py
python pitch_view.py --verify
python pitch_grids.py verify
python pitch_figure.py --verify
python pitch_patch.py 20260225160055 128 896 ../example-0814 --published
```

[CT measurements](results/pitch/study.json) · [Detector measurements](results/pitch/scores.json) · [Independent numerical replay](results/pitch/check.json) · [Build pages](pitch_view.py) · [Data license, authors and AI disclosure](DATA.md)

OpenAI Codex agents performed this work. The code uses the [MIT license](LICENSE). The scans and derived research data retain the original attribution and CC BY-NC 4.0 terms.
