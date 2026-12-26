# Recover the signed depths of a Villa crop

A fiber can disappear from a comparison because one stack enters the papyrus from the other side. The middle page can also be off by part of a slice. If you have a registered surface and an earlier CT stack at known depths, **one dense Villa render can cover both directions**. This tool picks the matching pages, writes an aligned TIFF, or declines the match when evidence is weak.

[Try the offline matcher](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.12.0/results/bridge/match.html) · [Explore six rendered examples](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.12.0/results/bridge/view.html) · [Read the 32-field test](BRIDGE_TRIAL.md) · [Reproduce the native comparison](BRIDGE_REPLAY.md)

## Start with one patch

Save an HTML link to disk and open it in a browser. The [matcher](BRIDGE_TOOL.md) includes a real example and can process supported local TIFFs. The [comparison viewer](BRIDGE_VIEW.md) lets you scroll through the signed depths, read the underlying bytes and locate the corresponding donor XYZ. Both work offline.

For the command line, extract one kit in a new directory and follow [the short walkthrough](BRIDGE_START.md). Each kit contains a small OME-Zarr volume, its translated TIFXYZ, the corresponding fine reference and the unflipped dense TIFF from Villa. These are three previously examined fields of the same PHerc0841 scroll.

| Kit | Segment | Global row, column | Local row, column | Bicubic stack correlation with fine reference, before → after |
|---|---|---|---|---|
| [A · 7.7 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.12.0/results/bridge/kit-A.zip) | `20260220213127` | 640, 3328 | 15, 18 | 0.016 → 0.951 |
| [B · 6.9 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.12.0/results/bridge/kit-B.zip) | `20260220214732` | 640, 2048 | 15, 18 | −0.092 → 0.932 |
| [C · 6.0 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.12.0/results/bridge/kit-C.zip) | `20260221022814` | 256, 2432 | 16, 17 | 0.007 → 0.951 |

```sh
python -m pip install numpy tifffile
python bridge.py demo A matched
```

In a TIFF viewer, compare the fifth page of `matched/aligned.tif` to the fifth page of `A/reference.tif`. In field A, follow the dark opening and the light curved edge near the middle. The two images come from different acquisitions. In field C, part of the surrounding sheet is dark even in the fine scan.

![Three fields at plane 4 with the fine reference, direction error, correct order, nearest donor XY section and page index key](results/bridge/guide.png)

The strips below each CT image cut through row 64 across the 21 depths. Arrows in XY are projections of the two sampling directions at the marked point. A single XY section cannot certify sheet identity over a surface.

## Why reversing 21 images misses the target

The reference pools four 2.403 µm planes for each output page. Page 0 averages planes 13–16 of 109. The original surface is at index 54. The desired depths are therefore `(4j − 39.5) × 2.403` µm, for `j = 0,…,20`. They run from −94.9185 to +97.3215 µm. The middle page is **+1.2015 µm** from zero. Reversing a centered stack still puts its middle page at zero.

Villa centers 82 pages at index 40.5. A step of `2.403 / 9.366` donor voxels puts both sets of target depths on that lattice. To increase depth along the rendered normal, read indices **1, 5, …, 81**. For the opposite sign, read **80, 76, …, 0**. The latter is a different subset of the same render. Simply reversing the first subset would start at 81. The correct sign depends on the input surface, image orientation and renderer settings.

The denser stack costs 82 samples per ray instead of 21. A reader who already has a correctly phased render and knows its orientation can use that directly.

## Use another crop

The inputs must cover the same row and column addresses with the same in-plane orientation. Map or register your surface first. Use the physical offset of the first reference page, the pitch, the page count and the donor voxel size. The default values below apply only to these PHerc0841 examples. Depth units in these flags are micrometers.

```sh
python bridge.py plan --first-um=-94.9185 --pitch-um 9.612 --count 21 --voxel-um 9.366
```

With a local [Villa CPU renderer](BRIDGE_CLI.md), run the following inside kit A. Choose a new output directory each time. `--row` and `--col` refer to the output raster of the supplied surface. The reference dimensions determine the crop size. The wrapper uses the local OME-Zarr group at level 0, scale 1, without rotation or compositing.

```sh
python -m pip install imagecodecs
python bridge.py render A/crop.zarr A/surface.tifxyz A/reference.tif run-A --row 15 --col 18 --cli vc_render_tifxyz
```

With an existing dense stack from the same plan, skip rendering. Use a multipage grayscale TIFF or a directory of contiguous zero-based numbered files such as `00.tif` and `01.tif`. Python accepts unsigned 8-bit or 16-bit grayscale. These commands use the same matching rule.

```sh
python bridge.py align A/source.tif A/reference.tif picked
python bridge.py align run-A/native A/reference.tif picked-again
```

The sign check needs at least five depths. For incomplete data, pass `--valid mask.tif`, a common two-dimensional 0/1 or 0/255 support mask. Without it the program assumes all pixels usable. Villa can render holes as black, which is indistinguishable from a real dark pixel in the image alone. Use the [native floating-point path](BRIDGE_BUILD.md) to inspect missing samples. Do not combine masks by taking their union.

- `match.json` includes the sampling plan, source indices, support, both scores, hashes and reason. **Forward** means increasing file indices. **Reverse** means decreasing indices. Neither label says which side of a sheet contains text.
- On acceptance, `aligned.tif` contains the selected pages in reference order. Keep `valid.tif` beside it. Masked samples are zero. The output is a grayscale stack with physical offsets recorded in JSON.
- On abstention, the tool returns status 2 and saves only the decision record from the alignment step. If it rendered a new crop, the native inputs remain in `native/`. Check for a missing reference, mismatched addresses, wrong spacing, inadequate contrast or a registration problem. The tool does not shift the surface or fill gaps.

**Direction is only one check.** On PHerc0009B, a one-pixel spatial error still produced a direction in 95 of 104 follow-up comparisons. Always inspect alignment independently. See [the failure cases](BRIDGE_TRIAL.md) before applying an order to a larger area.

## How it fits the research

Field A starts at the same address as [the earlier exported detector region](EIGHT_QUICKSTART.md). This example uses Villa’s native surface interpolation. The earlier detector experiment used its own guarded directions. The two sets of intensities can differ. This release checks how to sample and compare the transferred surface. It does not establish a new reading or a gain in ink detection.

[Data and credits](DATA.md) · [Original scan paths and checks](BRIDGE_REPLAY.md) · [Code license](LICENSE). Scan derivatives are CC BY-NC 4.0. OpenAI Codex agents performed the research, implementation and automated tests.
