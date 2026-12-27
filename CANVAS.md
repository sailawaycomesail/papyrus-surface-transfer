# Which render matches these ink labels?

**[Open the historical render with Villa](OPEN_PAIR.md#use-your-catalog)** · [Check a blank label patch](OPEN_PAIR.md)

Use the indexed filename below to check your choice. Villa hides superseded images by default. The reader example selects the label’s own published target and verifies the files needed for one paired crop.

**[Find your segment on this page](#find-your-segment)** · [Direct download failed? Get just the checker](CANVAS_QUICK.md) · [Compare three more scrolls](PAIRED_RENDERS.md)

**[Download the offline checker](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.35.0/results/canvas/check.html)** · **[Get the 8.64 MB starter kit](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.35.0/results/canvas/canvas-kit.zip)** · [Check an existing mirror](CANVAS_GUARD.md#check-your-copy)

If you have a `20260918` label set, open the saved HTML file in a browser and select its segment. Or choose **Identify a local label file** and open `inklabels.zarr/zarr.json`. The page checks the file on your device. It uses no upload or tracking. If your browser shows source text, save the linked file as `check.html` first. If local hashing is unavailable, use the command below.

For PHerc0009B segment `20250919125754`, the label names the historical render ending in `20250820154339.zarr`. The same scan also has a render ending in `20250820154339-t2.zarr`. **Use the historical target for these labels.** The replacement has a different origin and grid. Even resizing the original to the new dimensions leaves visible errors.

[Villa issue #3159](https://github.com/ScrollPrize/villa/issues/3159) reported the problem. [PR #3145](https://github.com/ScrollPrize/villa/pull/3145) addresses mesh discovery. We made a local check for cached render files and tested Villa's existing transfer map against pairs of actual render images. The lookup covers 16 sets across PHerc0009B, PHerc0139, PHerc0500P2, PHerc0841 and PHerc1667. **The texture experiment below covers only PHerc0009B.**

## Find your segment

Use your browser’s **Find on page** with the 14-digit segment ID. In that segment’s `surface-volumes` directory, look for the filename below its scroll name. The dimensions are level 0 rows × columns. These are the historical targets for the **20260918** labels. The `-t2.zarr` files are replacements.

The table identifies the published target. [Verify the local headers](CANVAS_GUARD.md#check-your-copy) before training. Keep any recorded label offset. A matching shape alone cannot verify alignment. The [index](canvas_pairs.json) includes the full paths, offsets and descriptor hashes.

### PHerc0009B

`2.401um-0.35m-77keV-volume-20250820154339.zarr`

| Segment | Rows × columns |
| --- | ---: |
| `20250919125754` | 25,360 × 20,520 |

### PHerc0139

`9.362um-1.2m-113keV-volume-20250728140407.zarr`

| Segment | Rows × columns |
| --- | ---: |
| `20250831000000` | 6,400 × 7,980 |
| `20260108000000` | 6,200 × 8,020 |
| `20260115000000` | 6,040 × 8,160 |
| `20260302000000` | 8,560 × 7,720 |
| `20260317000000` | 5,820 × 5,240 |

### PHerc0500P2

`2.215um-0.4m-111keV-volume-20250526151718.zarr`

| Segment | Rows × columns |
| --- | ---: |
| `20250825181859` | 24,760 × 13,880 |

### PHerc0841

`2.403um-0.22m-77keV-volume-20260319124803.zarr`

| Segment | Rows × columns |
| --- | ---: |
| `20260220213127` | 16,460 × 18,560 |
| `20260220214732` | 18,080 × 18,400 |
| `20260221022814` | 14,660 × 19,100 |

### PHerc1667

`2.399um-0.22m-78keV-volume-20251217075048.zarr`

| Segment | Rows × columns |
| --- | ---: |
| `20240304141531` | 41,600 × 79,600 |
| `20240304144031` | 42,380 × 98,100 |
| `20240304161941` | 41,860 × 102,360 |
| `20251208130119` | 37,420 × 30,340 |
| `20251212185248` | 38,000 × 31,320 |
| `20251223230000` | 37,480 × 32,180 |

**Did this change which file you picked?** [Report the segment ID and what happened](https://github.com/sailawaycomesail/papyrus-surface-transfer/issues/new?template=field-report.md). If the lookup failed, the first step that failed is useful too. Please omit personal details, local paths and files.

## Try one real pair

Extract the starter kit in a new folder. Start there with Python 3.9 or later. The first command works offline. The second gets five public headers totaling 10,384 bytes. The third checks the label and the historical render.

```sh
python3 canvas_guard.py --segment 20250919125754
python3 canvas_fetch.py --cache trial --segment 20250919125754
python3 canvas_guard.py --cache trial --segment 20250919125754
```

Expect `LOOKUP`, then `PASS`. A lookup describes the catalog. A pass checks specific local headers, leaving all pixels, chunks, offsets and mesh content unverified. Never use these partial example stores as training data. The [local guide](CANVAS_GUARD.md) shows how to check a different mirror, distinguish candidates by their hashes and catch a replacement renamed to look like the target.

For a complete descriptor trial, run `python3 canvas_fetch.py --cache trial --headers` and `python3 test_canvas_guard.py --replay trial`. The 80 published descriptors total 163,265 bytes. The trial includes 48 correct selections and 336 refusals spanning replacements, renames, duplicates, other segments and altered bytes. Keep raw descriptors private. Some contain upstream file paths.

## Compare the two renders

In the offline checker, select **Compare 78 windows**. At the first window, look at the vertical strands in the replacement and resized image. Select **Try Villa** and move the divider through a strand. For the closest comparison choose **Smallest gain over affine**. Its two correlations differ by only 0.00104.

![First PHerc0009B window with resize and Villa, then the weakest Villa advantage over an affine map.](results/canvas/preview.png)

We measured how well a patch sampled from the original predicts the texture of the replacement. In each window, all five approaches had the same 4,096 supported pixels. A higher Pearson correlation means more similar texture. The primary view removes slow variations in brightness. The second uses the depth average directly.

| How the old image was sampled | Median detail r | Median depth-mean r | Windows where Villa won on detail |
| --- | ---: | ---: | ---: |
| Same pixel | −0.006 | 0.216 | 78 / 78 |
| Proportional resize | −0.070 | 0.381 | 78 / 78 |
| One global shift | 0.557 | 0.845 | 78 / 78 |
| One affine fit | 0.705 | 0.892 | 78 / 78 |
| Villa local UV map | **0.928** | **0.961** | — |

Every window was scored. Villa's median **paired** gain on detail was 0.999 over resizing and 0.214 over the affine fit. These are medians of within-window differences. The global shift and affine fit used all 87,961 valid mapped vertices, without fitting to the images. The shift over that grid was +34.12 rows and +31.45 columns from replacement to original, in full-resolution pixels. At the 78 window centers, the median local shifts were +40.05 and +32.32. A single shift cannot describe the entire map.

## What this checks

We fixed the [comparison](results/canvas/protocol.md) locally before reading the replacement image windows. We already knew the original fields, the meshes and reports of shifts. We used every origin in the [previous field plan](results/nine/plan.json), with no new label reads. The two images come from one scan. Nearby windows share anatomy. A depth average can combine multiple layers and can hide depth errors. **These results cannot certify sheet identity, ink placement or prediction accuracy.** Do not transfer labels merely by applying the reported shifts.

The [stock Villa replay](CANVAS_VILLA.md) maps replacement vertices to the historical grid. Our check reads continuous coordinates before integer label sampling or any annotation offset. All [312 native index lookups](results/canvas/centers.json) agreed with the corresponding floor operation. This checks the arithmetic. Other renderers can use a different pixel origin. A separate implementation using explicit bilinear weights and a separable Gaussian reproduced all 780 correlations to eight decimal places from the same inputs.

## Reproduce the numbers

The starter includes the two depth sums for each window and [Villa's geometry map](results/canvas/uv.npz). Use a Python environment with the kit's pinned NumPy and SciPy, or run these commands inside the extracted kit with [uv](https://docs.astral.sh/uv/). The first run may fetch the two packages. No GPU, model or full clone is needed.

```sh
uv run --python 3.12 --with-requirements requirements.txt canvas_score.py
uv run --python 3.12 --with-requirements requirements.txt python -m unittest discover
```

For an optional check against all 156 source chunks and two array headers, allow 279 MB of public data in a dedicated example folder. Re-running the first command reuses verified objects and stops on any changed bytes.

```sh
python3 canvas_fetch.py --cache trial --windows
uv run --python 3.12 --with-requirements requirements.txt canvas_score.py --cache trial --all
```

Both routes verify the [per-window results](results/canvas/scores.json). For local stores outside the mirror layout use `--stores ORIGINAL.zarr NEW-t2.zarr` instead of `--cache trial`. [Source keys and hashes](results/canvas/sources.json) give tile origins in level-2 rows and columns. Each root plus `2/0/{row // 128}/{column // 128}` identifies one uncompressed chunk of 109 × 128 × 128 bytes. [sum.u16](results/canvas/sum.u16) holds 78 × 2 × 128 × 128 little-endian unsigned depth sums in C order, original first. The fixed field order and hashes matter.

[Report a result or problem](https://github.com/sailawaycomesail/papyrus-surface-transfer/issues/new?template=field-report.md) with the segment ID, the first failing step or the choice the check changed. A short description is enough. Reports are public. Leave out files, paths and credentials.

**Credits.** Vesuvius Challenge and contributors supplied the catalog, annotations, meshes and render images. Selected metadata, derived coordinates, projections and display views retain [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [data credits](DATA.md) and the [MIT code license](LICENSE). The mapping algorithm belongs to the [Villa project](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99/vesuvius/src/vesuvius/tifxyz_label_transfer). OpenAI Codex agents built the checker and ran the evaluation. This is an independent project without upstream endorsement.
