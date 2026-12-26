# Match two local CT stacks in a browser

Download [match.html](results/bridge/match.html) and open the saved file in a current browser. The 2.3 MB page includes a real PHerc0841 example, the TIFF reader, the matching code and the exporter. It needs no server, Python installation, Villa installation or internet connection.

**Use this tool only for stacks on the same UV field with the depth convention below.** A successful match cannot verify spatial registration or sheet identity. The [separate stress test](BRIDGE_TRIAL.md#a-deliberate-failure-test) accepted many small lateral offsets. Check the field position and structure independently.

## Try the included example

1. Open the page or choose **Try field A**. It runs the comparison on the source and reference from [kit A](results/bridge/kit-A.zip). The source is an unflipped bicubic Villa render from donor scan `20250821151531`. The reference uses pooled layers from fine scan `20260319124803`. Both refer to segment `20260220213127`, row 640, column 3328.
2. At plane 4, compare the reference with source pages 17 and 64. Use the slider or the `[` and `]` keys to sample other depths. **Mid** jumps to plane 10. On small screens **Size +** expands the three previews into a single column.
3. The expected decision is **Reverse order**. The profile scores are approximately −0.119 forward and 0.948 reverse. Choose **Aligned TIFF** to export the 21 selected pages. Save **Mask TIFF** and **JSON** with the result.

To exercise the file reader separately, extract [kit B](results/bridge/kit-B.zip) or [kit C](results/bridge/kit-C.zip). Select the extracted `source.tif` and `reference.tif` from the same folder, leave the mask empty and choose **Match my files**.

## Use your own stacks

All indices start at zero. Use one grayscale TIFF per input. The page assumes the dense source is centered between pages 40 and 41. Both directions are tested. Its physical step must be 2.403 µm. At a donor voxel size of 9.366 µm this corresponds to a Villa slice step of `2.403 / 9.366` voxels. The physically aligned reference must advance in steps of 9.612 µm, starting at −94.9185 µm and ending at +97.3215 µm. Plane 10 therefore lies at **+1.2015 µm**.

| Input | Pages | Meaning |
| --- | ---: | --- |
| Dense source | 82 | One centered render in a consistent depth order |
| Reference | 21 | Already aligned lateral field in the desired depth order |
| Optional support mask | 1 | Nonzero includes the entire ray in both inputs. Only 0, 1 and 255 are accepted. |

Use matching 128 × 128 top-left rasters, identical row and column directions and the same lateral scale. Resizing, rotating or translating either input changes the experiment. The tool uses stored TIFF page order. It cannot infer physical offsets, pitch, orientation conventions or geometric correspondence from image content. A missing mask asserts complete support. If either stack contains unsupported locations, supply a mask valid across **all** depths of both stacks.

**File limits.** Each input must be at most 8 MiB, classic TIFF in either byte order, unsigned 8-bit single-channel grayscale with black at zero, no compression and no predictor. The reader accepts one or more strips per page and follows the main image directory chain. Every page must be 128 × 128. It checks page and strip counts, in-file bounds and overlaps. It rejects tiles, BigTIFF, transformed orientations, color images, extra channels, unsupported tags, duplicate tags and incomplete stacks. Basic text metadata and resolution tags are ignored. This limited reader cannot interpret general OME or ImageJ dimension mappings. Supply plain multipage TIFFs in the stated order. For a different shape, bit depth, physical spacing or a directory of numbered TIFFs, use [the Python workflow](BRIDGE.md).

## Read the result

The matcher extracts two 21-plane candidates from the original 82 pages. For reference plane `j`, the forward candidate uses `1 + 4j`. The reverse candidate uses `80 − 4j`. Reversing the forward subset alone would instead start at 81, shifting every selected depth by one dense step.

The browser applies the [Python rule](bridge_depth.py). The **profile** score is a cosine over all supported rays after subtracting the mean of each ray across depth. The **spatial** score is a cosine over intensity differences between rows or columns four pixels apart. Both endpoints of a pair must be supported. Each pair contributes at every depth.

The comparison needs at least 64 supported rays, 64 spatial pairs and defined scores in both orders. The winning profile must lead by at least 0.20, reach 0.50 and have a spatial score of at least 0.20. These thresholds have no interpretation as probabilities. The browser accumulates depth-centered dot products with integer sums using `21 × sum(xy) − sum(x) × sum(y)` per ray. The common factor cancels in the cosine. Final floating-point scores can differ from NumPy in the last digits. The decision uses unrounded values.

An accepted result shows the reference, the rejected candidate and the selected candidate. **Abstain** shows both candidate orders for diagnosis and disables all downloads. Inspect the decision record for the reason, full scores and counts. Blue pixels indicate an excluded ray. A malformed input clears the previous result and produces an error.

| Download | Contents |
| --- | --- |
| `aligned.tif` | 21 uncompressed uint8 grayscale pages, selected without interpolation. Excluded pixels are zero. |
| `valid.tif` | One uint8 page, 255 inside support and zero elsewhere. Keep this file to distinguish exclusions from measured zero. |
| `match.json` | Nominal recipe, selected indices, support, score details and decoded SHA-256 hashes when Web Crypto is available. Mask bytes are normalized to 0 or 1 for hashing. |

The output TIFFs have no calibrated physical scale tags. Keep the JSON and your source metadata separately. Local files are read in browser memory. The page contains no remote dependencies, telemetry or persistent browser storage. The exports omit original file names, paths and embedded TIFF metadata. Your downloads remain on your device.

## Rebuild and test offline

From the project directory with NumPy and tifffile installed, run the following commands. The builder reads the local kit A archive, checks decoded source, reference and aligned array hashes, and uses the local [HTML template](bridge_tool.html.in) and [JavaScript](bridge_tool.js). The output path must be new.

```sh
python bridge_tool.py --verify
python bridge_tool.py --output my-match.html
python -m unittest -v test_bridge_tool
```

An extracted kit directory may be supplied as `python bridge_tool.py ./A --verify`. The expected SHA-256 of the example aligned pixels in contiguous plane, row, column order is `9f387448a242377e0318c66068346330edbfc3a8fdf52da7c1278e4661ad83d2`.

With Node.js available, the tests also run the actual JavaScript reader, matcher and writer, check masked outputs byte for byte against Python and reject malformed inputs. A separate test compares the numerical kernel with [32 saved comparisons and 96 controls](BRIDGE_TRIAL.md) using already selected candidate pages, including an in-memory fractional symmetric control. That trial has a different physical pitch. Its saved candidates test the numerical rule independently of the browser’s fixed PHerc0841 recipe.

Vesuvius Challenge example data and derivatives retain the [dataset attribution and CC BY-NC 4.0 terms](DATA.md). Keep those credits with exported examples. The research and implementation used OpenAI Codex agents.
