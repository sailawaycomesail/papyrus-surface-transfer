# Inspect two Villa score maps offline

Download the [comparison kit](results/native/compare.zip), extract it and open `example.html` in a browser. The [w029 context inspector](results/native/context.html) is a separate download for reviewing how real neighboring CT changes the same prediction task. Save the HTML locally if a repository preview shows source code. Both pages work offline with JavaScript enabled.

## Compare your own TIFFs

Keep `villa_compare.py`, `villa_compare.html.in` and `native_view.js` together. The converter uses NumPy, tifffile and imagecodecs. The release [requirements](requirements.txt) pin the tested versions. No model, annotation files, GPU or Villa installation is needed. To reproduce the example from the repository or the extracted kit, choose a **new output filename** if `example.html` is already present.

```sh
python villa_compare.py results/native/mirror-area1.tif results/native/weave-area1.tif \
  --names Mirror Weave --output example.html
```

For your own files, replace the inputs and names. Use a crop for a large image. These arguments specify top row, left column, height and width in the shared frame.

```sh
python villa_compare.py first.tif second.tif --names Before After \
  --crop 256 128 512 512 --output review.html
python villa_compare.py --help
```

- Use two upright, single-page, grayscale uint8 LZW TIFFs with black at zero. Both tiled and stripped images work. The converter reads only the strips or tiles touched by the crop. It limits the output to 4,194,304 pixels and 8,192 per side, and each input segment to 16 MiB decoded and 32 MiB encoded.
- If both files have adjacent Villa sidecars such as `first.tif.roi.json`, the tool checks the input string, resolution, parent shape, retained grid and each ROI. It takes the exact intersection of the two rectangles. A single sidecar or conflicting metadata stops the conversion. The recorded input path is never opened.
- Without sidecars, use two equally sized, already aligned images. The upper left is (0, 0) unless you give the common `--origin ROW COL`. All coordinates are zero-based, with row increasing down and column increasing right. No image registration or resizing takes place. Verify that the two maps describe the same surface and scale.

Select a pixel to hold the shared probe. Use **+** and **−** to zoom, drag to pan or use **Fit** to reset. With a map focused, arrows step by one pixel, Shift with arrows steps by 16, **0** fits and **Esc** resumes pointer tracking. **Largest change** selects the first maximum absolute byte difference in row-major order. The change color limits affect only the display.

Use **Save point** to collect locations for review. **Download CSV** includes the shared row and column, each TIFF’s own row and column, both original byte values and B minus A. The list lasts until reload or close. Review files contain the chosen score data and display names. Keep them under the same access and sharing rules as the inputs. The raw path names and sidecar text stay out of the generated HTML.

Try row **366**, column **217** in the example. Both files start at (128, 128) in the parent Zarr array, so file-local (238, 89) reads 93 for Mirror and 114 for Weave. The change is +21. For this case only, add the [Area 1 parent origin](results/native/inputs.json) of (2944, 6784) to the parent address to get (3310, 7001) on the original surface.

The TIFF comparison includes **every byte in the chosen rectangle**. A zero may represent a low score or missing signal. These maps carry no ground truth. A larger value alone cannot show whether a prediction improved.

## Inspect the published context experiment

In [context.html](results/native/context.html), choose a method and switch between the two areas or any of the 42 original fields. Compare **Earlier** with **With neighbors**. Select **Originally 1–3** to isolate locations that previously lacked some of the four overlapping windows. **Inspect field** keeps the same original surface address. Here the coordinates are already absolute on the level-2 surface.

The table for the current selection reports average precision against the released marks. The second table pools both areas for the chosen coverage group. A dash means the selection is empty or lacks one class. The page hides marks outside evaluation support. Both score maps use bytes, and the grayscale panel shows pooled CT plane 10. Zoom changes only the display. The [study](NATIVE.md) and [numerical checks](NATIVE_SCORES.md) explain why the pooled comparison and boundary subset point in different directions. This is a retrospective analysis of a segment monitored during model development.

### Rebuild from the release

The full checkout includes the earlier byte maps and native TIFFs. Point the following commands at a populated [w029 CT and annotation cache](W029_METHODS.md). With a fresh cache, the first two commands download the original inputs. Skip them when those artifacts already exist. The inspector build and verification are offline.

```sh
python w029_ct.py --cache ../w029-ct --fetch --out ../w029.npz
python native_eval.py --labels ../w029-labels --fetch
python native_context.py --ct ../w029.npz --labels ../w029-labels --verify
python -m unittest -v test_villa_compare
```

Replace `--verify` with `--output ../context-rebuilt.html` to write a new file. The generator checks the source CT, coordinates, score and annotation receipts, counts and AP for both methods against [metrics.json](results/native/metrics.json). Verification also compares the complete HTML bytes.

Credit the [Vesuvius Challenge contributors](DATA.md), [Villa developers](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99) and [detector authors](https://huggingface.co/scrollprize/ink_9um/tree/7109667e2607db1b90c37c8b09cb876ea7fe7bb1). The example and study contain derived research data under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Original software uses the [MIT license](LICENSE). OpenAI Codex agents implemented and tested the viewers. No upstream endorsement is implied.
