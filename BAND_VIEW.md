# Inspect a CT band offline

[Download the PHerc0841 inspector](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.18.0/results/bands/review.html) and open the saved HTML in a current browser. If the host shows source text, save it as `review.html`. The file includes all images and code. It uses the browser’s built-in Deflate decoder and runs from disk with no server, external assets or network requests.

**The example simulates a gap.** We took 216 real slices from [PHerc0841 kit B](results/bridge/kit-B.zip), set 96 slices to zero in the left input, and supplied an intact copy of the same CT to the replacement procedure. The black panel at the starting slice is intentional. This demonstrates the workflow on known data. See [the band study](BANDS.md) for the separate evidence on real outages.

## Follow a boundary

1. Choose **Before** to visit Z 12848. Press `]` once to enter the first masked slice. Choose **After** and press `[` once to inspect the opposite boundary. You can also drag the slider or submit absolute Z, Y and X with **Go**.
2. Tap or drag either XY image. Both lower sections follow the same point. Z increases to the right. **Along X** shows X down the image at the selected Y. **Along Y** shows Y down the image at the selected X. Arrow keys move by one voxel in a focused image.
3. Use **128 slices** on a long section to magnify the depth range around the selected point. A move beyond that range recenters it. Choose **All slices** to restore the overview. On narrow screens **Enlarge** stacks the two images.
4. Turn on **Tint replacements** to see which restored voxels came from the alternate source. Amber marks support 1, including replacements that left the numeric value unchanged. Support 0 means unchanged. It says nothing about whether the original signal is usable. The dashed lines show the target interval.
5. Choose **Save point** to record a location and its raw intensities. Select a saved address to return to it. Download the CSV before reloading or closing the page. Points stay in tab memory.

At Z 12897, Y 3152, X 3897 in the example, the two unsigned intensities are 0 and 41. Of the 1,572,864 replacement positions, 108 have zero intensity in both inputs. The voxel pitch recorded for this crop is 9.366 µm per voxel.

## Local exports

- **Slice + section ZIP** includes six uncompressed 8-bit grayscale TIFFs. Each of published, restored and support has one XY slice and one full-depth section. The two-dimensional array axes are YX and either XZ or YZ, in row then column order. The section covers all slices even when magnified.
- **Full stacks ZIP** includes all three 8-bit ZYX arrays as multipage TIFFs. The voxel values are exact. TIFF compression and tags can differ from the inputs.
- Both ZIPs include `report.json` with the selected coordinates, file axes, origins, pitch, target interval, credit and SHA-256 hashes of the three complete decoded ZYX byte arrays. Retain the original study report for processing settings and provenance.
- **Download CSV** records absolute and crop-relative zero-based coordinates, intensities, signed change, support, pitch, simulation flag and decoded hashes. Contrast changes, tints and crosshairs affect only the display. **Auto** uses the 1st and 99th percentiles of nonzero restored values, with a full-range fallback.

## Build a page for another crop

Run at the repository root with Python, NumPy and tifffile from the [project environment](requirements.txt). Some TIFF codecs require imagecodecs. Keep [band_view.py](band_view.py), [band.html.in](band.html.in) and [band_app.js](band_app.js) together. Supply an output directory from [band_guard.py](band_guard.py) as the input. Use a new HTML filename in an existing directory.

```sh
python band_view.py results/bands/example --out my-review.html
python band_view.py --verify
python -m unittest -v test_band_view
```

The builder reads only `published.tif`, `restored.tif`, `support.tif` and `report.json`. Use 1–1024 matching upright single-channel, black-is-zero pages of 128 × 128 unsigned bytes per TIFF. Each TIFF is limited to 64 MiB. The report supplies a nonnegative integer `origin_zyx`, absolute half-open `span` in Z, positive `pitch_um`, text `name` and `credit`, and Boolean `simulated`. Only these six report fields are embedded. The builder derives counts, dimensions and hashes directly from the arrays. It rejects support outside the span, values other than 0 and 1 in the mask, and any intensity changes outside support. It does not run registration, calibration, matching or the replacement safety checks. Inspect the source report as well.

`--verify` checks the three pinned decoded example hashes and compares a fresh in-memory build with [the packaged page](results/bands/review.html). Different zlib versions can change compressed bytes. Use [band_example.py](band_example.py) with `--verify` to trace the example back to kit B. Very large inputs and full-volume downloads need more browser memory, especially on phones.

**The HTML contains recoverable CT bytes.** Keep generated pages and exports under the source data terms. Do not redistribute restricted scans. The bundled crop is a cropped and masked derivative of Vesuvius Challenge PHerc0841 data, credited to the project and contributors under CC BY-NC 4.0. See [source credits and terms](DATA.md). The viewer code was developed by OpenAI Codex agents under the [MIT license](LICENSE).
