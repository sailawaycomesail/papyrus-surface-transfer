# Restore the layer order before ink detection

**[Download the offline demo · 4.23 MB ZIP](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.42.0/results/depthink/Restore-pages-v2.41.0.zip)** · [31-second video · 2.45 MB MP4](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.42.0/results/depthink/restore-pages.mp4) · **[Download the repair kit · 5.31 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.41.0/results/depthink/order-kit.zip)** · [Alternate download](DEPTHINK_METHODS.md#alternate-download)

The center CT slice is identical in the two runs below. Only the direction through the stack changes. On PHerc0500P2, average precision fell from **0.4803 to 0.2504** when we reversed depth across 842 overlapping windows. In one of the four regions it went **up**. A bright detector response won’t tell you which end of a new stack belongs first.

If you have a trusted reference, the viewer and Python kit can put the original pages back in order without changing any pixel. A reference can be a small JSON file made before transfer or a stack reproduced from the original CT and surface. You do not need an ink model to repair a file.

## Try a real patch

1. On a computer, extract the ZIP and open `order.html` in a browser with JavaScript enabled. The folder contains the original v2.41.0 viewer, checksums and a captioned example. No internet connection, account or checkout is needed. On a phone, start with the video.
2. Start on **C**. Select **Show marks**. The broad response in the reference map follows many of the marks. Tap a point, then move through the CT at that same pixel. Try **D** to see a strong response where there are no positive labels.
3. Under **Put the pages back**, choose **Sorted by filename** and **Restore order**. Sorting names like 1, 10, 11, …, 2 mixes the interior pages. All 344,064 bytes should match after restoration. Now try **One changed byte**. The tool refuses the file.
4. Choose **Reversed**, then save the input and order card. Open **Check my file** and load both. Save the corrected stack and mask. The two score maps are precomputed for the example. Your file stays local and is never scored in the browser.

For a single file, right-click [the original HTML viewer](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.41.0/results/depthink/order.html) and choose **Save link as**. A normal click can show source code. The captioned video shows an automated trial in an emulated mobile browser.

![Four PHerc0500P2 fields with one common CT section, transferred marks and isolated detector responses before and after changing the depth order](results/depthink/preview.png)

These four examples were selected for geometric coverage before the earlier study. They show **individual** 128 × 128 windows. The 842-window comparison uses overlapping contexts across **all 248** evaluated fields. The [full results](DEPTHINK_METHODS.md) include the opposite result in region 4 and all 129 fields without positive labels.

## Keep a reference when you move a stack

If you have a NumPy stack, use **Check my file → Before the next transfer**. Save the order card separately from the received file. For TIFFs, extract the kit and run the commands below in a new Python environment. The [single script](depthink.py) also works by itself for `record` and `restore`. Use Python 3.12 or 3.14 with NumPy. TIFF support needs tifffile.

```sh
python -m pip install -r requirements.txt
python depthink.py record trusted.tif order.json
python depthink.py restore received.tif order.json repaired --tiff
```

Replace the file names with your own. The card has the shape, SHA-256 of every decoded plane in the supplied order and a checksum of the whole stack. The decoder requires distinct pages and checks every pixel, including fill values. A missing, repeated or changed page stops the operation before any repair. The output directory must be new. See `report.json` for the zero-based input page used for each output page. Original files remain intact.

- Supply depth × row × column uint8, 2–256 planes. Use ordinary C-order `.npy` from `np.save` or one top-left, minimum-is-black, single-channel grayscale TIFF with one image per page. The viewer reads NumPy v1/v2 stacks up to 32 MiB. Python supports up to 256 MiB of decoded stack data and a 260 MiB source file. Use smaller crops if memory is limited. Extra TIFF codecs may be needed for compressed inputs.
- `ordered.npy` and optional `ordered.tif` preserve decoded pixel values. TIFF headers, sidecars and original compression do not carry over. Preserve the original metadata. `record` does not invent a support mask or signed offsets. Carry your mask separately unless you included it through geometry or the Python API.
- A reference in the wrong order preserves the wrong order. Treat the card as a trusted local record. Anyone who can replace both files can change that record. A card can reveal page identity, dimensions and an optional support footprint. Keep it private with the data.

## Already have CT and a registered surface?

Use `python depthink.py geometry region.npz order.json` in the extracted kit, then restore the observed stack with that card. This route needs the known sampling convention. It checks all eight interpolation neighbors for every declared sample, rounds float32 intensities to nearest uint8 with ties to even, and expects zero fill on excluded rays. It will reject different rounding, intensity normalization or a different crop if even a single byte changes.

| Array in `region.npz` | Required convention |
| --- | --- |
| `ct`, `ct_valid` | Isotropic uint8 block and matching boolean coverage in Z, Y, X order. Mark unread voxels false. |
| `origin_zyx`, `voxel_um` | Integer ZYX origin of voxel zero in the block and scalar voxel width in µm. |
| `xyz`, `normals` | Matching row × column × 3 global XYZ voxel positions and signed unit XYZ normals. Preserve the original border stencil. |
| `valid` | Boolean row × column mask of rays usable at **every** depth. |
| `depth_um` | Distinct signed distances along the supplied normals in the desired output order. |

If the distances are missing but the CT and geometry are known, [test candidate settings](PHYSICAL.md) first. A plausible match with residual errors is insufficient for exact page restoration. If neither geometry nor a trusted reference survives, this tool cannot determine which direction is correct.

## Run the repaired TIFF through the detector

Extract the kit, install its requirements and choose a new folder name for each output.

```sh
python depthink.py demo C example --tiff
python depthink.py restore example/received.tif example/order.json restored --tiff
python pair.py restored/ordered.tif --valid restored/valid.tif --plan
```

The demo reconstructs the reference from the actual CT and geometry. It reverses a copy of the archived stack, then restores that copy. Expect output indices 20 through 0, 16,384 supported centers and one window with two planned passes. Try `demo D` in a separate directory for 62 missing rays. The plan reads the TIFF and mask without running inference.

For real inference follow the [Python 3.12 CPU and pinned checkpoint instructions](PAIR.md#start-with-one-patch). Use the same kit files in that environment. No model weights are bundled. The detector requires 21 pages at least 128 × 128, with the intended physical spacing and intensity convention.

```sh
python pair.py restored/ordered.tif scores --valid restored/valid.tif
```

Keep `scores/valid.tif` beside the predictions. The 180° pass rotates the image plane and keeps the depth order fixed. [Reproduce the model comparison](DEPTHINK_METHODS.md) for the exact scope.

**[Report a result or the first step that failed](https://github.com/sailawaycomesail/papyrus-surface-transfer/issues/new?template=field-report.md)**. Did the repaired file load in your own renderer or detector? File type, dimensions and a short description are enough. Please omit private files, cards, paths and credentials.

Vesuvius Challenge and contributors supplied the CT, surfaces and annotations. Data derivatives retain [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). [Credits](DATA.md) · [MIT code](LICENSE). OpenAI Codex agents prepared the software, measurements and guide.
