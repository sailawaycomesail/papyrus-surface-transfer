# Match one Villa render to a reference stack

This kit contains one local PHerc0841 CT crop, a TIFXYZ surface, the fine reference and a real 82-plane render from [Villa](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99). It works offline once Python, NumPy and tifffile are installed. The supplied TIFFs need no compression codec. No model, GPU, login or extra scan download is required.

## Try it in a minute

Unzip the kit to a new folder. Run the commands there. Replace `A` with `B` or `C` if you downloaded one of those kits. The tested environment used Python 3.14, NumPy 2.5.5 and tifffile 2026.12.12.

```sh
python -m pip install numpy tifffile
python bridge.py demo A matched
```

Open `matched/aligned.tif` beside `A/reference.tif` in your TIFF viewer. Look at the fifth page, index 4. The donor and reference show the same patch acquired on different scans. They have different contrast and resolution. The program writes a new folder, checks the pixels against the supplied result, and preserves the original files.

`matched/match.json` records which source pages it picked and how strongly each direction agreed. `matched/valid.tif` carries spatial support. All rays were checked on these examples. Dark pixels by themselves do not indicate a hole. The exact match to the tested software is a reproducibility check. It cannot prove the correct sheet was traced or identify ink.

## Why the odd-looking page order?

The reference starts 94.9185 µm before the surface and steps by 9.612 µm. Its middle plane sits **1.2015 µm past** the surface. Villa centers its stack around the surface. Simply reversing 21 pages would keep a depth offset.

`python bridge.py plan` prints both sets of zero-based indices. The supplied render uses the native normal. Here the reference runs the other way, so the code selects pages **80, 76, …, 0**. A render with flipped normals would use **1, 5, …, 81**. The match uses image content, without reading a flip flag. Neither direction is universal. If the data give weak or ambiguous evidence, the tool saves a decision record and exports no aligned stack.

## Render again

With the pinned CPU program installed, add imagecodecs for its compressed TIFFs. From the kit directory run

```sh
python -m pip install imagecodecs
python bridge.py demo A fresh --cli vc_render_tifxyz
python bridge.py demo A linear --cli vc_render_tifxyz --mode linear
```

Keep the crop and its surface together. `crop.json` provides the donor XYZ translation, local and original pixel addresses, chunk digests and reference URL. Local coordinates belong to the cropped scan. The two volumes use different voxel sizes.

For another surface, see [the workflow and limitations](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.12.0/BRIDGE.md). Use the correct physical depths, align the two pixel grids, and supply a common support mask if needed. The example parameters are specific to these data.

## Credits

Vesuvius Challenge and contributors. The scan data and derived surfaces and images are [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Keep `DATA.md` for attribution. The [full data notes and source links](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.12.0/DATA.md) give the original credits. This kit crops and translates a registered surface, copies source CT voxels, pools fine layers and supplies a dense render. Project code is MIT licensed. OpenAI Codex agents performed the research, programming and automated verification.
