# Check whether a fine CT field can show a small edit

**[Save the offline viewer · 2.07 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.27.0/results/contrast/inspect.html)** · **[Download both editable fields · 33.85 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.27.0/results/contrast/PHerc0343P-contrast.zip)** · [Edit in VC3D](CONTRAST_QUICK.md)

A nonempty crop can contain a constant region exactly where you want to judge a small surface edit. The tool checks the original scan at all 25 control points before you commit to loading a full 5 × 5 field. It keeps **unknown** separate from **flat** and **varying**.

## Try the two recorded edits

Open the downloaded HTML file. Choose **128, 78** and select the dark center square. Step through all 13 slices on any axis. Every voxel is 31. Follow **Inspect nearby field** to row 131 and repeat. To follow both edits through three scans, extract the ZIP and open **`compare.html`**. Both files work without a server or Python.

![Two fields on the same mesh with native fine XY cuts, before and after surface images, and signed differences](results/contrast/fields.png)

The two centers lie on segment `20250511003658` of the PHerc0343P fragment. Starting at the known flat example, we searched only the previously inspected placement warnings on the same mesh. We minimized squared row and column distance among centers with 25 varying cubes, breaking ties by row then column. The new field is three rows away. Ten of 25 original controls overlap. The centers are 484.5 µm apart in 3D. **This selects a different place to inspect. It does not repair the first site.**

| After 48 positive pushes and one save in stock VC3D | Row 128 | Row 131 |
|---|---:|---:|
| Peak fine displacement, at the center | 5.45 µm | 5.45 µm |
| Trilinear center intensity, before → after | 31 → 31 | 123.46 → 141.56 |
| Flat controls, before → after | 9 → 9 | 0 → 0 |
| Original controls above the combined placement threshold | 7 | 2 |
| Changed zero-offset surface pixels out of 97,344 | 51,962 | 90,055 |
| Maximum conversion residual, fine voxels | <0.001761 | <0.001545 |

The point sample uses the unrounded control in each local project. The surface view separately samples a 312 × 312 raster with interpolation between controls. A flat point can coexist with large changes elsewhere in the image. Pixel changes measure response to an imposed test stroke. They do not measure accuracy. Both candidate December transfers remain available. See the [placement check](PAIRED_GAP.md) before using either.

## Check a field of your own

In an [installed checkout](USAGE.md#install), these commands use only local files.

```sh
python contrast_catalog.py --field 20250511003658 123 88
python contrast_probe.py 20250511003658 123 88 --cache fine-cache --plan
```

The [catalog](CONTRAST_CATALOG.md) knows the answer here from bundled cubes. For another field it may know only some controls. Use the [probe](CONTRAST_PROBE.md) for an arbitrary eligible center on any of the eight meshes. It reports the maximum fresh payload and reads a dedicated local cache. The optional command below explicitly permits **up to 3 MiB** of missing payload. At this example address one 2 MiB block plus a 241-byte header suffices to prove a flat neighbor when starting empty.

```sh
python contrast_probe.py 20250511003658 123 88 --cache fine-cache --fetch --max-mib 3
```

A pass requires two different measured intensities at every control. A warning requires a completely observed constant cube at one or more controls. Insufficient evidence stays unresolved. Inspect `status` even after a successful exit. The reported `full_build.command` reuses the cache if you continue. If you end up building everything, prechecking saves **no** full-crop blocks.

## What happened on fresh data

The first selector in the viewer switches between three separate groups. On the two fresh groups, each matrix displays the **complete reference** including any controls that the probe skipped. Choose **9 tests near flat controls**, then row **123, column 88**. The center spans 31–65. Seven neighboring cubes contain only 31. A single block proves three of them constant.

| How the locations were chosen | Fields with a constant cube | Fields missed by looking only at the center | Probe disagreements with the full check |
|---|---:|---:|---:|
| [82 overlapping placement warnings](CONTRAST_CENSUS.md), used during development | 56 | 41 | 0 |
| [8 separated fields](CONTRAST_HOLDOUT.md), one per mesh | 0 | 0 | 0 |
| [9 fields selected near known flat regions](CONTRAST_ENRICHED.md), targeted follow-up | 3 | 3 | 0 |

The eight separated fields cost 93 blocks to screen versus 125 to read every cube. That group gives no evidence about missed flat controls. After seeing the null result, we chose nine more fields to seek failures. We fixed their addresses and protocol before opening their 116 new source blocks. For separate empty caches those nine checks used 74 blocks versus 123 for their full cubes. Unresolved individual controls after an early warning are expected. The groups differ in sampling and overlap. None estimates how often this problem affects a typical scroll.

A constant 13³ neighborhood contains every possible trilinear contributor to that point after movement by at most four fine voxels. Variation in the larger cube alone need not be reachable. The viewer separately checks accessible integer samples and possible interpolation corners. See the [derivation](CONTRAST_CENSUS.md#why-four-voxels). A value of 31 here is present in the stored bytes. No cause for the constant regions is assumed.

## Verify the results

```sh
python contrast_kit.py --verify
python contrast_view.py --verify
python contrast_catalog.py --verify
python contrast_cost.py
python contrast_census.py --verify
python contrast_holdout.py --verify
python contrast_enriched.py --verify
python -m unittest discover -p 'test_contrast*.py'
```

The [source and edit record](results/contrast/route.json) pins the pristine projects, full fine inputs, historical and December CT cuts, saved exports and returned XYZ grids. The [starter instructions](CONTRAST_QUICK.md) cover replay and editing. Optional flags `--fine-cache DIR --coarse-cache DIR` on `contrast_kit.py --verify` reassemble both fine volumes and the paired cuts from existing native caches. Use `--appimage PATH` to explicitly run the [pinned Linux build](FIELD_DESKTOP.md) on temporary copies. Exact image hashes can depend on the renderer and platform.

The reopened exports matched their closed stores. Stock and portable zero-offset images differed by one gray level on 1 and 4 pixels before and after the first edit and on 4 and 8 pixels for the neighbor. The changed-pixel counts agreed. Raw CT and rendered images are distinct. The files include neither expert sheet labels nor an ink reading.

The [Vesuvius Challenge and contributors](https://scrollprize.org/data) supplied the scans and surfaces. Preserve [the credits and source terms](DATA.md) and [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) for data and derivatives. OpenAI Codex agents selected, cropped and measured the CT, exercised VC3D and built the software and viewer. Original code and explanatory text use the [MIT license](LICENSE).
