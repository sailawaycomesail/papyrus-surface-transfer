# Unwrap a strip from your own TIFXYZ

**Already have a surface?** [Save the single Python file](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.33.0/depth_check.py) as `depth_check.py` and [use your own export](#use-your-own-export). No repository checkout, VC3D install or GPU is needed. The script runs locally. It never fetches CT or uploads your work.

**Want to see what it does first?** Look at the orange wedge at the upper right. This is a curved strip of PHerc0343P, sampled 23.4 voxels from an edited surface. Orange marks a gap in the crop. Extending the CT by three rows along Y reveals what was there.

| Original crop | Three more rows of CT |
| --- | --- |
| ![CT strip with a wedge of 574 unavailable samples in orange](results/depth/tight.png) | ![The same layer with the previously unavailable samples restored](results/depth/wider.png) |

Both images use the same gray range, 67–148. In the three-layer stack, all **293,333** previously supported values stayed identical. The **574** new values came from the same scan. [Save the example report](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.31.0/results/depth/example.html) as HTML and open it locally to see the suggested crop and first missing position.

**Using a Zarr volume?** [Read just the required local blocks](ZARR_STRIP.md) directly with the same script, including some compressed and sharded arrays. The [two-block example](ZARR_STRIP.md#run-the-two-block-example) includes all inputs and code in one ZIP.

**Want to locate the affected point in VC3D?** [Follow a ray into the volume](REVIEW_POINTS.md) from a native scale-one export. The review distinguishes absent blocks from a crop that ends too soon.

## Try the real example

Save the [script](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.33.0/depth_check.py) and [16 MB sample ZIP](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.29.0/results/support/PHerc0343P-rescue.zip) in the same folder. Leave the ZIP closed. With [uv](https://docs.astral.sh/uv/) installed, run this from that folder.

```sh
uv run --python 3.14 depth_check.py --example-zip PHerc0343P-rescue.zip --output demo
```

Open `demo/tight/report.html` and `demo/wider/report.html`. In `demo/comparison.json` expect 574 recovered and zero outside afterward. The example verifies the ZIP before reading its data and runs no code from it. The first run of uv may fetch Python and three pinned packages. With these installed, `python depth_check.py` accepts the same arguments. Tested on Linux x86-64, CPython 3.14.4.

## Use your own export

Export an ordinary TIFXYZ directory containing `meta.json`, `x.tif`, `y.tif` and `z.tif`. Use trusted local files. The two inputs must already share one isotropic voxel frame, axis orientation and resolution. Check those against the source before interpreting a result. The script cannot identify a wrong scan, offset or scale.

**Plan from dimensions alone.** Replace `my.tifxyz` and the three example dimensions. Shape is **Z Y X**. The default evaluates the stored control positions. Choose distances in voxels, in the order you want the planes.

```sh
uv run --python 3.14 depth_check.py my.tifxyz --shape-zyx 17998 8595 8595 --offsets -6 0 6 --output plan
```

You can replace `--shape-zyx 17998 8595 8595` with `--zarray scan.zarr/0/.zarray` or `--zarray scan.zarr/0/zarr.json` for a **local level-zero ZYX array header**. This checks geometry only. No compression codec, CT data or cache is needed for the plan. A bounding box cannot say which chunks are downloaded or whether the CT inside contains usable tissue.

**Render a patch.** Supply a local crop and the **X Y Z** voxel coordinate of its first element in the surface frame. If the export uses crop-local coordinates and the origin is unchanged, use `0 0 0`. The example below starts at control row 4, column 7, includes 12 rows and 16 columns and samples 20 intervals per gap. Replace the window and origin with your values.

```sh
uv run --python 3.14 depth_check.py my.tifxyz --ct crop.tif --origin-xyz 3955 3335 9512 --window 4 7 12 16 --subdivide 20 --offsets -6 0 6 --output strip
```

For a closer plan before obtaining CT, pass the same origin, window, subdivisions and offsets with the **crop** shape. Increasing subdivisions can reveal gaps that a control-only pass misses. Windows start at zero. Their normals use neighbors just outside the window where available. A 12 × 16 window at 20 intervals gives 221 × 301 samples per layer, including the outer endpoints.

### Read the result

1. Open `report.html`. Orange in the map means at least one requested offset leaves the crop. Gray-blue indicates missing positions and purple indicates undefined normals. Both are excluded from the checked count. The CT preview shows just one plane. Its display stretch leaves the quantitative stack unchanged.
2. If more CT exists, use **Proposed origin XYZ** and **Proposed size ZYX** to extract a wider crop from the same source. Keep the controls fixed, update `--origin-xyz` and use a new output folder. If those voxels do not exist, narrow the offsets or leave the affected sites masked.
3. Use `depth.tif` in layer, row, column order, with float32 interpolated CT values. `valid.tif` is one wherever a sample is supported. Elsewhere it is zero and depth is NaN. A supported intensity of zero remains valid. For either mode, `status.tif` encodes missing (0), undefined normal (1), supported (2) and outside (3). `report.json` records offsets, bounds, counts, first outside positions and file hashes. Treat reports and previews as private project data.

**Did it help on a real field?** [Report the step that worked or blocked you](https://github.com/sailawaycomesail/papyrus-surface-transfer/issues/new?template=field-report.md). A short description of what you tried and whether it changed the crop you used is enough. Reports are public. Omit files, names, paths and logs.

## Disconnected pieces

For surfaces with [Villa component ranges](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/volume-cartographer/core/include/vc/core/util/QuadSurface.hpp#L570-L572), `meta.json` can list column spans such as `"components": [[0,75],[75,126]]`. Column 75 belongs to the second piece. Each piece uses its own neighbors to estimate normals. The gap between them has no surface. Unlisted columns and interpolated positions across pieces get status 0. Malformed or overlapping ranges stop the run. This requires the source declaration. The tool cannot infer an undeclared cut from appearance.

In a **simulation** we added those ranges to a copy of the otherwise continuous PHerc0343P starter. The previous reader interpolated across the artificial cut, returning 5,757 values there. Excluding those samples was only part of the repair. Separating the edge normals also changed 8,080 retained offset samples. All 24,846 retained values now agree with separate renders of each piece. In the full checkout run `python component_replay.py` with SciPy to repeat the [comparison](component_replay.py). No defect in the original surface is implied.

For direct Python calls use `xyz, ranges = read_grid(folder, with_components=True)` and pass `components=ranges` to `sample_grid`. The original one-value loader refuses a nontrivial split. For 21 layers with suitable spacing and direction, [carry their validity into ink scoring](INK_RESUME.md#use-your-own-stack).

## What the grid measures

The tool uses nonnegative finite float32 XYZ positions and an optional integer `mask.tif`. Zero anywhere in a control's mask block excludes it. Mask dimensions must be integer multiples of the control dimensions. We estimate the column and row tangents with adjacent points, using one side when necessary, then normalize their cross product in that order. Positive offsets follow this normal. Reversing grid order can reverse its sign. For micrometers, divide the desired distance by the isotropic voxel size in micrometers.

We bilinearly interpolate positions and unit normals separately, then normalize each interpolated normal again. Missing contributors with positive weight invalidate the corresponding sample. There is no extrapolation or repair of holes. Trilinear interpolation needs every voxel center with nonzero weight. An exact final center is valid. The lower bounds in the report are inclusive and the upper bounds exclusive.

This is a regular grid in surface parameters. It does **not** reproduce VC3D's default pixel placement, interpolation or fallback at folds. It ignores canvas scale for sampling density and does not transform coordinates. Near holes it can include controls that a renderer requiring complete faces excludes. For example, of 26,875 checked positions in the test below, 521 lacked the full cell required by [Villa's linear grid sampler](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader/src/cpp/grid/points.hpp#L109-L188). Very near boundaries, float32 rounding can change a classification. For the original five-plane result on this project's VC3D fields, use the [312 × 312 workflow](SUPPORT_QUICK.md). Its 535 gaps and this example's 574 refer to different sampling grids.

### Reproduce the checks

- **Real geometry.** Use [PHerc0343, segment 20261007213123](results/local/source/PHerc0343/20261007213123) in the planning command. Against the full dimensions above, no evaluated position falls outside. A simulated tight crop from the mesh bounds (`--origin-xyz 3955 3335 9512 --shape-zyx 1489 1920 2029`) misses 85 positions at +6. The map shows those in orange. Of 45,087 stored positions, 18,197 were missing and 15 lacked a normal. This is a crop example, not evidence of damage to the published scan.

![Control map showing small clusters outside the simulated crop](results/depth/controls.png)

- **Real CT.** The demo uses 78 equal intervals between knots on the directed 5 × 5 edit, making 313 × 313 positions per layer at −23.4, 0 and +23.4 voxels. [Reference tests](test_depth_reference.py) independently decode the source blocks, construct the surface with interpolation matrices and compare against SciPy sampling on the original crop and a 128-row source volume. Run `python -m unittest test_depth_check test_depth_reference` from a [full checkout](USAGE.md#install). These are engineering checks on existing examples. They do not establish sheet identity or detect ink.

### Input limits and provenance

Use an ordinary `tifxyz` export with single-channel, top-left TIFFs. No affine, piece labels, pyramid conversion or anisotropy correction is applied. Export transformed or multi-piece projects into a compatible frame first. CT input can be a ZYX unsigned 8- or 16-bit NPY array, a grayscale multipage TIFF in increasing Z order, or a **complete, raw, unfiltered, C-order** local Zarr v2 array with full-sized edge chunks. Missing chunks stop the render. For compressed, sparse or v3 volumes, use [`--store` where supported](ZARR_STRIP.md#supported-storage) or export a TIFF or NPY crop first.

Keep CT to 256 MiB or less, including padded raw chunks. Use at most 16,777,216 controls, 2,097,152 sampled positions and 16,777,216 depth samples per run. Use 1–128 subdivisions and 1–129 distinct offsets up to 10,000 voxels in magnitude. An output directory must be new and outside source folders.

Script SHA-256 `7d0de81056e2993c47f6dfbce619599f5b5d620382572722f8a86daad64ee906`. The pinned starter hash and data sources are in [the repair instructions](TRY.md). PHerc0343 and PHerc0343P scan and surface data from the Vesuvius Challenge and contributors, including PHerc0343P scan `20260304131111`. The maps, edited surface and resampled layers are derivatives under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). [Data credits](DATA.md) · [MIT software](LICENSE). OpenAI Codex agents developed the code, automated the examples and performed the tests.
