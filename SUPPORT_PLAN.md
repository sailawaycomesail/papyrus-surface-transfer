# Check the support of a five-plane render

A valid 5 × 5 edit can send a deep sample outside its local CT. [support_plan.py](support_plan.py) checks both surfaces and proposes one shared box for rendering. It reads no image data and changes no project. A plan alone cannot verify that a cache contains the required CT.

## Use the planner

Start with an authenticated PHerc0343P fine field from [the field builder](FIELDMAP_BUILD.md) or [the compact workflow](COMPACT.md). Verify its saved edit through the corresponding return path, including the neighboring parent cells. Keep the original crop for project edits and returns.

The API takes complete local XYZ grids as float32 arrays of shape (5, 5, 3). Use the original saved local coordinates before rounding them to a full parent grid. Both grids must be in the same field. The absolute origin is XYZ, the storage shape is ZYX, and the crop covers a half-open range. With those inputs already loaded, the following example checks a shared render.

```python
import support_plan as sp

origin = field["origin_xyz"]
shape = field["shape_zyx"]
report = sp.plan(base, edited, origin, shape)
print(report["status"], report["original"]["edited"]["outside_by_depth"])
if report["status"] == "blocked":
    raise ValueError(report["reason"])

render_origin = report["origin_xyz"]
render_shape = report["shape_zyx"]
render_base = sp.rebase(base, origin, render_origin)
render_edit = sp.rebase(edited, origin, render_origin)
```

* **unchanged** means both grids have sufficient clearance on the original crop.
* **extended** gives an enlarged render-only box. Read the complete range from verified native blocks. Check that the original CT is reproduced byte for byte in its subregion. Use the new origin and the two rebased grids only with that enlarged volume. Leave the source project untouched.
* **blocked** has `result = None` and retains the original box for reference. Do not render that pair as fully supported. The planner records rejected attempts, including any failed fallback. A refusal can reflect the available blocks, size limit, margin or a loss of coordinate precision.

The report's `original` and successful `result` have separate `base` and `edited` measurements. `outside` counts samples strictly beyond the first or last native voxel center in any axis. `near` includes those and every sample with clearance of **0.001 voxel or less**. Both have `_by_depth` lists. `minimum` and `minimum_by_depth` are signed clearances to the closest outer center plane, in fine voxels. A sample counts once per plane, even if it crosses multiple faces. A successful plan requires both resulting near counts to be zero.

`coordinates(grid)` returns local XYZ float64 coordinates with shape (5, 312, 312, 3). `mask(grid, shape_zyx)` returns a Boolean array with shape (5, 312, 312), true outside the closed native support. An exact endpoint is inside that definition and still fails the positive safety margin. Geometry checks are independent of the recorded intensities. A zero-valued voxel, a flat mask and an out-of-bounds position have different meanings.

## Where the samples land

This model is specific to the [linear Villa renderer and phase](FINE_NATIVE.md) used for these fields. The source is PHerc0343P scan `20260304131111`, level zero, 2.215 µm per voxel. The [reader](fine_reader.py) pins the 20714 × 13155 × 13155 ZYX shape and 128³ source blocks. The five signed depths are −51.84, −25.92, 0, +25.92 and +51.84 µm. The first 312 rows and columns of the 390 × 390 raster have fractional control addresses

```text
s = float32(2.215 / 172.8)
phase = float32(2.5 / s) − 389/2 = 0.5338592529296875
address(i) = (i + phase) × s,  i = 0 … 311
```

We use bilinear positions and normalized interpolated vertex normals. The column tangent crosses the row tangent. Tangents use central differences in the interior and a one-sided difference at the edge. These choices follow the [pinned renderer](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/volume-cartographer/apps/src/vc_render_tifxyz.cpp) and [surface coordinates](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/volume-cartographer/core/src/QuadSurface.cpp). The numerical model uses double precision after the scale and phase conversions. The 0.001 reserve is a conservative engineering threshold for this replay. It does not guarantee a particular native implementation's floating-point behavior or identical byte rounding.

The unedited field's 24-voxel guard has a useful geometric interpretation. The bilinear base is a convex combination of the four controls. A unit-normal step can move along any one axis by at most 51.84 / 2.215 ≈ 23.4041 voxels. This leaves at least 0.5959 voxel before editing. An outermost native voxel can legitimately contribute. A later edit can consume the remaining clearance. The check covers the stated discrete raster and five depths. Other offsets, cropped footprints, tangent conventions, bicubic surfaces or wider interpolation kernels need their own support calculation.

## Recovery rules and limits

1. Test the original box. If either surface needs more room, consider both ends of each affected axis. Stay inside the Cartesian product of the original volume blocks, clipped to the scan. The `whole` strategy extends to those block boundaries, retaining one voxel less at a low boundary when necessary to preserve origin parity. Leave other axes alone.
2. If that proposal fails, try `minimal`. Add just enough whole voxels per failing face to exceed the reserve, rounding the added low-side count up to an even number. Both strategies preserve nearest-even addresses, including ties.
3. Refuse a new source block, a side longer than 640 or a logical uint8 volume larger than 64 MiB. `extra_ct_bytes` counts additional logical voxels. It excludes padding of storage chunks, working memory and metadata. `chunk_count` counts native payload blocks. `extra_source_chunks` is zero by design. The proposed region may require rereading the original source blocks if only the cropped project was retained.
4. Require lossless float32 translation for both grids. Compare recovered local coordinates, absolute coordinates and rounded voxel addresses exactly. Recompute the complete sampling arrays after translation and reject any absolute coordinate discrepancy above 10⁻⁸ voxel or a remaining margin violation. Avoid clamping, repeated edges and artificial fill.

Invalid local grids or input boxes raise `ValueError`. The planner checks dimensions, finite values, local face directions and controls within the crop. It cannot identify the specimen, confirm edit provenance, check the surrounding parent mesh or replace the full return and volume verifiers.

To run the synthetic tests, use `python -m unittest -v test_support_plan`. They require only Python and NumPy. The tests cover depth orientation, sloping planes, finite margins, odd origins, source edges, size limits, a lossless fallback and refusals.

The [Vesuvius Challenge and contributors](https://scrollprize.org/data) provide the source volume and geometry under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Retain [the data credits](DATA.md). OpenAI Codex agents developed the checks. Original code is MIT licensed.
