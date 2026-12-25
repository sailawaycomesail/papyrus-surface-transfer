# Render 2.399 µm CT on a PHerc0814 surface

[ray_fine.py](ray_fine.py) renders one **256 × 256** field directly from [March reconstruction 20260309142202](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0814/volumes/20260309142202-2.399um-0.2m-78keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0/zarr.json). It uses the original 2.399 µm XYZ grids on that volume. The address comes from the [registered v2.8.0 canvas](PITCH_PATCH.md). This lets you inspect a familiar region at fine resolution without downloading the entire volume, surface layers, detector weights or annotations.

## First patch

Use the [core Python environment](USAGE.md#install) from a full checkout. Run from the project root. Each export requires an unused folder inside an existing directory.

```sh
export SCROLL_CACHE="$HOME/.cache/pherc0814-fine"
python ray_fine.py --list
python ray_fine.py 20260225160055 160 928 --check --fetch
python ray_fine.py 20260225160055 160 928 ../fine-example --fetch
python ray_fine.py 20260225160055 160 928 ../fine-repeat --cache-only
```

* `--list` works offline. It shows the seven canvas sizes and the upper-left coordinates of the central 64 × 64 region of each v2.8.0 study tile.
* `--check` prints geometry, validity counts and the exact list of required 64³ CT chunk positions. It reads no CT. Add `--fetch` to retrieve the original four fine mesh files if needed. A blocked cell or missing halo means the entire request is rejected. Choose an interior address.
* A render requires either `--cache-only` or `--fetch`. Only the latter permits network requests. The [decoder](ct.py) caches compressed ranges and shard indices from the Vesuvius Challenge public data server. A missing local file stops an offline run. A chunk explicitly marked absent in a sparse scan has zero fill. The default is two workers, adjustable with `--workers 1` through `--workers 4`.
* To reuse the fine mesh files from an earlier [pitch replay](PITCH_METHODS.md#replay-from-cold-caches), set `RAY_GRID_CACHE` to that replay's scan cache root. It defaults to `SCROLL_CACHE`. The original meshes live under `PHerc0814/segments/` in this cache. The sibling historical t2 mesh cache is unnecessary.

Open `surface.tif` for the center plane, or page through `stack.tif` with a TIFF stack reader. **Keep `valid.tif` with the stack.** A zero in the scan and a pixel excluded by the geometry check can look identical.

## Coordinates and depth

Enter the segment ID, then the zero-based **upper-left row and column** of a 64 × 64 region in the aligned canvas. The origin can be any supported integer pair. For each axis, a dense pixel with local index `i` samples the original control lattice at

```text
control = (4 × origin + i + 0.5) × dense_step     i = 0 … 255
```

| Grids | Registered step | Dense step | Original fine-layer XY level used by the registered canvas |
|---|---:|---:|---:|
| Six coarse-pitch segments | 0.05 | 0.0125 | 0 |
| 46527, segment `20260226000000` | 0.20 | 0.05 | 2 |

The steps are control intervals per pixel. The four dense centers along each axis average to the corresponding aligned center in UV. On the six grids, the new sampling is four times as dense laterally as the supplied level-0 surface layers. On 46527 it returns to the supplied level-0 density. Curvature and local stretching change physical in-plane spacing. The [mesh manifest](results/pitch/sources.json) and [plan](results/pitch/plan.json) specify each grid and registered level.

The command bilinearly interpolates XYZ in level-0 March voxels. It samples CT by trilinear interpolation at `P + d × N`, using float64 positions and directions. The interpolated intensity is cast to float32 and rounded to nearest uint8 with ties to even. Signed depth `d` runs from `−radius` through `+radius` at one voxel (2.399 µm) per step. The default `--radius 10` gives 21 planes spanning ±23.99 µm. Page 10 is exactly the zero-offset geometry. `--radius 1` gives three planes. The maximum radius is 54. The 21 planes here have different physical offsets from the [9 µm detector stack](PITCH_PATCH.md).

## Ray choices and support

Use `--method native`, `--method physical` or `--method guard`. All three sample the same center surface. Their valid regions may differ. For direct comparisons, take the intersection of the valid masks and use the same radius.

| Method | Direction |
|---|---|
| `native` | Cross the row and column tangents from centered differences at ±1 dense pixel, then normalize the cross product |
| `physical` | Same construction with differences at ±4 dense pixels, one registered pixel in each direction |
| `guard` (default) | Start from native directions and apply the [local ray guard](RAY_GUARD.md), limiting displacement at the farthest depth to one March voxel |

The planner requires valid original controls and open [atlas cells](inspect_surface.py) over the full patch and a 14-dense-pixel geometry halo. The atlas describes support in the paired coarse scans. It cannot guarantee signal in this acquisition. Four halo pixels allow centered tangents on a 276 × 276 rectangle. Nine more supply guard context and one supplies the adjacent quads outside the output. Only valid output rays request CT. If any output ray would leave the scan's interpolable extent the command rejects the request before sampling.

The continuous local orientation check applies to all methods. A pixel passes only if all four incident quadrilaterals pass, even along the crop edge. The [guard specification](RAY_GUARD.md) gives the strict absolute and relative margins and the conservative bound over the entire closed depth interval. A failed check can reflect uncertainty. A passing check cannot preclude distant overlaps, establish sheet identity or verify writing. Changing the radius can also change directions and support.

## Files and receipt

| File | Meaning |
|---|---|
| `stack.tif` | uint8 pages in increasing signed depth, then local row and column |
| `surface.tif` | Copy of the middle page |
| `valid.tif` | 256 × 256 uint8, one where every incident quad passed |
| `quad_ok.tif` | 255 × 255 uint8, one for each accepted interior quad, indexed by its upper-left pixel |
| `xyz.tif`, `normal.tif` | Float32 grayscale pages X, Y, Z for positions and unit sampling directions |
| `*.tifxyz/` | Dense March surface in level-0 voxels, with local origin at the first rendered center and scale `[1,1]` |
| `map.json`, `DATA.md` | Source identities, sampling parameters, hashes, support details and data attribution |

Excluded rays have zero CT, zero direction and XYZ `(−1,−1,−1)`. The dense grid preserves these holes. Open it against **PHerc0814 March volume 20260309142202**. A reader that estimates normals from the grid can produce different depth samples. Preserve the supplied directions and mask for analysis. The exported float32 lookups are rounded representations of the sampling geometry.

The receipt uses SHA-256 over the following bytes.

* `source_files_sha256`, `volume_metadata_sha256`, `pitch_sources_sha256` and `pitch_plan_sha256` identify the original mesh files, March level-0 metadata and two released registration manifests. `dense_grid_files_sha256` covers the exported grid files including TIFF containers.
* `geometry_sha256.xyz` and `.normal` cover unmasked row-major `[256,256,3]` arrays in little-endian float64 XYZ order. `.quad_ok` and `.valid` cover the row-major Boolean masks as single bytes. `failed_exterior_quads_rc` records rejected outer quads by local upper-left coordinates, so an index can be −1 or 255.
* `chunk_sha256_zyx` covers each decoded 64³ uint8 CT chunk in ZYX order. `stack_sha256` and `files.*.array_sha256` cover contiguous row-major array bytes after masking, before TIFF encoding. The `Z` in the stack axis code means signed sampling depth. It does not denote the scanner's Z axis.
* `guard_extended` reports statistics on the full 276-square geometry. `max_move_voxels` and `changed_rays` refer to the unmasked output square, with a movement cutoff of 1e−10 voxel for the count. `all_zero_valid_rays` counts geometrically valid rays with no signal at any sampled depth.

## Python and reproducibility

After caching the example, run the following with the same cache variables.

```python
from ray_fine import geometry, render

address = ("20260225160055", (160, 928))
meta, p, n, quads, valid = geometry(*address, method="guard", radius=10)
report, stack, p, n, quads, valid = render(*address, method="guard", radius=10)
assert meta["geometry_sha256"] == report["geometry_sha256"]
print(report["stack_sha256"], stack.shape, int(valid.sum()))
```

Both functions default to offline access. They expose unmasked float64 geometry for verification, including directions at rejected pixels. Use `valid` to select usable samples. Run `python -m unittest -v test_ray_fine` for synthetic checks of physical scale, depth sign, shifted crops, edge rejection, scan bounds, output masks and grid readback. No scan cache or model is required for the tests.

The example at `(160,928)` was an exploratory pilot. With the default settings its guarded stack used 48 previously opened chunk positions, with all 65,536 rays valid. Its stack digest was `2fe8df8f6275a37787337c4c0092beca95f88d92d0f5f5bdfb4481f126e336a5`. The native method passed all 65,025 interior quads, yet two edge rays failed because of an exterior quad. This is a reproducibility example and gives no independent accuracy estimate.

The [native Villa reader](PITCH_VILLA.md) at commit `54e1f07` recovered every pilot XYZ vertex and validity bit for all three methods. Rendering an integer-coordinate window can exclude extra pixels adjacent to holes because interpolation needs a supported cell. In the native pilot, Villa returned 65,533 finite full-raster samples from 65,534 valid stored vertices. All returned positions matched the corresponding exported float32 XYZ values exactly. Use the stored vertices and `valid.tif` for exact lookup.

The scans and segmentations come from the [Vesuvius Challenge contributors](https://scrollprize.org/data). Keep [DATA.md](DATA.md), the receipt and a description of changes with redistributed derivatives under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Original software is covered separately by the [MIT license](LICENSE).
