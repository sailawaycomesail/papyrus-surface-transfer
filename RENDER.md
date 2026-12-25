# Sample a December CT volume along a transferred surface

Open either multi-page TIFF in an image stack viewer and step through the 21 layers. **Page 11, at zero-based index 10, follows the transferred surface.** Each page contains 128 × 128 pixels. The two examples are ready to use offline.

| Sample and segment | Centre row, column | December volume | Model | Files |
|---|---|---|---|---|
| PHerc0211 · 20261028201525 | 43, 146 | 20261223201402 · 9.362 µm | Smooth | [TIFF](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.1.0/results/render/PHerc0211/stack.tif) · [Geometry](results/render/PHerc0211/surface.npz) · [Manifest](results/render/PHerc0211/manifest.json) · [Preview](results/render/PHerc0211/preview.png) |
| PHerc1447 · 20250502182142 | 86, 67 | 20261223155235 · 8.640 µm | Affine | [TIFF](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.1.0/results/render/PHerc1447/stack.tif) · [Geometry](results/render/PHerc1447/surface.npz) · [Manifest](results/render/PHerc1447/manifest.json) · [Preview](results/render/PHerc1447/preview.png) |

![PHerc0211 at three signed offsets, with a depth section through the middle row](results/render/PHerc0211/preview.png)

The tick on each face marks the row used for the lower section. That section has depth increasing downwards and an enlarged vertical scale. Each PNG uses the 0.5th and 99.5th percentiles of its whole stack as black and white. The TIFF preserves the interpolated CT values on the native 0–255 scale.

## Render another patch

Run these commands from the [project directory](README.md) with its Python dependencies installed. The [surface atlas](INSPECTION.md) suggests complete squares of control cells. Pass the suggested centre in zero-based row, column order. The renderer uses the exact centre you supply.

```sh
python inspect_surface.py PHerc0211 20261028201525 --cells 8 --at 43 146
python render_patch.py plan PHerc0211 20261028201525 43 146
python render_patch.py render PHerc0211 20261028201525 43 146 my-0211 --size 128 --depth 21 --spacing 1
python render_patch.py render PHerc1447 20250502182142 86 67 my-1447
```

`plan` checks the local archive, mask, interpolation footprint and scan bounds offline. Its chunk count bounds the full enclosing box. `render` fetches metadata, shard indices and only the level-0 chunks touched by trilinear interpolation. It samples one depth plane at a time. The examples needed 15 and 21 chunks respectively. Use `--workers 1` to reduce concurrency from two. The default cache is `../work/prize-progress/render/cache` relative to the script. Set `--cache PATH` to use another location. Add `--cache-only` for an offline replay into a fresh output directory once the needed ranges are cached.

Choose a side length of 16–256 pixels, an odd depth of 3–41 layers and a normal spacing of 0.25–2 CT voxels. At the examples’ scale of 0.05, a 128-pixel side needs eight complete quads. A 120-pixel side fits six. The renderer rejects blocked cells, missing vertices, collapsed or opposed normals, out-of-bounds sampling, all-zero stacks and existing output paths. A conservative 192-chunk limit caps retained decoded CT data at 48 MiB per run, plus temporary arrays and geometry. Reduce the side or depth if the box is too large.

## Locate any voxel in the original scan

The TIFF has axes `ZYX` where Z is local depth along the surface normal. Read it as `stack[depth, row, column]`. For pixel `[r,c]` the control-grid location is `centre_rc + ([r,c] + 0.5 - size/2) * [scale_y,scale_x]`. U increases with column and V with row. The TIFXYZ metadata stores scale in X,Y order. Even-sized rasters place the requested vertex between the four middle pixels. Bilinear interpolation gives the XYZ position of each pixel centre. The physical distance between adjacent pixels can vary across the surface.

The unit normal uses the **column tangent crossed with the row tangent**, from finite differences on the dense surface, as in [demo.py](demo.py). The historical [ink.py](ink.py) uses the opposite order. The signed offset is `(depth_index - depth_count//2) * spacing`. Default layers run from −10 to +10 voxels. Positive depth follows mesh orientation. The sign cannot identify recto or verso, and an offset can reach a neighbouring sheet.

```python
from pathlib import Path
import numpy as np
import tifffile

folder = Path("results/render/PHerc0211")
stack = tifffile.imread(folder / "stack.tif")
d, r, c = 12, 64, 64
with np.load(folder / "surface.npz", allow_pickle=False) as surface:
    xyz = surface["xyz"][r, c] + surface["offset_voxels"][d] * surface["normal"][r, c]
print(stack[d, r, c], xyz[::-1])  # Native intensity and fractional scanner Z,Y,X
```

## Check the examples offline

```sh
python render_patch.py verify results/render/PHerc0211 --atlas
python render_patch.py verify results/render/PHerc1447 --atlas
python -m unittest test_render_patch
```

`verify` checks file hashes, float32 samples, shape, normals and layer origin against the manifest. Adding `--atlas` recomputes the geometry and associated provenance from the local selected surface and mask. The manifests also record the destination URL, per-chunk SHA-256 digests in Z,Y,X order and an uncompressed little-endian float32 digest. An independent interpolation check using SciPy on dense boxes assembled from the cached chunks reproduced all 688,128 float32 values across these two stacks exactly.

Both sites were chosen using geometry and chunk footprints before viewing CT intensities. Neither contributes a validation measurement. The manifests record zero shared chunks with both the curated and prospective study windows, counting each planned block and its two adjacent Z blocks. These checks establish reproducibility of sampling. They cannot establish sheet identity or the presence of ink.

Derived from Vesuvius Challenge CT and segmentation data under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Keep the [attribution, source links and change description](DATA.md) with redistributed data.
