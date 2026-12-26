# Rebuild the Villa map and check 312 lookups

[The saved field](results/canvas/uv.npz) gives a source row and column for each matched **t2 target vertex** of PHerc0009B. To read it, use NumPy with `allow_pickle=False`. The `rows` and `cols` arrays are in **original stored-grid units**. Check `valid` before sampling. The `distance` array records a 3D distance at each matched vertex, in voxels of the 2.401 µm scan.

Use the optional replay below to reproduce these arrays with [ScrollPrize Villa’s label-transfer code](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99/vesuvius/src/vesuvius/tifxyz_label_transfer). It checks coordinate arithmetic without downloading any CT, render, checkpoint or annotation. It cannot establish where a human marked a rendered image or whether the surfaces follow the same papyrus everywhere.

## Set up the Linux CPU reader

Start in this repository. Follow [the Linux prerequisites, Python environment and CPU build](NATIVE_SETUP.md#machine-and-dependencies) through **Pin source and build once**, stopping after `cmake --install`. Use the original Villa checkout. The driver patch and inference tests in the next section are unnecessary here. The shared environment includes CPU PyTorch, although this check runs no model.

In the same Bash shell, select the unmodified Python source and compiled bindings. The tested setup used CPython 3.14.8, NumPy 2.5.5, SciPy 1.18.1, CPU-only vc_reader and Villa commit `54e1f07ad8097953035351f4b1db834ee1d59c99` on Linux x86-64.

```bash
cd "$PROJECT"
export PYTHONPATH="$VILLA/vesuvius/src:$BINDINGS"
export LD_LIBRARY_PATH="$BINDINGS/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
CACHE="$LAB/canvas-geometry"
```

## Rebuild from eight files

The following command authorizes downloading eight geometry files, **16,817,399 payload bytes** from an empty cache. The [builder](canvas_villa.py) selects only `meta.json`, `x.tif`, `y.tif` and `z.tif` of the original and t2 meshes for segment `20250919125754` in scan `20250820154339`. It checks sizes and [source hashes](results/nine/sources.json), then runs with two workers. For offline use, set `CACHE` to an existing root containing `PHerc0009B/` and omit `--fetch`. Use a new output filename.

```bash
nice -n 19 "$VILLA_PY" canvas_villa.py --cache "$CACHE" --fetch --output "$LAB/uv.npz"
sha256sum "$LAB/uv.npz" results/canvas/uv.npz
```

The [upstream mapper](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vesuvius/src/vesuvius/tifxyz_label_transfer/core.py#L1107) queries eight nearby source vertices, considers adjacent triangles and returns floating-point source coordinates. Both meshes use the same scan frame. We kept identity registration, the KD-tree search, the automatic radius of **54.0125084 voxels** and no seam filling. The radius comes from 75% of the median target grid spacing. It is a permissive correspondence limit. The mapper accepted **87,961** vertices on the 352 × 285 target grid.

The observed archive SHA-256 was `b03bf6ffe54493bc8749cc001f5024ad5b83db276a1e39385fe9bcae45a75222`. ZIP compression can vary. Both scripts also require the same decoded array digest, `7daac94823b42f138432c6cb53b6c8340ad04b54ddd2b08c9f1cc4b25c3a4dce`. This strict replay can flag floating-point or platform changes. It checks the Python sources separately. For the compiled kernel, use the documented build and the lookup check below.

## Check the four central pixels of every field

```bash
nice -n 19 "$VILLA_PY" canvas_centers.py --cache "$CACHE" --uv "$LAB/uv.npz" \
  --plan results/nine/plan.json
```

The [checker](canvas_centers.py) can also use the published field by omitting `--uv`. This step runs offline. It uses all **78** distinct origins in the [plan](results/nine/plan.json) and evaluates a 2 × 2 tile at each, with no full-size label allocation.

1. The 128 × 128 level-2 window center has full-resolution edge coordinate `p = 4 × (origin + 64)` in row, column order. For a zero-based pixel index convention the same point is `p − 0.5`.
2. Evaluate the UV field at `p × target_stored / target_full` with four valid corners. Multiply the result by `source_full / source_stored` to obtain the continuous source edge coordinate. The source grid and full canvas measure 1268 × 1026 and 25360 × 20520. The t2 grid and full canvas measure 352 × 285 and 25333 × 20511.
3. At each of the four neighboring pixels, [Villa’s native transfer kernel](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader/src/cpp/projection/transfer.hpp#L65-L131) checks 3D distance and returns a flat source index. The [linear field sampler](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader/src/vc_reader/resident.py#L123) gives a second path to the source coordinates. It samples at `(index + 0.5) × stored / output`. Scale to full source units and floor each component for the exact index comparison. The source canvas offset is zero.
4. All four neighbors fall inside one UV cell at every site. In exact arithmetic their **pre-floor** mean equals the bilinear value at the center. The checker requires a Euclidean discrepancy below 0.01 full source pixel and the original native index digest.

All **312** lookups had validity 255 and matched the floored coordinates. The maximum discrepancy between the averaged float32 lookup and direct float64 interpolation was **0.001847 full source pixels**. The largest sampled 3D distance was **9.823 voxels** when rounded up. These two values measure different things. The smaller number checks calculations on a shared map. It does not measure registration accuracy. Other renderers may use a different pixel origin.

Original geometry by [Vesuvius Challenge contributors](https://scrollprize.org/data). The correspondence field and derived coordinates are [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [full attribution](DATA.md) and the [software license](LICENSE). OpenAI Codex agents implemented and ran this independent check. No upstream or human endorsement is implied.
