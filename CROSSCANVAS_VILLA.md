# Rebuild the 15 Villa geometry maps

[Paired render comparison](PAIRED_RENDERS.md) · [Source pins and counts](results/paired/geometry.json) · [Replay script](crosscanvas_villa.py)

Each map answers a specific question. At a control vertex of the **replacement** mesh, where would Villa sample the **historical** mesh of the same scan? The keys `source` and `target` in the geometry manifest refer to this direction. The label catalog uses the word *target* for the historical render named by the annotation publisher.

## Try one pair

Follow [the Linux CPU setup](NATIVE_SETUP.md#machine-and-dependencies) through `cmake --install` in **Pin source and build once**. In that same Bash shell use the unmodified Villa checkout, commit `54e1f07ad8097953035351f4b1db834ee1d59c99`. The reader build needs space for dependencies. The mapping step runs on CPU without a model. The replay uses [the original driver](canvas_villa.py) from the PHerc0009B check.

```bash
cd "$PROJECT"
export PYTHONPATH="$VILLA/vesuvius/src:$BINDINGS"
export LD_LIBRARY_PATH="$BINDINGS/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
CACHE="$LAB/paired-geometry"
MAPS="$LAB/paired-maps"
nice -n 19 "$VILLA_PY" crosscanvas_villa.py --cache "$CACHE" --output "$MAPS" --fetch --segment 20250831000000
```

The example retrieves eight files totaling 2,982,133 bytes from public S3 into an empty cache. Only `meta.json` and the three XYZ TIFFs for each mesh are requested. Expect `20250831000000.npz`, with **104,548 matched** and **432 unmatched** valid replacement vertices. The map records no labels or image samples.

## Rebuild or verify the full set

```bash
nice -n 19 "$VILLA_PY" crosscanvas_villa.py --cache "$CACHE" --output "$MAPS" --fetch
nice -n 19 "$VILLA_PY" crosscanvas_villa.py --output "$MAPS" --check-only
```

The 120 source files total 556,069,466 bytes. The 15 resulting archives occupied 34,499,725 bytes here. A cached rebuild without existing outputs took 73 seconds with two workers on the test host, with peak resident memory around 1.65 GiB. Resource use varies. Omit `--fetch` to work offline with a complete geometry cache. Each pair is processed separately. A rerun verifies and skips existing maps. To force a fresh calculation, choose a new empty output directory. A hash mismatch stops the run and leaves existing files in place. If a write was interrupted, inspect the named object and use a fresh folder.

`--check-only` needs NumPy, the two Python files and the manifest. It reads existing maps without fetching anything or loading Villa. Each `arrays_sha256` covers array names, dtypes, shapes and row-major contents, including the validity mask. The `npz_sha256` is a reference for the exact archive. ZIP compression may differ while decoded values match. The strict array check can flag toolchain or floating-point differences.

## Account for unsupported vertices

| Scroll | Pairs | All replacement controls | Valid geometry | Matched | Valid but unmatched | Complete mapped cells |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PHerc0139 | 5 | 582,941 | 473,704 | 471,426 | 2,278 | 467,706 |
| PHerc0500P2 | 1 | 56,604 | 38,233 | 38,226 | 7 | 37,699 |
| PHerc0841 | 3 | 151,030 | 107,627 | 107,561 | 66 | 106,161 |
| PHerc1667 | 6 | 3,561,801 | 3,228,883 | 3,228,786 | 97 | 3,217,853 |
| **All** | **15** | **4,352,376** | **3,848,447** | **3,845,999** | **2,448** | **3,829,419** |

Of all replacement vertices, 503,929 already lacked valid geometry. For each remaining vertex, [Villa's mapper](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vesuvius/src/vesuvius/tifxyz_label_transfer/core.py#L888-L1106) queries eight nearby historical vertices using a KD tree and considers triangles of complete adjacent cells. The meshes share a scan frame. We used the identity transform, automatic radius, batches of 8,192 and no seam filling. The radius is 75% of estimated replacement grid spacing here. A valid target vertex can fail to find an eligible triangle within it. A complete mapped cell has four matched corners.

`rows` and `cols` are fractional historical **stored-grid** coordinates. `distance` is the distance from the replacement vertex to the selected triangle in scan voxels. Check `valid` first. For pixel-center lookup with the transfer convention, convert each full-resolution target index `i` to `(i + 0.5) × target_stored / target_full`. Interpolate only inside a complete mapped cell. Convert the result to a continuous historical pixel index by multiplying by `source_full / source_stored` and subtracting 0.5. Annotation offsets require separate treatment. [The PHerc0009B check](CANVAS_VILLA.md) explains the native index convention.

These counts describe mesh support. They cannot verify alignment to a particular sheet or validate an ink label. The map can be locally wrong even if all four corners passed. See the separate [real image comparison](PAIRED_RENDERS.md).

Geometry from [Vesuvius Challenge and contributors](https://scrollprize.org/data), with metadata and derived correspondences under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [data credits](DATA.md) and the [code license](LICENSE). OpenAI Codex agents implemented and checked this replay of Villa's existing algorithm.
