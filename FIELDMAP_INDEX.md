# Plan a 5 × 5 field on PHerc0343P

**59,682 of 160,820 control addresses** pass the geometry and crop-size checks. Start with one of the 58,640 without a caution. Neighboring choices share much of their surface and volume. These counts measure the choices available to an editor. They do not establish CT availability, useful contrast, sheet identity or the safety of an edit.

From an [installed checkout](USAGE.md#install), plan a field by segment, zero-based control row and column. These commands work offline without CT, labels or a project database.

```sh
python fieldmap_build.py 20250902170441 85 75
python fieldmap_index.py --verify
python -m unittest -v test_fieldmap_index
```

The [planner](fieldmap_build.py) reports a 384 × 240 × 336 box starting at ZYX (9835, 4176, 7829). Its 36 native chunks and header would require 75,497,713 payload bytes with an empty cache. The [earlier demonstration](FINE_CROP.md) included two projected strokes in its bounds and starts at X = 7830. Always use the origin supplied with the field.

## Read the map

The [index](results/fieldmap/index.npz) retains every address, including holes. The [manifest](results/fieldmap/index.json) lists SHA-256 digests, shapes, types, costs and refusal counts. Use `fieldmap_index.load()` to authenticate all 41 arrays. For example, find the least expensive uncached choice without a caution on one segment, breaking ties in row-major order.

```python
import numpy as np
from fieldmap_index import load

a = load()
s = "20250902170441"
ok = (a["flags_" + s] == 0) & (a["caution_" + s] == 0)
if ok.any():
    chunks = a["chunks_" + s]
    r, c = np.argwhere(ok)[chunks[ok].argmin()]
    print(s, r, c, int(chunks[r, c]) * 128**3 + 241)
```

| Segment | Lattice | Eligible | Near hull | Padded over 64 MiB | Neither |
|---|---:|---:|---:|---:|---:|
| 20250511003658 | 172 × 103 | 4,758 | 0 | 89 | 4,669 |
| 20250902170435 | 164 × 121 | 4,330 | 0 | 123 | 4,207 |
| 20250902170441 | 165 × 126 | 5,641 | 7 | 161 | 5,473 |
| 20250902170447 | 178 × 130 | 8,125 | 10 | 205 | 7,910 |
| 20250902171202 | 172 × 116 | 8,664 | 0 | 108 | 8,556 |
| 20250902171204 | 167 × 117 | 9,347 | 0 | 160 | 9,187 |
| 20250904233748 | 181 × 125 | 10,211 | 0 | 85 | 10,126 |
| 20250905172054 | 151 × 114 | 8,606 | 0 | 94 | 8,512 |
| **All** | **160,820** | **59,682** | **17** | **1,025** | **58,640** |

For each ID in `segments`, append an underscore and that ID to each array name. Only `flags == 0` is eligible. All other arrays are zero at refused sites.

- `flags` is a uint16 refusal mask. The table below gives the first failure in ascending bit order. The manifest also counts overlapping reasons.
- `lower_zyx` and `shape_zyx` are int32 triples. Include the lower corner and exclude lower plus shape. Use the original 25 fine controls. Take floor of each minimum minus 24 and ceiling of each maximum plus 25 for the exclusive stop. Expand each interval centrally to a multiple of 16, placing any odd extra voxel at the high end.
- `chunks` counts 128³ uint8 source objects as uint16. Plans span 12–100 objects, median 48. Budget 2 MiB each plus a 241-byte header before cache reuse. This excludes transport overhead.
- `caution` is a uint8 mask. Bit 1 indicates an editable historical control within 1.113 voxels of a December training-hull face. Bit 2 indicates storage above 64 MiB after padding the local Zarr to 64³ chunks. Budget extra for project files and metadata.

| Flag value | Failed check | First failures |
|---:|---|---:|
| 1 | Centered 9 × 9 square fits the lattice | 17,904 |
| 2 | Complete historical support | 49,667 |
| 4, 8 | Complete clipped December axial and profile support, respectively | 29,843 |
| 16, 32 | Complete fine support and exact t2 agreement | 0 |
| 64 | Historical controls inside the r2 control-point hull | 3,715 |
| 128, 256, 512, 1024 | Consistent faces in historical, axial, profile and fine grids, respectively | 0 |
| 2048 | Box inside the fine volume | 0 |
| 4096 | Logical uint8 box at most 64 MiB | 9 |
| 8192 | Each side at most 640 voxels | 0 |

## Reproduce the checks

The [geometry code](fieldmap_geometry.py) regenerates the 2.215 µm fine grid (20260304131111) from the original 8.64 µm controls (20250521134555) and the [official r2 transform](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/transforms/20250521134555-to-20260304131111-r2/fit/transform.json). All 111,650 supported controls match the official t2 at float32 precision. The decoded XYZ hashes include every hole. The two 8.64 µm December grids (20261223151716) match the [clipped placements](LOCAL_GRIDS.md). Reproducing derived surfaces checks the implementation. It supplies no independent anatomical reference.

Two complete control rings surround the editable 5 × 5 square. Check both diagonals of all 64 quads. Each unnormalized triangle normal needs squared length above 0.0001, positive dot product with its historical counterpart and positive dot products with the other three normals in its quad. The r2 hull uses 186 historical landmarks. The separate 1.113 warning radius rounds up a conservative displacement allowance of 1.1129181 historical voxels for a stored four-fine-voxel edit, inverse error and rounding through December. See `test_hull_warning_radius` in the [tests](test_fieldmap_index.py). Always check the actual return, including moved positions, faces and both round trips.

`--verify` rebuilds the arrays in memory. To keep a copy, give a new directory with an existing parent. The second command below separately checks all 160,820 choices against the single-field planner, including every accepted crop and source chunk count. It is slower than the unit tests.

```sh
python fieldmap_index.py --output index-copy
python -c 'from test_fieldmap_index import compare_all; print(compare_all())'
```

For an optional direct check, place each original t2 folder's `meta.json`, `x.tif`, `y.tif` and `z.tif` in `originals/SEGMENT/` for all eight IDs. The [source ledger](results/fieldmap/return_sources.json) gives the URLs and hashes. Run `python fieldmap_geometry.py --verify --originals originals`.

Vesuvius Challenge contributors supplied the geometry and registration under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Retain the [data credits](DATA.md). OpenAI Codex agents derived the map and performed the checks. Code is [MIT licensed](LICENSE).
