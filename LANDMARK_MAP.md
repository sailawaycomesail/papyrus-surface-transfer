# Map PHerc0343 location boxes across mesh versions

For a **catalog cell that has passed every sampled check**, start with `accepted` in [dense.npz](results/landmark/dense.npz). Each row gives the zero-based top-left catalog control row and column, then the author's box ID from 1 to 18. These addresses work on all three [clipped December placements](LOCAL_GRIDS.md) of segment `20261007213123`. For a location in the author's raw image, see the [lookup guide](LANDMARKS.md).

The landmarks are Erwin Nieuwlaar's [18 location rectangles](https://github.com/Nieuwlaar/pherc343-first-letters/blob/e8370f1f88a211166056df62ea6fcfffe4a1063e/inputs/concat_w047-w048_R5B2_z9500-11000_letter_boxes.json). They locate regions used in orienting the reading. They contain no pixel labels or character transcriptions. The meshes share ancestry and the historical scan. This is a retrospective geometry check on familiar tissue. It cannot establish ink, a reading, sheet identity or the accuracy of a December placement.

## A quick offline inspection

Run from the repository root. This example finds the cells in box 5 that pass both dense checks and looks up one control in historical and December XYZ. All three placements share control addresses. Coordinates are in the respective volume's level-zero voxels.

```python
import numpy as np
from landmark_map import read_catalog

with np.load("results/landmark/dense.npz", allow_pickle=False) as data:
    addresses = data["accepted"]
    cells = addresses[addresses[:, 2] == 5, :2]
print(len(cells))  # 98
assert ((cells == [50, 146]).all(axis=1)).any()
old, new = read_catalog()
print(old[50, 146])
for method, xyz in new.items():
    print(method, xyz[50, 146])
```

For the four corners use rows 50 and 51 and columns 146 and 147. The existing [7 × 7 example](LOCAL_DEMO.md) spans controls 50–56 and 146–152. All 36 cells pass the five-site check in box 5. Only **27 of 36** pass every interior check on both diagonals. At cell `[51,149]` the NW–SE interpolation has 69 failing atlas sites. The opposite split has zero there.

## Replay and verify

Use the repository [requirements](requirements.txt). Only the explicit fetch command accesses the network. Skip it if the five external files are already present in their original `inputs/` and `outputs/` paths under `reference/`. The loader verifies every SHA-256 before parsing the submission. The catalog grid and December archive are pinned separately. No scan or model is required.

```bash
python landmark_fetch.py --fetch reference
python landmark_fetch.py --verify reference
python landmark_map.py --source reference --verify
python landmark_dense.py --source reference --verify
python -m unittest test_landmark_map test_landmark_dense
```

To regenerate separately, replace `--verify` on the two mapping commands with `--output new-map` and `--output new-dense`, respectively. Use fresh destinations. The dense check always reads the pinned, released [five-site address list](results/landmark/cells.json). It leaves that list unchanged. The tests run offline with the published outputs and synthetic meshes. Verification checks JSON bytes, array types and shapes, missing values and all discrete results. Absolute tolerance for float arrays is 2 × 10⁻⁸. ZIP compression bytes may vary.

## Geometry and rejection rules

The historical [catalog grid](results/local/source/PHerc0343/20261007213123/meta.json) measures 133 × 339 controls. The [submission mesh](https://github.com/Nieuwlaar/pherc343-first-letters/tree/e8370f1f88a211166056df62ea6fcfffe4a1063e/outputs/concat_w047-w048_R5B2_z9500-11000.tifxyz) measures 128 × 336. Compare XYZ in volume `20250521140437` at 8.64 µm per voxel before any transfer to `20261223155043`. A submission address `(row, column)` gives raw `(x, y) = (20 × column, 20 × row)`. Use the raw canvas directly. The displayed submission image has flips and a crop. Neither image pixels nor control indices can simply be copied between meshes.

[The mesh search](landmark_mesh.py) uses only complete quads. For each diagonal independently, minimize Euclidean distance over closed triangles. The nearest cell centroid supplies an attainable upper bound via its closest corner. Expand it by the branch allowance and maximum cell radius, then screen candidate cell bounding boxes. Test triangle interiors and clamped edges. Interpolate grid coordinates with barycentric weights. Ties within 10⁻⁹ voxel use row-major cell order, then triangle order.

[The base map](landmark_map.py) tests the four historical corners and the arithmetic mean of their XYZ values. For every site, project onto both submission triangulations, then return each contact to both full historical triangulations. Clipping comes later so nearby alternatives outside the retained region can still be detected. The following flags can overlap. A cell passes for a box only with code zero.

| Bit value | Reason for rejection |
|---:|---|
| 1 | Incomplete historical quad. No additional flags are assigned. |
| 2 | At least one control missing from the shared clipped support. |
| 4 | A forward contact farther than one historical voxel. |
| 8 | The two projected submission addresses differ by more than 0.1 control interval in Euclidean distance. |
| 16 | Any of the four return addresses differs from the original by more than 0.1 interval. |
| 32 or 64 | Forward or return branch ambiguity. Another triangle's closest contact lies within one voxel of the best distance, plus tie tolerance, and at least two index intervals away in the projected grid. |
| 128 | A projected corner turn is nonpositive or the projected center is on or outside an edge, for either split. |
| 256 | A projected perimeter edge is shorter than 0.5 or longer than 2 control intervals. |
| 512 | Physical face test failed on a clipped-complete cell. All four oriented corner normals must have positive pairwise dot products in each grid. Each December normal must also agree in sign with the corresponding historical one. |
| 1024 | Any site on either split lacks strictly more than one raw pixel of clearance from every box edge. |

These are screening choices. The one-voxel limit applies in the **forward** direction. The four-corner mean can be off both triangular surfaces. Accepted centers reach 2.130 voxels on return while the largest index error is 0.03055 interval or less. A short forward distance alone can be misleading. Clipped control `[86,279]` is within 0.390 voxel on both submission splits, yet the addresses differ by 255.87 intervals. It fails both the diagonal and branch checks. Across all 11,689 clipped cells, 231 fail the projected winding or center test and 194 fail the projected edge-length test. These counts can overlap. No clipped cell fails the physical face test.

## Coverage and interior stress test

Of 26,354 complete historical cells, 4,129 have all ten projected locations inside a common inset box. Of these, 1,569 retain four clipped controls. The other tests remove 237, leaving **1,332 distinct cells**, including 24 with two box memberships. Only 550 lie on the largest clipped four-connected panel. Boxes 16–18 lose all complete candidates to clipping. See the [per-box counts and error distributions](results/landmark/summary.json). Missing cells convey no negative evidence.

[The dense check](landmark_dense.py) revisits the 1,332 cells at the atlas pixel centers `((i + 0.5)/20, (j + 0.5)/20)`, with i and j from 0 through 19. Interpolate historical XYZ on the NW–SE diagonal used for the atlas, then repeat with NE–SW. Apply both submission and both return splits to every point. Recheck the same rectangle for the entire membership. No replacement of failed cells or switching between overlapping boxes is allowed.

| Historical interpolation | Tested sites | Failed sites | Cells with any failure | Largest forward distance |
|---|---:|---:|---:|---:|
| NW–SE | 532,800 | 6,132 | 178 | 2.0881 voxels or less |
| NE–SW | 532,800 | 8,597 | 195 | 2.4024 voxels or less |

Both choices pass at 520,929 common atlas addresses. **1,097 distinct cells** pass all 800 sampled checks, yielding 1,121 memberships. Failures here arise from distance and competing branches. No sampled site fails the additional box inset test. The check covers surface positions at depth zero. Arbitrary fractional points, cell boundaries between tested sites and off-surface rays remain unverified.

## File conventions

- [map.npz](results/landmark/map.npz) contains `codes[row,column,box_id-1]` and `accepted` for the initial check. Vertex arrays begin with the catalog control axes. `winner_rc` then has submission split and RC axes. `distance` and `ambiguous` have a split axis. `inverse_rc`, `inverse_distance` and `inverse_ambiguous` add a return split, with RC last where applicable. `site_codes` stores bits 4–64. Center arrays have the prefix `center_` except for `centers`, the center counterpart of `winner_rc`. Missing sites have NaN float entries and zero flags. Check finiteness or cell support before using flags.
- [dense.json](results/landmark/dense.json) lists the two failure counts per membership and the aggregate results. [dense.npz](results/landmark/dense.npz) indexes `codes` by unique `cells` and `failures` by `members`. Only the latter includes box testing. Both continue with historical split, pixel row and pixel column. Split 0 means NW–SE and split 1 means NE–SW throughout. `maxima[cell,split]` gives worst forward distance, diagonal index separation and return index error. The smaller `accepted` list requires all dense checks.

Credit to Erwin Nieuwlaar for the original reference geometry and locations, and to the Vesuvius Challenge and segmentation contributors for the historical data. Retain the [submission terms](https://github.com/Nieuwlaar/pherc343-first-letters/blob/e8370f1f88a211166056df62ea6fcfffe4a1063e/README.md#licence), [data credits](DATA.md) and [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) notice with these derived coordinate maps and checks. OpenAI Codex agents implemented and tested the mapping. Original software and explanatory text use the [MIT license](LICENSE).
