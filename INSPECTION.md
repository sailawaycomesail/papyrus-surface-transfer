# Find a complete patch on a transferred surface

**90 of 94 grids** contain a square of 24 × 24 quads that passes the support and geometry checks below. The [grid index](results/inspection/index.json) gives the count, suggested centre, largest even square and reasons for exclusion for each segment. Placements overlap and have no interpretation as independent measurements.

Download an interactive example and open the HTML file in a browser. Everything needed for lookup is embedded. Click a control vertex, use the arrow keys on the map or enter an exact row and column. The white ring shows the requested vertex. The yellow outline shows the nearest available square. The two coordinate readouts stay separate when the centre moves.

- [PHerc0211 · 20261028201525](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.1.0/results/inspection/PHerc0211.html) has 11,572 placements at the default size. All 22,420 mapped vertices pass the support screen. The grid also has holes and 38 quads flagged at sharp seams.
- [PHerc1447 · 20250502180708](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.1.0/results/inspection/PHerc1447.html) has 137 supported vertices among 11,037 mapped ones. Only 101 quads survive. No 24 × 24 square fits. Choose **Try 6 × 6 quads** to see the nearest of four smaller placements.

![Sparse PHerc1447 surface with a small green usable area along its upper edge and no complete 24 by 24 square](results/inspection/PHerc1447.png)

## Inspect any selected grid offline

Run from the project directory with the Python dependencies installed. The script verifies the selected TIFXYZ member files and mask PNG against the hashes in [masks.json](results/coverage/masks.json). It reads the five [selected archives](results/selected/) and [v2 support masks](COVERAGE.md) locally. It leaves those inputs intact and needs no CT cache, server or network.

```sh
python inspect_surface.py --list
python inspect_surface.py PHerc1447 --list --cells 6
python inspect_surface.py PHerc0211 20261028201525 --at 42 149 --html my-atlas.html
python inspect_surface.py PHerc1447 20250502180708 --at 66 88
python inspect_surface.py PHerc1447 20250502180708 --at 66 88 --cells 6
```

The CLI prints JSON. `--html` also creates a new self-contained file and refuses to overwrite an existing file. The map uses zero-based control vertices with **U = column** and **V = row**. Enter `--at ROW COLUMN` in array order. The default query uses the middle vertex, rounding down along each axis. Coordinates are X, Y, Z in level-0 voxels of the named destination volume. A hole returns `xyz: null`. A mapped point can have coordinates and fail support.

The requested size is an even number of quads per side, at least two. A square of side 24 uses 25 × 25 control vertices. The search counts every fully usable square and minimises squared distance from its centre to the query in control-grid units. Ties go to the lowest row and then the lowest column. If none fits, the JSON contains `"placements": 0` and `"patch": null`. The tool never shrinks the square automatically. Four PHerc1447 segments need a smaller size.

| Segment | Largest even side in quads |
|---|---:|
| 20250502180708 | 6 |
| 20250502180748 | 22 |
| 20250502183138 | 20 |
| 20250502184201 | 20 |

## Pass a window to the renderer

To sample a depth stack directly at a chosen centre, follow the [TIFF rendering guide](RENDER.md). For a Villa raster of an entire control window, use the coordinates below.

For PHerc0211 at row 42, column 149, the selected centre is UV (149, 42) and destination XYZ (3182.7751, 4025.4104, 8464.0293) in volume 20261223201402. The full-precision values are in the JSON and the atlas. Slice the selected control grid with `grid[30:55, 137:162]`. The stop indices are exclusive. The [Villa helper](DEMO.md) takes the upper-left row, column, number of quads and samples per quad. For this example `villa_window` gives `30 137 24 20`, producing a 481 × 481 raster.

```python
from inspect_surface import get_grid
from demo import geometry, interpolate_grid

info, xyz, flags, codes = get_grid("PHerc0211", "20261028201525", at=(42, 149))
patch = info["patch"]
if patch is None:
    raise ValueError("No complete patch at this size")
r, c = patch["start_rc"]
rr, cc = patch["stop_rc_exclusive"]
surface = interpolate_grid(xyz[r:rr, c:cc], step=20)
normals = geometry(surface)
```

For the sparse example, explicitly choosing six quads at row 66, column 88 yields centre UV (64, 10) at XYZ (4674.4478, 2822.4189, 22296.1035) on volume 20261223155235. Its Villa window is `7 61 6 20`. The centre lies far from the requested point. Check placement before using any suggested crop. The step of 20 matches the demonstration raster and is independent of the metadata scale.

## What qualifies a quad

Each cell receives one category, in the order below. The total includes the entire rectangular UV canvas, even where the surface is absent.

| First applicable reason | Quads across all 94 grids | Test |
|---|---:|---|
| Hole | 4,099,290 | One or more corner vertices are missing. |
| Outside hull | 891,955 | A corner falls outside the source training landmark hull. |
| Missing signal | 10,055 | A corner has zero coarse signal in the source or target mask. |
| Collapsed | 0 | At least one corner cross product has magnitude at most 0.01 level-0 voxel². |
| Turn | 2,269 | Two corner normals on the same quad form an angle of at least 90°. |
| Seam | 3,707 | Adjacent surviving cells disagree by at least 90° at either endpoint of their shared edge. Both cells are excluded. |
| Usable | 6,449,819 | All four mask values are 15 and all the local geometry checks pass. |

The cross products use increasing column direction crossed with increasing row direction on the destination bilinear quad. An abrupt bend or local reversal can trigger a flag even where the physical surface is intact. A uniformly reversed grid or distant self-intersection can escape these local tests. The screen cannot establish alignment, ink visibility or signal between controls. It does not inspect the CT volume around a proposed patch. The [coverage caveats](COVERAGE.md) still apply.

## Reproduce the checks

```sh
python -m unittest test_inspect_surface
VILLA_DEMO_BINARY=/absolute/path/to/demo-villa python -m unittest test_inspect_surface
```

The first command covers synthetic geometry, ties, holes, empty cases, exhaustive comparisons on small arrays and both bundled HTML examples. The second also runs an offline comparison with the [locally built Villa helper](DEMO.md). We checked one suggested square per grid, using the default 24 on 90 grids and explicitly choosing the largest even square on the remaining four. The Python and Villa rasters passed the demo normal check. Their maximum Euclidean coordinate difference was 0.004061 voxel rounded up. This measures software agreement only.

Credit for the data and segmentation goes to [Vesuvius Challenge contributors](DATA.md). The derived maps and embedded coordinates are [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). OpenAI Codex agents performed the implementation and automated checks.
