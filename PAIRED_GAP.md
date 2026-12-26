# Check the two December placements before editing

**82 of 59,682 eligible fields contain a control where the two placements are unusually far apart.** These fields overlap. They contain just 12 distinct flagged controls in two clusters on PHerc0343P. None had a [planner caution](FIELDMAP_INDEX.md). Inspect both placements in the December scan before committing a correction at these locations. The warning leaves eligibility unchanged and cannot tell you which placement follows the sheet.

## Check one center offline

From an [installed checkout](USAGE.md#install), use the segment ID and zero-based parent control row and column. No CT, original geometry archive or downloads are needed.

```sh
python paired_gap.py 20250904233748 21 70
python paired_gap.py 20250511003658 128 78 --output check.json
```

At **(21, 70)** the two coordinates for the same control differ by **33.31 µm**. Even allowing the closest point anywhere on the other clipped mesh, the center remains **21.39–21.75 µm** away. All 25 controls in this field exceed the one-placement bound. Two exceed the combined bound, at (21, 70) and (21, 71).

| Segment | Example center | Center gap at matching indices | Nearest surface interval | Flagged controls on mesh | Fields sharing them |
|---|---|---:|---:|---:|---:|
| `20250511003658` | (128, 78) | 25.27 µm | 22.85–22.95 µm | 10 | 66 |
| `20250904233748` | (21, 70) | 33.31 µm | 21.39–21.75 µm | 2 | 16 |

Each example is the largest center lower bound on that segment. See [all 82 centers](results/paired/gap.json) under `extremes` and the 12 controls under `extreme_controls`. Each entry gives segment, row and column.

A large same-index gap can also run mostly **along** the mesh. Try `20250902171204 152 103`. Every paired gap in that 5 × 5 field exceeds 45.52 µm. For every control there is a point on the opposing surface within 6.14 µm. That nearby point might belong to a different layer. A small nearest distance alone cannot certify correspondence.

## Read the numbers

`paired_gap.review(segment, [row, column])` returns the same dictionary as the CLI. An ineligible center raises `ValueError`. The distance units are µm.

- `paired_um` compares the two stored December XYZ positions at the central control. `lower_um` and `upper_um` bracket each nearest distance in both directions, over both triangle splits and bilinear interpolation.
- `points` gives those three values for all 25 controls, in row-major order starting two rows and columns before the center. The center is element 12, counting from zero. `patch_min_lower_um` and `patch_max_upper_um` summarize their range.
- `above_one` counts lower bounds strictly above **11.31 µm**. `above_both` counts those strictly above **20.93 µm** and `extreme_rc` lists their absolute control addresses. The second count drives the warning. Intervals crossing a threshold are inconclusive.
- `caution` and `chunks` come from the original fine-field planner. They describe separate concerns.

## Why those limits?

This post hoc geometry check starts with the [two released placements](FIELDMAP_RETURN.md) at 8.64 µm per voxel on volume `20261223151716`. The same-index point is always an upper bound on the nearest distance. We search every complete quad of the other placement on the same segment, pruning only by bounding spheres and boxes that cannot improve that distance. We repeat with the two placements exchanged.

For a control p, project onto the four triangles obtained by leaving out one corner at a time. For each projection q, take a unit vector n from q toward p. The minimum of n·(p−v) over the four corners v bounds the distance below for the entire convex hull. Use the strongest such bound and zero for each quad, then the minimum over quads. Feasible points on both triangle splits and a clamped bilinear search give upper bounds. The bilinear search need not converge. We allow 10⁻⁷ voxel numerical slack, then take the smaller lower and larger upper bound across directions.

The [return](fieldmap_geometry.py) allows at most four fine voxels of motion. For the historical-to-fine map, subtract the residual Lipschitz bound (0.298987) from the smallest singular value of its linear part (3.899200). Divide the fine limit plus 1.1 × 10⁻⁹ voxel inverse tolerance by that difference and add a historical rounding margin. The result is at most 1.111469 historical voxels. Use full precision throughout. The axial transfer has slope 1 and the [profile slope](shift_return.py) is bounded by 1.176487. Multiply by each slope and add two December rounding margins plus 10⁻⁶ voxel slack. Each float32 rounding margin is √3 × 2⁻¹² voxel because all coordinates are below 8192. Converting to µm and rounding **up** to hundredths gives **9.62 µm axial** and **11.31 µm profile**.

A convex combination of moved corners cannot move farther than the largest corner motion. Under fixed topology, each point-to-surface distance can therefore fall by at most **20.93 µm** if both alternatives each receive one accepted return from the original grids. This argument does not cover repeated edits, remeshing, a different interpolator or refitting. It says nothing about physical accuracy or ink.

## Reproduce and audit

```sh
python paired_gap.py --verify
python -m unittest test_paired_gap
python paired_gap.py --summary --output another-gap.json
```

The last command requires a new file. Verification rebuilds all 68,875 editable controls across eight segments. It checks counts, addresses and per-segment digests exactly, with 10⁻¹⁰ absolute tolerance for floating summaries. Each digest covers row-major control distances rounded to 0.001 µm and packed as little-endian int32. The order is paired, lower, upper, then five values per direction (axial to profile first) giving lower, upper, NW–SE, NE–SW and bilinear witness. Counts use unrounded values.

The tests independently check the 12 warnings against **188,612 point–quad pairs** with exact integer separating planes. This checks the stored geometry at the stated threshold. It does not independently prove the motion model.

[Data credits](DATA.md) apply. Vesuvius Challenge contributors supplied the geometry under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). OpenAI Codex agents developed the software and automated checks. [MIT license for code](LICENSE).
