# Filter the 94 selected TIFXYZ grids offline

This optional filter keeps **6,586,167 of 7,496,586 mapped vertices (87.86%)** across the five [selected archives](results/selected/). It removes 910,419 vertices that require extrapolating beyond the fitted landmarks or lack coarse CT signal. The output preserves the UV lattice and the coordinates of every retained vertex. The original ZIPs stay untouched.

The [prospective study](PROSPECTIVE.md) tested this frozen rule on 2,215 additional primary sites. It retained 1,814 passing sites and four failures, while excluding 221 passing sites. For connected areas, the [offline atlas](INSPECTION.md) also checks cells, holes and local turns.

## Export a separate directory

Use the [project Python environment](USAGE.md#install). Choose a new output directory. The ZIPs and the 94 precomputed masks are included, so exporting needs no network, source grids, CT cache or account.

```sh
# All five scans
python selected_support.py export ../filtered-grids

# Or only one scan, to a different destination
python selected_support.py export ../filtered-1447 --sample PHerc1447
```

Open the resulting `.tifxyz` directories on their **December destination volumes**. The geometry has already been transformed. The output includes `manifest.json` with volume IDs, source paths, retention counts and skipped entries, plus `DATA.md` with provenance. A warning identifies any grid retaining less than half its mapped vertices. This is a convenience threshold for review. The exporter skips grids with no survivors. On the supplied archives, 12 grids triggered sparse-coverage warnings and none was empty.

## What is covered?

| Scan | Grids | Mapped vertices | Retained | Retention | Sparse grids | Eligible archived probes |
|---|---:|---:|---:|---:|---:|---:|
| PHerc0009B | 18 | 1,190,668 | 724,693 | 60.86% | 2 | 418 / 720 |
| PHerc0139 | 38 | 4,210,060 | 3,942,765 | 93.65% | 0 | 1,429 / 1,520 |
| PHerc0211 | 1 | 22,420 | 22,420 | 100% | 0 | 40 / 40 |
| PHerc0814 | 19 | 1,605,619 | 1,524,709 | 94.96% | 0 | 730 / 760 |
| PHerc1447 | 18 | 467,819 | 371,580 | 79.43% | 10 | 443 / 720 |
| **Total** | **94** | **7,496,586** | **6,586,167** | **87.86%** | **12** | **3,060 / 3,760** |

The [mask manifest](results/coverage/masks.json) identifies each source and destination, the exact ZIP members, CT preview hashes, mask files, input counts and retained counts. Each PNG contains one integer per UV location. Four flags must be set for a vertex to survive.

| Bit value | Requirement |
|---|---|
| 1 | The selected ZIP has a valid mapped vertex at this UV location. |
| 2 | The original XYZ point is inside or on the 3-D convex hull of the accepted **training** landmarks. |
| 4 | The original point falls in a nonzero bin of the source CT at level 5. |
| 8 | The stored selected point falls in a nonzero bin of the destination CT at level 5. |

The output keeps code 15. Code 0 denotes an existing hole. The script preserves every original hole and sets excluded valid vertices to `(-1, -1, -1)`. It recalculates bounding boxes and identifiers, checks the supplied SHA-256 digests before applying a mask, and reads the saved TIFFs back. For this release, 6,595,147 vertices were inside the hull and 7,347,412 had signal at both ends. These tests overlap.

## Known failure and retrospective coverage

**PHerc1447, segment 20250502180708, needs particular care.** Of 40 pre-existing CT probes, only four passed the automatic match criterion. Two of those yielded distances of **52.30 and 48.19 voxels** between the selected transform and local matches. A [retrospective texture experiment](FAILURE.md) implicates a shared mask edge. The correct papyrus layer remains unresolved. Each of those two probes was outside the training hull. The filter excludes all 40 locations on this grid. Just 137 of its 11,037 mapped vertices survive, so treat the sparse remainder as unverified.

This is a **retrospective coverage analysis**. The archived probe results were already known when this filter was added. The mask builder uses training geometry and coarse scan values only. A separate [retrospective join](results/coverage/retrospective.json) looks up each previously sampled UV coordinate in its finished mask. Of 3,760 archived sites, 3,060 survive. Of these, 3,058 had passed the original automatic match criterion, including two with distances greater than two voxels. The 700 excluded sites include 428 previously accepted matches. Such counts describe the tradeoff on the existing sample. They cannot establish future performance or certify the retained surfaces.

Level 5 represents a 32-voxel step along each native axis. A nonzero bin may include adjacent material or hide a local mask boundary. Interpolation inside a convex hull still permits local registration errors. Inspect the native CT before annotation. Confirm that any analysis requiring connected quads can tolerate newly introduced holes.

## Rebuild or inspect

```sh
# Read the released masks and offline checks
python -m unittest test_selected_support -v

# Optional rebuild using public sources, then repeat the retrospective join
python selected_support.py build
python selected_support.py audit
```

Only `build` needs source geometry and level-5 CT. It verifies or downloads the pinned source grids into `../work/mesh-cache`. It uses the standard `../work/scroll-cache` for the original three scans and `../work/expand-cache` for PHerc0211 and PHerc1447. Rebuilding replaces the derived masks and manifest. The separate `audit` command uses local validation records.

The CT and segment data, masks and derived geometry are covered by [Vesuvius Challenge attribution and CC BY-NC 4.0 terms](DATA.md).
