# A varying center can hide seven constant neighbors

At **row 123, column 88** on PHerc0343P segment `20250511003658`, the center neighborhood spans gray levels 31–65. Seven of the surrounding 24 control neighborhoods contain only 31. The first 2 MiB native CT chunk alone proves three of them constant.

This second, targeted check found **three affected fields among nine selected near previously observed plateaus**. A center-only check missed all three. The greedy screen identified all three and cleared the six remaining fields. It could stop with 39 of the 225 individual controls still unclassified. A field warning is enough to stop looking for a warning. It does not describe every control.

## Inspect the evidence offline

From an [installed checkout](USAGE.md#install), use the [archived control cubes](results/contrast/enriched/cubes.zip) to reproduce the selection, the complete byte comparison and the order of the greedy reads. No source CT cache is needed.

```sh
python contrast_enriched.py --verify
python -m unittest test_contrast_enriched
```

You can also check the example directly from the ZIP with only Python and NumPy. Each `.u8` contains a row-major 5 × 5 grid of 13 × 13 × 13 native byte cubes, with axes Z, Y and X. The example prints every constant value and uses a dot for variation. Coordinates are zero-based parent controls.

```python
from zipfile import ZipFile
import numpy as np

with ZipFile("results/contrast/enriched/cubes.zip") as archive:
    data = archive.read("20250511003658-r123-c88.u8")
cubes = np.frombuffer(data, dtype=np.uint8).reshape(5, 5, 13**3)
print("center", cubes[2, 2].min(), cubes[2, 2].max())
for row in cubes:
    print(" ".join(str(a[0]) if a.min() == a.max() else "." for a in row))
```

```text
center 31 65
. . . . .
. . . . 31
. . . 31 31
. 31 31 31 31
. . . . .
```

The first chunk, at ZYX index (96, 48, 71), alone covers four complete cubes. It shows variation at (122, 89) and proves a constant value of 31 at (122, 90), (123, 89) and (123, 90). The center itself is still unseen at this point. The full reference supplies the other four constant controls in the diagram.

## What was selected

The [first eight separated fields](CONTRAST_HOLDOUT.md) yielded no constant cubes. We then designed this **exploratory follow-up**, deliberately seeking positives. The target was fixed before requesting these new bytes. The primary count is the number of fields with at least one constant cube among all 25. The [earlier census](CONTRAST_CENSUS.md) supplies 19 previously known flat controls. Its 82 fields are excluded.

1. Start with all eight meshes of the same masked 2.215 µm reconstruction. Require zero [geometry flags and cautions](FIELDMAP_INDEX.md). Exclude a candidate if **any** source chunk needed for its 25 cubes is among the 1,030 prior keys. The union comprises 885 earlier chunks, 125 from the first eight fields and 20 additional chunks from the [operational field pair](results/contrast/route.json). The larger project margins can overlap earlier reads.
2. Rank the 40,326 remaining candidates by the shortest Euclidean distance from any of their 25 unrounded fine positions to any of the 19 prior flat positions. Round distances down to thousandths of a voxel and break ties by segment, row and column.
3. Take the first nine with no repeated controls or intersecting 13³ boxes, at most 24 chunks per field and at most 120 in the union. All nine landed on the same segment. Separate fields can share a new source chunk.

The [local lock](results/contrast/enriched/lock.json) records the rules, scripts, [exact roster](results/contrast/enriched/plan.json) and acquisition digest at 15:33:42 UTC on 26 December 2026. The first new request was logged at 15:33:50 UTC. These are local timestamps without third-party registration. All 116 serialized source reads succeeded on the first attempt. No site was replaced. The original header was already cached.

## Complete reference versus screening

Each cube contains 2,197 stored bytes at offsets −6 through +6. The unedited float32 position is rounded to nearest even in crop coordinates before restoring the origin. Any uniform cube triggers a warning. For variation, two unequal observed bytes suffice. The [greedy rule](CONTRAST_HOLDOUT.md#what-the-bytes-establish) prefers chunks that complete the most unresolved controls. All constant cubes in this sample had value 31.

| Row, column | Center range | Constant controls | Unclassified at stop | Greedy chunks | All cube chunks | Whole crop chunks |
|---|---:|---:|---:|---:|---:|---:|
| 125, 68 | 40–58 | 0 | 0 | 9 | 11 | 32 |
| **123, 88** | 31–65 | **7** | 21 | 1 | 13 | 48 |
| 130, 67 | 40–61 | 0 | 0 | 10 | 14 | 24 |
| **128, 88** | 42–68 | **1** | 3 | 7 | 11 | 32 |
| 120, 69 | 52–140 | 0 | 0 | 9 | 12 | 24 |
| 119, 82 | 38–223 | 0 | 0 | 11 | 16 | 32 |
| 119, 74 | 40–62 | 0 | 0 | 12 | 12 | 32 |
| **135, 68** | 31–135 | **5** | 15 | 3 | 16 | 48 |
| 135, 85 | 61–149 | 0 | 0 | 12 | 18 | 40 |
| **Total** | | **13** | **39** | **74** | **123** | **312** |

The table sums independent cold starts. At 2 MiB per chunk, screening needs 148 MiB versus 246 MiB to read every cube, excluding the 241-byte header. Center-only needs 11 chunks but finds no warnings. If a user built only fields without warnings and reused each field’s probe data, the estimated cost would be 195 chunks versus 312 to build all nine. These are conditional estimates. Full projects were not downloaded for this test. Acquiring the complete **shared** reference once took 116 distinct chunks, or 232 MiB.

The [report](results/contrast/enriched/report.json) records the observed ranges and ordered reads. An independent check addressed all 494,325 bytes by native chunk and voxel index. The offline probe CLI reproduced all nine decisions and read orders, including a separate cache holding just the header and first chunk for (123, 88). The cohort is spatially clustered and selected for proximity. Its counts do not estimate prevalence, general sensitivity or the quality of an edit. Variation does not guarantee visibility of a particular motion. No ink labels were tested.

## Optional source replay

With a complete cache, run the first command. For an empty or incomplete cache, use the second instead. Only the second command authorizes network access. It allows 233 MiB for the 243,269,632 payload bytes plus the shared header. The reader checks the [pinned source hashes](results/contrast/enriched/objects.json) and compares every cube with the compact ZIP.

```sh
python contrast_enriched.py --verify --cache fine-cache
python contrast_enriched.py --verify --cache fine-cache --fetch --max-mib 233
```

After verification, inspect the early exit locally. Use `--complete` to continue classifying the other controls after the first warning.

```sh
python contrast_probe.py 20250511003658 123 88 --cache fine-cache
python contrast_probe.py 20250511003658 123 88 --cache fine-cache --complete
```

[Source scan](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/volumes/20260304131111-2.215um-0.4m-111keV-masked.zarr/0/.zarray) and geometry by the Vesuvius Challenge and contributors. Crops preserve native byte values. See [attribution](DATA.md) and [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Original code is under [MIT](LICENSE). OpenAI Codex agents performed the analysis and automated checks.
