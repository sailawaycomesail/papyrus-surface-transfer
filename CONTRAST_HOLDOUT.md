# Checking the constant-cube screen away from the warning clusters

**All 200 control neighborhoods varied.** Eight additional fields, one on each PHerc0343P mesh, gave the same verdict with the greedy screen and with all 25 cubes fully read. The screen used **93 of 125 chunks** to reach those verdicts. That saves 64 MiB, or 25.6%, when screening alone. If you build all eight projects using the same cache, the saving falls to **zero**.

The center-only check also passed all eight fields. This sample contains no constant neighborhoods, so it cannot tell us how often that shortcut misses one. It missed [41 of 56 affected fields in the earlier, deliberately targeted census](CONTRAST_CENSUS.md). Keep the two samples separate.

## Replay the decisions

From an [installed checkout](USAGE.md#install), run the following offline. The first command reselects the fields from geometry, checks the [compact archive](results/contrast/holdout/cubes.zip) and reconstructs the [report](results/contrast/holdout/report.json). The tests include nonzero flat witnesses, budget exhaustion, an eight-chunk boundary and a center-only miss.

```sh
python contrast_holdout.py --verify
python -m unittest test_contrast_holdout
```

To check the route from the public scan to those cubes, use an existing dedicated fine cache. The first command requires a complete cache and fails closed on missing bytes. For an empty or incomplete cache, use the second command instead. It is the **optional network step**. An empty cache needs 262,144,241 payload bytes including a shared 241-byte header. The replay verifies every [source hash](results/contrast/holdout/objects.json) and requires byte-identical cubes. It does not download the rest of each project.

```sh
python contrast_holdout.py --verify --cache fine-cache
python contrast_holdout.py --verify --cache fine-cache --fetch --max-mib 251
```

After the native cache check, inspect a real field with the [project probe](contrast_probe.py). Both commands below are offline. The second uses the cache and reports a minimum and maximum with voxel addresses for each observed control. A partially filled cache can change the order of inspection.

```sh
python contrast_probe.py 20250902170435 51 28 --plan
python contrast_probe.py 20250902170435 51 28 --cache fine-cache
```

## What a screen costs

All entries below count distinct 128³ native source chunks at 2 MiB each. Rows and columns are zero-based parent controls. “Center” reads one complete cube. “Greedy” reads only until it can settle the field. “All cubes” reads every intersecting chunk of the 25 cubes. “Project” counts every chunk of the larger [field envelope](FIELDMAP_BUILD.md), including its margin. Project sizes are calculated from geometry. Only the all-cubes union was acquired for this study.

| Segment | Row, column | Center | Greedy | All cubes | Project |
|---|---:|---:|---:|---:|---:|
| 20250511003658 | 87, 69 | 1 | 16 | 19 | 32 |
| 20250902170435 | 51, 28 | 1 | 10 | 17 | 48 |
| 20250902170441 | 110, 56 | 1 | 10 | 13 | 60 |
| 20250902170447 | 51, 33 | 2 | 12 | 16 | 48 |
| 20250902171202 | 38, 20 | 1 | 13 | 14 | 60 |
| 20250902171204 | 50, 23 | 1 | 11 | 19 | 48 |
| 20250904233748 | 110, 31 | 2 | 10 | 13 | 48 |
| 20250905172054 | 144, 94 | 1 | 11 | 14 | 32 |
| **Total chunks** | | **10** | **93** | **125** | **376** |
| **MiB** | | **20** | **186** | **250** | **752** |

The full-availability replay assumes a cold cache per field and charges each chunk once. Add the header once if needed. Inspecting 93 chunks settled 167 neighborhoods using every voxel and 33 using two differing values before completion. The full reference used all 439,400 bytes of the 200 neighborhoods. In a workflow that builds only fields with no flat controls, all eight would continue. With cache reuse, either screen followed by completion therefore needs the same 376 chunks as directly building all eight.

## Could another order use fewer chunks here?

**No, under the same cold-cache evidence rule for these eight fields.** This is an exploratory calculation made **after** the measurements. The [certificate](results/contrast/holdout/bound.json) lists 93 controls, identified by zero-based row-major slot within each field. Their sets of intersecting native chunks are pairwise disjoint. For example, at (51, 28) on segment 20250902170435, slots 0, 1, 3, 12, 13, 15, 19, 20, 22 and 23 each need a different chunk.

To certify variation throughout, a reader must observe at least two unequal bytes in every cube. It must therefore visit at least one chunk for each of those 93 controls. The recorded order achieved that lower bound, including the per-field counts in the table. Run the following test to reproduce both sides. It assigns each of the 439,400 voxel visits to a source chunk by integer division, checks disjointness and finds two unequal bytes for every control using only the chunks the screen visited.

```sh
python -m unittest test_contrast_holdout.TestExploratoryBound
```

This comparison assumes whole native chunks and no previous knowledge of their values. It does not cover range reads, alternative evidence rules, prior caches or fields with constant cubes. A center-only check cannot issue the same 25-control certificate.

## How the fields were chosen

The [local lock](results/contrast/holdout/lock.json) records the rules, method and input digests, [roster](results/contrast/holdout/plan.json) and exact acquisition plan. It was written on 26 December 2026 at 15:22:05 UTC. The first new payload request was logged at 15:22:18 UTC. These are local records without an independent timestamp. All 125 serialized requests succeeded on their first attempt. No field was replaced. The header was already cached.

1. Start with the [geometry index](FIELDMAP_INDEX.md). Require zero flags and zero cautions. Remove all 82 [placement warnings](results/paired/gap.json).
2. Exclude the [885 recorded prior fine chunks](results/contrast/holdout/history.json) and the whole operational crop at (131, 78) on segment 20250511003658, a further 20 chunks. For each candidate, require every chunk in the **full crop** to be at least two chunk indices away in Chebyshev distance from every exclusion and every previously chosen crop. This rules out touching faces, edges and corners. The same rule applies across mesh boundaries.
3. In ascending segment order, rank candidates by SHA-256 of the UTF-8 string `pherc0343p-contrast-holdout-1/SEGMENT/ROW/COLUMN` using plain decimal numbers. Choose the first separated field requiring at most 20 chunks for its 25 neighborhoods.

This measures a fixed algorithm on eight cost-limited fields from one masked 2.215 µm reconstruction. The separation applies to the recorded level-zero source chunks. It does not imply that nobody has seen the tissue in other images, that the meshes are independent biological samples or that these eight fields estimate prevalence.

## What the bytes establish

For each unedited control, subtract the crop origin, convert to float32 and round to the nearest integer with ties to even. Add the origin back. The reference reads every unsigned byte within ±6 native voxels on each axis. All 2,197 must agree for a flat verdict. Zero and nonzero constants follow the same rule. Two different values suffice to establish variation.

Among still unresolved controls, the greedy rule prefers the chunk that completes the most cubes, then intersects the most cubes, then supplies the most voxels. Lowest ZYX chunk index breaks a tie. Every received chunk contributes to every cube it touches. The field is flagged at the first complete constant witness. Otherwise every control must vary to clear the screen. Running out of data cannot establish a constant neighborhood.

The independent replay indexes individual cube voxels. We also checked every compact byte against its source chunk and ran the project CLI against all eight cached fields with networking disabled. Chunk order, decisions, observed ranges, evidence addresses and planned remaining payload counts agreed. Variation in a 13³ box does not establish that an allowed edit changes the sample, that a surface is correct or that ink is visible.

The ZIP includes one raw `.u8` array per segment, C order `[25, 13, 13, 13]`. The first axis runs through the 5 × 5 controls row by row, with center index 12. The other axes are Z, Y and X. The plan gives the absolute `rounded_zyx` of each cube center. Arrays preserve the masked source values without rescaling.

[Source scan](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/volumes/20260304131111-2.215um-0.4m-111keV-masked.zarr/0/.zarray) and geometry by the Vesuvius Challenge and contributors. See [data credits](DATA.md) and [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). OpenAI Codex agents conducted the independent analysis and automated checks. The [MIT license](LICENSE) covers original code.
