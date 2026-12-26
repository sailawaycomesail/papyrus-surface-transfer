# What happens when both brushes hit exactly the same control?

**All 40 edits saved. With explicit edge checks, 20 of 20 locator edits could go back to the full grid, compared with 6 of 20 nearest-crop edits.** Both placements produced exactly the same proposed position at the requested control after rounding to the parent grid. The difference came from the surrounding controls.

[Download the comparison · 5.00 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.21.0/results/aim/review.html) · [Inspect the 40 saves](results/aim/strokes.json) · [Review the method](AIM_METHOD.md) · [Combine edits](JOIN.md)

Save the HTML file and open it locally. Select **Compare placements**, then **Pair 09**. Turn on **Movement**. On PHerc0211, both pushes moved the same control at row 16, column 294 by about 1.87 µm locally. Four neighbors just outside the nearest crop were missing. Red crosses show where. The other crop kept the target inside with enough surrounding geometry to check all the affected cells.

![Two placements around the same PHerc0211 control, with the local brush displacements, CT surfaces, matching axial sections and missing neighbors](results/aim/placements.png)

## Why run this comparison?

In an [earlier desktop check](GESTURE.md) we pushed near the center of each view. Different centers meant that the requested control moved less on the locator side of every pair. Here we pointed the stock brush at the **same physical control** using the local XYZ of the original surface. We used 20 new addresses, with two different 9 × 9 placements at each. All movement, including a refused return, is visible in the viewer.

| Check | Nearest complete field | Locator with full outer ring |
|---|---:|---:|
| Saved and reopened, closed store matched the export | 20 | 20 |
| Unique largest displacement at the requested control | 20 | 20 |
| Boundary moved | 20 | 20 |
| Accepted with the default fixed boundary | 0 | 0 |
| Accepted with adjoining cells checked | 6 | 20 |
| Passed among 16 pairs meeting the fixed step rule | 5 | 16 |
| Moved controls over the 20 local saves | 1,484 | 1,325 |
| Moved boundary controls | 523 | 439 |

All 14 refusals with `--include-rim` were for incomplete outer neighbors. When a boundary point moves, adjoining cells in the original grid can change. If a corner is missing, the tool refuses the edit. It neither fills a hole nor discards the changed edge. The [return checks](field_return.py) were identical on both sides.

**The edge tradeoff matters.** The largest boundary movement was greater with the locator in all 20 pairs. The largest value across fields was 0.177 voxel versus 0.121 voxel. A complete ring allows the tool to check the affected faces. It does not guarantee a smaller jump or a better trace. Inspect the rim before approving a return. If you can keep the rim fixed, [the older nearest placement covered more requests in a separate simulation](LOCATOR_TEST.md#keeping-the-rim-fixed).

## How closely did the strokes agree?

We fixed a matching rule before opening the new fields. Each push had to peak uniquely on the target, with local movement of 0.200 ± 0.001 voxel. The Euclidean difference between the two target displacement vectors had to be at most 0.001 voxel. **Sixteen pairs passed.** We retained the four PHerc0139 pairs outside this subset. Both sides moved about 0.19512 voxel there. A later [check of VC3D's source](AIM_METHOD.md#how-a-stock-push-depends-on-scale) explains why this scale gives a shorter step. The original threshold stands.

The largest discrepancy between the sampled pointer and its intended position was 0.00000853 voxel. Across all 20 pairs the largest target vector difference was 0.00000763 voxel. At full-scan float32 precision all 20 targets agreed exactly, including the proposed coordinates from refused returns. This equality concerns one control per pair. Among 1,416 shared grid addresses, 1,285 moved in both local views. Three of these had different projected movements, by at most 0.001953125 voxel. The other 1,282 agreed exactly. All three differences were on pairs whose nearest return failed. Rounding sometimes erased individual XYZ components, but no moved control lost its entire displacement.

| Scroll | Paired requests | Nearest returned | Locator returned | Matched step |
|---|---:|---:|---:|---:|
| PHerc0009B | 4 | 4 | 4 | 4 |
| PHerc0139 | 4 | 1 | 4 | 0 |
| PHerc0211 | 4 | 0 | 4 | 4 |
| PHerc0814 | 4 | 0 | 4 | 4 |
| PHerc1447 | 4 | 1 | 4 | 4 |

### How the addresses were chosen

The [roster generator](aim_pairs.py) predates these desktop edits. On the 94 known grids, take the first two segments per scroll supporting two disjoint pairs each, or four on the only PHerc0211 grid. Order eligible targets by SHA-256 of `same-control-v1|SAMPLE|SEGMENT|ROW|COL` with zero-based decimal indices. Exclude the earlier 4,312 requests as new targets, earlier inspection and midpoint addresses, and require both new fields to avoid prior starter and desktop fields and all earlier pairs on the grid. The two methods within one pair must **differ** and keep the same point strictly inside a 9 × 9 crop with valid CT bounds. The choice does not depend on actual CT intensities, nearest-crop hole counts, brush results or return success.

These are selected stress cases on previously studied surfaces. They do not estimate success on typical user requests or on new scrolls. We used one isolated Linux application session per pair, alternating which placement ran first. We made one attempt per field with no retries. See the [frozen roster](results/aim/pairs.json), [paired measurements](results/aim/analysis.json) and [independent geometry checker](aim_oracle.py).

## Returning two separate edits

Two local projects can start from the same parent surface. Each individual return file includes the entire grid, so keeping only the second file leaves the first area's edits out. Neither original file is overwritten. We paired successive requests on each segment to make ten two-edit tasks, with no shared edited addresses or cells in each task.

| Across the ten locator tasks | Count |
|---|---:|
| Controls moved in first fields | 678 |
| Controls moved in second fields | 647 |
| Changes in the combined grids | **1,325** |
| Affected cells checked after composition | 1,681 |
| Unchanged positions checked, including holes | 960,498 |

Both separate returns were available for **10 of 10** tasks with the locator and **2 of 10** with nearest. All 12 available joins passed. The eight unavailable joins failed at the earlier return stage. They are not merge failures. Reversing the order gave byte-identical output files. We compared every merged grid to the union of changes in the two separate TIFFs, then imported each into a new full-resolution project and checked it with both the native and Python readers. These totals count grid instances. PHerc0211 appears twice. [All groups](results/aim/groups.json) · [Native results](results/aim/native.json) · [Desktop readback](JOIN_REVIEW.md)

### Where two edits disagree

A separate exploratory check used both crops of the same target when both could return. All six such joins agreed at the 389 addresses moved in common. Before rounding, 111 of their displacement vectors differed. The rule compares actual float32 positions in the returned grids.

**A real refusal.** We also took two different saves from the same earlier PHerc0211 field. One was the original fitted push and the other a development push aimed at (51, 6). Each passed on its own. The edits disagreed at 68 controls, including the target. In both input orders the checker identified all conflicts and wrote no grid. [Inspect the two saves · 0.29 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.21.0/results/aim/conflict.html). This development example is separate from the 20 new pairs. [Constructed tests](test_field_join.py) also exercise individually valid edits that collapse or reverse a cell when combined.

## Reproduce the checks

From the repository with [dependencies installed](USAGE.md#install), the following commands need no network, compiler or VC3D. Use new output paths.

```bash
python aim_pairs.py ../requests.json
cmp ../requests.json results/aim/pairs.json
python aim_replay.py
python aim_oracle.py
python aim_conflict.py --review ../conflict.html
python -m unittest test_aim test_field_join
```

The first step recomputes selection. The next checks use encoded local XYZ from the saved exports and the original public grids. This verifies the geometry and statistics. It cannot reproduce a live session or verify CT bytes by itself. For a smaller replay including real CT, [try the two-field kit](JOIN_KIT.md).

To rebuild every project crop and side-by-side view, the following commands use a local cache. Add `--fetch` to the first command to retrieve missing public CT ranges. The study decodes 308,301,824 CT bytes across 40 fields. Allow space for the cache and expanded files. Optionally add `--binary /path/to/remote_store` to run [native project checks](PROJECT_BUILD.md). Replaying the stock gesture separately requires [the tested Linux setup](AIM_METHOD.md).

```bash
python aim_groups.py ../paired-fields --cache ../ct-cache
python join_view.py ../review.html --experiment ../paired-fields
```

The viewer uses equal display ranges for both placements of a control. In a separate implementation, all 640,172 overlapping original surface pixels and all 661,287 overlapping axial pixels matched byte for byte across placements. On the saved surfaces, 17 common pixels differed by one gray level. The same CT is sampled at slightly different locations. The XYZ checks, CT sections and overlays do not independently establish sheet identity, improved segmentation or a reading.

The [Vesuvius Challenge and segmentation contributors](DATA.md) supplied the public geometry and scans. The registered surfaces, sampled images and measured edits are CC BY-NC 4.0 derivatives. OpenAI Codex agents designed, ran and checked this study. No independent human validation is claimed.
