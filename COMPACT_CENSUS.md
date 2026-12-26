# Which fine fields need fewer CT blocks?

**7,551 of 59,682 eligible PHerc0343P fields (12.65%) can use fewer blocks.** The remaining 52,131 keep their original crop. Moving an origin inside the existing padding leaves the field dimensions, 24-voxel guard, absolute starting controls and their rounded sample addresses intact.

From an [installed checkout](USAGE.md#install), try a field where the last Z plane alone brings in eight extra blocks. These commands work offline without CT or VC3D.

```sh
python compact_field.py 20250511003658 134 69
python compact_census.py --verify
python -m unittest -v test_compact_census
```

## One plane, eight blocks

Segment `20250511003658`, parent control row 134, column 69, has a 352 × 208 × 400 voxel crop in ZYX order. The [original planner](FIELDMAP_BUILD.md) starts at (12833, 5790, 7311). Its last included Z index is **13184**, the first plane of chunk layer 103. The [compact planner](compact_field.py) starts two voxels earlier at (12831, 5790, 7311). The final Z index is 13182. Both crops contain the entire guarded interval from Z = 12840 through 13176.

That change takes the plan from 32 to 24 native blocks, saving 16 MiB from an empty cache. The output crop has the same voxel count. It covers a different outer strip. Use the matching project origin and local grid for each crop.

A [recorded request](results/compact/history.json) for chunk ZYX `103/46/57` returned HTTP 404 at 15:51:00 UTC on 26 December 2026. This single observation says nothing about its present availability or intensity. **20 original plans include the key and 18 compact plans still require it.** The two that avoid it are (134, 69) and (137, 67) on this segment. At (137, 67) the alternative still needs 23 keys outside the verified history. No response status enters the origin calculation. Missing bytes must never be inferred from the status.

## How to read the counts

Each native 128³ block contains 2,097,152 level-zero uint8 voxels. One plan counts each required block once. Separate totals charge each field for its own blocks, as if each started with a new cache. Shared totals count each distinct block once across all selected fields. The 241-byte array header is separate, once per empty cache. These are planned payloads. They exclude HTTP overhead, retries, local project space and any estimate of elapsed time.

| Segment | Eligible | Reduced | Unchanged | Separate blocks, original → compact | Shared blocks, original → compact |
|---|---:|---:|---:|---:|---:|
| 20250511003658 | 4,758 | 570 | 4,188 | 190,295 → 183,084 | 7,882 → 7,742 |
| 20250902170435 | 4,330 | 494 | 3,836 | 198,987 → 192,110 | 9,150 → 8,972 |
| 20250902170441 | 5,641 | 712 | 4,929 | 255,978 → 246,307 | 11,494 → 11,275 |
| 20250902170447 | 8,125 | 1,056 | 7,069 | 362,516 → 348,586 | 14,737 → 14,506 |
| 20250902171202 | 8,664 | 1,174 | 7,490 | 387,032 → 371,505 | 15,414 → 15,086 |
| 20250902171204 | 9,347 | 1,102 | 8,245 | 402,992 → 388,439 | 16,119 → 15,854 |
| 20250904233748 | 10,211 | 1,321 | 8,890 | 448,636 → 430,821 | 17,296 → 16,921 |
| 20250905172054 | 8,606 | 1,122 | 7,484 | 376,805 → 361,864 | 14,643 → 14,333 |
| **All** | **59,682** | **7,551** | **52,131** | **2,623,241 → 2,522,716** | **34,180 → 33,708** |

The sum over separate fields falls by 100,525 blocks (3.83%). The shared union falls by 472 blocks (944 MiB, 1.38%). Shared totals across segments are smaller than the sum of the rows because meshes overlap in the same volume.

The [history](results/compact/history.json) records 1,158 verified source keys. Subtract just those keys from the shared union and 33,032 original or 32,561 compact keys remain. Both counts include the observed failed key. Excluding that attempted key as well leaves 33,031 and 32,560 keys outside this recorded history. A new key alone cannot establish independent tissue.

The history covers every required data block for 27 original and 30 compact plans. The three additional plans are `20250511003658` (134, 69) and `20250904233748` (22, 69) and (91, 63). The census uses recorded object identifiers. Your local cache may differ.

## Selection and checks

The [pinned index](FIELDMAP_INDEX.md) admits centers with a complete 9 × 9 surround, agreement with the original fine grid, valid historical and clipped December geometry, registration support and an in-bounds crop within the size limits. We keep every eligible center, including existing cautions. The other 101,138 addresses remain excluded. The [census receipt](results/compact/census.json) lists first exclusions in ascending flag order, counts by axis, distributions and all fields using the observed key.

1. Take the original fine 5 × 5 control patch in absolute voxel coordinates. For each axis keep the interval from floor(minimum) minus 24 to ceil(maximum) plus 25, with the end excluded. The original centered crop expands this interval to a multiple of 16. Its total extra space is 0–15 voxels per axis.
2. Keep each length fixed. Allow only even shifts that retain the entire guarded interval within the scan. Minimize the number of 128-wide chunks per axis, then the shift magnitude, then the signed shift. The product of the three axis counts is the number of source blocks. A zero shift wins whenever it has the same cost.
3. The [census code](compact_census.py) uses the distance to the next chunk boundary at each end. Round the displacement away from zero to an even integer. Since the total slack is smaller than one chunk, each end can cross at most one boundary. A larger displacement in the same direction cannot discard another chunk. Reject any candidate adding a new key. The [builder](compact_field.py) separately enumerates legal moves.
4. Check the source subset for each field. Translate all 25 controls to local float32 XYZ and add the origin back in float64. Require exact recovery of the original coordinates. Round local coordinates to nearest with ties to even before restoring the origin. Require exactly the same absolute integer addresses in both plans.

Across 1,492,050 control visits, 2,867 have at least one half-voxel tie. Rounding in global coordinates would change 1,403 visits. Both tested plans agree on every address. One axis moves in 7,208 fields, two in 336 and three in 7.

These checks apply to the unedited geometry. Later floating-point editing and saving in a different local frame can produce different stored results. The census cannot establish image quality, sheet identity or CT availability. The addresses were studied retrospectively and many fields overlap.

## Reproduce or inspect

`--verify` rebuilds the original index from pinned geometry, regenerates the census and compares the encoded receipt byte for byte. To write a separate copy, use `python compact_census.py --output new-census.json` with a new filename in an existing directory. For one segment, the following lists only the fields with a saving.

```python
from compact_census import plans

p = plans("20250511003658")
for i, (r, c) in enumerate(p["rc"]):
    saved = p["canonical_chunks"][i] - p["compact_chunks"][i]
    if saved:
        print(r, c, p["shift_zyx"][i].tolist(), int(saved))
```

The `plan_sha256` digest covers little-endian signed int32 rows in ascending segment ID, row and column order. Each row has 13 integers, in order, comprising center RC, original start ZYX, shape ZYX, shift ZYX and both chunk counts, original first. Segment hashes use only that segment's rows. Each `union_zyx_sha256` covers lexicographically sorted distinct chunk ZYX triples in the same integer encoding. Array bytes are C order without a file header.

The [fine scan](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/volumes/20260304131111-2.215um-0.4m-111keV-masked.zarr/0/.zarray), meshes and registrations are from the Vesuvius Challenge and contributors under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Keep the [data citation](DATA.md) and [source references](results/fieldmap/return_sources.json). OpenAI Codex agents implemented the planners and computed the derived counts and checks. Original code is [MIT licensed](LICENSE).
