# Check the locations without opening any CT

From the release root, run these commands in the [core environment](USAGE.md#install). They need the released grids, manifests and local geometry code. They do not retrieve CT or load annotations, model weights or predictions.

```sh
python continuous_plan.py --verify
python continuous_audit.py
```

The [selector](continuous_plan.py) reconstructs the published reservations and repeats the full search against the [recorded history](results/continuous/history.npz). The [second check](continuous_audit.py) evaluates every plane of every selected context as one surface, then recomputes the read boxes and verifies the prior UV clearances. The [plan](results/continuous/plan.json) records eligible and excluded counts, selected sites and sorted chunk footprints. Missing reason keys indicate zero. Exclusion counts use the first reason encountered. The two counts beginning with `no_` describe complete candidates before exclusions.

## What the history covers

The local inventory was taken at 17:40:24 UTC on 25 December 2026 before this measurement. The [index description](results/continuous/history.json) records shapes, bit values, SHA-256 and per-volume counts. Each uint8 array uses level-0 chunk indices in Z, Y, X order. One entry covers a 64³-voxel chunk position. The two reconstructions of the same scroll share an index space for this exclusion test. A given position can carry several flags.

| Bit value | Meaning |
|---:|---|
| 1, 2 | Cached payload in the earlier or December reconstruction, respectively |
| 4, 8 | Possible implicit fill in an indexed shard on the earlier or December reconstruction |
| 16 | Prior documented positions and three-chunk prospective test locations |
| 32 | Published same-surface validation and survey footprints |
| 64 | All eligible 2024 detector windows and the extra XY example sections |
| 128 | PHerc0139 ink-transfer test CT footprints and conservative pilot and training boxes |

We checked 36,375 byte-range files across 26 volume directories against 1,825 cached shard records, including two missing-shard records. The audit used array metadata, file names and lengths, and CRC32C-checked shard indices. It never decoded the payload files. A request for an implicit zero can leave no individual byte range. We excluded all in-bounds positions marked absent in previously indexed shards, including entire missing shards, from the small fresh group. This conservative rule can favor material-rich areas. Only the original retained cache snapshot can reproduce those local observations using `continuous_audit.py --cache` followed by the original cache roots. The compact index makes the location search repeatable elsewhere.

## Selection and limits

The main rectangles use 128-aligned output origins and 128 context pixels on every side. The smaller w016 checks use 128-square outputs starting at 64 modulo 128 on each axis with 96 context pixels per side. All have one additional geometry-only pixel on each edge for derivatives. A complete site needs supported interpolation cells, usable tangents and in-bounds depth samples everywhere. For each 64-square read starting relative to the context origin, the endpoint rays bound all 21 depths. Expand by one millionth of a voxel before flooring and ceiling the extrema. Recomputing with all planes and no padding gave the identical chunk sets.

Reject any site sharing a chunk bearing 32, 64 or 128. Also reject intersections of the context and tangent halo with prior validation, survey and 2024 detector UV windows, allowing for their different pitches. Sort by increasing fraction of chunk positions with any history bit, then by output row and column. Take up to two sites per case and group, skipping shared chunk positions or intersecting UV contexts including halos. Main sites take precedence over the smaller checks. The two qualifying 46527 main candidates share context, leaving only one.

No main candidate on either surface avoided all previous cached CT positions. The two w016 main contexts intersected 17 of 429 and 34 of 438 positions, and 46527 intersected 55 of 183. These counts describe chunk positions, not identical sampled voxels. For clarity, older precomputed surface layers are a different data product from level-0 CT reads. In an auxiliary check, expanding each of the 198 historical PHerc0139 source tiles by two extra grid controls and 16 voxels gave 34 shared chunk positions with the first main context and none with the other w016 contexts.

The two small w016 contexts avoided all recorded flags across 76 and 82 positions, respectively. Here “fresh” is limited to the retained records and specified footprints. It cannot exclude deleted caches, other machines, other uses of the same surface or statistical dependence. The two small outputs are nearby on a single trace. These sites support an engineering comparison, without providing independent labeled evidence of ink accuracy.
