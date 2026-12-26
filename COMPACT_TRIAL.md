# Eight paired CT crops on previously unused source blocks

**Changing the crop origin by two or six fine voxels cut the source requirement from 168 chunks to 114** on eight deliberately selected fields of PHerc0343P. The smaller request list would save 108 MiB across these fields. The unedited surface image and the 25 control neighborhoods matched byte for byte in every pair.

The fields were chosen because the compact plan already predicted a saving. This test checks what survives the shift. The 32.1% reduction here does not estimate a typical saving across other fields.

## Replay the comparison

From an [installed checkout](USAGE.md#install), run these commands offline.

```sh
python compact_trial.py --verify
python -m unittest test_compact_trial
```

The first command repeats the geometry selection, calls the [project planner](compact_field.py) on every selected center and checks the [recorded results](results/compact/trial/report.json). It compares both copies of the [archived control cubes and surface images](results/compact/trial/samples.zip) directly. For the much larger overlapping CT volumes, this offline mode checks the dimensions, recorded difference counts and [matching hashes](results/compact/trial/checks.json).

To repeat the full voxel comparisons, use an existing verified cache. For an empty or incomplete cache use the second command instead. Only the second command permits network requests. An empty cache requires 352,321,777 payload bytes including one 241-byte header. Allow additional disk space for receipts.

```sh
python compact_trial.py --verify --cache fine-cache
python compact_trial.py --verify --cache fine-cache --fetch --max-mib 337
```

With a cache, the verifier authenticates each [source object](results/compact/trial/objects.json), assembles both crops and compares their shared voxels by absolute address. It also reconstructs the intersection independently from native blocks and resamples the control cubes and surface directly from that intersection. Neither route substitutes values for missing responses.

## What changed

Rows and columns are zero-based controls on the original grid. The shift is the compact origin minus the canonical origin in Z, Y, X order. A source chunk is an uncompressed 128 × 128 × 128 block, exactly 2 MiB. The center of the field stays in the same place on the fragment.

| Segment | Row, column | Shift in Z, Y, X | Canonical chunks | Compact chunks | Shared voxels |
|---|---:|---:|---:|---:|---:|
| 20250511003658 | 96, 18 | 0, 0, +2 | 16 | 12 | 15,744,512 |
| 20250902170435 | 95, 95 | 0, −2, 0 | 24 | 12 | 14,896,640 |
| 20250902170441 | 134, 96 | +2, 0, 0 | 16 | 12 | 15,744,512 |
| 20250902170447 | 83, 94 | +6, 0, 0 | 20 | 16 | 17,651,200 |
| 20250902171202 | 34, 65 | 0, +2, 0 | 32 | 16 | 19,353,600 |
| 20250902171204 | 153, 95 | 0, 0, −2 | 16 | 12 | 14,082,048 |
| 20250904233748 | 144, 102 | 0, 0, −6 | 20 | 16 | 15,129,600 |
| 20250905172054 | 115, 86 | +2, 0, 0 | 24 | 18 | 24,741,376 |
| **Total** | | | **168** | **114** | **137,343,488** |

The compact source set was a strict subset of the canonical set for each field. Reading the full comparison therefore took 168 distinct chunks. Building just the compact fields would take 114. These counts concern payload bytes and requests. Actual transfer time depends on the network and cache.

Both conventions store the same dimensions and a total of 138,788,864 voxels each. Shifting the box exchanges thin boundary strips containing 1,445,376 voxels per convention. All eight pairs have different whole-crop hashes. **Keep the local coordinates with their matching volume and origin.** Never replace one volume with the other under an unchanged local surface.

## What matched

| Check on unedited geometry | Compared | Differences |
|---|---:|---:|
| CT within both boxes, by global index | 137,343,488 voxels | 0 |
| All 25 neighborhoods per field | 439,400 bytes | 0 |
| Portable surface image at zero normal offset | 778,752 pixels | 0 |

Each field uses a 5 × 5 patch from the same float32 fine grid. Subtracting the corresponding origin and adding it back recovered every original control exactly. A 13³ neighborhood extends six native voxels in each direction around the crop-local position rounded to nearest even. Even shifts preserve that rounding convention, including exact ties.

The [portable renderer](fieldmap_view.py) uses the interior 312 × 312 pixels of a 390-square linear raster. Each pixel samples a bilinear surface position and then uses trilinear CT interpolation. For a zero-based interior index `i`, the continuous grid coordinate is `(i + phase) * scale` where `scale = float32(2.215 / (20 * 8.64))` and `phase = float32(2.5 / scale) - 194.5`. Values are rounded to nearest-even bytes. The archive stores unsigned bytes in C order, with `cubes.u8` shaped [25, 13, 13, 13] in row-major control, Z, Y, X order and `zero.u8` shaped [312, 312] in row, column order.

## How the eight fields were fixed

We considered all [eligible fields](FIELDMAP_INDEX.md) and reconstructed the centered envelope including its 24-voxel guard and lengths rounded up to multiples of 16. For each axis we enumerated even shifts retaining the entire guard, original length and scan bounds. The rule minimizes intersected chunk count, then absolute shift, then signed shift. Because the centered envelope has at most 15 spare voxels split between the two sides, checking shifts from −8 through +8 suffices.

In ascending segment order, choose the improving field with the lowest canonical cost, then the largest block reduction, then the lowest row and column, subject to separation and the request cap. The **entire canonical footprint**, including its margins, had to stay at Chebyshev chunk-index distance at least two from the [1,158 previously verified chunks and one failed key](results/compact/history.json) and from every earlier selection. This excludes shared faces, edges and corners. All eight meshes yielded an eligible field.

The [local lock](results/compact/trial/lock.json) records the protocol, [roster](results/compact/trial/plan.json) and request digest at 16:22:15 UTC on 26 December 2026. The first request was logged at 16:22:24 UTC. These local timestamps have no independent registration. The original acquisition reused the pinned header and allowed at most 185 serialized requests, including retries. All 168 requests succeeded on the first attempt. No site was replaced. The plan retained unavailable views separately in case of a failure.

## Post hoc observation at row 96, column 18

After acquisition we noticed a useful example for the [contrast screen](CONTRAST_CENSUS.md). The center neighborhood ranges from 44 to 61, yet **seven nearby controls** have exactly 31 at all 2,197 voxels. Both crop conventions agree. This observation was outside the selection and primary comparison.

With the full trial cache, inspect the first warning and then classify the rest of the field. Both commands are offline.

```sh
python contrast_probe.py 20250511003658 96 18 --cache fine-cache
python contrast_probe.py 20250511003658 96 18 --cache fine-cache --complete
```

The first command reads one native block at ZYX index (79, 51, 29), proves constant neighborhoods at (97, 16) and (97, 17) and leaves 21 controls unknown. The second reads nine blocks and also finds all five controls at row 98, columns 16 through 20, constant. These data describe stored CT. They do not establish whether a particular edit is correct or visible.

The study covers unedited fields from one masked 2.215 µm scan. Block separation refers to recorded fine-scan requests. Other images may show the same material. The result gives no guarantee of identical rounding after editing or in the native desktop renderer. See [the separate editing examples](COMPACT_QUICK.md).

[Source scan](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/volumes/20260304131111-2.215um-0.4m-111keV-masked.zarr/0/.zarray) and surface geometry by the Vesuvius Challenge and contributors. See [credits](DATA.md) and [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). OpenAI Codex agents conducted the independent analysis and automated checks. Original code is under [MIT](LICENSE).
