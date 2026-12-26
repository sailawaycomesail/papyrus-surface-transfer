# Eight fine CT fields for checking render support

A shifted crop can check a deep render without another scan or more source blocks. On eight PHerc0343P fields, the original crop, a shifted reference and a wider render crop fit within **the same 148 native blocks**. We compared the bytes in all 24 arrays with a second reconstruction. They agreed at every address.

This is a deliberately challenging geometry test on one masked scan. A synthetic translation moves every control by three voxels. The number of samples outside the original crop was already knowable from the geometry before downloading CT. It does not measure a typical rate of brush failures. Saved desktop strokes were a separate exercise and had no part in choosing the fields.

## Reproduce the trial

Use the [project environment](USAGE.md#install) from a full checkout. These commands need no network.

```sh
python support_trial.py --verify
python -m unittest -v test_support_trial
```

The verifier repeats the selection and checks its [local protocol lock](results/support/trial/lock.json), [eight addresses](results/support/trial/plan.json), [requests and hashes](results/support/trial/objects.json) and [recorded crop comparisons](results/support/trial/checks.json). Without a cache the report has `reconstructed: false`. This mode verifies recorded digests and counts without reading CT.

For a complete local cache, use the first command below. Only the second permits network requests to fill a missing cache. Use a dedicated directory. The reader checks every payload against its recorded SHA-256.

```sh
python support_trial.py --verify --cache fine-cache
python support_trial.py --verify --cache fine-cache --fetch --max-mib 297
```

An empty cache needs 310,378,737 payload bytes including one 241-byte header. The cap counts attempted payloads, including retries. The 297 MiB example leaves no room for a second whole-block attempt. Verified files persist if the transfer stops. Inspect an error before resuming. A modified cached payload is a failure. No missing block gets a zero substitute.

With a cache the verifier decodes the standard, shifted and expanded boxes with the [fine reader](fine_reader.py). It also assembles the expanded volume directly from native block boundaries, then cuts the original and shifted regions from that array by global integer address. This second calculation shares the same authenticated source bytes. It bypasses the reader’s box assembly. Comparisons cover 143,441,920 original voxels, 143,441,920 shifted voxels and 207,781,888 expanded voxels. These counts overlap. The expanded cuts require 64,339,968 additional logical bytes across all fields. They add no source keys. Retaining only the original local project discards that context, so full verified blocks may need downloading again.

## Roster and signs

Rows and columns are zero-based controls on the original fine grids. Each field contains the 5 × 5 controls around its center. Count one sample for each pixel at each of the five normal offsets. “Outside” means a strictly negative distance to an outer voxel-center plane after the simulated translation. A positive safety margin is a separate threshold.

| Segment | Row, column | Selection | Y motion in voxels | Native blocks | Outside |
|---|---:|---|---:|---:|---:|
| 20250511003658 | 47, 87 | Challenge | −3 | 12 | 210 |
| 20250902170435 | 83, 93 | Challenge | +3 | 16 | 633 |
| 20250902170441 | 22, 46 | Challenge | +3 | 24 | 456 |
| 20250902170447 | 108, 69 | Challenge | −3 | 16 | 535 |
| 20250902171202 | 59, 62 | Challenge | −3 | 24 | 90 |
| 20250902171204 | 62, 66 | Challenge | −3 | 24 | 16 |
| 20250904233748 | 44, 82 | Selection control | −3 | 16 | 2,195 |
| 20250905172054 | 59, 89 | Selection control | +3 | 16 | 2,001 |
| **Total** | | | | **148** | **6,136** |

For the first six meshes, the chosen field had to produce at least one outside sample in the original box after motion. For the last two we dropped that requirement and retained the other checks. Both selection controls happened to cross a face. The **original, unedited grids in their original crops** provide the in-bounds check. The shifted reference was screened for the translated grid only. Check support again for any other edit or unedited surface before using that reference.

## What was fixed before the requests

1. Use [eligible fine fields](FIELDMAP_INDEX.md) with neither index caution and an even canonical Y origin. Process segments in ascending order. Within each segment choose the first admissible field in ascending native block count, row and column. Keep the standard 24-voxel guard and original project dimensions.
2. Combine the [earlier inventory](results/compact/history.json) and [prior eight-field ledger](results/compact/trial/objects.json). Exclude all 1,326 verified block addresses and one previous failed address, including face, edge and corner neighbors. Apply the same exclusion to each prior selection and the three pilot footprints specified by `PILOTS` in [the selector](support_trial.py). Nearest Chebyshev distances in block indices were two to previous attempts and three between selected fields. This separation applies to recorded fine-volume accesses. Historical geometry and other acquisitions can depict the same material.
3. Evaluate the [five-plane model](SUPPORT_PLAN.md) on the original grid. Pick the nearer Y face using extrema of the sample positions, choosing low Y on a tie. Translate all 25 controls toward it by three 2.215 µm voxels. Check the surrounding geometry and both historical and December return paths. The model uses the same signed offsets from −51.84 through +51.84 µm on a 312 × 312 raster throughout.
4. Shift the reference origin by four voxels in the selected direction while retaining the original dimensions. Separately expand Y to both boundaries of the intersecting 128³ source blocks, with no change to X or Z. Require three distinct origins and at most 64 MiB logical expanded size. Rebase the float32 controls exactly and preserve nearest-even voxel addresses. Require more than 0.001 voxel of clearance before motion in the original box and after motion in both other boxes. These render boxes do not replace the project used for editing.
5. Keep all selected fields, including unavailable ones. The local selection lock is dated 26 December 2026 at 17:18:48 UTC. It covers the script prefix through `verify_case`, plan, exclusions, order, acquisition limits and software digests. It has no external timestamp. The first new request was logged at 17:19:45 UTC. A single worker reused the authenticated header and obtained all 148 scheduled blocks on their first attempts, below the ceiling of 240 requests. The 296 MiB total excludes the already cached header.

The [source scan](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/volumes/20260304131111-2.215um-0.4m-111keV-masked.zarr/0/.zarray) and geometry are by the [Vesuvius Challenge and contributors](https://scrollprize.org/data#how-to-cite). Keep [the credits](DATA.md) and [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) terms with derivatives. OpenAI Codex agents prepared the selection, acquisition and checks. Original code is under [MIT](LICENSE). These checks address data availability and placement within a native volume. They give no ground truth for anatomy or ink.
