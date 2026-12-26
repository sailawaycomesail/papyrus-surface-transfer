# How close is the old supervision on PHerc1667?

**The same-surface check passed all 167 fields. A different wrap still came within 56.95 µm.** Recalculate that example, inspect the public masks and repeat the six-surface search below. The result describes the geometry of published supervision. It cannot establish which examples the detector saw, whether the CT samples coincide, or whether two positions describe the same writing.

The [September-only example](clearance_pair.py) and this historical screen use different reference sets. Here we compare September validation positions against **August** supervision on six surfaces. The [source ledger](results/clearance/audit/sources.json) gives exact URLs, coordinate frames, Xet identifiers and SHA-256 hashes. These checks read no ink classes, CT voxels, previews or model predictions.

## Check the release offline

Run from the complete v2.17.0 checkout with the [core dependencies](requirements.txt). The replay uses one CPU process. For a new environment on Linux, use the following Bash session. The package installation requires network access unless already cached.

```bash
LAB="$(mktemp -d)"
uv venv --python 3.14 "$LAB/core"
PY="$LAB/core/bin/python"
uv pip install --python "$PY" -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$PY" -m unittest test_clearance_audit
"$PY" clearance_audit.py --verify
```

The default verification works from the [2.3 MiB audit directory](results/clearance/audit/). It reconstructs all candidate masks from six public September shards, checks the earlier same-surface exclusion, verifies the selected endpoints and distances of **2,004 pairs** and recomputes the strict flags. It also independently interpolates the four [example geometries](results/clearance/audit/witnesses.json) and their phase ranges. The full-grid minima and August presence at those examples require the optional inputs below. To keep a local copy of the statistics, substitute `--out "$LAB/summary.json"` for `--verify` with an unused filename.

| Candidate | Fields | Eligible centers | Fields within 250 µm¹ | Strict fields | Strict centers |
|---|---:|---:|---:|---:|---:|
| w023 | 52 | 589,349 | 0 | 18 | 233,005 |
| w028 | 42 | 401,932 | 31 | 0 | 0 |
| w031 | 73 | 594,493 | 8 | 16 | 186,305 |
| Total | 167 | 1,585,774 | 39 | 34 | 419,310 |

¹ Each field counts once using its **nearest** padded control pair over all six surfaces before expanding for context. The strict screen below uses expanded footprints and a movement allowance. Neither column measures the number of shared annotations.

## Recheck the historical evidence

Use a private cache. The first command fetches only 29 compressed **supervision presence** chunks from the [aligned corpus](https://huggingface.co/buckets/scrollprize/datasets/tree/ink_9um/labels/aligned-scrollprizeorg-21slices) and checks every reported witness count. The second also retrieves and audits the 18 original XYZ planes, totaling 458,558,916 bytes. Budget about 500 MiB of disk space and 2 GiB of available RAM. The cache uses hard links for completed downloads.

```bash
CACHE="$LAB/geometry"
"$PY" clearance_audit.py --witness --cache "$CACHE" --fetch --verify
"$PY" clearance_audit.py --full --cache "$CACHE" --fetch --verify
"$PY" clearance_audit.py --full --cache "$CACHE" --verify
```

The third command repeats the full comparison offline. The cache layout is `w023-x.tif` and analogous planes, plus `presence/w023-ROW-COL.blosc` for the old subset. An existing file with a different hash fails verification. Original aligned masks remain outside the release. Use the publisher's terms for those inputs.

For a separate live provenance check, run the following command. It does not alter the pinned results.

```bash
"$PY" clearance_sources.py --refresh
```

This checks the six original TIFXYZ metadata files, surface-volume headers, supervision headers, every August directory entry and the September mask objects. It also decompresses one identified all-zero August block. The live directory can change. A change in membership, upload date or Xet identity fails this check, while the historical ledger remains usable offline.

## Read the coordinates

All six non-t2 surfaces reference **PHerc1667, volume 20251217075048**, at 2.399 µm per voxel. The native stack headers give 109 layers and 9.596 µm level-2 XY spacing. Each control grid dimension times five matches the corresponding pooled canvas dimension. The two coordinate conventions matter when reading [fields.json](results/clearance/audit/fields.json) and [witnesses.json](results/clearance/audit/witnesses.json).

- The field `origin`, witness `candidate` and witness `old` are zero-based **pooled row, column**. Evaluate the nominal surface at control coordinates `(row + 0.5, column + 0.5) / 5`, with bilinear interpolation on four valid controls. The republished canvas already includes its alignment. Do not add historical offsets again.
- In a field's `tile.dist` or `context.dist`, the `candidate_rc` and `other_rc` addresses index the **control grids** directly. In both JSON files, `candidate_xyz` and `other_xyz` give absolute **X, Y, Z** in 2.399 µm scan voxels. Distances and bounds are in micrometres.

To inspect a specific pair from Python in the repository root, run the following snippet in the same environment.

```python
import json
from math import dist
from clearance_audit import cohort
from clearance_sources import PITCH, released

origins, masks, strict = cohort("w028")
pair = json.loads(released("witnesses.json"))["candidates"]["w028"]["witnesses"]["w023"]
print(pair["candidate"], pair["old"])
print(round(PITCH * dist(pair["candidate_xyz"], pair["other_xyz"]), 2))
```

The two addresses are `[6359, 2639]` and `[7320, 2939]`. The distance is **56.95 µm**. Allowing independent shifts of −1, 0 or +1 pooled pixel along both axes on each surface yields 81 combinations and a range of 56.95–65.03 µm. These shifts test local sampling sensitivity. They do not estimate the true registration error.

## How the screen works

1. **Select fields before looking at distances.** On w023, w028 and w031 retain all complete 128-square fields on the disjoint origin-zero lattice with any September validation ∩ supervision. Every validation center was supervised. No eligible edge strip was dropped. The August same-canvas block and its eight neighbors have the verified zero identity at every retained field.
2. **Include uncertain August positions conservatively.** In each of the six published representations, every block differing from the all-zero identity counts in its entirety as possibly supervised. This includes w029, an online-validation case. The ledger covers all 58,880 directory entries. It stores 2,546 exceptions explicitly. The remaining entries share the same all-zero identifier.
3. **Search two footprints.** Compare whole candidate tiles to whole possibly supervised tiles. Repeat with both sides expanded by 127 pooled pixels, clipped to the canvas. This covers any axis-aligned, unaugmented 128-square patch touching the tile. Round outward in control coordinates and include two extra nodes per side. Discard all-minus-one holes and record their counts. The exhaustive check computes the exact nearest control pair for every field, source and footprint. The search prunes only when the triangle inequality rules out a closer pair.
4. **Apply a post hoc sensitivity screen.** A bilinear point on a complete quad falls inside the XYZ bounding box of its four controls. Subtract the largest complete-quad box diagonal on each side from the nearest control distance to obtain `surface_lower`. Subtract a further 60 scan voxels per side, 287.88 µm combined, for possible depth and interpolation movement to obtain `depth_lower`. Clamp both at zero. We retained this allowance after confirming the actual 109-plane headers. The `strict` flag requires no missing controls in the expanded candidate footprint and a `depth_lower` **above 250 µm** for all six sources. This assumption applies only to complete bilinear quads and the stated movement range. A zero bound leaves proximity unresolved. Historical holes, different interpolation, unknown augmentation or additional training sources prevent an independence claim.
5. **Look for specific supervised neighbors.** This second, targeted check followed the tile screen. For every unexpanded source minimum at most 250 µm, take all potential historical blocks whose padded footprint includes that historical control. The resulting 29 blocks comprise 18 on w023, nine on w029 and two on w031. Compare each eligible candidate center to the nearest August supervision presence on each different sampled surface. This can establish examples of proximity only. In w028, **22,282 eligible centers across nine fields** lie within 100 µm of the sampled w023 supervision. At 250 µm the count is **100,148 across 17 fields**. An empty result establishes no exclusion beyond the sampled subset.

The [summary](results/clearance/audit/summary.json) distinguishes `all` sources from `other` surfaces. For example, w023 against other surfaces has an expanded minimum control distance of 469.36 µm and a nominal `surface_lower` of 268.26 µm. Including the same surface brings the control minimum down to 50.85 µm. Overlapping padded controls on w031 likewise warrant caution. None of the thresholds certify an independent test set.

## Provenance and limits

The [checkpoint snapshot](https://huggingface.co/scrollprize/ink_9um/commit/7109667e2607db1b90c37c8b09cb876ea7fe7bb1) dates to 14 August 2026. The aligned files were uploaded on 18 August. The [corpus description](https://huggingface.co/buckets/scrollprize/datasets/resolve/ink_9um/README.md) and [reference training configuration](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vesuvius/src/vesuvius/ink_detection/configs/aligned21_hybrid_3d2d.json) describe the inputs. They do not recover the checkpoint's exact training roster.

Credit the [Vesuvius Challenge](https://scrollprize.org/data#how-to-cite), the annotation and alignment contributors, and the data creators in [DATA.md](DATA.md). The included open-data masks, geometry extracts and derived research outputs retain [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) terms. Original code is [MIT licensed](LICENSE). OpenAI Codex agents prepared the workflow, comparisons and verification.
