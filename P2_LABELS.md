# PHerc0500P2 · where the published annotations apply

[Support census](results/p2/support.json) · [18 source hashes](results/p2/label_sources.json) · [Support reader](p2_labels.py) · [Study protocol](results/p2/protocol.json)

The PHerc0500P2 fragment has **2,830,770 supervised validation centers in 248 complete fields** at 8.86 µm pitch. This is the starting population for comparisons. Geometry, CT and prediction availability can further reduce it. The census uses two support masks and leaves the mark values closed.

## Reproduce the census

Run from the project root with the [project dependencies](requirements.txt). The first command retrieves any missing support objects and checks the published census. The second repeats the check offline. The optional environment variable enables the full offline support test.

```sh
python p2_labels.py --cache ./p2-masks --fetch
python p2_labels.py --cache ./p2-masks --verify
P2_LABEL_CACHE=./p2-masks python -m unittest -v test_p2_labels
```

Use `--output new.json` in place of `--verify` to write a separate, previously absent report. The CLI cannot fetch annotation values. It accepts six validation and supervision shards and twelve JSON headers across the three assets. The pins cover exact upstream bytes. On acquisition, the reader checks each group header in memory and retains only its SHA-256 verification stamp in `zarr.json.checked` to avoid storing source paths. An offline run uses these three stamps and rechecks every array header and support payload. Use a fresh cache to repeat the three group schema checks against the source. Damaged existing files stop the run.

## Canvas and sampling phase

Use the exact segment identifier `20250825181859--1` with **two hyphens**. The [20260918 publication](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0500P2/segments/20250825181859--1/ink-labels/2.215um-volume-20250526151718/20260918/supervision.zarr/zarr.json) is already placed on the fine scan canvas. The historical YX offset `[32.4, 34.0]` is provenance. Adding it again would move the comparison.

| Level | Pitch | Rows × columns | Validation | Supervision ∩ validation |
|---|---:|---:|---:|---:|
| 0 | 2.215 µm | 24,760 × 13,880 | 228,008,000 | 45,291,573 |
| 1 | 4.43 µm | 12,380 × 6,940 | 57,002,000 | 11,322,928 |
| 2 | 8.86 µm | 6,190 × 3,470 | 14,250,500 | 2,830,770 |

Every supervised pixel lies inside validation at each level. Use the actual level-2 masks. The supervision raster equals `level0[::4, ::4]` and `level1[::2, ::2]` exactly. All other phases differ, by at least 2,293 pixels at level 0. Validation alone leaves all phases tied. The support audit establishes the phase of the supervision pyramid only.

The [ordinary fine surface volume](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0500P2/segments/20250825181859--1/surface-volumes/2.215um-0.4m-111keV-volume-20250526151718.zarr/2/.zarray) has 118 planes on these 6,190 × 3,470 addresses. The [t2 version](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0500P2/segments/20250825181859--1/surface-volumes/2.215um-0.4m-111keV-volume-20250526151718-t2.zarr/2/.zarray) has 6,198 rows. Keep the [ordinary fine mesh](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0500P2/segments/20250825181859--1/mesh/20250825181859-on-20250526151718-2.215um.tifxyz/meta.json). Its continuous control lookup at the level-2 pixel center uses `((row + 0.5) / 5, (column + 0.5) / 5)`. This geometry convention differs from the discrete pyramid phase above.

## Field selection and context

The 128-pixel lattice starts at (0, 0). Among 1,296 complete tiles, retain every one with at least one jointly eligible center. The 46-row and 14-column incomplete strips contain 2,530 validation centers and zero supervised centers. The 248 fields include 97 fully eligible tiles, 172 at least half covered and 31 below 10% coverage. The median count is 15,122. The field at (3840, 2560) contributes a single eligible center.

| Region in raster order | Row range | Column range | Fields | Centers |
|---|---:|---:|---:|---:|
| 1 | [1994, 3847) | [651, 2005) | 100 | 1,191,448 |
| 2 | [3038, 3847) | [2093, 2693) | 30 | 269,183 |
| 3 | [3463, 5516) | [789, 2339) | 102 | 1,208,313 |
| 4 | [4544, 5113) | [36, 505) | 16 | 161,826 |

Regions are four-connected components of the intersection. Rows and columns are zero-based with exclusive upper limits. Bounding boxes can overlap. Use component membership for a regional score. No field contains eligible pixels from two regions.

There are 842 complete 128 × 128 windows at stride 64 **wholly inside the union of the retained tile rectangles**. Before CT exclusions, 965 eligible centers have one window, 151,288 have two, 101,492 have three and 2,577,025 have four. The offline test enumerates this directly and compares with [the quadrant assembler](nine_overlap.py). Neighboring windows share data.

## Use in an evaluation

`p2_labels.masks(directory)` returns Boolean validation and supervision arrays in YX order. The `level2_tiling.sites` list is in row-major order. Each row gives the top-left `origin_rc`, both individual counts, their intersection under `evaluation`, and the region IDs.

Only after freezing the analysis and predictions, the separate Python entry point `p2_labels.classes(directory, allow_classes=True, fetch=True)` can retrieve the single level-2 mark shard. It returns the unmodified uint8 canvas and a receipt with the object key, byte count, SHA-256 and decoded array SHA-256. Retain the first receipt and pass its compressed-object `sha256` as `expected_sha256` on replay. Without that digest, first access records the observed bytes and cannot verify their identity against an earlier read. Neither the support manifest nor the CLI contains this shard. Missing supervision means unknown. Do not count unsupported pixels as negatives.

The [Vesuvius Challenge catalog](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/metadata.min.json) identifies this as a **fragment** with transferred marks and an unknown original annotation scan. Agreement with inherited marks measures a property of this one fragment and alignment. Four regions and overlapping detector windows do not constitute independent specimens. Credit goes to the Vesuvius Challenge data, segmentation and annotation contributors. The derived census and spatial summaries retain the [data attribution and reuse terms](DATA.md).
