# PHerc0500P2 · four-field CT replay

[Run the checker](p2_check.py) · [Inspect its receipt](results/p2/check.json) · [See the original plan](results/p2/plan.json) · [Download the two grids](P2_GRID.md)

The [protocol](results/p2/protocol.json) chose one example from each of four regions before the CT study. The [checker](p2_check.py) reads those four fields from the completed study and rebuilds their CT and spatial masks. It uses no detector, class values, network connection or imports from the production renderer. It shares the stored geometry, CT data and Delta3D decoder with the study.

**Every CT byte and mask entry matched.** The replay checked 5,505,024 bytes, 262,144 mask entries and 13,748,028 native trilinear samples. In the fourth field, 70 mid rays and 62 coarse rays were excluded, giving a direct check of missing geometry. Averaging at the eight mid offsets changed 813,081 output bytes relative to the center-only mid control. This is an implementation check on four planned examples, separate from any comparison of prediction quality.

| Field | Row, column | Mid | Coarse | Mid point |
|---|---|---|---|---|
| `007` | 2176, 1280 | 0.943 / 0.139 | 0.933 / 0.116 | 0.945 / 0.137 |
| `066` | 3072, 2304 | 0.936 / 0.180 | 0.929 / 0.153 | 0.938 / 0.177 |
| `160` | 4352, 1024 | 0.935 / 0.127 | 0.934 / 0.130 | 0.936 / 0.126 |
| `186` | 4736, 256 | 0.873 / 0.006 | 0.874 / 0.003 | 0.873 / 0.005 |

The input field numbers are zero-based. Coordinates are zero-based pooled row and column. The three correlations in each row compare the fine acquisition with mid, coarse and mid point, in that order. Each is a single Pearson correlation across all 21 planes at jointly usable positions, recorded as forward / reversed depth. Reversal preserves the same spatial support. The correlation check can detect a sign mistake on these fields. It cannot prove absolute registration accuracy.

## What is recomputed

1. Read the two packed TIFXYZ meshes and check the coordinate hashes. Rebuild the pooled pixel centers by averaging four consecutive fine pixel centers. Form the positive depth direction from the row derivative crossed with the column derivative. Check support in all four incident quads, including the halo.
2. Independently recover the 16 orientation quadratics from determinants at both depth endpoints and zero. Test their endpoints and any interior minima. Require a positive surface bound and a continuous lower bound above both 10% of the surface bound and `1e-6`. The [production implementation](ray_guard.py) additionally pads its bounds for floating-point error. The resulting Boolean masks must match the plan exactly. This replay covers the four planned fields and does not substitute for that conservative bound on arbitrary geometry.
3. Reconstruct the 16 × 16 block footprints and compare their ordered SHA-256 hashes to the plan. Parse the cached shard indexes, check CRC32C, decode the indicated chunks and check individual CT digests against [the study](results/p2/study.json). Each `chunk_pins_sha256` summarizes the concatenated 64-character ASCII digests in numeric Z, Y, X order. A missing cache file is an error. An unfilled part of the local box receives a negative sentinel so even one required neighbor in a gap fails the check.
4. Reconstruct the published fine stack from 118 pages centered at 58.5. For output plane `j` take four pages centered at `58.5 + 4(j−10)` and round to the nearest even byte on ties. This uses pages 17 through 100. The middle plane has zero nominal offset.
5. Evaluate trilinear CT interpolation directly with the eight neighboring voxel values. Coarse and the mid point control take one center sample per bin. Mid averages eight samples at every combination of ±¼ pooled pixel in row, column and depth. The four lateral rays combine neighboring positions and directions with weights `9/16, 3/16, 3/16, 1/16`. The combined directions retain their interpolated lengths. The depth spacing is 8.86 µm and the mid guard reaches ±90.815 µm. Across these four fields the greatest shortening of the outermost sample due to mixing directions was below 0.069 µm.
6. Compare every output byte and require identical masks. A usable ray needs some nonzero intensity in pages 2 through 18 inclusive. Donor rays must also pass the geometry check. All pixels enter the byte comparison, including the zeros stored at invalid locations. The mask count covers all four conditions. The native sample count includes the eight mid samples and both point controls on supported rays, excluding the published fine layers.

## Run locally

From the project root, install the [project dependencies](requirements.txt). The first two checks require no CT cache or study run.

```sh
python -m unittest -v test_p2_check
python p2_check.py --geometry-only
```

For a full replay, use the output `fields` directory and `SCROLL_CACHE` from [the CT study](p2_study.py). For example, with a study in `./study` and the matching cache in `./ct-cache`, run

```sh
python p2_check.py --fields ./study/fields --cache ./ct-cache --verify
```

The published study is the default source of hashes. To cross-check a regenerated record, add `--study ./study/study.json`. Use `--out NEW.json` in place of `--verify` to save a new receipt. The dependencies include NumPy, tifffile, google-crc32c and vc-delta3d. Correlations and interpolated ray length diagnostics are recorded to ten decimal places. All stored CT values and Boolean masks are checked exactly.

The [Vesuvius Challenge](https://scrollprize.org/data) and its contributors provided the materials. See [credits, provenance and CC BY-NC 4.0 terms](DATA.md).
