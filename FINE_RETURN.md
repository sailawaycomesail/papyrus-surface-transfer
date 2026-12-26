# Carry one December field edit to three scans

For **PHerc0343P** segment `20250902170441`, [fine_return.py](fine_return.py) takes an edit to either original 7 × 7 December field. It checks the motion and produces new full-size grids for December, the historical reconstruction and the finer 2.215 µm scan. Each frame gets a separate VC3D object ID. The two sample brush strokes are software tests on one familiar patch. They have no expert assessment of sheet placement.

## Try both saved strokes

Run from the [installed checkout](USAGE.md#install). With the separate fine field kit extracted as `kit`, its five geometry files are ready to use offline.

```sh
python fine_return.py --demo --cache kit/geometry
python fine_return.py --demo --cache kit/geometry --output both-strokes
```

Without that kit, populate a dedicated cache once. The first command allows five small HTTPS downloads. The second works offline.

```sh
python fine_return.py --demo --cache fine-cache --fetch
python fine_return.py --demo --cache fine-cache --output both-strokes
```

Choose **one** route and a fresh output directory. The demo uses only selected geometry entries in the checkout’s [PHerc0343P archive](results/region/PHerc0343P-offline.zip). It verifies the original field manifests and source planes, both untrimmed exports and all six expected output hashes. It enables the exterior check for these known strokes. Look for `changed` equal to 49 in each result. Each of `both-strokes/axial` and `both-strokes/profile` contains three folders with a TIFXYZ and a `return.json` each.

| Folder | Level-zero volume | Voxel pitch | TIFXYZ scale per axis | Valid controls |
|---|---|---:|---:|---:|
| `december` | 20261223151716 | 8.64 µm | 0.05 | 9,574 |
| `historical` | 20250521134555 | 8.64 µm | 0.05 | 13,575 |
| `fine` | 20260304131111 | 2.215 µm | 0.012818287037037036 | 13,575 |

**Match the volume before importing.** Coordinates are absolute XYZ voxels in the named scan. Check `coordinates.volume_uuid` in `meta.json` against `target` in the report. These copies do not belong in the small crop’s local frame. Grids keep 165 rows and 126 columns, with missing triples set to −1. The December parent is clipped to local support. The others preserve the full historical mask. Each output uses a descriptive name and a deterministic UUID derived from its volume and name.

## Check your own edit

Unpack the [original December field kit](LOCAL_DEMO.md) into a new directory. Open a copy of the axial or profile project, keep its original object, and save and close VC3D cleanly. Use its closed schema-22 store or a complete **untrimmed** local TIFXYZ export. Do not remove database sidecars or process a live store. The clean store in this example should first give zero changes.

```sh
python -m zipfile -e results/region/PHerc0343P-offline.zip december-kit
base=december-kit/PHerc0343P/profile
python fine_return.py "$base" "$base/surfaces.vcobj" --cache fine-cache
python fine_return.py "$base" "$base/example-edit.tifxyz" --cache fine-cache --include-rim --output copies
```

Use `--cache kit/geometry` instead if using the supplied files. Substitute your own saved store or export as the second argument. For the axial project, change `profile` to `axial` in the base path. **First omit both `--output` and `--include-rim`**. If the stroke touched the edge, inspect the neighboring faces before permitting the extra check. Keep the cache and destination separate from the field and export, with no symbolic links. The destination’s parent must exist. Inputs are read-only. A dry run writes no grids. Only `--fetch` may populate a cache.

The command reads geometry, never CT. It checks store identity, scale, dimensions, the current materialized revision and checksums, or the original export identity and local frame. For an independent check of the extracted CT before viewing, use `python field_return.py "$base" --verify` as in the [field guide](LOCAL_DEMO.md).

## Evidence and limits

A December displacement is [inverted](SHIFT_RETURN.md) in the original axial or profile placement using the stored float32 parent coordinates. Only changed controls move. The historical result is rounded to float32, then mapped into the fine frame by the [official r2 fit](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/transforms/20250521134555-to-20260304131111-r2/fit/transform.json). This uses the scaled rigid transform **and** the normalized three-dimensional spline residual with kernel −r and 186 controls, following [Villa’s convention](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/foundation/volume-registration/pipeline/volreg/cores/deformable.py#L276-L284). The matrix alone omits the residual.

[The projection](fine_projection.py) must reproduce every original valid fine control after rounding. The 9 × 9 historical neighborhood before and after editing must lie in the convex hull of the registration controls. Checks include the four-voxel motion limit in the 8.64 µm frames, forward discrepancy at most 0.002 December voxel, the changed addresses in every frame, bounds, support, and face orientation on both diagonals. A rim edit requires the complete exterior ring around all 64 affected or adjacent cells.

| Saved stroke | Peak fine motion | Peak physical motion | Maximum historical → December residual | Fine XYZ SHA-256 prefix |
|---|---:|---:|---:|---|
| Axial | 0.780327 voxel | 1.728425 µm | 0.000096 voxel | `684f897babc5` |
| Profile | 0.780253 voxel | 1.728261 µm | 0.000175 voxel | `576b6a4a91f6` |

These strokes peaked at zero-based row 85, column 75. In each fine grid, 20,741 positions stayed unchanged, including 7,215 holes. The two fine results differed at only 13 controls, by at most 0.001092 fine voxel. Replaying the closed edited stores and their untrimmed exports gave byte-identical grids in all three frames. The original fine mesh comes from the same historical trace and transform. Reproducing it checks software and coordinates. It provides no independent evidence of an anatomically correct sheet, collision-free edits or ink.

## Sources and replay

- The [original ZIP](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.22.0/results/region/PHerc0343P-offline.zip) is 9,193,798 bytes. Its [archive record](results/region/offline.json) gives the full SHA-256. The demo checks the geometry entries it uses. Run `sha256sum results/region/PHerc0343P-offline.zip` to check the entire ZIP before extraction.
- The [historical mesh](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/segments/20250902170441--4_b2/mesh/20250902170441-on-20250521134555-8.64um.tifxyz/meta.json) is pinned in the [source manifest](results/local/source.json). The optional fetch obtains the 93,331-byte r2 fit and 250,618 bytes for [fine metadata](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/segments/20250902170441--4_b2/mesh/20250902170441-on-20260304131111-2.215um-t2.tifxyz/meta.json) and its three neighboring XYZ TIFFs. File sizes and SHA-256 must match the [pins](fine_projection.py). An unexpected existing file causes refusal. Use a fresh cache to retry.
- `python -m unittest -v test_third` runs offline checks with synthetic transforms and original field geometry. `--demo` tests the real r2 projection separately. Full expected hashes are in [fine_return.py](fine_return.py). Hash each interleaved XYZ array as little-endian float32 in row-major order, including holes. TIFF container bytes may differ between writers.

Vesuvius Challenge contributors supplied the geometry and registration. Keep the [dataset attribution](DATA.md), source links and change description with [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) derivatives. OpenAI Codex agents produced the automated strokes, transfers and checks. The [MIT license](LICENSE) covers the code.
