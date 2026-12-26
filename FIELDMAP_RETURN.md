# Return one fine edit to three PHerc0343P grids

Run this offline example from an [installed checkout](USAGE.md#install). It uses the real 48-push VC3D export at row 93, column 83 on segment `20250511003658`. All 25 controls moved, including the outer ring. The largest displacement on the stored full fine grid was 2.461 fine voxels.

```sh
python fieldmap_examples.py --extract samples
field=samples/20250511003658
pin=79523ba823e1212c0fb78a7f4a3dffa6bc69e9e85acf454a485469e02a8b74b5
python fieldmap_return.py "$field" "$field/push-48.tifxyz" \
    --expected "$pin" --placement profile --include-rim --output returned
```

Use a new output path. Omit `--output` for a read-only check. Each output folder has one full-size TIFXYZ and a `return.json` with the grid identity, coordinate hashes and cycle checks. Import the TIFXYZ into the matching **full scan** at level zero. The local field has a different origin and volume ID.

| Folder | Volume ID | Voxel pitch | Geometry |
|---|---|---:|---|
| `fine` | `20260304131111` | 2.215 µm | Original t2 controls with the fine edit |
| `historical` | `20250521134555` | 8.64 µm | Historical controls with the inverse displacement |
| `december` | `20261223151716` | 8.64 µm | Clipped December grid at the selected placement |

Use `--placement axial` to compare a constant Z shift with the profile placement. This changes the December placement. Fine and historical coordinates agree between the two runs, with distinct object IDs for each alternative.

## Your own saved edit

Keep the clean field directory and the trusted `field_sha256` from the [field build](FIELDMAP.md) before editing. Edit a working copy. Save and close VC3D, then pass the clean directory and the edited `surfaces.vcobj` or a full, untrimmed 5 × 5 TIFXYZ export. Use the original object, coordinate frame and scale. Keep database sidecars intact if the store has not closed cleanly. The return tool reads geometry only. It does not check the CT or open the project for writing.

Start without `--include-rim`. If the brush reached the outer controls, inspect the boundary before opting in. That option allows rim movement and keeps the surrounding checks. Correct or reduce a rejected stroke in a fresh copy. Never substitute a new manifest digest simply to bypass an identity check.

## What the checks mean

The checker uses zero-based parent row and column and XYZ positions in each scan's native voxels. It requires a complete 9 × 9 neighborhood around the 5 × 5 field, verifies face orientation and checks both registration hulls in historical coordinates before and after transfer. It checks historical 128³ object availability against the released size inventory. This cannot certify nonblank tissue. An eligible starting position can cross a hull after a small edit.

The historical inverse solves for the **change** under the complete r2 map, keeping unedited controls fixed. The stored historical positions then drive the December transfer. Motion must not exceed four voxels in each checked frame. The moved set and holes must survive float32 storage. The fine cycle through historical and the longer cycle through December must each return within 0.003 fine voxel. These are numerical consistency checks. They do not establish physical registration accuracy, correct sheet choice or ink.

```sh
python fieldmap_geometry.py --verify
python -m unittest test_fieldmap_return
```

The [source ledger](results/fieldmap/return_sources.json) pins the original t2 files and decoded XYZ for each of the eight parents, including holes. The offline rebuild uses the released historical meshes, the pinned r2 transform and the two clipped December placements. All 111,650 valid fine controls reproduced exactly. To compare separately downloaded official t2 files, put each segment's `meta.json`, `x.tif`, `y.tif` and `z.tif` in `originals/SEGMENT/` and use `python fieldmap_geometry.py --verify --originals originals`. No region archive is required.

## Desktop check

The [native receipt](results/fieldmap/return_native.json) covers the example above with both placements. Stock Linux VC3D at [54e1f07](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99) imported two objects into each of three new projects. Each project was closed, reopened in the same application and closed again. All six objects were bound and writable on both opens. The two untrimmed exports per object and the active geometry in each closed store retained every XYZ byte. Six controls using descriptive names in place of valid UUIDs were refused.

The volume descriptors carried the original scan IDs, pitches and dimensions. The fine project had 12 cached CT chunks near the field. The two coarse projects had only volume headers, with no CT chunks. This tested object and volume binding only. No scan display or physical placement was graded.

[Data credits](DATA.md) apply. Geometry and CT by [Vesuvius Challenge contributors](https://scrollprize.org/data), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Test strokes, transfer code and automated verification by OpenAI Codex agents. Code under the [MIT license](LICENSE).
