# Open an editable field on any of 94 surfaces

Choose one registered surface and build a small, local VC3D project from a fixed address. Python assembles the CT crop and restores a previously checked project and object store. You can open the result offline with [VC3D](https://github.com/ScrollPrize/villa/releases). No local C++ build, GPU or account is required to assemble it.

**For a first look without any setup**, extract the [small PHerc1447 field](results/locator/PHerc1447-small.zip) and follow [its guide](SMALL_FIELD.md). That ZIP already contains the scan crop. The [starter archive](results/locator/starters.zip) instead holds templates for all 94 surfaces. Keep it intact in the checkout.

## Build one field

Run these commands from the repository root. Keep the matching Python files, registered archives, support masks and templates together. The first two commands need only Python's standard library.

```bash
python field_starter.py --verify
python field_starter.py --list PHerc1447
```

Omit the sample after `--list` to see all five scrolls. The row and column are zero-based parent grid indices. The last number counts the decoded crop bytes, excluding local padding. Actual downloads depend on the intersecting compressed chunks, metadata and what is already cached.

Use a clean environment with the [pinned packages](requirements.txt). We tested Python 3.14.4 on x86-64 Linux. Installing dependencies may need network access. In this example `--fetch` permits anonymous downloads of the missing public CT ranges.

```bash
python -m pip install -r requirements.txt
python field_starter.py PHerc1447 20250502180708 my-field --cache ct-cache --fetch
python field_return.py my-field --verify
```

Open `my-field/PHerc1447.vcproj` using **File → Open Project**. Focus the main view, press `]` to select the local surface and **Ctrl+0** to fit. The [small field guide](SMALL_FIELD.md) describes this same address. Its two demonstration edits are separate files in the ready-made ZIP.

To recreate the field from populated cache files, omit `--fetch` and specify a **new** destination. Keep the cache outside that directory. The parent folder must exist. If a range is missing, the offline command stops. A failed build may leave useful bytes in the cache. A changed CT checksum warrants checking the source version and trying a clean cache.

```bash
python field_starter.py PHerc1447 20250502180708 another-field --cache ct-cache
```

## Return an edit

Save in VC3D and close it cleanly. Keep all database sidecars and the rest of the field directory together. Author and machine details can enter a working store. Inspect metadata before sharing.

```bash
python field_return.py my-field my-field/surfaces.vcobj my-return
```

Review `my-return/return.json` and the new full-sized TIFXYZ grid. The command returns geometry only. Keep the working store for annotations and history. If the brush moved an outer control, inspect the extent of the change. Use `--include-rim` only when those movements are intentional. It checks neighboring controls and face orientation. It cannot identify the correct sheet or exclude every self-intersection.

## Addresses and checks

Each segment has one **fixed** field. We chose a complete ten-cell square nearest the integer midpoint of the parent grid, breaking ties by row then column. Keeping one cell outside each edge gives a 9 × 9 control field. PHerc1447 segment `20250502180708` instead uses a complete six-cell square and a 5 × 5 field. For a different address, use the [field locator](field_locator.py). Do not attach a starter store to a different crop or grid.

- Each template contains the native project, one local surface store and `field.json`. The archive contains no CT chunks or full parent coordinate files. The checker verifies the archive digest and member checksums. Generated IDs can differ if you rebuild the native stores from scratch.
- The builder rechecks the surrounding square, exact center, parent files, scan and pitch. It compares the reconstructed crop and field description to the pinned version, reads the store and checks an unchanged return against the full parent before moving the staged directory into place. A different TIFF writer or dependency version can change the file hashes.
- We rebuilt all 94 fields from cached public CT and checked them with the [native libraries](PROJECT_BUILD.md) at Villa revision `54e1f07`. The tests read 7,558 local controls and 623,529,984 decoded crop bytes, counting repeated coverage. A half-voxel Z test changed just the center on each disposable copy. Restoring recovered all parent coordinates including holes. A separate uniform half-voxel Z change to every local control passed the outer-ring checks in all 94 fields.
- The [desktop brush checks](results/locator/small.json) cover four compact PHerc1447 fields. The 94-field test used the native libraries. It does not establish a successful interactive edit on every surface, registration accuracy or readable text.

Run `python -m unittest test_field_starter` for offline tests of the archive, all 94 stored surfaces, the small field and rejection paths. These tests use the bundled PHerc1447 crop and need no external CT cache.

Vesuvius Challenge and contributors supplied the scans and geometry under [CC BY-NC 4.0](DATA.md). Changes include registration, local translation, cropping and native project packaging. OpenAI Codex agents performed the work and automated checks. The original code and documentation are [MIT licensed](LICENSE).
