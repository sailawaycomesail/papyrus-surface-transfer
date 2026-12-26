# Recover a deep CT render after a surface edit

An edit can stay inside a CT crop while some samples taken along its normals fall outside. Try it on two saved VC3D edits of PHerc0343P. This [standalone ZIP](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.29.0/results/support/PHerc0343P-rescue.zip) contains one editable project, the two exports and only the extra CT strips needed for this example. The Python demo runs offline without VC3D, a GPU or a scan cache.

## Run the example

Extract the archive, keep `project/` untouched and run from the folder containing `support_demo.py`. On Linux, `sha256sum -c SHA256SUMS` checks the extracted files against the enclosed manifest. Obtain the ZIP and its expected digest from a trusted release. The reference environment uses Linux x86-64 and CPython 3.14.4. If you need the pinned packages, install them once with [the project instructions](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.29.0/USAGE.md#install) or these commands.

```sh
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python -r requirements.txt
. .venv/bin/activate
```

Run either example or both. Each output directory must be new. Omit `--output` to check the inputs and coverage without saving anything.

```sh
python support_demo.py --output directed-result
python support_demo.py --example saved --output center-result
```

Open **outside-original-4.png** in each result. White marks edited sample centers beyond the original CT voxel centers. Look at **after-4.png** at the same positions to inspect actual scan values recovered with the wider crop. **before-4.png** shows the original surface at the same signed depth. Comparing these two images also shows the effect of moving the surface. For a complete stack use `before.tif`, `after.tif` and `outside-original.tif`. Each contains five 312 × 312 planes ordered −51.84, −25.92, 0, +25.92 and +51.84 µm. Plane indices start at zero.

| Saved VC3D edit | Local control, row and column | Samples outside original | Samples outside enlarged |
| --- | --- | ---: | ---: |
| Directed push, 68 steps | 1, 3 | 535 | 0 |
| Center push, 48 steps | 2, 2 | 16 | 0 |

All out-of-bounds samples are on plane 4. In `report.json`, see `plan.original.edited.outside_by_depth` and `plan.result.edited.outside_by_depth`. The extra safety check counts positions within 0.001 voxel of an edge too. For the directed edit that makes 536 positions to guard. The mask marks only the 535 strictly outside. The portable renderer uses trilinear interpolation on the supplied uint8 CT. The mask describes geometry, independent of interpolation and of any zero values in this masked acquisition.

## Try your own edit

1. Duplicate **the whole project folder** as a working copy, for instance `../my-copy`. Open its `PHerc0343P.vcproj` in [the tested VC3D build](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.29.0/FIELD_DESKTOP.md). Select the surface and press **Ctrl+0** to fit it. Keep the original kit closed. VC3D may add local account and machine details to working stores.
2. Move a control slightly. Keep every displacement within four fine voxels (8.86 µm). Save and close VC3D normally. Leave store sidecars alone. Use the closed store or a complete untrimmed TIFXYZ export of that same 5 × 5 surface.
3. Run the check below. If a rim control moved, inspect the surrounding parent first, then add `--include-rim` to check its neighboring cells. Both bundled examples move all 25 controls and automatically request that extra check.

```sh
python support_demo.py --edit ../my-copy/surfaces.vcobj --output my-result
```

The script checks the original project and both stored exports against their published hashes. It also checks your edit in the parent grid and the two December placements. Unsupported edits or requests beyond the enclosed CT stop before rendering. Your project and the original grid stay intact. This command writes images and a receipt only. To use stock VC3D sampling instead of the portable renderer, supply `--appimage` with the exact pinned Linux AppImage and meet the [sandbox requirements](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.29.0/FIELD_DESKTOP.md). Native rounding may differ.

## What was recovered

The field is centered on zero-based control (108, 69) of segment `20250902170447`. The project uses [masked volume 20260304131111](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/volumes/20260304131111-2.215um-0.4m-111keV-masked.zarr/0/.zarray) at 2.215 µm. The original 384 × 96 × 384 ZYX crop occupies global Y [4114, 4210). The two strips add 18 lower and 14 upper rows from the same 16 native blocks. This gives Y [4096, 4224) and adds 4,718,592 bytes of real CT. A render-only change of origin keeps the absolute XYZ positions fixed. See [the geometry and source pins](results/support/example.json). The demo verifies the supplied bytes. Its `source_cache_checked` is false because no external cache is consulted.

These are actual saved desktop pushes on a deliberately challenging field. The separate [selection trial](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.29.0/SUPPORT_TRIAL.md) used a synthetic translation. Neither test establishes edit quality, sheet identity, ink, or how frequently an ordinary edit will exceed a crop.

In a full release checkout, `python support_kit.py --verify` checks the archive and replays both cases. Add `--cache fine-cache` to compare against already downloaded native blocks. Neither command downloads data. To rebuild from a fresh extraction, run `python support_kit.py --repack ../extracted --output ../new.zip`. Repacking uses the release code and only pinned input files. Compression can differ across zlib versions.

CT, surfaces and registrations from the [Vesuvius Challenge and contributors](https://scrollprize.org/data) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Retain [data credits](DATA.md), sources and change descriptions. OpenAI Codex agents selected and cropped the field, automated the edits, prepared the code and documentation and ran the checks. Original software and text use the [MIT license](LICENSE).
