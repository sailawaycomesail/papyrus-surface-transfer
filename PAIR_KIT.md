# One column changes which saved edit can return

Both 9 × 9 fields cover the same point on PHerc0211, parent row **51**, column **6**. Both saved edits moved all 81 controls, including all 32 on the rim. Returning a rim edit requires the surrounding parent controls so the tool can check the adjoining faces. The nearest field has four missing neighbors. Shifting its center one column to the right gives the locator field a complete ring.

This is pair 5 from the [ten-pair brush trial](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.20.0/GESTURE.md). The [download](https://github.com/sailawaycomesail/papyrus-surface-transfer/raw/v2.20.0/results/locator/PHerc0211-pair.zip) contains two clean, editable VC3D projects and the exact saved brush exports as separate files. You can check both outcomes with Python alone.

## Replay in a fresh directory

Extract `PHerc0211-pair.zip` into a new writable folder. Run these commands there before opening the projects. Python 3.14.4 was tested. Package installation can require internet access. The checks run offline. The first command uses the Linux checksum tool.

```bash
sha256sum --check --quiet SHA256SUMS
python -m pip install -r requirements.txt
python field_return.py nearest --verify
python field_return.py locator --verify
python field_return.py locator locator/brush.tifxyz returned --include-rim > locator-report.json
python -c "import json; d=json.load(open('returned/return.json')); print(d['changed'], d['xyz_sha256'])"
```

Expect **81** and `ed4cf6917c5f2eadd1cb7b7f38216609ec231adcee420bef752e3d8e258ce13e`. The new parent grid in `returned/` preserves all 3,380 holes and all controls outside the edited square. The XYZ digest covers interleaved little-endian float32 triples in row-major order. Compare the [recorded results](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.20.0/results/locator/gesture.json) for `05-locator` and `05-nearest`.

Run each of the following commands separately. **All three should stop with an error** and leave no output directory.

```bash
python field_return.py nearest nearest/brush.tifxyz near-default
python field_return.py locator locator/brush.tifxyz loc-default
python field_return.py nearest nearest/brush.tifxyz near-checked --include-rim
```

The first two refuse the moved rim. The third reports `Incomplete outer neighbors`. In the 86 × 300 parent grid, column 2 is missing at rows 46 through 49. The nearest field spans columns 3–11 and needs column 2 for this check. The locator field spans columns 4–12 and only needs column 3 on that side. All addresses are zero-based.

## Inspect the two projects

Open either `nearest/PHerc0211.vcproj` or `locator/PHerc0211.vcproj` in VC3D. Focus the main view, press `]` to select the surface and **Ctrl+0** to fit. Each project starts with its original controls. Its `brush.tifxyz` is the separate, untrimmed revision 2 export. Each CT crop has 208 voxels on each axis at 9.362 µm per voxel. Use the matching folder for each export because the local origins differ.

| Placement | Parent center | Local target | Target motion in voxels | Missing neighbors |
|---|---|---|---:|---:|
| Nearest | (51, 7) | (4, 3) | 0.529483 | 4 |
| Locator | (51, 8) | (4, 2) | 0.242617 | 0 |

To check either untouched store, run `python field_return.py nearest nearest/surfaces.vcobj near-original` or `python field_return.py locator locator/surfaces.vcobj loc-original`. Both should report zero changes and parent hash `a1ae1c6b6271a3a96b4e3a9e44f6b563c80f3d5d6e0aa4bc23c07c632ccc663d`. Always choose fresh output folders. Edit a copy, inspect the boundary and close VC3D cleanly before reading saved changes. A working store can record author and machine details. Review it before sharing.

## Interpretation and credit

This is a deliberate stress test on known grids, selected for differing placements. The automated desktop run used one short push near each fitted center in VC3D `54e1f07-2026-12-25`. The same screen action produced different displacements. Repeating the gesture can give a different result. The checks establish whether the recorded geometry can be returned under the stated rules. They do not establish trace quality, ink, or a general success rate.

The Vesuvius Challenge and contributors supplied segment `20261028201525` and volume `20261223201402`. The registered coordinates, crop translations, CT subsets and test edits are CC BY-NC 4.0 derivatives. See [data credits](DATA.md) and the [registered grid manifest](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.20.0/results/selected/PHerc0211.json). Original software and text use the [MIT license](LICENSE). OpenAI Codex agents prepared and checked the files. No independent human evaluation is claimed.
