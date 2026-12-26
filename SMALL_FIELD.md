# A 5 × 5 field on PHerc1447

Open a real piece of the December CT in [VC3D](https://github.com/ScrollPrize/villa/releases) without streaming the scan. The project starts with the **unmodified** local surface. The two saved edits are separate tests.

Segment `20250502180708` has no complete 24-cell square in the support screen. A six-cell square fits around parent row 10, column 64. Its inner four cells on each axis give 25 controls, with one complete ring of neighboring cells available for checking the boundary. This is a starting point for inspection. The selected address and example motions have no human assessment of tracing accuracy.

## Open the field

1. Extract `PHerc1447-small.zip` into a fresh writable directory. Keep the folder together and retain the original ZIP. Before opening it, Linux users can run `sha256sum --check SHA256SUMS` inside the folder.
2. Choose **File → Open Project** and select `PHerc1447.vcproj`. In the main view press `]` to select the surface and **Ctrl+0** to fit. Alternatively select the single surface in **Volume Package**. The tested application was the stock Linux release `54e1f07-2026-12-25`. No application binary is included.
3. Compare the surface and cross-sections. The 144 × 112 × 144 voxel crop (Z, Y, X) uses 8.640 µm voxels from volume `20261223155235`. Local XYZ starts at full-scan XYZ (4602, 2770, 22225). The return tool handles this offset. Keep the name, scale, control order and dimensions intact.

**A short brush stroke moved all 25 controls**, including all 16 along the edge. Only nine interior controls remain if you hold the rim fixed. Work on a copy. Save and close VC3D cleanly before reading your store. It can record author and machine details, so review it before sharing.

## Check two test edits

Run these commands from the extracted directory with fresh output names. Python 3.14.4 was tested. Installing the dependencies may need network access. The checks themselves run offline.

```bash
python -m pip install -r requirements.txt
python field_return.py . --verify
python field_return.py . example-edit.tifxyz example-result
python field_return.py . brush.tifxyz brush-result --include-rim
```

The first check verifies the CT and reference grids. The half-voxel Z test changes one control at (10, 64). The brush export comes from an automated push in the desktop application. Its 25 edits cover rows 8–12 and columns 62–66, using zero-based parent indices. Compare each output's `return.json` with its new 133 × 177 parent grid. Both tests preserve the 12,504 holes. Neither edit is a recommended correction.

For your own saved work, start with `python field_return.py . surfaces.vcobj my-result`. A moved edge triggers a refusal. If you intended that change, inspect the rim and use `--include-rim` to check the neighboring cells too. Keep any database sidecars in place. The result contains a new XYZ grid only. Retain the original project and annotations separately. Recheck the sheet and any labels or detector outputs near changed controls.

## Source and credit

The [Vesuvius Challenge](https://scrollprize.org/data) and contributors supplied the scan and surface. These [CC BY-NC 4.0](DATA.md) derivatives include affine coordinate transfer, cropping, translation to local coordinates and two deliberate test edits. See the [registered grid manifest](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.19.0/results/selected/PHerc1447.json) and [full review instructions](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.19.0/PROJECT_BUILD.md#compare-a-returned-edit-in-the-full-scan). OpenAI Codex agents performed the work and automated checks. Original code and explanatory text are [MIT licensed](LICENSE).
