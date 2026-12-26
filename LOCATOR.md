# Keep a chosen control inside an editable field

[Save the offline locator · 8.26 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.20.0/results/locator/locate.html) · [Get the field tools · 2.69 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.20.0/results/locator/field-tools.zip) · [Open the small PHerc1447 project · 2.28 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.20.0/results/locator/PHerc1447-small.zip) · [Read the comparison](LOCATOR_TEST.md)

A brush can move points on the edge of a small project. Returning the edit to the full surface also changes the cells just outside that edge. If a neighboring control is missing or a cell turns over, the return tool can refuse the edit. This locator checks the surrounding cells **before** you choose a field. The requested point always keeps its original parent address.

![PHerc0009B at row 25, column 18. The center shifts one column. Cyan marks the same cut through the sampled surface and the XY slice.](results/locator/preview.png)

## Try it in a browser

1. Save [locate.html](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.20.0/results/locator/locate.html) locally. If you see source text, use **Save link as**. Open the saved file in a browser with JavaScript enabled. There is no server or external request.
2. Choose a scroll and a surface. Tap the overview to move around the original grid. Tap the enlarged grid or use the arrow keys to move by one control. You can also enter a zero-based **row, column** and press **Locate**. For UV coordinates, enter V first and U second.
3. Look for the yellow target, blue field center and white boundary. The dotted outline marks the extra controls in the full grid. Only controls inside the white outline are included in the small project. The point must be strictly inside it. The result shows how many of the requested 81 control addresses survive a shift or a smaller crop.
4. **Starter** loads one checked field for that surface. **Shifted example** loads a measured off-center case on one surface per scroll. On other selections, read the preview label. A **Reference only** view remains at its named center. No CT is inferred at a new address. The map can still plan there. Click the surface image to select its nearest control.
5. Use **Copy commands** or **Save text**. Review the command and the proposed field before running it. Inputs in these examples are public. VC3D can add local author and host details to saved projects.

The viewer contains 94 starter crops and five shifted examples. The cyan line is the intersection of the triangulated surface with the XY plane. It can split into multiple pieces. The white cross marks the **field center**, projected onto its nearest Z slice, which may differ by up to half a voxel. Turn off **Show intersection** to see unmarked pixels. Each image uses its own contrast range. The trace is calculated from the registered surface. It is not an independent confirmation of the right sheet.

## Choose the least setup for the job

| What you need | What to open |
|---|---|
| Try a real edit immediately | Extract the [5 × 5 project](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.20.0/results/locator/PHerc1447-small.zip) and follow [the small-field guide](SMALL_FIELD.md). CT and example edits are included. |
| Choose a starter on any of 94 surfaces | Extract [field-tools.zip](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.20.0/results/locator/field-tools.zip), follow [Quick start](QUICK_FIELD.md) and use [field_starter.py](STARTERS.md). No Villa build is needed. |
| Work at your own point | Use the same tools, then the [pinned Linux VC3D AppImage](FIELD_DESKTOP.md) or a [native build](PROJECT_BUILD.md). |
| Work on the entire surface or compare an edit with its source | Use the [full projects](PROJECTS.md) and [return workflow](PROJECT_BUILD.md#compare-a-returned-edit-in-the-full-scan). These stream CT in VC3D. |

## Work through a shifted example

Use Python 3.14 with the [pinned dependencies](requirements.txt) in an isolated environment. Start inside the extracted field tools or at the repository root. The grid installer downloads only the selected, size- and hash-checked archive. It reuses an identical copy already in the checkout.

```bash
python -m pip install -r requirements.txt
python get_grids.py PHerc0009B
python field_locator.py PHerc0009B 20250510172639 25 18
```

The exact center lacks a complete exterior. Moving the center one column to **(25, 19)** keeps the target at local **(4, 3)** and retains **72 of 81** requested controls. The returned choice `[4, 25, 19]` means radius, center row, center column. Add `--exact` to require a 9 × 9 field at the input point, with the same exterior requirement. That command refuses this example.

```bash
python field_locator.py PHerc0009B 20250510172639 25 18 \
  --accept 4 25 19 --out source-field --cache ct-cache --fetch
image="$HOME/Downloads/VC3D-54e1f07-2026-12-25-linux-x86_64.AppImage"
python field_desktop.py source-field my-project --appimage "$image"
```

Only the preparation command with `--fetch` allows missing public CT ranges to be downloaded. Without that flag it needs a populated cache. A changed proposal, an absent confirmation or an existing output path prevents preparation. The desktop importer has [specific Linux prerequisites and a required image hash](FIELD_DESKTOP.md). If using the compiled tools, run `"$tools/field_store" create source-field` instead of the importer, then work inside `source-field`.

Open `my-project/PHerc0009B.vcproj` in VC3D. Focus the main view, press `]`, then **Ctrl+0**. Check the tissue and adjacent slices. Keep an untouched copy. After saving and closing, use the helper in this release.

```bash
python field_return.py my-project my-project/surfaces.vcobj returned
```

Use a new destination each time. A changed rim needs inspection and explicit `--include-rim`. Read [the return checks](FIELD_KIT.md) before enabling it. The helper can still reject real motion, excessive shifts, missing controls or folded cells. It writes a separate complete XYZ grid. It does not transfer labels or other project objects.

## When to use the original nearest patch

If you can leave the rim fixed, the earlier [nearest-patch inspector](INSPECTION.md) covers some places this more conservative locator refuses. For a 9 × 9 control field, request eight cells. Inspect the returned start and end coordinates. Check that the original point lies **strictly** inside, since the nearest patch can miss it.

```bash
python inspect_surface.py PHerc0009B 20250510172639 --cells 8 --at 25 18
```

The earlier inspector also supports larger windows. Never treat a nearby result as the original point. Neither method establishes that the surface follows the intended sheet. [The comparison](LOCATOR_TEST.md) preserves the losses and distinguishes these two types of edits.

The Vesuvius Challenge and contributors supplied the scans and grids. The registered controls, masks and resampled views are [CC BY-NC 4.0 derivatives](DATA.md). Original code and documentation are [MIT licensed](LICENSE). OpenAI Codex agents conducted the work and automated checks. Independent human review is still needed.
