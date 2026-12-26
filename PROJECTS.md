# Open a traced surface in VC3D

**Start with [PHerc0211 offline · 5.47 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.19.0/results/projects/PHerc0211-field.zip).** Extract it into a writable folder. In [VC3D](https://github.com/ScrollPrize/villa/releases), choose **File → Open Project** and select `PHerc0211.vcproj`. Click the main view, press `]` to select the surface and **Ctrl+0** to fit it. The first pane can start blank until you select a surface. The CT and grid are already together.

![An actual VC3D window showing the local PHerc0211 surface at left and its location in XY and YZ sections at right](results/projects/local.png)

## Choose a project

Each **field** includes a small level-zero CT volume, a 9 × 9 surface and the exact parent grid. Use these to work offline or [return a local edit](FIELD_KIT.md). A **full project** has all the transferred grids for the scroll and streams its CT on demand. It requires internet access to the public S3 archive. No separate per-surface import is needed. Sizes are compressed decimal MB, excluding later network traffic.

| Scroll | Field with local CT | Full project | Full surfaces | CT pitch | Field center, parent row and column |
|---|---:|---:|---:|---:|---:|
| PHerc0211 | [5.47 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.19.0/results/projects/PHerc0211-field.zip) | [0.26 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.19.0/results/projects/PHerc0211-full.zip) | 1 | 9.362 µm | 42, 149 |
| PHerc0009B | [4.56 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.19.0/results/projects/PHerc0009B-field.zip) | [12.05 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.19.0/results/projects/PHerc0009B-full.zip) | 18 | 8.640 µm | 128, 102 |
| PHerc0139 | [6.27 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.19.0/results/projects/PHerc0139-field.zip) | [43.26 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.19.0/results/projects/PHerc0139-full.zip) | 38 | 9.362 µm | 176, 165 |
| PHerc0814 | [8.15 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.19.0/results/projects/PHerc0814-field.zip) | [17.07 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.19.0/results/projects/PHerc0814-full.zip) | 19 | 9.362 µm | 117, 463 |
| PHerc1447 | [9.32 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.19.0/results/projects/PHerc1447-field.zip) | [4.90 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.19.0/results/projects/PHerc1447-full.zip) | 18 | 8.640 µm | 84, 72 |

[Field instructions](FIELD_KIT.md) · [Full project instructions](FULL_KIT.md) · [Navigation points and source checks](REMOTE_PROJECT.md) · [Build another field](PROJECT_BUILD.md) · [Download hashes and output checks](results/projects/checks.json)

## Why a surface could be missing on first open

VC3D can give the same level-zero volume two identifiers. With the catalog cached it knows the timestamp. Without it, the identifier can come from the URL. When a grid used the timestamp, a fresh installation could show the CT yet fail to activate the grid. In the desktop control, reopening after the catalog populated also worked.

Each full project now records that both names refer to exactly the same scan at the same level, origin, shape and pitch. The mapping is the identity. **No point moves.** The link is specific to that one URL and must never be reused between different reconstructions or levels.

| Only the catalog identifier | Both names linked |
|---|---|
| ![Original control. CT visible on the right, surface activation failed at left.](results/projects/unlinked.png) | ![The same project with a verified identity link. The surface opens at left and its intersection is marked at right.](results/projects/linked.png) |

Both are real first opens of PHerc0211 in the official Linux application with independent empty caches. The project file, surface UUID and surface geometry were identical. An activation request for the control returned error −32005. With the link, the same request opened the surface. All 532,035 pixels gray in both inspected right-hand regions agreed. This is a display check on one scroll. [Inspect the conditions and response](results/projects/comparison.json).

| Native library condition across five scrolls | Original grids available | Grids with identity link |
|---|---:|---:|
| Catalog already loaded | 94 / 94 | 94 / 94 |
| No catalog supplied at open | 0 / 94 | 94 / 94 |

The library test read 7,496,586 valid controls and preserved 4,027,220 holes through both names. It rejected unrelated targets. We compared one nonblank 64³ block per scan against an independent decoder in both modes. Two earlier PHerc1447 candidates were fill and remain in [the input record](results/projects/remote.json). This checks access and correspondence, not every voxel or the quality of each trace. We also launched each linked full project in a separate fresh desktop profile. The [application listings](results/projects/desktop.json) matched all **94** original UUID and name pairs and marked every surface bound and writable. We confirmed one activation per scroll. Only PHerc0211 had a paired desktop test with and without the link. A counter read interrupted optional screenshot collection on the other four runs after the activation checks. All applications closed normally.

## Take a small edit back to the full grid

The field project works in crop coordinates. Its helper adds the CT origin to the edited points and writes them at their original grid addresses in a new TIFXYZ surface. **Close VC3D before running it.** The helper reads a saved store or a native untrimmed export. It never replaces the project, CT or parent. From an extracted field folder, try the supplied half-voxel test first.

```bash
python -m pip install -r requirements.txt
python field_return.py . --verify
python field_return.py . example-edit.tifxyz one-point
python field_return.py . brush.tifxyz brush-trial --include-rim
```

Use `python field_return.py . surfaces.vcobj my-result` for your own saved edit. VC3D's brush can move the outer ring. The default stops there. [Read the boundary checks](FIELD_KIT.md) before choosing `--include-rim`. Avoid flipping, cropping, changing scale or resizing the grid.

We opened each of the five fields with the official **VC3D Linux 54e1f07** build, activated the surface and exported it. All 405 starting XYZ controls and all five scales matched exactly. The native reader reproduced all 33,742,848 CT bytes. We then tested two kinds of changes.

- **One control.** A deliberate half-voxel Z move changed only the intended coordinate on each parent grid. A second save brought it to one voxel. Restoring the original recovered all coordinates exactly. The five parent grids contain 464,823 positions, including 193,201 holes.
- **Actual brush tool.** Automated desktop actions applied a small push, saved it, reopened the project and exported the result. The five strokes moved 389 of 405 local controls, including 144 outer controls. The closed-store reader and the exported TIFFs produced identical parent grids. The largest absolute rounding error in a single XYZ component was 0.000969 voxel. No outside control changed.

The default refusal and the optional ring check are deliberate. These are functional edits. They do not establish a better trace, improved registration, legibility or new ink. Independent human evaluation and use by other researchers remain unverified.

## See both versions on the same scan

[Download the PHerc0211 comparison · 0.36 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.19.0/results/projects/PHerc0211-review.zip) · [Find the changed controls](REVIEW_KIT.md) · [Build your own comparison](PROJECT_BUILD.md#compare-a-returned-edit-in-the-full-scan)

The extra project streams the original CT. Select the surface with the `-field-` suffix to see the result of the test stroke, or select the original to compare. The effect is subtle. Check `return.json` for the exact position and magnitude of each change.

We [rebuilt all five collections](results/projects/returns.json), each with its original surfaces and one edited copy. The native reader verified all 94 originals and the five extra grids using both scan identifiers. The original and edited PHerc0211 grids also passed a [fresh desktop export](results/projects/review.json). All 25,800 positions per grid matched their respective inputs bit for bit, including the 3,380 holes. The two exports differed at exactly the 81 controls the brush changed.

## Evidence and credit

[Stored results](results/projects/validation.json) · [Offline verification](project_check.py) · [Native save and restore](EDIT_BUILD.md) · [Exact replay and limits](PROJECT_BUILD.md)

Vesuvius Challenge and contributors provided the underlying scans and surfaces under [CC BY-NC 4.0](DATA.md). This work repackages the registered surfaces, crops the CT, translates the example controls and supplies deliberate test edits. The screenshots show [VC3D at the tested revision](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99) with these data. No application binary is bundled. The original code and explanations are [MIT](LICENSE). OpenAI Codex agents performed the research, implementation and automated checks. No endorsement is implied.
