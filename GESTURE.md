# Can a saved VC3D brush edit go back into its parent grid?

**Six of ten pairs returned the edit only from the locator field. Four returned it from both fields.** All 20 desktop saves succeeded. The difference appeared when checking what the brush had moved along the edges.

[Get both PHerc0211 projects and the saved edits · 17.45 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.20.0/results/locator/PHerc0211-pair.zip) · [Replay with Python](PAIR_KIT.md) · [Choose a different control](LOCATOR.md)

![The target stays at row 51 and column 6. The nearest field lacks four controls in its outer ring, while the adjacent field has complete neighbors.](results/locator/brush.svg)

For example, on PHerc0211 segment `20261028201525`, the requested control is row 51, column 6. A 9 × 9 field centered at (51, 7) fits. A short push moved all 81 controls. Four controls **outside** that field were missing, so the return tool could not check the neighboring faces. Moving the center one column farther to (51, 8) kept the requested point inside, provided the missing context and allowed the edited grid to be returned.

| Recorded outcome | Nearest 9 × 9 | Locator 9 × 9 |
|---|---:|---:|
| Requested control moved | 10/10 | 10/10 |
| All 32 edge controls moved | 10/10 | 10/10 |
| Default return accepted | 0/10 | 0/10 |
| Requested point moved and checked return succeeded with `--include-rim` | 4/10 | 10/10 |

All six refusals with `--include-rim` were for incomplete outer neighbors. Each accepted result preserved all holes and every control outside its field. **Inspect the edge before opting in.** The flag checks the adjacent parent cells and can still refuse a return.

## Replay the recorded edits offline

From a full checkout with [requirements.txt](requirements.txt) installed, run the following commands. Choose a new path for the optional roster reconstruction.

```bash
python gesture_replay.py
python locator_pairs.py ../fresh-pairs.json
cmp ../fresh-pairs.json results/locator/pairs.json
```

[gesture_replay.py](gesture_replay.py) decodes all 20 observed local grids from the [receipt](results/locator/gesture.json). The field `edited_xyz_le_f32` is base64 of 9 × 9 × 3 little-endian float32 values in row, column, XYZ order. It checks original coordinates against the selected grids, reconstructs the target displacement, counts moved and missing controls, and runs both return checks. It compares each accepted full grid with an independent lift by the observed local deltas and verifies the XYZ and report hashes. Rejections must reproduce their recorded reason. Grid hashes cover interleaved little-endian XYZ bytes. Report hashes cover sorted, indented UTF-8 JSON with a final newline.

This replays geometry. It needs neither CT nor VC3D. The CT digest identifies the recorded field. The desktop actions, original CT checks, timings and database comparison are observations from the run.

Recreate the [worked comparison](results/locator/brush.svg) with `python gesture_figure.py ../brush.svg` from the repository root.

## How the pairs were tested

The [selection code](locator_pairs.py) and [ordered roster](results/locator/pairs.json) document a deliberate stress test on known grids. After the earlier request study, we fixed the draw rule locally and then fixed the roster before preparing the new fields. Both are shared with the results. We took two requests per scroll, using distinct grids where possible. Both placements had to fit the same size, differ in center and strictly contain the same parent address. The nearest field uses the closest complete eight-cell square. The [locator](LOCATOR.md) reserves an additional ring. Selection used geometry and existing support masks. No trial was replaced or repeated.

To prepare the example again, first build `field_store` as in [PROJECT_BUILD.md](PROJECT_BUILD.md). Use fresh output folders. Omit `--fetch` for a populated CT cache.

```bash
python field_project.py PHerc0211 ../near --segment 20261028201525 \
  --center 51 7 --radius 4 --cache ../ct-cache --fetch
python field_locator.py PHerc0211 20261028201525 51 6 \
  --accept 4 51 8 --out ../loc --cache ../ct-cache --fetch
"$tools/field_store" create ../near
"$tools/field_store" create ../loc
```

We used the [pinned Linux VC3D build](FIELD_DESKTOP.md) on disposable copies. Each pair had a fresh profile and a private 1600 × 1040 Xvfb display with software rendering and no network. Nearest went first in odd pairs. Each field was activated, checked against an untrimmed export and fitted with **Ctrl+0**. We enabled editing, fitted again, hovered at screen XY (350, 463) and requested one default push near the fitted center through the application bridge (`segmentation.push_pull.start`, direction `push`, `alpha=false`, nominal 85 ms wait, then stop).

We saved, switched projects, reopened each field and exported revision 2 with `validOnly=false`. After clean closure we checked the saved store against that export byte for byte in XYZ, then ran [field_return.py](field_return.py) on both with and without `--include-rim`. Both inputs gave identical decisions and returned the same geometry on acceptance. The [field guide](FIELD_KIT.md) covers the commands.

The same screen gesture produced different physical edits. Requested-point movement was smaller in every locator field, ranging from 0.063 to 0.530 voxels versus 0.221 to 0.706 for nearest. The recorded wait was 85–111 ms. The longer `interval_ms` includes bridge calls and does not measure active brush time. A new desktop stroke can differ. These selected disagreements cannot estimate a population success rate, tracing accuracy, sheet identity or ink legibility.

The [Vesuvius Challenge and contributors](DATA.md) supplied the scans and geometry. The transferred, cropped and test-edited coordinates are CC BY-NC 4.0 derivatives. OpenAI Codex agents conducted the automated tests. The code and guide use the [MIT license](LICENSE).
