# One stroke, three coordinate frames

Extract the **PHerc0343P fine kit** into a new directory. Keep one untouched copy and use a second copy for edits. The kit includes the three saved test strokes, the CT needed to view and edit the small fields, and the scripts for returning a stroke. No checkout or full scan is required.

## See the change in a browser

Open `tools/results/fine_field/edit.html` locally. Choose **December · profile** and tap **Largest change**. The yellow ring marks the selected pixel on the surface and its XY position below. The green line follows the sampling surface through a native CT section. Switch to **Fine scan** and change the color limit to see the smaller stroke. The CT stays fixed.

## Try the saved strokes

Run the following from the extracted directory before opening VC3D. Use Python 3.14, tested on Linux x86-64. Creating the environment and installing packages may use the network. The remaining commands work offline.

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
sha256sum -c --quiet SHA256SUMS
python tools/fine_crop.py --verify PHerc0343P
python tools/fine_back.py PHerc0343P PHerc0343P/example-edit.tifxyz \
    --cache geometry --placement profile --include-rim --output from-fine
python tools/fine_return.py --demo --cache geometry --output from-december
```

The first return starts with the fine stroke. The second replays both December strokes. Under each result, `fine`, `historical` and `december` contain full-size TIFXYZ grids in their own scan coordinates and JSON records. Use a **new output name** each time. Omit `--output` to check without writing. The two December placements are alternatives. You can also try `--placement axial`.

## Edit a copy

1. Open `PHerc0343P/PHerc0343P.vcproj` in VC3D on a writable copy. Select its surface, enable editing, make one small movement, save and close the project cleanly. For the December fields, extract `tools/results/region/PHerc0343P-offline.zip` separately.
2. From the untouched kit, set `edit` to the edited copy’s closed `surfaces.vcobj` or its full, untrimmed local TIFXYZ export. Keep the original object, name, dimensions and spacing.
3. Inspect the boundary and the change in the rendered surface. Run the check first. Add `--include-rim` only if you intend to move outer controls. That option also checks the surrounding cells. The examples above use this option because their brush falloff reached the boundary.

```sh
edit="../edited-copy/PHerc0343P/surfaces.vcobj"
python tools/fine_view.py . --edit "$edit" --output ../check.html
python tools/fine_back.py PHerc0343P "$edit" --cache geometry --placement profile
python tools/fine_back.py PHerc0343P "$edit" --cache geometry --placement profile \
    --output my-result
```

The returned grids belong to the **full volumes**. Keep them separate from the cropped project. Opening a full scan requires separate CT access. The files named `local.tifxyz` in the kit are reference arrays for the tools. Use the VC3D project for editing. Never remove store sidecars to bypass a refusal.

These are software tests on one familiar fragment. Surface placement, sheet identity and ink remain unverified. [Full guide and limitations](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.24.0/FINE_FIELD.md) · [Vesuvius Challenge and contributor credits](FINE_DATA.md) · [Data terms](DATA.md) · [Code license](LICENSE). OpenAI Codex agents performed the test edits, processing and checks.
