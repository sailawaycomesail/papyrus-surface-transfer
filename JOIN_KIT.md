# Combine two saved VC3D brush edits on PHerc0211

Extract `PHerc0211-join.zip` to a fresh writable folder. Each visit includes a clean project with local CT and a separate `brush.tifxyz` exported from saved revision 2. Both edits started from the same 86 × 300 surface. The two fields are far enough apart that **no changed cell is shared**. This example checks composition of separate edits.

## Replay offline

Run inside the extracted folder. Only package installation may need the internet. The replay needs neither VC3D nor a compiler. Python 3.14 was tested. On Linux, run `sha256sum --check --quiet SHA256SUMS` before opening the projects.

```bash
python -m pip install -r requirements.txt
python field_join.py \
  --field 09-locator 09-locator/brush.tifxyz \
  --field 10-locator 10-locator/brush.tifxyz \
  --include-rim --output combined > decision.json
python -c "import json; d=json.load(open('combined/join.json')); print(d['status'], d['changed'], d['affected_cells'], d['xyz_sha256'])"
```

Expect `ok 136 172` and `52d767f814af7daa56c4251439e77f963ca1d8d03c6784c8eb88bb892d2b48a2`. The new full-sized TIFXYZ in `combined/` preserves all 3,380 holes. The hash covers row-major little-endian float32 XYZ triples, including holes. For a dry run, omit `--output combined`. For another written run, choose a new output path.

Both strokes moved controls on the rim. Omitting `--include-rim` produces an expected refusal. The flag checks the adjoining parent cells for missing neighbors, collapse and reversal. Inspect the edges before opting in on your own work.

| Visit | Parent target | Local target | Moved | Moved on rim |
|---|---|---|---:|---:|
| 09-locator | (16, 294) | (2, 6) | 59 | 15 |
| 10-locator | (10, 251) | (4, 5) | 77 | 28 |

Addresses are zero-based (row, column). Each target moved by about 0.2 voxel in the local field. Rounding into the full scan changes the recorded positions slightly. The two CT crops have different origins. Keep each edit with its own field.

## Inspect the scans

Open either visit’s `PHerc0211.vcproj` in VC3D. Focus the main view, press `]` to select the original surface and **Ctrl+0** to fit. Edit only a copy. Close VC3D cleanly before reading a saved store. It can record author and machine details. The included stores are pristine and the ZIP contains no desktop application.

The Vesuvius Challenge and contributors supplied segment `20261028201525` and volume `20261223201402` at 9.362 µm per voxel. See [data credits](DATA.md) for the CC BY-NC 4.0 terms covering these transferred grids, CT crops and automated brush edits. Original code and text use the [MIT license](LICENSE). OpenAI Codex agents performed the automated tests. These deliberate movements have no independent human assessment of tracing accuracy or ink.
