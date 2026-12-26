# Open one scroll without downloading the full repository

Extract `field-tools.zip` into a new writable directory and run the commands there. This kit includes the Python tools, 94 project templates, support maps and metadata. You choose one scroll's surface grids, then fetch only the CT ranges needed for your field. The VC3D application is separate.

## First project

The example uses PHerc0211, the smallest grid download at 228,165 bytes. The five choices range up to 42,096,656 bytes each. Use a clean Python environment. We tested CPython 3.14.4 on x86-64 Linux.

```bash
python -m pip install -r requirements.txt
python field_starter.py --verify
python get_grids.py PHerc0211
python field_starter.py PHerc0211 20261028201525 starter --cache ct-cache --fetch
python field_return.py starter --verify
```

Open `starter/PHerc0211.vcproj` in [VC3D](https://github.com/ScrollPrize/villa/releases) with **File → Open Project**. Focus the main view, press `]` to select the surface and **Ctrl+0** to fit. This project is ready for offline editing. Each build needs a new destination. Keep its files together.

- Run `python field_starter.py --list` to see every sample, segment and fixed center. Use the exact sample name with `get_grids.py`. It verifies one [v2.19.0 data archive](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.19.0/results/selected) against a fixed length and SHA-256. It neither extracts the archive nor runs downloaded code.
- For an offline copy use `python get_grids.py PHerc0211 --from-file /path/to/PHerc0211-on-20261223201402.zip`. An existing verified file is reused. A mismatch stops the command without overwriting the file. Use a filesystem that supports hard links.
- Omit `--fetch` to require cached CT. With the flag, missing ranges come from the public Vesuvius Challenge bucket. Dependency installation may also need network access. To check the original kit files on Linux, run `sha256sum --check SHA256SUMS`.

## Choose a different control

After installing the grids, inspect a point offline. Positions are zero-based parent row and column.

```bash
python inspect_surface.py PHerc0211 20261028201525 --cells 10 --at 15 48 --html surface.html
python field_locator.py PHerc0211 20261028201525 15 48
```

The locator keeps the requested control inside the field and reserves neighbors for boundary checks. Here it proposes radius 4 centered on row 16, column 48. The requested point becomes local row 3, column 4. Use `--exact` to require a centered 9 × 9 field. Inspect the reported `choice` before accepting a new center or size.

```bash
python field_locator.py PHerc0211 20261028201525 15 48 --accept 4 16 48 --out crop --cache ct-cache --fetch
python field_return.py crop --verify
```

This creates the CT and reference grids. To turn this **custom** field into an editable project, follow the [Linux desktop setup](FIELD_DESKTOP.md). It requires the exact supported AppImage, Bubblewrap and Xvfb. Set `image` to your trusted local copy, then run the following command. The fixed starter above skips this import step.

```bash
python field_desktop.py crop custom-project --appimage "$image"
```

Open `custom-project/PHerc0211.vcproj`. For more about placement and refusals, see the [locator guide](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.20.0/LOCATOR.md).

## Return an edit

Save, close VC3D cleanly and keep all database sidecars. Run `python field_return.py starter starter/surfaces.vcobj returned` for the first example, or substitute `custom-project` in both input paths for the custom one. Inspect `returned/return.json` and the new full-sized grid. The [field guide](FIELD_KIT.md) explains boundary changes and `--include-rim`. Its two demonstration exports belong to the separate ready-made kits. Keep your original store and annotations. Working stores may record user and machine details.

These checks do not establish registration accuracy, correct sheet identity or legibility. Vesuvius Challenge and contributors provided the scans and surface geometry under [CC BY-NC 4.0](DATA.md). Changes include coordinate transfer, support filtering, cropping and translation to local coordinates. OpenAI Codex agents performed the work and automated checks. Original software and documentation are [MIT licensed](LICENSE).
