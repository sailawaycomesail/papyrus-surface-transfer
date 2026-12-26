# Build an editable VC3D field without compiling Villa

Use [field_desktop.py](field_desktop.py) on Linux x86-64 to turn a prepared field into a new offline project. You supply the tested VC3D AppImage. The output contains the local CT and a writable surface, plus the reference grids needed to return an edit to the original scroll. For one of the [five ready-made fields](PROJECTS.md), you can simply open the supplied project.

## Prepare the machine once

* Use a standard unprivileged Linux account with working Bubblewrap user namespaces, a writable filesystem that allows execution, and roughly 1 GiB of temporary free space beside the output. The tested system had a merged `/usr`, system Python 3, Mesa software rendering and the usual X11 font and configuration files. No GPU, desktop session, C++ compiler or FUSE mount is required by this builder.
* On Ubuntu the relevant system packages include `bubblewrap`, `squashfs-tools`, `xvfb`, `xauth`, `python3`, `libegl-mesa0` and `libgl1-mesa-dri`. The distribution’s X11 and Qt xcb dependencies must be available. Use this checkout’s Python environment with [requirements.txt](requirements.txt). We tested CPython 3.14.
* Use the official **VC3D-54e1f07-2026-12-25-linux-x86_64.AppImage** from the [Villa release](https://github.com/ScrollPrize/villa/releases/tag/latest). The [asset record](https://api.github.com/repos/ScrollPrize/villa/releases/assets/937941645) identifies the exact file. The latest tag moves and this older asset can disappear. The builder accepts only the following 138,414,584-byte image. It checks a private copy before extracting anything.

```text
6ffe32932322610ff9cb13ea1edb3236162b9ff5886bc417f256d2444dd0145d
```

If the pinned build is unavailable or the system disallows isolated user namespaces, use the [native project builder](PROJECT_BUILD.md) or an existing field. Leave the image check and sandbox in place.

## Make the project

Run from the repository root. Choose new output directories outside the input field. Set `image` to your local file.

```bash
image="$HOME/Downloads/VC3D-54e1f07-2026-12-25-linux-x86_64.AppImage"
python field_desktop.py ../field ../my-project --appimage "$image"
```

For example, the small field below fits a segment with no complete 24-cell starter. Use the first command only if you need to prepare the inputs. Its `--fetch` option permits downloads of the corresponding public CT ranges. Omit that flag for an already populated cache.

```bash
python field_project.py PHerc1447 ../small-field --segment 20250502180708 \
    --center 10 64 --radius 2 --cache ../ct-cache --fetch
python field_desktop.py ../small-field ../small-project --appimage "$image"
```

A successful build prints a JSON report. Open `../small-project/PHerc1447.vcproj` with VC3D, focus the main view, press `]` to select the surface and use **Ctrl+0** to fit it. The example has 5 × 5 controls and a 3 × 3 movable interior when the outer ring stays fixed. Keep the project folder together. Your normal VC3D session may record your author name and machine details with later changes.

After saving and closing VC3D, use **this checkout’s** [field_return.py](field_return.py) to transfer the edit.

```bash
python field_return.py ../small-project ../small-project/surfaces.vcobj ../returned
```

The result contains a new full-sized TIFXYZ and a report of the changed controls. See [the field guide](FIELD_KIT.md) for boundary edits, motion limits and checks. The older helper embedded in the v2.19.0 example ZIPs predates support for the desktop importer’s scale precision.

## What the builder does

Only use trusted input fields and the verified AppImage. The builder checks the field metadata, reference grids and CT. It starts from the original controls, ignoring any existing project, store, edits or user profile in the source folder. It preserves the source. It creates the new output only after completing the checks.

1. Python copies just the field data to a private temporary folder and prepares a disposable TIFXYZ with the same deterministic object UUID and title as the native builder.
2. The unmodified application runs with a temporary X display, no GPU devices, a separate network namespace, and a fresh profile. Its opt-in bridge uses a Unix socket inside the sandbox. No host display, existing VC3D session or user socket is used. The application creates a fresh project and store, opens the local CT, imports a single surface bound at one stored unit per voxel, and exports its controls for comparison. It switches to a disposable empty project to close the real one before the temporary application stops.
3. The builder checks the relative project paths, import author and host, write routes, scan identity, CT digest, exact XYZ and exact geometry scale. It reads the closed store without modifying it. The automatic import uses `Papyrus surface transfer` and `offline-builder` as synthetic attribution. Stored author and host settings for your own projects remain untouched.

The [upstream import](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_object_store/src/formats/SurfaceInput.cpp) obtains the ingestion summary through [two float32 values](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_object_store/src/spatial/SurfaceGrid.cpp#L41). Its live geometry uses the original JSON scale. For PHerc0139 the summary reads 0.04878074303269386 and the live grid and export read 0.048780741975823265. The checker accepts either the original scale pair or its exact float32 conversion in the summary only. The geometry manifest and returned TIFXYZ must match the original scale exactly. No approximate tolerance is used.

## Evidence and replay

The [six-case report](results/locator/desktop-builder.json) covers the five published fields plus the small PHerc1447 field. All 430 starting controls matched. The independent CPU checks reopened every CT and grid, edited the center by +0.5 voxel along Z, rejected a stale write, restored the original version’s geometry and checked both full-parent returns. The tests also rejected an incorrect ingestion summary and an adjacent but different float64 geometry scale. The displacement is a file-handling test. It makes no claim about the quality of the underlying traces or visibility of writing.

Run the ordinary tests with `python -m unittest test_field_desktop`. To reproduce the full report, prepare the small field above and use the [CPU verification tools](PROJECT_BUILD.md) built from this checkout. These extra tools are only needed for the independent replay. If your default temporary directory disallows execution, point `TMPDIR` at an executable writable location.

```bash
python test_field_desktop.py --appimage "$image" --small ../small-field \
    --field-store "$tools/field_store" --harbor-edit "$tools/harbor_edit"
```

Fresh native stores use new attachment IDs, timestamps and database bytes. The comparison uses stable geometry, scan, object and version results. To write a separate receipt, add `--record NEW.json`.

The Vesuvius Challenge and contributors supplied the scans and source surfaces under [CC BY-NC 4.0](DATA.md). These examples use transferred grids and cropped CT. The AppImage is supplied by [ScrollPrize/Villa](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99) and is not distributed here. Original builder and test code are [MIT licensed](LICENSE). OpenAI Codex agents conducted these automated checks. No independent human confirmation is claimed.
