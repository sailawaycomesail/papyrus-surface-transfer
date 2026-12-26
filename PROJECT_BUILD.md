# Reproduce the VC3D project tests

To open the [ready-made projects](PROJECTS.md), you only need VC3D. The steps below are for verifying the downloads or creating another project. Run from this checkout. Keep build outputs separate and choose new destinations for all generated data. Use only trusted files.

## Check the eleven ZIPs without VC3D

Use a clean Python environment. We tested CPython 3.14 on x86-64 Linux. The first installation may need network access. The two checks after it work offline.

```bash
python -m pip install -r requirements.txt
python project_check.py
python -m unittest test_field_return test_remote_project test_project_kits
```

The [checker](project_check.py) checks each archive against [the release index](results/projects/checks.json), validates the member hashes, decodes the local CT, compares the full stored coordinates with the earlier TIFXYZ grids, and replays the included edits. It needs the original `results/selected` files too. It does not launch VC3D or stream the remote volumes. [Independent remote sampling](REMOTE_PROJECT.md#reproduce) needs a populated cache or explicit downloads.

## Build the CPU tools

The [small CMake project](project_native/CMakeLists.txt) builds the three tools directly against [Villa 54e1f07a](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99). It uses the upstream storage, geometry, volume and project sources. Keep that revision for this replay. Newer versions may change the store schema, catalog or interface. No Qt or GPU is needed here.

1. Follow the [CPU reader instructions](DEMO.md#reproduce) up to and including the `vc_reader_native` target. Keep `villa` set to the absolute checkout path and `build` to the reader build directory, which includes generated headers. See the [Linux dependencies](NATIVE_SETUP.md) and [renderer build notes](BRIDGE_CLI.md).
2. Also provide OpenCV core, image processing and calib3d, Eigen, Boost.Program_options, OpenSSL and OpenMP. The tested toolchain used GCC 15.2, GNU ld, Ninja and CMake 4.2. The small project skips discovery for the static store dependencies. Supply the actual development headers, shared libraries and search paths. On Linux, add custom include directories to `CPLUS_INCLUDE_PATH`, library directories to `LIBRARY_PATH` and runtime library directories to `LD_LIBRARY_PATH`.
3. Run the following in the same shell. Use one build job on a memory-constrained machine.

```bash
export CPLUS_INCLUDE_PATH="/usr/include/opencv4:/usr/include/eigen3${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
export LD_LIBRARY_PATH="$build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
tools="$PWD/../surface-tools"
cmake -S project_native -B "$tools" -G Ninja -DVILLA="$villa" -DREADER_BUILD="$build"
cmake --build "$tools" --parallel 2
```

This produces `field_store`, `remote_store` and `harbor_edit`. The last two also have instructions for linking to an existing focused renderer build in [remote projects](REMOTE_PROJECT.md#native-build) and [save and restore](EDIT_BUILD.md).

## Make another offline field

```bash
python field_project.py PHerc0211 ../field --cache ../ct-cache --fetch
"$tools/field_store" create ../field
"$tools/field_store" check ../field
python field_return.py ../field --verify
"$tools/harbor_edit" ../field/PHerc0211.vcproj ../scratch ../field/local.tifxyz > ../proof.json
python field_return.py ../field ../scratch/edited/*.tifxyz ../returned
```

`--fetch` permits the public source reads needed for the crop. Omit it once the source ranges are cached. The first command writes the local and parent TIFXYZ, field metadata and level-zero Zarr. The native creator writes the project and store, then reopens them and compares every CT byte and control. The check command expects the **initial** geometry. The edit proof works on a disposable copy. Expect a single half-voxel change in Z. For your own edits see [the return guide](FIELD_KIT.md). The builder does not include spare edits, a helper script or a README in a custom field. Use the tools in this checkout and retain the [credits](DATA.md).

Default fields use the first segment with a reported center per sample in [the existing inspection index](results/inspection/index.json). Use `--segment 20261028201525 --center 42 149 --radius 4` on PHerc0211 for an explicit example. A center is a zero-based parent row and column. The radius is in grid intervals, from 2 to 12. A radius of 4 gives nine controls per side. All controls must pass the existing support mask and all internal cells must be open. A proposed crop needs at least 24 voxels of margin and must fit the volume and shape limits. Array order is ZYX. Control coordinates and the origin are XYZ. These are selected functional cases, with no independent accuracy claim.

## Reproduce the first-open comparison

```bash
python remote_project.py PHerc0211 ../pair --binary "$tools/remote_store" --comparison
cmp ../pair/{control,kit}/PHerc0211.vcproj
cat ../pair/compare.json
```

This creates a fresh paired experiment offline. The native program reads every control with the catalog ID before adding the identity transform, requires the URL ID to fail, and preserves a closed copy in `control/`. The `kit/` version must work with both names and reject an unrelated target. It checks the geometry again against the selected archive. This test isolates the two identifiers without a service request. Repeat for PHerc0009B, PHerc0139, PHerc0814 and PHerc1447. Add `--live` for network checks on the linked project, including an independent comparison against pinned scan bytes. Do not use the intentionally unlinked control for tracing.

For the desktop comparison use separate fresh user profiles with empty VC3D caches and the same Linux build. Leave your normal profile intact. In each, open one project online and select the same surface. The control may show only the scan if the application starts with the URL ID. Reopening it after a catalog download can succeed. A warm cache or different startup timing can hide the issue. The [two original screenshots and observations](results/projects/comparison.json) are archival evidence. Fresh builds may generate different IDs for project attachments, timestamps and database bytes.

## Compare a returned edit in the full scan

Use the full checkout with the CPU tools above. Extract [the PHerc0211 field](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.19.0/results/projects/PHerc0211-field.zip) into `../local-copy`. This example uses the supplied test stroke. We have already inspected its outer controls, which is why this command opts into checking the neighboring parent cells.

```bash
python remote_project.py PHerc0211 ../review --binary "$tools/remote_store" \
    --return-field ../local-copy ../local-copy/brush.tifxyz --include-rim
```

Open `../review/kit/PHerc0211.vcproj`. You should find both the original grid and an additional grid ending in `-field-6da36803fc09`. Inspect the 81 changed controls in `../review/returned/return.json`. The build is offline. VC3D streams the scan when you open the new project.

For your own field, save and close the application, use its directory and `surfaces.vcobj` as the two arguments after `--return-field` and start without `--include-rim`. Review any boundary changes before opting in. Always choose a new output outside the input directory. A completely unchanged store is refused. Choose the matching scroll and keep all original reference files.

The command rechecks the field against the pinned original manifest and [returns its edit](FIELD_KIT.md). It builds a fresh copy of the published collection with an additional surface. It never opens an existing full project for writing. It will not bring along other edits, layers, annotations or history from a project you already have. The original `manifest.json` remains the catalog of starting surfaces. The additional record is `returned-grid.json` beside the `kit` directory. Keep the entire output together.

The native check reads all original and edited grids with both volume identifiers. A separate Python check decodes the closed store from its SQLite tiles and compares the original grids with the published TIFFs and the extra grid with the returned XYZ digest. [Five recorded examples](results/projects/returns.json) use automatic desktop brush strokes. [The ready-made comparison](REVIEW_KIT.md) includes the PHerc0211 project plus its two return records.

## What the desktop test did

We ran the official Linux x86-64 AppImage `54e1f07-2026-12-25` in an isolated virtual display using CPU rendering. [The recording of the tests](results/projects/validation.json) identifies the binary by SHA-256. We requested surface activation and compared the two original right panes only where both pixels were grayscale. Colored overlays are excluded. This is a check on the displayed views, separate from the native byte comparisons.

For each offline field, keyboard input selected and fit the surface. The native `objects.export` operation with `validOnly=false` exported its untrimmed controls. A desktop push stroke, save, close, reopen and second export produced `brush.tifxyz`. The exact gesture depends on viewport and pointer timing. The included exports let you repeat the coordinate comparison directly. The restored and repeated-save geometry checks used the native API. These tests demonstrate data handling. They cannot tell a papyrologist whether a stroke is appropriate.

The scans and traced surfaces are Vesuvius Challenge materials under [CC BY-NC 4.0](DATA.md). The new code and guide are [MIT](LICENSE). OpenAI Codex agents implemented and tested the workflow.
