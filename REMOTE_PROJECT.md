# Check a complete surface project against its CT

Each [full project](PROJECTS.md) contains all selected surfaces for one December reconstruction. The grids live in the **global level-zero frame**. VC3D streams the CT from the Vesuvius Challenge public bucket. Keep the original ZIP, extract a fresh writable copy, and open the `.vcproj` with its sibling `surfaces.vcobj`. Keep your working database private. Saving edits can record your user name and host name.

## Where to look

These are real nonblank test locations. The XYZ columns give zero-based **voxel indices** at the nearest integer to a valid grid vertex. The last column is its raw uint8 value. It can differ from a shaded or interpolated display.

| Sample | Segment | Grid row, col | X, Y, Z | µm/voxel | Byte |
|---|---|---|---|---:|---:|
| PHerc0009B | 20250510172639 | 128, 102 | 5115, 3733, 5645 | 8.640 | 5 |
| PHerc0139 | 20250108000000 | 176, 165 | 4027, 3367, 4961 | 9.362 | 104 |
| PHerc0211 | 20261028201525 | 42, 149 | 3183, 4025, 8464 | 9.362 | 84 |
| PHerc0814 | 20250925161630 | 128, 474 | 3326, 2395, 3241 | 9.362 | 173 |
| PHerc1447 | 20250502182142 | 93, 63 | 5223, 2895, 22119 | 8.640 | 59 |

We visited segment directories in lexical order. For each, we chose the valid vertex nearest the grid center in row and column, breaking ties in row-major order. PHerc1447 needed three tries. The first two centers, on 20250502180708 and 20250502180748, point into omitted chunks whose declared fill is zero. The [pinned records](results/projects/remote.json) retain both, along with the exact URLs, IDs, extents, chunk addresses, byte ranges and hashes. A blank view can reflect missing signal even when the geometry loads.

## Why one grid has two names

At [Villa 54e1f07](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99), [VC3D looks for a cached catalog before opening a project](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/volume-cartographer/apps/VC3D/CWindow.cpp#L4329-L4331). With a matching entry, [VolumePkg](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/volume-cartographer/core/src/VolumePkg.cpp#L335-L352) uses the catalog timestamp. Without one, these roots get a [name derived from the exact URL](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader/src/cpp/zarr/layers.cpp#L163-L172). Loading the CT can populate the catalog after that decision. If the remembered ID is absent, [the selector can fall back to the first volume](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/volume-cartographer/apps/VC3D/CWindow.cpp#L4779-L4819). Each kit has exactly one.

The [builder](remote_store.cpp) stores each grid once in catalog coordinates, with its native scale both in the surface record and in the geometry. It adds one [identity transform](remote_alias.hpp) between the two names for the same resource. Keep the exact URL. This mapping applies only to that physical level-zero array. Never transfer it to a different scan, crop or downsampled grid.

| Native read of the selected surfaces | Catalog supplied at open | Catalog omitted at open |
|---|---:|---:|
| Initial stores bound only to timestamps | 94 / 94 | 0 / 94 |
| Full kits with the identity link | 94 / 94 | 94 / 94 |

The native checks compared XYZ bytes, hole masks and scales through both IDs against all **11,523,806 grid positions**, including **7,496,586 valid controls**. An unrelated URL ID failed on all 94 surfaces. In both modes each volume had the expected dimensions, pitch and annotation scale 1. Five 64³ level-zero reads matched an independent HTTP range and Python decoder check, 1,310,720 bytes in total per mode. The probes test access and binding. They do not assess registration accuracy, identify ink or check every CT chunk.

## Reproduce

From the checkout with the [Python dependencies](requirements.txt), run the native-free tests and optionally fetch the small reference set. Only the command with `--fetch` can download missing reference data.

```sh
python -m unittest test_remote_project
python remote_reference.py --cache ct-check --fetch
python remote_reference.py --cache ct-check
```

The [reference reader](remote_reference.py) checks the pinned level-zero headers, CRC32C-protected shard indices, both absent entries, five compressed payloads and the decoded bytes. Its cache used about 1.3 MB. It shares the Delta3D codec family with Villa. The index parsing and range selection are separate. Add `--sample PHerc0211` to check one volume.

With a trusted [native build](#native-build), generate the project offline or check a freshly extracted release. In the second example, `PHerc0211-full` is the directory containing the unopened `.vcproj`. Each destination must be new.

```sh
python remote_project.py PHerc0211 built --binary ./remote_store
python remote_project.py PHerc0211 checked --binary ./remote_store --check-kit PHerc0211-full
python remote_project.py PHerc0211 online --binary ./remote_store --check-kit PHerc0211-full --live
```

The [wrapper](remote_project.py) verifies the original selected archive, stages only the required files and runs the native checker on a private copy. Do not point it at a live store. It refuses SQLite sidecars. Keep them with the working file and extract a clean copy instead. The new directory contains `kit/`, `input/`, `binding.json` and JSON receipts. Newly built databases and project attachment IDs can differ because native creation generates UUIDs and timestamps. Compare bound geometry and sampled bytes.

By default the CT entry remains unresolved. `--live` additionally runs both `direct` and `live` with anonymous access. The first omits the project catalog and the second supplies it. Even the direct read may fetch the catalog for metadata. Both check the resolved ID, pitch, shape and decoded chunk. A false `resolved_saved_id` is expected in the direct receipt. The wrapper uses a temporary cache and one download worker. Budget for public metadata, network latency and roughly 1.8 GB peak process memory in this build. A separate VC3D session controls its own persistent cache and may fetch much more data as you navigate.

For a paired failure test, use [the comparison mode](PROJECT_BUILD.md#reproduce-the-first-open-comparison). To build a collection with an extra edited surface, use [the field return mode](PROJECT_BUILD.md#compare-a-returned-edit-in-the-full-scan).

## Native build

Use [the project build instructions](PROJECT_BUILD.md) at the pinned revision. The following is the explicit Linux build used for this checker, with directory names supplied as environment variables. It uses GCC 15, C++20, OpenMP and a little-endian CPU. No Qt or GPU is required for the checker.

Set `VILLA` to the upstream checkout, `PROOF` to this repository, `READER_BUILD` to the native reader build with generated includes, and `LIBS` to the focused renderer build containing the three static archives below. Make the reader, OpenCV, Eigen and other dependency headers and libraries visible to the compiler, linker and runtime. Run in a new build directory.

```bash
set -eu
opts=(-std=c++20 -fopenmp -O0 -g0 -DNDEBUG -ffunction-sections -fdata-sections
      -Wno-deprecated-enum-enum-conversion -Wno-deprecated-declarations
      -I"$VILLA/vc_reader/include" -I"$READER_BUILD/include"
      -I"$VILLA/vc_object_store/include" -I"$VILLA/volume-cartographer/core/include")
for src in "$VILLA"/volume-cartographer/core/src/{VolumePkg,ProjectDocument,NormalGridVolume}.cpp \
           "$PROOF/remote_store.cpp"; do
    g++ "${opts[@]}" -c "$src" -o "$(basename "$src" .cpp).o"
done
g++ -fopenmp -Wl,--gc-sections -o remote_store remote_store.o \
    VolumePkg.o ProjectDocument.o NormalGridVolume.o -Wl,--start-group \
    "$LIBS/libcore.a" "$LIBS/objects/libvc_objects.a" "$LIBS/objects/libvc_geometry.a" \
    -lvc_reader_native -lvc_reader_catalog -lvc_reader_sftp -Wl,--end-group \
    -lboost_program_options -lopencv_calib3d -lopencv_imgproc -lopencv_core \
    -lsqlite3 -lzstd -llz4 -lcurl -lcrypto -lssl -ltiff -lpng -ljpeg -lz -lblosc -lblosc2
```

Keep `remote_alias.hpp` next to `remote_store.cpp`. Pass the resulting executable to the Python wrapper. No native binaries are included.

The underlying [Vesuvius Challenge data and contributor credits](DATA.md) are subject to CC BY-NC 4.0. Changes include geometric transfer, conversion to an editable project and the same-grid identity link. OpenAI Codex agents produced and tested the original [MIT-licensed software and documentation](LICENSE).
