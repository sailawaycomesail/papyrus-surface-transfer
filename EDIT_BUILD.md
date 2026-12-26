# Native geometry round trip

The test application `harbor_edit.cpp` uses the unmodified [Villa source at 54e1f07a](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99). It opens an isolated copy of the project and attached store. It deliberately defers CT resolution. Use the separate field-store check to test the actual CT volume.

## Run the test

Use a trusted, closed field kit in a stable local directory. Finish saving, close VC3D and let SQLite checkpoint normally. Never remove journal or lock files to bypass a check. Choose a new sibling directory for the test.

```sh
./harbor_edit PHerc0211/PHerc0211.vcproj edit-test PHerc0211/local.tifxyz > proof.json
```

The test copies the project and its single sibling store into `edit-test`. This scratch copy omits CT and other assets. The original project remains the working kit. In a successful run the scratch store ends at the restored state, and both intermediate exports remain available.

* `edit-test/edited/<surface-uuid>.tifxyz` has a +0.5 level-zero voxel change in Z at the center control. For a 9 × 9 field this is zero-based row 4, column 4. This artificial displacement tests the file path. It has no anatomical significance.
* `edit-test/restored/<surface-uuid>.tifxyz` is the original geometry exported after a committed restore. All three versions remain addressable through store history. A restore creates another version. It does not erase history.
* `proof.json` records the attachment ID, store ID and surface ID separately, the volume, dimensions, missing controls, scale, changed address, original and changed Z and version numbers. A fresh field has versions 1, 2 and 3. Check `summary_scale_matches` as well as the live geometry scale. The former describes a separate ingestion summary.

The test rejects unrelated channels, linked surfaces, excluded valid points with hidden coordinates, transformed grids and unsupported stores. It requires an untransformed XYZ array in the selected volume, unit coordinate factor and canonical holes. The optional third argument can also be a directory of input grids named after the surface titles. Without it, the baseline is the original object-store geometry alone.

## Build

For a normal [Volume Cartographer](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99/volume-cartographer) development build at the pin, enable `VC_OBJECT_STORE_BUILD_ADAPTERS`. The following is an integration suggestion for the end of the local `volume-cartographer/core/CMakeLists.txt`, once the targets exist. Set `PAPYRUS_SOURCE` to an absolute path during CMake configuration. Use the standard upstream build environment and C++ standard.

```cmake
add_executable(harbor_edit "${PAPYRUS_SOURCE}/harbor_edit.cpp")
target_include_directories(harbor_edit PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(harbor_edit PRIVATE vc_core
  vc_object_store::vc_object_geometry vc_object_store::vc_object_formats)
```

```sh
cmake --build "$VILLA_BUILD" --target harbor_edit --parallel 1
```

**Actual tested build.** The test ran on little-endian Linux with GCC 15.2, C++20, OpenMP, a focused CPU build and section garbage collection. Only the necessary upstream components were linked. This did not build or run the GUI. The focused link reused the core, object store, geometry and reader libraries from the renderer build and the VolumePkg, ProjectDocument and NormalGridVolume objects of the project builder. It added seven upstream translation units from [the object store](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_object_store/src/CMakeLists.txt). The following shows the equivalent explicit link for that layout. Use a fresh build directory. Set `VILLA` to the checkout, `PROOF` to the directory containing this program, and `LIBS` to the directory containing the three static archives. Make the reader, generated include files, system headers, native libraries and their dependencies visible to the compiler, linker and runtime. These are development inputs, not bundled binaries.

```bash
set -eu
s="$VILLA/vc_object_store"
v="$VILLA/volume-cartographer"
opts=(-std=c++20 -fopenmp -O0 -g0 -DNDEBUG -ffunction-sections -fdata-sections
      -I"$v/core/include" -I"$s/include" -I"$s/src" -I"$VILLA/vc_reader/include")
for f in "$v"/core/src/{VolumePkg,ProjectDocument,NormalGridVolume}.cpp \
    "$s"/src/{geometry/GeometryExport,geometry/SourceMetadata,formats/GeometryOutput,Tiff,formats/TrackInput,PackedTrackStore,MemMap}.cpp \
    "$PROOF/harbor_edit.cpp"; do
    g++ "${opts[@]}" -c "$f" -o "$(basename "$f" .cpp).o"
done
g++ -fopenmp -Wl,--gc-sections -o harbor_edit ./*.o -Wl,--start-group \
    "$LIBS/libcore.a" "$LIBS/libvc_objects.a" "$LIBS/libvc_geometry.a" \
    -lvc_reader_native -lvc_reader_catalog -lvc_reader_sftp -Wl,--end-group \
    -lboost_program_options -lopencv_calib3d -lopencv_imgproc -lopencv_core \
    -lsqlite3 -lzstd -llz4 -lcurl -lcrypto -lssl -ltiff -lpng -ljpeg -lz -lblosc -lblosc2
```

## What the proof checks

Each stage opens the copied `.vcproj` with VolumePkg and resolves its single writable attachment. Checked writes use exact object version references and an expected geometry revision. The first change is one little-endian float32 element of the stored XYZ array. After a close and reopen, the test verifies every XYZ bit, the Boolean validity array, the old version and the current version. It exports with [stock exportGeometry](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_object_store/src/geometry/GeometryExport.cpp), re-reads via vc_reader and checks the unprocessed TIFF samples independently through the Villa TIFF API. It requires the original stale write to fail with a version conflict. It then calls [restoreObject](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_object_store/src/Lifecycle.cpp) with the saved original reference, commits and reopens. Both original payload identity and every sample must be recovered. Geometry links are outside the proof because a history restore may change graph relationships.

The native TIFXYZ export carries the database object UUID, local name and local volume identity. The crop-to-parent origin remains external in `field.json`. Scale is stored as columns then rows, while vc_reader reports rows then columns. The check compares the JSON numbers as doubles, including 0.048780741975823265 for both PHerc0139 axes. A renderer can round scales internally. This test concerns the stored controls and export metadata only. It checks neither desktop gestures nor the meaning of an edit.

The original test code is MIT licensed. The Vesuvius Challenge and contributing teams supply the underlying data. See DATA.md for attribution and data terms. OpenAI Codex agents wrote and exercised this automated check.
