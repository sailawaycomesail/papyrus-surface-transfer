# Check a saved VC3D edit before using its depth images

A brush can move the points of a surface by only a few voxels while sending a sample at +51.84 µm outside the CT crop. That sample can still look like a plausible gray pixel. Run the check on the **edited** coordinates. It also evaluates the original surface so the two stacks use the same CT.

For a first pass, [try the offline kit](SUPPORT_QUICK.md). It includes the project, two edits and the extra CT strips for this one location. The steps below use a [full installation](USAGE.md#install) and work with standard [fieldmap_build](FIELDMAP_BUILD.md) and [compact](COMPACT.md) projects from the eight PHerc0343P fine meshes.

## Keep the source information

Keep a pristine project, its trusted build JSON, and the original fine CT block cache in separate locations. This example uses the same field as the [viewer](SUPPORT_VIEW.md). Start from a populated cache. [Replay the trial](SUPPORT_TRIAL.md) for the bounded download option, or use the smaller single-field download described in the [builder guide](FIELDMAP_BUILD.md). Use an unused filename for the receipt.

```sh
python fieldmap_build.py 20250902170447 108 69 --cache fine-cache --appimage /path/to/VC3D.AppImage --output pristine > build.json
cp -a pristine WORK
```

Open `WORK/PHerc0343P.vcproj` in the [tested VC3D build](FIELD_DESKTOP.md), edit the copy, save and close it. Use the closed `surfaces.vcobj` or the complete local TIFXYZ export of that one surface. Leave the original project closed and unmodified. Keep working stores private because they can contain local user and machine names.

## Check without writing

```sh
python support_render.py pristine WORK/surfaces.vcobj --build-report build.json --include-rim
```

Omit `--include-rim` to reject any motion on the outer controls. With the flag, the return checks the neighboring parent cells too. The tool validates the project, original crop, edit and both return placements before reporting the [plan](SUPPORT_PLAN.md). `original.edited.outside_by_depth` in the plan counts samples beyond the original voxel centers. The distinct safety test requires more than 0.001 voxel of clearance. No CT blocks are fetched.

| Plan status | What to do |
|---|---|
| `unchanged` | Both grids fit the original crop. The original CT alone is enough to render. |
| `extended` | Retain the source cache. A larger local box can be cut from exactly the same source keys while preserving every control in world coordinates. |
| `blocked` | Read `reason`. The check exits with status 2. Leave this edit out of depth comparisons until it can be rendered with adequate support and exact coordinates. |

If all you have is the recorded SHA-256 of the original `field.json`, replace `--build-report build.json` with `--expected SHA256` for the geometry check. A matching trusted receipt is required to use the source cache. The full checkout also checks known block hashes against the released inventories. Unpublished block hashes depend on the trusted receipt you saved at build time. A digest obtained from a damaged project cannot establish its original identity.

## Render to a new directory

```sh
python support_render.py pristine WORK/surfaces.vcobj --build-report build.json \
  --include-rim --cache fine-cache --output restored
```

The output and cache must be separate from each other and all inputs. Choose a new directory under an existing parent. The reader checks every required block and every overlapping original voxel. You can test the cache by omitting `--output restored`. The tool never repairs a missing block with padding. Recover the original verified blocks if your cache was discarded.

The default portable renderer uses explicit trilinear interpolation. For the stock Linux renderer add `--appimage /path/to/VC3D.AppImage` with the [pinned image and isolation prerequisites](FINE_NATIVE.md). Both modes leave the project and saved edit alone. `before.tif` and `after.tif` are linear, unsigned 8-bit stacks at signed offsets −51.84, −25.92, 0, +25.92 and +51.84 µm. Each plane is 312 × 312 pixels. In `outside-original.tif`, 255 means the edited sample was beyond the original CT and 0 means it was inside or on the boundary. The mask describes the original support even after a successful repair. PNGs numbered 0 through 4 give the same bytes. `report.json` records the field, edit, placement and file hashes.

The [paired study](SUPPORT_STUDY.md) and [full-source check](SUPPORT_WIDE.md) quantify single-level differences and refusals. The tool targets this particular resolution, control spacing, phase, interpolation and set of depths. It cannot decide which sheet a surface follows or classify ink.

Original code by OpenAI Codex agents is MIT licensed. Credit the Vesuvius Challenge and PHerc0343P contributors for scan and surface derivatives under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [DATA.md](DATA.md).
