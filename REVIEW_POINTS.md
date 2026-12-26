# Find a depth warning in VC3D

**[Save the interactive comparison · 80 kB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.34.0/results/markers/compare.html)** · **[Download the complete example · 2.57 MB ZIP](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.34.0/results/markers/PHerc1447-review.zip)** · [Use your own data](#check-your-own-export)

Two groups of pixels are missing on the same depth layer. Which ones can you restore by copying a block? Which need a larger crop?

Save the HTML file and open it locally. Choose **Missing block**, then **Block restored**. The blue region fills in. Choose **Outside crop**, then **Crop extended**. The last 14 pink samples fill in at their original depth. The ring follows a single ray from its surface position to the depth being checked. The page works offline without a model or VC3D.

![The same ray on the original PHerc1447 surface and 34 voxels away, with separate crop and block warnings](results/markers/preview.png)

## Try it on a copy

Extract the ZIP. Run this command beside `marker_replay.py` with [uv](https://docs.astral.sh/uv/). The first run may download Python 3.12, NumPy, tifffile and imagecodecs. The kit includes the original [small field](results/locator/PHerc1447-small.zip) and an extra 20,736 bytes of CT. No repository checkout, model weights or scan download is required.

```sh
uv run --python 3.12 --with-requirements requirements.txt marker_replay.py --output demo
```

1. Open `demo/compare.html`. It starts with the two warnings in the diagnostic copy. The project volume stays intact.
2. In VC3D, open the disposable `demo/source/project/PHerc1447.vcproj`. For the surface view, open **Volume Package** and double-click the `local-PHerc1447` row.
3. Choose **Copy Focus XYZ** in the comparison. Under **Viewer Controls → View → Focus** in VC3D, replace all three numbers and press Enter. The field accepts comma-separated integers. If copying is blocked, select the displayed numbers manually.

| Original warning | Focus XYZ in this project only | What fixes the samples |
|---|---|---|
| Outside the crop, 14 samples | `44, 29, 111` | Include one more plane of CT toward −Y |
| Missing block, 53 samples | `112, 68, 100` | Restore block `1.0.2` in ZYX order |

Focus marks the **surface end** of the affected ray, rounded to the nearest voxel. The failed sample may be outside the volume. Copy these coordinates only into this original, complete project. The larger render frame has a new origin and new identifiers. We tested both pastes with and without an active surface on the [Linux VC3D build at 54e1f07](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99). No marker import is required.

## Check your own export

Use a stable local copy and a fresh, untrimmed TIFXYZ export at native coordinate scale. The example selects five by five controls from the upper left. Choose a window in your own surface and depths that suit its voxel pitch. Offsets follow [the renderer’s normal convention](DEPTH_CHECK.md). A positive sign alone says nothing about the writing side.

```sh
uv run --python 3.12 --with-requirements requirements.txt review_points.py surface.tifxyz ct.zarr review --window 0 0 5 5 --subdivide 20 --offsets -6 0 6 --allow-missing
```

- Open `review/focus.html` to choose a region and copy its XYZ. Check the volume ID first. The viewer uses the same intensity range across depth planes. `review/sites.json` lists the affected counts, missing block indices or minimum crop growth, surface points and failed endpoints. `review/strip/` contains the sampled TIFFs, mask and [block receipt](ZARR_STRIP.md).
- Leave out `--allow-missing` to stop at absent blocks. With that switch, the tool reports all unavailable positive-weight neighbors per region. A sparse block can be intentionally absent. A stored zero or damaged payload is a different problem. Check the source before filling a gap. Adding real CT requires updating the coordinate frame.
- Before reusing a point, check the same review against a fresh export and the matching volume. The check reruns the saved parameters and compares the geometry, metadata, sampled blocks, marker file and generated outputs. Regenerate in a fresh directory after any discrepancy. The tool cannot inspect what is open in VC3D. Changed packaging or software can also trigger a refusal.

```sh
uv run --python 3.12 --with-requirements requirements.txt review_points.py surface.tifxyz ct.zarr review --check
```

**Input limits.** Use trusted local level-zero Zarr v2 with a `.zarray` and `meta.json` describing a `vol` in `zarr` format. Supply ZYX storage, native voxel centers and a zero local origin. No multiscale transforms. The TIFXYZ must carry a surface UUID and explicit `coordinates` with `volume_uuid` matching the CT and `scale_factor` equal to 1. Avoid guessing those fields from a name. The kit recovers them only after matching all 25 controls and the scale to the verified original store. See [supported codecs](ZARR_STRIP.md#supported-storage). Some user data also need numcodecs or other packages from [the full environment](requirements.txt).

Choose distinct offsets including zero. Keep the grid within 16,384 per axis, 2,097,152 positions, three million depth samples, 256 regions and 256 MiB of requested decoded blocks. Split larger tasks into windows. Region counts are local to each window.

**How the point is chosen.** At each depth and for each failure type, group four-connected samples within a single declared TIFXYZ component. Choose the member closest to the region's centroid that has a fully supported zero-depth measurement. Break ties by row then column. Include unanchored regions in the report but issue no point for them. Missing geometry and undefined normals are counted separately. The grid has its own sampling convention and can differ from the native VC3D raster.

## Optional exact point collections

Use this path only for subvoxel review. It needs Villa's separate [vc_object_ingest](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_object_store/apps/vc_object_ingest.cpp#L42-L75) tool. The tested AppImage did not include it. Keep the work on a disposable project copy, since attaching even a read-only store changes its project file and changing stores may save pending edits.

1. Run `--check` first. Open a terminal in `demo/partial` for this example, or beside a verified `markers.json` from your own export. Use a new empty directory for each import. The command can write to an existing database.

   ```sh
   mkdir review-only && vc_object_ingest --db review-only/markers.vcobj --author QA --point-collections markers.json
   ```

2. Require the expected count, zero previously present and zero problems. For this example expect two ingested. A duplicate import or a volume conflict must be investigated. Skip import if no marker file was issued.
3. In VC3D use **File → Stores → Attach Read-only Store…** and select the new file. Choose it under **File → Stores → Show Point Collections From**. Open **Point Collections**, expand QA1 or QA2 and double-click the numbered point. Choose **None** under **Show Point Collections From** to see the tissue without the overlay.

The stored coordinates are float32. Native double-click focus matched them exactly after reopening. The integer Focus display can truncate fractional coordinates. It cannot verify subvoxel agreement. Our nearest-voxel pastes landed 0.632 and 0.552 voxel from the two original anchors. The checked repaired example (`demo/repaired`) issues only the crop warning. Keep these QA collections separate from winding, ink and training labels.

## What was restored

This is a selected stress example on PHerc1447, segment `20250502180708`, volume `20261223155235`. We used an 81 × 81 grid, 20 intervals per control gap and offsets −34, 0 and +34 voxels. The deliberately deep +34 layer is 293.76 µm away. We selected it after inspecting this known field. The omission was simulated on a separate copy. The finite crop boundary is real.

| Same grid and depth | Supported samples | Still missing |
|---|---:|---:|
| One block deliberately withheld | 19,616 | 67 |
| Original complete crop | 19,669 | 14 |
| One extra CT plane at global Y = 2769 | 19,683 | 0 |

The extended crop preserved every earlier supported float32 value bit for bit. We shifted local Y by one to keep all 25 global controls fixed. A separate eight-corner calculation checked the 14 recovered values. Replacing the added source plane with zeros produced a median absolute error of 36.43 CT units. Repeating the edge plane produced errors of at least one unit at four of the 14 sites. Compare the [per-point values and weights](results/markers/corners.json), [source ranges](results/markers/source.json) and [replay results](results/markers/results.json).

**Why check the geometry too?** In a separate replay the supplied edit moved one Z control by half a voxel. The UUID, all 19,683 status values, block receipt and both marker locations stayed the same. Yet 10,802 of 19,616 supported intensities changed, including 2,779 by at least one unit. The largest change was 24.45. The saved review was refused.

Run `uv run --python 3.12 --with-requirements requirements.txt marker_corners.py demo` in the kit for the direct interpolation check. From a full checkout with its dependencies you can also run the following independent checks after `python marker_replay.py --output demo`.

```sh
python marker_geometry.py results/locator/PHerc1447-small.zip --full demo/full --partial demo/partial --edit demo/edit --repaired demo/repaired
python marker_extension_check.py results/locator/PHerc1447-small.zip results/markers/PHerc1447-y2769.u8 demo/extended demo/expanded demo/full
python marker_kit.py
```

[Source verification](verify_marker_source.py) can also check all 36 native compressed ranges against an existing local cache. The example verifies sampling and review mechanics. It establishes neither scan-wide failure rates nor new text.

**[Report a result or problem](https://github.com/sailawaycomesail/papyrus-surface-transfer/issues/new?template=field-report.md)**. Did Focus land on the expected part of your surface, and did the suggested repair remove the warning? The first failing step and the input format are useful too. Reports are public. Keep paths, CT, generated HTML and project stores private.

Data and derivatives from the Vesuvius Challenge and contributors under CC BY-NC 4.0. See [credits](DATA.md). Code under [MIT](LICENSE). OpenAI Codex agents prepared the code, analysis and native application tests.
