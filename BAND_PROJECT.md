# Open three aligned CT crops in VC3D

Use the three local Zarr roots to compare the same voxel before and after a band replacement. Each root has an explicit voxel pitch and its own stable volume ID. All coordinates in the viewer are local to the crop.

## Try the offline example

Run these commands from the checkout or the extracted band kit with its Python dependencies. Choose a fresh output directory.

```sh
python band_demo.py band-demo
python band_project.py band-demo --verify
```

1. Create a local VC3D project with a fresh object store. Keep the project and store alongside the three volume directories.
2. Add `band-demo/restored.zarr`, `band-demo/published.zarr` and `band-demo/support.zarr` as local volumes. Select each **root directory**. Selecting the inner `0` array skips the root metadata.
3. Check the example dimensions of 128 × 128 × 216 in XYZ and pitch of 9.366 µm. Compare local Z 59, 60, 155 and 156 at the same XY coordinate. The simulated dropout covers slices 60 through 155 inclusive. The two CT views agree at 59 and 156.
4. Keep the same display window for both CT volumes. For support use a window of **0 to 1**. A value of 1 means the inspection crop took that position from the alternate source, including any zero-valued donor voxels. It says nothing about tissue, ink or confidence.

The demo deliberately erases 96 slices of PHerc0841. The name `published` here denotes the simulated damaged input. The companion `band-demo/review.html` can be used without VC3D.

## Use your own crop

Both `band_guard.py --zarr` and `band_source.py --zarr` write all three roots. Run `python band_project.py YOUR_CROP --verify` to check them. For a saved TIFF-only crop containing `published.tif`, `restored.tif`, `support.tif` and `report.json`, the converter creates a separate directory. This example uses the full checkout.

```sh
python band_project.py results/bands/example band-views
python band_project.py band-views --verify
```

The converter reads the TIFFs and report, leaves the inputs untouched and refuses an existing output. The verifier reads every required level-zero chunk directly, including the final padding. It checks the CT and support hashes, mask extent, flanks, volume IDs, dimensions and pitch against the saved report. It cannot authenticate the report, repeat the original 16-bit conversion or establish missing anatomy.

Keep `report.json` with the volumes. To locate a position in the parent scan, add `origin_zyx` to the local **Z, Y, X** indices. For example, local XYZ (0, 0, 60) maps to parent XYZ (3833, 3088, 12849). The global Z interval `span` excludes its upper endpoint. Parent-space annotations need the inverse translation before use on a local crop. Each role has a different ID, so check the active volume before attaching any annotation.

## Native check and limits

At [Villa revision 54e1f07](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99), the [local volume reader](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/volume-cartographer/core/src/Volume.cpp) reported zero pitch and path-derived IDs for the test volumes when only their NGFF metadata was present. Each root now carries a `meta.json` alongside its Zarr v2 metadata.

We created a temporary native project with a new local store and relative volume entries. The C++ `ProjectDocument` and `VolumePkg` check resolved the correct active volume, all three IDs, shapes and physical voxel sizes. Native level-zero reads matched all three SHA-256 digests before and after moving the PHerc0841 project. A separate private 7.910 µm crop also passed. These checks covered library reads. Desktop UI behavior and annotation editing remain untested.

A [VC3D project](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/volume-cartographer/docs/vc3d_project_files.md) needs a real object store. The helper never creates or copies a project database. Keep any live store local and use VC3D to manage it.

The [Vesuvius Challenge data and contributors](DATA.md) provided the PHerc0841 CT, used under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The private check used [EduceLab-Scrolls](https://doi.org/10.48550/arXiv.2304.02084), copyright EduceLab / The University of Kentucky. Keep those crops private under the [archive terms](https://dl.ash2txt.org/LICENSE.txt). OpenAI Codex agents wrote and tested the original [MIT-licensed code](LICENSE).
