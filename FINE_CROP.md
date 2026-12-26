# Verify or rebuild the 5 × 5 fine field

[The crop tool](fine_crop.py) reproduces the unedited PHerc0343P controls and local CT used by the fine project. Run it from an [installed checkout](USAGE.md#install). It never opens a project database.

## Check the extracted kit offline

If the kit is extracted as `kit`, run

```sh
python fine_crop.py --verify kit/PHerc0343P
```

Expect `files_verified` to be 156 and the CT hash to start with `4c9c28438826`. This checks `field.json`, both TIFXYZ directories, all 144 Zarr chunks including their padding, and three Zarr metadata files. It also verifies the decoded CT, parent geometry and local coordinates. The [ledger](results/fine_field/crop.json) pins each of these base files. The editable store, project, example stroke and separate geometry cache are outside this check.

## Reproduce the field from native chunks

Use a dedicated cache. Only `--fetch` permits a download. With the kit geometry available, the [reader](fine_reader.py) needs up to 75,497,713 bytes for the [level-zero header](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/volumes/20260304131111-2.215um-0.4m-111keV-masked.zarr/0/.zarray) and 36 uncompressed 128³ objects. The second run reuses the cache offline.

```sh
python fine_crop.py --cache raw-cache --geometry kit/geometry --compare kit/PHerc0343P --fetch
python fine_crop.py --cache raw-cache --geometry kit/geometry --compare kit/PHerc0343P --output new-field
python fine_crop.py --verify new-field
```

Without the kit, replace `kit/geometry` with a separate new directory and omit `--compare kit/PHerc0343P` on both runs. The first run can then obtain the five [geometry files](FINE_RETURN.md) too, for 75,841,662 input bytes in total. The two earlier saved strokes come from the [December archive](results/region/PHerc0343P-offline.zip) already in the checkout. Use the pinned dependencies for byte-level TIFF reproduction. Keep both caches, any comparison field and the new output separate, without symlinks. The output path must be new and its parent must exist.

Both runs rebuild all base files and check them against the same pins, including every decoded XYZ position. Only `--output` keeps the result. For a new editable project follow the [Linux desktop setup](FIELD_DESKTOP.md), then use the pinned AppImage and open `new-project/PHerc0343P.vcproj`.

```sh
python field_desktop.py new-field new-project --appimage "$image"
```

## Why the exact bounds matter

The editable surface uses the original fine mesh of segment `20250902170441` at zero-based control rows 83–87 and columns 73–77. The **box** was planned around the union of those positions and the corresponding positions from both [projected December test strokes](FINE_RETURN.md). Planning from the unedited patch alone shifts the lower X boundary by one voxel.

In each axis take the floor of the minimum minus 24 and the ceiling of the maximum plus 25 as the exclusive stop. Expand to a multiple of 16, placing any odd extra voxel at the high end. In volume `20260304131111`, this yields ZYX `(9835, 4176, 7830)` through `(10219, 4416, 8166)`, with the lower corner included and upper corner excluded. The resulting 384 × 240 × 336 uint8 block holds 30,965,760 native voxels at 2.215 µm. Add XYZ `(7830, 4176, 9835)` to local coordinates to recover the original frame. No CT interpolation is needed.

An offline replay matched all 38,002,672 packaged base bytes. Independently joining the 4 × 3 × 3 source chunks in increasing ZYX order and slicing `[107:491, 80:320, 22:358]` gave the same decoded CT SHA-256. Run `python -m unittest -v test_fine_crop` for fast offline tests. These checks establish reproducibility of a familiar demonstration field. They do not adjudicate sheet identity or the quality of a brush stroke.

Vesuvius Challenge contributors provided the CT, surface and registration under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Keep the [data credits](DATA.md) and change notes. OpenAI Codex agents prepared and checked this crop. Code is [MIT licensed](LICENSE).
