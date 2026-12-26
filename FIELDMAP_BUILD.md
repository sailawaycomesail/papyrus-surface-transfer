# Build a PHerc0343P field at a control you choose

Use the [offline map](FIELDMAP.md) or the [address index](FIELDMAP_INDEX.md) to choose a segment and a zero-based control row and column. From an [installed checkout](USAGE.md#install), start with a plan.

```sh
python fieldmap_build.py 20250511003658 93 83
```

This reads the released geometry and source receipts without looking up any CT. The JSON includes a copyable `example_command`, the full list of native objects and the required payload budget. Add `--cache fine-cache` to check existing objects offline and recalculate the missing bytes. Running a plan does not create a project.

## Get a local field

The following command authorizes one bounded download of public CT from the Vesuvius Challenge S3 bucket. Use a new output directory, a separate trusted cache and an empty file for the receipt. To use existing data only, omit both `--fetch` and `--max-mib 25`.

```sh
python fieldmap_build.py 20250511003658 93 83 --cache fine-cache \
  --fetch --max-mib 25 --output clean-field > build-receipt.json
```

Here the 12 uncompressed 128³ chunks cost 24 MiB. The required Zarr header adds 241 bytes, bringing the empty-cache total to **25,166,065 bytes**. An integer budget of 24 MiB would refuse before the first request. We repeated this example from an empty cache and matched all published source hashes, the crop and the field identity.

For other addresses, use the budget in your own plan. The empty-cache requirements range from 25 to 201 whole MiB. The reader charges the expected object sizes against the budget, including the header when absent. Network protocol overhead and disk use are separate. It requests only missing objects with one worker. A short or missing response, corrupt local file or conflicting hash stops the build. Keep the other valid cached chunks for a retry. The builder will not replace corrupt data or infer missing voxels.

## Open and edit in VC3D

Use the [verified AppImage and Linux setup](FIELD_DESKTOP.md#prepare-the-machine-once). This step works offline and leaves the original field in place.

```sh
image="$HOME/Downloads/VC3D-54e1f07-2026-12-25-linux-x86_64.AppImage"
python field_desktop.py clean-field working-project --appimage "$image"
```

Open `working-project/PHerc0343P.vcproj`, focus the main view, press `]` to select the surface, then **Ctrl+0** to fit. Your desktop session may save your author and host details. Keep your project files private unless you have reviewed them. For a single-step project build, add `--appimage "$image"` to the field build and work on a copy of that output.

Save the original receipt separately. The first example's `field_sha256` is `79523ba823e1212c0fb78a7f4a3dffa6bc69e9e85acf454a485469e02a8b74b5`. Other addresses have their own hashes. After saving a movement and closing VC3D, test its [return to all three scans](FIELDMAP_RETURN.md).

```sh
pin=$(python -c 'import json; print(json.load(open("build-receipt.json"))["field_sha256"])')
python fieldmap_return.py clean-field working-project/surfaces.vcobj \
  --expected "$pin" --placement profile
```

Start with the inner 3 × 3 controls. Review any movement reaching the rim before considering `--include-rim`. Add `--output returned` for new full-scan grids after a successful check.

## Understand the receipt

* **Address and geometry.** The center lies on a 5 × 5 patch with a screened 9 × 9 surround. The builder reconstructs the fine t2 parent, checks face orientation and transfer support, and bounds the unedited patch with a 24-voxel margin and lengths rounded up to multiples of 16. `box_zyx` has an exclusive upper end. Add `origin_xyz` to local XYZ to recover full-scan coordinates. The field at (93, 83) starts at ZYX (9901, 6154, 8576) with shape (384, 112, 384). Local float32 coordinates must reverse exactly.
* **CT.** The source is level zero of masked scan `20260304131111` at 2.215 µm. The crop stays inside the scan. `ct_sha256` covers the logical uint8 ZYX array. `padded_bytes` counts storage for local 64³ Zarr blocks, including unused edge space. A crop can fit the 64 MiB logical limit and use more disk. An entirely zero crop is refused. Partial blanks remain unchanged. A geometrically eligible center can still lack usable CT or fail a return after editing.
* **Provenance.** `panel_chunks` counts matches to [the eight trials](results/fieldmap/trials.json). `published_chunks` also includes [prior comparisons](results/fine_compare/manifest.json) and the [prior field](results/fine_field/crop.json). The merged inventory contains 699 unique CT chunks and the header. Of 59,682 eligible centers, 10 use only published chunks, 24,973 use a mixture and 34,699 have no previously pinned CT chunks. This is a comparison of object addresses. Only the eight trials were built in this panel.
* **Local evidence.** `outside_published` lists objects without an independent release pin. `first_observed` identifies those fetched with no earlier hash in the release or local cache. Preserve the `sha256` map. A first-use local checksum can detect later changes only while that checksum remains trusted. `verified` means the complete set passed the applicable checks. `built` means a new directory was produced. Neither guarantees physical alignment.

## Replay the eight builds

The [build receipt](results/fieldmap/build.json) records all eight field identities. Skip the following optional download loop if the cache is complete. It authorizes up to 33 MiB per invocation, with a combined empty-cache requirement of **209,715,441 bytes** for these disjoint 100 chunks and one shared header.

```sh
while read -r segment row col; do
  python fieldmap_build.py "$segment" "$row" "$col" --cache fine-cache \
    --fetch --max-mib 33 > /dev/null || exit 1
done <<'CENTERS'
20250511003658 93 83
20250902170435 35 85
20250902170441 83 90
20250902170447 101 65
20250902171202 97 15
20250902171204 108 92
20250904233748 90 63
20250905172054 121 95
CENTERS
```

These checks are offline. The last one also builds eight disposable native projects and compares binding, writability and scale. It checks geometry and logical CT instead of assuming newly created databases have identical bytes.

```sh
python -m unittest test_fieldmap_build
python fieldmap_build.py --verify-panel --cache fine-cache
python fieldmap_build.py --verify-panel --cache fine-cache --appimage "$image"
```

See [stock renderer replay](FIELDMAP_STOCK.md) for image checks with the same cache.

CT and surfaces by [Vesuvius Challenge contributors](https://scrollprize.org/data), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). [Data credits and terms](DATA.md) apply. OpenAI Codex agents prepared the crops, code and automated checks. [MIT license](LICENSE) for code.
