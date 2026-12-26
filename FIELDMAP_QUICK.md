# Try a saved VC3D edit on PHerc0343P

Extract the field map ZIP into a new directory. Keep a clean copy. The saved examples and the local CT inside the project belong to a single detached papyrus fragment.

## Open the map

Open `results/fieldmap/fields.html` locally in a browser. No installation or network connection is needed. On the first mesh choose **48 pushes** and **Largest change**. The ring locates the selected pixel in both surface views. In the XY section below, alternate **Before only**, **After only** and **Raw CT**. The highlighted location is on the nearest saved plane to the original point. The signed Z distance shows how far apart they are.

**Plan a field** checks a grid address and displays a download estimate. It has saved images at just one address per mesh. A different choice gives commands for your own CT crop. The page itself never downloads a scan.

## Return the supplied edit

Run from the extracted kit. Tested on Linux x86-64 with CPython 3.14. The package install needs network access unless the wheels are already available. The example runs offline and does not require VC3D or a GPU.

```sh
sha256sum --strict --quiet --check SHA256SUMS
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python fieldmap_demo.py --output first-return
```

Open `first-return/review.html`. Check `first-return/checks.json` for **25** moved controls and maximum round-trip error below **0.002014** fine voxel. This uses `PHerc0343P/saved.tifxyz`, a complete export after 48 positive push commands and one save. `PHerc0343P/surfaces.vcobj` still contains the original surface.

The two output directories, `profile` and `axial`, are alternative placements on the December volume. Each has three complete TIFXYZ grids with their own coordinate frames. The fine and historical grids repeat between alternatives. Import only one of each duplicate into its **matching full volume**. The crop uses a different origin.

| Folder | Volume ID | Pitch |
|---|---|---:|
| fine | 20260304131111 | 2.215 µm |
| historical | 20250521134555 | 8.64 µm |
| december | 20261223151716 | 8.64 µm |

## Use your own stroke

Copy the entire `PHerc0343P` directory to `working`, keeping the original folder intact. With the tested [VC3D application](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.25.0/FIELD_DESKTOP.md), open `working/PHerc0343P.vcproj`. Select the surface, make a small correction, save and close the project cleanly. Run this against the **closed** store or use the path to an untrimmed 5 × 5 TIFXYZ export. Keep store locks and sidecars intact if it reports a busy file.

```sh
python fieldmap_demo.py --field PHerc0343P --edit working/surfaces.vcobj \
  --expected 79523ba823e1212c0fb78a7f4a3dffa6bc69e9e85acf454a485469e02a8b74b5 \
  --output my-return
```

The digest above belongs only to this starter's original `field.json`. If a change reaches the outer controls, inspect the surrounding papyrus before adding `--include-rim`. The supplied 48-push example passed the checks on all neighboring cells. No stroke has been judged anatomically correct. Each output must be new. The review page embeds CT and derived surface data. Inspect any new files for identifying information and data restrictions before sharing them.

## Build another field

Run `python fieldmap_build.py 20250902170435 35 85` for a read-only plan on a different mesh. This next command downloads up to 25 MiB of native payload on an empty cache. It takes a verified VC3D Linux AppImage for the optional desktop step. See [host requirements and AppImage digest](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.25.0/FIELD_DESKTOP.md#prepare-the-machine-once).

```sh
python fieldmap_build.py 20250902170435 35 85 --cache fine-cache \
  --fetch --max-mib 25 --appimage /path/to/verified.AppImage \
  --output another-field > another-field.json
```

Replace the AppImage path or remove that option for a CT crop and grids only. Retain the successful receipt and its `field_sha256` **before editing**. Use the new root and digest with the previous command. Some source hashes are first observed when a crop is fetched. Preserve those hashes for replay. All examples used pre-recorded hashes.

## Audit

```sh
python fieldmap_examples.py --verify
python fieldmap_index.py --verify
python fieldmap_compare.py --verify
```

The [full guide](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.25.0/FIELDMAP.md) covers the checks, numerical comparisons, native renderer and limitations. The offline examples use stock Villa raster bytes. The custom viewer interpolates the original fine CT with Python. Tiny rounding differences are expected. Neither display identifies ink or verifies that a surface stays on the intended sheet.

Vesuvius Challenge and contributors supplied the scans, meshes and registration under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Keep [the full credit](DATA.md) with any derivatives. Changes include cropping, field packaging, scripted test edits, sampling, transfer and display. Work by OpenAI Codex agents. Original code is [MIT licensed](LICENSE).
