# Follow a saved edit through three CT volumes

Use the extracted `PHerc0343P-paired.zip` directory. This example follows a small surface edit on a detached papyrus fragment. The center is row **21**, column **70** on segment `20250904233748`. The two candidate December surfaces differ here enough to warrant inspection before accepting a correction.

## Run the example

Keep the original `PHerc0343P` folder untouched. In a terminal, start in the directory containing `paired_start.py`. Tested on Linux x86-64 with CPython 3.14. Installation needs network access unless the packages are already available locally.

```sh
sha256sum --check --quiet SHA256SUMS
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python paired_start.py --output first-review
```

Open **`first-review/review.html`** in a local browser. The example runs offline after installation. It needs no VC3D installation or model weights. Each output folder must be new.

1. Switch between **Before** and **After** at the center plane. All 25 controls moved. The largest change was about **5.45 µm** at the center after 48 recorded push commands and one save in VC3D.
2. On the native XY sections, compare the two December placements against the same underlying pixels. The unedited center coordinates differ by **33.31 µm**. Even the nearest points on the opposing surfaces are **21.39–21.75 µm** away under the tested interpolation rules. Two of the 25 controls exceed the combined warning threshold. All 25 local 13 × 13 × 13 fine CT neighborhoods contain more than one intensity before and after the edit. That check detects uniform data only. The [placement check](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.26.0/PAIRED_GAP.md) explains this distinction.
3. Read `checks.json` for the returned grid hashes and round-trip residual. `source.json` records section provenance. Small numerical residuals show that an edit survives conversion. They cannot identify the correct papyrus layer.

The **`axial.zip`** and **`profile.zip`** files each contain complete returned TIFXYZ grids in global coordinates. Choose the December placement after inspecting the CT. The fine and historical geometry repeats across both packages. Import into the matching full volume only. The project supplied here has a local origin, so global coordinates would be misplaced there.

| Returned grid | Full volume ID | Voxel pitch |
|---|---|---:|
| Fine | `20260304131111` | 2.215 µm |
| Historical | `20250521134555` | 8.64 µm |
| December | `20261223151716` | 8.64 µm |

For the other saved examples, run `python paired_samples.py --output gallery.html`. This reconstructs a local gallery of 12 edits on ten fields using the small image and geometry archive in `results/paired`.

## Try your own correction

Copy the **whole** original `PHerc0343P` folder to `working`. Open `working/PHerc0343P.vcproj` in [the tested VC3D build](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.26.0/FIELD_DESKTOP.md). The pristine project contains the original surface. The example edit is a separate export in `saved.tifxyz`. Select the surface in the working project, adjust it, save, and close VC3D cleanly. Leave locks and journal files alone.

```sh
python paired_review.py PHerc0343P working/surfaces.vcobj \
  --expected 28f4566ae3a48e25f4998fc4a9836b8f4c5d621991e738895804c02ebc5fded1 \
  --output my-review
```

The hash is specific to this untouched starter's `field.json`. A complete, untrimmed 5 × 5 TIFXYZ export can replace the edited store argument. The default refuses a moved rim. After inspecting the surrounding surface, add `--include-rim` to check affected neighboring faces as well. The supplied example uses that option. A passing edit still needs anatomical review.

For another address, plan the fine crop with `python fieldmap_build.py SEGMENT ROW COLUMN`. Save its original field digest before editing. Read the [fine-field instructions](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.26.0/FIELDMAP_QUICK.md#build-another-field) for that step. See [paired CT planning](PAIRED_CT.md) for secondary downloads. The included CT sections apply only at the supplied field identities.

## Reproducibility and terms

The starter checks its pristine project and saved export, then verifies all returned XYZ hashes. In the [complete v2.26.0 checkout](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.26.0), `python paired_kit.py --verify` compares the shipped ZIP against the original project fingerprints and checked-in sources. To repack, use `python paired_kit.py --project EXTRACTED/PHerc0343P --output copy.zip` from that checkout. ZIP compression can vary across systems. Verify member contents with `python paired_kit.py --verify --archive copy.zip`.

The [Vesuvius Challenge and contributors](https://scrollprize.org/data#how-to-cite) supplied the scans and surfaces. Keep the [original credits](DATA.md), source references and processing description with any shared derivatives under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). OpenAI Codex agents cropped the CT, exercised VC3D, transferred the test edits and prepared these checks. Original software and explanatory text are [MIT licensed](LICENSE). A generated review includes image and surface data. Check any personal project data and permissions before sharing it.
