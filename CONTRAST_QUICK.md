# Check local contrast before editing a field

Extract `PHerc0343P-contrast.zip` and open **`compare.html`** in a browser. The two preloaded edits work offline without installing anything. Both are on the PHerc0343P fragment, segment `20250511003658`, column 78.

1. Start at **row 128**. The center and eight other controls sit in cubes of constant fine CT. Compare the before and after images. The center moved 5.45 µm, but trilinear interpolation of the original CT at that point still gives **31**. Other parts of this very same field do change.
2. Choose **row 131** in the selector. All 25 cubes contain variation. After the same sequence of 48 VC3D push commands and one save, the center sample changed from **123.46 to 141.56**. Examine the XY sections at different depths. Two placement warnings remain.
3. Switch between **Axial** and **Profile** on the December section before using either return package. Small numerical residuals check coordinate conversion. Neither variation nor a small residual establishes sheet identity. These edits are tests, with no claim of improved placement or recovered writing.

The two centers are 484.5 µm apart. They share ten original controls. Moving to a neighboring field helps when choosing where to practice or inspect a surface. It cannot recover the missing variation at row 128. The [field browser and methods](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.27.0/CONTRAST.md) cover the 82 overlapping fields searched here.

## Replay an edit offline

Start in the folder containing this file. The following commands use Linux x86-64 with CPython 3.14. Installing packages needs network access unless you have a local copy. The review itself uses the included data.

```sh
sha256sum --check --quiet SHA256SUMS
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python contrast_edit.py 128 --output flat
python contrast_edit.py 131 --output nearby
```

Open `nearby/review.html` or `flat/review.html`. Each run verifies the original project, saved export, both surface images and all returned XYZ hashes. Read `checks.json` for the measurements and `source.json` for the coarse CT provenance. Each output folder must be new.

## Try your own edit

Copy the **whole** `row-131` folder to `working`. Keep both originals intact. Open `working/PHerc0343P.vcproj` with [the tested VC3D build](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.27.0/FIELD_DESKTOP.md). Select the surface, make a small change, save and close VC3D cleanly. Leave any locks or journal files alone. The project starts on the original surface. The separate `saved.tifxyz` is the recorded example.

```sh
python contrast_edit.py 131 working/surfaces.vcobj --output my-review
```

A complete untrimmed 5 × 5 TIFXYZ export may replace the closed store. When using a copy of `row-128`, change the argument to `128`. Movement of the outer controls can introduce a seam. Inspect those changes before explicitly adding `--include-rim`. The command checks surface and volume identity, signs of active writes, store consistency and a four-voxel displacement limit. From an export or a store alone it cannot check a working copy’s CT or project settings. Close VC3D before using the store. Check the resulting surface before further use.

Both `axial.zip` and `profile.zip` contain three complete TIFXYZ grids in **full-volume** coordinates. Use one package at a time, with the corresponding full scans at level zero. They repeat the fine (`20260304131111`) and historical (`20250521134555`) grids and offer different placements in December (`20261223151716`). Never load global coordinates into the local crop.

## Verification and credits

In the [complete checkout](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.27.0), run `python contrast_kit.py --verify`. To rebuild the archive use `python contrast_kit.py --repack EXTRACTED_FOLDER --output copy.zip` and check its contents with `python contrast_kit.py --verify --archive copy.zip`.

The [Vesuvius Challenge and contributors](https://scrollprize.org/data#how-to-cite) supplied the CT and meshes. Keep the [source credits](DATA.md), references, terms and description of changes with derivatives under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). OpenAI Codex agents selected the crops, exercised VC3D, transferred the edits and prepared these checks. Original software and explanatory text are [MIT licensed](LICENSE). Review any personal data and permissions before sharing your own work.
