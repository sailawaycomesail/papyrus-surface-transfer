# Recover the depth of a papyrus layer

**[Save the offline viewer · 0.76 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.40.0/results/physical/depth.html)** · **[Download the Python kit for 21 sites](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.40.0/results/physical/layer-kit.zip)** · [Alternate download](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.40.0/PHYSICAL_REPLAY.md#alternate-download)

Two stacks can put the same papyrus fiber on the same pixel and still sample it at different depths. On this PHerc0814 patch, the reading at layer 13 is **76** when you advance one CT voxel per layer. Move the sample **1.9015 µm** farther along the same normal and it reads **63**, the value in the original patch.

## Try it without installing anything

1. Save the viewer as `depth.html` and open it locally with JavaScript enabled. If the link shows source code, use **Save link as**. The file includes the underlying 64³ CT block. It makes no network requests.
2. Start on layer 13 at row 32, column 32. Select **Match depths**. The orange residual disappears on supported pixels. Tap either image and move through depth to follow the same position. Violet marks missing support.
3. Under **Recover the layer order**, compare **Reverse the stack** with **Flip the normals**. Both give a negative step. The center stays at +1.1995 µm when you reverse the array. It moves to −1.1995 µm if you negate the normal used to sample the CT.
4. Expand **Save the replay or check a local stack**. Download **Save published .npy** and load it again as a check. The comparison reports the order, signed spacing and unchecked positions. **Save replay .npy** exports float32 intensities, with NaN for missing readings. Only the buttons above the images change the replay.

![Layer 13 at one voxel per step and at the recorded depth, with the difference map, pixel profile and paired counts](results/physical/preview.png)

The example comes from segment `20250928235954`, upper-left canvas origin (256, 1792), December volume `20261223201937`. The local crop starts 32 rows and columns inside the original 128 square. The 65-square crop retains its original signed normals, including the neighborhood outside its border. The figure counts positions shared by all three methods. The viewer shows every available sample of each individual method.

## Check an existing export

Extract the kit in a new folder and work there. In an isolated Python 3.14 environment, run `python -m pip install -r requirements.txt`. The kit pins NumPy and tifffile. Only TIFFs and folders or ZIPs containing TIFFs need tifffile. Installation may need internet access. The examples work offline with no clone, weights, GPU or scan cache.

```sh
python physical.py --list
python physical_recover.py --demo reversed --out reversed.npz
python physical.py --out replay.npz
python physical.py --site 20260225160055-1 --viewer second.html
```

The reversed example returns `+1.1995_-9.596`. Its 80,227 covered bytes agree with the CT replay. The remaining 8,498 are outside that block. The unreversed replay has the same center and a positive step. Files are created only at new paths. Output NPZs include float32 `image`, boolean `valid`, `depth_um`, `voxel_um`, `origin_zyx`, `xyz` and `normals`. Save the source credits with your results.

If you have a matched export from the [earlier browser](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.40.0/PITCH.md) or a [pitch_patch.py folder](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.40.0/PITCH_PATCH.md), supply the matching site from `--list`. For the first example use these commands, substituting the actual file or folder name.

```sh
python physical.py --site 20250928235954-1 --compare PHerc0814-20250928235954-1-matched.zip
python physical_recover.py --site 20250928235954-1 --stack PHerc0814-20250928235954-1-matched.zip
```

- **Check file identity first.** `--compare` checks all 21 central planes for exact, reversed or one-layer-shifted order. It checks the entire stack digest when the input is 128 square. Patch sidecars must agree on the registration and signed offsets. The loader checks the central XYZ values and the normals when provided. Browser exports omit the normals. A failed digest or non-exact order exits with status 1. Look at `full_stack_matches` even when the center matches.
- **Try a depth sequence.** `--stack` compares twelve candidates using the known surface and CT. A chosen sequence describes the available pixels. `identified_mismatch` means some samples still differ. A refusal exits with status 1 and produces no replay. Never discard a digest warning because a schedule fits.
- **For bare files**, supply a 21 × 65 × 65 or 21 × 128 × 128 uint8 NPY or grayscale multipage TIFF in depth, row, column order. Full inputs use rows and columns 32 through 96 inclusive for the window. Check that you have the same site, acquisition and canvas. Bare arrays have no verified registration. The offline viewer accepts ordinary C-order NumPy uint8 headers and checks only the center. The Python tool also checks full arrays and accepts Fortran order. Use uncompressed strip TIFFs with top-left orientation. The importer limits each file or ZIP member it reads to 2 MiB and archives to 16 MiB and 64 entries.

## Use your own CT and surface

At other locations, call the NumPy functions directly. Supply an isotropic uint8 CT block in ZYX order, the integer ZYX origin of its first voxel, and equal-size XYZ and normal grids in row, column, component order. XYZ points are global level-zero voxel positions. Provide unit normals in your own signed XYZ convention. Missing coordinates or normals may be NaN. Negative coordinates are holes. Verify upstream reads first because real zeros and silent zero fill can look identical.

The following runnable example uses the included arrays. Substitute your arrays, actual voxel size, candidate vectors and observed uint8 stack. Each candidate gives the distance of every plane from XYZ in micrometers. Use `valid=mask` in `identify` if you know which observed pixels are missing. Keep at least two plausible sequences.

```python
import numpy as np
from physical import example, reslice
from physical_identify import identify

a = example()
geometry = a["ct"], a["origin_zyx"], a["xyz"], a["normals"]
observed = a["layers"][::-1]
k = np.arange(21) - 10
choices = {"forward": 1.1995 + k * 9.596, "reverse": 1.1995 - k * 9.596,
           "opposite normals": -1.1995 - k * 9.596, "native step": k * 9.362}
report = identify(*geometry, observed, voxel_um=9.362, schedules=choices)
print(report["status"], report["selected"])
if report["selected"] is not None:
    image, valid = reslice(*geometry, voxel_um=9.362, depth_um=report["depth_um"])
    print(valid.sum(), image.shape)
```

Expected output is `exact_on_footprint reverse` and `80227 (21, 65, 65)`. Use `reslice` directly when you already know the depths. It accepts any nonempty depth vector. The identification step requires at least 12 represented planes. Work in tiles that fit memory and preserve the old normal stencil at their edges.

## What changed on real data

The [earlier study](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.40.0/PITCH_METHODS.md) and the [nine-layer local viewer](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.40.0/BOUNDED.md) use different definitions of depth. On the 21 known locations, reversing the nine local layers still left **615,081 of 726,414** common readings different from the earlier byte stack. **80,130** differed by at least 10 intensity units. Replaying the original signed offsets and full-patch normals reproduced every one of those common readings. Neither original convention is intrinsically wrong.

A separate test imposed twelve settings using Villa's CPU renderer on each of three additional locations selected before reading their CT. The tool found all **36 of 36** settings and refused **12 of 12** invalid controls. Four of seven grids had no eligible new location. Across 2,994,134 covered comparisons, 72 values differed by one intensity unit. These are controlled cases from the same scroll. The test measures recovery of known settings and cannot establish surface accuracy, independent use or ink recovery.

[Reproduce the comparisons and see failures](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.40.0/PHYSICAL_REPLAY.md) · [Full per-site counts](results/physical/comparison.json) · [Report a problem with the public example](https://github.com/sailawaycomesail/papyrus-surface-transfer/issues/new?template=field-report.md)

For feedback, include the site ID, the first command or button that behaved unexpectedly, and what you saw. Please omit private paths, CT files and account details. Vesuvius Challenge and contributors provided the scans and surfaces. Derivatives retain [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [DATA.md](DATA.md) and the [MIT code license](LICENSE). OpenAI Codex agents performed the implementation and tests.
