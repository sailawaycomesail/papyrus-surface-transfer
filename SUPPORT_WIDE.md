# Check all sixteen saved edits against the native source blocks

**The two crops in a paired render can agree and still leave other edits untested.** Six of the sixteen real VC3D saves lacked a usable shifted reference under the [original study rules](SUPPORT_STUDY.md). This secondary check uses the original 148 native blocks to evaluate all sixteen, including both blocked recoveries. It excludes the synthetic translations.

One example is segment `20250904233748`, field center (44, 82). On the directed edit at +51.84 µm, raster row 35 and column 234, the original render gave **0**. The extended native render and the independent calculation both gave **182**. This was the largest absolute discrepancy in the added comparisons, selected after measurement.

## What changed

Each stack has five 312 × 312 planes. “Outside” means beyond an outermost voxel center of the **original** crop on at least one axis. These positions are still inside the original source blocks. The table compares native bytes with the same independent SciPy reference at each location. Every sample counts, including zeros, flat regions and unchanged values.

| Native render | Edits | Outside samples | Unequal | Error ≥ 2 | Largest error |
|---|---:|---:|---:|---:|---:|
| Original, all edits | 16 | 7,463 | 7,427 | 7,334 | 182 |
| Original, blocked subset | 2 | 154 | 154 | 148 | 71 |
| Original, eligible pairs | 14 | 7,309 | 7,273 | 7,186 | 182 |
| After the support check, same pairs | 14 | 7,309 | 0 | 0 | 0 |

Only 1,718 of the 7,463 original outside bytes were zero. A nonzero value cannot establish full support. The six unchanged plans reuse their original render. The eight extended plans use additional voxels from the same source blocks. On the **6,806,771 inside samples** of those fourteen pairs, the count of one-level differences rose from 291 to 295. None differed by more than one. No claim of bit-identical rendering follows from the outside result.

The blocked cases were the directed edit on `20250902171204` (5 outside samples) and the center edit on `20250904233748` (149). Reframing would change at least one float32 control. We rendered their original tight crops for diagnosis only. Neither has an extended result. The independent reference uses the original saved coordinates and does not override either refusal.

## Inspect the released arrays

Use the [project environment](USAGE.md#install) from a complete checkout. The following commands are offline.

```sh
python support_wide.py --verify
python -m unittest -v test_support_wide
```

The first checks input pins, geometry, original support masks and pixel comparisons from the bundled arrays. To inspect the example directly, run this at the checkout root.

```python
import json
from pathlib import Path
import numpy as np

root = Path("results/support")
rows = json.loads((root / "wide.json").read_bytes())["rows"]
row = next(r for r in rows
           if r["segment"] == "20250904233748" and r["mode"] == "directed")
i, ids = row["reference_index"], row["native_index"]
pixel = (4, 35, 234)
with np.load(root / "wide.npz", allow_pickle=False) as arrays:
    assert arrays["outside"][i][pixel]
    for name, index in [("extra_tight", ids["extra_tight"]),
                        ("extra_extended", ids["extra_extended"]),
                        ("reference", i)]:
        print(name, arrays[name][index][pixel])
```

[wide.json](results/support/wide.json) identifies each zero-based index, segment, center, edit type and recovery decision. [wide.npz](results/support/wide.npz) contains unsigned bytes except for the Boolean mask. Axes are edit, plane, row, column. Plane order in µm is −51.84, −25.92, 0, +25.92, +51.84.

* `reference` and `outside` have 16 stacks in trial order, center (`saved`) then directed.
* `extra_tight` holds six additional original renders. `extra_extended` holds the two new extensions. The other four consist of two unchanged and two blocked edits.
* A `native_index.stacks` entry points into the earlier [stacks.npz](results/support/stacks.npz) for the ten real edits with shifted comparisons. Read the `tight` and `extended` arrays there. A null `recovered` record in the table means there is no supported result. Empty subsets have a null maximum.

## Rebuild from the source

With the [trial cache](SUPPORT_TRIAL.md) already present, the first command recomputes all sixteen references. The other two require the [pinned Linux AppImage](FIELD_DESKTOP.md). They additionally rebuild the projects and return checks, then run the eight supplemental native renders in isolated working directories. Substitute the actual AppImage path. These commands make no downloads.

```sh
python support_wide.py --verify --cache fine-cache
python support_wide.py --verify --cache fine-cache --appimage /path/to/VC3D.AppImage
python support_wide.py --rebuild new-wide --cache fine-cache --appimage /path/to/VC3D.AppImage
```

The output directory must be new. The main study's previously measured native stacks are hash-checked and reused here. See [the original workflow](SUPPORT_STUDY.md) to regenerate those. The checks exercise recorded saved geometry without repeating the interactive gestures.

## How independent is the check?

This follow-up was designed after the original study. Its reference comes from the **same acquisition and saved geometry** and uses a separate interpolation implementation. The samples were deliberately selected to exercise the crop boundaries. They cannot estimate a general failure rate or establish physical accuracy, sheet identity or ink.

1. Assemble the complete uncompressed 128³ level-zero blocks for each field from the [pinned ledger](results/support/trial/objects.json). The largest assembly has 24 blocks, or 48 MiB of uint8 values. Neither a shifted project nor extra server data supplies the reference.
2. Add the original absolute origin to the exported float32 XYZ controls in float64. Use [the documented phase, tangents and signed offsets](SUPPORT_PLAN.md). Evaluate bilinear positions and interpolated vertex normals with SciPy, then renormalize the normals. No translation into another local float32 frame is required.
3. For every absolute ray endpoint, require the complete 2 × 2 × 2 native stencil. Interpolate linearly in ZYX with float64 output and round once to the nearest byte, ties to even. Missing input is an error. No voxel is invented to complete a stencil.
4. Compare tight and available recovered native bytes against that calculation at the same raster index. Keep the original support partition fixed. The model is a numerical cross-check of these sampling conventions. It does not instrument native file reads or resolve which anatomy the edit should follow.

The [Vesuvius Challenge and contributors](https://scrollprize.org/data) supplied PHerc0343P scan `20260304131111` and the surface data under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Retain [DATA.md](DATA.md). OpenAI Codex agents ran the automated edits and prepared the code, data checks and text. Original code is MIT licensed.
