# Review two edits together in VC3D

Extract `PHerc0211-review.zip` to a new writable folder. It contains two complete surfaces on the **same** PHerc0211 scan. Use `exports/` to compare their coordinates offline. The project points to the public scan and contains **no CT**. Viewing CT requires streaming from the Vesuvius Challenge or a suitable cache. Loading the project can use bandwidth and disk space.

## Open a working copy

1. Before opening the project, run `sha256sum --check --quiet SHA256SUMS` in the extracted folder on Linux. Preserve an untouched copy. VC3D can rewrite the project view on exit and record user and machine details when you edit.
2. In VC3D, choose **File → Open Project** and open `PHerc0211.vcproj`. Keep `surfaces.vcobj` beside it. We tested the Linux build `54e1f07-2026-12-25`.
3. In **Volume Package**, select `20261028201525-smooth-on-20261223201402` for the original transferred surface. The second surface adds `-field-52d767f814af` to that name. Select it to review both test pushes together. With the main view focused, `]` cycles surfaces and **Ctrl+0** fits the view.

The two edits are small enough to miss at full scale. The table uses zero-based control addresses, **not** CT pixels. Look up the matching `parent_rc` in `join.json` for each exact before and after XYZ position in level-zero voxels.

| Visit | Parent row | Parent column | Changed controls | Changed on field rim |
|---|---:|---:|---:|---:|
| 09-locator | 16 | 294 | 59 | 15 |
| 10-locator | 10 | 251 | 77 | 28 |

## Check every exported position offline

The two folders in `exports/` are untrimmed **desktop exports**. The parent and joined grids each have 86 rows, 300 columns, 22,420 valid controls and 3,380 holes. Their scale is `[0.05, 0.05]`. For a numerical comparison run this in the extracted folder with Python, NumPy, tifffile and imagecodecs installed. Use normal Python settings with assertions enabled.

```bash
python - <<'PY'
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import tifffile

j = json.loads(Path("join.json").read_bytes())
def load(prefix):
    path = Path("exports") / j[prefix + "directory"]
    a = np.stack([tifffile.imread(path / (axis + ".tif")) for axis in "xyz"], -1)
    assert a.shape == (86, 300, 3) and a.dtype == np.float32
    assert sha256(a.astype("<f4").tobytes()).hexdigest() == j[prefix + "xyz_sha256"]
    return a

before, after = load("parent_"), load("")
expected = before.copy()
for row in j["edits"]:
    rc = tuple(row["parent_rc"])
    assert before[rc].tolist() == row["before_xyz"]
    assert after[rc].tolist() == row["after_xyz"]
    expected[rc] = row["after_xyz"]
assert expected.tobytes() == after.tobytes()
assert np.any(before != after, axis=-1).sum() == len(j["edits"]) == 136
assert np.all(before == -1, axis=-1).sum() == np.all(after == -1, axis=-1).sum() == 3380
print("Both grid hashes and all 136 changes match.")
PY
```

The hashes cover row-major little-endian float32 XYZ triples, including the holes. The desktop assigns its own object UUIDs and encodes its own TIFF files. Compare decoded coordinates when checking another export. `manifest.json` documents the original transfer. `returned-grid.json` records the joined grid. `desktop.json` records what the desktop actually opened and exported.

## Rebuild from the two separate visits

Use the companion `PHerc0211-join.zip` for the local CT and separate brush exports. For a fresh native project, run from a full checkout with its Python dependencies and the `remote_store` tool built as in `PROJECT_BUILD.md`. Set `tools` to the absolute directory containing that executable. Choose new output directories. The rim checks are intentional here because both strokes touched the field boundary.

```bash
python -m zipfile -e results/aim/PHerc0211-join.zip ../visits
python field_return.py ../visits/09-locator ../visits/09-locator/brush.tifxyz ../visit09 --include-rim
python field_return.py ../visits/10-locator ../visits/10-locator/brush.tifxyz ../visit10 --include-rim
python remote_project.py PHerc0211 ../review --binary "$tools/remote_store" \
  --part ../visits/09-locator ../visit09 ../visits/09-locator/brush.tifxyz \
  --part ../visits/10-locator ../visit10 ../visits/10-locator/brush.tifxyz
```

Expect two surfaces and 44,840 valid controls in `../review/kit/`. Compare the joined XYZ digest in `../review/returned-grid.json` with the copy in this release. New native stores can have different identifiers, timestamps and file hashes.

The desktop test ran with network access disabled and previously cached volume metadata. A first launch with the full cached catalog hit the test harness’s memory limit before listing. A fresh session without the catalog listed both surfaces as bound and writable, activated each, and exported both with trimming disabled. The object store was byte-identical after closing. This verifies geometry and binding. It does not test a fresh CT stream, confirm that the edits follow the papyrus, or establish a reading.

The Vesuvius Challenge and contributors supplied segment `20261028201525` and scan `20261223201402` at 9.362 µm per voxel. The transferred geometry, two automated brush edits and derived research data are CC BY-NC 4.0. See [data credits](DATA.md) and the [MIT license](LICENSE) for original code and text. OpenAI Codex agents produced and checked this example.
