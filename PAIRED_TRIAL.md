# Do the two December placements agree after the same edit?

**They remain separated at both tested centers.** We pushed the fine surface by about 5.45 µm, saved the edit in VC3D and transferred that same revision through both coordinate maps. Both transfers passed the numerical checks. Neither check tells us which placement follows the right sheet.

| PHerc0343P segment and center | Before, µm | After, µm | Fine pixels changed |
|---|---:|---:|---:|
| `20250511003658` (128, 78) | 22.85–22.95 | 22.80–22.99 | 51,962 of 97,344 |
| `20250904233748` (21, 70) | 21.39–21.75 | 21.29–21.85 | 94,101 of 97,344 |

**Nonzero CT can still be flat.** In the masked scan at (128, 78), every central 13 × 13 patch on the three native fine XY cuts is constant at 31. On the original flattened image 37,894 pixels (38.928%) also equal 31. The center offers no local contrast for judging the edit. At (21, 70), the corresponding patches span 55–116. Both complete CT crops have nonzero values throughout.

Each interval bounds the distance from the center control in either placement to the nearest point anywhere on the other complete, clipped surface of that segment. It covers both triangle splits and bilinear interpolation. These are geometric bounds in one December volume. The intervals overlap at each site, so the direction of change is uncertain. Pixel counts compare the original and saved **fine** surfaces at zero offset. Changes can reflect interpolation or movement across a layer.

## Replay from the saved revisions

Use the full [installed checkout](USAGE.md#install). No VC3D installation or CT download is needed. The first command reconstructs the [offline review](results/paired/review.html) from 12 saved revisions at 10 sites, checks coordinate hashes and compares page bytes. The second extracts the sampled images and geometry into a new directory.

```sh
python paired_samples.py --verify
python paired_samples.py --extract paired-saved
```

This **post hoc** calculation reproduces the “After” column from the two saved exports. It uses the same zero-based control address on both full December grids. All 25 controls moved, so the return requires explicit rim checks including adjoining cells.

```sh
python - <<'PY'
import json
from pathlib import Path

import numpy as np
import fieldmap_geometry as geo
from fieldmap_return import compute
from paired_gap import project

doc = json.loads(Path("results/paired/trial.json").read_text())
for seg, case in doc["fields"].items():
    src = Path("paired-saved") / case["id"]
    grids = []
    for mode in ("axial", "profile"):
        out = compute(src, src / "push-48.tifxyz", geo.ROOT,
                      case["field_sha256"], mode, include_rim=True)
        assert all(out[k][1]["xyz_sha256"] == rec["xyz_sha256"]
                   for k, rec in case["routes"][mode]["outputs"].items())
        grids.append(out["december"][0])
    a, b = grids
    mask = np.zeros(a.shape[:2], bool)
    mask[tuple(case["center_rc"])] = True
    ab, ba = (project(x, y, mask)[0] * 8.64 for x, y in ((a, b), (b, a)))
    print(seg, min(ab[0], ba[0]), max(ab[1], ba[1]))
PY
```

## How the two fields were chosen

The geometry distribution, the earlier [48-push starter](FIELDMAP_STOCK.md) and coarse CT data were already available. The [20.93 µm warning](PAIRED_GAP.md) was derived after the initial geometry summaries. We deliberately selected the largest center lower bound on each of the two flagged segments, using geometry alone. Of 59,682 eligible centers, 82 contain a flagged control. These extremes cannot establish typical accuracy.

We fixed both addresses and the 48-pair sequence locally at 14:15 UTC on 26 December 2026, before requesting new fine data at 14:16. Of 112 fine chunks, four in the second field already had verified copies. We reused those and the header and read the other 108. The timestamps are project-local. Prior inspection of these exact sections is unknown. This demonstration provides no blind assessment of sheet identity or ink.

## What the desktop actually did

1. For each address, [build a fresh project](FIELDMAP_BUILD.md) with the [pinned Linux VC3D 54e1f07 AppImage](FIELD_DESKTOP.md#prepare-the-machine-once). We used isolated offline Xvfb sessions and software rendering. On a disposable copy, activate the bound surface, export revision 1 with `validOnly=false` and check every coordinate against the original 5 × 5 grid.
2. Fit the segmentation view with Ctrl+0, enable editing and [aim once](aim_push.py) at local control (2, 2) using the stored XYZ. A buttonless `canvas.drag` and `canvas.get_cursor_volume_point` confirmed zero initial position error. Issue `segmentation.push_pull.start` with `{"direction":"push","alpha":false}` and immediately send `segmentation.push_pull.stop` with `{}`. Require both replies. Repeat for **48 pairs total**, waiting 100 ms between completed pairs, without retargeting or retrying an uncertain command.
3. Save once, disable editing, switch away, reopen and export untrimmed revision 2. Close VC3D before reading a store. Both first attempts completed. The push sequences took 6.226 and 6.216 seconds including waits and communication. These were discrete commands. Desktop scheduling may change a repeat run.

The [trial record](results/paired/trial.json) gives the original and edited XYZ hashes, timing, movement and both routes. Closed stores matched reopened exports exactly. Both routes refused rim movement by default. After explicit rim checks, the store and export agreed in all three frames. A second inverse calculation using Newton iteration reproduced the stored grids. The largest cycle discrepancy was 0.002072 fine voxel, below the preset 0.003 limit. The edited stores and session logs remain private.

## Recheck the fine CT

The [fine receipt](results/paired/fine-sources.json) pins the level-zero [2.215 µm source](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/volumes/20260304131111-2.215um-0.4m-111keV-masked.zarr/0/.zarray). For an offline check of these two fields only, run the following with a populated cache. To authorize up to **234,881,265 bytes** of public payloads from an empty cache, replace `reader.verify` with `reader.fetch`.

```sh
python - <<'PY'
import json
from pathlib import Path
from fine_reader import Reader

p = json.loads(Path("results/paired/fine-sources.json").read_text())
reader = Reader("fine-cache", pins=p["sha256"], budget=234881265, workers=1)
if reader.verify(p["plan"]["boxes"]) != p:
    raise ValueError("Fine CT receipt mismatch")
print("Verified 112 chunks and the header")
PY
```

With that cache, build the two fields offline. Add `--appimage "$image"` to either command for an editable project. Use fresh output folders and preserve originals.

```sh
python fieldmap_build.py 20250511003658 128 78 --cache fine-cache --output first
python fieldmap_build.py 20250904233748 21 70 --cache fine-cache --output second
```

To repeat the [stock rendering](FINE_NATIVE.md#render-directly), set `field=first` and change `--segmentation` to `paired-saved/20250511003658-128-78/local.tifxyz`, then to the adjacent `push-48.tifxyz`. Repeat with `field=second` and `paired-saved/20250904233748-21-70`. Use a new output per render. Keep the 312 × 312 linear crop at (0, 0) and compare plane 2 of 0–4. Each stock store and corresponding export gave identical pixels on all five planes. The Python viewer differed from stock by one gray level at 19 of 389,376 zero-offset pixels across the four images. The before/after changed-pixel totals agreed. A separate eight-corner interpolation matched the viewer at every zero-offset pixel.

[Data credits](DATA.md) apply. CT and surfaces by the Vesuvius Challenge and contributors under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). OpenAI Codex agents cropped the data, performed the scripted edits and ran these checks. [Original code is MIT licensed](LICENSE). Villa retains its own license.
