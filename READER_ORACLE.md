# Check every depth sample against raw CT

[The offline check](reader_oracle.py) reconstructed **13,281,177 of 13,281,177 CT bytes** across 632,437 supported pixels in [six reader fields](results/reader/index.json). It reproduced the full support mask, including 6,539 gaps in the edge crop. All gaps have missing XYZ and zero-filled CT. [The receipt](results/reader/oracle.json) reports each field separately.

The check starts from the released December TIFXYZ grids and the original level-0 CT chunks. It shares the integer voxel decoder and box reader in [ct.py](ct.py). It implements the geometry, depth convention and interpolation separately from the renderer, without the viewer, detector, labels or SciPy sampling. This tests whether the stored rays follow the specified coordinates. The comparison cannot establish the physical accuracy of the registration, sheet identity or scanner calibration.

## Numerical checks

1. Evaluate each surface at control coordinates `((row + 0.5) / 5, (column + 0.5) / 5)` using integer tenths for the fractional weights. Require four valid corners with no edge longer than eight CT voxels. Form a unit normal from the row tangent crossed with the column tangent. Use one-sided differences beside a gap and reject unusable tangents. The halo extends one pixel beyond each field.
2. For plane `k`, use the center of [the four source layers](CROSS_MODEL.md) from `13 + 4k` through `16 + 4k` relative to layer 54. This places the sample `(4k − 39.5) × 2.399` µm along the signed normal, in units of 9.362 µm per December voxel. Plane 10 is **+1.1995 µm** from the mesh. The reader XYZ arrays store mesh positions. The CT is sampled at each plane center, with no four-sample intensity averaging in the December volume.
3. Interpolate from eight raw neighbors in float64. Convert to float32 and round to the nearest even integer at ties. Omitting the float32 conversion changed 39 values. The archived float32 XYZ components agreed to within half a float32 spacing, at most 0.000244140625 voxel. In 3,012 components the direct calculation and archive chose opposite neighbors at an exact midpoint. No other discrepancies occurred.
4. As controls, reversing the normal changed 12,512,183 of 12,648,740 samples in planes 0–19. Reversing plane 20 would leave the original signed interval, so the check excludes it from this control. Sampling the mesh itself changed 573,414 of 632,437 values compared with plane 10.

## Reproduce offline

Use the repository dependencies and point `SCROLL_CACHE` to the CT cache from the continuous renders and the edge crop. The script verifies the original [study receipts](results/continuous/reports.json), edge chunk list, reader archives and grid digests. It rejects any request beyond the recorded chunks and stops on a missing cache entry. Synthetic tests need no cache.

```sh
export SCROLL_CACHE=/absolute/path/to/ct-cache
python -m unittest -v test_reader_oracle
python reader_oracle.py --verify
```

For an empty cache, first review [data terms and credits](DATA.md). The following **optional online step** downloads the six recorded CT footprints, including their render margins. Run it from the repository root with the same cache setting, then repeat the offline check.

```sh
python - <<'PY'
from pathlib import Path
import json
from ct import Volume

reports = json.loads(Path("results/continuous/reports.json").read_text())
fields = json.loads(Path("results/reader/index.json").read_text())
for field in fields:
    key = field["id"]
    ledger = field if key == "46527-edge" else reports[key]["inputs"]
    vol = Volume(field["sample"], field["volume"])
    for chunk in ledger["chunks_zyx"]:
        vol.chunk(tuple(chunk))
PY
```
