# Six PHerc0814 grids on the level-0 layer canvas

[Download the six TIFXYZ directories](results/pitch/grids.zip) · [Verification record](results/pitch/grids.json) · [Source files and SHA-256 pins](results/pitch/sources.json)

Extract the ZIP, then open the desired `.tifxyz` directory against **PHerc0814 December volume `20261223201937`**, with a level-0 voxel pitch of 9.362 µm. Keep each directory's three coordinate TIFFs and `meta.json` together. The ZIP contains geometry and documentation only. The scan is available separately from the [Vesuvius Challenge](https://scrollprize.org/data).

These copies retain every coordinate from the [selected smooth transfer](results/selected/PHerc0814-on-20261223201937.zip). They give each grid a new UUID and set both metadata scale values to **0.05**, so one control interval spans 20 output pixels. This places the output on the UV canvas of the corresponding fine surface layers at level 0. Use the [original archive](results/selected/PHerc0814-on-20261223201937.zip) to keep the earlier pixel addresses. The existing [46527 control](results/replica/PHerc0814-46527.zip) uses its separate pooled canvas and is excluded here.

| Segment | Stored rows × columns | Level-0 rows × columns | Valid vertices |
|---|---:|---:|---:|
| 20250928235954 | 117 × 174 | 2,340 × 3,480 | 13,235 |
| 20260225160055 | 128 × 127 | 2,560 × 2,540 | 8,891 |
| 20260226110425 | 115 × 186 | 2,300 × 3,720 | 13,206 |
| 20260226113324 | 116 × 192 | 2,320 × 3,840 | 13,634 |
| 20260226121302 | 118 × 192 | 2,360 × 3,840 | 13,742 |
| 20260226123353 | 91 × 217 | 1,820 × 4,340 | 13,711 |

## Coordinates and phase

Each TIFF stores one float32 component of the surface in December XYZ voxels. The missing marker is `(-1, -1, -1)`. The scale changes the sampling of this fixed lattice. Keep the XYZ values in their original units. The level-0 canvas derives from the dimensions of the **surface layers** on fine volume `20260309142202`. The geometry came through the corresponding historical t2 grids on volume `20250804134230` and the selected December transfer. See the [study plan](results/pitch/plan.json) for the 128 × 128 sites and [source checks](pitch_study.py) for the fine-to-historical correspondence.

The common scale preserves integer indexing on the fine canvas. It differs from targeting precisely 9.596 µm by estimating an individual scale per axis with [pitch.py](pitch.py). For these six level-0 copies, the axis medians inferred from control edges range from 9.376 to 9.474 µm. Physical spacing can vary within a grid.

Use zero-based indices on each axis. The study and the default native raster have different sample centers.

| Convention | Stored control coordinate for output index `i` |
|---|---|
| Villa `fullRaster` | `i × 0.05` |
| Study position | `(i + 0.5) × 0.05` |

Thus the study's first position is 0.025 control intervals farther along each axis, or **half an output pixel**. To remap an index `i` from the original selected grid at the same sampling convention, compute `(i + p) × old_scale / 0.05 − p`, with `p = 0` for the default native convention or `p = 0.5` for the study. Retain fractional positions until resampling. An XYZ value can be sampled only where a complete four-corner cell covers the point. This leaves gaps and typically a narrow missing strip along the bottom and right edges. Verify sheet identity and local support before interpretation.

For example, the first selected site on segment `20250928235954` begins at row 256, column 1792. With the [compiled native bridge](PITCH_VILLA.md), the following commands save XYZ positions at both phases.

```sh
python -m zipfile -e results/pitch/grids.zip level0-example
grid=level0-example/PHerc0814-20250928235954-level0-on-20261223201937.tifxyz
python pitch_villa.py "$PITCH_VILLA_BINARY" raster "$grid" 256 1792 128 128 integer.npy
python pitch_villa.py "$PITCH_VILLA_BINARY" raster "$grid" 12.825 89.625 128 128 centered.npy --step-rc 0.05 0.05
```

## Offline verification

The [builder](pitch_grids.py) checks all source file digests and coordinate arrays, recomputes bounds over valid points, and permits only the expected five metadata keys. The original bounds, format and type remain valid. The ZIP includes the project's `DATA.md`, a usage note, and a manifest with per-file hashes, source and target identifiers, selected origins, layer paths, canvas sizes and coordinate formulas.

The native test reads every vertex and validity flag, checks scale, UUID and full canvas dimensions, then samples both phases at all 18 sites. Each phase comprises **294,912 positions**. Native linear XYZ and independent float64 interpolation agreed within 0.000944 voxel. When comparing the two different phases, site medians ranged from 0.680 to 0.721 voxel. These figures check indexing and interpolation. They do not establish registration accuracy.

From the repository root, run the following commands in the project Python environment. The first checks compare the download with a deterministic rebuild using only the files in this checkout. The optional final command also checks the native readout when the bridge is installed.

```sh
python pitch_grids.py verify
python -m unittest -v test_pitch_grids
python pitch_grids.py pack --output rebuilt-grids.zip
python pitch_grids.py verify --reader "$PITCH_VILLA_BINARY"
```

The [published receipt](results/pitch/grids.json) includes the ZIP's byte count and SHA-256 digest. To check a rebuild on another platform, use `verify --archive rebuilt-grids.zip`. Add `--reader` with the local bridge path and `--receipt new-report.json` to record its own native comparison. Use fresh output paths.

Credit for the original scans and segmentations belongs to the Vesuvius Challenge contributors. Keep [DATA.md](DATA.md) and the change notice with any redistribution under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). OpenAI Codex agents performed this independent work and its automated checks without human verification.
