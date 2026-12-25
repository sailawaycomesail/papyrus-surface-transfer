# A check at the original March layer addresses

[ray_anchor.py](ray_anchor.py) compares two uint8 stacks at the **same original level-zero pixel centers**. One comes from the published PHerc0814 surface volume. The other is sampled directly from the masked March 2.399 µm reconstruction, using the original TIFXYZ grid. Their agreement tests the address convention, direction and sampling pipeline on related data. It cannot establish an increase in physical resolution, ink accuracy or the identity of a sheet.

## Run one planned field

Use the repository environment and run from the directory containing the scripts. The default is cache-only. Set `SCROLL_CACHE` to a persistent directory. To download missing inputs for just one field, use the explicit fetch option.

```sh
python ray_anchor.py 20260225160055 --fetch --workers 2
python ray_anchor.py 20260225160055
```

The command prints a JSON receipt. See the seven segment entries under `fine` in [the plan](results/rays/plan.json). For example, the ordinary-pitch control 46527 has segment ID `20260226000000`. The program accepts only the planned origin and row-major source objects. It verifies the grid, pinned Zarr headers, full tangent halo and all trilinear chunk locations before reading the CT payloads. A missing cache entry raises an error. An absent chunk explicitly marked by a sparse volume index follows the decoder's zero-fill convention.

To use the arrays directly, run the following from Python.

```python
from ray_anchor import run
from ray_plan import ROOT, read

key = "20260225160055"
row = read(ROOT / "plan.json")["fine"][key]
original, direct, receipt = run(key, row)
print(original.shape, receipt["metrics"])
```

Use one invocation per process. The cache-only path temporarily substitutes the local reader for the shared CT fetch function. The internal worker pool accepts one through four workers.

## How the coordinates match

The [source manifest](results/pitch/sources.json) specifies the fine mesh and Zarr layer group for each segment. All input tiles are uncompressed C-order arrays of shape 109 × 128 × 128, ordered depth, row, column. The layer reader takes planes 44 through 64 inclusive. Index 54 is assumed to be the sheet center.

| Planned field | Original level-zero origin | Original layer rectangle | Returned shape |
| --- | --- | --- | --- |
| Six coarse-pitch grids | Plan origin | Central rows and columns 32 through 95 of one tile | 21 × 64 × 64 |
| Ordinary-pitch control 46527 | Four times the plan origin on both axes | Two by two tiles joined in row-major order | 21 × 256 × 256 |

For each global zero-based level-zero row or column index `i`, evaluate the control coordinate `(i + 0.5) × 0.05`. Bilinearly interpolate original level-zero XYZ and include one original pixel of context on every side. Compute the centered row tangent crossed with the centered column tangent and normalize. Each ray samples `XYZ + d × direction` for integer offsets −10 through +10 in March voxels. The physical offset of each step is 2.399 µm. This check keeps the original sampling density and tangent radius. It does not perform local normal repair or transform the scan to December coordinates.

The independent calculation uses [explicit bilinear weights and stencil enumeration](pitch_check.py), the same [underlying CT decoder](ct.py) as the dense renderer, and [separable trilinear interpolation](reader_oracle.py). Values are evaluated in float64, converted to float32 and rounded to the nearest uint8 with ties to even. Each source tile gets a SHA-256 of its full object bytes. Each CT chunk gets a SHA-256 of its decoded 64³ uint8 array, keyed by zero-based Z,Y,X chunk coordinates. The receipt also hashes both returned arrays in C order.

## Reading the receipt

* `r` is the Pearson correlation over every voxel of the paired stacks. A constant stack yields JSON null.
* `mae` is mean absolute error in uint8 intensity units over the same positions, with signed subtraction.
* `r_depth_reversed` compares the original to the direct stack with depth order reversed. It is a fixed direction check. It never changes the output.

No shift, contrast fit, threshold, upsampling or region selection uses the observed values. Signal-free voxels remain in the measurements. Local orientation and source-render agreement are separate questions. For the former, see [the ray guard](RAY_GUARD.md).

Run `python -m unittest -v test_ray_anchor` for a synthetic offline check of both shapes, tile seams, signed depth, metadata corruption, halo behavior and out-of-plan access. The scans and grids come from the Vesuvius Challenge and its segmentation contributors. See [attribution and CC BY-NC 4.0 terms](DATA.md) for the source and derived data.
