# Bring a VC3D edit back to both reconstructions

An annotator can edit a small December CT crop, then carry the movement back to the corresponding controls on the historical surface. The [return command](shift_return.py) writes two **new** TIFXYZ grids, one for each scan. Only the four [offline example fields](LOCAL_DEMO.md) are supported. Use a copy for review. Do not overwrite an original tracing.

**VC3D import update.** Earlier versions wrote the descriptive surface name into the object UUID field. Stock VC3D rejected those identities. Version 2.24.0 keeps the same filenames, labels, target volumes and coordinates and gives each object a valid deterministic UUID. To use an older result, rerun the command from the original field and saved edit into a fresh directory. The [three-frame command](FINE_RETURN.md) also covers the 2.215 µm scan for the fragment.

Across both samples, all eight corrected exports passed import, save, reopen and untrimmed export in fresh stores. We checked automatic binding from metadata and explicit binding at scale one. These checks used the official VC3D desktop and full-size volume headers without CT pixels. They tested geometry and binding. For the two **PHerc0343** saved examples, the historical grids are byte-identical and share an ID. Import that historical surface only once. The application recognizes the second copy as already present.

## Reproduce an edit

Run from the [installed checkout](USAGE.md#install) on a machine with Python. This example needs no live CT server or VC3D installation. Choose fresh paths for extraction and output.

```sh
python -m zipfile -e results/region/PHerc0343-offline.zip field
python shift_return.py field/PHerc0343/profile field/PHerc0343/profile/surfaces.vcobj
python shift_return.py field/PHerc0343/profile field/PHerc0343/profile/example-edit.tifxyz --include-rim
python shift_return.py field/PHerc0343/profile field/PHerc0343/profile/example-edit.tifxyz --include-rim --output copies
```

The clean store should report zero changes. The saved example should report 49 changes. Without `--output` the command only checks and prints the proposed result. Each output subdirectory has a TIFXYZ grid and `return.json`.

- `copies/december` is the clipped December parent with the edit applied. Use the December volume in the corresponding [project](LOCAL_GRIDS.md).
- `copies/historical` is the full historical trace with just those movements carried back. All untouched points and holes retain their original float32 values.
- Match the `coordinates.volume_uuid` in each grid to the `target` in its report before attaching it to a scan. Both grids use absolute XYZ at 8.64 µm per voxel. The local crop has its own coordinate frame.

For your own stroke, open one extracted project and [inspect the CT](LOCAL_DEMO.md). Save and close VC3D cleanly. Substitute its `surfaces.vcobj` for the example export, or point to an untrimmed TIFXYZ export from that same project. First omit `--include-rim`. If edge controls moved, inspect the adjacent parent cells before allowing the wider check. Use a fresh output outside the extracted field. For the fragment substitute `PHerc0343P` throughout. For a Z-only placement substitute `axial` for `profile` in both paths.

## Why the extra border matters

The initial 9 × 9 trial fields looked complete. In each of four desktop edits a center normal push moved all 81 controls. The clipped parent lacked a complete ring outside the crop. Checking the rim failed in all four cases.

Keeping the center fixed and making the inner 7 × 7 editable leaves the surrounding controls in the parent. The resulting 9 × 9 neighborhood covers all 64 cells that could be affected. In a separate trial, the stock Linux desktop **VC3D 54e1f07-2026-12-25** opened all four projects. Automated input pushed the center by about 0.2 voxel, saved, switched projects, reopened and exported the result. Each export agreed exactly with the closed store. All 49 controls moved on each trial, so each required the explicit rim check.

| Sample | Placement | Historical volume | December volume | Maximum discrepancy after mapping back to December |
|---|---|---|---|---:|
| PHerc0343 | Z shift | 20250521140437 | 20261223155043 | 0.000306 voxel |
| PHerc0343 | Profile | 20250521140437 | 20261223155043 | 0.000597 voxel |
| PHerc0343P | Z shift | 20250521134555 | 20261223151716 | 0.000096 voxel |
| PHerc0343P | Profile | 20250521134555 | 20261223151716 | 0.000176 voxel |

Values are rounded upward. Run `python shift_check.py` to replay all four exported edits against the original projects and [saved results](results/shift/checks.json). It also checks the four untouched stores. The edits exercise the software. They carry no recommendation about where the physical sheet should be traced.

## How the inverse works

Let `F` take a historical control `x` to the December frame. Use the displacement `v` between the edited and initial December **parent** controls. Solve

```text
F(x + d) − F(x) = v
```

Using a difference avoids turning an initial rounding offset into an edit. Write `F(x) = x + u(x)`. Start with `d = v` and update `d = v − (u(x + d) − u(x))`. For the Z-only translation this is exact immediately. For the [profile](SHIFT.md), an upper bound on the slope of `u` is the operator norm of the affine linear part minus identity, plus the sum of the Euclidean norms of the kernel coefficients times `exp(−1/2)` divided by the smallest kernel length. This follows from the maximum derivative of a unit Gaussian. The bound is below 0.932 on the scroll and 0.177 on the fragment. Each is below one, so the update is a contraction. This statement concerns the continuous coordinate model. Interpolation across triangles and float32 storage introduce other errors.

The tool checks field identity, CT bytes, the original grid and the unchanged ring. It rejects unsupported edits, missing neighbors, movement above four voxels, numerical failures, lost changes at float32 precision, collapsed or flipped faces and forward disagreement above 0.002 voxel. The geometric checks use both parent frames. They cannot detect every collision with another sheet. Small numerical round-trip error is separate from [alignment accuracy](SHIFT.md).

OpenAI Codex agents performed automated desktop and numerical checks using isolated copies under Xvfb and software rendering. Separate root finding reproduced all 196 stored historical edit coordinates. There has been no expert review of those strokes. Code is MIT licensed. Keep the [data attribution](DATA.md) and [CC BY-NC 4.0 terms](https://creativecommons.org/licenses/by-nc/4.0/) with all Vesuvius Challenge derivatives.
