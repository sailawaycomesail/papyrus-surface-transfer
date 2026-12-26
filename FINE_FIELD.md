# Edit one patch in three coordinate frames

[Save the offline brush viewer · 4.45 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.24.0/results/fine_field/edit.html) · [Download all three editable projects · 34.72 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.24.0/results/fine_field/PHerc0343P-fine.zip) · [Standalone instructions](FINE_QUICK.md)

A VC3D user can inspect a patch in a finer acquisition and send a small correction to two earlier grids, or bring a December edit into the fine scan. Each operation writes new TIFXYZ grids in the three full-volume coordinate systems. The original surface, holes and other controls stay in place. Start with the saved strokes to see how much movement and rounding to expect.

![The same patch and its corresponding native XY sections in three volumes](results/fine_field/three.png)

The historical and December scans reconstruct the same acquisition at 8.64 µm per voxel. The fine scan is a separate acquisition. All three grids share a historical trace. The side-by-side plate shows the **unedited** surfaces. The two coarse panels use the [existing shared display windows](results/slices/measurements.json). The fine panels use the first and 99th percentiles of each display. The four-by-four cell footprint is sampled on matching triangles, at 20 or 78 intervals per cell. Each XY panel shows a native plane through or close to the central control. The x and y axes are local to each volume. The green trace marks the actual plane intersection. Rebuild with `python fine_plate.py --verify` using the [locked fonts](shift_figure.py).

## Try a real saved edit

There are two ways to run these examples. The [standalone ZIP](FINE_QUICK.md) includes all required Python tools, the fine field, pinned geometry and the original December kit. In an [installed checkout](USAGE.md#install), run the following from the repository root. Use a new folder for every output.

```sh
python -m zipfile -e results/fine_field/PHerc0343P-fine.zip kit
python fine_kit.py kit --verify
python fine_back.py kit/PHerc0343P kit/PHerc0343P/example-edit.tifxyz \
    --cache kit/geometry --placement profile --include-rim --output returned
python fine_return.py --demo --cache kit/geometry --output from-december
```

Use `--placement axial` for the Z-shift alternative. Omit `--output` for a read-only check. The [December guide](FINE_RETURN.md) explains both saved December strokes. All three example edits reached their local boundaries. Each uses a complete surrounding ring in its parent for the additional checks.

| Returned folder | Volume ID | Valid controls | Pitch |
|---|---|---:|---:|
| `fine` | `20260304131111` | 13,575 | 2.215 µm |
| `historical` | `20250521134555` | 13,575 | 8.64 µm |
| `december` | `20261223151716` | 9,574 | 8.64 µm |

Each grid has 165 × 126 positions and its own `return.json`. The December mesh uses the existing clipped support. **Import each grid only into the matching full-volume frame.** Check the report’s `target` and the metadata’s `coordinates.volume_uuid`. The crop has a separate coordinate system. Opening a full volume requires its CT. Keep copies separate and avoid importing duplicates.

## Inspect a stroke of your own

Use PHerc0343P segment `20250902170441`, rows 83–87 and columns 73–77, all zero-based. The field includes 30,965,760 native CT bytes with origin XYZ (7830, 4176, 9835) and shape ZYX (384, 240, 336). Its 5 × 5 controls sit inside the earlier 7 × 7 December fields.

1. Open a **writable copy** of `kit/PHerc0343P/PHerc0343P.vcproj`. Select the surface, enable editing, make a small change and save. Keep the surface ID and spacing. Close the project cleanly. An untrimmed TIFXYZ export is also supported.
2. Keep the pristine field as the reference. Point `edit` at the edited store or export. First run the checks without `--include-rim`. If the brush touched an outside control, inspect its falloff in VC3D. Add that flag only when the boundary movement is intended.
3. Inspect the local HTML before making a full return. Choose **Largest change** to see its sample position and **Nearest Z** for the closest of 17 stored sections. The ring marks XY projected onto the displayed section. The readout gives the gap in Z. The difference uses raw intensity units. The color limit can be switched between ±1 and ±10.

```sh
edit="edited-copy/PHerc0343P/surfaces.vcobj"
python fine_view.py kit --edit "$edit" --output my-edit.html
python fine_back.py kit/PHerc0343P "$edit" --cache kit/geometry --placement profile
python fine_back.py kit/PHerc0343P "$edit" --cache kit/geometry --placement profile \
    --output my-return
```

The viewer checks local geometry and CT sampling. The return command additionally checks the two coarser grids. If a check fails, preserve the source, inspect the message and try a smaller or more central stroke on a fresh copy. Never discard a live journal or lock. The tools support these specific fields and the tested store format. They do not resegment papyrus, certify sheet identity or test for collision with neighboring surfaces.

## What survived the round trip?

The fine stroke was made in [stock VC3D](FINE_NATIVE.md), saved, closed, reopened and exported. The largest displacement occurred at row 85, column 75. The 25 local controls moved by up to 0.05127 fine voxel, about 0.114 µm. The closed store and complete export produced identical XYZ in all three outputs. The largest discrepancy after storing the historical and December grids and returning to fine was **0.000691 fine voxel** for either placement. Storage rounding shifted 21 of the 25 edited positions slightly on each complete cycle. The 20,765 untouched fine positions, including 7,215 holes, retained their exact values.

The [inverse](fine_back.py) solves `G(x + d) − G(x) = Δ`, where `G` is the complete official r2 mapping, `x` is the original historical point and `Δ` is the edit measured on the stored fine parent. Subtracting the same unrounded baseline avoids motion from a rounded initial position. Each iteration subtracts the residual through the inverse of the linear part. Every negative-distance kernel is 1-Lipschitz. A bound on the contraction factor is the spectral norm of that inverse times the sum of the normalized residual affine norm and the kernel weight vector norms, divided by the spline scale. For this fit the bound is 0.07668. The script refuses an uncertified inverse.

The return checks support and orientation around the edit, the historical registration hull, native volume bounds and preservation of every moved control after float32 storage. The two stored round trips must both stay within 0.003 fine voxel. The [stress test](FINE_STRESS.md) shows losses at very small movements and refusals just at the four-voxel limit. This tolerance concerns coordinate transport. It cannot measure anatomical alignment.

## Reproduce the images

The kit SHA-256 is `1bf84149c5448d2b605cc817c15da24d3244bd2306f4db8bbf01b1623888c5df`. With an untouched extraction, `python fine_kit.py kit --verify` checks the archive contents against the pinned project, geometry and release files. `python fine_kit.py kit --output new-kit.zip` repacks them. Compression can vary with the local library.

[Rebuild the crop](FINE_CROP.md) from 36 fine chunks, [check the exact stock renderer](FINE_NATIVE.md), or run `python fine_view.py kit --verify`. The browser data use a portable float64 calculation. It follows Villa’s linear raster phase, bilinear control positions and normalized interpolated vertex normals. Trilinear CT interpolation requires all eight samples. The raster covers the first 312 × 312 complete pixels at each of five depths, with the local 5 × 5 boundary used for all three strokes. Section traces use a numerical intersection along each of 101 sample columns. Displayed positions are in full-volume XYZ.

Across the original surface and three edited views, 77 of 1,946,880 rounded samples differed from stock Villa by one gray level. The rest matched. Thus the central fine stroke changes 18,227 pixels in the portable viewer and 18,229 in stock Villa. Both checks keep the CT unchanged. The saved strokes are software tests, with no human assessment of which surface is better. For a **different mesh** and both favorable and adverse CT results, see the [105-site comparison](FINE_COMPARE.md).

[Data sources and modifications](FINE_DATA.md) · Vesuvius Challenge and contributors, CC BY-NC 4.0. OpenAI Codex agents carried out the automated research and checks. Original code is [MIT licensed](LICENSE).
