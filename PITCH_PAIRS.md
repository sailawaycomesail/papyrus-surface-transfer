# Did the December transfer change the sampling pitch?

**Six PHerc0814 grids already implied about 3.9 CT voxels per native UV pixel before transfer.** The other 88 grids were close to one voxel per pixel. The same six stand apart in the December release. The largest change in any grid’s median spacing along either axis was **0.3222%**.

[Full measurements and hashes](results/pitch/pairs.json) · [Audit code](pitch_pairs.py) · [Inspect a local grid](pitch.py) · [Data credits and terms](DATA.md)

## Matched edges on five scrolls

We compared the 94 published inputs in their earlier CT coordinate systems with the 94 grids in the [selected archives](results/selected). Some inputs had already been transformed upstream. This comparison can locate the difference before the December transfer. It cannot establish how the original tracings were made or which raster spacing their authors intended.

| Grids | Axis medians | Earlier CT, voxels per UV pixel | December CT, voxels per UV pixel |
| --- | ---: | ---: | ---: |
| 88 near one voxel | 176 | 0.9908–1.0107 | 0.9908–1.0135 |
| 6 near four voxels | 12 | 3.9063–3.9409 | 3.9084–3.9491 |

The ranges cover the smallest and largest **axis medians**, with one row and one column measurement per grid. The six PHerc0814 IDs are `20250928235954`, `20260225160055`, `20260226110425`, `20260226113324`, `20260226121302` and `20260226123353`. Their implied physical spacing was **36.57–36.89 µm** before transfer and **36.59–36.97 µm** after transfer. We used two voxels per pixel as a descriptive cut in the observed gap. Every grid fell on the same side on both axes.

For each axis we measured the Euclidean length of each horizontal or vertical control edge once. Both endpoints had to exist in both grids. We included edges next to holes without bridging gaps. The count was **14,854,729 matched edges** across 7,496,586 retained vertices. No individual matched edge changed length by more than 0.348%. Repeating the grouping on all 14,881,042 source edges, including edges lost at the volume bounds, gave exactly the same groups.

The [renderer’s coordinate convention](RENDER.md) interprets TIFXYZ scale as control intervals per UV pixel, ordered X then Y. Multiply the median edge length in voxels by the corresponding scale component, X for columns and Y for rows. Multiply again by the isotropic level-0 voxel size in µm for physical pitch. This estimates spacing along the grid axes. A measured raster step in a particular curved or distorted region can differ.

## Why 46527 matters

Seven PHerc0814 inputs share the same scale, approximately `[0.195123, 0.195123]`. In the six above, typical original control edges span 20.02–20.20 voxels. In **46527** (`20260226000000`) the row and column medians are just 5.138 and 5.133 voxels. Its native spacing works out to 9.385 and 9.377 µm per pixel. **Check the control spacing along with the metadata** before using a grid at a chosen physical pitch.

The selected 46527 grid preserves its source scale. The [separate 46527 annotation export](REPLICA_METHODS.md) uses 0.2 for five pixels per control interval on the original 2,130 × 3,455 pooled canvas. Both December exports contain exactly the same XYZ values and holes. Use the annotation export to preserve that canvas. Changing the UV step changes pixel coordinates, so overlays require matching coordinates too.

## How much local distortion was already present?

A single scale cannot describe a sheared or stretched region. For each of 7,357,805 complete matched cells we evaluated the bilinear surface Jacobian at its center. Each derivative is the mean of the two parallel edge vectors times the corresponding scale. The ratio of largest to smallest singular value compares the greatest and least local stretch over all in-plane directions. A value of one means locally isotropic spacing.

| Principal stretch ratio | Earlier | December | Same cell above threshold in both |
| --- | ---: | ---: | ---: |
| Above 1.10 | 209,041 | 208,632 | 206,237 |
| Above 2 | 11,828 | 11,838 | 11,823 |

Of the December cells above 1.10, **98.85%** already exceeded that level. For example, PHerc1447 `20251105093211` had a 95th percentile of 13.36 before transfer and 13.38 after. Large ratios can occur where the surface nearly collapses along one direction. These are descriptive checks of grid geometry. They include cells the atlas blocks for other reasons. They do not establish correct sheet identity, CT support or legibility. Neighboring cells can share vertices and structure.

## Reproduce

The [tests](test_pitch_pairs.py) use synthetic geometry and bundled assets. The full audit also needs the 376 original files listed in [the first manifest](mesh_sources.json) and [the expansion manifest](results/selected/sources.json). If those are absent, the following two optional online commands populate the default `../work/mesh-cache` directory with about 128 MiB of metadata and XYZ TIFFs. They request no CT intensity data.

```sh
python mesh.py --fetch-only
python bundle_sources.py
```

Then run the offline checks from the repository root.

```sh
python -m unittest -v test_pitch_pairs
python pitch_pairs.py --verify
```

Use `--cache PATH` for another directory arranged as `SAMPLE/SEGMENT/{meta.json,x.tif,y.tif,z.tif}`. Use `--output new-pairs.json` to save a separate receipt. The audit checks all 376 source and 376 selected file hashes, the two volume catalogs, archive manifests, XYZ bounds, missing vertices, scale, shape and edge counts. It also checks the separate 46527 archive. It runs without CT, labels or a model.

In the receipt, `source_all` includes all finite nonnegative source vertices. The `source` and `selected` measurements use matched endpoints. Each `pairs` entry gives the original path, selected directory, file hashes, scale and per-axis medians. Changes are fractions of the earlier length. Each threshold array lists counts in source, selected and both, in that order.
