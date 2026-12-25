# Transfer and check a papyrus surface

> This page documents the initial three-pair experiment. See the [current downloads](USAGE.md), [subsequent validation](VALIDATION.md) and [native reader checks](DEMO.md#native-villa-compatibility).

The affine transfer preserves **7,006,347 of 7,006,401 source vertices** across 75 published TIFXYZ grids. A check on the new CT using the saved grids shows similar papyrus texture at the corresponding surface locations.

![Papyrus texture at the same UV locations in old and new CT](results/mesh-surfaces.png)

## Reproduce the transfer

Run the commands from the project directory with the Python environment described in the main README. The included `results/PHerc*.json` reports supply the matrices and volume shapes. Running the geometry transfer alone requires no CT download.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest test_mesh

# Try the first surface pictured above
python mesh.py --sample PHerc0139 --segment 20260311000000

# Rebuild all 75 affine transfers, then check them using public CT data
python mesh.py
python probes.py
python surface_check.py
```

The example writes `results/meshes/PHerc0139/20260311000000-on-20261223220525.tifxyz/` and a separate single-segment report. A full run writes one report per scroll and about 68 MiB of geometry. Each grid directory contains `x.tif`, `y.tif`, `z.tif` and `meta.json`. Keep these files together. Reruns overwrite the corresponding derived files. Use the named destination CT volume with each output.

The [source manifest](mesh_sources.json) pins four SHA-256 digests per grid. It includes each current, non-superseded `tifxyz-transformed` publication on the source volume at the catalog date. The first full run reads about 126 MB of source files into `../work/mesh-cache/`. Use `python mesh.py --fetch-only` to populate or verify this cache. The optional `--refresh-sources` flag replaces the pinned manifest from the live catalog and can change the experiment. The two CT checks stream selected Zarr windows and reuse the CT cache.

## Geometry and extrapolation

| Source report | Grids | Retained vertices | Outside training Z range | Outside 3D training hull |
|---|---:|---:|---:|---:|
| [PHerc0139](results/mesh-PHerc0139.json) | 38 | 4,210,060 | 3.79% | 6.21% |
| [PHerc0814](results/mesh-PHerc0814.json) | 19 | 1,605,619 | 3.88% | 5.04% |
| [PHerc0009B](results/mesh-PHerc0009B.json) | 18 | 1,190,668 | 11.04% | 38.91% |

Each UV entry stores a level-0 XYZ point. The matrix acts on the column vector `[x, y, z, 1]`. Volume arrays use ZYX indexing. The transfer keeps the lattice dimensions and scale, applies the affine in float64, stores float32 XYZ, updates the bounding box and identifier, and reads all outputs back for exact equality. Missing entries remain invalid triples of −1. Of the finite, nonnegative source points, 54 exceeded source bounds on segment `PHerc0009B/20250919132115`. These were invalidated. All remaining vertices fit the destination volume. The worst inverse round trip was under 0.0006 voxel, a check of numeric storage precision only. Readback was tested in Python. GUI import remains unverified.

Both percentages use retained vertices and their original coordinates. The Z test compares each vertex with the lowest and highest accepted fit landmarks. The convex hull test uses the 3D Delaunay triangulation of those same landmarks. These measures overlap. Review local CT before using extrapolated regions, especially on PHerc0009B. A point inside the volume bounds may still lie in a masked area.

## Optional masks for selecting vertices

Each transferred grid has a [matching mask and counts](results/support.json). All 75 masks can be used offline. If you want a conservative subset, run the following command in the project environment. It writes a new grid with the same UV layout, keeping 81,634 of 87,408 valid vertices for the example segment. Select a new output directory each time.

```sh
python screen.py PHerc0139 20260311000000 supported.tifxyz
```

The masks are lossless single-channel PNGs. Read the integer values without rescaling. They encode independent flags, so they will look almost black in a picture viewer.

| Bit value | Meaning when set |
|---:|---|
| 1 | Valid vertex in the transferred grid |
| 2 | Source point inside the 3D convex hull of the fitted landmarks |
| 4 | Nonzero source CT intensity in its level-5 bin |
| 8 | Nonzero target CT intensity in its level-5 bin |

The default keeps value 15, **6,192,165 of 7,006,347** vertices across the full set. With `--allow-extrapolation`, values 13 and 15 qualify, retaining 6,934,165 vertices. In Python the default test is `np.asarray(Image.open(path)) == 15`. A rejected vertex becomes a hole in the filtered copy. This can disconnect parts of a surface. The full grids remain available.

The signal check looks up the level-5 cell at floor(XYZ / 32) in each scan, treating a missing edge bin as unknown. This is a coarse screen. A nonzero bin can contain irrelevant material, and a zero bin can miss fine structure. Rerun `python support.py` after the geometry and probe steps to regenerate the masks from the original grids and six previews.

**Evidence and limits.** All 17 probes inside the training hull had measurable CT correlation. Outside it, only 3 of 10 did. The coarse signal check alone flagged all seven unmeasurable sites plus one measurable site. These flags were designed after inspecting the probes. They describe the sample and have no independent calibration as a predictor of alignment quality.

## Full-resolution CT checks

| Probe report | Measurable sites | Same XYZ | Translation | Affine | Surface NCC before → after |
|---|---:|---:|---:|---:|---:|
| [PHerc0139](results/mesh-probes-PHerc0139.json) | 9/9 | 0.245 | 0.326 | 0.823 | 0.112 → 0.681 |
| [PHerc0814](results/mesh-probes-PHerc0814.json) | 7/9 | 0.081 | 0.177 | 0.918 | 0.055 → 0.936 |
| [PHerc0009B](results/mesh-probes-PHerc0009B.json) | 4/9 | 0.061 | 0.529 | 0.930 | 0.110 → 0.934 |

The middle three columns give median zero-mean normalized cross-correlation (NCC) over measurable 7 × 73 × 73 CT windows. The last column gives one [tangential check](results/mesh-surfaces.json) per scroll. Higher values indicate closer texture agreement. These checks assess alignment at selected locations. They cannot establish surface accuracy everywhere or demonstrate an improvement in ink detection.

**Site selection.** For each source grid, take up to 1,200 evenly spaced entries from the row-major list of valid 5 × 5 neighbourhood centres. Require clearance from the volume boundaries and more than 160 voxels from every original training and holdout centre. Begin with the candidate nearest the coordinate-wise median. Choose the next candidate farthest from the nearest selected site, excluding previously used segments, until nine distinct segments are represented. No CT scores enter this selection.

**Axial comparison.** Trilinearly sample each window at the old coordinates in the source CT. Evaluate the new CT at those same coordinates, at the median training translation and at the full affine projection of every sample point. No local match adjustment is applied. All 20 measurable windows improved over unchanged XYZ and 19 improved over translation. Six source windows were all zero. At another site, the source had contrast but the target was all zero at both the original and affine positions. The reports retain all 27 sites and use JSON null for undefined correlation. The additional detail metric subtracts a Gaussian blur with ZYX standard deviations of 1, 3 and 3 voxels before computing NCC.

![Cross sections before and after transfer](results/mesh-comparison.png)

The image shows the upper median measurable affine score per scroll. The left-side summary uses the conventional median. Each displayed patch averages the middle three axial slices. Both target views share a contrast window within each row.

**Surface comparison.** For each scroll, use the first site in the predetermined sequence with a complete, well-conditioned 7 × 7 control grid that fits the scans. Site zero qualified in every case. Read the actual source and transferred TIFFs, bilinearly interpolate the corresponding 36 quads onto 121 × 121 points and derive local normals from the surface tangents. Average three trilinear CT values at −1, 0 and +1 voxel along each normal. Compute NCC on those averages before independently stretching each image to its 1st and 99th percentiles for display. The surface and axial checks reuse probe centres, so their sample counts should stay separate.

## Attribution

The meshes, CT and derived research images use [Vesuvius Challenge data](https://scrollprize.org/data) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). [DATA.md](DATA.md) includes full attribution, exact source versions and a description of changes. The optional [smooth warp experiment](REFINEMENT.md) has separate outputs. All results here use the affine matrices.
