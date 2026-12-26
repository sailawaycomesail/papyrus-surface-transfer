# What survives a round trip through three scans?

The [fine-field return](fine_back.py) accepts motions of at most four fine voxels and checks a 0.003-voxel round-trip tolerance. **A motion can fall inside that interval and still vanish in storage.** The 25 controls here travel between a local crop and absolute float32 coordinates on three surfaces. A small local change can round back to its original position in another frame.

For a real stroke, inspect the reported motion and the returned grids. Leave room below the four-voxel limit. If the tool refuses an edit, keep the original and inspect the affected controls. These numerical checks cannot determine which sheet to trace.

## Reproduce offline

Use the [installed checkout](USAGE.md#install) and unpack the [fine field](FINE_NATIVE.md) as `kit`. Keep its original `PHerc0343P/example-edit.tifxyz` and `geometry` folders. Run

```sh
python -m unittest -v test_fine_stress
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python fine_stress.py kit --verify
```

The [stress script](fine_stress.py) checks geometry and the two stored December parents. No CT, database, network or GUI is used. Omit `--verify` to print a fresh JSON report without comparing it to the [published results](results/fine_field/stress.json). Use the pinned numerical libraries for exact replay.

## Whole-field results

Each request moves all 25 controls in one 5 × 5 field, including all four corners. A failure anywhere rejects that entire request. The two December placements accepted the same requests.

| Requested length in 2.215 µm voxels | Accepted per placement | First failure among rejected groups |
|---|---:|---|
| 0.0001 | 0 / 26 | All 650 motions disappeared on conversion to absolute fine coordinates. |
| 0.0005 | 15 / 26 | Six groups lost a point at fine storage. Five more lost seven points in total on return from historical coordinates. |
| 0.001, 0.01, 0.05, 0.2, 1, 3.99 | 26 / 26 at each length | None observed. |
| 4 | 0 / 26 | In each group at least one vector exceeded the cap after local float32 rounding. This affected 368 of 650 vectors. |

The counts reflect the first failed test in each group. They do not predict the acceptance rate for single-point edits. Each placement accepted 171 of 234 requests, covering 4,275 moved points with repeated use of the same 25 sites.

| Accepted synthetic edits | Maximum discrepancy on return to fine, in fine voxels | Points differing from the stored fine edit |
|---|---:|---:|
| Via historical only | 0.00119604 | 2,449 / 4,275 |
| Via historical, axial December and back | 0.00119604 | 2,449 / 4,275 |
| Via historical, profile December and back | 0.00248976 | 2,751 / 4,275 |

Separately, the recorded VC3D brush stroke passed both placements. In each case, 21 of 25 controls differed from their saved fine coordinates after the cycle. The largest difference was 0.00069054 fine voxel, rounded upward. The JSON includes full XYZ hashes for the original edit, returned surfaces and both cycles.

## How the audit works

- **Roster.** Use global rows 83–87 and columns 73–77 of PHerc0343P segment `20250902170441`. Normalize the 26 nonzero XYZ triples drawn from −1, 0 and 1 in lexicographic order. For direction offset `j` and row-major local site `i`, take direction `(i+j) mod 26`. Every site receives every direction at every length. Round to float32 first in the local field and again after adding its origin.
- **Known solutions.** Independently evaluate the r2 transform at each historical point and again after a known displacement of one quarter of each listed length in historical voxels. Give only the mapped differences and starting points to the production inverse. It recovered all 5,850 endpoints within 0.0000000011 historical voxel before storage.
- **Numerical reference.** The separate implementation uses analytic Jacobians and Newton iterations for the displacement equations. It evaluates the [r2 radial kernel](FINE_RETURN.md) in unnormalized XYZ with the scale absorbed into its coefficients. It reconstructs [the December profile](SHIFT.md) using centered QR, a Gaussian kernel of widths 768, 768 and 192 historical voxels, and a Cholesky solve with ridge 0.25. The axial path uses the recorded translation.
- **Stored cycles.** The reference rounds after each stored mesh. All accepted historical and December grids matched its float32 coordinates, including the untouched surroundings. The final round-trip coordinates agreed with the numerical reference for all accepted groups and both saved-stroke routes. Differences in the table compare those endpoints to the starting fine edit. The tests reuse the same transform data and familiar tissue throughout. They assess arithmetic and error handling, without independent anatomical or ink evidence.

Vesuvius Challenge contributors supplied the source geometry and registration under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Keep the [data attribution](DATA.md). OpenAI Codex agents generated these motions and checks. Code is [MIT licensed](LICENSE).
