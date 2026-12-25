# Checking and repairing local depth rays

A smooth-looking center sheet can form folds when you sample away from it. [The guard](ray_guard.py) checks orientation inside each quadrilateral throughout a requested depth interval. It can change **directions only**. Surface positions stay fixed. Treat every false flag as unusable, including any that appear after repair.

## Using the check

Supply a fully supported rectangular grid of positions `p` and unit directions `n`, each shaped `(rows, columns, 3)` in XYZ order. Each dimension of the rectangle must be at least two. Use float64 for geometry. The direction convention is row tangent crossed with column tangent. The allowed absolute error in unit length is 1e−8. Remove missing cells and finite hole sentinels before calling. A numeric XYZ triple alone cannot identify a hole.

Use the same isotropic units for XYZ, depth and maximum movement. For example, a cap of 1 in level-zero voxels allows one voxel of displacement at the farthest requested depth. Pixel radii and area thresholds depend on scale. Reassess those choices when changing units or surface sampling density.

```python
import numpy as np
from ray_guard import bounds, certified, guard

depths = np.arange(-10, 11, dtype=float)
lower, surface = bounds(p, n, depths.min(), depths.max())
original_ok = certified(lower, surface)
directions, quad_ok, stats = guard(p, n, depths, max_move=1.0)

# Only interior vertices have all four incident quads in this array.
valid_interior = (quad_ok[:-1, :-1] & quad_ok[:-1, 1:]
                  & quad_ok[1:, :-1] & quad_ok[1:, 1:])
```

`bounds` returns two float64 arrays shaped `(rows−1, columns−1)`. The first bounds the signed Jacobian throughout the closed depth interval, including between sample planes. The second evaluates the same bound at depth zero, even if zero lies outside that interval. Increasing row then column defines the positive orientation. The tests are sufficient and conservative. A failed bound alone does not prove that a fold exists.

## Why the bound covers a continuous volume

Within a cell let $P(r,c)$ and $N(r,c)$ be bilinear interpolants of the four positions and four directions. The map is $F(r,c,d)=P(r,c)+dN(r,c)$. Interpolate the four offset points directly. Renormalizing an interpolated direction inside the cell would change the map.

For fixed depth the bilinear patch has the form $A+Br+Cc+Drc$. Its oriented area vector is $(B+Dc)\\times(C+Dr)$. The mixed term vanishes because $D\\times D=0$. Thus the area vector lies in the convex hull of its four corner values. The depth derivative $N$ lies in the convex hull of the four vertex directions. Their dot product is a convex combination of **16** pairwise dot products. Checking only four matching pairs can miss a low value in this bound.

Each corner area vector is quadratic in depth. For each pair, minimize its scalar quadratic at the two endpoints and, for a convex quadratic, at its stationary point if inside the interval. The smallest of the 16 minima bounds the entire cell. For example, a determinant proportional to $(1-d)(1-d/2)$ is positive at depths 0 and 3 and negative between 1 and 2.

The implementation scales depth to a subinterval of [−1,1] and subtracts a float64 allowance based on unsigned edge magnitudes, including when signed terms cancel. It uses 256 machine epsilons times the product of row and column edge bounds, plus the smallest positive normal float. Each edge bound sums the largest absolute position component difference and the depth scale times the largest absolute direction difference. The surface allowance uses only position differences. This is a numerical safeguard. It does not provide a formal proof of floating-point rounding error. Nonfinite inputs and arithmetic overflow raise errors.

## Local repair and rejection

1. Flag cells whose surface bound is at most 1e−6, or whose interval bound fails to exceed both 1e−6 and 10% of their surface bound.
2. Mark the four vertices of each flagged cell. At Euclidean distance $s<9$ pixels from the nearest marked vertex, propose a normalized Gaussian average of the original directions (σ 2 pixels, radius 6, nearest boundary extension). Skip an average whose projection on the original ray is at most 1e−8. Blend with weight $\\cos^2(\\pi s/18)$ and normalize. Vertices at distance 9 or greater remain unchanged. A wholly passing input remains identical.
3. For each changed direction, the greatest sampled displacement is $\\max |d|\\,\\|N_{new}-N_{old}\\|$. If this exceeds the cap, use 24 bisection steps along the normalized chord and retain a tested feasible result, falling back to the original. A zero cap or zero depth reach disables all edits.
4. Recompute the complete bound on the output. Both the original and final surface bounds must exceed 1e−6. The final interval bound must exceed 1e−6 and 10% of the larger surface bound. Call `certified(final_lower, final_surface, original_surface)` for this exact test. Inspect `stats["risk_after"]` and `stats["new_risk"]`. A neighboring edit can affect a formerly passing cell. The returned mask is authoritative.

## Tiling and limitations

For a desired rectangle of **vertices**, include nine extra input positions and directions per side, clipped only at the true domain boundary. Integer offsets with distance below nine extend at most eight pixels per axis. The decision that marks a vertex needs at most one more pixel. The Gaussian radius is six. There is one proposal and no iterative propagation. Adjacent tiles may share their last vertex row or column so their quads meet. A requested quad needs all four output vertices.

For a **pixel validity mask** requiring all four incident quads, add another vertex on each side before those nine. If computing the original normals from centered differences of radius $k$, supply another $k$ XYZ samples. That totals 11 XYZ halo pixels for radius one and 14 for radius four. Apply the same global UV phase and tangent rule throughout. At true boundaries without a complete incident ring, exclude those pixels or state a separate edge policy. Compute aggregate counts over unique retained interiors, since the returned statistics cover the complete input including any halo.

Positive local orientation cannot rule out distant sheets intersecting, missing scan signal, a misregistered sheet or an incorrect physical interpretation. Check scan bounds, missing-data masks and the required interpolation footprint again after changing directions.

Run `python -m unittest -v test_ray_guard` offline. The synthetic checks include exact rational quadratic minima, interior samples, an endpoint counterexample, clipped movement, unsafe surfaces and exact overlapping-tile reconstruction.
