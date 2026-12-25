# Checking straight rays through a curved surface

[ray_check.py](ray_check.py) separates three questions about a single lattice cell.

* Did an actual corner determinant reach zero or reverse sign at a recorded depth?
* Did any corner do so **between** recorded depths?
* Can a positive determinant be established **throughout** the cell and depth interval with a sufficient lower bound?

A failed lower bound can occur even when the volume map has positive orientation everywhere. Conversely, testing only the recorded depths can miss a reversal. Positive local orientation cannot rule out overlap between distant cells, verify the correct papyrus sheet, or establish scan coverage.

## Coordinate convention

Use a complete `H × W × 3` array of XYZ vertices `p`, a matching array of directions `n`, and a finite, nonempty vector of depths. Use consistent units. The checker takes directions as supplied. The production [guard](ray_guard.py) requires unit directions. The interpolation between rays is linear in depth and bilinear across the quad, without normalizing the interpolated direction.

Let $r,c$ be local row and column in $[0,1]$, and let $t$ denote signed depth. Write $F(r,c,t)$ for the bilinear interpolation of the four vertices $p_{ij}+t n_{ij}$. The determinant for increasing row, column, then depth is

$$J = (F_r \times F_c) \cdot F_t.$$

This sign depends on axis order. At a shared edge each adjacent quad uses its own one-sided derivatives. At fixed $t$, write $F=A+rB+cC+rcD$. Then

$$F_r \times F_c = B\times C+r(B\times D)+c(D\times C).$$

The missing $rc$ term vanishes because $D\times D=0$. This affine area vector is a convex combination of its four corner vectors. The depth derivative is a convex combination of the four corner directions. Their dot product is therefore a convex combination of **16 pairings** with nonnegative weights that sum to one. The smallest pairing bounds the determinant from below. Only four of these pairings use the direction at the same corner as the area vector.

## Independent minimum calculation

At a corner the two directed edges vary linearly with depth. The checker shifts the edges to the start, midpoint and end of the requested interval, evaluates their three signed minors and projects them onto the directions. Each scalar result is quadratic in depth. The production calculation instead expands the edge products into powers of scaled depth.

For three values $L,M,R$ at relative depths $0,1/2,1$, the quadratic in Bernstein form has middle coefficient $b=2M-(L+R)/2$. Its endpoint derivatives are $2(b-L)$ and $2(R-b)$. An interior minimum requires $b<L$ and $b<R$. In that case it occurs at

$$u=\frac{L-b}{(L-b)+(R-b)}.$$

The checker evaluates the minimum from the closer endpoint, using $L-u(L-b)$ or $R-(1-u)(R-b)$. In every other case it takes the smaller endpoint value. A singleton depth reduces to one evaluation. To count sampled failures, the two endpoints and the two recorded depths bracketing any interior minimum suffice because each side is monotone. Each quad counts at most once across depths and corners.

```python
import ray_check

minimum, count = ray_check.corners(p, n, depths)
lower, surface = ray_check.bounds(p, n, depths)
check = ray_check.audit(p, n, depths)
```

All outputs except `count` have shape `(H - 1, W - 1)`. The `minimum` array holds the four-corner minimum over the continuous interval. The integer `count` equals `check.sampled.sum()` for the specified depths. The arrays `lower` and `surface` are the minima over all 16 pairings across the interval and at depth zero, respectively. Zero can lie outside the requested interval. These are float64 calculations without the guard's roundoff allowance or safety margins. Use the guard for acceptance decisions. Values near zero are sensitive to rounding.

## Reproducible counterexamples

Run `python -m unittest -v test_ray_check` from the repository root. [The tests](test_ray_check.py) include exact rational arithmetic on 12 synthetic cells, direct determinants inside random quads, a reversed axis order, duplicate depths, and two analytic unit-ray examples.

* For $p=(3r/8,c/2,1)$ and corner directions $n=(1/2-r,1/2-c,1/\sqrt{2})$, the determinant is $(3/8-t)(1/2-t)/\sqrt{2}$. Both endpoints of $[0,1]$ are positive. The minimum at $7/16$ is $-1/(256\sqrt{2})$. Sampling either root also demonstrates that zero counts as a failure.
* For centered coordinates $r,c\in[-1/2,1/2]$, use the saddle $p=(r,c,2rc)$ and corner directions $n=(-2c,-2r,1)/\sqrt{3}$. At depth zero, the determinant is $(1+4r^2+4c^2)/\sqrt{3}$ everywhere. The 16-way bound is negative at $-1/\sqrt{3}$ because it pairs the area vector at one corner with the direction at the opposite corner.

## December field replay

From the repository root, run `python ray_verify.py` in the project environment. This prints a JSON receipt. To keep a copy, use `python ray_verify.py --out fresh-check.json` with a new path. The [verifier](ray_verify.py) uses only the released inputs. No scan requests, checkpoint, ink labels or native build are needed.

The replay checks the [frozen file digests](results/rays/freeze.json), the recorded physical steps and closed control footprints, then reads the selected grids and support masks. It also checks the reserved PHerc0814 rectangles against those used for development on the same grids. The frozen [plan](results/rays/plan.json) determines the sites. The separate plan builder determines their hash order.

At each site the verifier does the following.

1. Form the four bilinear weights explicitly at half-pixel centers. Check the entire 156 × 156 surface, including a 14-pixel halo, against the production sampler. Subtract centered secants at radii 1 and 4. This leaves a 148 × 148 ray lattice around each 128 × 128 field.
2. Reconstruct the uniform smoothing with a separable 13-tap convolution. For the local method, place a cosine taper over each initially rejected quad and take the largest weight at each vertex. Where the one-voxel cap binds, derive the allowable chord fraction from the turning angle, then round down to the 24-bit grid of the production search. Compare the resulting unit directions with the implementation.
3. Run the three-depth determinant calculation on every extended cell. Check that the production bounds never exceed the independently computed values. Apply the margins to the unpadded values and require the resulting field masks to match exactly. The production guard retains its conservative numerical allowance. Agreement here concerns the tested data.
4. Count votes from all incident quads by convolution. Every output pixel requires four votes, including those just outside the crop. The receipt also reports how many additional pixels would pass if the exterior ring were ignored. This is the `halo_only_rejections` count.
5. Check every rejected interior quad by direct 3 × 3 matrix determinants at all four corners and all 21 recorded depths. Positive continuous lower bounds cover the accepted quads. Reconcile the sampled and continuous witnesses, per-field mask hashes, displacement and count data with [fields.json](results/rays/fields.json), including each scroll summary and the pooled totals.

The production field report already uses `ray_check.audit` to measure the continuous corner minima. The replay uses that same checker on independently reconstructed rays. Its independent comparisons include the production power-basis bounds, direct recorded-depth determinants, analytic cap construction, support masks and coordinates. The two calculations share the frozen roster and source grids.

For the cap check, let $D$ be the largest absolute depth in voxels, $\theta$ the angle from the original unit direction to its proposed replacement, and $\alpha=2\arcsin(1/(2D))$. When the proposed end moves by more than one voxel, the largest admissible fraction of the chord before normalization is

$$q=\frac{\sin\alpha}{\sin\alpha+\sin(\theta-\alpha)}.$$

This follows by setting the component perpendicular to the limiting direction to zero. The verifier uses $\lfloor 2^{24}q\rfloor/2^{24}$ before normalization. This provides a separate numerical check of the guard's 24 binary decisions. A local orientation check and a movement limit answer different questions. A capped ray can still fail the orientation check and be masked.

### Recorded replay

The [verification receipt](results/rays/verification.json) covers 279 fields on 93 of the 94 selected grids across five December scans. The remaining grid had no eligible field. Each method contributed 4,499,991 internal quads and 4,571,136 rays. The field and halo XYZ arrays matched exactly. The largest absolute discrepancy in direction components was $4.45\times10^{-16}$ or less. Production interval bounds stayed at or below the unpadded minima, within $1.85\times10^{-12}$ in voxel-squared units. Per-field, per-scroll and pooled counts agreed. The reported peaks, squared movement sums and corner minima agreed within the nine-decimal rounding of the field report.

| Method | Interior quads with a nonpositive corner at a recorded depth | Over continuous depth | Additional pixels masked by the exterior ring alone |
|---|---:|---:|---:|
| One-pixel tangent | 39,629 | 39,638 | 430 |
| Four-pixel tangent | 1,028 | 1,029 | 50 |
| Uniform Gaussian | 2,699 | 2,699 | 18 |
| Local guard | 4,372 | 4,372 | 45 |

The first two count columns cover all interior quads **before masking**. No accepted cell had a nonpositive corner in the calculation. The last column counts pixels whose incident interior quads all passed while at least one exterior quad failed. It is a subset of the reported masked pixels. These figures describe the fixed fields. Counts across nearby quads need not be statistically independent.

OpenAI Codex agents implemented and ran the checks. No human verification is claimed. See [DATA.md](DATA.md) for scan and segmentation credits and applicable data terms.
