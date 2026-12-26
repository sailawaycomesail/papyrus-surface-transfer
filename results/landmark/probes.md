# Can a raw location be looked up on the replacement grid?

Plan recorded on December 26, 2026 before scoring these fractional addresses. This is a computational check on previously explored PHerc0343 tissue. It checks the consistency of a coordinate conversion between overlapping meshes derived from the same scan. The same surfaces supply the map and its geometric reference. The check cannot establish sheet identity, correctness of an annotation or readability. It is separate from the 224-site CT experiment. No CT intensity, model output, displayed letter image or reading enters this analysis.

## Addresses

Use all 18 raw rectangles in Erwin Nieuwlaar's [PHerc. 343 release](https://github.com/Nieuwlaar/pherc343-first-letters/tree/e8370f1f88a211166056df62ea6fcfffe4a1063e). Draw a regular 9 × 9 grid over each rectangle at subrectangle centers, including its center. Do not replace failures or tune the map with these 1,458 addresses. Count an address once per rectangle. Boxes may overlap. The mesh step is 20 raw pixels per control. Divide raw Y and X by 20 to obtain real-valued row and column indices.

## Rule

Use historical **control** projections, leaving the interior probe locations out of the inverse map. Use the full available catalog projection for ambiguity screening, then require support on the clipped catalog grid for the named box. Split catalog quads NW–SE. Each reference triangulation yields a separate piecewise linear map from catalog indices to the reference frame. Ignore incomplete, degenerate and discontinuous triangles for inversion. An edge longer than three reference steps skips at least one full expected diagonal and is treated as a discontinuity. A triangle with absolute doubled area below 0.00000001 in control-grid units is degenerate.

For each of the two maps require a single inverse point, merging duplicate hits within 0.000001 of a control interval per axis. Require a shared accepted cell under both projections. Refuse if the maximum difference in row or column exceeds 0.1 interval, equivalent to two raw pixels. Take the midpoint of the two inferred addresses. Evaluate the historical and December coordinates using the same piecewise linear NW–SE interpolation. No nearest-center fallback or coordinate clamping to a distant cell.

## Checks

At each raw probe where all four original controls exist, interpolate the author's historical XYZ on both diagonals. For the consistency error use the greater of the two 3D distances from our recovered historical point in 8.64 µm voxels. A large discrepancy between the two reference values can limit achievable agreement. Preserve absent reference support, every refusal reason, and the maximum error. Report coverage first, including every rectangle, then conditional median and 95th percentile with NumPy's linear interpolation. For comparison, evaluate copying the original raw address directly and a global 2D affine fit from reference to catalog indices. Fit that baseline by least squares to the union of accepted corner addresses using the mean of their two projections. Require complete historical catalog cells for these comparators. Show paired comparisons on common support with coverage for each method. Do not infer performance on a new object or compare the geometric discrepancies to the 3D CT match endpoint.

The earlier exploratory check had already inspected control vertices, the example field, and area coverage. These fractional queries check software on familiar geometry. They are neither independent anatomical labels nor evidence for a reading.
