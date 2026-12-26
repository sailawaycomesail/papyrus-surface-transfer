# What changes when a brush reaches the edge?

[Use the locator](LOCATOR.md) · [All placements and refusals](results/locator/outcomes.json) · [Paired counts by scroll](results/locator/study.json) · [Real desktop strokes](GESTURE.md)

**For an edit that moves the whole field, the new rule kept the requested point strictly inside and returned the edit in 2,600 of 3,008 cases (86.4%). The previous nearest field did both in 2,332 (77.5%).** That is a gain of 268 requests, or 8.9 percentage points, on this deliberately simple edit. If the rim stays fixed, the nearest field covers more points.

## What we measured

We used the same 94 registered surfaces on five scrolls for all comparisons. Each request names a control in an existing grid. For the primary test, every control in the chosen square moved by +0.5 voxel in local Z, including the rim. We called the existing [return function](field_return.py) with `include_rim=True` and checked the complete parent against the expected float32 grid. A success requires both a strictly interior target and a successful full return. An edit elsewhere on the surface does not count.

| Placement rule | Fields within CT limits | Request strictly inside | Inside and whole-field return passed |
|---|---:|---:|---:|
| Previous exact 9 × 9 | 2,358 | 2,358 | 2,258 |
| Previous nearest 9 × 9 | 2,975 | 2,732 | 2,332 |
| New rule, 9 × 9 only | 2,573 | 2,573 | 2,573 |
| New rule, allow 7 × 7 and 5 × 5 | 2,600 | 2,600 | 2,600 |

The original nearest option picked 149 fields with the target on the edge and 94 with it outside. Another 32 requests had no complete 9 × 9 square. One proposed CT box exceeded the size limit. For a geometric inspection, nearest often remains useful.

**Where the gain came from.** Both methods succeeded on 2,309 requests. The locator alone succeeded on 291. On 286 of those, the old field already contained the target but the simulated return failed because of incomplete outer neighbors (275) or inconsistent corner normals (11). The other five gains came from two edge targets, two misses and one case without a large square.

**Where it lost.** The previous nearest method alone succeeded on 23. All had the target one control inside the rim. The stricter outer ring crossed the registration hull in 19, failed the prior scan support check in two and contained a seam in two. [Inspect the exact requests and first failing addresses](results/locator/interior.json). Neither method succeeded on the other 385. **408 supported requests were refused** by the new rule. It refused all 552 mapped but unsupported controls and 752 holes as well.

| Scroll | Supported requests | Previous exact | Previous nearest | New 9 × 9 | New adaptive |
|---|---:|---:|---:|---:|---:|
| PHerc0009B | 576 | 463 | 501 | 512 | 517 |
| PHerc0139 | 1,216 | 1,119 | 1,131 | 1,172 | 1,173 |
| PHerc0211 | 32 | 26 | 28 | 29 | 29 |
| PHerc0814 | 608 | 365 | 372 | 475 | 481 |
| PHerc1447 | 576 | 285 | 300 | 385 | 400 |

Each result column counts strict inclusion plus successful whole-field return. These are correlated requests on known grids, with unequal counts per scroll. They do not estimate an independent user success rate.

### Keeping the rim fixed

After the primary comparison we tried moving only the requested control, then all interior controls, by +0.5 Z. In [both follow-up checks](locator_interior.py) every strictly contained point passed with the default rim protection. That gives the previous nearest field 2,732 usable requests versus 2,600 for the locator. **Use the earlier inspector if you can leave the rim alone.** Arbitrary motion, repeated strokes and larger changes may give different results.

### View retained

The locator shifted 361 centers. These retained a median of 63 out of 81 addresses in the requested view, with a range of 25–72. A shift can be up to three grid steps per axis. Across all placements, 2,235 kept the full centered 9 × 9. Fourteen placements used 7 × 7 and 13 used 5 × 5. Retention counts the intersection of two control squares, including any requested out-of-bounds addresses in the denominator. Grid offsets do not measure physical distance along the papyrus.

## Request selection and placement

We used the earlier grid-center work to develop the outer-ring rule. We fixed the rule and [request sampler](locator_requests.py) before scoring these new addresses. This is an internal holdout on already studied surfaces. The masks, registrations and earlier midpoint tests were available during development. No new accuracy labels were collected.

- Use the existing [inventory order](results/inspection/index.json). Reserve the 94 earlier editable windows, the five published field windows, the old inspection and nearest centers and the integer midpoint. Draw at most 32 supported, 8 mapped-but-excluded and 8 missing controls on each grid. Use SHA-256 of `field-locator-v1|SAMPLE|SEGMENT|GROUP|DRAW` as an unsigned big-endian integer modulo the length of the remaining row-major list. Remove each drawn position. See [the frozen addresses](results/locator/requests.json).
- Compare exact and row-major nearest complete eight-cell squares under the original classifier. Both may lack an exterior ring. Apply the original padded CT box and precision constraints. The new `--exact` switch also requires the ring, so it differs from that earlier exact baseline.
- Prefer radius 4, then 3, then 2. For each candidate require the target strictly inside, every control supported and every cell open through one additional ring. At each size minimize squared row and column distance, then row, then column. Check the original 24-voxel margin, 16-alignment, volume bounds, exact translation, 640-voxel side and 64 Mi-voxel limit on the editable crop. The extra ring stays in the parent. Planning reads local geometry, masks and pinned dimensions. It does not download a scan or guarantee future CT availability.
- The fast search uses an integral image of blocked cells and local extrema. [An independent implementation](compass_oracle.py) enumerates rectangles and checks each directly. It shares the source classifier and return function. Both it and the browser agreed with all 4,312 decisions including refusals. The 2,600 accepted requests represent 2,598 distinct squares. Of these, 26 intersect a previous starter square. No requested control was in one. [Audit results](results/locator/audit.json).

## Real CT and native stores

We took the first accepted shifted request in draw order on each scroll, without changing the field when it was small. All five crops came from actual level-zero CT. A separate test used every fixed [starter](STARTERS.md).

| Scroll | Requested row, column | Field center | Local row, column | Side | Requested positions retained |
|---|---|---|---|---:|---:|
| PHerc0009B | 25, 18 | 25, 19 | 4, 3 | 9 | 72 |
| PHerc0139 | 337, 253 | 334, 253 | 7, 4 | 9 | 54 |
| PHerc0211 | 15, 48 | 16, 48 | 3, 4 | 9 | 72 |
| PHerc0814 | 144, 750 | 147, 752 | 1, 2 | 9 | 42 |
| PHerc1447 | 8, 61 | 9, 62 | 1, 1 | 5 | 25 |

Both the native builder and [stock desktop importer](FIELD_DESKTOP.md) produced usable fields. We compared all 349 controls and the full decoded CT crops, then used `harbor_edit --at` on disposable copies to change **only the requested control** by +0.5 Z. Export, return, restore and comparison with the exact original parent succeeded in all five cases. Each edited copy also rejoined a fresh full project beside the original. The 99 resulting surface bindings across those projects rejected a wrong volume ID. [Per-case hashes](results/locator/native.json).

The [94 template checks](results/locator/starters-native.json) also exercise a copied center edit and a separate simulated whole-field return. For the [four PHerc1447 fields](results/locator/small.json) without an earlier 24-cell inspection square, we separately ran the desktop brush and saved and reopened each. Those strokes moved all 268 controls, including 112 on the rim. No outside controls changed. The [paired desktop experiment](GESTURE.md) uses a different set of addresses. The native single-point displacement is a software test. Brush direction and magnitude depend on the application and the input.

These checks measure edit transport and field placement. A mechanically valid surface can still be on the wrong sheet. Restoring here means recovering the original version. Simply subtracting a displacement can lose precision. The method does not establish anatomical correctness, valid ink or a new reading.

## Reproduce

Run from the **full** v2.20.0 checkout with the [pinned environment](requirements.txt). Use new output paths. The following comparison is offline.

```bash
python -m unittest test_field_locator test_compass_oracle test_field_starter test_field_desktop test_field_tools
python locator_requests.py ../requests.json
cmp ../requests.json results/locator/requests.json
python locator_benchmark.py ../measured
cmp ../measured/study.json results/locator/study.json
cmp ../measured/outcomes.json results/locator/outcomes.json
python locator_interior.py ../interior.json
cmp ../interior.json results/locator/interior.json
python locator_audit.py ../audit.json
cmp ../audit.json results/locator/audit.json
python locator_pairs.py ../pairs.json
cmp ../pairs.json results/locator/pairs.json
```

For the CT and native checks, [build the three CPU tools](PROJECT_BUILD.md#build-the-cpu-tools) from this version. Set `tools` to their directory and `image` to the [verified AppImage](FIELD_DESKTOP.md). The starter run uses hundreds of MB of public CT ranges and creates temporary full projects in sequence. Drop `--fetch` to use cached data only. The desktop comparison and HTML rebuild below use those caches.

```bash
python locator_native.py ../native.json --tools "$tools" --cache ../probes --fetch
cmp ../native.json results/locator/native.json
python locator_native.py ../desktop.json --tools "$tools" --cache ../probes --appimage "$image"
cmp ../desktop.json results/locator/native.json
python locator_native.py ../starters.json --tools "$tools" --cache ../starters --starters --fetch
cmp ../starters.json results/locator/starters-native.json
python locator_view.py ../locate.html --cache ../starters --probes ../probes
cmp ../locate.html results/locator/locate.html
```

The viewer samples the control mesh at 24 intervals per cell, splitting from upper left to lower right and using trilinear CT interpolation at each location. It intersects those same triangles with the integer Z plane nearest the center. XY uses a single original slice. Each image maps its own 1st and 99th percentiles to black and white. Use full precision before rounding pixels. The displayed intensity limits are rounded to two decimals. Browser scaling can change the displayed raster. The inline data, CT hashes and controls are the references.

The Vesuvius Challenge and contributors supplied the CT and surfaces. See [data terms and changes](DATA.md) for the CC BY-NC 4.0 derivatives and [LICENSE](LICENSE) for the original MIT software. OpenAI Codex agents conducted the experiments. Independent implementations share inputs and do not constitute independent human review.
