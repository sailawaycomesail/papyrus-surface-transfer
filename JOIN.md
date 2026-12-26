# Combine saved edits on one papyrus surface

Two people can start from different local CT crops and edit the same parent surface. [field_join.py](field_join.py) checks each save against the original geometry, compares the proposed positions at every shared address, then checks the faces formed by **all** the edits together. It writes a new full-sized TIFXYZ only when all checks pass. It never selects a winner between different proposals.

The check runs offline from a checkout with [the Python dependencies](requirements.txt) installed. Use an untrimmed TIFXYZ export or a supported closed VC3D store for each edit. Save and close VC3D first. Keep the original `field.json`, local and parent TIFXYZ folders and `ct.zarr` from each field together. Your existing projects and input edits stay in place.

## Try two real brush strokes

These commands use two published PHerc0211 fields on segment `20261028201525`. They combine the [v2.19.0 field](results/projects/PHerc0211-field.zip) and the locator field from the [v2.20.0 pair](results/locator/PHerc0211-pair.zip). Run from the checkout root. Choose fresh working directories. Extracted projects contain clean stores and separate test edits. You do not need to open VC3D.

```bash
python -m zipfile -e results/projects/PHerc0211-field.zip ../seed
python -m zipfile -e results/locator/PHerc0211-pair.zip ../pair
python field_join.py \
  --field ../seed ../seed/brush.tifxyz \
  --field ../pair/locator ../pair/locator/brush.tifxyz \
  --include-rim > ../decision.json
```

The default is a dry run. Inspect `../decision.json`. Both of these particular strokes moved their field edges. **Inspect any boundary edit before adding `--include-rim`.** This option checks all adjoining parent cells. A missing neighbor can still block the return. See the [paired brush example](PAIR_KIT.md) for a refusal.

To write the result, repeat the same check with a new output path.

```bash
python field_join.py \
  --field ../seed ../seed/brush.tifxyz \
  --field ../pair/locator ../pair/locator/brush.tifxyz \
  --include-rim --output ../combined > ../check.json
```

Expect `status` of `ok`, **162 changed controls**, 200 affected cells and zero shared cells. The two strokes are separated on the same grid. The new folder contains `join.json` and `20261028201525-smooth-on-20261223201402-field-dc73df7fd6ac.tifxyz`. Its full XYZ SHA-256 is `dc73df7fd6ac08c7ff59ad64d4dc9107d7ab92da6912fc7ec7a74b3d1540db94`. All 3,380 missing controls remain missing. For this example the largest change in an edge length is about 0.0566 voxel. These strokes test file handling and geometry. They have no independent assessment of tracing quality.

For a **deliberate conflict**, try two different saves of the first field.

```bash
python field_join.py \
  --field ../seed ../seed/brush.tifxyz \
  --field ../seed ../seed/example-edit.tifxyz --include-rim
```

Both edits pass alone. They disagree at parent row 42, column 149. The command returns status `conflict` and exit code 1. Inspect both XYZ proposals in `conflicts`. No partial surface is written. Review the disputed control and make a consistent new edit before trying again. Reversing the input order does not resolve the disagreement.

## Use prior return directories

If you have already used [field_return.py](field_return.py), pass one `--part FIELD RETURN EDIT` triple per result. Supply a minimum of two. The following commands reproduce the first example.

```bash
python field_return.py ../seed ../seed/brush.tifxyz ../a --include-rim > ../a.json
python field_return.py ../pair/locator ../pair/locator/brush.tifxyz ../b --include-rim > ../b.json
python field_join.py \
  --part ../seed ../a ../seed/brush.tifxyz \
  --part ../pair/locator ../b ../pair/locator/brush.tifxyz \
  --output ../verified > ../verified.json
```

Each existing return directory must contain only the original `return.json` and its one exported parent TIFXYZ. Keep the original edit as well. Full-scan float32 coordinates can lose some of a local displacement during translation. Replaying from the saved local edit allows exact checks of motion and rounding, including the byte-for-byte JSON report and all the decoded returned XYZ values. The program repeats the surrounding-cell check for any previously accepted rim move. `--include-rim` is for direct `--field` inputs only.

A closed `surfaces.vcobj` may replace an edit path in either workflow. Use it only if it still contains the intended revision. Never delete lock or journal files to bypass a refusal. With `--field`, intermediate returns live in temporary storage until the check finishes. Allow space for one full decoded grid per input plus the result. Use a new output directory outside the input folders.

## Read the decision

| Status | Exit | What happens |
|---|---:|---|
| `ok` | 0 | A dry run reports the proposed geometry. With `--output`, the program also writes a new TIFXYZ and `join.json`. |
| `conflict` | 1 | Two or more distinct final XYZ triples were proposed at the same address. The check stops before testing the combined faces. |
| `unsafe` | 1 | The combined moves fail a geometric check. Inspect `unsafe_cells` for the upper-left parent address of each failed quad. |
| `invalid` | 2 | A supplied field, saved edit, prior return or destination failed validation. Inspect `reason`. |

Indices are zero-based. Edits are keyed by parent row and column. A part may leave a control untouched while another moves it. The accepted float32 XYZ values in the returned parents determine agreement. Identical final triples count once. Distinct local movements can round to the same final position. The informational `pre_rounding_differences` count and `pre_rounding_differences_rc` list identify these addresses. Check the original edits when the difference matters. Both original files are preserved. Repeating an identical input does not change the result. The report lists unique parts by stable content ID, then addresses in row-major order. Each proposed position links to the part IDs that produced it. On a conflict, `changed` counts only the unambiguous addresses. The grid hash and directory remain null for every refusal.

`affected_cells` counts distinct quads touching a proposal. `shared_cells` counts quads touched by distinct parts, including matching proposals at one address. The list `shared_cells_rc` gives their upper-left corners. `deformation` summarizes all affected cells. `shared_deformation` restricts the same calculation to shared cells when present. The largest change of edge length and the largest vector difference in the motions of adjacent endpoints are in voxels. `worst_edge_rc` identifies the latter edge. These two measurements can differ when an edge rotates.

## Checks and limits

The program verifies the [scan bindings](results/projects/remote.json) against a fixed checksum and checks each selected grid manifest using the binding. It checks the parent file hashes, scale and shape, the complete local coordinate transformation, level-zero crop frame, field and surface IDs and the decoded CT checksum in each original field. This checks the locally supplied CT against its field record. It does not download or independently authenticate CT bytes against the remote scan. Work from trusted field and edit files.

After checking the individual returns, the program tests all incident quads together. It requires complete corners, a squared normal length above 0.0001 at each corner, positive dot products with the original normals and positive mutual dot products among the four new corner normals. Adjacent moves can jointly collapse or reverse a cell even if each passes by itself. Local and rounded parent motions must each stay within four voxels. A passing result does not rule out global self-intersections, wrong-sheet edits, registration errors or changes in the interpretation of ink. Revisit any dependent labels or predictions before using them.

The TIFXYZ uses the original scale, a new bounding box and the original grid ID followed by `-field-` and the first 12 hexadecimal digits of the output hash. Hashes cover row-major little-endian float32 XYZ triples, including holes. Use the full hash for comparisons. Check `python -m unittest test_field_join` for real and synthetic replay examples. If the manifests live in another copy of the checkout, supply `--results PATH` pointing to its `results` directory.

The [Vesuvius Challenge and contributors](DATA.md) supplied the scans and surface geometry. These transferred, cropped and test-edited data are CC BY-NC 4.0 derivatives. The original code and guide are [MIT licensed](LICENSE). OpenAI Codex agents performed the automated checks. No independent human verification is claimed.

## See your own edits

From a full checkout with the [Python dependencies](USAGE.md#install), create a local viewer for two saves on the same parent. For a first example, use a new destination for each command.

```bash
python -m zipfile -e results/aim/PHerc0211-join.zip ../demo
python join_view.py ../my-review.html \
  --field ../demo/09-locator ../demo/09-locator/brush.tifxyz \
  --field ../demo/10-locator ../demo/10-locator/brush.tifxyz --include-rim
```

Open `my-review.html` in a browser. Switch between the original surface and the saved positions, inspect the XY cuts and select a control to read the movement. To use your own edits, replace each pair of paths with an original field directory and its untrimmed export or closed `surfaces.vcobj`. Omit `--include-rim` unless you have inspected the boundary moves and want to check the surrounding cells. The viewer runs locally and embeds derived CT images and geometry in the output. Share it only if you have permission to share the underlying material.
