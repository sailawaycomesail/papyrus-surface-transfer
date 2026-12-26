# Inspect a clipped CT render offline

Download [view.html](results/support/view.html) and open the file in a current browser with JavaScript enabled. The file contains all 18 matched comparisons. It reads no local project, contacts no server and needs no scan credentials. A [static preview](results/support/preview.png) shows the opening comparison.

## Inspect two saved edits at one center

We chose segment `20250902170447`, control (108, 69), after seeing the edge differences. The two VC3D sessions started from the same field. They used different brush positions and pulse counts. Each comparison holds its own edited surface fixed in the scan.

| Choose | Offset | Render row, column | Original byte | Extended byte | Shifted check |
|---|---:|---:|---:|---:|---:|
| Directed brush, 68 pulses | +51.84 µm | 91, 311 | 0 | 134 | 134 |
| Center brush, 48 pulses | +51.84 µm | 78, 311 | 102 | 133 | 133 |

The first example shows how the crop can produce a zero. The second shows why looking only for zeros misses clipping. Select **Center brush** to move directly between these examples. **Synthetic** uses a translation of all 25 controls on real CT.

* **Original** uses the edited grid with the project's original CT. **Extended** adds real neighboring voxels for rendering. **Unchanged** repeats the original when the plan required no extension. **Shifted** checks the same positions in a separate crop from the same acquisition.
* Choose an offset and select a point in **Full plane**, a zoom or the row profile. Arrow keys move one pixel and Shift plus an arrow moves ten. The profile and the numbers below the zooms use raw bytes, even when **Detail 0–128** clips bright pixels for display.
* Gold frames locate the zoom and selected pixel. Orange marks positions outside the original voxel centers according to the [sampling model](SUPPORT_PLAN.md). A dot on a depth button marks an affected plane. **Next outside** visits these positions in plane, row and column order.
* **Peak difference** selects the greatest absolute original versus shifted difference among outside positions, with ties broken in that same order. Cases with no outside positions open on plane 2 at (156, 156). All indices start at zero.

## What is missing

The [study](SUPPORT_STUDY.md) attempted three comparisons on each of [eight selected fields](SUPPORT_TRIAL.md). Two extensions were blocked because changing the origin could change control coordinates or rounded addresses. They include a center edit with 149 modeled outside samples and a directed edit with five. Four other edits lacked a usable shifted check. The viewer lists all six separately. None counts as agreement.

| Motion | Paired attempts | Outside positions | Original differs from check | After differs from check |
|---|---:|---:|---:|---:|
| Synthetic translation | 8 of 8 | 6,136 | 6,106 | 0 |
| Center brush | 5 of 8 | 16 | 16 | 0 |
| Directed brush | 5 of 8 | 2,704 | 2,684 | 0 |

These counts include all five planes. A position counts once for each signed offset at which it falls outside. At other positions, one-level differences remain between the final and shifted renders. The shifted crop checks numerical agreement on the same scan. These selected, overlapping samples cannot establish a typical failure rate, sheet identity or text.

## Rebuild from the checkout

Use the [installed environment](USAGE.md#install) at the repository root. Output names must be new. All commands run offline.

```sh
python support_view.py --verify
python -m unittest -v test_support_view
python support_view.py --output my-view.html
python support_view.py --preview my-preview.png
```

The builder checks [case order](results/support/cases.json), [native stacks and masks](results/support/stacks.npz) and [measurements](results/support/measurements.json). It checks all 72 array hashes and recomputes sample counts, absolute errors and maxima inside and outside the original crop. Each packet stores reversible spatial differences, two render differences modulo 256 and one packed Boolean mask. The browser uses local DEFLATE decompression. The verification command compares both generated files byte for byte. Different zlib or Pillow builds can affect encoded bytes.

The [Vesuvius Challenge and contributors](https://scrollprize.org/data#how-to-cite) supplied the [PHerc0343P masked scan](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/volumes/20260304131111-2.215um-0.4m-111keV-masked.zarr/0/.zarray) and geometry. Retain [credits](DATA.md) and [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) conditions for data and derivatives. OpenAI Codex agents ran the comparisons and built this viewer. Original code is under [MIT](LICENSE).
