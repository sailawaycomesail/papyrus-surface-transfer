# When a saved edit outgrows its CT

[Inspect the same surface in three crops](SUPPORT_VIEW.md) · [Try the two real exports](SUPPORT_QUICK.md) · [Check your own field](SUPPORT_RENDER.md) · [All 16 edits against source CT](SUPPORT_WIDE.md)

At field (108, 69) on segment `20250902170447`, a center brush moved the controls by at most 2.47 fine voxels. All 25 still fit. On the +51.84 µm plane, **16 samples went past the edge of the CT**. All 16 returned nonzero bytes. At raster row 78, column 311, the tight crop gave 102. Using the rest of the same CT blocks gave 133. Shifting the crop independently also gave 133.

![Two saved edits at one papyrus field, showing the original render, extension and shifted check](results/support/preview.png)

These illustrations were selected after inspection. This tests a local rendering workflow on a masked scan. The same surface is held fixed for each comparison. A difference here does not tell us if an edit was accurate, if a point is on the right sheet or if a mark is ink.

## How the fields and edits were chosen

The [eight-field trial](SUPPORT_TRIAL.md) selected a fresh site on each fine mesh before collecting CT. Six sites had geometry likely to expose an edge after a synthetic translation. The other two had no filter on the outside count and still had to meet the other geometry conditions. Both happened to expose an edge. The [local edit protocol](results/support/protocol.json) fixed the modes, selection, reference order and exclusions at 17:19:33 UTC, before the first new request at 17:19:45 UTC on 26 December 2026. The records are local, with no external timestamp. The earlier development field is excluded. None of these fractions estimates a typical failure rate in the scroll.

The unedited surfaces had zero outside samples. Each field then provided three separate tests.

* **Stress** moves every control three fine voxels in the selected Y direction. This synthetic case was the primary geometry challenge.
* **Center** (`saved`) applies 48 positive brush pulses at local control (2, 2) in stock VC3D.
* **Directed** applies 68 pulses near the chosen edge. Pick the control furthest in the target Y direction, break ties in row-major order and clamp both indices to 1 through 3. Use the initial hover normal to push or pull toward that edge.

The two real sessions alternated order across fields and used independent fresh copies. We checked the initial coordinates and identity, acknowledged pulses, saved, reopened and compared the stored coordinates with the complete export. The first center session timed out taking a screenshot before editing was enabled. It issued no brush command. We restarted once from a clean copy and retained all 16 resulting sessions. No ambiguous stroke was repeated. The application can autosave, so a version number alone cannot count strokes. Automated sessions are internal workflow tests. They give no evidence of independent user adoption.

## What was compared

Every returned grid passed both placement checks including its rim. For each mode the [support calculation](SUPPORT_PLAN.md) checks the five signed planes, 312 × 312 pixels each, before and after editing. Each stack contains 486,720 positions. A strictly negative distance to an outer voxel-center plane counts as outside. Extension also protects a 0.001-voxel safety margin. We count raw bytes on every plane, including unchanged intensities and zeros.

We ran the [stock renderer](FINE_NATIVE.md) on the original tight CT for diagnosis. The recovery uses the same source blocks, preserves every original voxel, and can move the render origin only when both control grids remain exact. A third box shifts the original by four Y voxels in the chosen direction. For real edits only, if necessary, we try +2, −2 and −4 relative to that direction in order. The reference needs exact world controls and enough CT for every edited ray. This check shares the native renderer and scan with the first two boxes. It is a consistency check.

| Mode | Fields | With outside samples | Extended | Unchanged | Blocked | With a usable native pair |
|---|---:|---:|---:|---:|---:|---:|
| Center | 8 | 2 | 1 | 6 | 1 | 5 |
| Directed | 8 | 8 | 7 | 0 | 1 | 5 |
| Synthetic stress | 8 | 8 | 8 | 0 | 0 | 8 |

For the original, planned comparison, both recovery and shifted check have to be available. The counts below are **restricted to those pairs**. Each difference compares an edited render to the shifted reference for that same edited surface.

| Mode | All outside | Paired outside | Tight unequal | Tight error ≥ 2 | Tight zeros | Max error | Unequal after recovery |
|---|---:|---:|---:|---:|---:|---:|---:|
| Center | 165 | 16 | 16 | 14 | 0 | 31 | 0 |
| Directed | 7,298 | 2,704 | 2,684 | 2,632 | 171 | 134 | 0 |
| Synthetic stress | 6,136 | 6,136 | 6,106 | 6,015 | 1,547 | 183 | 0 |

The ten paired real edits include six with samples outside and four without. Inside the original CT, the tight versus recovered counts of one-level differences from the shifted check were 27 versus 30 for center, 26 versus 42 for directed, and 38 versus 74 for stress. All inside errors were at most one intensity level. Matching the outside bytes does not imply pixel identity throughout the image.

## Account for the six unmatched saves

Three fields lacked an exact shifted check for either real edit. At `20250902171204` the center crop still fit and the directed edit was blocked. At `20250904233748` the center was blocked and the directed edit could extend. At `20250905172054` the center fit and the directed edit could extend. Both refusals prevent a change in a float32 control during rebasing. The blocked edits account for **154** outside samples.

We added a [separate full-source check](SUPPORT_WIDE.md) after seeing these gaps. It uses SciPy on the original blocks and includes all 16 real edits. Of 7,463 outside samples, the tight renders disagreed with this reference at 7,427. In the 14 eligible cases, 7,273 of 7,309 outside samples differed before recovery and **zero of 7,309** differed afterward. Six of those cases were already in bounds. The remaining two blocked edits have no recovered render. These are overlapping views of the same edits and must not be pooled as independent trials.

## Reproduce the comparisons

Use [the project environment](USAGE.md#install). The first three commands work offline from the checkout. They check [the exports](results/support/exports.zip), [all 24 records](results/support/measurements.json), the [paired case order](results/support/cases.json), [raw arrays](results/support/stacks.npz) and the separate wider comparison. The saved TIFXYZ exports let you repeat the measurements without duplicating GUI timing. The live desktop stores are excluded.

```sh
python support_trial.py --verify
python support_study.py --verify
python support_wide.py --verify
```

For replay from CT, [populate the bounded cache](SUPPORT_TRIAL.md) and use the [tested Linux image](FIELD_DESKTOP.md). These commands perform no downloads. Omitting the image skips the stock renders. With it the study repeats every eligible native comparison and the supplement verifies the additional renders.

```sh
python support_study.py --verify --cache fine-cache --appimage /path/to/VC3D.AppImage
python support_wide.py --verify --cache fine-cache --appimage /path/to/VC3D.AppImage
```

The portable sampler was added after the native comparisons. Against the released supported native stacks, it differed at 379 of 8,760,960 positions by one level and none by more. The source replay enforces the one-level maximum as a regression check. This observed bound is specific to this material.

Credit the Vesuvius Challenge and contributors for PHerc0343P, volume `20260304131111`, and the surface data. Retain [DATA.md](DATA.md) and [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) terms for derivatives. OpenAI Codex agents developed and ran the software, desktop trials and analysis and drafted this text. Original code uses the [MIT license](LICENSE).
