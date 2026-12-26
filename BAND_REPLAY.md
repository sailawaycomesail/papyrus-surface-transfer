# Reproduce the PHerc1667 CT checks

[Results and scope](BANDS.md) · [Example and local inputs](BAND_KIT.md) · [Calibration](BAND_CALIBRATION.md) · [Interactive review](BAND_VIEW.md) · [VC3D](BAND_PROJECT.md)

[Villa issue #3146](https://github.com/ScrollPrize/villa/issues/3146) describes blanks in two masked scans. The study asks whether a second representation of each scan can supply corresponding values in a **separate inspection crop**. It does not patch the remote data or reconstruct the publisher’s missing spatial mask.

## Inspect the published numbers offline

Run these commands at the repository root with the [pinned requirements](requirements.txt), or in the [small CPU kit](BAND_KIT.md) with its own dependencies.

```bash
python band_study.py
python band_demo.py demo
python band_project.py demo --verify
```

The first command checks the [input ledger](results/bands/sources.json), case order and basic consistency of [study.json](results/bands/study.json), then prints totals. Each error triple lists differing bytes, sum of absolute errors and maximum absolute error. Divide summed absolute errors by the number of evaluated voxels to recover the means. The demo uses a **different specimen**, a PHerc0841 crop with a simulated outage. Open `demo/review.html` locally.

## Optional replay from the archived scans

Only use the following commands if authorized under the [EduceLab-Scrolls terms](https://dl.ash2txt.org/LICENSE.txt). Keep downloads, local copies, figures and exported data private and outside any source checkout. The kit contains no EduceLab-Scrolls imagery. The first fetch for one crop takes tens of MB. Recomputing the whole table requires about 1.28 GB of inputs and reuses verified files.

```bash
umask 077
LAB=$(mktemp -d)
echo "$LAB"
python band_source.py A "$LAB/band" --cache "$LAB/inputs" --fetch --zarr
python band_project.py "$LAB/band" --verify
python band_view.py "$LAB/band" --out "$LAB/band.html"
python band_study.py --cache "$LAB/inputs" --fetch
python band_study.py --cache "$LAB/inputs"
```

The last two commands require equality of every row and both calibrations to the published results. The last one disables network access in the reader. Reuse the same cache path to resume an incomplete fetch. `band_source.py` defaults to the center tile. For another registered crop, supply its band letter and `--tile Y X` from a perimeter row, and choose a new output path. The tool stops on failed alignment or source checks. An observed refusal is a result.

## Sampling and coordinates

The [reader](band_source.py) pins four level-zero Zarr headers and 456 chunk responses. All arrays are in ZYX order with 128³ chunks and a fill value of zero. A null digest denotes one of 76 masked chunks with a recorded HTTP 404. During a fetch only the recorded 404s may return 404. A missing local file, timeout, revised response or missing alternate never silently becomes a plane of zeros.

| PHerc1667 volume | Pitch | Masked shape ZYX | Original shape ZYX | Center Y, X | Calibration Z chunk | Low | Width |
|---|---:|---|---|---|---:|---:|---:|
| 20231117161658 | 7.910 µm | 11173 × 3340 × 3440 | 11174 × 3340 × 3440 | 13, 13 | 32 | 12240 | 47200 |
| 20231107190228 | 3.240 µm | 26132 × 7960 × 8120 | 26391 × 7960 × 8120 | 31, 31 | 13 | 12460 | 48800 |

Coordinates start at zero. The full depths differ. We tested direct index correspondence in the sampled windows only. For each scan we fit one integer conversion on the positive observed values of the indicated center chunk. Using signed arithmetic, compute `clip((raw - low) * 255 // width, 0, 255)`. [The fit](band_calibrate.py) requires a unique solution within its stated family.

1. **Development.** Inspect the center column of each scan, determine [five half-open Z intervals](BANDS.md) and fix the conversion and alignment. Exclude these five center examples from both evaluations.
2. **Actual gaps.** For each interval use the other eight tiles of a 3 × 3 grid around the center with stride 3 chunks for the coarse scan or 7 for the fine scan. Use every XY pixel in each tile and 64 adjacent planes on either side. The tool requires an entirely blank band, a nonempty converted source on every replacement plane and exact agreement on both flanks, including zeros. On each flank the two one-plane shifts must each disagree somewhere on its inner 62 planes.
3. **Planned controls.** After seeing some perimeter failures, define a second test on separate XY columns. For each band use the Z chunk containing its first blank slice, at indices 32, 13, 18, 86 and 150 respectively. From a center `(c,c)` use Y in `{c-h,c+h}` and X in `{c-h,c,c+h}` with `h=2` or `4` for the coarse or fine scan. Keep local planes [4,116), hide [28,92) in a copy and provide only that copy and the original 16-bit data to the filter. This leaves 24 visible planes on each side. Compare against the hidden bytes after the decision. Interpolation uses the two nearest bordering planes at offsets 27 and 92, with round-to-nearest arithmetic.

The 40 real gaps cover 218,103,808 observed zeros. Both adjacent planes contained signal in 38 cases. Of 78,186,484 **positive** flank observations, all agreed with the conversion. Four crops had disagreements at observed zeros. For the 36 accepted crops, count gaps inside absent files by intersecting each `[128*z,128*(z+1))` for `z` in `masked_absent` with its band, then multiply the total length by 128². Subtract this count from 186,646,528 to obtain 75,497,472 positions inside existing files.

The controlled comparison uses identical positions across methods in the 27 accepted cases. The other three cases remain visible in the table. Two had stored references and one (band B, Y 27, X 35) was a missing file. Its zero-filled reference is a storage convention, so its error counts cannot measure recovery. The fine scan repeats XY columns at different depths, so the trials are correlated. Agreement on intact pairs cannot verify what was inside the actual gaps or establish text recovery.

## Credits

The PHerc1667 checks used **EduceLab-Scrolls**, copyright EduceLab / The University of Kentucky. See [Parsons et al. (2023)](https://doi.org/10.48550/arXiv.2304.02084) and the [archive terms](https://dl.ash2txt.org/LICENSE.txt). The separate PHerc0841 demo uses [Vesuvius Challenge data under CC BY-NC 4.0](DATA.md). OpenAI Codex agents performed the research, implementation and tests. Original software and documentation are [MIT](LICENSE).
