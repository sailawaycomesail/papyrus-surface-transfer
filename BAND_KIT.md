# Try the CT band tool on a CPU

**The demo uses a real PHerc0841 crop with a simulated outage.** It erases 96 consecutive slices from one copy and takes the missing positions from a second, intact copy. No network, credentials, GPU or checkpoint are needed for the demonstration after installing dependencies. The ZIP contains no restricted PHerc1667 scan data.

Unpack into a new directory. Run the following commands there on Linux with Python 3.14. Installation needs internet access unless the wheels are cached.

```bash
sha256sum --check --quiet SHA256SUMS
python3.14 -m venv .venv
PY=.venv/bin/python
"$PY" -m pip install -r requirements.txt
"$PY" -m unittest test_band_guard test_band_calibrate test_band_project
"$PY" band_demo.py demo
"$PY" band_study.py
```

Open `demo/review.html` locally in a browser. The left panel starts inside a simulated gap. Scroll across the gap boundary to see where the two sides agree. Use the depth section to follow the same structure through the crop. The demo reopens each output TIFF, verifies all 96 replacement planes against the intact input and writes three level-zero Zarr views. `band_study.py` summarizes the published table only. It does not retrieve or regrade the 2023 scans unless a private cache is supplied.

## Apply the filter to local data

Use registered, C-order NumPy arrays shaped `(z, 128, 128)`, up to 1,024 slices. Provide a uint8 masked crop and either an already matching uint8 source or a native-endian uint16 source with a verified integer conversion. For example, the following recipe uses an absolute origin and a half-open interval in **parent** coordinates. Replace the example values to match your own data.

```bash
"$PY" band_guard.py published.npy original.npy inspection \
  --origin 1000 768 512 --span 1064 1128 --pitch-um 9.366 \
  --name "Local crop" --credit "Local test only" --zarr
"$PY" band_view.py inspection --out inspection.html
```

For a uint16 source, first run `"$PY" band_calibrate.py raw_flank.npy paired_flank.npy` on aligned visible data. Add the returned `--low` and `--width` values when running `band_guard.py` with a uint16 original. A nonunique or inconsistent conversion stops the fit. Keep separate data for validation.

Both visible ends must contain at least 16 slices. All observed pixels inside the band must be zero. Every alternate plane must contain signal after conversion. Both flanks must match byte for byte, and a shift in either direction must change at least one byte on each interior flank. The check does not guarantee that the missing region had the same spatial mask or that a different transformation could not also fit.

`support.tif` is 1 wherever the alternate supplied a value, **including true zero values**, and 0 everywhere else. Keep the support file, report and original data. Inspection volumes are local crops. Their raw indices begin at zero. Add the ZYX origin in `report.json` to recover parent indices. Keep locally generated HTML and exports under the same restrictions as the underlying CT.

[Read the comparison](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.18.0/BANDS.md) · [Reproduce the 2023 tests](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.18.0/BAND_REPLAY.md) · [Open the Zarr views](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.18.0/BAND_PROJECT.md)

## Credits and boundaries

The included PHerc0841 example uses the [Vesuvius Challenge data](DATA.md), CC BY-NC 4.0, volume 20250821151531. It is a crop of the first-level CT in the repository’s bridge kit B. We inserted a synthetic gap for demonstration. For the separate quantitative checks we used EduceLab-Scrolls, copyright EduceLab / University of Kentucky, [Parsons et al. (2023)](https://doi.org/10.48550/arXiv.2304.02084). The [EduceLab-Scrolls terms](https://dl.ash2txt.org/LICENSE.txt) apply separately. No text or ink is identified. Original software and prose are [MIT](LICENSE). OpenAI Codex agents implemented and tested the work. No independent human verification or endorsement.
