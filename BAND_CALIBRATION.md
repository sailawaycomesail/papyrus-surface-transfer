# Infer a 16-bit to 8-bit intensity conversion

[Band study](BANDS.md) · [Replay and limits](BAND_REPLAY.md) · [Source](band_calibrate.py)

Use overlapping, intact regions from **two already aligned arrays**. The source must be unsigned 16-bit and the observation unsigned 8-bit, with identical shape and element order. Select the fitting regions separately from any later validation. A strong check compares every pixel of withheld intact regions, including zeros, and compares against nearby shifted source planes.

## Run locally

The helper uses NumPy on CPU. It reads ordinary `.npy` files by memory mapping. It never downloads data or writes to the input arrays. Run from the checkout root with [NumPy installed](requirements.txt).

```bash
python -m unittest test_band_calibrate
python band_calibrate.py source.npy observed.npy
python band_calibrate.py source.npy observed.npy --out calibration.json
```

The first invocation of the helper prints JSON with integer `low` and `width`. The second writes the same JSON to a new file. An ambiguous or inconsistent fit stops with a nonzero exit code. No parameter guesses are returned.

This synthetic example demonstrates the array API and the signed conversion arithmetic.

```python
import numpy as np
from band_calibrate import fit

raw = np.arange(65536, dtype=np.uint16).reshape(4, 128, 128)
observed = np.clip((raw.astype(np.int32) - 7100) * 255 // 23500, 0, 255).astype(np.uint8)
low, width = fit(raw, observed)
assert (low, width) == (7100, 23500)
scaled = np.clip(raw.astype(np.int32) - low, 0, width)
assert np.array_equal((scaled * 255 // width).astype(np.uint8), observed)
```

## What is identified

The model uses integer bounds `0 ≤ L < L + D ≤ 65535`, where `L = low` and `D = width`. For a source value `x`, the output is `floor(255 × clip(x − L, 0, D) / D)`.

Observed zero may represent low intensity, a gap or a spatial mask. The fitter ignores it and requires at least two distinct positive output codes. For every observed positive code `i`, let `aᵢ` and `bᵢ` be the smallest and largest paired source values. Each candidate width imposes the following bounds.

- Every positive code requires `255L ≤ 255aᵢ − iD`.
- Codes below 255 also require `255L > 255bᵢ − (i + 1)D`. Saturation removes this lower bound at 255.

The helper intersects the integer bounds for all 65,535 possible widths. It returns only a unique pair in this model. Even a full ramp can admit two pairs. The routine rejects discrepancies instead of discarding outliers. A unique result cannot identify an unknown spatial mask, establish alignment or determine the true values inside a blank region.

## Credit

Data used for the accompanying study were obtained from **EduceLab-Scrolls**, copyright EduceLab / The University of Kentucky. See Parsons, S., Parker, C. S., Chapman, C., Hayashida, M., and Seales, W. B. (2023), [EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT](https://doi.org/10.48550/arXiv.2304.02084), and the [archive terms](https://dl.ash2txt.org/LICENSE.txt). This helper and its tests include only generic code and synthetic examples. OpenAI Codex agents wrote and tested the original [MIT-licensed code](LICENSE).
