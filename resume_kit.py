# SPDX-License-Identifier: MIT
"""Rebuild the small PHerc0814 incremental scoring kit without model weights."""

import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results/resume"
CODE = (
    "LICENSE",
    "layout.json",
    "ink_resume.py",
    "continuous_cpu.py",
    "continuous_blend.py",
    "ink_reference.py",
    "ink_orient.py",
    "sweep_views.py",
    "test_ink_resume.py",
    "test_resume_edges.py",
)
README = """# Resume ink scoring when the missing CT arrives

Start here with the supplied PHerc0814 example. Extract the ZIP first and run these commands beside ink_resume.py. On Linux with Python 3.12 and NumPy and tifffile installed, the last two commands run offline. With uv you can also use `uv run --python 3.12 --with-requirements requirements.txt ink_resume.py example/partial.tif --valid example/valid.tif --plan` directly. Setup can require internet access.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest test_ink_resume test_resume_edges
python ink_resume.py example/partial.tif --valid example/valid.tif --plan
```

Expect two ready windows, two blocked windows, 303 rays missing CT and 5,313 reportable scores. Planning runs without a checkpoint. Every contributing window must have all model inputs. A position can be withheld even if all of its own CT samples are present. This is conservative and can withhold a whole field.

## Run the detector

Install CPU PyTorch and separately obtain the [ScrollPrize 9 µm hybrid seed 42 checkpoint](https://huggingface.co/scrollprize/ink_9um/resolve/7109667e2607db1b90c37c8b09cb876ea7fe7bb1/hybrid_3d2d-seed42/step-075000.pth). Its SHA-256 is e635558ae6a1a807a7e5ec1e83adfd45bc3c0ac53883ea43f1d4e085d62a9cab. Save it one directory above this kit or adjust the environment variable. The scorer reads local files only.

```sh
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
export INK_REFERENCE_CHECKPOINT="$PWD/../step-075000.pth"
python ink_resume.py example/partial.tif first --valid example/valid.tif
python ink_resume.py example/full.tif repaired --valid example/complete.tif --reuse first
python ink_resume.py example/full.tif fresh --valid example/complete.tif
cmp repaired/score.tif fresh/score.tif
```

The repaired run uses two stored predictions and recomputes two. On the same tested CPU environment the last command exits silently. Inspect score.tif together with valid.tif. Unsupported scores are NaN. reason.tif codes are 0 for reportable, 1 for no central signal, 2 for missing context and 3 for an incomplete ray. Reuse only trusted results from the same computer and environment. Keep the tiles folder with resume.json.

For your own 21-layer depth_check render try `python ink_resume.py my-render --plan`. For a stack plus an explicit validity TIFF, replace the example paths. Check order, physical spacing, frame, mask and sensor units first. See [input limits and measurements](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.33.0/INK_RESUME.md). A correct replay is not verification of ink.

## Source and credit

[PHerc0814 field](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.33.0/results/projects/PHerc0814-field.zip), segment 20250925161630, scan 20261223201937. Surface and CT by Vesuvius Challenge and contributors. The full stack is resampled and rounded in 8-bit units. The partial copy deliberately omits local block 3.1.2. A zero at any unavailable sample is a placeholder. Keep both masks. study.json records provenance, geometry, selection, hashes and limitations. No labels or weights are included.

Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. *Vesuvius Challenge – CT Scans of Herculaneum Papyri.* [Data and citation](https://scrollprize.org/data#how-to-cite). [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) applies to scan derivatives. Keep these credits and notices. Original code and text are MIT. OpenAI Codex agents prepared the software, data derivatives, experiments and tests.
"""


def build(root=ROOT):
    results = root / "results/resume"
    files = {name: (root / name).read_bytes() for name in CODE}
    files["README.md"] = README.encode()
    files["requirements.txt"] = b"numpy==2.5.5\ntifffile==2026.12.12\n"
    files["study.json"] = (results / "study.json").read_bytes()
    study = json.loads(files["study.json"])
    for name in ("partial.tif", "valid.tif", "full.tif", "complete.tif"):
        path = "example/" + name
        b = (results / path).read_bytes()
        if study["example_sha256"][name] != hashlib.sha256(b).hexdigest():
            raise ValueError("Example digest mismatch")
        files[path] = b
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {key}\n"
        for key, data in sorted(files.items())
    ).encode()
    buf = BytesIO()
    with ZipFile(buf, "w") as arc:
        for name, data in sorted(files.items()):
            meta = ZipInfo(name, (2026, 12, 26, 0, 0, 0))
            meta.create_system = 3
            meta.external_attr = 0o100644 << 16
            arc.writestr(meta, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    return buf.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="write a new ZIP instead of verifying the release"
    )
    args = parser.parse_args()
    payload = build()
    if args.output:
        with args.output.open("xb") as f:
            f.write(payload)
    elif payload != (RESULTS / "ink-resume.zip").read_bytes():
        raise ValueError("Release kit differs")
    print(len(payload), hashlib.sha256(payload).hexdigest())
