# SPDX-License-Identifier: MIT
"""Package only reusable code, aggregate checks, source pins and the CC BY-NC example."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
KIT = HERE / "results/bands/band-kit.zip"
FILES = [
    "DATA.md",
    "LICENSE",
    "band_guard.py",
    "band_view.py",
    "band.html.in",
    "band_app.js",
    "band_demo.py",
    "band_calibrate.py",
    "band_study.py",
    "band_source.py",
    "band_project.py",
    "test_band_guard.py",
    "test_band_calibrate.py",
    "test_band_project.py",
    "results/bands/sources.json",
    "results/bands/study.json",
    "results/bands/example/report.json",
    "results/bands/example/restored.tif",
]


def contents():
    parts = {key: (HERE / key).read_bytes() for key in FILES}
    parts["README.md"] = (HERE / "BAND_KIT.md").read_bytes()
    deps = {
        "numpy",
        "tifffile",
        "imagecodecs",
        "requests",
        "certifi",
        "charset-normalizer",
        "idna",
        "urllib3",
        "packaging",
    }
    lines = (HERE / "requirements.txt").read_text(encoding="utf-8").splitlines()
    requirements = [line for line in lines if line.split("==")[0] in deps]
    if len(requirements) != len(deps):
        raise ValueError("Dependency pins changed")
    parts["requirements.txt"] = ("\n".join(requirements) + "\n").encode()
    parts["SHA256SUMS"] = "".join(
        sha256(blob).hexdigest() + "  " + name + "\n"
        for name, blob in sorted(parts.items())
    ).encode()
    return parts


def pack(parts):
    data = BytesIO()
    with ZipFile(data, "w") as z:
        for key, blob in sorted(parts.items()):
            entry = ZipInfo(key, (2026, 12, 26, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            z.writestr(entry, blob, compress_type=ZIP_DEFLATED, compresslevel=9)
    return data.getvalue()


def verify(path):
    expected = contents()
    with ZipFile(path) as z:
        if z.testzip() is not None or z.namelist() != sorted(expected):
            raise ValueError("Unexpected contents in CPU kit")
        for key, blob in expected.items():
            if z.read(key) != blob:
                raise ValueError("Changed kit member " + key)
    print("Verified", len(expected), "members against the public files")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--verify", action="store_true")
    g.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.verify:
        verify(KIT)
    else:
        blob = pack(contents())
        with args.out.open("xb") as f:
            f.write(blob)
        verify(args.out)
        print(sha256(blob).hexdigest())
