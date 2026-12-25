"""Build or verify the curated, label-free crop kit from the full release."""

from __future__ import annotations

import argparse
import io
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "results" / "reader" / "kit.zip"
LIMIT = 26_000_000

# Exact public paths, with no directory recursion or dependency on a Git checkout.
FILES = (
    "CITATION.cff",
    "DATA.md",
    "LICENSE",
    "baselines.py",
    "bundle_sources.py",
    "bundles.py",
    "coarse.py",
    "continuous.py",
    "continuous_blend.py",
    "continuous_cpu.py",
    "continuous_region.py",
    "continuous_symmetry.py",
    "continuous_view.html.in",
    "continuous_view.py",
    "cross_bundle.py",
    "cross_geometry.py",
    "cross_native.py",
    "cross_render.py",
    "cross_surface.py",
    "cross_survey.py",
    "ct.py",
    "demo.py",
    "earlier_grid.py",
    "earlier_predict.py",
    "ink.py",
    "ink_patch.py",
    "ink_reference.py",
    "ink_split.py",
    "label_bundle.py",
    "layout.json",
    "mesh.py",
    "pooled_grid.py",
    "probes.py",
    "reader.html.in",
    "reader.py",
    "reader_app.js",
    "reader_export.js",
    "refine.py",
    "register.py",
    "replica_bundle.py",
    "replica_geometry.py",
    "replica_native.py",
    "replica_plan.py",
    "requirements.txt",
    "results/PHerc0139.json",
    "results/PHerc0814.json",
    "results/continuous/46527-reserved-1.npz",
    "results/continuous/index.json",
    "results/continuous/reports.json",
    "results/continuous/w016-fresh-1.npz",
    "results/continuous/w016-fresh-2.npz",
    "results/continuous/w016-reserved-1.npz",
    "results/continuous/w016-reserved-2.npz",
    "results/cross/bundle.json",
    "results/cross/grid.json",
    "results/cross/sources.json",
    "results/cross/w016.zip",
    "results/ink/inputs.json",
    "results/replica/PHerc0814-46527.zip",
    "results/replica/bundle.json",
    "results/replica/grid.json",
    "results/replica/native.json",
    "results/replica/sources.json",
    "results/selected/sources.json",
    "selection.py",
    "transfer.py",
    "volumes.json",
)


def sources(root):
    root = Path(root).resolve(strict=True)
    contents = {}
    for name in (*FILES, "README.md"):
        src = root / ("READER_KIT.md" if name == "README.md" else name)
        # The downloadable kit is the immutable v2.7.0 release.
        if name == "CITATION.cff":
            src = root / "results" / "reader" / "kit-citation.cff"
        if src.resolve(strict=True) != src or not src.is_file():
            raise ValueError("Expected an ordinary release file for " + name)
        contents[name] = src.read_bytes()
    contents["SHA256SUMS"] = "".join(
        f"{sha256(data).hexdigest()}  {key}\n" for key, data in sorted(contents.items())
    ).encode()
    return dict(sorted(contents.items()))


def check(stream, expected):
    """Verify every member before extraction, independently of DEFLATE version."""
    with ZipFile(stream) as z:
        if z.namelist() != list(expected) or z.comment:
            raise ValueError("Unexpected archive members or metadata")
        for member in z.infolist():
            body = expected[member.filename]
            if (
                member.file_size != len(body)
                or member.date_time != (1980, 1, 1, 0, 0, 0)
                or member.compress_type != ZIP_DEFLATED
                or member.external_attr != 0o100644 << 16
                or member.extra
                or member.comment
                or z.read(member) != body
            ):
                raise ValueError("Unexpected contents of " + member.filename)


def verify(path=ARCHIVE, root=HERE):
    path = Path(path)
    if path.stat().st_size > LIMIT:
        raise ValueError("Kit exceeds 26 MB")
    check(path, sources(root))


def build(path=ARCHIVE, root=HERE):
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError("Use a new path for the kit")
    entries = sources(root)
    stream = io.BytesIO()
    with ZipFile(stream, "w") as z:
        for name, data in entries.items():
            info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    if stream.tell() > LIMIT:
        raise ValueError("Kit exceeds 26 MB")
    check(stream, entries)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as f:
        f.write(stream.getbuffer())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--build", action="store_true", help="Create a new ZIP")
    action.add_argument(
        "--verify", action="store_true", help="Check all members against this checkout"
    )
    p.add_argument(
        "--output",
        type=Path,
        default=ARCHIVE,
        help="Path to the kit ZIP (default results/reader/kit.zip)",
    )
    a = p.parse_args()
    if a.build:
        build(a.output)
    verify(a.output)
    print(f"{len(FILES) + 2} members, {a.output.stat().st_size:,} bytes")
    print(sha256(a.output.read_bytes()).hexdigest(), a.output.name)


if __name__ == "__main__":
    main()
