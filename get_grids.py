# SPDX-License-Identifier: MIT
"""Install the verified v2.19.0 coordinate archive for one scroll, without unpacking it."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import os
import ssl
import time
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
HOST = "raw.githubusercontent.com"
BASE = "/sailawaycomesail/papyrus-surface-transfer/v2.19.0/results/selected/"
# The file sizes and digests are pinned independently of any downloaded response.
GRIDS = {
    "PHerc0009B": (
        "PHerc0009B-on-20261223152530.zip",
        11548567,
        "7b7cd697b244ea8246c138ea953d8f2f3800441ba04baee8854432aa3784b2cb",
    ),
    "PHerc0139": (
        "PHerc0139-on-20261223220525.zip",
        42096656,
        "39a79c756f8aed7f6a9fe7d0488639ddc4e5213cdb5d9b8a73b60acf63af94aa",
    ),
    "PHerc0211": (
        "PHerc0211-on-20261223201402.zip",
        228165,
        "50417f5e7de567af1d6415e742d3a058b555c0d55bbcc88942bb5f32325fb7e1",
    ),
    "PHerc0814": (
        "PHerc0814-on-20261223201937.zip",
        16755008,
        "6580e36925aa48dc10a36e6112dfeace008a011f9ce80d96d940c3ef0d0e241f",
    ),
    "PHerc1447": (
        "PHerc1447-on-20261223155235.zip",
        4655348,
        "e6b963e0a0d388b197c221d8c6c19737c4be359b18d3939563c084c325768cad",
    ),
}


def _check(source, size, digest, output=None):
    """Read at most the expected length plus one byte, including chunked responses."""
    h = hashlib.sha256()
    total = 0
    while block := source.read(min(1 << 20, size + 1 - total)):
        total += len(block)
        if total > size:
            raise ValueError("Grid archive exceeds the pinned byte count")
        h.update(block)
        if output is not None:
            output.write(block)
    if total != size or h.hexdigest() != digest:
        raise ValueError(
            "Grid archive size or SHA-256 differs from the published version"
        )


def _local(path, size, digest, output=None):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular grid archive at {path}")
    with path.open("rb") as src:
        _check(src, size, digest, output)


def _download(name, size, digest, temp):
    # Direct public HTTPS only. No redirects, credentials, alternate hosts or URL input.
    for attempt in range(4):
        try:
            with closing(http.client.HTTPSConnection(HOST, timeout=45)) as client:
                client.request(
                    "GET",
                    BASE + name,
                    headers={"User-Agent": "Papyrus-Field-Tools/2.20"},
                )
                with client.getresponse() as response:
                    if response.status in (408, 429, 500, 502, 503, 504):
                        raise ConnectionError(
                            f"Grid download temporarily unavailable (HTTP {response.status})"
                        )
                    if response.status != 200:
                        raise ValueError(
                            f"Expected HTTP 200 for the release archive, got {response.status}"
                        )
                    length = response.getheader("Content-Length")
                    if length is not None and int(length) != size:
                        raise ValueError("Unexpected grid archive length")
                    with temp.open("wb") as dst:
                        _check(response, size, digest, dst)
                    return
        except ssl.SSLError:
            raise
        except (ConnectionError, TimeoutError, http.client.IncompleteRead):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def install(sample, from_file=None):
    """Install one data file beside the bundled manifests. Never replace existing files."""
    if sample not in GRIDS:
        raise ValueError("Unknown scroll")
    name, size, digest = GRIDS[sample]
    folder = HERE / "results" / "selected"
    for part in (folder.parent, folder):
        if part.is_symlink() or not part.is_dir():
            raise ValueError(
                "Expected the original results/selected folder beside get_grids.py"
            )
    target = folder / name
    if os.path.lexists(target):
        _local(target, size, digest)
        return target
    with TemporaryDirectory(dir=folder) as stage:
        temp = Path(stage) / name
        if from_file is None:
            _download(name, size, digest, temp)
        else:
            with temp.open("xb") as out:
                _local(Path(from_file), size, digest, out)
        # Publish the complete, verified inode atomically, including on concurrent runs.
        # No fallback to overwriting rename on filesystems without hard links.
        os.link(temp, target)
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", choices=GRIDS)
    parser.add_argument(
        "--from-file",
        type=Path,
        metavar="ZIP",
        help="Use a local archive without network access",
    )
    args = parser.parse_args(argv)
    try:
        path = install(args.sample, args.from_file)
    except (OSError, ValueError, http.client.HTTPException) as exc:
        parser.error(
            f"{exc}. Existing files are preserved. Use --from-file for a trusted local copy."
        )
    _, size, digest = GRIDS[args.sample]
    print(f"Verified {path.name} · {size:,} bytes · SHA-256 {digest}")


if __name__ == "__main__":
    main()
