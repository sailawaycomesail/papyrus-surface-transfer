"""Fetch five pinned registration inputs from Erwin Nieuwlaar's public release.

No request is made on import or in --verify mode. No winning images or code
are downloaded. See LANDMARKS.md for attribution, terms and limitations.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import tempfile
import time
from pathlib import Path

import requests

REPOSITORY = "Nieuwlaar/pherc343-first-letters"
REVISION = "e8370f1f88a211166056df62ea6fcfffe4a1063e"
STEM = "concat_w047-w048_R5B2_z9500-11000"
MESH = f"outputs/{STEM}.tifxyz/"
PINS = {
    f"inputs/{STEM}_letter_boxes.json": (
        2461,
        "d431a5db05dccc811d2fbf5205c1c068c9121a46d7a676ef1967f4c192d3aad1",
    ),
    MESH + "meta.json": (
        4639,
        "76dce1781a09108632d15711bc75f43ad963aeddf22b1426954b160638f87e7e",
    ),
    MESH + "x.tif": (
        172304,
        "8f31c8d7bc79ef79a39677274f0f80cbcc4066b5c92b8aa47e8b938b1f9d1fc4",
    ),
    MESH + "y.tif": (
        172304,
        "7d4161972cb7e90a0d6d8203040c2e515ce6fb29c172091b21facace315545fc",
    ),
    MESH + "z.tif": (
        172304,
        "04feacf27806f6653d85bb10b53068f0c37cecea209dc739a3b8b3b5c4363c65",
    ),
}


def validate(name, data):
    if (len(data), hashlib.sha256(data).hexdigest()) != PINS[name]:
        raise ValueError(f"Size or checksum mismatch for {name}")
    return data


def obtain(name):
    routes = [
        f"https://raw.githubusercontent.com/{REPOSITORY}/{REVISION}/{name}",
        f"https://api.github.com/repos/{REPOSITORY}/contents/{name}?ref={REVISION}",
    ]
    with requests.Session() as session:
        session.trust_env = False
        for attempt in range(4):
            try:
                with session.get(
                    routes[attempt % 2],
                    headers={
                        "Accept": "application/vnd.github.raw+json",
                        "Accept-Encoding": "identity",
                    },
                    stream=True,
                    allow_redirects=False,
                    timeout=(8, 30),
                ) as reply:
                    if reply.status_code != 200:
                        raise OSError(f"HTTP {reply.status_code} for {name}")
                    data = bytearray()
                    for chunk in reply.iter_content(chunk_size=16384):
                        data.extend(chunk)
                        if len(data) > PINS[name][0]:
                            raise ValueError(f"Source too large for {name}")
                    return validate(name, bytes(data))
            except (OSError, requests.RequestException):
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
    raise RuntimeError("Download failed")


def check(root):
    for name, (size, _) in PINS.items():
        file = root / name
        if file.stat().st_size != size:
            raise ValueError(f"Size mismatch for {name}")
        validate(name, file.read_bytes())


def fetch(root):
    """Create a new directory only after the five inputs have passed checks."""
    if os.path.lexists(root):
        raise FileExistsError(root)
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp)
        for name in PINS:
            file = stage / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(validate(name, obtain(name)))
        check(stage)
        root.mkdir()
        for child in stage.iterdir():
            child.rename(root / child.name)
    check(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    arg = parser.add_mutually_exclusive_group(required=True)
    arg.add_argument(
        "--fetch",
        type=Path,
        metavar="NEW_DIR",
        help="Download 524,012 bytes of reference inputs from GitHub",
    )
    arg.add_argument(
        "--verify",
        type=Path,
        metavar="DIR",
        help="Check already downloaded inputs offline",
    )
    args = parser.parse_args()
    if args.fetch is not None:
        fetch(args.fetch)
    else:
        check(args.verify)
    print(f"Five verified inputs from {REPOSITORY} at {REVISION}")
