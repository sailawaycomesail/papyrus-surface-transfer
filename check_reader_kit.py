"""Extract the verified crop kit and exercise it in isolation from this release.

The default test checks both canvases offline. Supply --export with a previous
continuous.py --context folder to also verify the standalone reader offline.
The optional --checkpoint replay can request missing CT from the network.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import tifffile

from reader_kit import ARCHIVE, HERE, verify

# Exclude the source checkout and inherited PYTHONPATH. The child sees only
# the extracted package and installed libraries. Block outbound lookups too.
RUNNER = """
import os, runpy, sys
offline = sys.argv[1] == 'offline'
sys.argv = sys.argv[2:]
sys.path.insert(0, os.getcwd())
def audit(event, args):
    if offline and event.startswith(('socket.connect', 'socket.get')):
        raise RuntimeError('Network access during an offline test')
sys.addaudithook(audit)
runpy.run_path(sys.argv[0], run_name='__main__')
"""


def require(ok, message):
    if not ok:
        raise ValueError(message)


def run(kit, *args, online=False, expect_error=None):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTHONPATH", "PYTHONHOME", "INK_REFERENCE_CHECKPOINT")
    }
    if not online:
        env["SCROLL_CACHE"] = str(kit.parent / "empty-cache")
    p = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            RUNNER,
            "online" if online else "offline",
            *args,
        ],
        cwd=kit,
        check=False,
        env=env,
        capture_output=True,
        text=True,
    )
    if expect_error:
        require(
            p.returncode and expect_error in p.stderr,
            "Unexpected acceptance or error: " + p.stderr,
        )
    elif p.returncode:
        raise ValueError(p.stdout + p.stderr)


def published(kit):
    base = kit / "results" / "continuous"
    index = json.loads((base / "index.json").read_bytes())
    reports = json.loads((base / "reports.json").read_bytes())
    for item in index:
        key = item["id"]
        dst = kit.parent / key
        run(
            kit,
            "continuous.py",
            item["case"],
            *map(str, item["origin_rc"]),
            dst,
            "--published",
            "--size",
            *map(str, item["shape_rc"]),
        )
        meta = json.loads((dst / "map.json").read_bytes())
        require(
            meta["source_field"] == key
            and meta["mode"] == "published"
            and (dst / "review.html").is_file(),
            "Wrong saved crop",
        )
        out = reports[key]["outputs"]
        for filename, field in [
            ("surface", "ct"),
            ("score", "blended"),
            ("coverage", "count"),
            ("ink", "uint8"),
            ("spread", "spread"),
            ("isolated", "isolated"),
            ("support", "support"),
            ("xyz", "xyz"),
        ]:
            v = tifffile.imread(dst / (filename + ".tif"))
            if filename == "support":
                require(np.all(v == 255), "Missing interior center")
                v = v == 255
            require(
                sha256(np.ascontiguousarray(v)).hexdigest() == out[field],
                "Wrong " + key + " " + field,
            )
    require(len(index) == 5, "Missing saved field")
    target = kit.parent / "missing-context.html"
    run(
        kit,
        "reader.py",
        "--from-export",
        dst,
        "--output",
        target,
        expect_error="--context",
    )
    require(not target.exists(), "Reader wrote incomplete data")
    print("Five published crops and 40 TIFF arrays verified offline.")


def local_reader(kit, folder):
    target = kit.parent / "from-export.html"
    run(kit, "reader.py", "--from-export", folder, "--output", target)
    meta = json.loads((folder / "map.json").read_bytes())
    h, w = meta["shape_rc"]
    r, c = np.subtract(meta["origin_rc"], meta["input"]["context_rc"][:2])
    doc = target.read_bytes()
    require(
        b"<html" in doc.lower() and str(folder).encode() not in doc,
        "Wrong page or exposed path",
    )
    for name in [
        "context",
        "score",
        "coverage",
        "isolated",
        "spread",
        "support",
        "xyz",
    ]:
        v = tifffile.imread(folder / (name + ".tif"))
        if name == "support":
            v = v // 255
        if name == "context":
            v = v[:, r : r + h, c : c + w]
        encoded = base64.b64encode(np.ascontiguousarray(v))
        require(
            b">" + encoded + b"</script>" in doc, "Missing exact " + name + " array"
        )
    print("Local reader verified against all seven input arrays.")


def smoke(archive=ARCHIVE, root=HERE, *, export=None, checkpoint=None, python=None):
    verify(archive, root)
    with TemporaryDirectory() as name:
        work = Path(name).resolve()
        kit = work / "kit"
        with ZipFile(archive) as z:
            z.extractall(kit)
        for line in (kit / "SHA256SUMS").read_text(encoding="ascii").splitlines():
            wanted, key = line.split("  ", 1)
            require(
                sha256((kit / key).read_bytes()).hexdigest() == wanted,
                "Extracted digest mismatch: " + key,
            )
        published(kit)
        if checkpoint:
            export = work / "cpu"
            run(
                kit,
                "continuous.py",
                "46527",
                "1920",
                "640",
                export,
                "--context",
                "--checkpoint",
                checkpoint,
                "--python",
                python,
                online=True,
            )
            receipt = json.loads((export / "map.json").read_bytes())
            require(receipt["supported_pixels"] == 9845, "CPU replay coverage changed")
        if export:
            local_reader(kit, export)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    g = p.add_mutually_exclusive_group()
    g.add_argument(
        "--export", type=Path, help="Existing continuous.py --context folder"
    )
    g.add_argument(
        "--checkpoint", type=Path, help="Optional CPU edge replay, may download CT"
    )
    p.add_argument(
        "--python", type=Path, help="CPU PyTorch interpreter for --checkpoint"
    )
    args = p.parse_args()
    if bool(args.checkpoint) != bool(args.python):
        p.error("Provide both --checkpoint and --python for CPU replay")
    smoke(
        args.archive,
        export=args.export.absolute() if args.export else None,
        checkpoint=args.checkpoint.absolute() if args.checkpoint else None,
        python=args.python.absolute() if args.python else None,
    )


if __name__ == "__main__":
    main()
