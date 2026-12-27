# SPDX-License-Identifier: MIT
"""Reproduce the PHerc0343P depth-order detector maps from verified local files.

Only predict needs PyTorch and the local weights. Use verify or export in a
NumPy environment. No command downloads data or reads annotation files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from itertools import batched
from multiprocessing import get_context
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np
from camera_source import ARRAY_SHA256, SHAPE, TILE, verify_stack

# SHA-256 of C-order decoded arrays from the locked CPU run, including NaNs.
WEIGHTS = "e635558ae6a1a807a7e5ec1e83adfd45bc3c0ac53883ea43f1d4e085d62a9cab"
TAPER = "4733c824a2daffd50af0cbcc91a203de0412f2335c49eb7191900b8c352e366f"
PINS = {
    "valid": "2151e24e3ac91313345d481e60bc3f96453904ffc90515828ab276741706bc2d",
    "count": "fef81429055e4ad27eb736269720966216a8d290fb2f4a4228ebd998b31e1cec",
    "forward": "dfa898f3a23614c5787e744bc5acf3a536035b346eb381da9136c0a46636da25",
    "forward_turn": "ffc1fb26d65f93372e08746fe5f4e15b163e29b75c1abab9845ff236875d5e3c",
    "forward_paired": "e1a8b9b4d13be59ebdd429f4213b9f70467c3c7ff1a1ab0cd88483952d141856",
    "reverse": "87afec8d5f900c92c2ae46372561e6f04ff539b4b18a6eecfaba74c01f046de6",
    "reverse_turn": "f5b15cdc4d1daedf0179fe0f0c0ca3885ef892c306e11adee3cd8072b1820dac",
    "reverse_paired": "41034e175ee9c355d4e29db919581bdcdbac3dce70456a507d7c3eefbebe8c39",
}

# The separate stride-64 replay uses the original pair.py schedule.
DENSE_PINS = {
    "count": "11619b2e42b84b675dd27e39784687b0f72170e109891af436435cd8678cadf8",
    "forward": "b9465d586f15220b150bea1a468951ec4301a70f3da13d1fda0416fb9ec08631",
    "forward_paired": "b35f8a619d3b39f4e009222da565155ad6e051771e99b4d7d5bd8b9c907634e1",
    "forward_turn": "4f2b88d9a68e9876eca835800be461debffa6465c8488eb5847565c8ed9b9181",
    "reverse": "5c4a4c677c7536d11ba89d68f8fd8f4b0cb0a060ac17765a0a14323f8483c275",
    "reverse_paired": "732fcad55e355c2c4bcf3935037228b908ed1da832dbef4209092d9d81905ff3",
    "reverse_turn": "81d7f491e0bc8a0965dfcc9f9bf909c29739b37e30b8693394ec5f35539a0481",
    "valid": "2151e24e3ac91313345d481e60bc3f96453904ffc90515828ab276741706bc2d",
}
REFERENCES = {128: PINS, 64: DENSE_PINS}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def stride_of(arrays):
    """Identify the reference lattice using its coverage fingerprint."""
    count = arrays["count"]
    require(
        count.shape == SHAPE[1:] and count.dtype == np.uint8,
        "Wrong coverage shape or dtype",
    )
    h = digest(count)
    for stride, pins in REFERENCES.items():
        if pins.get("count") == h:
            return stride
    raise ValueError("Unknown context coverage")


def validate(arrays):
    """Require the exact reference and a shared finite footprint for all six maps."""
    require(set(arrays) == set(PINS), "Expected six maps, valid and count")
    for name, pin in REFERENCES[stride_of(arrays)].items():
        a = arrays[name]
        dtype = {"valid": np.bool_, "count": np.uint8}.get(name, np.dtype("<f4"))
        require(
            a.shape == SHAPE[1:] and a.dtype == dtype and digest(a) == pin,
            "Different array " + name + ". Check inputs, CPU and library versions.",
        )
    ok = arrays["valid"]
    require(np.array_equal(ok, arrays["count"] > 0), "Coverage differs from support")
    for k in PINS.keys() - {"valid", "count"}:
        a = arrays[k]
        require(
            np.isnan(a[~ok]).all() and np.all((a[ok] >= 0) & (a[ok] <= 1)),
            "Invalid probability support",
        )


def load_archive(path):
    data = np.load(path, allow_pickle=False)
    require(isinstance(data, np.lib.npyio.NpzFile), "Expected a NumPy NPZ archive")
    return data


def verify(path):
    """Verify a local archive before use. Return the decoded arrays unchanged."""
    with load_archive(path) as z:
        require(
            len(z.files) == len(PINS) and set(z.files) == set(PINS),
            "Wrong prediction archive",
        )
        arrays = {name: z[name] for name in PINS}
    validate(arrays)
    return arrays


def publish(path, write):
    """Publish a completed local file without ever replacing another path."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            write(f)
            f.close()
            os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def export(path, out):
    """Export unturned float32 scores with the original NaNs, plus Boolean support."""
    arrays = verify(path)
    out.mkdir()
    for name in ("forward", "reverse", "valid"):
        publish(
            out / (name + ".npy"),
            lambda f, k=name: np.save(f, arrays[k], allow_pickle=False),
        )


def marker(path, metadata, *, resume):
    require(not path.is_symlink(), "Output cannot be a symbolic link")
    if resume:
        require(
            path.is_file() and json.loads(path.read_bytes()) == metadata,
            "Use a new directory or matching run",
        )
    else:
        raw = (
            json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n"
        ).encode()
        publish(path, lambda f: f.write(raw))


def prepare(root, metadata):
    """Resume only directories created by this exact inference workflow."""
    require(not root.is_symlink(), "Choose a real directory")
    resume = root.exists()
    if not resume:
        root.mkdir()
    marker(root / "run.json", metadata, resume=resume)
    parts = root / "parts"
    require(not parts.is_symlink(), "Unexpected parts link")
    parts.mkdir(exist_ok=True)
    return parts


def masked(stack, ok, origin):
    r, c = origin
    area = np.s_[r : r + TILE, c : c + TILE]
    a = stack[(slice(None), *area)].copy()
    valid = ok[area]
    require(
        a.shape == (21, TILE, TILE)
        and a.dtype == np.uint8
        and valid.dtype == bool
        and valid.any(),
        "Bad prediction window",
    )
    a[:, ~valid] = 0
    return np.stack((a, a[::-1])), valid


def checkpoint(path, batch, valid, run_id, score):
    """Bind each resumable pair to its masked native and reversed inputs."""
    expected = digest(batch)

    def check(a):
        require(
            a.shape == (2, 2, TILE, TILE)
            and a.dtype == np.float32
            and np.all((a >= 0) & (a <= 1))
            and not a[:, :, ~valid].any(),
            "Invalid cached probabilities",
        )

    require(not path.is_symlink(), "Unexpected checkpoint link")
    if path.exists():
        require(path.is_file(), "Invalid part path")
        with load_archive(path) as z:
            a = z["maps"]
            require(
                str(z["run"]) == run_id
                and str(z["input"]) == expected
                and str(z["sha"]) == digest(a),
                "Different prediction part " + path.name,
            )
            check(a)
    else:
        require(score is not None, "Missing required part " + path.name)
        a = score(batch)
        a[:, :, ~valid] = 0
        check(a)
        publish(
            path,
            lambda f: np.savez(f, maps=a, run=run_id, input=expected, sha=digest(a)),
        )
    return a


def merge(stack, valid, coords, taper, parts):
    """Replay each input through pair.py with the same window order and taper."""
    from pair import combine

    arrays = {"valid": valid}
    for d, key in enumerate(("forward", "reverse")):
        iterator = iter(parts)

        def cached(batch, iterator=iterator, d=d):
            hashes, maps = next(iterator)
            require(digest(batch[0]) == hashes[d], "Different masked input in pair.py")
            return maps[d : d + 1]

        maps = combine(stack if d == 0 else stack[::-1], valid, coords, taper, cached)
        require(next(iterator, None) is None, "Unused prediction window")
        if d == 0:
            arrays["count"] = maps["coverage"]
        require(
            np.array_equal(valid, maps["valid"])
            and np.array_equal(arrays["count"], maps["coverage"]),
            "Coverage mismatch",
        )
        arrays[key] = maps["baseline"]
        arrays[key + "_turn"] = maps["turn"]
        arrays[key + "_paired"] = maps["paired"]
    return arrays


def part(job):
    from p2_cpu import predict as detector

    dst, batch, mask, token, weights, reuse = job

    def evaluate(x):
        if reuse:
            directory, prior = reuse
            return checkpoint(directory / dst.name, x, mask, prior, None)
        return detector(x, weights)

    values = checkpoint(dst, batch, mask, token, evaluate)
    return tuple(digest(a) for a in batch), values


def reuse_from(previous, metadata, coords):
    """Check the earlier archive and only reuse entire, identical input windows."""
    require(metadata["stride"] == 64, "Use --reuse only with --stride 64")
    old = previous / "parts"
    require(
        previous.is_dir() and old.is_dir() and not old.is_symlink(),
        "Missing previous parts",
    )
    prior = previous / "run.json"
    marker(
        prior, {**metadata, "stride": 128, "active": 331, "windows": 459}, resume=True
    )
    require(
        stride_of(verify(previous / "predictions.npz")) == 128,
        "Expected a complete stride-128 run",
    )
    token = hashlib.sha256(prior.read_bytes()).hexdigest()
    shared = {
        rc: (old, token)
        for rc in coords
        if (rc[0] % 128 == 0 or rc[0] == SHAPE[1] - TILE)
        and (rc[1] % 128 == 0 or rc[1] == SHAPE[2] - TILE)
    }
    require(len(shared) == 331, "Different shared contexts")
    return shared


def predict(path, root, weights, limit=None, *, stride=128, workers=1, reuse=None):
    with weights.open("rb") as f:
        require(
            hashlib.file_digest(f, "sha256").hexdigest() == WEIGHTS,
            "Wrong detector checkpoint",
        )
    stack = verify_stack(path)[5:26]

    import torch
    from continuous_blend import windows
    from continuous_cpu import hann
    from pair import schedule, support

    torch.set_num_threads(1)
    valid = support(stack)
    require(
        digest(valid) == PINS["valid"] and np.array_equal(valid, support(stack[::-1])),
        "Unexpected detector support",
    )
    require(
        stride in REFERENCES and workers in (1, 2),
        "Use stride 128 or 64 and one or two workers",
    )
    roster = windows(valid.shape, (0, 0), valid.shape, stride=stride)
    coords = [(r, c) for r, c in roster if valid[r : r + TILE, c : c + TILE].any()]
    taper = hann()
    require(
        (len(roster), len(coords)) == {128: (459, 331), 64: (1696, 1305)}[stride]
        and (stride == 128 or schedule(valid) == (coords, 391))
        and digest(taper) == TAPER,
        "Unexpected window or taper",
    )
    require(
        limit is None or 1 <= limit <= len(coords),
        f"Use a limit of 1 to {len(coords)} active windows",
    )
    metadata = {
        "format": "camera-1",
        "source": ARRAY_SHA256,
        "weights": WEIGHTS,
        "taper": TAPER,
        "stride": stride,
        "active": len(coords),
        "windows": len(roster),
        "numpy": np.__version__,
        "torch": str(torch.__version__),
    }
    prior = reuse_from(reuse, metadata, coords) if reuse is not None else {}
    directory = prepare(root, metadata)
    token = hashlib.sha256((root / "run.json").read_bytes()).hexdigest()
    archive = root / "predictions.npz"
    require(not archive.is_symlink(), "Unexpected archive link")
    if not archive.exists():
        parts = []

        def task(rc):
            batch, mask = masked(stack, valid, rc)
            return (
                directory / f"{rc[0]}-{rc[1]}.npz",
                batch,
                mask,
                token,
                weights,
                prior.get(rc),
            )

        pool = (
            ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"))
            if workers == 2
            else nullcontext()
        )
        with pool as workers_pool:
            execute = workers_pool.map if workers_pool else map
            for addresses in batched(coords[:limit], 32):
                parts.extend(execute(part, map(task, addresses)))
                print(
                    f"{len(parts)}/{len(coords)} active windows checked",
                    file=sys.stderr,
                    flush=True,
                )
        if len(parts) < len(coords):
            print("Partial run. Repeat without --limit to finish.")
            return
        arrays = merge(stack, valid, coords, taper, parts)
        validate(arrays)
        require(stride_of(arrays) == stride, "Wrong output stride")
        publish(archive, lambda f: np.savez(f, **arrays))
        del arrays, parts
    require(stride_of(verify(archive)) == stride, "Different completed run")
    receipt = root / "receipt.json"
    marker(
        receipt,
        {
            "run_sha256": token,
            "arrays": REFERENCES[stride],
            "supported": int(valid.sum()),
            "unsupported": "NaN outside valid, count zero",
        },
        resume=receipt.exists(),
    )
    print("Verified", archive)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    run = sub.add_parser("predict", help="Run or resume CPU inference")
    run.add_argument(
        "--stride",
        type=int,
        choices=(128, 64),
        default=128,
        help="128 for the camera study or 64 for the standard pair.py comparison",
    )
    run.add_argument(
        "--workers",
        type=int,
        choices=(1, 2),
        default=1,
        help="One thread per CPU worker",
    )
    run.add_argument(
        "--reuse",
        type=Path,
        help="Copy matching parts from a completed stride-128 run into a stride-64 run",
    )
    run.add_argument(
        "stack", type=Path, help="Official stack.npy from camera_source.py"
    )
    run.add_argument(
        "directory", type=Path, help="New output or matching interrupted run"
    )
    run.add_argument(
        "--checkpoint",
        type=Path,
        default=os.getenv("INK_REFERENCE_CHECKPOINT"),
        help="Local step-075000.pth or INK_REFERENCE_CHECKPOINT",
    )
    run.add_argument("--limit", type=int, help="Only check the first N active windows")
    sub.add_parser("verify", help="Check the eight arrays offline").add_argument(
        "archive", type=Path
    )
    out = sub.add_parser(
        "export", help="Extract unturned forward.npy, reverse.npy and valid.npy"
    )
    out.add_argument("archive", type=Path)
    out.add_argument("directory", type=Path, help="New output folder")
    args = p.parse_args()
    try:
        if args.action == "predict":
            if not args.checkpoint:
                p.error("Set INK_REFERENCE_CHECKPOINT or supply --checkpoint")
            predict(
                args.stack,
                args.directory,
                args.checkpoint,
                args.limit,
                stride=args.stride,
                workers=args.workers,
                reuse=args.reuse,
            )
        elif args.action == "verify":
            verify(args.archive)
            print("Verified six float32 maps, validity and coverage.")
        else:
            export(args.archive, args.directory)
            print("Exported unturned maps and validity with NaNs preserved.")
    except (
        ValueError,
        OSError,
        ImportError,
        KeyError,
        RuntimeError,
        BadZipFile,
        EOFError,
    ) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
