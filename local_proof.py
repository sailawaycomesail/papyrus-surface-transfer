"""Check archived headers and reconstruct the two original pre-evaluation digests."""

from __future__ import annotations

import json
from pathlib import PurePosixPath

import local_v2
import numpy as np
from local_source import PINS, ROOT, SAMPLES, checked, digest, load, scan


def manifest_sha256(pins):
    """The original ledger sorted path components rather than whole strings."""
    lines = (f"{pins[p]}  {p}\n" for p in sorted(pins, key=PurePosixPath))
    return digest("".join(lines).encode())


def canonical(obj):
    return (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def verify_inventory():
    """Invert the compact size census to recover the pinned S3 listing hashes."""
    census = load("inventory")
    for level, record in census.items():
        lengths = local_v2.sizes(level)
        restored = {
            "/".join(map(str, i)): int(lengths[i])
            for i in np.ndindex(lengths.shape)
            if lengths[i]
        }
        raw = (
            json.dumps(restored, sort_keys=True, separators=(",", ":")) + "\n"
        ).encode()
        header = json.dumps(record["zarray"], indent=2).encode()
        if (
            digest(raw) != record["size_sha256"]
            or digest(header) != record["header_sha256"]
        ):
            raise ValueError("Inconsistent archived listing or header")
    source = scan("PHerc0343P", "old")
    if (
        source["sha256"] != census["0"]["header_sha256"]
        or source["path"] != local_v2.PATH
    ):
        raise ValueError("Inventory refers to a different source")


def check_lock(training):
    """Bind the bundled rows, raw input hashes and models to the recorded training lock."""
    proof = load("provenance")
    v2 = scan("PHerc0343P", "old")
    pins = proof["other_training_entries"].copy()
    pins.update(
        {"cache-train/" + name: value[1] for name, value in load("train_bytes").items()}
    )
    pins["cache-train/" + v2["path"] + "0/.zarray"] = v2["sha256"]
    for sample in SAMPLES:
        pins["training/" + sample + ".json"] = digest(
            canonical(training[sample]["fit"])
        )
        for i, row in enumerate(training[sample]["rows"]):
            pins[f"training/{sample}/{i:03d}.json"] = digest(canonical(row))
    train = manifest_sha256(pins)
    if train != proof["training_manifest_sha256"]:
        raise ValueError("Frozen training manifest differs")
    entries = proof["other_pretest_entries"].copy()
    entries["training-proof.sha256"] = train
    for filename in ("roster.json", "protocol.md", "measurement.md"):
        entries[filename] = digest(checked(ROOT / filename, PINS[filename]))
    entries["pretest-time"] = digest((proof["pretest_utc"] + "\n").encode())
    result = manifest_sha256(entries)
    if result != proof["pretest_sha256"]:
        raise ValueError("Recorded pretest manifest differs")
    return result
