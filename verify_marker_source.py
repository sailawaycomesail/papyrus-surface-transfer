# SPDX-License-Identifier: MIT
"""Check the published one-row extension against a local PHerc1447 range cache.

No network or writes. Run in the full repository with its requirements.
Supply a cache root using the relative S3 key layout of ct.py. Its range files
end in .START-END (inclusive) or .-65540 for the index at the end of the shard.
Data by Vesuvius Challenge contributors, CC BY-NC 4.0. See DATA.md.
Prepared with OpenAI Codex.
"""

import argparse
import hashlib
import itertools
import json
import struct
from pathlib import Path

import google_crc32c
import numpy as np
from vc_delta3d import Delta3D

SOURCE = "c215d4a88153aac5b6bf918dd54064b5ce2aebb92ffeaef5c5d346595d1532cd"
BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
RESULTS = Path(__file__).resolve().parent / "results/markers"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, expected):
    require(path.is_file() and not path.is_symlink(), "Missing " + path.name)
    data = path.read_bytes()
    require(sha(data) == expected, "Unexpected bytes in " + path.name)
    return data


def verify(cache):
    """Check the original and extended boxes using the same 36 native chunks."""
    record = json.loads(checked(RESULTS / "source.json", SOURCE))
    root = Path(cache) / record["source"].removeprefix(BASE)
    header = json.loads(checked(root / "zarr.json", record["metadata_sha256"]))
    codec = header["codecs"][0]["configuration"]
    require(
        header["data_type"] == "uint8"
        and header["chunk_grid"]["configuration"]["chunk_shape"] == [1024] * 3
        and codec["chunk_shape"] == [64] * 3
        and codec["index_location"] == "end"
        and codec["codecs"][1]
        == {"name": "vc-delta3d", "configuration": {"predictor": "fast", "quant": 1}},
        "Wrong level-zero array format",
    )
    key = "c/21/2/4"
    index = checked(root / (key + ".-65540"), record["index_tail_sha256"][key])
    require(
        len(index) == 65540
        and google_crc32c.value(index[:-4]) == int.from_bytes(index[-4:], "little"),
        "Bad index",
    )
    coords = list(itertools.product(range(347, 350), range(43, 46), range(71, 75)))
    rows = record["already_decoded_chunks"]
    require(
        [tuple(r["chunk_zyx"]) for r in rows] == coords,
        "Original chunk positions changed",
    )
    # Build the complete source cube and crop with a single slice. Both the
    # old lower edge 2770 and the new row 2769 lie in native Y chunk 43.
    cube = np.empty((3 * 64, 3 * 64, 4 * 64), dtype=np.uint8)
    for (z, y, x), row in zip(coords, rows, strict=True):
        require(
            row["object"] == key and row["supports_added_row"] == (y == 43),
            "Wrong shard or row",
        )
        entry = ((z % 16) * 256 + (y % 16) * 16 + x % 16) * 16
        first, n = struct.unpack_from("<QQ", index, entry)
        last = first + n - 1
        require([first, last] == row["inclusive_byte_range"], "Unexpected shard offset")
        encoded = checked(root / f"{key}.{first}-{last}", row["encoded_sha256"])
        require(len(encoded) == n, "Unexpected range size")
        tile = np.frombuffer(Delta3D().decode(encoded), np.uint8).reshape(64, 64, 64)
        require(sha(tile) == row["decoded_sha256"], "Decoded CT changed")
        k, j, i = (z - 347) * 64, (y - 43) * 64, (x - 71) * 64
        cube[k : k + 64, j : j + 64, i : i + 64] = tile
    z, y, x = 22225 - 347 * 64, 2769 - 43 * 64, 4602 - 71 * 64
    expanded = cube[z : z + 144, y : y + 113, x : x + 144]
    original = expanded[:, 1:, :].tobytes()
    row_bytes = checked(RESULTS / "PHerc1447-y2769.u8", record["supplement_sha256"])
    require(sha(original) == record["original_sha256"], "Original crop mismatch")
    require(row_bytes == expanded[:, 0, :].tobytes(), "Y=2769 row mismatch")
    require(
        sha(expanded.tobytes()) == record["expanded_zyx_sha256"],
        "Extended crop mismatch",
    )
    return {
        "chunks": len(rows),
        "also_used_for_row": sum(r["supports_added_row"] for r in rows),
        "original_bytes": len(original),
        "added_bytes": len(row_bytes),
        "extended_bytes": expanded.size,
        "extended_sha256": sha(expanded.tobytes()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    print(json.dumps(verify(p.parse_args().cache), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
