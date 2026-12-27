# SPDX-License-Identifier: MIT
"""Verify the four PHerc0500P2 detector examples or rebuild them in the full checkout.

The default check uses NumPy and published files only. --replay and --out also
require the P2 CPU environment and the pinned local checkpoint. No downloads.
"""

import argparse
import hashlib
import json
import os
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile, ZipInfo

import numpy as np
from ink_metrics import binary_metrics

ROOT = Path(__file__).resolve().parent / "results"
PINS = {
    "view": "25be4922a68e621bfb1bed77b731851771c40f61f0ce1a2d14df4805cf31cabc",
    "plan": "3bb703c8092bf17fd6d3c17ac8810f06fd41338428c742237665b6543bd83133",
    "metrics": "b01e4ab79640eb41af7b5b0e4df32ea1a2de83539fc32f8fa1813bacc0372aa5",
}
ARCHIVES = {
    "A": "9c0992b7d0b4a21ca5ee87e98dad801a1ea68362de487d98eb430402c5ee7d1a",
    "B": "ea9118b455a21d8aaef1d756f9de824d2da89e54c6fbd412b40cb85a45b01e9b",
    "C": "ce7c726b1a919cd88c2d63b48984e0a26b48aa65d3a4ccb360b709c14e7e1916",
    "D": "e41ac43c12a996f0827b0ef1071e9d092699373222dbb031a7be3e694063cb85",
}
WEIGHTS = "e635558ae6a1a807a7e5ec1e83adfd45bc3c0ac53883ea43f1d4e085d62a9cab"


def require(test, text):
    if not test:
        raise ValueError(text)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def source(path, expected):
    raw = path.read_bytes()
    if path.suffix == ".json":
        raw = raw.replace(b"\r\n", b"\n")
    require(sha(raw) == expected, f"Changed source file {path.name}.")
    return raw


def pack(arrays):
    """Store fixed-order little-endian, uncompressed NPY members with no local metadata."""
    raw = BytesIO()
    with ZipFile(raw, "w", compression=ZIP_STORED) as z:
        for key, a in arrays.items():
            f = BytesIO()
            np.save(f, np.ascontiguousarray(a), allow_pickle=False)
            info = ZipInfo(key + ".npy", (1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, f.getvalue())
    return raw.getvalue()


def inference(ct, checkpoint):
    """Keep only the unrotated score from each call to the original two-pass implementation."""
    from p2_cpu import predict

    both = predict(np.stack((ct, ct[::-1])), checkpoint)
    require(
        both.shape == (2, 2, 128, 128)
        and both.dtype == np.float32
        and ((both >= 0) & (both <= 1)).all(),
        "Unexpected detector output.",
    )
    return both[0, 0], both[1, 0]


def metrics(examples):
    scores = {}
    keep = np.stack([e["known"] & e["valid"] for e in examples])
    target = np.stack([e["labels"] for e in examples])[keep].astype(np.int8)
    for name in ("forward", "reverse"):
        score = np.stack([e[name] for e in examples])[keep]
        stats = binary_metrics(target, score)
        scores[name] = {
            k: None if stats[k] is None else round(stats[k], 12)
            for k in ("ap", "auroc")
        }
    return {"supervised": int(keep.sum()), "positives": int(target.sum()), **scores}


def build(p2=ROOT / "p2", examples=ROOT / "depthink", checkpoint=None):
    """Build or verify against the original P2 windows. Return the files as bytes."""
    view, plan, prior = (
        json.loads(source(p2 / (name + ".json"), pin)) for name, pin in PINS.items()
    )
    if checkpoint is not None:
        import torch
        from ink_reference import WEIGHTS_SHA256

        require(WEIGHTS_SHA256 == WEIGHTS, "Detector identity changed.")
        torch.set_num_threads(1)

    origins = [r["origin"] for r in plan["fields"]]
    rows = {}
    saved = {}
    batch = []
    for letter, origin in zip(ARCHIVES, plan["examples"], strict=True):
        item = view["fields"][letter]
        name = letter + ".npz"
        original = source(p2 / "examples" / name, item["sha256"])
        with np.load(BytesIO(original), allow_pickle=False) as f:
            ct, valid, known, labels, rc = (
                f["ct"][2],
                f["valid"][2],
                f["support"],
                f["labels"],
                f["origin"],
            )
        require(rc.tolist() == item["origin"] == origin, "Wrong field origin.")
        require(
            np.array_equal(valid, np.any(ct[2:19] != 0, axis=0))
            and not (labels & ~known).any(),
            "P2 support changed.",
        )
        if checkpoint is None:
            payload = source(examples / name, ARCHIVES[letter])
            with np.load(BytesIO(payload), allow_pickle=False) as data:
                forward, reverse = data["forward"], data["reverse"]
        else:
            forward, reverse = inference(ct, checkpoint)

        # Keep raw scores, including on unsupported rays. The valid mask gates evaluation.
        entry = {
            "ct": ct,
            "forward": forward.astype("<f4", copy=False),
            "reverse": reverse.astype("<f4", copy=False),
            "labels": labels,
            "known": known,
            "valid": valid,
            "origin": rc,
        }
        raw = pack(entry)
        require(
            sha(raw) == ARCHIVES[letter],
            f"Different {letter} replay. Check the pinned inputs, CPU and versions.",
        )
        score = metrics([entry])
        idx = origins.index(origin)
        before = prior["primary"]["fields"][idx]
        require(
            before["origin"] == origin
            and before["n"] == score["supervised"]
            and before["positives"] == score["positives"]
            and all(
                (v is None and score["forward"][k] is None)
                or (v is not None and abs(v - score["forward"][k]) <= 1e-12)
                for k, v in before["isolated"].items()
            ),
            "Ordinary isolated reference ranking changed.",
        )
        batch.append(entry)
        rows[letter] = {
            "origin_rc": origin,
            "field_index": idx,
            "region": before["region"],
            "source_sha256": item["sha256"],
            "sha256": sha(raw),
            "arrays": {key: sha(a.tobytes()) for key, a in entry.items()},
            "known": int(known.sum()),
            "valid": int(valid.sum()),
            **score,
        }
        saved[name] = raw
    doc = {
        "sample": view["sample"],
        "segment": view["segment"],
        "voxel_um": view["voxel_um"][2],
        "nominal_depth_um": view["depth_um"],
        "source": "Coarse CT in results/p2/examples/A through D, chosen by geometry before scoring.",
        "credit": "Vesuvius Challenge and contributors, CC BY-NC 4.0. CT, marks and scores prepared with OpenAI Codex. See DATA.md.",
        "model": "ScrollPrize ink_9um hybrid, seed 42, step 75000. See CROSS_MODEL.md.",
        "checkpoint_sha256": WEIGHTS,
        "p2_json_sha256": PINS,
        "scores": "Isolated 128-square windows. Unrotated sigmoid response on planes 2 through 18 inclusive after preserving or reversing all 21 pages. No spatial averaging.",
        "support": "Use known AND valid. Known marks come from the supervised validation mask. Valid means at least one nonzero ray value on planes 2 through 18. Ignore all scores outside support.",
        "scope": "Repeated measurements on one fragment. Score differences cannot establish the correct anatomical direction or the presence of ink. AP and AUROC are undefined on single-class fields.",
        "fields": rows,
        "pooled": metrics(batch),
    }
    saved["consumer.json"] = (
        json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--replay",
        action="store_true",
        help="Repeat CPU prediction and compare the published arrays.",
    )
    group.add_argument(
        "--out", type=Path, help="Repeat CPU prediction into a new directory."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Local pinned checkpoint or use INK_REFERENCE_CHECKPOINT.",
    )
    args = parser.parse_args()
    model = None
    if args.replay or args.out:
        model = args.checkpoint or os.environ.get("INK_REFERENCE_CHECKPOINT")
        require(
            model and Path(model).is_file(),
            "Set INK_REFERENCE_CHECKPOINT or pass --checkpoint.",
        )
    else:
        require(args.checkpoint is None, "Use --replay or --out with a checkpoint.")
    if args.out:
        require(
            not args.out.exists()
            and not args.out.is_symlink()
            and args.out.parent.is_dir(),
            "Choose a new folder in an existing directory.",
        )
    files = build(checkpoint=model)
    if args.out:
        args.out.mkdir()
        for key, payload in files.items():
            with (args.out / key).open("xb") as f:
                f.write(payload)
    else:
        for key, payload in files.items():
            source(ROOT / "depthink" / key, sha(payload))
    print("Checked four P2 fields, both page orders and the isolated baseline.")


if __name__ == "__main__":
    try:
        main()
    except (ImportError, OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
