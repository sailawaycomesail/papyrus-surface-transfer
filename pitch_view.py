"""Build a self-contained field reader per segment from the released CT and scores."""

import argparse
import base64
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from ink import digest
from pitch_patch import geometry
from pitch_plan import CONTROL, ROOT, read, require
from pitch_study import maps

HERE = Path(__file__).resolve().parent
LINK = "https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.8.0/results/"
KEYS = ("reference", "native", "aligned")


def pack(key, segment, study, scores):
    raw = bytearray()
    fields = []
    recipe = segment["recipe"]
    with np.load(ROOT / "scores.npz", allow_pickle=False) as predictions:
        for i, item in enumerate(segment["sites"], 1):
            origin = item["origin_rc"]
            code = f"{key}-{i}"
            report = study["sites"][code]
            result = scores["sites"][code]
            meta, _, _, pos, _ = geometry(key, origin)
            xyz = pos.transpose(2, 0, 1).astype("<f4")
            require(meta["site"] == code and np.isfinite(xyz).all(), code)
            with np.load(ROOT / (code + ".npz"), allow_pickle=False) as z:
                data = dict(z)
            require({k: digest(v) for k, v in data.items()} == report["arrays"], code)
            stacks = maps(data, recipe, origin)
            pred = predictions[code]
            require(digest(pred) == result["sha256"], code)
            ct = np.stack([stacks[k] for k in KEYS])
            score = pred[[scores["order"].index(k) for k in KEYS]].astype("<f4")
            require(
                ct.shape == (3, 21, 128, 128)
                and ct.dtype == np.uint8
                and score.shape == xyz.shape == (3, 128, 128)
                and np.isfinite(score).all(),
                code,
            )
            meta.update(
                source="https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.8.0",
                license="Vesuvius Challenge • CC BY-NC 4.0 • credits and changes in DATA.md",
                changes="Transferred coordinates and direct matched-pitch CT resampling. Codex-assisted.",
                detector="Single 128 by 128 sigmoid output, no augmentation. Context-sensitive, uncalibrated.",
                content={
                    "stack.tif": "21 matched CT planes, uint8 ZYX",
                    "surface.tif": "Plane 10 (+1.1995 micrometers), uint8 YX",
                    "xyz.tif": "Zero-offset December surface, float32 CYX",
                    "score.tif": "Detector on stack.tif, float32 YX",
                },
                array_sha256={
                    "stack": digest(ct[2]),
                    "surface": digest(ct[2, 10]),
                    "score": digest(score[2]),
                    "xyz": digest(xyz),
                },
            )
            fields.append(
                {
                    "meta": meta,
                    "prior": report["prior"],
                    "ct": [report["metrics"][k]["reference"] for k in KEYS[1:]],
                    "scores": [result["metrics"][k]["reference"] for k in KEYS[1:]],
                }
            )
            for a in (ct, score, xyz):
                raw.extend(a.tobytes())
    require(len(fields) == 3, key)
    return fields, base64.b64encode(raw).decode("ascii")


def build(key, segment, study, scores):
    fields, payload = pack(key, segment, study, scores)
    recipe = segment["recipe"]
    control = key == CONTROL
    grid = "replica/PHerc0814-46527.zip" if control else "pitch/grids.zip"
    writer, rest = (
        (HERE / "reader_export.js").read_text().split("  function bundle(", 1)
    )
    require(bool(rest) and "function surfaceGrid(" in writer, "Unexpected TIFF writer")
    writer += "  globalThis.PitchExport = {zip,tiff,surfaceGrid,utf8};\n})();"
    page = (HERE / "pitch.html.in").read_text()
    values = {
        "SEGMENT": key,
        "CLASS": "Ordinary-pitch control" if control else "Coarse native pitch",
        "GRID": LINK + grid,
        "ACTION": "Original grid kit" if control else "Six matched grids",
        "NATIVE": "{:.2f}".format(np.mean(recipe["native_pitch_rc_um"])),
        "ALIGNED": "{:.2f}".format(np.mean(recipe["aligned_pitch_rc_um"])),
        "LEVEL": str(recipe["level"]),
        "STEP": str(recipe["aligned_step"]),
        "WRITER": writer,
        "APP": (HERE / "pitch_app.js").read_text(),
        "DATA": payload,
        "MODEL": json.dumps(
            {"fields": fields, "credits": (HERE / "DATA.md").read_text()},
            separators=(",", ":"),
            allow_nan=False,
        ).replace("<", "\\u003c"),
    }
    for k, value in values.items():
        mark = "@@" + k + "@@"
        require(mark in page, mark)
        page = page.replace(mark, value)
    require("@@" not in page, "Missing substitution")
    return page.encode("utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--build", type=Path, metavar="NEW_DIRECTORY")
    g.add_argument("--verify", action="store_true")
    args = p.parse_args()
    dest = args.build or ROOT
    if args.build:
        dest.mkdir(parents=True, exist_ok=False)
    study = read(ROOT / "study.json")
    scores = read(ROOT / "scores.json")
    for key, segment in read(ROOT / "plan.json")["segments"].items():
        data = build(key, segment, study, scores)
        file = dest / (key + ".html")
        if args.verify:
            require(file.read_bytes() == data, str(file))
        else:
            file.write_bytes(data)
        print(sha256(data).hexdigest(), file.name, len(data))


if __name__ == "__main__":
    main()
