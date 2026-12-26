"""Build or verify the local three-scan PHerc0500P2 inspection page."""

import argparse
import json
from base64 import b64encode
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE / "results" / "p2"
ORDER = ("fine", "mid", "coarse")
SPECS = {
    "ct": ((3, 21, 128, 128), "|u1"),
    "valid": ((3, 128, 128), "|b1"),
    "baseline": ((3, 128, 128), "<f4"),
    "paired": ((3, 128, 128), "<f4"),
    "support": ((128, 128), "|b1"),
    "labels": ((128, 128), "|b1"),
}
FIELDS = "ABCDEF"


def digest(raw):
    return sha256(raw).hexdigest()


def packet(file):
    raw = file.read_bytes()
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        keys = set(z.files)
        if len(keys) != len(z.files) or keys not in (
            set(SPECS) | {"origin"},
            (set(SPECS) - {"labels", "support"}) | {"origin"},
        ):
            raise ValueError(f"Unexpected or missing arrays in {file.name}")
        data = {k: z[k] for k in keys}
    origin = data.pop("origin")
    if (
        origin.dtype.str != "<i8"
        or origin.shape != (2,)
        or not ((origin >= 0) & (origin < 2**31)).all()
    ):
        raise ValueError("Expected a nonnegative row and column origin")
    marked = "labels" in data
    if not marked:
        data.update(
            labels=np.zeros((128, 128), bool), support=np.zeros((128, 128), bool)
        )
    for k, (shape, dtype) in SPECS.items():
        a = data[k]
        if a.shape != shape or a.dtype.str != dtype:
            raise ValueError(f"Expected {k} {dtype} {shape} in {file.name}")
    if (data["labels"] & ~data["support"]).any():
        raise ValueError("Mark values must be limited to supervised positions")
    for k in ("baseline", "paired"):
        score = data[k][data["valid"]]
        if not ((score >= 0) & (score <= 1)).all():
            raise ValueError(
                f"Missing or out-of-range {k} response on supported pixels"
            )
    parts = []
    for name in SPECS:
        a = data[name]
        parts.append(
            np.packbits(a, bitorder="little").tobytes()
            if a.dtype == bool
            else a.tobytes()
        )
    payload = b64encode(b"".join(parts)).decode("ascii")
    entry = {
        "origin": origin.tolist(),
        "sha256": digest(raw),
        "arrays": {k: digest(v.tobytes()) for k, v in data.items()},
        "valid_counts": data["valid"].sum(axis=(1, 2)).tolist(),
        "has_annotations": marked,
        "supervised": int(data["support"].sum()),
        "marked": int(data["labels"].sum()),
    }
    return entry, payload


def build(directory):
    files = sorted(directory.glob("*.npz"))
    if not 1 <= len(files) <= len(FIELDS) or [p.stem for p in files] != list(
        FIELDS[: len(files)]
    ):
        raise ValueError(
            "Expected a consecutive series of 1 to 6 example files A.npz, B.npz, …"
        )
    records = {}
    chunks = []
    start = 0
    for file in files:
        entry, encoded = packet(file)
        entry["base64_slice"] = [start, start + len(encoded)]
        start += len(encoded)
        records[file.stem] = entry
        chunks.append(encoded)
    if len({tuple(a["origin"]) for a in records.values()}) != len(records):
        raise ValueError("Repeated field origin")
    model = {
        "sample": "PHerc0500P2",
        "segment": "20250825181859--1",
        "scans": ORDER,
        "voxel_um": [2.215, 4.317, 9.362],
        "depth_um": [(j - 10) * 886 / 100 for j in range(21)],
        "fine_layers_inclusive": [[17 + 4 * j, 20 + 4 * j] for j in range(21)],
        "fields": records,
        "specs": SPECS,
        "order": list(SPECS),
        "encoding": "Independent base64 slices in field order. C order. Pack boolean bits least significant first within each byte.",
        "credit": "Vesuvius Challenge and contributors. CT, marks and derivatives under CC BY-NC 4.0. See DATA.md.",
    }
    page = (HERE / "p2_view.html.in").read_text("utf-8")
    for marker, value in (
        (
            "@@MODEL@@",
            json.dumps(
                model, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).replace("<", r"\u003c"),
        ),
        ("@@PAYLOAD@@", "".join(chunks)),
        ("@@APP@@", (HERE / "p2_view.js").read_text("utf-8")),
    ):
        if page.count(marker) != 1:
            raise ValueError(f"Expected exactly one {marker}")
        page = page.replace(marker, value)
    html = page.encode()
    meta = {**model, "html_bytes": len(html), "html_sha256": digest(html)}
    return {
        "view.html": html,
        "view.json": (
            json.dumps(meta, indent=2, sort_keys=True, allow_nan=False) + "\n"
        ).encode(),
    }


def extremes(scores, ct, label_cache, out):
    """Inspect the largest coarse-scan AP gain and loss after the main comparison."""
    from eight_data import read, require
    from p2_cpu import field
    from p2_eval import audit_scores, targets

    plan, maps, valid, _ = audit_scores(scores)
    y, known, _ = targets(label_cache, plan)
    study = read(ROOT / "study.json")
    require(study == read(ct / "study.json"), "Different CT input")
    panel = read(ROOT / "metrics.json")["primary"]
    rows = panel["fields"]
    require(
        [r["origin"] for r in rows] == [r["origin"] for r in plan["fields"]],
        "Mismatched score origins",
    )
    mixed = [
        (r["paired"]["ap"] - r["base"]["ap"], i)
        for i, r in enumerate(rows)
        if 0 < r["positives"] < r["n"]
    ]
    require(len(mixed) == panel["within"]["ap"]["mixed"], "Field count changed")
    hi = min(mixed, key=lambda t: (-t[0], t[1]))
    lo = min(mixed)
    require(hi[0] > 0 > lo[0], "Expected both directions")
    if out:
        out.mkdir(parents=True, exist_ok=False)
    for name, (change, i) in zip("EF", [hi, lo], strict=True):
        record = rows[i]
        x, g = field(ct, i, study["fields"][i])
        require(np.array_equal(valid[i], g), "Mask mismatch")
        data = {
            "ct": x[:3],
            "valid": g[:3],
            "origin": np.asarray(record["origin"], dtype="<i8"),
            "baseline": maps["base"][i, :3],
            "paired": maps["paired"][i, :3],
            "labels": y[i] & known[i],
            "support": known[i],
        }
        if out:
            with (out / (name + ".npz")).open("xb") as stream:
                np.savez_compressed(stream, **data)
        else:
            with np.load(ROOT / "examples" / (name + ".npz"), allow_pickle=False) as f:
                require(
                    set(f.files) == set(data)
                    and all(np.array_equal(f[k], a) for k, a in data.items()),
                    "Different post hoc field",
                )
        print(name, record["origin"], "AP change", change)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument(
        "--verify",
        action="store_true",
        help="Rebuild the published page and receipt and compare both byte for byte",
    )
    g.add_argument(
        "--output",
        type=Path,
        metavar="NEW_DIRECTORY",
        help="Write view.html and view.json to a new directory",
    )
    g.add_argument(
        "--extremes",
        action="store_true",
        help="Check two post hoc fields against the full study",
    )
    p.add_argument("--ct", type=Path)
    p.add_argument("--scores", type=Path)
    p.add_argument("--label-cache", type=Path)
    p.add_argument(
        "--out-cases",
        type=Path,
        help="Write E and F to a new folder instead of checking",
    )
    a = p.parse_args()
    if a.extremes:
        if not all([a.ct, a.scores, a.label_cache]):
            p.error("The extremes need --ct, --scores and --label-cache")
        extremes(a.scores, a.ct, a.label_cache, a.out_cases)
        return
    if any([a.ct, a.scores, a.label_cache, a.out_cases]):
        p.error("Study paths are only used with --extremes")
    try:
        result = build(ROOT / "examples")
        if a.output:
            a.output.mkdir()
        for name, blob in result.items():
            if a.verify:
                if (ROOT / name).read_bytes() != blob:
                    raise ValueError(f"Rebuild differs for {name}")
            else:
                with (a.output / name).open("xb") as file:
                    file.write(blob)
            print("verified" if a.verify else "wrote", name, len(blob), digest(blob))
    except (OSError, ValueError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
