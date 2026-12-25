"""Assemble or verify the self-contained PHerc0009B field comparator, offline."""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
from hashlib import sha256
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from nine_metrics import METHODS

HERE = Path(__file__).resolve().parent
ROOT = HERE / "results" / "nine"
SIDE = 128
N_FIELDS = 78
N_METHODS = 9
MAX_BYTES = 45_000_000


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def arrays(root, row, index):
    r, c = row["origin"]
    expected = f"fields/r{r}-c{c}.npz"
    require(row["file"] == expected, f"Wrong field path at index {index}")
    data = (root / expected).read_bytes()
    require(sha256(data).hexdigest() == row["sha256"], f"Archive changed at {r},{c}")
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        ct, valid = z["ct"], z["valid"]
    for name, a, shape, dtype in [
        ("ct", ct, (N_METHODS, 21, SIDE, SIDE), np.uint8),
        ("valid", valid, (N_METHODS, SIDE, SIDE), np.bool_),
    ]:
        require(
            a.shape == shape
            and a.dtype == dtype
            and sha256(a.tobytes()).hexdigest() == row[name],
            f"Unexpected {name} at {r},{c}",
        )
    return ct[:, 10], valid


def block(ct, valid, scores, mask):
    """One independently decodable field. Missing raw scores have their own bits."""
    finite = np.isfinite(scores)
    require(
        np.all(finite[:-1] | ~valid[:-1])
        and np.all((scores[finite] >= 0) & (scores[finite] <= 1)),
        "Nonfinite valid score or probability outside [0,1]",
    )
    q = np.rint(np.where(finite, scores, 0).astype("f8") * 255).astype("u1")
    bits = np.packbits(np.stack([*valid, mask, finite[-1]]), bitorder="little")
    data = ct.tobytes() + q.tobytes() + bits.tobytes()
    return data + bytes(-len(data) % 3)


def compact(row, names, count):
    """Release only sample size and aggregate ranking measures, never class arrays."""
    require(row["n_supervised"] == count, "Coverage and metrics disagree")
    scores = {}
    for method in names:
        pair = [row["methods"][method][k] for k in ("ap", "auroc")]
        require(
            pair == [None, None]
            or all(
                type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1
                for v in pair
            ),
            "Unexpected ranking metric",
        )
        scores[method] = pair
    return {"n": count, "scores": scores}


def assemble(root, validation, order, *, synthetic=False):
    """Read numerical artifacts and a class-free validation mask. No network or model."""
    pins = read(root / "predictions.json")
    for name in ("study.json", "scores.json", "scores.npz"):
        require(
            sha256((root / name).read_bytes()).hexdigest()
            == pins["results/nine/" + name],
            "Changed prediction artifact " + name,
        )
    study = read(root / "study.json")
    receipt = read(root / "scores.json")
    rows = study["fields"]
    require(
        len(rows) == N_FIELDS
        and list(order) == study["order"] == receipt["order"] == [*METHODS, "raw"]
        and receipt["study"] == pins["results/nine/study.json"],
        "Unexpected study roster or method order",
    )
    require(
        validation.ndim == 2 and validation.dtype == bool, "Invalid validation mask"
    )
    with np.load(root / "scores.npz", allow_pickle=False) as z:
        scores = z["scores"]
    require(
        scores.shape == (N_FIELDS, N_METHODS, SIDE, SIDE)
        and list(scores.shape) == receipt["shape"]
        and scores.dtype == np.dtype("<f4")
        and sha256(scores.tobytes()).hexdigest() == receipt["scores"],
        "Score shape, dtype or digest mismatch",
    )
    main = read(root / "metrics.json")
    extra = read(root / "ablation.json")
    groups = {
        "common": (main["common"], METHODS),
        "native_guard": (main["native_guard"], ("native", "guard")),
        "guard_accepted": (extra["guard_accepted"], ("guard", "raw")),
        "guard_restored": (extra["guard_restored"], ("guard", "raw")),
        "triple": (extra["triple"], ("native", "guard", "raw")),
        "raw_common": (extra["common"], ("native", "guard", "raw")),
    }
    require(
        all(len(t["fields"]) == N_FIELDS for t, _ in groups.values()), "Field count"
    )
    origins = []
    payload = bytearray()
    fields = []
    for i, row in enumerate(rows):
        r, c = row["origin"]
        require(
            all(
                type(v) is int and v >= 0 and v % SIDE == 0 and v + SIDE <= limit
                for v, limit in zip((r, c), validation.shape, strict=True)
            )
            and [r, c] not in origins,
            "Invalid or repeated study origin",
        )
        origins.append([r, c])
        require(
            pins["results/nine/" + row["file"]] == row["sha256"],
            "Changed field receipt",
        )
        ct, valid = arrays(root, row, i)
        mask = validation[r : r + SIDE, c : c + SIDE]
        sample = block(ct, valid, scores[i], mask)
        require(len(payload) == i * len(sample), "Varying field record lengths")
        payload.extend(sample)
        common = valid[:-1].all(axis=0)
        guard, native = valid[order.index("guard")], valid[order.index("native")]
        raw = np.isfinite(scores[i, -1])
        regions = {
            "common": common,
            "native_guard": native & guard,
            "guard_accepted": guard & raw,
            "guard_restored": guard & ~native & raw,
            "triple": native & guard & raw,
            "raw_common": common & raw,
        }
        detail = {}
        for key, (table, names) in groups.items():
            field = table["fields"][i]
            require(field["origin_rc"] == [r, c], f"Field order differs in {key}")
            detail[key] = compact(
                field, names, int(np.count_nonzero(mask & regions[key]))
            )
        fields.append({"origin": [r, c], "panels": detail})
    pooled = {
        k: compact(t["pooled"], names, sum(f["panels"][k]["n"] for f in fields))
        for k, (t, names) in groups.items()
    }
    model = {
        "fields": fields,
        "order": list(order),
        "pooled": pooled,
        "synthetic": synthetic,
        "credits": (HERE / "DATA.md").read_text(encoding="utf-8"),
    }
    html = (HERE / "nine.html.in").read_text(encoding="utf-8")
    for key, text in {
        "APP": (HERE / "nine_app.js").read_text(encoding="utf-8"),
        "MODEL": json.dumps(model, separators=(",", ":"), allow_nan=False).replace(
            "<", "\\u003c"
        ),
        "PAYLOAD": base64.b64encode(payload).decode("ascii"),
    }.items():
        token = "@@" + key + "@@"
        require(html.count(token) == 1, f"Missing or repeated token {key}")
        html = html.replace(token, text)
    page = html.encode("utf-8")
    require(
        len(page) < MAX_BYTES and "@@" not in html, "Page size or template mismatch"
    )
    return page


def build(cache):
    from nine_labels import masks
    from nine_render import ORDER

    validation, _ = masks(cache, fetch=False)
    return assemble(ROOT, validation, ORDER)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--cache", type=Path, required=True, help="Existing support mask cache"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="New local HTML file")
    mode.add_argument(
        "--verify", action="store_true", help="Compare with results/nine/view.html"
    )
    args = parser.parse_args()
    try:
        page = build(args.cache)
        if args.verify:
            require(page == (ROOT / "view.html").read_bytes(), "Reader differs")
        else:
            with args.output.open("xb") as f:
                f.write(page)
    except (KeyError, IndexError, OSError, ValueError, BadZipFile) as exc:
        parser.error(str(exc))
    print(
        "Verified" if args.verify else "Wrote",
        len(page),
        "bytes",
        sha256(page).hexdigest(),
    )


if __name__ == "__main__":
    main()
