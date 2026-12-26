# SPDX-License-Identifier: MIT
"""Make a portable field browser and two-site comparison from the original bytes."""

import argparse
import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw

import contrast_census as census
import contrast_kit as kit
import contrast_probe as probe
import fine_projection as fine
from atlas_figure import Art, S, SUB, TEAL
from field_return import require
from fieldmap_plate import signed, tone
from local_source import digest
from paired_plate import array


def from_kit():
    """Only unpack explicitly named data with known individual digests."""
    with TemporaryDirectory() as td, ZipFile(kit.ARCHIVE) as z:
        for key, h in kit.projects().items():
            require(z.getinfo(key).file_size <= 1024**2, "Oversized project member")
            b = z.read(key)
            require(digest(b) == h, "Starter changed")
            target = Path(td) / key
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as f:
                f.write(b)
        return kit.audit(Path(td))


def cut(case):
    """Same extent on the original fine grid, including the rounded center voxel."""
    item = case["planes"]["fine"]
    h, w = item["shape"]
    require(h >= 97 and w == 215 and h % 2, "Missing fine XY window")
    return array(item["bytes"]).reshape(3, h, w)[1, h // 2 - 48 : h // 2 + 49]


def nearest(fields, i):
    """Search only the selected centers, breaking integer-distance ties lexically."""
    s, r, c = fields[i][:3]
    candidates = [
        ((f[1] - r) ** 2 + (f[2] - c) ** 2, f[1], f[2], j)
        for j, f in enumerate(fields)
        if s == f[0] and f[3] == 0
    ]
    require(bool(candidates), "No in-scope candidate")
    return min(candidates)[3]


def table(cases):
    data, cubes, report = census.load()
    fields = []
    for f, r in zip(data["fields"], report["fields"], strict=True):
        seg, y, x = f["name"]
        pieces, addresses = probe.layout(seg, [y, x])
        require(
            np.array_equal(
                addresses, [data["addresses"][j]["zyx"] for j in f["addresses"]]
            ),
            "Probe addresses differ",
        )
        require(f["name"] == r["name"], "Misaligned field results")
        lo = np.array(f["origin_zyx"])
        chunks = int(
            np.prod((lo + np.array(f["shape_zyx"]) - 1) // 128 - lo // 128 + 1)
        )
        fields.append(
            [
                seg,
                y,
                x,
                len(r["flat_slots"]),
                f["addresses"],
                f["control_ids"],
                len(set().union(*pieces)),
                chunks,
            ]
        )
    controls = [
        [
            v["xyz"],
            int(v["trigger"]),
            q["positive_corner_bounds"],
            q["integer_bounds"],
            q["motion"],
        ]
        for v, q in zip(data["controls"], report["controls"], strict=True)
    ]
    xyz = [v["zyx"][::-1] for v in data["addresses"]]
    limits = np.column_stack([cubes.min((1, 2, 3)), cubes.max((1, 2, 3))]).tolist()
    selected = []
    for i, f in enumerate(fields):
        j = nearest(fields, i)
        p, q = (np.array(controls[fields[k][5][12]][0]) for k in (i, j))
        f.extend([j, round(float(np.linalg.norm(p - q)) * 2.215, 1)])
        for case in cases:
            if f[:3] == [case["segment"], *case["center"]]:
                require(
                    [limits[a] for a in f[4]] == case["support"][0],
                    "Cube ranges disagree",
                )
                selected.append((case["center"][0], i))
    selected = [i for _, i in sorted(selected)]
    require(
        len(selected) == 2 and fields[selected[0]][8:] == [selected[1], 484.5],
        "The illustrated pair changed",
    )
    return [fields, controls, xyz, limits, selected], cubes


def additional(data, cubes):
    """Keep the two fresh studies separate, including verdicts and single-field costs."""
    import contrast_enriched as near
    import contrast_holdout as remote
    import fieldmap_index as index

    fields, controls, xyz, limits, _ = data
    pieces = [cubes]
    for group, module in enumerate([remote, near], start=1):
        module.verify()
        plan, report = [
            json.loads((module.ROOT / name).read_bytes())
            for name in ["plan.json", "report.json"]
        ]
        arrays = module.unpack(plan, (module.ROOT / "cubes.zip").read_bytes())
        for row, score in zip(plan["rows"], report["rows"], strict=True):
            seg = row["segment"]
            r, c = row["center_rc"]
            grid = index.grids(seg)["fine"][r - 2 : r + 3, c - 2 : c + 3].reshape(25, 3)
            array = arrays[row.get("id", seg)]
            addresses = []
            ids = []
            for point, center, box in zip(grid, row["rounded_zyx"], array, strict=True):
                result = census.signature(center, point.astype(float), box)
                ids.append(len(controls))
                controls.append(
                    [
                        point.tolist(),
                        0,
                        result["positive_corner_bounds"],
                        result["integer_bounds"],
                        result["motion"],
                    ]
                )
                addresses.append(len(xyz))
                xyz.append(center[::-1])
                limits.append(result["minmax"])
            require(
                [limits[k] for k in addresses] == score["ranges"],
                "Incorrect test bounds",
            )
            pieces.append(array.reshape(25, 13, 13, 13))
            cost = score["chunks"]
            fields.append(
                [
                    seg,
                    r,
                    c,
                    len(score["constant_indices"]),
                    addresses,
                    ids,
                    cost["all_cubes"],
                    cost["full"],
                    len(fields),
                    0,
                    group,
                    cost["greedy"],
                ]
            )
    require(
        len(fields) == 99 and len(xyz) == 648 and len(controls) == 647,
        "Test inventory changed",
    )
    return np.concatenate(pieces)


def page(cases):
    data, cubes = table(cases)
    cubes = additional(data, cubes)
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False)
    require(not any(c in payload for c in "<>&"), "Unexpected control data")
    content = Path(__file__).with_name("contrast.html.in").read_text(encoding="utf8")
    for tag, value in (
        ("@TABLE@", payload),
        ("@CT@", base64.b64encode(cubes.tobytes()).decode()),
        (
            "@CUTS@",
            base64.b64encode(np.stack([cut(c) for c in cases]).tobytes()).decode(),
        ),
    ):
        require(content.count(tag) == 1, "Missing template slot")
        content = content.replace(tag, value)
    return content.encode()


def figure(cases, reports):
    p = Art(1308)
    p.text(
        60,
        34,
        "PHerc0343P    /    20250511003658    /    COLUMN 78    /    2.215 µm FINE SCAN",
        20,
        TEAL,
        "Sans-Bold",
    )
    p.text(57, 78, "Can the scan show a small edit?", 55, style="Serif")
    p.text(
        60,
        156,
        "The same 48 VC3D pushes moved each center by 5.45 µm. The fields lie 484.5 µm apart.",
        26,
        SUB,
    )
    for i, label in enumerate(
        ("Native XY", "Surface before", "Surface after", "After minus before")
    ):
        p.text(60 + 334 * i, 223, label, 23, style="Sans-Bold")
    for i, (case, checks) in enumerate(zip(cases, reports, strict=True)):
        y = 276 + 433 * i
        row = case["center"][0]
        a, b = [array(d).reshape(312, 312) for d in case["surface"]]
        plane = cut(case)[:, 59:156]
        require(plane.shape == (97, 97), "Invalid XY extent")
        values = checks["center_samples"]
        p.text(
            60,
            y,
            f"Row {row}    /    {checks['flat_neighborhoods'][0]} of 25 flat",
            22,
            "#994515" if not i else TEAL,
            "Sans-Bold",
        )
        p.text(394, y, f"Center sample   {values[0]:.2f}  →  {values[1]:.2f}", 22)
        p.text(
            1380,
            y,
            f"{checks['portable_changed']:,} of 97,344 pixels changed",
            21,
            SUB,
            "Sans",
            "rt",
        )
        for j, panel in enumerate(
            (tone(plane), tone(a), tone(b), signed(b.astype(int) - a))
        ):
            tile = panel.resize((312 * S, 312 * S), Image.Resampling.NEAREST)
            if j == 0:
                pen = ImageDraw.Draw(tile)
                for size, color in ((7, "#122e34"), (4, "#ffcf6b")):
                    pen.rectangle(
                        (135 * S, 135 * S, 177 * S - 1, 177 * S - 1),
                        outline=color,
                        width=size,
                    )
            p.image.paste(tile, ((60 + 334 * j) * S, (y + 42) * S))
        z = case["planes"]["fine"]["z"][1]
        p.text(60, y + 369, f"Z {z}   ·   97 × 97 voxels", 19, SUB)
        p.text(
            394,
            y + 369,
            f"Zero offset    /    312 × 312    /    {case['gap']['above_both']} controls still have a placement warning",
            20,
            SUB,
        )
    p.rule(60, 1120, 1380, 1120)
    p.text(
        60,
        1142,
        "The gold box spans the central 13 × 13 voxels. Flatness uses the full 13 × 13 × 13 cube.",
        22,
    )
    p.text(60, 1185, "Grayscale window 32–160. Difference saturates at", 21, SUB)
    p.text(612, 1185, "−32 blue", 21, "#205290", "Sans-Bold")
    p.text(734, 1185, "+32 orange", 21, "#994515", "Sans-Bold")
    p.text(
        1380,
        1185,
        "Variation cannot identify the correct sheet.",
        20,
        SUB,
        "Sans",
        "rt",
    )
    p.text(
        60,
        1253,
        "Vesuvius Challenge contributors · CC BY-NC 4.0 · CT crops, edits and analysis by OpenAI Codex agents",
        18,
        SUB,
    )
    return p.bytes()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--output", type=Path, help="Write to a new folder")
    a = cli.parse_args()
    cases, reports = from_kit()
    artifacts = {"inspect.html": page(cases), "fields.png": figure(cases, reports)}
    if a.verify:
        for name, b in artifacts.items():
            require((kit.ROOT / name).read_bytes() == b, "Changed " + name)
    else:
        dest = fine.new_path(a.output)
        with TemporaryDirectory(dir=dest.parent) as d:
            stage = Path(d) / "images"
            stage.mkdir()
            for name, b in artifacts.items():
                (stage / name).write_bytes(b)
            fine.publish(stage, dest)
    print(
        "Verified two native XY cuts, 99 fields and 2,475 control slots across three separate studies"
    )


if __name__ == "__main__":
    main()
