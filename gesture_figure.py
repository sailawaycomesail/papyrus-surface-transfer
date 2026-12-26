# SPDX-License-Identifier: MIT
"""Draw the two recorded fields for VC3D pair 5 on the same parent lattice."""

import argparse
import json
from base64 import b64decode
from html import escape
from pathlib import Path

import numpy as np
from field_project import check, source
from gesture_replay import HERE, replay

INK = "#172e31"
GREEN = "#08665e"
RED = "#af382f"
ORANGE = "#f68427"
PAPER = "#fcfbf6"
SUB = "#445e5f"
PITCH = 36
SCALE = ("#dceee7", "#69b6a4", "#076a61", "#063c40")


def evidence():
    d = json.loads((HERE / "gesture.json").read_bytes())
    rows = [x for x in d["cases"] if x["pair"] == 5]
    check(d["format"] == "vc3d-paired-gesture-1" and len(rows) == 2, "Wrong trial")
    data = []
    for k, method in enumerate(("nearest", "locator")):
        (row,) = [x for x in rows if x["method"] == method]
        check(
            row["sample"] == "PHerc0211"
            and row["segment"] == "20261028201525"
            and row["query"] == [51, 6]
            and row["center"] == [51, 7 + k]
            and row["changed"] == 81
            and row["changed_rim"] == 32
            and row["missing_outer_controls"] == (4 if k == 0 else 0)
            and row["closed_store_and_export_match"]
            and row["saved_revision"] == 2
            and not row["default"]["accepted"]
            and (k == 1 or row["include_rim"]["reason"] == "Incomplete outer neighbors")
            and f"{row['target_motion_voxels']:.3f}" == ("0.529", "0.243")[k]
            and replay(row) == bool(k),
            "Unexpected placement or return",
        )
        # replay() checked the parent and local hashes and both return decisions.
        _, parent, initial, _, _ = source(
            row["sample"], row["segment"], row["center"], 4
        )
        observed = np.frombuffer(
            b64decode(row["edited_xyz_le_f32"], validate=True), "<f4"
        ).reshape(9, 9, 3)
        motion = np.linalg.norm(observed.astype("f8") - initial, axis=2)
        check(motion.min() > 0 and motion.max() < 0.60001, "Check displacement scale")
        holes = np.argwhere((parent[46:57, 2:14] < 0).any(axis=2)) + [46, 2]
        check(
            holes.tolist() == [[r, 2] for r in range(46, 50)],
            "Missing controls changed",
        )
        data.append((row, motion, {tuple(rc) for rc in holes}))
    check(
        rows[0]["parent_xyz_sha256"] == rows[1]["parent_xyz_sha256"],
        "Different parent grids",
    )
    return data


def color(distance):
    # Piecewise linear RGB ramp, one stop every 0.2 voxel. Cap sub-1e-5 roundoff.
    x = min(distance / 0.2, 3.0)
    i = min(int(x), 2)

    def channel(j):
        a, b = (int(col[j : j + 2], 16) for col in SCALE[i : i + 2])
        return round(a + (b - a) * (x - i))

    return "#" + "".join(f"{channel(j):02x}" for j in (1, 3, 5))


def diagram(data):
    out = []
    emit = out.append

    def text(x, y, message, size=20, fill=INK, weight=400, anchor="start"):
        emit(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{fill}">{escape(str(message))}</text>'
        )

    def rect(x, y, w, h, fill, extra=""):
        emit(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" {extra}/>')

    def cross(x, y):
        emit(
            f'<path d="M{x - 7},{y - 7}l14,14m0,-14l-14,14" stroke="{RED}" stroke-width="4.3" stroke-linecap="round"/>'
        )

    def target(x, y):
        for col, size in [(PAPER, 8), (ORANGE, 5)]:
            emit(
                f'<circle cx="{x}" cy="{y}" r="12" fill="none" stroke="{col}" stroke-width="{size}"/>'
            )

    def center(x, y):
        emit(f'<path d="M{x - 8},{y}h16m-8,-8v16" stroke="white" stroke-width="3.3"/>')

    def neighbor(x, y):
        emit(f'<circle cx="{x}" cy="{y}" r="5" fill="{SUB}"/>')

    emit(
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="886" viewBox="0 0 1100 886" role="img" aria-labelledby="title desc">'
    )
    emit('<title id="title">Two saved VC3D brush edits on PHerc0211, pair 5</title>')
    emit(
        '<desc id="desc">Rows 46 to 56 and columns 2 to 13 of the parent grid. Both fields include row 51, column 6. The field centered at (51, 7) needs four missing neighbors in column 2, rows 46 to 49. Return is blocked. The field centered at (51, 8) has a complete ring and passes the optional boundary check. The recorded pushes differ. Their target motions were 0.529 and 0.243 voxels, respectively. Color shows the XYZ movement of each of 81 controls.</desc>'
    )
    emit(
        "<metadata>Vesuvius Challenge and contributors, CC BY-NC 4.0. PHerc0211 segment 20261028201525. Derived surface geometry and VC3D edits from results/locator/gesture.json. Figure and checks by OpenAI Codex agents. Code licensed under MIT. See DATA.md.</metadata>"
    )
    emit('<defs><linearGradient id="motion">')
    for i, stop in enumerate(SCALE):
        emit(f'<stop offset="{i / 3:.6f}" stop-color="{stop}"/>')
    emit("</linearGradient></defs>")
    rect(0, 0, 1100, 886, PAPER)
    emit('<g font-family="Arial, Helvetica, sans-serif">')
    text(36, 35, "PHerc0211   ·   SEGMENT 20261028201525", 18, GREEN, 700)
    text(1064, 35, "VC3D BRUSH TEST   /   PAIR 05", 18, SUB, 700, "end")
    text(34, 82, "A one-column shift completes the outer ring", 40, INK, 700)
    text(
        36,
        118,
        "Both edits saved in VC3D. Returning an edit with --include-rim requires all 40 outer controls.",
        22,
        SUB,
    )
    emit(
        '<path d="M36,142H1064 M550,164V696 M36,718H1064" stroke="#c7d4cd" stroke-width="2"/>'
    )

    for idx, (row, motion, holes) in enumerate(data):
        dx = 540 * idx
        first = 96 + dx
        rc, cc = row["center"]
        q = tuple(row["query"])
        text(36 + dx, 181, ("Nearest 9 × 9", "Locator 9 × 9")[idx], 29, INK, 700)
        text(524 + dx, 180, f"Center ({rc}, {cc})", 21, SUB, 400, "end")
        edge = first + (cc - 7) * PITCH - 18
        rect(
            edge,
            222,
            396,
            396,
            "#ecece2",
            'rx="11" stroke="#617573" stroke-width="2" stroke-dasharray="7 4"',
        )
        rect(edge + 36, 258, 324, 324, PAPER, f'stroke="{GREEN}" stroke-width="2.5"')
        for c in range(2, 14):
            x = first + (c - 2) * PITCH
            text(
                x,
                211,
                c,
                17,
                "#ac4f0e" if c == q[1] else SUB,
                700 if c == q[1] else 400,
                "middle",
            )
        for r in range(46, 57):
            y = 240 + (r - 46) * PITCH
            text(
                53 + dx,
                y + 6,
                r,
                17,
                "#ac4f0e" if r == q[0] else SUB,
                700 if r == q[0] else 400,
                "middle",
            )
            for c in range(2, 14):
                x = first + (c - 2) * PITCH
                d = max(abs(r - rc), abs(c - cc))
                if (r, c) in holes:
                    cross(x, y)
                elif d == 5:
                    neighbor(x, y)
                elif d < 5:
                    mag = motion[r - rc + 4, c - cc + 4]
                    rect(x - 17, y - 17, 34, 34, color(mag))
                    if (r, c) == q:
                        target(x, y)
                    if (r, c) == (rc, cc):
                        center(x, y)
                else:
                    emit(f'<circle cx="{x}" cy="{y}" r="3" fill="#becac6"/>')
        text(
            36 + dx,
            659,
            ("Return blocked", "Return accepted")[idx],
            25,
            RED if idx == 0 else GREEN,
            700,
        )
        motion_q = motion[tuple(row["target_local_rc"])]
        text(524 + dx, 658, f"Target moved {motion_q:.3f} voxels", 19, INK, 400, "end")
        text(
            36 + dx,
            692,
            (
                "Four gaps in column 2 interrupt the ring.",
                "The ring starts at column 3, clear of the gaps.",
            )[idx],
            21,
            SUB,
        )
    target(52, 753)
    text(79, 760, "Target (51, 6)", 20, INK, 700)
    rect(307, 738, 30, 30, GREEN)
    center(322, 753)
    text(348, 760, "Field center", 20)
    neighbor(570, 753)
    text(589, 760, "Outer neighbor", 20)
    cross(849, 753)
    text(871, 760, "Missing control", 20)
    text(36, 810, "Movement (voxels)", 20, INK, 700)
    rect(285, 794, 300, 19, "url(#motion)")
    for i in range(4):
        text(285 + 100 * i, 836, f"{i * 0.2:.1f}", 17, SUB, 400, "middle")
    text(647, 810, "Each square is one of 81 edited controls.", 20, SUB)
    text(
        36,
        865,
        "Axes show the same parent rows and columns. The two pushes produced different displacements.",
        21,
        INK,
    )
    emit("</g></svg>")
    return "\n".join(out) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, help="New SVG file")
    args = p.parse_args()
    if (
        args.output.exists()
        or args.output.is_symlink()
        or not args.output.parent.is_dir()
    ):
        p.error("Choose a new file in an existing directory")
    svg = diagram(evidence())
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
        f.write(svg)


if __name__ == "__main__":
    main()
