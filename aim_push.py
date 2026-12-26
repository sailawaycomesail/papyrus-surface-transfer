# SPDX-License-Identifier: MIT
"""Point an isolated local VC3D session at a specific field control. Push only on request."""

from __future__ import annotations

import argparse
import json
import math
import os
import socket
import time
from pathlib import Path

from field_return import load_field, numeric_id, require

TOLERANCE = 0.001


def exchange(endpoint, requests):
    """One local write with one line per request. Wait for both replies before closing."""
    path = Path(endpoint)
    require(
        not path.is_symlink()
        and path.is_socket()
        and path.stat().st_uid == os.getuid(),
        "Expected your own private VC3D Unix socket",
    )
    frames = []
    for i, (method, params) in enumerate(requests, 1):
        obj = {"jsonrpc": "2.0", "id": i, "method": method, "params": params}
        frames.append(json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n")
    answers = {}
    payload = "".join(frames).encode()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(8)
        s.connect(str(path))
        begin = time.monotonic()
        s.sendall(payload)
        with s.makefile("rb") as stream:
            while len(answers) < len(requests):
                remaining = 8 - (time.monotonic() - begin)
                require(
                    remaining > 0,
                    "Bridge timeout. Inspect the session before continuing.",
                )
                s.settimeout(remaining)
                line = stream.readline(1_048_577)
                require(line.endswith(b"\n"), "Incomplete bridge reply")
                obj = json.loads(line)
                if "id" not in obj:
                    continue
                i = obj["id"]
                require(
                    type(i) is int and 1 <= i <= len(requests) and i not in answers,
                    "Unexpected reply ID",
                )
                answers[i] = obj
        elapsed = 1000 * (time.monotonic() - begin)
    return [answers[i] for i in range(1, len(requests) + 1)], elapsed


def call(endpoint, method, params=None):
    frames, _ = exchange(endpoint, [(method, params or {})])
    require("result" in frames[0], f"{method} failed. Inspect the VC3D session.")
    return frames[0]["result"]


def active(endpoint, project, spec):
    st = call(endpoint, "state.get")
    require(
        (st.get("project") or {}).get("path") == str(project)
        and st["project"]["writable"]
        and (st.get("volume") or {}).get("id") == spec["volume"]
        and (st.get("activeSurface") or {}).get("id") == numeric_id(spec),
        "Expected this exact open project, local volume and active surface",
    )
    require(
        st.get("segmentationEditingEnabled")
        and not st.get("correctionsPointMode")
        and not st.get("manualAddMode")
        and not any(st.get("autosave", {}).values()),
        "Enable ordinary editing on a clean test copy and finish pending saves",
    )
    views = [v["viewerId"] for v in st["viewers"] if v["surfName"] == "segmentation"]
    require(len(views) == 1, "Expected one segmentation viewer")
    return views[0]


def xyz(obj):
    values = [float(obj[k]) for k in "xyz"]
    require(all(map(math.isfinite, values)), "Non-finite XYZ")
    return values


def aim(endpoint, project, field, query, *, trace=None):
    """Select the actual stored XYZ. No click, editing operation, or search for a better point."""
    spec, parent, _, ref = load_field(Path(field))
    i, j = [a - b for a, b in zip(query, spec["grid_origin_rc"], strict=True)]
    require(
        0 < i < ref.shape[0] - 1 and 0 < j < ref.shape[1] - 1,
        "Target must be strictly inside the field",
    )
    target = ref[i, j].tolist()
    require(
        [x + o for x, o in zip(target, spec["origin_xyz"], strict=True)]
        == parent[tuple(query)].tolist(),
        "Wrong target",
    )
    point = dict(zip("xyz", target, strict=True))
    viewer = active(endpoint, project, spec)
    args = {
        "from": point,
        "to": point,
        "space": "volume",
        "button": "none",
        "viewer": viewer,
        "steps": 1,
    }
    move = call(endpoint, "canvas.drag", args)
    if trace:
        trace("hover", move)
    require(
        move.get("dragged") and move.get("button") == "none",
        "Expected a buttonless move",
    )
    scene = move["to"]["scene"]
    probe = call(
        endpoint, "canvas.get_cursor_volume_point", {"viewer": viewer, "scene": scene}
    )
    if trace:
        trace("probe", probe)
    require(
        probe.get("surfName") == "segmentation"
        and probe.get("volumePoint")
        and move["to"].get("volumePoint"),
        "Could not sample the segmentation surface",
    )
    measured = xyz(probe["volumePoint"])
    normal = xyz(probe["normal"])
    err = math.dist(measured, target)
    require(
        err <= TOLERANCE
        and math.dist(xyz(move["to"]["volumePoint"]), target) <= TOLERANCE,
        "Volume-coordinate check failed. Do not push.",
    )
    require(
        math.isclose(math.hypot(*normal), 1.0, abs_tol=1e-4),
        "Invalid reported surface normal",
    )
    return {
        "target_local_rc": [i, j],
        "target_local_xyz": target,
        "hover_xyz": measured,
        "hover_scene_xy": [scene["x"], scene["y"]],
        "hover_normal_xyz": normal,
        "hover_error_voxels": err,
    }


def pulse(endpoint, *, trace=None):
    """Two ordered, separately framed requests. No timer and no retries."""
    frames, ms = exchange(
        endpoint,
        [
            ("segmentation.push_pull.start", {"direction": "push", "alpha": False}),
            ("segmentation.push_pull.stop", {}),
        ],
    )
    if trace:
        trace("frames", frames)
    require(
        frames[0].get("result", {}).get("active")
        and frames[1].get("result", {}).get("stopped"),
        "Unconfirmed start/stop. Inspect the session. Do not automatically repeat.",
    )
    return {"pulse_ms": ms, "started": True, "stopped": True}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "field", type=Path, help="Working copy of the original field directory"
    )
    p.add_argument("row", type=int, help="Zero-based row in the parent grid")
    p.add_argument("column", type=int, help="Zero-based column in the parent grid")
    p.add_argument(
        "--socket",
        type=Path,
        required=True,
        help="Private local socket of the isolated test session",
    )
    p.add_argument(
        "--project",
        required=True,
        help="Exact path to the working .vcproj as seen inside VC3D",
    )
    p.add_argument(
        "--push",
        action="store_true",
        help="Issue one push on this disposable copy. VC3D may autosave.",
    )
    args = p.parse_args()
    try:
        record = aim(args.socket, args.project, args.field, [args.row, args.column])
        if args.push:
            record.update(pulse(args.socket))
        print(json.dumps(record, indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
