# SPDX-License-Identifier: MIT
"""Use a verified Linux VC3D AppImage to create an editable field offline."""

from __future__ import annotations

import argparse
from contextlib import closing
from hashlib import sha256
import inspect
import itertools
import json
import os
from pathlib import Path
import platform
import re
import shutil
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory


from field_return import (
    apply,
    load_field,
    numeric_id,
    read_doc,
    read_grid,
    read_store,
    require,
    store_doc,
    volume,
)

IMAGE_SHA256 = "6ffe32932322610ff9cb13ea1edb3236162b9ff5886bc417f256d2444dd0145d"
IMAGE_BYTES = 138414584
SQUASH_OFFSET = 944632
AUTHOR = "Papyrus surface transfer"
HOST = "offline-builder"


def _inside():
    """Standalone standard-library worker, executed only inside the sandbox."""
    import json
    import os
    from pathlib import Path
    import socket
    import subprocess
    import time

    def check(ok, message):
        if not ok:
            raise RuntimeError(message)

    os.umask(0o077)
    for folder in ("/run/home", "/run/settings", "/run/xdg"):
        Path(folder).mkdir(mode=0o700)
    Path("/run/settings/VC3D.ini").write_text(
        "[viewer]\nusername=Papyrus surface transfer\nremote_cache_dir=/tmp/cache\n"
        "[project]\nshow_open_data_catalog_on_startup=false\nauto_open=0\n"
        "[perf]\nremote_download_automatic=false\nremote_download_parallelism=1\n"
    )
    check(socket.gethostname() == "offline-builder", "Expected isolated host")
    check(not Path("/dev/dri").exists(), "Unexpected display device")
    sock = Path("/run/vc3d.sock")
    spec = json.loads(Path("/work/case/field.json").read_bytes())
    uid = json.loads(Path("/work/import.tifxyz/meta.json").read_bytes())["uuid"]
    path = "/work/case/" + spec["sample"] + ".vcproj"
    database = "/work/case/surfaces.vcobj"

    def call(method, params=None):
        payload = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.settimeout(15)
            client.connect(str(sock))
            client.sendall(json.dumps(payload).encode() + b"\n")
            with client.makefile("rb") as stream:
                for line in stream:
                    reply = json.loads(line)
                    if reply.get("id") == 1:
                        check(
                            "result" in reply,
                            method + " failed: " + str(reply.get("error")),
                        )
                        return reply["result"]
        raise RuntimeError("VC3D closed the bridge unexpectedly")

    def job(method, **params):
        task = call(method, params)
        for _ in range(300):
            status = call("job.status", {"jobId": task["jobId"]})
            if status["state"] == "succeeded":
                return status["result"]
            check(status["state"] != "failed", status["message"])
            time.sleep(0.1)
        raise TimeoutError(method)

    app = subprocess.Popen(
        ["/app/AppRun", "VC3D", "--cache-size", "1", "--agent-bridge-name", str(sock)]
    )
    try:
        for _ in range(600):
            check(app.poll() is None, "VC3D did not start")
            if sock.is_socket():
                break
            time.sleep(0.05)
        check(sock.is_socket(), "Local bridge is unavailable")
        state = call("state.get")
        check(
            state["authorConfigured"] and state["author"] == "Papyrus surface transfer",
            "Unexpected automatic import attribution",
        )
        created = call(
            "project.create",
            {"path": path, "newStore": database, "volume": "/work/case/ct.zarr"},
        )
        check(
            created["path"] == path
            and created["store"] == database
            and created["volume"] == "ct.zarr",
            "Unexpected store or CT location",
        )
        opened = call("volume.open", {"path": path})
        check(opened["volumeIds"] == [spec["volume"]], "Volume ID differs")
        active = call("state.get")
        check(
            active["project"]["writable"]
            and active["volume"]["id"] == spec["volume"]
            and active["volume"]["voxelSize"] == spec["voxel_um"],
            "Wrong CT binding",
        )
        result = job(
            "objects.import",
            kind="surface",
            path="/work/import.tifxyz",
            tags=["transfer"],
            bind={"scale": 1.0},
        )
        check(
            result["ingested"] == 1
            and result["uuids"] == [uid]
            and not any(
                result[k]
                for k in (
                    "cancelled",
                    "problems",
                    "existing",
                    "projectReplaced",
                    "fatalError",
                )
            ),
            "Import did not complete cleanly",
        )
        for _ in range(80):
            listed = call("segments.list")
            if not listed["loading"] and len(listed["segments"]) == 1:
                break
            time.sleep(0.05)
        (segment,) = listed["segments"]
        check(
            segment["id"] == uid
            and segment["name"] == spec["surface"]
            and segment["bound"]
            and segment["writable"],
            "Imported surface is not editable",
        )
        job("objects.export", uuid=uid, path="/work/export.tifxyz", validOnly=False)
        # Opening a disposable empty project closes the real document normally.
        empty = call("project.create", {"path": "/tmp/empty.vcproj"})
        status = call("volume.open", {"path": empty["path"]})
        check(status["opened"] and not status["volumeIds"], "Project did not close")
        check(
            call("state.get")["project"]["path"] == empty["path"],
            "Wrong active project",
        )
    finally:
        if app.poll() is None:
            app.terminate()
            try:
                app.wait(timeout=5)
            except subprocess.TimeoutExpired:
                app.kill()
                app.wait()


def _copy_file(source, dest):
    require(source.is_file() and not source.is_symlink(), "Expected a regular file")
    with source.open("rb") as src, dest.open("xb") as dst:
        shutil.copyfileobj(src, dst)


def _image(source, temp):
    """Hash a private snapshot, then extract only that same file."""
    require(source.stat().st_size == IMAGE_BYTES, "Wrong VC3D AppImage size")
    snapshot = temp / "VC3D.AppImage"
    _copy_file(source, snapshot)
    with snapshot.open("rb") as f:
        h = sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    require(h.hexdigest() == IMAGE_SHA256, "Wrong VC3D AppImage SHA-256")
    subprocess.run(
        [
            "/usr/bin/unsquashfs",
            "-no-progress",
            "-processors",
            "1",
            "-o",
            str(SQUASH_OFFSET),
            "-d",
            "app",
            snapshot.name,
        ],
        check=True,
        cwd=temp,
        env={"PATH": "/usr/bin:/bin", "LC_ALL": "C.UTF-8"},
        stdout=subprocess.DEVNULL,
        timeout=120,
    )


def _prepare(source, workspace):
    """Stage verified geometry and local CT only, never any prior database."""
    case = workspace / "case"
    case.mkdir()
    _copy_file(source / "field.json", case / "field.json")
    for folder in ("local.tifxyz", "parent.tifxyz", "ct.zarr"):
        directory = source / folder
        require(
            directory.is_dir() and not directory.is_symlink(),
            "Expected plain field directories",
        )
        (case / folder).mkdir()
        if folder == "ct.zarr":
            continue
        for name in ("x.tif", "y.tif", "z.tif", "meta.json"):
            _copy_file(directory / name, case / folder / name)
    spec, _, _, controls = load_field(case)
    require(re.fullmatch(r"PHerc(?:[0-9]+B?|0343P)", spec["sample"]), "Invalid sample")
    for name in ("surface", "volume"):
        require(
            re.fullmatch(r"[a-zA-Z0-9_.-]{1,192}", spec[name]), "Unexpected identifier"
        )
    axes = [range((n + 63) // 64) for n in spec["shape_zyx"]]
    blocks = [".".join(map(str, q)) for q in itertools.product(*axes)]
    for name in (".zarray", ".zattrs", "meta.json", *blocks):
        _copy_file(source / "ct.zarr" / name, case / "ct.zarr" / name)
    volume(case, spec)
    require(
        read_doc(case / "ct.zarr/.zattrs") == {"_ARRAY_DIMENSIONS": ["z", "y", "x"]},
        "Unexpected CT axes",
    )
    # Import a disposable copy with the same database UUID as field_store.
    # Keep the original, hash-pinned local.tifxyz unchanged in the output.
    staged = workspace / "import.tifxyz"
    staged.mkdir()
    for name in ("x.tif", "y.tif", "z.tif"):
        _copy_file(case / "local.tifxyz" / name, staged / name)
    meta = {
        "uuid": numeric_id(spec),
        "name": spec["surface"],
        "format": "tifxyz",
        "type": "seg",
        "scale": spec["scale"],
        "bbox": [controls.min((0, 1)).tolist(), controls.max((0, 1)).tolist()],
    }
    store_doc(staged / "meta.json", meta)
    return spec


def _desktop(temp):
    # The worker uses only the distribution's system Python. Its Unix socket,
    # settings and X display live on temporary filesystems inside the sandbox.
    worker = temp / "worker.py"
    worker.write_text(inspect.getsource(_inside) + "\n_inside()\n", encoding="utf-8")
    (temp / "passwd").write_text(
        f"builder:x:{os.getuid()}:{os.getgid()}:Builder:/run/home:/bin/bash\n"
    )
    (temp / "group").write_text(f"builder:x:{os.getgid()}:\n")
    args = [
        "/usr/bin/bwrap",
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--hostname",
        HOST,
        "--ro-bind",
        "/usr",
        "/usr",
    ]
    for directory in ("bin", "sbin", "lib", "lib64"):
        args += ["--symlink", "usr/" + directory, "/" + directory]
    args += [
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--tmpfs",
        "/run",
        "--tmpfs",
        "/var",
        "--tmpfs",
        "/dev/shm",
        "--dir",
        "/etc",
    ]
    for file in ("ld.so.cache", "fonts", "X11", "localtime"):
        args += ["--ro-bind", "/etc/" + file, "/etc/" + file]
    for file, mount in (
        ("passwd", "/etc/passwd"),
        ("group", "/etc/group"),
        ("app", "/app"),
        ("worker.py", "/worker.py"),
    ):
        args += ["--ro-bind", str(temp / file), mount]
    args += ["--bind", str(temp / "work"), "/work", "--chdir", "/work"]
    env = {
        "PATH": "/usr/bin:/bin",
        "LC_ALL": "C.UTF-8",
        "HOME": "/run/home",
        "USER": "builder",
        "LOGNAME": "builder",
        "TMPDIR": "/tmp",
        "VC3D_CONFIG_DIR": "/run/settings",
        "XDG_RUNTIME_DIR": "/run/xdg",
        "QT_QPA_PLATFORM": "xcb",
        "QT_OPENGL": "software",
        "LIBGL_ALWAYS_SOFTWARE": "1",
        "GALLIUM_DRIVER": "llvmpipe",
        "LP_NUM_THREADS": "1",
        "MESA_LOADER_DRIVER_OVERRIDE": "swrast",
        "__GLX_VENDOR_LIBRARY_NAME": "mesa",
        "__EGL_VENDOR_LIBRARY_FILENAMES": "/usr/share/glvnd/egl_vendor.d/50_mesa.json",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "CUDA_VISIBLE_DEVICES": "",
    }
    args += [
        "/usr/bin/xvfb-run",
        "-n",
        "91",
        "-s",
        "-screen 0 1600x1040x24 -nolisten tcp -noreset",
        "/usr/bin/python3",
        "-I",
        "-B",
        "/worker.py",
    ]
    with (temp / "run.log").open("w+b") as output:
        result = subprocess.run(
            args,
            cwd=temp,
            env=env,
            stdout=output,
            stderr=output,
            timeout=90,
            check=False,
        )
        if result.returncode:
            output.seek(max(0, output.tell() - 1600))
            raise RuntimeError(
                "Isolated desktop import failed.\n"
                + output.read().decode(errors="replace")
            )


def _verify(workspace, spec):
    root = workspace / "case"
    sample = spec["sample"]
    doc = read_doc(root / (sample + ".vcproj"))
    (store,) = doc["stores"]
    require(
        doc["format"] == "vcproj"
        and doc["version"] == 1
        and store["location"] == "surfaces.vcobj"
        and not store["read_only"]
        and doc["volumes"] == [{"location": "ct.zarr", "tags": []}]
        and doc["view"]["current_volume"] == spec["volume"]
        and all(
            doc["selections"][key] == store["id"]
            for key in (
                "surface",
                "fiber",
                "point_collection",
                "umbilicus",
                "volume_transform",
            )
        ),
        "Incorrect project layout or write route",
    )
    db = root / "surfaces.vcobj"
    require(
        not any(os.path.lexists(str(db) + s) for s in ("-wal", "-shm", "-journal")),
        "Store still in use or not checkpointed",
    )
    owner = root / "surfaces.vcobj-owner"
    if os.path.lexists(owner):
        require(
            not owner.is_symlink() and owner.is_file() and owner.stat().st_size == 0,
            "Unexpected owner file",
        )
        owner.rename(workspace / "closed-owner")
    require(
        {p.name for p in root.iterdir()}
        == {
            "field.json",
            "parent.tifxyz",
            "local.tifxyz",
            "ct.zarr",
            "surfaces.vcobj",
            sample + ".vcproj",
        },
        "Unexpected project file",
    )
    spec2, parent, _, controls = load_field(root)
    require(spec == spec2, "Field metadata changed")
    volume(root, spec)
    stored, meta = read_store(db, spec)
    exported, attrs = read_grid(workspace / "export.tifxyz", spec["local_shape_rc"])
    for points, description in ((stored, meta), (exported, attrs)):
        require(
            points.tobytes() == controls.tobytes(), "Changed XYZ in imported surface"
        )
        _, result = apply(spec, parent, controls, points, description)
        require(result["changed"] == 0, "Unexpected movement")
    with closing(
        sqlite3.connect(db.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as conn:
        require(
            conn.execute("SELECT DISTINCT author, host FROM store_commits").fetchall()
            == [(AUTHOR, HOST)],
            "Unexpected attribution in import history",
        )
        summary = conn.execute("SELECT scale,scale_y FROM surfaces").fetchone()
    return {
        "sample": sample,
        "segment": spec["segment"],
        "center_rc": spec["center_rc"],
        "shape_zyx": spec["shape_zyx"],
        "local_shape_rc": spec["local_shape_rc"],
        "ct_sha256": spec["ct_sha256"],
        "surface_uuid": numeric_id(spec),
        "control_sha256": sha256(controls.astype("<f4").tobytes()).hexdigest(),
        "live_scale": attrs["scale"],
        "summary_scale": list(summary),
        "bound": True,
        "writable": True,
        "appimage_sha256": IMAGE_SHA256,
    }


def build(field, output, appimage):
    """Create a new standalone project without touching the input field."""
    require(
        sys.platform == "linux" and platform.machine() == "x86_64", "Linux x86-64 only"
    )
    require(os.geteuid() != 0, "Use an ordinary unprivileged desktop account")
    field = Path(field).resolve(strict=True)
    output = Path(output).absolute()
    require(
        not os.path.lexists(output) and not output.resolve().is_relative_to(field),
        "Choose a new destination outside the input field",
    )
    for tool in ("unsquashfs", "bwrap", "xvfb-run", "Xvfb", "xauth", "python3"):
        require(os.access("/usr/bin/" + tool, os.X_OK), "Missing system tool: " + tool)
    with TemporaryDirectory(dir=output.parent) as folder:
        temp = Path(folder).resolve()
        workspace = temp / "work"
        workspace.mkdir(mode=0o700)
        spec = _prepare(field, workspace)
        _image(Path(appimage), temp)
        _desktop(temp)
        result = _verify(workspace, spec)
        require(not os.path.lexists(output), "Destination now exists")
        (workspace / "case").rename(output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("field", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--appimage", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.field, args.output, args.appimage), indent=2))


if __name__ == "__main__":
    main()
