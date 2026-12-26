# SPDX-License-Identifier: MIT
"""Run the original and patched Villa CLI on either published Zarr fixture.

The only model accepted is the pinned ink_9um release. The source checkout
is read only. This program never downloads files or runs a training job.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path, PureWindowsPath

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "native"
DRIVER = "vesuvius/src/vesuvius/ink_detection/inference/infer.py"
PATCH = ROOT / "results" / "w029" / "villa-xy.patch"
PATCH_SHA = "f1e88c5e01587b6cab4d05394587d4fde1836f867f7c9744caf0db24de68ef54"
CHANGED = "b3aa7ba3ef64377902e08dae34e75133fc74b38287e52d2d94c906cc8bf013f3"
SOURCE = "c796b7d1a275fa5d381e3789db1790d23230091268f97c5b82b73d54e4911bfc"
WEIGHTS = "e635558ae6a1a807a7e5ec1e83adfd45bc3c0ac53883ea43f1d4e085d62a9cab"
GRIDS = {
    "w029": "c4499ad8d5d42e9ad39335d00f6759086fab80d08bff53d02e102b49977e46ed",
    "nine": "44b469c7c321c93b995d038d5d2ba712e96e7dee7c35ffbb395de2ad827b7b93",
}
ROIS = {
    "w029": ((128, 896, 128, 512), (128, 1024, 128, 640)),
    "nine": ((0, 768, 0, 640), (0, 896, 0, 640), (0, 768, 0, 512)),
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pinned(path, h):
    check(
        path.is_file() and not path.is_symlink() and file_hash(path) == h,
        f"Missing or changed file {path.name}",
    )


def sources(path):
    f = RESULTS / "villa-source.sha256"
    pinned(f, SOURCE)
    pins = {}
    for line in f.read_text().splitlines():
        sha, name = line.split("  ", 1)
        pinned(path / name, sha)
        pins[name] = sha
    check(len(pins) == 202 and DRIVER in pins, "Incomplete Villa sources")
    return pins


def snapshot(original, folder):
    pins = sources(original)
    pinned(PATCH, PATCH_SHA)
    folder.mkdir()
    for name, h in pins.items():
        dst = folder / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original / name, dst)
        pinned(dst, h)
    return pins


def apply_patch(folder, pins):
    pinned(PATCH, PATCH_SHA)
    subprocess.run(["git", "apply", "--no-index", str(PATCH)], cwd=folder, check=True)
    for name, h in pins.items():
        pinned(folder / name, CHANGED if name == DRIVER else h)


def grid_spec(study):
    p = RESULTS if study == "w029" else RESULTS / "transfer"
    path = p / "inputs.json"
    pinned(path, GRIDS[study])
    d = json.loads(path.read_bytes())
    return d["areas"] if study == "w029" else d


def check_grid(folder, area):
    check(
        folder.is_dir() and not folder.is_symlink(), "Expected a local Zarr directory"
    )
    tiles = area["tiles"]
    expected = {t["chunk"] for t in tiles} | {".zattrs", ".zarray"}
    check(
        {x.name for x in folder.iterdir()} == expected,
        f"Unexpected contents of {folder.name}",
    )
    check(not any(x.is_symlink() for x in folder.iterdir()), "Symlink inside volume")
    info = json.loads((folder / ".zarray").read_bytes())
    check(
        info
        == {
            "zarr_format": 2,
            "shape": area["shape_zyx"],
            "chunks": [21, 128, 128],
            "dtype": "|u1",
            "compressor": None,
            "fill_value": 0,
            "order": "C",
            "filters": None,
            "dimension_separator": ".",
        },
        "Different Zarr layout",
    )
    check(
        json.loads((folder / ".zattrs").read_bytes())
        == {"_ARRAY_DIMENSIONS": ["z", "y", "x"]},
        "Different axis labels",
    )
    for t in tiles:
        pinned(folder / t["chunk"], t["input_sha256"])


def verify_roi(meta, area, roi):
    check(
        PureWindowsPath(meta["input"]).name == area["name"]
        and meta["input_resolution"] == "0"
        and meta["parent_shape_yx"] == area["shape_zyx"][1:]
        and meta["roi_row_start_stop_col_start_stop"] == list(roi)
        and meta["stride"] == 64
        and meta["patch_size"] == 128
        and meta["blend_mode"] == "hann"
        and meta["layer_indices"] == list(range(2, 19))
        and meta["direction"] == "forward"
        and meta["parent_grid_retained"] is True,
        "Wrong output geometry",
    )


def output_info(file, area, roi):
    import tifffile

    with tifffile.TiffFile(file) as f:
        p = f.pages[0]
        check(
            len(f.pages) == 1
            and p.shape == (roi[1] - roi[0], roi[3] - roi[2])
            and p.dtype.name == "uint8"
            and int(p.photometric) == 1
            and int(p.tags.valueof("Orientation", 1)) == 1
            and p.is_tiled
            and p.tilewidth == p.tilelength == 128
            and p.compression.name == "LZW",
            "Expected one tiled 8-bit LZW image",
        )
        px = p.asarray()
    side = file.with_suffix(".tif.roi.json")
    verify_roi(json.loads(side.read_bytes()), area, roi)
    return {
        "tiff": file_hash(file),
        "frame": file_hash(side),
        "pixels": hashlib.sha256(px.tobytes()).hexdigest(),
    }


def invoke(command, cwd, env, log):
    with log.open("x") as f:
        p = subprocess.run(
            command, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT, check=False
        )
    check(p.returncode == 0, f"Villa failed. See {log}")


def environment(source, bindings, scratch):
    env = os.environ.copy()
    paths = [source / "vesuvius/src"]
    if bindings is not None:
        check(
            (bindings / "vc_reader").is_dir(), "Use the parent of the vc_reader package"
        )
        paths.append(bindings)
    paths.append(ROOT)
    env.update(
        PYTHONPATH=os.pathsep.join(map(str, paths)),
        PYTHONNOUSERSITE="1",
        PYTHONHASHSEED="0",
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1",
        TORCH_FORCE_WEIGHTS_ONLY_LOAD="1",
        TORCHINDUCTOR_CACHE_DIR=str(scratch / "inductor"),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="",
    )
    env.pop("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", None)
    return env


def run(args):
    villa = args.villa.resolve()
    inputs = args.inputs.resolve()
    out = args.out.absolute()
    checkpoint = args.checkpoint.resolve()
    check(
        not out.exists() and not out.is_symlink() and out.parent.is_dir(),
        "Use a new output directory with an existing parent",
    )
    check(
        not out.resolve().is_relative_to(villa)
        and not out.resolve().is_relative_to(inputs),
        "Keep outputs outside Villa and the Zarr inputs",
    )
    check(shutil.which("git"), "git is required to apply the patch in a temporary copy")
    pinned(checkpoint, WEIGHTS)
    areas = grid_spec(args.study)
    for area in areas:
        check_grid(inputs / area["name"], area)
    modes = ("mirror", "weave") if args.method == "both" else (args.method,)
    with tempfile.TemporaryDirectory(prefix="villa-local-") as tmp:
        scratch = Path(tmp)
        source = scratch / "villa"
        pins = snapshot(villa, source)
        bindings = args.bindings.resolve() if args.bindings else None
        env = environment(source, bindings, scratch)
        python = [sys.executable, "-P", "-B"]
        if args.check:
            apply_patch(source, pins)
            print(
                "Source pins, patch, model hash and CT inputs verified. No model run."
            )
            return
        out.mkdir()
        model = scratch / "local.pth"
        invoke(
            [*python, str(ROOT / "villa_checkpoint.py"), str(checkpoint), str(model)],
            scratch,
            env,
            out / "conversion.log",
        )
        local = file_hash(model)
        for mode in modes:
            if mode == "weave":
                apply_patch(source, pins)
            flags = ["--tta-mirror"] if mode == "mirror" else ["--tta-xy", "weave"]
            for area, roi in zip(areas, ROIS[args.study], strict=True):
                stem = mode + "-" + Path(area["name"]).stem
                tif = out / (stem + ".tif")
                log = out / (stem + ".log")
                print("Scoring", stem, flush=True)
                pinned(model, local)
                check_grid(inputs / area["name"], area)
                command = [
                    *python,
                    "-m",
                    "vesuvius.ink_detection.inference.infer",
                    str(inputs / area["name"]),
                    str(model),
                    str(tif),
                    "--device",
                    "cpu",
                    "--no-compile",
                    "--num-workers",
                    "0",
                    "--batch-size",
                    "1",
                    "--tta-batch-size",
                    "1",
                    "--direction",
                    "forward",
                    "--stride",
                    "64",
                    "--resolution",
                    "0",
                    "--roi",
                    *map(str, roi),
                    *flags,
                ]
                invoke(command, scratch, env, log)
                text = log.read_text(errors="replace")
                n = ((roi[1] - roi[0]) // 64 + (1 if roi[0] else -1)) * (
                    (roi[3] - roi[2]) // 64 + (1 if roi[2] else -1)
                )
                check(
                    "missing_keys=0 unexpected_keys=0" in text
                    and f"Selected {n} patches for inference" in text
                    and (
                        "tta_mirror=True"
                        if mode == "mirror"
                        else "In-plane augmentation: weave"
                    )
                    in text,
                    "Unexpected driver model, patch count or schedule",
                )
                evidence = output_info(tif, area, roi)
                evidence.update(
                    windows=n,
                    evaluations=4 * n,
                    origin_rc=[
                        area["origin_rc"][0] + roi[0],
                        area["origin_rc"][1] + roi[2],
                    ],
                    model=WEIGHTS,
                    study=args.study,
                    method=mode,
                    driver=file_hash(source / DRIVER),
                )
                with (out / (stem + ".json")).open("x") as f:
                    print(json.dumps(evidence, indent=2, sort_keys=True), file=f)
                print(stem, evidence["pixels"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--villa", type=Path, required=True, help="Stock Villa root at 54e1f07"
    )
    p.add_argument(
        "--bindings",
        type=Path,
        help="Parent of vc_reader when built outside the Python environment",
    )
    p.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Original pinned step-075000.pth. Its Python objects will not be loaded.",
    )
    p.add_argument(
        "--inputs",
        type=Path,
        required=True,
        help="Parent of area1.zarr and the other areas",
    )
    p.add_argument("--study", choices=tuple(GRIDS), required=True)
    p.add_argument("--method", choices=("both", "mirror", "weave"), default="both")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--check",
        action="store_true",
        help="Check pins and patch in a temporary copy, without model inference or persistent output",
    )
    run(p.parse_args())
