"""Compare Villa's native TIFXYZ reader with independent, direct TIFF decoding."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from demo import OUT, SAMPLES, json_out, native_grid
from mesh import CACHE, FILES, RESULTS, load_grid, read_registration, valid_mask
from transfer import mapping, move


def check(path, executable, expected=None):
    direct, meta = load_grid(path)
    xyz, valid, header = native_grid(executable, path)
    mask = valid_mask(direct)
    if not np.array_equal(mask, valid) or not np.array_equal(direct, xyz):
        raise ValueError(f"Vertex or validity mismatch in {path}")
    if any(header[k] != meta[k] for k in ["scale", "uuid"]):
        raise ValueError(f"Scale or UUID mismatch in {path}")
    if expected is not None and not np.array_equal(xyz, expected):
        raise ValueError(
            f"Native readback differs from freshly transferred source for {path.name}"
        )
    return {
        "shape": header["shape"],
        "n_valid": int(mask.sum()),
        "n_missing": int(mask.size - mask.sum()),
        "xyz_float32_le_sha256": sha256(
            xyz.astype("<f4", copy=False).tobytes()
        ).hexdigest(),
    }


def audit(executable, root):
    if root is None:
        keys = json.loads(Path(__file__).with_name("mesh_sources.json").read_text())
        root = RESULTS / "meshes"
        targets = {s: read_registration(s)["new_id"] for s in SAMPLES}
        files = [
            root / f"{key}-on-{targets[key.split('/')[0]]}.tifxyz"
            for key in keys
            if key.split("/")[0] in SAMPLES
        ]
    else:
        files = sorted(path for path in root.rglob("*.tifxyz") if path.is_dir())
    if not files:
        raise ValueError("No grids under " + str(root))
    audits = {str(path.relative_to(root)): check(path, executable) for path in files}
    return {
        "reader": "vcr::tifxyz::read",
        "tests": ["exact XYZ", "exact validity", "metadata scale", "metadata UUID"],
        "grids": len(files),
        "valid_vertices": sum(m["n_valid"] for m in audits.values()),
        "missing_vertices": sum(m["n_missing"] for m in audits.values()),
        "files": audits,
    }


def selected(executable):
    """Check every published mapping, source pin and archived XYZ plane against the selected model."""
    base = RESULTS / "selected"
    pins = {
        **json.loads(Path(__file__).with_name("mesh_sources.json").read_text()),
        **json.loads((base / "sources.json").read_text()),
    }
    targets = sorted({key.split("/")[0] for key in pins})
    audits = {}
    archives = {}
    for sample in targets:
        reg, method, model = mapping(sample)
        name = f"{sample}-on-{reg['new_id']}.zip"
        with ZipFile(base / name) as arc:
            report = json.loads(arc.read("manifest.json"))
            if report != json.loads((base / (sample + ".json")).read_text()):
                raise ValueError("Published and packed manifests differ for " + name)
            ids = [
                report[k] for k in ["sample", "source", "target", "method", "archive"]
            ]
            if ids != [sample, reg["old_id"], reg["new_id"], method, name]:
                raise ValueError("Unexpected source, destination or method for " + name)
            expected_files = set()
            for row in report["grids"]:
                key = sample + "/" + row["segment"]
                folder = f"{row['segment']}-{method}-on-{reg['new_id']}.tifxyz"
                if (
                    key in audits
                    or row["directory"] != folder
                    or pins[key]["path"] != row["source_path"]
                ):
                    raise ValueError("Grid identity mismatch for " + key)
                with TemporaryDirectory() as temp:
                    path = Path(temp) / folder
                    path.mkdir()
                    for filename in FILES:
                        member = folder + "/" + filename
                        expected_files.add(member)
                        data = arc.read(member)
                        if sha256(data).hexdigest() != row["sha256"][filename]:
                            raise ValueError("Unexpected archive digest for " + member)
                        if (
                            sha256((CACHE / key / filename).read_bytes()).hexdigest()
                            != pins[key]["sha256"][filename]
                        ):
                            raise ValueError(
                                "Source digest mismatch for " + key + "/" + filename
                            )
                        (path / filename).write_bytes(data)
                    grid, meta = load_grid(CACHE / key)
                    expected, info = move(grid, reg, model)
                    result = check(path, executable, expected)
                    attrs = json.loads((path / "meta.json").read_text())
                    if (
                        attrs["scale"] != meta["scale"]
                        or attrs["scale"] != row["scale"]
                        or attrs["uuid"] != path.stem
                        or result["n_valid"] != info["retained"]
                        or info["retained"] != row["retained"]
                        or result["shape"] != row["shape_rc"]
                    ):
                        raise ValueError(
                            "Scale, identifier, shape or retained count mismatch for "
                            + key
                        )
                    audits[key] = {
                        **result,
                        "directory": folder,
                        "method": method,
                        "target": reg["new_id"],
                    }
            members = [f for f in arc.namelist() if ".tifxyz/" in f]
            if sorted(expected_files) != sorted(members):
                raise ValueError(
                    "Unexpected, repeated or absent grid member in " + name
                )
            archives[name] = {
                "method": method,
                "grids": len(report["grids"]),
                "source": reg["old_id"],
                "target": reg["new_id"],
            }
    if set(audits) != set(pins):
        raise ValueError("Incomplete source coverage")
    return {
        "reader": "vcr::tifxyz::read",
        "tests": [
            "source and packed file SHA-256",
            "archive contents and manifest",
            "selected model",
            "fresh source remap vs native XYZ",
            "exact XYZ vs tifffile",
            "exact validity",
            "shape",
            "metadata scale and UUID",
            "retained count",
        ],
        "archives": archives,
        "grids": len(audits),
        "valid_vertices": sum(m["n_valid"] for m in audits.values()),
        "missing_vertices": sum(m["n_missing"] for m in audits.values()),
        "files": audits,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("executable", type=Path, help="Compiled demo-villa executable")
    p.add_argument(
        "--root",
        type=Path,
        help="Audit every .tifxyz folder under this path instead of the three-sample affine set",
    )
    p.add_argument(
        "--selected",
        action="store_true",
        help="Read all user-facing archives and recompute each grid from its pinned source",
    )
    p.add_argument("--output", type=Path, help="JSON report path, required with --root")
    args = p.parse_args()
    if args.root and not args.output:
        p.error("--root requires a separate --output")
    if args.selected and args.root:
        p.error("Choose --selected or --root")
    exe = args.executable.resolve()
    report = selected(exe) if args.selected else audit(exe, args.root)
    output = args.output or OUT / (
        "villa-selected.json" if args.selected else "villa-readback.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    json_out(output, report)
    print({k: v for k, v in report.items() if k != "files"})
