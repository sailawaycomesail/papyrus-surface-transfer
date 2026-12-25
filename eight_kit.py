"""Build the small, offline PHerc0841 starting kit from exact repository bytes."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
FILES = (
    "DATA.md",
    "EIGHT_QUICKSTART.md",
    "LICENSE",
    "baselines.py",
    "bundle_sources.py",
    "bundles.py",
    "coarse.py",
    "continuous.py",
    "continuous_blend.py",
    "continuous_cpu.py",
    "continuous_plan.py",
    "continuous_region.py",
    "continuous_view.py",
    "cross_bundle.py",
    "cross_geometry.py",
    "cross_native.py",
    "cross_render.py",
    "cross_surface.py",
    "cross_survey.py",
    "ct.py",
    "demo.py",
    "earlier_grid.py",
    "earlier_predict.py",
    "eight_data.py",
    "eight_grid.py",
    "eight_patch.py",
    "eight_region.py",
    "eight_render.py",
    "ink.py",
    "ink_patch.py",
    "ink_reference.py",
    "ink_split.py",
    "inspect_surface.py",
    "label_bundle.py",
    "layout.json",
    "mesh.py",
    "nine_export.py",
    "nine_grid.py",
    "nine_maps.py",
    "nine_overlap.py",
    "nine_render.py",
    "pitch.py",
    "pitch_check.py",
    "pitch_pairs.py",
    "pitch_patch.py",
    "pitch_plan.py",
    "pitch_score.py",
    "pitch_study.py",
    "pitch_villa.py",
    "pooled_grid.py",
    "probes.py",
    "ray_check.py",
    "ray_fields.py",
    "ray_guard.py",
    "ray_plan.py",
    "ray_verify.py",
    "ray_villa.py",
    "reader_oracle.py",
    "refine.py",
    "register.py",
    "replica_bundle.py",
    "replica_geometry.py",
    "replica_native.py",
    "replica_plan.py",
    "requirements.txt",
    "results/PHerc0139.json",
    "results/PHerc0814.json",
    "results/eight/examples.zip",
    "results/eight/grids.zip",
    "results/eight/volumes.json",
    "results/ink/inputs.json",
    "results/nine/volumes.json",
    "results/selected/sources.json",
    "selected_support.py",
    "selection.py",
    "support.py",
    "transfer.py",
)


def build():
    data = {name: (HERE / name).read_bytes() for name in FILES}
    data["README.md"] = data.pop("EIGHT_QUICKSTART.md")
    data["SHA256SUMS"] = "".join(
        f"{sha256(a).hexdigest()}  {name}\n" for name, a in sorted(data.items())
    ).encode()
    out = BytesIO()
    with ZipFile(out, "w") as z:
        for key, raw in sorted(data.items()):
            entry = ZipInfo(key, (2026, 12, 25, 0, 0, 0))
            entry.compress_type = ZIP_DEFLATED
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            z.writestr(entry, raw, compresslevel=6)
    return out.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    raw = build()
    if args.out:
        with args.out.open("xb") as f:
            f.write(raw)
    elif (HERE / "results/eight/kit.zip").read_bytes() != raw:
        p.error("Kit differs from the project files")
    print(len(FILES), "project files", len(raw), "bytes", sha256(raw).hexdigest())
