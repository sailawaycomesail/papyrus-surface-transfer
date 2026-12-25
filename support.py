"""Generate UV masks for inspecting or filtering transferred vertices.

Use original points to check the fit hull, and use the actual stored points
when looking up the two coarsened CT arrays. No CT intensity is used for fitting.
"""

import json
import numpy as np
from scipy.spatial import Delaunay
from PIL import Image
from coarse import PAIRS, preview
from mesh import CACHE, RESULTS, load_grid, read_registration, valid_mask

PRESENT, IN_HULL, OLD_SIGNAL, NEW_SIGNAL = 1, 2, 4, 8


def signal(points, image):
    """Nonzero level-5 bin, conservatively treating unavailable edge bins as unknown."""
    cells = np.floor(np.asarray(points)[:, ::-1] / 32).astype(np.int64)
    known = ((cells >= 0) & (cells < np.asarray(image.shape))).all(axis=1)
    result = np.zeros(len(cells), bool)
    result[known] = image[tuple(cells[known].T)] > 0
    return result


def build(sample):
    reg = read_registration(sample)
    training = np.asarray([p["old_xyz"] for p in reg["points"] if p["used_for_fit"]])
    hull = Delaunay(training)
    before, after = (preview(sample, v) for v in PAIRS[sample])
    mesh = json.loads((RESULTS / f"mesh-{sample}.json").read_text())
    dest = RESULTS / "support" / sample
    dest.mkdir(exist_ok=True, parents=True)
    details = []
    for g in mesh["grids"]:
        name = g["segment"]
        old, _ = load_grid(CACHE / sample / name)
        new, _ = load_grid(RESULTS / g["output"])
        ok = valid_mask(new)
        x, y = old[ok], new[ok]
        inside = hull.find_simplex(x) >= 0
        if int((~inside).sum()) != g["n_outside_fit_hull"]:
            raise ValueError(f"Hull mismatch for {name}")
        visible1 = signal(x, before)
        visible2 = signal(y, after)
        flags = np.zeros(ok.shape, np.uint8)
        flags[ok] = (
            PRESENT + IN_HULL * inside + OLD_SIGNAL * visible1 + NEW_SIGNAL * visible2
        )
        path = dest / f"{name}.png"
        Image.fromarray(flags).save(path)
        if not np.array_equal(np.asarray(Image.open(path)), flags):
            raise ValueError("PNG readback mismatch")
        details.append(
            dict(
                segment=name,
                grid=g["output"],
                mask=str(path.relative_to(RESULTS)),
                retained=int(ok.sum()),
                inside_hull=int(inside.sum()),
                both_nonzero=int((visible1 & visible2).sum()),
                all_checks=int((flags == 15).sum()),
            )
        )
    probes = json.loads((RESULTS / f"mesh-probes-{sample}.json").read_text())["probes"]
    examples = []
    for p in probes:
        flags = np.asarray(Image.open(dest / (p["segment"] + ".png")))
        code = int(flags[tuple(p["row_col"])])
        measurable = p["registered_ncc"] is not None and p["identity_ncc"] is not None
        examples.append(
            dict(
                segment=p["segment"],
                row_col=p["row_col"],
                flags=code,
                measurable=measurable,
            )
        )
    counts = {
        k: sum(d[k] for d in details)
        for k in ["retained", "inside_hull", "both_nonzero", "all_checks"]
    }
    if mesh["n_mapped_vertices"] != counts["retained"]:
        raise ValueError("Mismatch in total vertices")
    print(sample, counts, [(e["flags"], e["measurable"]) for e in examples], flush=True)
    return dict(
        sample=sample,
        old_id=reg["old_id"],
        new_id=reg["new_id"],
        counts=counts,
        grids=details,
        probe_checks=examples,
    )


if __name__ == "__main__":
    output = dict(
        bits={
            "1": "retained",
            "2": "in source fit hull",
            "4": "source L5 nonzero",
            "8": "target L5 nonzero",
        },
        samples=[build(s) for s in PAIRS],
    )
    (RESULTS / "support.json").write_text(json.dumps(output, indent=2) + "\n")
