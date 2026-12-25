"""Build an offline, no-server comparison from the published real scan crops."""

import base64
import json
from pathlib import Path

from mesh import PAIRS, RESULTS


def build():
    data = {}
    for sample in PAIRS:
        folder = RESULTS / "demo" / sample
        doc = json.loads((folder / "metrics.json").read_text())
        panels = {}
        for view, info in doc["views"].items():
            panels[view] = {}
            for method, stats in info["methods"].items():
                pixels = (folder / f"{view}-{method}.png").read_bytes()
                panels[view][method] = {
                    "src": "data:image/png;base64,"
                    + base64.b64encode(pixels).decode("ascii"),
                    "score": stats["ncc"],
                }
        data[sample] = {
            k: doc[k]
            for k in (
                "segment",
                "old_id",
                "new_id",
                "selected",
                "center_rc",
                "surface_span_voxels",
                "pixel_size_um",
            )
        }
        data[sample]["panels"] = panels
        data[sample]["download"] = json.loads(
            (RESULTS / "selected" / (sample + ".json")).read_text()
        )["archive"]
    template = Path(__file__).with_name("review_template.html.in").read_text()
    embedded = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    (RESULTS / "compare.html").write_text(template.replace("/*EMBED*/{}", embedded))


if __name__ == "__main__":
    build()
