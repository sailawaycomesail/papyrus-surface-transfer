"""Check crop selection and quantitative display with synthetic data only."""

import json
import unittest
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

import p2_figure as atlas


def fixture(i):
    d = {k: np.zeros(shape, dtype) for k, (shape, dtype) in atlas.SPECS.items()}
    d["origin"][:] = [i * 128, i * 256]
    d["support"][:] = True
    d["valid"][:] = True
    d["ct"][0, 11, 27, 96] = 200
    d["ct"][1, 11, 27, 96] = 15
    d["ct"][2, 11, 27, 96] = 85
    d["ct"][:, 10] = 255
    d["baseline"][2, 27, 96] = 1
    d["paired"][2, 27, 96] = 0.5
    d["labels"][27, 96] = True
    d["valid"][2, 5, 7] = False
    d["baseline"][2, 5, 7] = np.nan
    return d


def record(d, i):
    return {
        "region": i + 1,
        "origin": d["origin"].tolist(),
        "n": 128**2,
        "shared": 128**2 - 1,
        "mask": sha256(d["support"].tobytes()).hexdigest(),
    }


def inputs():
    rows = [record(fixture(i), i) for i in range(4)]
    plan = {
        "order": ["fine", "mid", "coarse", "point"],
        "examples": [r["origin"] for r in rows],
        "fields": rows,
    }
    regions = [
        {"n": 16383, "positives": 1, "base": {"ap": 0.625}, "paired": {"ap": 0.506}}
        for _ in rows
    ]
    primary = {"regions": regions, "pooled": {**regions[0], "n": 65532, "positives": 4}}
    return plan, primary


class AtlasTest(unittest.TestCase):
    def test_coverage_and_tie_break(self):
        plan, _ = inputs()
        rows = plan["fields"]
        rows += [
            {**rows[3], "origin": [384, 896]},
            {**rows[3], "origin": [0, 128], "shared": 5},
        ]
        rows.reverse()
        self.assertEqual(atlas.ordered(plan)[3]["origin"], [384, 768])
        rows[0]["shared"] = 16384
        with self.assertRaisesRegex(ValueError, "selection"):
            atlas.ordered(plan)
        rows += [rows[1]]
        with self.assertRaisesRegex(ValueError, "census"):
            atlas.ordered(plan)

    def test_coordinates_maps_masks_and_depth(self):
        d = fixture(0)
        d["support"][71, 38] = False
        tiles = atlas.cells(d)
        self.assertEqual(
            [tuple(a[27, 96]) for a in tiles],
            [
                (255, 255, 255),
                (0, 0, 0),
                (96, 96, 96),
                tuple(atlas.RAMP[-1]),
                tuple(atlas.RAMP[2]),
                atlas.MARK,
            ],
        )
        for tile in tiles[2:5]:
            self.assertEqual(tuple(tile[5, 7]), atlas.MISSING)
        self.assertEqual(tuple(tiles[5][5, 7]), atlas.BLANK)
        self.assertEqual(tuple(tiles[5][71, 38]), atlas.MISSING)
        self.assertEqual(tuple(tiles[3][71, 38]), atlas.BLANK)
        self.assertEqual(tuple(tiles[0][96, 27]), (0, 0, 0))

    def test_invalid_inputs(self):
        d = fixture(2)
        row = record(d, 2)
        self.assertIs(atlas.check_field(d, row), d)
        for key, value in [
            ("baseline", d["baseline"].astype(float)),
            ("valid", d["valid"][0]),
            ("paired", np.full_like(d["paired"], np.nan)),
            ("support", ~d["support"]),
            ("origin", d["origin"][::-1]),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                atlas.check_field({**d, key: value}, row)
        plan, metrics = inputs()
        metrics["pooled"]["n"] -= 1
        with self.assertRaisesRegex(ValueError, "Counts"):
            atlas.check_metrics(plan, metrics)
        metrics["pooled"]["n"] += 1
        metrics["regions"][1]["base"]["ap"] = float("nan")
        with self.assertRaisesRegex(ValueError, "AP"):
            atlas.check_metrics(plan, metrics)

    def test_mock_plate(self):
        plan, primary = inputs()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "examples").mkdir()
            for i, name in enumerate("ABCD"):
                np.savez_compressed(root / "examples" / f"{name}.npz", **fixture(i))
            (root / "plan.json").write_text(json.dumps(plan))
            (root / "metrics.json").write_text(json.dumps({"primary": primary}))
            raw = atlas.build(root)
            self.assertEqual(atlas.build(root), raw)
            with Image.open(BytesIO(raw)) as image:
                self.assertEqual(image.size, (atlas.WIDTH, atlas.HEIGHT))
                self.assertEqual(image.mode, "RGB")
                for i in range(4):
                    for j, tile in enumerate(atlas.cells(fixture(i))):
                        x = atlas.COLUMNS[j]
                        y = atlas.TOP + i * atlas.STEP
                        np.testing.assert_array_equal(
                            np.asarray(image.crop((x, y, x + 256, y + 256)))[::2, ::2],
                            tile,
                        )


if __name__ == "__main__":
    unittest.main()
