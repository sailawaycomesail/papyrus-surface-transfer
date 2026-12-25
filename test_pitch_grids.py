"""Verify the geometry-only level-0 download using files from this checkout."""

import json
import os
import unittest
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import tifffile
from scipy.ndimage import map_coordinates

import pitch_grids as pg


class MatchedGrids(unittest.TestCase):
    def test_package(self):
        receipt = pg.read(pg.RECEIPT)
        actual = pg.verify()
        self.assertEqual(actual, {k: v for k, v in receipt.items() if k != "native"})
        self.assertEqual(
            (actual["members"], actual["grids"], actual["sites"]), (27, 6, 18)
        )
        self.assertEqual((actual["valid_vertices"], actual["holes"]), (76419, 46260))
        self.assertEqual(actual["site_positions"], 294912)
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "test.zip"
            pg.pack(out)
            self.assertEqual(out.read_bytes(), pg.ZIP.read_bytes())
            with self.assertRaises(FileExistsError):
                pg.pack(out)

    def test_members_and_study_coordinates(self):
        plan = pg.read(pg.ROOT / "plan.json")["segments"]
        pairs = pg.read(pg.ROOT / "pairs.json")["summary"]["selected"]["higher_keys"]
        with ZipFile(pg.ZIP) as z:
            doc = json.loads(z.read("manifest.json"))
            self.assertEqual(["PHerc0814/" + g["segment"] for g in doc["grids"]], pairs)
            self.assertEqual(z.read("DATA.md"), (pg.HERE / "DATA.md").read_bytes())
            self.assertEqual(doc["target"], "20261223201937")
            self.assertEqual(doc["scale_xy"], [0.05, 0.05])
            self.assertEqual(
                doc["sha256"],
                {
                    k: sha256(z.read(k)).hexdigest()
                    for k in z.namelist()
                    if k != "manifest.json"
                },
            )
            for row in doc["grids"]:
                folder = row["directory"]
                grid = np.stack(
                    [
                        tifffile.imread(BytesIO(z.read(f"{folder}/{axis}.tif")))
                        for axis in "xyz"
                    ],
                    -1,
                )
                meta = json.loads(z.read(folder + "/meta.json"))
                good = (grid >= 0).all(-1)
                self.assertTrue((grid[~good] == -1).all())
                self.assertEqual(meta["uuid"] + ".tifxyz", folder)
                self.assertEqual(meta["scale"], [0.05, 0.05])
                self.assertEqual(
                    meta["bbox"],
                    [grid[good].min(0).tolist(), grid[good].max(0).tolist()],
                )
                self.assertEqual(row["canvas_rc"], [n * 20 for n in grid.shape[:2]])
                spec = plan[row["segment"]]
                self.assertEqual(
                    [p["origin_rc"] for p in spec["sites"]], row["sites_rc"]
                )
                for origin in row["sites_rc"]:
                    axes = [
                        (np.arange(128) + n + 0.5) * spec["recipe"]["aligned_step"]
                        for n in origin
                    ]
                    coords = np.array(np.meshgrid(*axes, indexing="ij"))
                    scipy = np.stack(
                        [
                            map_coordinates(
                                axis,
                                coords,
                                order=1,
                                output=np.float64,
                                prefilter=False,
                            )
                            for axis in np.moveaxis(grid, -1, 0)
                        ],
                        -1,
                    )
                    np.testing.assert_allclose(
                        pg.positions(grid, origin, 0.5), scipy, rtol=0, atol=1e-10
                    )

    def test_reject_bad_members(self):
        with ZipFile(pg.ZIP) as src, TemporaryDirectory() as tmp:
            names = src.namelist()
            meta = next(s for s in names if s.endswith("/meta.json"))
            for action in ("changed", "extra", "missing"):
                out = Path(tmp) / (action + ".zip")
                with ZipFile(out, "x") as z:
                    for name in names:
                        if name == meta and action == "missing":
                            continue
                        z.writestr(
                            name,
                            b"{}"
                            if name == meta and action == "changed"
                            else src.read(name),
                        )
                    if action == "extra":
                        z.writestr("unused.txt", b"unexpected")
                with self.assertRaises(ValueError):
                    pg.verify(out)

    @unittest.skipUnless(
        os.environ.get("PITCH_VILLA_BINARY"), "Set PITCH_VILLA_BINARY for native tests"
    )
    def test_native(self):
        check = pg.verify(reader=os.environ["PITCH_VILLA_BINARY"])["native"]
        self.assertEqual(len(check["sites"]), 18)
        self.assertLess(check["max_xyz_error_voxels"], 0.005)
        for row in check["sites"]:
            self.assertGreater(row["integer_to_center_median_voxels"], 0.6)


if __name__ == "__main__":
    unittest.main()
