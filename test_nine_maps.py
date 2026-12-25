"""Test UV placement without CT, model weights, annotation inputs or a network."""

import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from zipfile import ZipFile

import numpy as np
import tifffile
from PIL import Image

import nine_maps as m


def synthetic():
    origins = [(0, 0), (0, 128), (128, 128)]
    shape = (3, len(m.ORDER), m.SIDE, m.SIDE)
    gate = np.ones(shape, bool)
    counts = np.full((3, 128, 128), 2, "u1")
    x = np.full(shape, 177, "u1")
    x[0, :, -1, -1] = 0
    x[1, :, -1, 0] = 1
    x[2, :, 0, 0] = 2
    gate[1, m.ORDER.index("axial"), -1, 0] = False
    return origins, gate, counts, {"isolated": x, "overlap": x + 1}


class MosaicTests(TestCase):
    def test_half_open_non_square_seam_gap_and_zero(self):
        images, info = m.mosaic([[127, 129], [127, 130]], *synthetic())
        self.assertEqual(info["first_control_rc"], [25.5, 25.5])
        self.assertEqual(info["count_histogram_0_to_4"], [1, 0, 5, 0, 0])
        np.testing.assert_array_equal(images["contexts"], [[2, 2, 2], [0, 2, 2]])
        np.testing.assert_array_equal(
            images["isolated-guard"], [[0, 1, 177], [0, 2, 177]]
        )
        np.testing.assert_array_equal(
            images["valid-guard"], [[255, 255, 255], [0, 255, 255]]
        )
        np.testing.assert_array_equal(
            images["valid-axial"], [[255, 0, 255], [0, 255, 255]]
        )
        np.testing.assert_array_equal(
            images["isolated-axial"], [[0, 0, 177], [0, 2, 177]]
        )
        np.testing.assert_array_equal(
            images["overlap-axial"], [[1, 0, 178], [0, 3, 178]]
        )

    def test_one_column_and_embedded_origin(self):
        images, info = m.mosaic([[126, 130], [128, 129]], *synthetic())
        data = m.tiff("isolated-reference", images["isolated-reference"], info)
        with tifffile.TiffFile(BytesIO(data)) as tif:
            self.assertEqual(len(tif.pages), 1)
            self.assertEqual(tif.asarray().shape, (4, 1))
            desc = json.loads(tif.pages[0].description)
            self.assertEqual(desc["origin_rc"], [126, 128])
            self.assertEqual(desc["axes"], "YX")

    def test_invalid_rectangle_missing_count_or_duplicate(self):
        for box in (
            [[0, 0], [1, 2]],
            [[0, 1], [-1, 1]],
            [[0, 1], [0, 5131]],
            [[400, 401], [2, 3]],
        ):
            with self.assertRaises(ValueError):
                m.mosaic(box, *synthetic())
        origins, valid, counts, maps = synthetic()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            m.mosaic([[0, 1], [0, 1]], [origins[0]] * 2, valid, counts, maps)
        counts[0, 0, 0] = 0
        with self.assertRaisesRegex(ValueError, "uncovered"):
            m.mosaic([[0, 1], [0, 1]], origins, valid, counts, maps)

    def test_refuse_changed_evidence(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "study.json"
            path.write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "Changed source"):
                m.load(path.parent)
        with self.assertRaisesRegex(ValueError, "Different maps"):
            m.check(b"wrong archive")

    def test_entire_release_by_inverse_pixel_address(self):
        # Independently gather each output pixel from its absolute 128-cell address.
        study = json.loads((m.ROOT / "study.json").read_bytes())
        table = np.full((50, 41), -1, np.int32)
        masks = []
        for i, item in enumerate(study["fields"]):
            r, c = item["origin"]
            table[r // 128, c // 128] = i
            with np.load(m.ROOT / item["file"], allow_pickle=False) as z:
                masks.append(z["valid"])
        valid = np.stack(masks)
        with np.load(m.ROOT / "scores.npz", allow_pickle=False) as z:
            isolated = z["scores"]
        with np.load(m.ROOT / "overlap.npz", allow_pickle=False) as z:
            overlap, counts = z["scores"], z["count"]
        raw = (m.ROOT / "maps.zip").read_bytes()
        m.check(raw)
        self.assertLess(len(raw), 10 * 1024**2)
        with ZipFile(BytesIO(raw)) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            self.assertEqual(len(archive.namelist()), 42)
            boxes = json.loads((m.ROOT / "regions.json").read_bytes())["bounds_rc"]
            for j, ((a, b), (c, d)) in enumerate(boxes, 1):
                folder = f"area-{j}"
                meta = manifest["areas"][folder]
                self.assertEqual(meta["origin_rc"], [a, c])
                self.assertEqual(meta["shape_rc"], [b - a, d - c])
                r, s = np.ogrid[a:b, c:d]
                tile = table[r // 128, s // 128]
                y, x = r % 128, s % 128
                here = tile >= 0

                def read(name, folder=folder):
                    with Image.open(BytesIO(archive.read(f"{folder}/{name}.tif"))) as f:
                        self.assertEqual(f.mode, "L")
                        return np.array(f)

                np.testing.assert_array_equal(
                    read("contexts"), np.where(here, counts[tile, y, x], 0)
                )
                for method in ("reference", "guard", "unchanged", "axial"):
                    i = study["order"].index(method)
                    gate = here & valid[tile, i, y, x]
                    self.assertEqual(meta["valid_pixels"][method], int(gate.sum()))
                    np.testing.assert_array_equal(read("valid-" + method), gate * 255)
                    for prefix, pred in (("isolated", isolated), ("overlap", overlap)):
                        p = pred[tile, i, y, x]
                        expected = np.floor(p * np.float32(255)).astype("u1")
                        np.testing.assert_array_equal(
                            read(prefix + "-" + method), expected * gate
                        )
