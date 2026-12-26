"""Synthetic, cache-independent checks for the PHerc0841 source audit."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import tifffile

import bridge_audit as audit


class SourceAudit(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_pool_order_and_rounding(self):
        a = np.zeros((109, 128, 128), "u1")
        a[:13] = a[97:] = 255
        a[13, 0, :4] = [2, 6, 1, 3]
        a[93:97, 34, 11] = 255
        ref = np.zeros((21, 128, 128), "u1")
        ref[0, 0, :4] = [0, 2, 0, 1]
        ref[20, 34, 11] = 255
        report = audit.reference(a.tobytes(), ref)
        self.assertEqual((report["ties_up"], report["ties_down"]), (1, 1))
        with self.assertRaisesRegex(ValueError, "pooling"):
            audit.reference(a.tobytes(), ref[::-1])

    def test_unaligned_global_chunks(self):
        data = np.random.default_rng(2).integers(0, 256, (128, 128, 128), dtype="u1")
        pins = {",".join(map(str, k)): "pin" for k in np.ndindex(2, 2, 2)}

        def block(volume, key, pin):
            self.assertEqual(pin, "pin")
            return volume[tuple(slice(64 * i, 64 * i + 64) for i in key)]

        start = (63, 58, 57)
        crop = data[63:71, 58:88, 57:93].copy()
        with patch.object(audit.old, "block", side_effect=block):
            audit.compare_source(crop, start, pins, data)
            crop[-1, -1, -1] ^= 1
            with self.assertRaisesRegex(ValueError, "donor voxels"):
                audit.compare_source(crop, start, pins, data)

    def test_local_edge_fill(self):
        base = self.root / "0"
        base.mkdir()
        shape = [2, 3, 65]

        def save(path, obj):
            path.write_text(json.dumps(obj))

        save(self.root / ".zgroup", {"zarr_format": 2})
        scale = {"type": "scale", "scale": [9.366] * 3}
        axes = [{"name": k, "type": "space", "unit": "micrometer"} for k in "zyx"]
        multi = {
            "version": "0.4",
            "axes": axes,
            "datasets": [{"path": "0", "coordinateTransformations": [scale]}],
        }
        save(self.root / ".zattrs", {"multiscales": [multi]})
        save(base / ".zattrs", {"_ARRAY_DIMENSIONS": list("zyx")})
        save(
            base / ".zarray",
            {
                "zarr_format": 2,
                "shape": shape,
                "chunks": [64] * 3,
                "order": "C",
                "compressor": None,
                "filters": None,
                "fill_value": 0,
                "dtype": "|u1",
                "dimension_separator": ".",
            },
        )
        tile = np.zeros((64,) * 3, "u1")
        tile.tofile(base / "0.0.0")
        tile[1, 2, 0] = 10
        tile.tofile(base / "0.0.1")
        a, count = audit.local_bytes(self.root, shape)
        self.assertEqual((count, int(a[1, 2, 64]), int(a.sum())), (2, 10, 10))
        tile[1, 2, 1] = 1
        tile.tofile(base / "0.0.1")
        with self.assertRaisesRegex(ValueError, "padding"):
            audit.local_bytes(self.root, shape)
        (base / "0.0.1").unlink()
        with self.assertRaisesRegex(ValueError, "members"):
            audit.local_bytes(self.root, shape)

    def test_local_controls_and_phase(self):
        r, c = np.indices((42, 50))
        parent = np.stack([c + 100, r + 200, r + c + 300], -1).astype("f4")
        off = np.zeros(r.shape, bool)
        shift = [88, 188, 291]
        g = (parent[3:36, 3:36] - shift).astype("<f4")
        meta = {
            "field_rc": [31, 32],
            "local_rc": [16, 17],
            "grid_start_rc": [3, 3],
            "donor_origin_xyz": shift,
            "donor_shape_zyx": [95, 63, 63],
            "grid_sha256": audit.digest(g),
        }
        header = {
            "bbox": [g.min((0, 1)).tolist(), g.max((0, 1)).tolist()],
            "type": "seg",
            "format": "tifxyz",
            "scale": [0.2, 0.2],
        }
        (self.root / "meta.json").write_text(json.dumps(header))
        for k, a in enumerate("xyz"):
            tifffile.imwrite(self.root / (a + ".tif"), g[..., k], metadata=None)

        def check(**changes):
            return audit.check_grid(self.root, meta | changes, parent, off)

        self.assertLess(check()["max_center_error_voxels"], 1e-9)
        with self.assertRaisesRegex(ValueError, "translation"):
            check(donor_origin_xyz=[88, 188, 292])
        with self.assertRaisesRegex(ValueError, "halo"):
            check(local_rc=[16, 18])
        off[3, 3] = True
        with self.assertRaisesRegex(ValueError, "outside-fine"):
            check()


if __name__ == "__main__":
    unittest.main()
