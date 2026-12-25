"""Synthetic checks for the source-address replay. No datasets or network."""

import json
from contextlib import ExitStack
from hashlib import sha256
from itertools import product
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import ray_anchor as anchor

KEY = "example"
SHAPE = (28, 32)


def source(**overrides):
    rows, cols = [20 * n for n in SHAPE]
    metadata = {
        "0/.zarray": {
            "shape": [109, rows, cols],
            "chunks": [109, 128, 128],
            "dtype": "|u1",
            "compressor": None,
            "filters": None,
            "dimension_separator": "/",
            "zarr_format": 2,
            "order": "C",
            **overrides,
        },
        ".zattrs": {"canvas_size": [cols, rows], "num_slices": 109, "slice_step": 1},
    }
    files = {k: json.dumps(v).encode() for k, v in metadata.items()}
    pins = {k: sha256(v).hexdigest() for k, v in files.items()}
    return {"fine_layers": "", "pins": pins}, files


def rectangle(n=1):
    return {
        "layers": [str(k) for k in range(n)],
        "origin_rc": [32, 32],
        "chunks_zyx": [[0, 0, 0], [9, 9, 9]],
        "vertices_rc": [[0, 0], [26, 28]],
    }


class Ramp:
    def chunk(self, key):
        z = np.arange(64, dtype=np.uint8) + 64 * key[0]
        return np.broadcast_to(z[:, None, None], (64,) * 3)


class AnchorTests(TestCase):
    def setUp(self):
        self.enterContext(
            patch("requests.Session.request", side_effect=AssertionError("No network"))
        )

    def test_original_addresses_use_only_the_expected_layer_keys(self):
        for k, n in [(KEY, 1), (anchor.CONTROL, 4)]:
            row = rectangle(n)
            row["origin_rc"] = [160, 32]
            with patch.object(anchor, "fine_keys", return_value=row["layers"].copy()):
                self.assertEqual(anchor._address(k, row), ([160 * n, 32 * n], 64 * n))
                row["layers"][0] = "other"
                with self.assertRaisesRegex(ValueError, "keys"):
                    anchor._address(k, row)
            row["origin_rc"] = [32, 0]
            with self.assertRaisesRegex(ValueError, "origin"):
                anchor._address(k, row)

    def test_signed_tangents_use_halo_at_a_control_interval(self):
        r, c = np.indices((5, 6), dtype=float)
        grid = np.stack([20 * r, 20 * c, 42.25 + 10 * np.maximum(0, r - 1)], -1)
        p, n = anchor._geometry(grid, [19, 25], 4, [[0, 0], [4, 5]])
        np.testing.assert_allclose(p[0, 0], [19.5, 25.5, 42.25])
        # Neighbors at row 18.5 and 20.5 differ by 0.25 in Z.
        np.testing.assert_allclose(
            n[0, 0], np.array([-0.125, 0, 1]) / np.hypot(1, 0.125), atol=1e-12
        )
        self.assertAlmostEqual(n[-1, -1, 0], -0.5 / np.hypot(1, 0.5))
        with self.assertRaisesRegex(ValueError, "rectangle"):
            anchor._geometry(grid, [19, 25], 4, [[1, 0], [4, 5]])
        grid[0, 1] = -1
        with self.assertRaisesRegex(ValueError, "Hole"):
            anchor._geometry(grid, [19, 25], 4, [[0, 0], [4, 5]])

    def test_crop_tile_seams_and_z_order(self):
        src, files = source()
        z, r, c = np.ogrid[:109, :128, :128]
        marker = (3 * z + 7 * r + 17 * c).astype("u1")
        for k in range(4):
            files[str(k)] = (marker + 23 * k).tobytes()
        with patch.object(anchor.ct, "fetch", side_effect=files.__getitem__):
            crop, hashes = anchor._layers(src, SHAPE, [32, 32], 64, ["0"])
            np.testing.assert_array_equal(crop, marker[44:65, 32:96, 32:96])
            self.assertEqual(hashes["0"], sha256(files["0"]).hexdigest())
            full, hashes = anchor._layers(
                src, SHAPE, [128, 128], 256, rectangle(4)["layers"]
            )
        self.assertEqual(full.shape, (21, 256, 256))
        self.assertEqual(len(hashes), 4)
        for i, j in product((0, 1), repeat=2):
            tile = full[:, 128 * i : 128 * (i + 1), 128 * j : 128 * (j + 1)]
            np.testing.assert_array_equal(tile, marker[44:65] + 23 * (2 * i + j))

    def test_bad_header_and_tile_length_fail_early(self):
        for change, message in [
            ({"order": "F"}, "layout"),
            ({"filters": ["x"]}, "layout"),
            ({}, "Truncated"),
        ]:
            src, files = source(**change)
            files["0"] = b"tiny"
            with (
                patch.object(anchor.ct, "fetch", side_effect=files.__getitem__),
                self.assertRaisesRegex(ValueError, message),
            ):
                anchor._layers(src, SHAPE, [32, 32], 64, ["0"])
        files[".zattrs"] += b" "
        with (
            patch.object(anchor.ct, "fetch", side_effect=files.__getitem__),
            self.assertRaisesRegex(ValueError, "metadata"),
        ):
            anchor._layers(src, SHAPE, [32, 32], 64, ["0"])

    def test_all_eight_chunk_neighbors_and_closed_box(self):
        p = np.array([[[63.25, 127.25, 191.25]]])
        n = np.array([[[0.0, 0.0, 1.0]]])
        keys = anchor._stencils(p, n, [[2, 1, 0], [3, 2, 1]])
        self.assertEqual(keys, list(product((2, 3), (1, 2), (0, 1))))
        with self.assertRaisesRegex(ValueError, "planned March chunk"):
            anchor._stencils(p, n, [[2, 1, 0], [2, 2, 1]])
        with self.assertRaisesRegex(ValueError, "outside March CT"):
            anchor._stencils(p * 0, n, [[0, 0, 0], [2, 2, 1]])

    def _setup_run(self, stack, key, row):
        src, files = source()
        ramp = (np.arange(109, dtype=np.uint8) + 74)[:, None, None]
        raw = np.broadcast_to(ramp, anchor.TILE).tobytes()
        files.update({k: raw for k in row["layers"]})
        r, c = np.indices(SHAPE, dtype=float)
        grid = np.stack([20 * r, 20 * c, 128.25 + r * 0], -1)
        for name, value in {
            "read": {"fine": {key: row}},
            "pinned": {key: src},
            "fine_grid": (grid, "", {}),
            "fine_keys": row["layers"],
        }.items():
            stack.enter_context(patch.object(anchor, name, return_value=value))
        ct = stack.enter_context(
            patch.object(anchor, "open_march", return_value=Ramp())
        )
        cache = stack.enter_context(
            patch.object(anchor, "cached", side_effect=files.__getitem__)
        )
        return ct, cache

    def test_replay_two_scales_from_fake_cache(self):
        for key, count in [(KEY, 1), (anchor.CONTROL, 4)]:
            row = rectangle(count)
            with ExitStack() as stack:
                ct, cache = self._setup_run(stack, key, row)
                original, direct, receipt = anchor.run(key, row)
                ct.assert_called_once()
                self.assertEqual(cache.call_count, count + 2)
            self.assertEqual(original.shape, (21, 64 * count, 64 * count))
            np.testing.assert_array_equal(original, direct)
            self.assertEqual(
                receipt["metrics"], {"mae": 0.0, "r": 1.0, "r_depth_reversed": -1.0}
            )
            self.assertEqual(
                receipt["arrays"]["direct"], sha256(direct.tobytes()).hexdigest()
            )
            self.assertEqual(len(receipt["chunks"]), 8 if count == 1 else 50)
            self.assertEqual(len(receipt["layers"]), count)
            json.dumps(receipt, allow_nan=False)

    def test_plan_and_chunk_veto_before_raster_io(self):
        row = rectangle()
        row["chunks_zyx"] = [[0, 0, 0], [1, 0, 0]]
        with ExitStack() as stack:
            ct, cache = self._setup_run(stack, KEY, row)
            with self.assertRaisesRegex(ValueError, "plan"):
                anchor.run(KEY, {**row, "origin_rc": [160, 32]})
            with self.assertRaisesRegex(ValueError, "planned March chunk"):
                anchor.run(KEY, row)
            for workers in (0, 5, True):
                with self.assertRaisesRegex(ValueError, "workers"):
                    anchor.run(KEY, row, workers=workers)
            ct.assert_not_called()
            cache.assert_not_called()
