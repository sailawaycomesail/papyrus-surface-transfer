"""Offline contracts for the pinned historical crop guard and controlled omissions."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import historical_crop as c


class Cache(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.key = "example/0/c/0/0"
        self.file = self.path / self.key
        self.payload = b"\x00\xff"
        self.digest = c.sha(self.payload)

    def read(self, opener=None):
        return c._object(self.path, self.key, self.digest, len(self.payload), opener)

    def write(self, data):
        self.file.parent.mkdir(parents=True)
        self.file.write_bytes(data)

    def test_pins(self):
        fields = c.choose(None)
        self.assertEqual(len(fields), 78)
        self.assertEqual(len({tuple(f["origin"]) for f in fields}), 78)
        self.assertEqual(c.choose(c.EXAMPLE)[0]["origin"], [5632, 2304])
        for choice, count, total in ((None, 110, 139591922), (c.EXAMPLE, 33, 2081010)):
            files = list(c.inputs(c.choose(choice)))
            self.assertEqual(len(files), count)
            self.assertEqual(len({k for k, _, _ in files}), count)
            self.assertEqual(sum(n for _, _, n in files), total)
            self.assertTrue(all(len(h) == 64 for _, h, _ in files))

    def test_reject_unlisted(self):
        for position in ((-1, 0), (5632.0, 2304), (0, 0), (5632,), "5632,2304"):
            with self.subTest(position=position), self.assertRaises(c.Refused):
                c.choose(position)

    def test_bad_fixture(self):
        (self.path / "crop-inputs.json").write_text("{}")
        with patch.object(c, "DATA", self.path), self.assertRaises(c.Refused):
            c.manifest()

    def test_missing_stops_before_reader(self):
        with (
            patch.object(c, "local_assets", side_effect=AssertionError),
            self.assertRaises(c.Refused),
        ):
            c.verified_read(self.path)
        self.assertFalse(list(self.path.iterdir()))

    def test_digest_mismatch(self):
        self.write(b"\x00\x00")
        with self.assertRaises(c.Refused):
            self.read()
        self.assertEqual(self.file.read_bytes(), b"\x00\x00")

    def test_size_mismatch(self):
        self.write(self.payload + b"\x00")
        with self.assertRaises(c.Refused):
            self.read()

    def test_symlink(self):
        target = self.path / "other"
        target.mkdir()
        try:
            (self.path / "example").symlink_to(target, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("Symbolic links unavailable")
        with self.assertRaises(c.Refused):
            self.read()
        self.assertFalse(list(target.iterdir()))

    def test_invalid_keys(self):
        for key in ("", "/a", "a/b/../c", "d:/a", "x//y", "a\\b", "a/./b"):
            with self.subTest(key=key), self.assertRaises(c.Refused):
                c._local(self.path, key)

    def test_offline_cache_hit(self):
        self.write(self.payload)
        self.assertEqual(self.read(SimpleNamespace()), self.payload)

    def test_refuse_invalid_download(self):
        from io import BytesIO

        data = BytesIO(b"000")
        data.status = 200
        data.geturl = lambda: c.BASE + self.key
        opener = SimpleNamespace(open=lambda *a, **kw: data)
        with self.assertRaises(c.Refused):
            self.read(opener)
        self.assertFalse(self.file.exists())

    def test_fetch_then_reuse(self):
        from io import BytesIO

        data = BytesIO(self.payload)
        data.status = 200
        data.geturl = lambda: c.BASE + self.key
        opener = SimpleNamespace(open=lambda *a, **kw: data)
        self.assertEqual(self.read(opener), self.payload)
        self.assertEqual(self.read(), self.payload)

    def test_no_overwrite(self):
        output = self.path / "existing.npz"
        output.write_bytes(b"retain")
        with self.assertRaisesRegex(c.Refused, "new .npz"):
            c.replay(self.path, simulate=True, output=output)
        self.assertEqual(output.read_bytes(), b"retain")

    def test_controls_need_native(self):
        for mode in ("check", "direct"):
            with self.assertRaisesRegex(c.Refused, "paired reader"):
                c.replay(self.path, simulate=True, mode=mode)

    def test_restore_omitted_copy(self):
        trial = self.path / "trial"
        item = trial / (c.annotation("label") + "/0/c/0/0")
        item.parent.mkdir(parents=True)
        item.write_bytes(self.payload)
        with (
            self.assertRaisesRegex(RuntimeError, "intentional"),
            c._simulate(trial, c.choose(c.EXAMPLE), ("label",)),
        ):
            self.assertFalse(item.exists())
            raise RuntimeError("intentional")
        self.assertEqual(item.read_bytes(), self.payload)

    def test_counts(self):
        arrays = {
            "image": np.array([0, 1, 2]),
            "label": np.array([255, 0, 255]),
            "supervision": np.array([255, 255, 0]),
            "validation": np.array([0, 255, 255]),
        }
        res = c._count(arrays)
        self.assertEqual(res["marked"], 2)
        self.assertEqual(res["marked_supervised"], 1)
        self.assertEqual(res["apparent_supervised_background"], 1)
        self.assertEqual(res["marked_validation"], 1)
        self.assertEqual(res["nonzero_image_values"], 2)

    def test_returned_zero_is_not_a_valid_label_by_itself(self):
        label = np.zeros((1, 128, 128), dtype="u1")
        image = np.ones((1, 109, 128, 128), dtype="u1")
        targets = {
            "image": SimpleNamespace(data=image, valid=image > 0),
            "label": SimpleNamespace(
                data=label,
                valid=label == 0,
                masks={"supervision": label, "validation": label},
            ),
        }
        reader = SimpleNamespace(read=lambda *a: SimpleNamespace(targets=targets))
        field = {
            "origin": c.EXAMPLE,
            "image": c.sha(image.tobytes()),
            "label": c.sha(bytes([255]) * 128**2),
        }
        with self.assertRaisesRegex(c.Refused, "label"):
            c._sample(reader, field)

    def test_missing_class_still_looks_supervised(self):
        result = json.loads((c.DATA / "crop-results.json").read_text())
        full = result["paired"]
        omitted = result["controls"]["without_label"]
        self.assertEqual(
            omitted["valid_label_positions"], full["valid_label_positions"]
        )
        self.assertEqual(omitted["counts"]["validation"], full["counts"]["validation"])
        self.assertEqual(omitted["counts"]["supervised"], full["counts"]["supervised"])
        self.assertEqual(omitted["counts"]["marked"], 0)
        self.assertEqual(omitted["different_from_direct"]["label"], 212212)
        self.assertEqual(omitted["different_from_direct"]["image"], 0)

    def test_other_omissions(self):
        result = json.loads((c.DATA / "crop-results.json").read_text())
        self.assertEqual(result["positions"], 1277952)
        self.assertEqual(result["direct"], result["paired"]["counts"])
        self.assertFalse(any(result["paired"]["different_from_direct"].values()))
        for role, n in (
            ("image", 139295998),
            ("supervision", 1101570),
            ("validation", 786840),
        ):
            trial = result["controls"]["without_" + role]
            diff = trial["different_from_direct"]
            self.assertEqual(diff[role], n)
            self.assertEqual(sum(diff.values()), n)
            self.assertEqual(trial["valid_image_values"], 139296768)


if __name__ == "__main__":
    unittest.main()
