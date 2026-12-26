# SPDX-License-Identifier: MIT
"""Check transfer assembly, overlap geometry and byte grading without CT downloads or labels."""

import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import native_transfer_eval as grade
import numpy as np
import tifffile
import villa_transfer as transfer


def count_windows(places):
    """Paint all full-resolution windows onto masks of the earlier rectangles."""
    before = np.zeros((len(places), 128, 128), np.uint8)
    after = np.zeros_like(before)
    for k, (_, _, height, width) in enumerate(transfer.SPEC):
        original = np.zeros((height * 128, width * 128), bool)
        rows = [(i, r, c) for i, (a, r, c) in enumerate(places) if a == k]
        for _, r, c in rows:
            original[r : r + 128, c : c + 128] = True
        old = np.zeros(original.shape, np.uint8)
        new = np.zeros_like(old)
        for y in range(0, original.shape[0] - 127, 64):
            for x in range(0, original.shape[1] - 127, 64):
                box = np.s_[y : y + 128, x : x + 128]
                new[box] += 1
                if original[box].all():
                    old[box] += 1
        for i, r, c in rows:
            before[i] = old[r : r + 128, c : c + 128]
            after[i] = new[r : r + 128, c : c + 128]
    return before, after


class TestTransfer(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def test_stored_guard_integrity(self):
        path = self.root / "field.npz"
        ct = np.ones((2, 21, 128, 128), dtype="u1")
        ct[0] = 0
        valid = np.ones((2, 128, 128), dtype=bool)

        def save(a, mask):
            np.savez(path, ct=a, valid=mask)
            return {"file": path.name, "sha256": sha256(path.read_bytes()).hexdigest()}

        with patch.object(transfer.nr, "ROOT", self.root):
            record = save(ct, valid)
            np.testing.assert_array_equal(transfer.stored(record, 1), ct[1])
            with self.assertRaises(ValueError):
                transfer.stored(record, 0)
            with self.assertRaisesRegex(ValueError, "archive"):
                transfer.stored({**record, "sha256": "0" * 64}, 1)
            blank = ct.copy()
            blank[1, 2:19, 17, 34] = 0
            incomplete = valid.copy()
            incomplete[1, 17, 34] = False
            for image, mask in [
                (blank, valid),
                (ct, incomplete),
                (ct, valid[:, :1, :1]),
                (ct, valid.astype("u1")),
                (ct[:, :20], valid),
                (ct.astype("u2"), valid),
            ]:
                with (
                    self.subTest(shape=image.shape, mask=mask.shape),
                    self.assertRaises(ValueError),
                ):
                    transfer.stored(save(image, mask), 1)

    def test_context_requires_all_eleven_distinct_gaps(self):
        gaps = sorted(set(transfer.origins()) - transfer.study()[0].keys())
        self.assertEqual(len(gaps), 11)
        ct = np.broadcast_to(
            np.arange(1, 12, dtype=np.uint8)[:, None, None, None], (11, 21, 128, 128)
        ).copy()
        fields = [
            {"origin": list(pt), "sha256": sha256(a.tobytes()).hexdigest()}
            for pt, a in zip(gaps, ct, strict=True)
        ]
        ledger = {"fields": fields, "volume": transfer.nr.DEC, "study": transfer.STUDY}
        desc = self.root / "context.json"
        path = self.root / "context.npz"
        desc.write_text(json.dumps(ledger), encoding="utf-8")
        np.savez_compressed(path, ct=ct)
        self.assertEqual(sorted(transfer.extras(self.root)), gaps)
        fields[1]["origin"] = fields[0]["origin"]
        desc.write_text(json.dumps(ledger), encoding="utf-8")
        with (
            patch.object(transfer, "stored") as stored,
            self.assertRaisesRegex(ValueError, "additional CT"),
        ):
            transfer.assemble(self.root)
        stored.assert_not_called()
        fields[1]["origin"] = list(gaps[1])
        desc.write_text(json.dumps({**ledger, "volume": "wrong"}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "volume"):
            transfer.extras(self.root)
        desc.write_text(json.dumps(ledger), encoding="utf-8")
        ct[8, 2:19, 11, 60] = 0
        np.savez_compressed(path, ct=ct)
        with self.assertRaisesRegex(ValueError, "Changed"):
            transfer.extras(self.root)
        # Even a matching digest must not admit blank detector input.
        fields[8]["sha256"] = transfer.digest(ct[8])
        desc.write_text(json.dumps(ledger), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Changed"):
            transfer.extras(self.root)
        for arrays in (
            {"ct": ct[:10]},
            {"ct": ct, "unexpected": ct[0]},
            {"ct": ct.astype("i1")},
        ):
            np.savez_compressed(path, **arrays)
            with self.assertRaises(ValueError):
                transfer.extras(self.root)

    def test_wrong_mosaic_or_existing_output(self):
        target = self.root / "out"
        (self.root / "inputs.json").write_bytes(b"[]")
        with patch.object(
            transfer, "assemble", return_value=([{"wrong": "geometry"}], [])
        ) as build:
            with self.assertRaisesRegex(ValueError, "Unrecognized"):
                transfer.make(self.root, target)
            self.assertFalse(target.exists())
            target.mkdir()
            with self.assertRaisesRegex(ValueError, "new output"):
                transfer.make(self.root, target)
            build.assert_called_once()


class TestContextGrades(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.origins = list(transfer.study()[0])
        cls.places = grade.placement(cls.origins)

    def test_addresses_and_influence(self):
        self.assertEqual(len(set(transfer.origins())), 89)
        self.assertEqual(len(self.places), 78)
        for (r, c), (k, y, x) in zip(self.origins, self.places, strict=True):
            sy, sx, _, _ = transfer.SPEC[k]
            self.assertEqual((r, c), (128 * sy + y, 128 * sx + x))
        with self.assertRaisesRegex(ValueError, "order"):
            grade.placement(self.origins[::-1])
        old, new = count_windows(self.places)
        changed = grade.classify(self.origins, self.places)
        np.testing.assert_array_equal(changed, new > old)
        self.assertEqual(
            [int(changed[[j == k for j, _, _ in self.places]].sum()) for k in range(3)],
            [86016, 53248, 0],
        )
        # Synthetic labels and omissions vary within each 64-pixel cell.
        keep = np.ones_like(changed)
        keep[:, ::3, ::5] = False
        y = np.zeros_like(changed)
        y[:, ::4, ::7] = True
        out = grade.coverage(self.origins, self.places, keep, y, changed)
        for name, where in (
            ("prior_limited", old < 4),
            ("native_limited", new < 4),
            ("gained_but_limited", (new > old) & (new < 4)),
        ):
            self.assertEqual(
                out[name],
                {
                    "eligible": int((keep & where).sum()),
                    "positive": int((y & keep & where).sum()),
                },
            )
        changed[0, 0, 0] = ~changed[0, 0, 0]
        with self.assertRaisesRegex(ValueError, "counts"):
            grade.coverage(self.origins, self.places, keep, y, changed)

    def test_published_byte_crops_without_labels(self):
        before = grade.previous(self.origins)
        with self.assertRaisesRegex(ValueError, "fields"):
            grade.previous(self.origins[::-1])
        scores, records = grade.read_native(grade.ROOT, self.places)
        expected = json.loads((grade.ROOT / "metrics.json").read_bytes())
        self.assertEqual(records, expected["files"])
        old, new = count_windows(self.places)
        for mode in grade.MODES:
            # Signed differences avoid uint8 wraparound at both endpoints.
            difference = scores[mode].astype(np.int16) - before[mode]
            for key, use in (("all_added", new > old), ("all_same", new == old)):
                ref = expected["changes"][key][mode]
                d = difference[use]
                self.assertEqual(int((abs(d) > 1).sum()), ref["over_one"])
                self.assertEqual(int((d == 0).sum()), ref["equal"])
                self.assertEqual(int((d > 0).sum()), ref["higher"])
                self.assertEqual(int((d < 0).sum()), ref["lower"])
                self.assertEqual(int(abs(d).max()), ref["max_abs"])

    def test_use_validated_tiff_page_even_with_singleton_series(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            boxes = grade.grid_spec("nine")
            for i, area in enumerate(boxes, 1):
                h, w = area["shape_zyx"][1:]
                out = root / f"mirror-area{i}.tif"
                # The validated page is H x W. The series advertises 1 x H x W.
                tifffile.imwrite(
                    out,
                    np.full((1, h, w), i, "u1"),
                    tile=(128, 128),
                    photometric="minisblack",
                    compression="lzw",
                )
                side = out.with_suffix(".tif.roi.json")
                side.write_bytes((grade.ROOT / side.name).read_bytes())
            with patch.object(grade, "MODES", ("mirror",)):
                maps, _ = grade.read_native(root, self.places)
            self.assertEqual(maps["mirror"].shape, (78, 128, 128))
            for (k, _, _), a in zip(self.places, maps["mirror"], strict=True):
                self.assertTrue((a == k + 1).all())

    def test_sidecar_limits_before_decode(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "mirror-area1.tif"
            path.write_bytes(b"bad raster")
            side = path.with_suffix(".tif.roi.json")
            with patch.object(grade, "output_info") as decode:
                for content in (None, b" " * 16385):
                    if content is not None:
                        side.write_bytes(content)
                    with self.assertRaisesRegex(ValueError, "Missing or oversized"):
                        grade.read_native(root, self.places)
                side.write_bytes(b"{}")
                with path.open("wb") as f:
                    f.truncate(4 * 1024**2 + 1)
                with self.assertRaisesRegex(ValueError, "Missing or oversized"):
                    grade.read_native(root, self.places)
                decode.assert_not_called()


if __name__ == "__main__":
    unittest.main()
