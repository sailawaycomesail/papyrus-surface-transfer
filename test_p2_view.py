"""Synthetic checks for the three-scan inspection payload."""

import json
import tempfile
import unittest
from base64 import b64decode
from pathlib import Path

import numpy as np

from p2_view import build, digest, packet


def sample():
    raw = (
        np.arange(3 * 21 * 128 * 128, dtype=np.uint32)
        .astype("u1")
        .reshape(3, 21, 128, 128)
    )
    mask = np.ones((3, 128, 128), dtype=bool)
    mask[2, 3, 8] = False
    valid = np.zeros((128, 128), bool)
    valid[12, 31] = True
    score = raw[:, 2].astype("<f4") / np.float32(255)
    score[~mask] = np.nan
    return {
        "ct": raw,
        "valid": mask,
        "origin": np.array([256, 640], "<i8"),
        "baseline": score,
        "paired": score.copy(),
        "support": valid,
        "labels": valid.copy(),
    }


class TestP2View(unittest.TestCase):
    def test_packet(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            a = sample()
            np.savez(folder / "A.npz", **a)
            pages = build(folder)
            index = json.loads(pages["view.json"])
            self.assertEqual(digest(pages["view.html"]), index["html_sha256"])
            self.assertEqual(index["fine_layers_inclusive"][10], [57, 60])
            self.assertEqual(
                [index["depth_um"][j] for j in (0, 10, 20)], [-88.6, 0, 88.6]
            )
            row = index["fields"]["A"]
            self.assertEqual(row["valid_counts"], [16384, 16384, 16383])
            self.assertEqual(row["supervised"], 1)
            self.assertEqual(row["marked"], 1)
            body = (
                pages["view.html"]
                .split(b'id="payload" type="application/octet-stream">')[1]
                .split(b"</script>")[0]
            )
            decoded = b64decode(body, validate=True)
            for k in ("ct", "valid", "baseline", "paired", "support", "labels"):
                orig = a[k]
                size = orig.size // 8 if orig.dtype == bool else orig.nbytes
                part, decoded = decoded[:size], decoded[size:]
                if orig.dtype == bool:
                    part = np.unpackbits(
                        np.frombuffer(part, "u1"), bitorder="little"
                    ).tobytes()
                self.assertEqual(part, orig.tobytes())
                self.assertEqual(digest(part), row["arrays"][k])
            self.assertFalse(decoded)

    def test_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "A.npz"
            for key, x in [
                ("origin", np.array([0, -1])),
                ("ct", np.zeros((3, 21, 127, 128), "u1")),
                ("valid", np.ones((3, 128, 128), "u1")),
                ("paired", np.full((3, 128, 128), 1.1, "<f4")),
                ("baseline", np.full((3, 128, 128), np.nan, "<f4")),
                ("labels", np.ones((128, 128), bool)),
                ("private", np.array([1])),
            ]:
                with self.subTest(key=key):
                    np.savez(file, **{**sample(), key: x})
                    with self.assertRaises(ValueError):
                        packet(file)

    def test_missing_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "A.npz"
            a = sample()
            del a["labels"]
            np.savez(file, **a)
            with self.assertRaises(ValueError):
                packet(file)
            del a["support"]
            np.savez(file, **a)
            row, _ = packet(file)
            self.assertFalse(row["has_annotations"])
            self.assertEqual(row["supervised"], 0)
            np.savez(file.with_name("B.npz"), **a)
            with self.assertRaisesRegex(ValueError, "Repeated field"):
                build(file.parent)


if __name__ == "__main__":
    unittest.main()
