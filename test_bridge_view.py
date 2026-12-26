"""Synthetic tests for the local PHerc0841 viewer and lossless packet format."""

import json
import tempfile
import unittest
import zlib
from base64 import b64decode
from pathlib import Path

import numpy as np

import bridge_view as view


def example():
    image = (
        np.arange(21 * 128 * 128, dtype=np.uint32).reshape(21, 128, 128).astype("u1")
    )
    xyz = np.full((128, 128, 3), 2048.000001, "<f8")
    xyz[:, :, 0] += np.arange(128)
    n = np.zeros_like(xyz, dtype="<f4")
    n[:, :, 2] = -1
    return {
        "reference": image,
        "unflipped": 255 - image,
        "flipped": image,
        "centered": image + np.uint8(1),
        "target": image - np.uint8(1),
        "xyz": xyz,
        "normal": n,
    }


class TestDepthView(unittest.TestCase):
    def test_offsets(self):
        planes = view.planes()
        self.assertEqual(len(planes), 21)
        for j, record in enumerate(planes):
            k = record["native"]
            self.assertEqual(k, 1 + 4 * j)
            begin, end = record["fine_inclusive"]
            self.assertEqual(end - begin, 3)
            self.assertAlmostEqual((k - 40.5) * 2.403, record["study_um"])
            self.assertAlmostEqual(
                ((begin + end) * 0.5 - 54) * 2.403, record["study_um"]
            )
            self.assertAlmostEqual(record["study_um"] - record["centered_um"], 1.2015)
        self.assertEqual(planes[10]["centered_um"], 0)
        self.assertNotEqual(planes[10]["study_um"], 0)

    def test_data_checks(self):
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / "example.npz"
            sample = example()
            np.savez(path, **sample)
            with self.assertRaisesRegex(ValueError, "hash"):
                view.load(path, "0" * 64)
            for key, value in [
                ("normal", np.zeros_like(sample["normal"])),
                ("xyz", np.full_like(sample["xyz"], np.nan)),
                ("xyz", np.ones_like(sample["xyz"])),
                ("xyz", sample["xyz"].astype("<f4")),
                ("target", sample["target"][:-1]),
                ("target", sample["target"].astype(np.int16)),
                ("extra", np.zeros(5)),
            ]:
                with self.subTest(key=key):
                    np.savez(path, **{**sample, key: value})
                    with self.assertRaises(ValueError):
                        view.load(path, view.digest(path.read_bytes()))

    def test_statistics(self):
        sample = example()
        report = view.summarize(sample)
        self.assertIsNone(view.pearson(np.ones(12), np.arange(12)))
        self.assertEqual(report["unflipped"]["r_reference"], -1)
        self.assertEqual(report["flipped"]["max_target"], 255)
        self.assertEqual(report["target"]["changed_target"], 0)
        for name in view.STACKS:
            a, ref, target = (
                sample[k].astype(float).ravel() for k in (name, "reference", "target")
            )
            self.assertAlmostEqual(
                report[name]["r_reference"], np.corrcoef(a, ref)[0, 1], 9
            )
            self.assertAlmostEqual(
                report[name]["mae_target"], np.abs(a - target).mean(), 9
            )

    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as t:
            folder = Path(t)
            pins = {}
            sample = example()
            for site in view.SITES:
                for mode in view.MODES:
                    key = f"{site}-{mode}"
                    file = folder / f"{key}.npz"
                    np.savez_compressed(file, **sample)
                    pins[key] = view.digest(file.read_bytes())
            files = view.build(folder, pins)
            receipt = json.loads(files["view.json"])
            self.assertEqual(receipt["html_sha256"], view.digest(files["view.html"]))
            html = files["view.html"].decode()
            body = html.split('id="payload" type="application/octet-stream">')[1].split(
                "</script>"
            )[0]
            for record in receipt["fields"].values():
                start, stop = record["base64_slice"]
                packet = zlib.decompress(b64decode(body[start:stop], validate=True))
                offset = 0
                for name in receipt["order"]:
                    original = sample[name]
                    x = np.frombuffer(
                        packet, original.dtype, count=original.size, offset=offset
                    ).reshape(original.shape)
                    offset += x.nbytes
                    if record["base"] is not None:
                        encoded_bytes = np.frombuffer(x.tobytes(), np.uint8)
                        base_bytes = np.frombuffer(original.tobytes(), np.uint8)
                        x = encoded_bytes + base_bytes
                    elif name in ("target", "centered"):
                        x = x + sample["flipped"]
                    self.assertEqual(x.tobytes(), original.tobytes())
                self.assertEqual(offset, len(packet))
            new = folder / "out"
            view.write_or_verify(files, new)
            with self.assertRaises(FileExistsError):
                view.write_or_verify(files, new)
            self.assertEqual(files["view.html"], (new / "view.html").read_bytes())
            sample["reference"] = 255 - sample["reference"]
            f = folder / "A-linear.npz"
            np.savez_compressed(f, **sample)
            pins["A-linear"] = view.digest(f.read_bytes())
            with self.assertRaisesRegex(ValueError, "Different reference"):
                view.build(folder, pins)


if __name__ == "__main__":
    unittest.main()
