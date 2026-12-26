# SPDX-License-Identifier: MIT
"""Regression tests for local input pins, driver isolation and native output records."""

import io
import json
import os
import unittest
from contextlib import redirect_stdout
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import tifffile
import villa_pair as pair
from villa_context import dump


def digest(data):
    return sha256(data).hexdigest()


def frame(area, roi):
    return {
        "input": "local/" + area["name"],
        "input_resolution": "0",
        "parent_shape_yx": area["shape_zyx"][1:],
        "roi_row_start_stop_col_start_stop": list(roi),
        "stride": 64,
        "patch_size": 128,
        "blend_mode": "hann",
        "layer_indices": list(range(2, 19)),
        "direction": "forward",
        "parent_grid_retained": True,
    }


class TestVillaPair(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.inputs = self.root / "inputs"
        self.inputs.mkdir()
        self.area = {
            "name": "area1.zarr",
            "origin_rc": [256, 384],
            "shape_zyx": [21, 128, 256],
        }
        self.roi = (0, 128, 0, 256)
        self.folder = self.inputs / self.area["name"]
        self.tif = self.root / "probe.tif"
        self.pixels = np.arange(128 * 256, dtype="u1").reshape(128, 256)

    def volume(self):
        data = np.zeros(self.area["shape_zyx"], dtype="u1")
        data[10] = self.pixels
        self.area["tiles"] = [
            {
                "chunk": f"0.0.{i}",
                "local_rc": [0, x],
                "input_sha256": digest(data[:, :, x : x + 128].tobytes()),
            }
            for i, x in enumerate((0, 128))
        ]
        dump(self.folder, data, self.area["tiles"])

    def test_published_window_counts(self):
        for study, counts in (("w029", [91, 135]), ("nine", [99, 117, 77])):
            areas = pair.grid_spec(study)
            self.assertEqual(len(areas), len(counts))
            for a, roi, n in zip(areas, pair.ROIS[study], counts, strict=True):
                _, h, w = a["shape_zyx"]
                r0, r1, c0, c1 = roi
                expected = sum(
                    r < r1 and r + 128 > r0 and c < c1 and c + 128 > c0
                    for r in range(0, h - 127, 64)
                    for c in range(0, w - 127, 64)
                )
                self.assertEqual(expected, n)
                self.assertEqual(len(a["tiles"]), (h // 128) * (w // 128))
        with patch.object(pair, "RESULTS", self.root):
            (self.root / "inputs.json").write_bytes(b'{"areas":[]}')
            with self.assertRaisesRegex(ValueError, "changed"):
                pair.grid_spec("w029")

    def test_reject_incomplete_or_reshaped_zarr(self):
        self.volume()
        pair.check_grid(self.folder, self.area)
        for name, replacement in [
            (".zarray", b'{"zarr_format":3}'),
            (".zattrs", b'{"_ARRAY_DIMENSIONS":["x","y","z"]}'),
            ("0.0.0", (self.folder / "0.0.1").read_bytes()),
            ("0.0.1", None),
            ("extra", b""),
        ]:
            with self.subTest(name=name):
                path = self.folder / name
                original = path.read_bytes() if path.exists() else None
                if replacement is None:
                    path.unlink()
                else:
                    path.write_bytes(replacement)
                with self.assertRaises(ValueError):
                    pair.check_grid(self.folder, self.area)
                if original is None:
                    path.unlink()
                else:
                    path.write_bytes(original)

    def test_reject_symlink_with_identical_bytes(self):
        self.volume()
        path = self.folder / "0.0.0"
        outside = self.root / "outside"
        path.rename(outside)
        path.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "Symlink"):
            pair.check_grid(self.folder, self.area)

    def test_all_frame_fields_matter(self):
        meta = frame(self.area, self.roi)
        pair.verify_roi(meta, self.area, self.roi)
        pair.verify_roi({**meta, "input": r"local\area1.zarr"}, self.area, self.roi)
        for key, value in {
            "input": "area2.zarr",
            "input_resolution": "1",
            "parent_shape_yx": [256, 128],
            "roi_row_start_stop_col_start_stop": [0, 128, 1, 257],
            "stride": 128,
            "patch_size": 64,
            "blend_mode": "constant",
            "layer_indices": list(range(3, 20)),
            "direction": "reverse",
            "parent_grid_retained": 1,
        }.items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                pair.verify_roi({**meta, key: value}, self.area, self.roi)

    def test_encoded_and_decoded_bytes(self):
        side = self.tif.with_suffix(".tif.roi.json")
        side.write_text(json.dumps(frame(self.area, self.roi)), encoding="utf-8")
        options = {
            "tile": (128, 128),
            "compression": "lzw",
            "photometric": "minisblack",
        }
        tifffile.imwrite(self.tif, self.pixels, **options)
        info = pair.output_info(self.tif, self.area, self.roi)
        self.assertEqual(
            info,
            {
                "tiff": digest(self.tif.read_bytes()),
                "frame": digest(side.read_bytes()),
                "pixels": digest(self.pixels.tobytes()),
            },
        )
        for data, changes in [
            (self.pixels.T, {}),
            (self.pixels.astype("u2"), {}),
            (np.stack([self.pixels] * 2), {}),
            (self.pixels, {"tile": (64, 64)}),
            (self.pixels, {"compression": None}),
            (self.pixels, {"photometric": "miniswhite"}),
            (self.pixels, {"extratags": [(274, "H", 1, 4, False)]}),
        ]:
            with self.subTest(shape=data.shape, options=changes):
                tifffile.imwrite(self.tif, data, **{**options, **changes})
                with self.assertRaises(ValueError):
                    pair.output_info(self.tif, self.area, self.roi)

    def test_environment_isolates_imports_and_restricts_loader(self):
        src = self.root / "villa"
        with self.assertRaises(ValueError):
            pair.environment(src, self.root, self.root)
        (self.root / "vc_reader").mkdir()
        with patch.dict(
            os.environ, {"TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1", "PYTHONPATH": "other"}
        ):
            env = pair.environment(src, self.root, self.root)
        self.assertNotIn("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", env)
        self.assertEqual(env["TORCH_FORCE_WEIGHTS_ONLY_LOAD"], "1")
        self.assertEqual(env["HF_HUB_OFFLINE"], "1")
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(
            env["PYTHONPATH"].split(os.pathsep),
            list(map(str, [src / "vesuvius/src", self.root, pair.ROOT])),
        )

    def test_source_and_patch_pins_precede_copy(self):
        source = self.root / "source"
        source.mkdir()
        dest = self.root / "copy"
        manifest = self.root / "villa-source.sha256"
        script = self.root / "patch"
        script.write_bytes(b"expected patch")
        names = [pair.DRIVER, *[f"file{i}.py" for i in range(201)]]
        rows = []
        for i, name in enumerate(names):
            path = source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            data = str(i).encode()
            path.write_bytes(data)
            rows.append(f"{digest(data)}  {name}\n")
        manifest.write_bytes("".join(rows).encode())
        with patch.multiple(
            pair,
            RESULTS=self.root,
            SOURCE=digest(manifest.read_bytes()),
            PATCH=script,
            PATCH_SHA=digest(script.read_bytes()),
        ):
            script.write_bytes(b"unexpected patch")
            with self.assertRaisesRegex(ValueError, "changed"):
                pair.snapshot(source, dest)
            self.assertFalse(dest.exists())
            script.write_bytes(b"expected patch")
            pair.snapshot(source, dest)
            (source / pair.DRIVER).write_bytes(b"changed")
            self.assertEqual((dest / pair.DRIVER).read_bytes(), b"0")
            with self.assertRaisesRegex(ValueError, "changed"):
                pair.sources(source)
            manifest.write_text("not a roster", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "villa-source"):
                pair.sources(dest)

    def test_both_modes_keep_order_and_raw_receipts(self):
        self.volume()
        args = SimpleNamespace(
            villa=self.root / "villa",
            inputs=self.inputs,
            out=self.root / "scores",
            checkpoint=self.root / "weights",
            study="nine",
            method="both",
            bindings=None,
            check=False,
        )
        args.checkpoint.write_bytes(b"fixture")
        calls = []

        def snapshot(_path, folder):
            (folder / pair.DRIVER).parent.mkdir(parents=True)
            (folder / pair.DRIVER).write_bytes(b"stock")

        def update(folder, _pins):
            (folder / pair.DRIVER).write_bytes(b"patched")

        def fake_cli(command, work, env, log):
            source = work / "villa" / pair.DRIVER
            if log.name == "conversion.log":
                Path(command[-1]).write_bytes(b"local model")
                return
            flags = command[command.index("--roi") + 1 :]
            self.assertEqual(flags[:4], ["0", "128", "0", "256"])
            self.assertEqual(command[command.index("--device") + 1], "cpu")
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
            calls.append((source.read_bytes(), flags[4:]))
            tif = log.with_suffix(".tif")
            self.assertIn(str(tif), command)
            tifffile.imwrite(tif, self.pixels, compression="lzw", tile=(128, 128))
            tif.with_suffix(".tif.roi.json").write_text(
                json.dumps(frame(self.area, self.roi)), encoding="utf-8"
            )
            mode = (
                "tta_mirror=True"
                if log.stem.startswith("mirror")
                else "In-plane augmentation: weave"
            )
            log.write_text(
                "missing_keys=0 unexpected_keys=0\nSelected 3 patches for inference\n"
                + mode,
                encoding="utf-8",
            )

        with (
            patch.object(pair.shutil, "which", return_value="git"),
            patch.object(pair, "WEIGHTS", digest(b"fixture")),
            patch.object(pair, "ROIS", {"nine": (self.roi,)}),
            patch.object(pair, "grid_spec", return_value=[self.area]),
            patch.object(pair, "snapshot", snapshot),
            patch.object(pair, "apply_patch", update),
            patch.object(pair, "invoke", fake_cli),
            redirect_stdout(io.StringIO()),
        ):
            pair.run(args)
        self.assertEqual(
            calls, [(b"stock", ["--tta-mirror"]), (b"patched", ["--tta-xy", "weave"])]
        )
        for mode, (driver, _) in zip(("mirror", "weave"), calls, strict=True):
            evidence = json.loads((args.out / f"{mode}-area1.json").read_bytes())
            self.assertEqual(evidence["driver"], digest(driver))
            self.assertEqual(evidence["pixels"], digest(self.pixels.tobytes()))
            self.assertEqual(evidence["origin_rc"], [256, 384])
            self.assertEqual((evidence["windows"], evidence["evaluations"]), (3, 12))

    def test_preflight_checks_before_conversion(self):
        args = SimpleNamespace(
            villa=self.root / "villa",
            inputs=self.inputs,
            out=self.root / "output",
            checkpoint=self.root / "weights",
            study="nine",
            method="both",
            bindings=None,
            check=True,
        )
        args.villa.mkdir()
        args.checkpoint.write_bytes(b"wrong")
        with (
            patch.object(pair.shutil, "which", return_value="git"),
            patch.object(pair, "invoke") as call,
            patch.object(pair, "snapshot") as snapshot,
            patch.object(pair, "apply_patch") as apply,
        ):
            for out in [
                self.root,
                args.villa / "inside",
                self.inputs / "inside",
                self.root / "absent/child",
            ]:
                with self.assertRaises(ValueError):
                    pair.run(SimpleNamespace(**{**vars(args), "out": out}))
            with self.assertRaisesRegex(ValueError, "weights"):
                pair.run(args)
            snapshot.assert_not_called()
            self.volume()
            with (
                patch.object(pair, "WEIGHTS", digest(b"wrong")),
                patch.object(pair, "grid_spec", return_value=[self.area]),
                redirect_stdout(io.StringIO()),
            ):
                pair.run(args)
                apply.assert_called_once()
                (self.folder / "0.0.1").write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    pair.run(args)
                snapshot.assert_called_once()
            call.assert_not_called()
            self.assertFalse(args.out.exists())


if __name__ == "__main__":
    unittest.main()
