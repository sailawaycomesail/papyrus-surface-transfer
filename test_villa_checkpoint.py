# SPDX-License-Identifier: MIT
"""Local checks. The optional complete replay requires the pinned model and Villa."""

import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import villa_checkpoint as api


class TestModelExport(unittest.TestCase):
    def test_never_replace(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(api, "convert") as f:
            d = Path(tmp)
            dest = d / "existing"
            dest.write_bytes(b"mine")
            with self.assertRaises(ValueError):
                api.run(d / "original", dest)
            self.assertEqual(dest.read_bytes(), b"mine")
            dangling = d / "draft"
            dangling.symlink_to(d / "absent")
            with self.assertRaises(ValueError):
                api.run(d / "original", dangling)
            self.assertFalse(dangling.exists())
            f.assert_not_called()

    def test_exclusive_if_output_appears(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            dest = d / "output"

            def appear(source):
                dest.write_bytes(b"appeared")
                return b"would overwrite"

            with (
                patch.object(api, "convert", side_effect=appear),
                self.assertRaises(FileExistsError),
            ):
                api.run(d / "source", dest)
            self.assertEqual(dest.read_bytes(), b"appeared")

    def test_does_not_guess_keys(self):
        with self.assertRaises(ValueError):
            api.expand({}, {})

    def test_bad_input_produces_no_output(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(api, "convert", side_effect=ValueError("wrong source")),
        ):
            out = Path(tmp) / "out"
            with self.assertRaises(ValueError):
                api.run(Path(tmp) / "raw", out)
            self.assertFalse(out.exists())

    @unittest.skipUnless(
        os.getenv("VILLA_EXPORT_CHECK"), "Requires Villa flat CPU environment"
    )
    def test_export(self):
        import ink_reference
        import torch
        from vesuvius.ink_detection.config import InkConfig
        from vesuvius.ink_detection.models.model import make_model

        source = Path(os.environ["INK_REFERENCE_CHECKPOINT"])
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(tmp)
            out = root / "safe.pth"
            wrong = root / "wrong"
            wrong.write_bytes(b"never deserialize")
            with self.assertRaises(ValueError):
                api.run(wrong, out)
            self.assertFalse(out.exists())
            api.run(source, out)
            self.assertEqual(out.stat().st_mode & 0o077, 0)
            data = torch.load(out, weights_only=True, map_location="cpu")
            weights = ink_reference._load(source)
            model = make_model(InkConfig.from_mapping(data["config"]))
            model.load_state_dict(data["model"], strict=True)
            state = model.state_dict(keep_vars=True)
            aliases = api.expand(state, weights)
            dup = [k for k, v in aliases.items() if k != v]
            self.assertEqual(len(dup), 244)
            bad = state.copy()
            bad[dup[0]] = state[dup[0]].clone()
            with self.assertRaises(ValueError):
                api.expand(bad, weights)
            bad = state.copy()
            bad[dup[0]] = state[dup[1]]
            with self.assertRaises(ValueError):
                api.expand(bad, weights)


if __name__ == "__main__":
    unittest.main()
