# SPDX-License-Identifier: MIT
"""Local geometry and simulated S3 responses only. No scans, AppImage or account needed."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import field_return as field
import fieldmap_build as b
import fine_reader as raw
import numpy as np
import test_fine_reader as fixture

SEGMENT = "20250511003658"
PANEL = [93, 83]
OTHER = [47, 86]


class FieldBuildTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.cache = self.root / "cache"
        self.output = self.root / "field"
        intercept = patch.object(
            raw.requests.Session,
            "get",
            autospec=True,
            side_effect=AssertionError("Unexpected network request"),
        )
        self.get = intercept.start()
        self.addCleanup(intercept.stop)

    def respond(self, session, url, **options):
        self.assertFalse(session.trust_env)
        self.assertTrue(url.startswith(raw.BASE + raw.PREFIX))
        self.assertFalse(options["allow_redirects"])
        return fixture.Response(fixture.synthetic(url.removeprefix(raw.BASE)))

    def test_locked_boxes_and_coverage(self):
        expected = json.loads(b.checked(b.ROOT / "build.json", b.PANEL_PIN))
        keys = set()
        for segment, row in expected["fields"].items():
            plan = b.build(segment, row["center_rc"])
            self.assertEqual(
                b.plan(segment, row["center_rc"]),
                (row["origin_xyz"], row["shape_zyx"], row["scale"]),
            )
            for key in [
                "shape_zyx",
                "published_chunks",
                "box_zyx",
                "padded_bytes",
                "ct_voxels",
            ]:
                self.assertEqual(plan[key], row[key])
            self.assertFalse(plan["outside_panel"])
            self.assertFalse(plan["verified"])
            self.assertFalse(plan["cache_checked"])
            self.assertFalse(plan["built"])
            payload = row["published_chunks"] * raw.CHUNK_BYTES + raw.HEADER_BYTES
            self.assertEqual(plan["missing_bytes_before"], payload)
            self.assertEqual(plan["required_mib"], 2 * row["published_chunks"] + 1)
            keys.update(plan["source_plan"]["objects"])
        self.assertEqual(keys, set(b.published()))
        self.assertEqual(len(keys), 101)
        self.get.assert_not_called()

    def test_old_and_mixed_coverage(self):
        known = b.known_pins()
        self.assertEqual(len(known), 700)
        self.assertLess(b.published().items(), known.items())
        self.assertEqual(known[raw.HEADER], raw.HEADER_PIN)
        old = b.build("20250902170441", [85, 75])
        self.assertEqual(old["published_chunks"], 36)
        self.assertEqual(old["panel_chunks"], 0)
        self.assertEqual(old["origin_xyz"], [7829, 4176, 9835])
        self.assertEqual(old["outside_published"], [])
        mixed = b.build("20250902170435", [77, 75])
        self.assertEqual(mixed["published_chunks"], 24)
        self.assertEqual(len(mixed["outside_published"]), 12)
        # A synthetic replacement cannot override an older release hash.
        key = old["source_plan"]["objects"][1]
        path = self.cache / key
        path.parent.mkdir(parents=True)
        path.write_bytes(bytes(raw.CHUNK_BYTES))
        with self.assertRaisesRegex(OSError, "mismatch"):
            b.build(
                "20250902170441", [85, 75], cache=self.cache, fetch=True, max_mib=73
            )
        self.get.assert_not_called()

    def test_receipt_path_before_download(self):
        self.cache.mkdir()
        (self.cache / "receipts").symlink_to(self.root, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "cache directory"):
            b.build(SEGMENT, PANEL, cache=self.cache, fetch=True, max_mib=25)
        self.get.assert_not_called()

    def test_exact_budget_includes_header(self):
        with self.assertRaisesRegex(ValueError, "No requests sent"):
            b.build(
                SEGMENT,
                PANEL,
                cache=self.cache,
                fetch=True,
                max_mib=24,
                output=self.output,
            )
        self.assertFalse(self.cache.exists())
        self.assertFalse(self.output.exists())
        data = b.build(SEGMENT, PANEL, cache=self.cache)
        self.assertEqual(data["required_mib"], 25)
        self.assertEqual(data["missing_bytes_before"], 25_166_065)
        self.assertIn("--max-mib 25", data["example_command"])
        with self.assertRaisesRegex(ValueError, "Missing"):
            b.build(SEGMENT, PANEL, cache=self.cache, output=self.output)
        self.get.assert_not_called()
        self.assertFalse(self.cache.exists())
        self.assertFalse(self.output.exists())

    def test_require_valid_options_before_requests(self):
        for fetch, limit in [
            (True, None),
            (True, False),
            (True, 0),
            (True, 1.2),
            (True, -1),
            (False, 25),
            ("yes", 25),
        ]:
            with self.subTest(fetch=fetch, limit=limit), self.assertRaises(ValueError):
                b.build(SEGMENT, PANEL, cache=self.cache, fetch=fetch, max_mib=limit)
        with self.assertRaises(ValueError):
            b.build(SEGMENT, PANEL, fetch=True, max_mib=25)
        with self.assertRaises(ValueError):
            b.build(SEGMENT, PANEL, output=self.output)
        with self.assertRaises(ValueError):
            b.build(
                SEGMENT,
                PANEL,
                cache=self.cache,
                fetch=True,
                max_mib=25,
                appimage=self.root / "missing",
                output=self.output,
            )
        for seg, rc in [
            ("../" + SEGMENT, PANEL),
            (SEGMENT, [True, 83]),
            (SEGMENT, [93.0, 83]),
            (SEGMENT, [0, 1]),
            (SEGMENT, [-1, 1]),
            ("20250902170441", [84, 75]),
        ]:
            with self.subTest(seg=seg, rc=rc), self.assertRaises(ValueError):
                b.build(seg, rc, cache=self.cache, fetch=True, max_mib=257)
        self.get.assert_not_called()

    def test_path_rejection_precedes_download(self):
        self.cache.mkdir()
        self.output.mkdir()
        link = self.root / "linked"
        link.symlink_to(self.cache, target_is_directory=True)
        for cache, out in [
            (self.cache, self.output),
            (self.cache, self.cache / "field"),
            (link, self.root / "dest"),
            (self.cache, link / "dest"),
            (b.ROOT, self.root / "dest"),
        ]:
            with self.subTest(cache=cache, out=out), self.assertRaises(ValueError):
                b.build(SEGMENT, PANEL, cache=cache, output=out, fetch=True, max_mib=25)
        (self.cache / "PHerc0343P").symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(OSError):
            b.build(SEGMENT, PANEL, cache=self.cache, fetch=True, max_mib=25)
        self.assertFalse(list(self.output.iterdir()))
        self.get.assert_not_called()

    def test_released_pin_cannot_be_replaced(self):
        self.get.side_effect = self.respond
        with self.assertRaisesRegex(OSError, "Unexpected SHA-256"):
            b.build(SEGMENT, PANEL, cache=self.cache, fetch=True, max_mib=25)
        self.assertEqual(self.get.call_count, 2)
        key = b.build(SEGMENT, PANEL)["source_plan"]["objects"][1]
        self.assertFalse((self.cache / key).exists())
        self.assertEqual((self.cache / raw.HEADER).read_bytes(), fixture.META)
        # A new local checksum cannot override an independent release pin.
        body = fixture.synthetic(key)
        path = self.cache / key
        path.parent.mkdir(parents=True)
        path.write_bytes(body)
        path.with_name(path.name + ".sha256").write_bytes(
            (field.h(body) + "\n").encode()
        )
        with self.assertRaisesRegex(OSError, "Conflicting checksum"):
            b.build(SEGMENT, PANEL, cache=self.cache, fetch=True, max_mib=25)
        self.assertEqual(self.get.call_count, 2)

    def test_tampered_pin_list(self):
        pins = b.published()
        pins[raw.HEADER] = "0" * 64
        with (
            patch.object(field, "read_doc", return_value={"sha256": pins}),
            self.assertRaisesRegex(ValueError, "source pins"),
        ):
            b.published()

    def test_reject_unverified_and_corrupt_cache(self):
        key = b.build(SEGMENT, OTHER)["source_plan"]["objects"][1]
        path = self.cache / key
        path.parent.mkdir(parents=True)
        path.write_bytes(bytes(raw.CHUNK_BYTES))
        with self.assertRaisesRegex(OSError, "Unverified"):
            b.build(SEGMENT, OTHER, cache=self.cache, fetch=True, max_mib=25)
        path.with_name(path.name + ".sha256").write_bytes(b"a" * 64 + b"\n")
        with self.assertRaisesRegex(OSError, "mismatch"):
            b.build(SEGMENT, OTHER, cache=self.cache, fetch=True, max_mib=25)
        self.get.assert_not_called()

    def test_first_use_and_warm_replay(self):
        # Exercise the original geometry with a synthetic full nonzero CT volume.
        plan = b.build(SEGMENT, OTHER)
        self.assertEqual(len(plan["outside_panel"]), 12)
        header = self.cache / raw.HEADER
        header.parent.mkdir(parents=True)
        header.write_bytes(fixture.META)
        self.get.side_effect = self.respond
        # The existing header saves the extra fraction of a MiB.
        fresh = b.build(SEGMENT, OTHER, cache=self.cache, fetch=True, max_mib=24)
        self.assertTrue(fresh["verified"])
        self.assertEqual(fresh["first_observed"], fresh["outside_panel"])
        self.assertEqual(fresh["charged_bytes"], 24 * b.MIB)
        self.assertEqual(self.get.call_count, 12)
        self.get.reset_mock()
        warm = b.build(SEGMENT, OTHER, cache=self.cache, output=self.output)
        self.assertEqual(warm["sha256"], fresh["sha256"])
        self.assertEqual(warm["first_observed"], [])
        self.assertEqual(warm["missing_before"], [])
        self.assertTrue(warm["verified"] and warm["built"])
        self.assertEqual(warm["ct_nonzero"], warm["ct_voxels"])
        self.get.assert_not_called()
        spec, parent, _, local = field.load_field(self.output)
        self.assertEqual(
            warm["field_sha256"], field.h((self.output / "field.json").read_bytes())
        )
        self.assertEqual(warm["surface_uuid"], field.numeric_id(spec))
        ct = field.volume(self.output, spec)
        low, high = warm["box_zyx"]
        z, y, x = np.ogrid[
            low[0] : high[0] : 37, low[1] : high[1] : 19, low[2] : high[2] : 37
        ]
        np.testing.assert_array_equal(ct[::37, ::19, ::37], fixture.pattern(z, y, x))
        r, c = OTHER
        np.testing.assert_array_equal(
            local.astype(float) + warm["origin_xyz"],
            parent[r - 2 : r + 3, c - 2 : c + 3],
        )

    def test_zero_volume_not_published(self):
        with patch.object(
            fixture,
            "synthetic",
            side_effect=lambda k: (
                fixture.META if k == raw.HEADER else bytes(raw.CHUNK_BYTES)
            ),
        ):
            self.get.side_effect = self.respond
            with self.assertRaisesRegex(ValueError, "entire CT"):
                b.build(
                    SEGMENT,
                    OTHER,
                    cache=self.cache,
                    fetch=True,
                    max_mib=25,
                    output=self.output,
                )
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
