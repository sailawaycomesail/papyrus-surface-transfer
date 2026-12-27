# SPDX-License-Identifier: MIT
"""Offline contract checks for the historical reader example. No Villa dependencies."""

from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import historical_reader as hr


class Manifest(unittest.TestCase):
    def setUp(self):
        self.rows = hr.index()
        self.cases = hr.cases()

    def test_scope(self):
        self.assertEqual(set(self.cases), {r["segment"] for r in self.rows})
        self.assertEqual(len(self.rows), 16)
        self.assertEqual(
            sum(c["sample_type"] == "fragment" for c in self.cases.values()), 2
        )

    def test_roster(self):
        items = [item for row in self.rows for item in hr.inventory(row)]
        self.assertEqual(len(items), 148)
        self.assertEqual(len({k for k, _, _ in items}), 148)
        self.assertEqual(sum(n for _, _, n in items), 291197)

    def test_only_headers(self):
        for row in self.rows:
            roster = list(hr.inventory(row))
            for path, digest, size in roster:
                self.assertIn(Path(path).name, {"zarr.json", ".zattrs", ".zarray"})
                self.assertRegex(digest, "^[0-9a-f]{64}$")
                self.assertTrue(0 < size <= 65536)
            self.assertIn(len(roster), (8, 10))

    def test_companions(self):
        has_validation = 0
        for row in self.rows:
            case = self.cases[row["segment"]]
            self.assertEqual(case["arrays"][:2], ["inklabels", "supervision"])
            expected = {"inklabels.zarr/0/zarr.json"}
            for name in case["arrays"][1:]:
                expected.update({name + ".zarr/zarr.json", name + ".zarr/0/zarr.json"})
            self.assertEqual(set(case["extras"]), expected)
            has_validation += "validation" in case["arrays"]
        self.assertEqual(has_validation, 10)

    def test_broken_manifest(self):
        with (
            patch.object(hr, "read", return_value=b"{}"),
            self.assertRaises(hr.Refused),
        ):
            hr.cases()

    def test_demo_bytes(self):
        first = hr.lookup(self.rows, "20250919125754")
        sizes = [s for _, _, s in hr.inventory(first)]
        self.assertEqual((len(sizes), sum(sizes[:5]), sum(sizes)), (10, 10384, 20247))

    def test_fixture_uses_actual_sample_kinds(self):
        for row in self.rows:
            sample = row["sample"]
            expected = (
                "fragment" if sample in {"PHerc0009B", "PHerc0500P2"} else "scroll"
            )
            doc = hr._fixture(Path("demo"), row)
            self.assertEqual(
                doc["samples"][sample]["sample"]["properties"]["type"], expected
            )

    def test_fixture_references(self):
        for row in self.rows:
            root = Path("demo")
            doc = hr._fixture(root, row)
            seg = doc["samples"][row["sample"]]["segments"][row["segment"]]
            old, new, label = seg["data"]
            self.assertEqual(
                old["properties"]["superseded_by"]["path"], new["origins"][0]["path"]
            )
            self.assertEqual(
                label["creation_info"]["target"]["render"],
                str(root / row["target"]["key"]) + "/",
            )
            self.assertEqual(label["parameters"]["target_volume"], row["volume"])
            self.assertNotIn("://", json.dumps(doc))


class LocalCache(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.cache = Path(temp.name)
        self.row = hr.index()[0]
        self.sid = self.row["segment"]
        self.key, self.digest, self.size = next(hr.inventory(self.row))
        self.first = self.cache / self.key
        self.first.parent.mkdir(parents=True, exist_ok=True)

    def test_invalid_segment(self):
        with patch.object(hr, "build_opener") as opener, self.assertRaises(hr.Refused):
            hr.prepare(self.cache, "unknown", True)
        opener.assert_not_called()

    def test_no_implicit_fetch(self):
        with (
            patch.object(hr, "build_opener") as opener,
            self.assertRaisesRegex(hr.Refused, "Missing descriptor"),
        ):
            hr.prepare(self.cache, self.sid)
        opener.assert_not_called()

    def test_modified_local(self):
        self.first.write_bytes(b"?" * self.size)
        with (
            patch.object(hr, "build_opener") as opener,
            self.assertRaisesRegex(hr.Refused, "mismatch"),
        ):
            hr.prepare(self.cache, self.sid, True)
        opener.return_value.open.assert_not_called()
        self.assertEqual(self.first.read_bytes(), b"?" * self.size)

    def test_directory_not_header(self):
        self.first.mkdir()
        with self.assertRaises(hr.Refused):
            hr.prepare(self.cache, self.sid)

    def test_link_refusal(self):
        with (
            patch.object(Path, "is_symlink", lambda p: p == self.first.parent),
            self.assertRaisesRegex(hr.Refused, "link"),
        ):
            hr.prepare(self.cache, self.sid, True)

    def test_redirect_policy(self):
        self.assertIsNone(
            hr.NoRedirect().redirect_request(
                None, None, 302, "", {}, "https://example.invalid"
            )
        )

    def test_bad_remote(self):
        with (
            patch.object(hr, "build_opener") as opener,
            self.assertRaisesRegex(hr.Refused, "mismatch"),
        ):
            response = opener.return_value.open.return_value.__enter__.return_value
            response.status = 200
            response.geturl.return_value = hr.BASE + self.key
            response.read.return_value = b"?" * self.size
            hr.prepare(self.cache, self.sid, True)
        response.read.assert_called_once_with(self.size + 1)
        self.assertFalse(self.first.exists())

    def test_good_remote_and_reuse(self):
        data = b"header test"
        with (
            patch.object(
                hr, "inventory", return_value=[(self.key, hr.sha(data), len(data))]
            ),
            patch.object(hr, "build_opener") as opener,
            patch.object(hr, "check", return_value={"selected_candidate": 1}),
        ):
            response = opener.return_value.open.return_value.__enter__.return_value
            response.status = 200
            response.geturl.return_value = hr.BASE + self.key
            response.read.return_value = data
            self.assertEqual(hr.prepare(self.cache, self.sid, True)["downloaded"], 1)
            self.assertEqual(hr.prepare(self.cache, self.sid, True)["downloaded"], 0)
        self.assertEqual(self.first.read_bytes(), data)
        self.assertEqual(opener.return_value.open.call_count, 1)

    def test_private_path_omitted(self):
        stream = StringIO()
        with redirect_stderr(stream), self.assertRaises(SystemExit) as exit_status:
            hr.main(["--cache", str(self.cache), "--segment", self.sid])
        self.assertEqual(exit_status.exception.code, 1)
        self.assertNotIn(self.cache.name, stream.getvalue())

    def test_catalog_options(self):
        for flag in ("--open", "--fetch"):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as e:
                hr.main(["--catalog", "metadata.json", "--all", flag])
            self.assertEqual(e.exception.code, 2)


class PublishedPair(unittest.TestCase):
    def setUp(self):
        self.row = hr.index()[0]
        row = self.row
        self.sid = row["segment"]
        self.cat = Mock()
        self.segment = self.cat.samples.get.return_value.segments.get.return_value
        self.label = self.segment.labels.ink.return_value
        self.image = self.label.surface_volumes.zarr.return_value
        for item, key, axes in [
            (self.label, "labels", ("y", "x")),
            (self.image, "target", ("z", "y", "x")),
        ]:
            item.volume.id = row["volume"]
            item.axes = axes
            item.storage = self.store(row[key]["key"])
        self.reference = {"render": hr.BUCKET + row["target"]["key"] + "/"}
        self.label.source.provenance = {
            "artifact": {"creation_info": {"target": self.reference}}
        }
        prefix = row["labels"]["key"].rsplit("/", 1)[0]
        self.label.source.companions = [
            SimpleNamespace(
                name=name,
                source=SimpleNamespace(
                    storage=self.store(prefix + "/" + name + ".zarr")
                ),
            )
            for name in ["supervision", "validation"]
        ]

    @staticmethod
    def store(key):
        return SimpleNamespace(
            location=hr.BASE + key + "/",
            alternatives=(hr.BUCKET + key + "/",),
            locations=(),
        )

    def test_selects_without_open(self):
        self.assertEqual(hr.select_pair(self.cat, self.sid), (self.label, self.image))
        self.cat.samples.get.assert_called_once_with(id=self.row["sample"])
        self.segment.labels.ink.assert_called_once_with(
            label_set="20260918", volume=self.row["volume"]
        )
        self.label.surface_volumes.zarr.assert_called_once_with(include_superseded=True)
        self.label.open_paired.assert_not_called()
        self.image.open.assert_not_called()

    def test_missing_reference(self):
        self.reference.clear()
        with self.assertRaises(hr.Refused):
            hr.select_pair(self.cat, self.sid)
        self.label.surface_volumes.zarr.assert_not_called()

    def test_wrong_primary_with_right_alternative(self):
        self.image.storage.location = hr.BASE + self.row["replacement"]["key"]
        with self.assertRaises(hr.Refused):
            hr.select_pair(self.cat, self.sid)

    def test_missing_mask(self):
        self.label.source.companions.pop()
        with self.assertRaises(hr.Refused):
            hr.select_pair(self.cat, self.sid)

    def test_wrong_companion(self):
        self.label.source.companions[0].source.storage = self.store(
            self.row["labels"]["key"]
        )
        with self.assertRaises(hr.Refused):
            hr.select_pair(self.cat, self.sid)

    def test_wrong_volume_or_axes(self):
        self.image.volume.id = "other"
        with self.assertRaises(hr.Refused):
            hr.select_pair(self.cat, self.sid)
        self.image.volume.id = self.row["volume"]
        self.image.axes = ("z", "x", "y")
        with self.assertRaises(hr.Refused):
            hr.select_pair(self.cat, self.sid)


if __name__ == "__main__":
    unittest.main()
