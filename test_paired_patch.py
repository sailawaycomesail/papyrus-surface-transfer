# SPDX-License-Identifier: MIT
"""Offline planning, verification and handoff checks. No source pixels or Villa required."""

import json
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import mirror_index
import paired_patch as pp
import patch_picker
from canvas_guard import Refused, sha


class Offline(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.base = Path(scratch.name).resolve()
        self.source = self.base / "first"
        self.donor = self.base / "other"
        self.out = self.base / "new"
        self.source.mkdir()
        self.donor.mkdir()
        for name in ("head", "fetch"):
            mock = patch.object(
                pp.mirror_s3, name, side_effect=AssertionError("Unexpected request")
            )
            setattr(self, name, mock.start())
            self.addCleanup(mock.stop)

    def cli(self, *args):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = pp.main([str(x) for x in args])
        return code, out.getvalue(), err.getvalue()


class Plan(Offline):
    def test_example(self):
        doc = pp.run()
        self.assertEqual(doc["window"], [5423, 3153, 97, 129])
        self.assertEqual(doc["image_shape"], [109, 97, 129])
        items = doc["objects"]
        self.assertEqual(
            Counter(s["role"] for s in items),
            {
                "header": 26,
                "image": 4,
                "inklabels": 1,
                "supervision": 1,
                "validation": 1,
            },
        )
        self.assertEqual(
            [s["tile"] for s in items if s["role"] == "image"],
            [[42, 24], [42, 25], [43, 24], [43, 25]],
        )
        self.assertTrue(all(s["state"] == "planned" and "sha256" in s for s in items))
        self.assertEqual(doc["summary"]["listed_bytes"], 7406426)
        self.assertFalse(doc["summary"]["complete"])
        self.assertIn("Plan only", pp.summary(doc))

    def test_unlisted_stops_entire_request(self):
        # This rectangle touches both listed and absent image tiles.
        doc = pp.run(window=(0, 1151, 1, 2), fetch=True, out=self.out)
        self.assertEqual(doc["summary"]["unlisted"], 1)
        self.assertEqual(
            {s["state"] for s in doc["objects"]}, {"not checked", "unlisted"}
        )
        self.assertFalse(self.out.exists())
        self.assertIn("Fill is unknown", pp.summary(doc))

    def test_bad_windows(self):
        for window in [
            (0, 0, 0, 2),
            (-1, 0, 1, 1),
            (1, 1, 513, 1),
            (6339, 5129, 1, 2),
            (True, 1, 2, 3),
            (1, 2, 3),
            (1, 2, 3, 1.0),
        ]:
            with self.subTest(window=window), self.assertRaises(Refused):
                pp.plan(window=window)

    def test_last_pixel(self):
        doc = pp.plan(window=(6339, 5129, 1, 1))
        self.assertEqual([s["tile"] for s in doc["objects"] if "tile" in s], [[49, 40]])

    def test_largest_rectangle(self):
        doc = pp.plan(window=(127, 127, 512, 512))
        self.assertEqual(len(doc["objects"]), 54)
        self.assertEqual(
            {tuple(s["tile"]) for s in doc["objects"] if "tile" in s},
            {(i, j) for i in range(5) for j in range(5)},
        )

    def test_dot_separator_and_no_offline_hash(self):
        doc = pp.plan("20240304141531", (0, 0, 128, 128))
        (image,) = [s for s in doc["objects"] if s["role"] == "image"]
        self.assertTrue(image["key"].endswith("/2/0.0.0"))
        self.assertNotIn("sha256", image)
        self.assertIn("etag", image)

    def test_cli(self):
        code, out, err = self.cli("--json")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(json.loads(out), pp.run())
        self.assertEqual(self.cli("--window", 0, 0, 1, 1)[0], 1)
        self.assertEqual(self.cli("--mirror", self.source)[0], 1)
        self.assertEqual(self.cli("--segment", pp.DEMO)[0], 1)
        self.assertEqual(self.cli("--list", "--mirror", self.source)[0], 1)

    def test_picker_and_list_agree(self):
        code, out, err = self.cli("--list", "--json")
        self.assertEqual((code, err), (0, ""))
        rows = patch_picker.roster()
        self.assertEqual(
            [(r["segment"], r["shape"]) for r in json.loads(out)],
            [(r["id"], r["dims"]) for r in rows],
        )
        self.assertEqual(sum(r["validation"] for r in rows), 10)
        self.assertEqual(sum(len(r["local"]) for r in rows), 78)
        for r in rows:
            doc = pp.run(r["id"], r["start"])
            q = doc["summary"]
            self.assertEqual(q["unlisted"], 0)
            images = [s for s in doc["objects"] if s["role"] == "image"]
            self.assertEqual(
                r["bytes"] + sum(s["size"] for s in images), q["listed_bytes"]
            )
            self.assertEqual(r["shared"] + len(images), q["objects"])

    def test_picker_template(self):
        template = self.base / "patch_picker.html.in"
        template.write_text("%%ROSTER%%")
        with patch.object(patch_picker, "ROOT", self.base):
            data = json.loads(patch_picker.build())
            self.assertEqual(data, patch_picker.roster())
            template.write_text("%%ROSTER%%%%ROSTER%%")
            with self.assertRaises(Refused):
                patch_picker.build()

    def test_manifest_drift(self):
        moved = self.base / "changed.json"
        moved.write_text("{}")
        with patch.object(mirror_index, "MANIFEST", moved), self.assertRaises(Refused):
            pp.plan()


class Transfer(Offline):
    """Use a miniature source tree with both built-in and server-only checksums."""

    def setUp(self):
        super().setUp()
        self.doc = pp.plan()
        self.by_key = {}
        self.doc["objects"] = []
        for role, raw in [
            ("header", b"hdr"),
            ("image", b"tile"),
            ("inklabels", b"ink"),
            ("supervision", b"msk"),
        ]:
            key = self.doc["sample"] + "/" + role
            spec = {"key": key, "size": len(raw), "role": role}
            if role == "supervision":
                spec["crc64"] = pp.mirror_s3.crc64(raw)
            elif role == "image":
                spec["etag"] = "a" * 32
                spec["tile"] = [42, 24]
            else:
                spec["sha256"] = sha(raw)
            self.by_key[key] = raw
            self.doc["objects"].append(spec)
            for root in (self.source, self.donor):
                path = root / key
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(raw)
        self.header, self.image, self.label, self.mask = self.doc["objects"]
        self.meta = {
            "size": 4,
            "etag": self.image["etag"],
            "crc64": pp.mirror_s3.crc64(b"tile"),
        }
        stub = patch.object(
            pp, "plan", side_effect=lambda *args, **kwargs: deepcopy(self.doc)
        )
        stub.start()
        self.addCleanup(stub.stop)

    def allow_head(self):
        self.head.side_effect = None
        self.head.return_value = self.meta

    def receipt(self):
        self.allow_head()
        doc = pp.run(mirror=self.source, online=True)
        self.assertTrue(doc["summary"]["complete"])
        self.head.reset_mock()
        self.head.side_effect = AssertionError("Unexpected request")
        path = self.base / "receipt.json"
        path.write_text(pp.text(doc))
        return path

    def test_etag_is_not_a_checksum(self):
        doc = pp.run(mirror=self.source, out=self.out)
        self.assertEqual(doc["objects"][1]["state"], "needs checksum")
        self.assertEqual(doc["summary"]["verified"], 3)
        self.assertFalse(self.out.exists())

    def test_head_only(self):
        self.allow_head()
        doc = pp.run(mirror=self.source, online=True)
        self.assertTrue(doc["summary"]["complete"])
        self.head.assert_called_once_with(self.image["key"])
        self.fetch.assert_not_called()

    def test_changed_metadata(self):
        self.allow_head()
        for field, value in [("etag", "f" * 32), ("size", 1)]:
            self.head.return_value = dict(self.meta, **{field: value})
            with self.assertRaises(Refused):
                pp.run(mirror=self.source, fetch=True, out=self.out)
            self.assertFalse(self.out.exists())

    def test_corrupt_server_body(self):
        self.allow_head()
        (self.source / self.image["key"]).unlink()
        self.fetch.side_effect = None
        self.fetch.return_value = b"xxxx"
        with self.assertRaises(Refused):
            pp.run(mirror=self.source, fetch=True, out=self.out)
        self.assertFalse(self.out.exists())

    def test_download_only_bad_image(self):
        self.allow_head()
        p = self.source / self.image["key"]
        p.write_bytes(b"oops")
        self.fetch.side_effect = None
        self.fetch.return_value = b"tile"
        doc = pp.run(mirror=self.source, fetch=True, out=self.out)
        self.head.assert_called_once_with(self.image["key"])
        self.fetch.assert_called_once_with(self.image["key"], self.meta)
        self.assertEqual(doc["summary"]["downloaded_bytes"], 4)
        self.assertEqual((self.out / self.image["key"]).read_bytes(), b"tile")
        self.assertEqual(p.read_bytes(), b"oops")
        self.assertEqual(json.loads((self.out / "patch.json").read_bytes()), doc)

    def test_explicit_receipt_replay(self):
        path = self.receipt()
        doc = pp.run(mirror=self.source, receipt=path, out=self.out)
        self.assertEqual(doc["trusted_receipt_sha256"], sha(path.read_bytes()))
        self.assertEqual(doc["summary"]["reused"], 4)
        self.assertEqual(doc["objects"][1]["sha256"], sha(b"tile"))
        self.assertTrue(
            pp.run(mirror=self.out, receipt=self.out / "patch.json")["summary"][
                "complete"
            ]
        )

    def test_receipt_rechecks_bytes(self):
        path = self.receipt()
        (self.source / self.image["key"]).write_bytes(b"xxxx")
        doc = pp.run(mirror=self.source, receipt=path, out=self.out)
        self.assertEqual(doc["objects"][1]["state"], "checksum mismatch")
        self.assertFalse(self.out.exists())

    def test_wrong_receipt(self):
        path = self.receipt()
        good = json.loads(path.read_bytes())
        for edit in (
            lambda d: d.update(window=[0, 0, 1, 1]),
            lambda d: d.update(listing="old"),
            lambda d: d["summary"].update(complete=False),
            lambda d: d["objects"].pop(),
            lambda d: d["objects"].reverse(),
            lambda d: d["objects"][0].update(verified_sha256="1" * 64),
            lambda d: d["objects"][1].update(verified_sha256="bad"),
            lambda d: d["objects"][1].update(key="other"),
        ):
            doc = deepcopy(good)
            edit(doc)
            path.write_text(pp.text(doc))
            with self.assertRaises(Refused):
                pp.run(mirror=self.source, receipt=path)

    def test_bad_receipt_file(self):
        path = self.base / "bad"
        for raw in (b"{", b"[]", bytes(262145)):
            path.write_bytes(raw)
            with self.assertRaises(Refused):
                pp.run(mirror=self.source, receipt=path)

    def test_each_omission_blocks_output(self):
        receipt = self.receipt()
        for key, raw in self.by_key.items():
            p = self.source / key
            p.unlink()
            doc = pp.run(
                mirror=self.source, receipt=receipt, out=self.out, mode="direct"
            )
            self.assertEqual(doc["summary"]["verified"], 3)
            with self.assertRaises(Refused):
                pp.read_patch(self.source, receipt=receipt)
            self.assertFalse(self.out.exists())
            p.write_bytes(raw)

    def test_rechecking_clears_prior_success(self):
        self.allow_head()
        doc = pp.run(mirror=self.source, online=True)
        (self.source / self.label["key"]).unlink()
        result = pp.stage(doc, self.source, None, online=True)
        self.assertEqual(result["summary"]["verified"], 3)
        self.assertFalse(result["summary"]["complete"])

    def test_donor_first(self):
        path = self.receipt()
        deleted = self.source / self.label["key"]
        deleted.unlink()
        wrong = self.source / self.mask["key"]
        wrong.write_bytes(b"bad")
        doc = pp.run(
            mirror=self.source, receipt=path, donor=self.donor, fetch=True, out=self.out
        )
        self.assertEqual(doc["summary"]["donated"], 2)
        self.assertEqual(doc["summary"]["downloaded"], 0)
        self.assertFalse(deleted.exists())
        self.assertEqual(wrong.read_bytes(), b"bad")
        for key, raw in self.by_key.items():
            self.assertEqual((self.out / key).read_bytes(), raw)
            self.assertEqual((self.donor / key).read_bytes(), raw)

    def test_bad_donor_refused(self):
        path = self.receipt()
        (self.source / self.label["key"]).unlink()
        (self.donor / self.label["key"]).write_bytes(b"bad")
        doc = pp.run(mirror=self.source, receipt=path, donor=self.donor, out=self.out)
        self.assertFalse(doc["summary"]["complete"])
        self.assertFalse(self.out.exists())

    def test_refuse_existing_or_nested_destinations(self):
        for bad in (
            self.base,
            self.source / "out",
            self.donor / "out",
            self.base / "absent" / "out",
        ):
            with self.assertRaises(Refused):
                pp.run(mirror=self.source, donor=self.donor, out=bad)

    def test_option_dependencies(self):
        for args in (
            {"fetch": True},
            {"online": True},
            {"out": self.out},
            {"donor": self.donor},
            {"receipt": self.base / "missing"},
            {"mirror": self.source, "mode": "unknown"},
        ):
            with self.assertRaises(Refused):
                pp.run(**args)

    def test_symlink_refused(self):
        p = self.source / self.label["key"]
        p.unlink()
        try:
            p.symlink_to(self.donor / self.label["key"])
        except (NotImplementedError, OSError):
            self.skipTest("Symbolic links unavailable")
        with self.assertRaises(Refused):
            pp.run(mirror=self.source, out=self.out)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
