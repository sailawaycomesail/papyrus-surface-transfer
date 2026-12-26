# SPDX-License-Identifier: MIT
"""Offline public-index checks plus synthetic stores. No downloaded headers needed."""

import json
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import canvas_guard as guard


class CatalogTests(unittest.TestCase):
    def test_pins_and_scope(self):
        rows = guard.index()
        self.assertEqual(len(rows), 16)
        self.assertEqual(len({r["segment"] for r in rows}), 16)
        self.assertEqual(len({r["labels"]["zarr_json_sha256"] for r in rows}), 16)
        self.assertEqual(sum(r["registration"] == "native" for r in rows), 5)
        for r in rows:
            self.assertEqual(r["labels"]["canvas_yx"], r["target"]["shape_zyx"][1:])
            self.assertNotEqual(
                r["labels"]["canvas_yx"], r["replacement"]["shape_zyx"][1:]
            )
            self.assertNotEqual(r["target"]["key"], r["replacement"]["key"])
            self.assertEqual(
                r["registration"] == "native", r["canvas_offset_yx"] is None
            )
            for kind in ("labels", "target", "replacement"):
                key = Path(r[kind]["key"])
                self.assertNotIn("..", key.parts)
                self.assertEqual(key.parts[:2], (r["sample"], "segments"))
                self.assertTrue(key.parts[2].startswith(r["segment"]))
                for field, token in r[kind].items():
                    if field.endswith("_sha256"):
                        self.assertRegex(token, "^[0-9a-f]{64}$")

    def test_pinned_lookup(self):
        out = StringIO()
        with redirect_stdout(out):
            self.assertEqual(guard.main(["--segment", "20250919125754", "--json"]), 0)
        [result] = json.loads(out.getvalue())
        self.assertEqual(result["status"], "lookup")
        self.assertEqual(result["pair"]["target"]["shape_zyx"], [109, 25360, 20520])
        self.assertEqual(
            result["pair"]["replacement"]["shape_zyx"], [109, 25333, 20511]
        )
        with self.assertRaises(guard.Refused):
            guard.lookup(guard.index(), "unknown")

    def test_changed_index(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "canvas_pairs.json"
            f.write_bytes(guard.INDEX.read_bytes().replace(b"25360", b"25361"))
            with self.assertRaises(guard.Refused):
                guard.index(f)


class ControlledCopies(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "private name and spaces"
        self.row = deepcopy(guard.index()[0])
        self.labels = self.root / self.row["labels"]["key"]
        self.old = self.root / self.row["target"]["key"]
        self.new = self.root / self.row["replacement"]["key"]
        self.row["labels"]["zarr_json_sha256"] = self.pin(
            self.labels / "zarr.json",
            {
                "attributes": {
                    "canvas_size": self.row["labels"]["canvas_yx"],
                    "private_note": "never print this",
                }
            },
        )
        for kind in ("target", "replacement"):
            entry = self.row[kind]
            store = self.root / entry["key"]
            z, y, x = entry["shape_zyx"]
            entry["zattrs_sha256"] = self.pin(
                store / ".zattrs", {"canvas_size": [x, y], "source": "mock"}
            )
            entry["zarray_sha256"] = self.pin(
                store / "0" / ".zarray", {"shape": [z, y, x]}
            )

    @staticmethod
    def pin(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        data = json.dumps(value).encode()
        path.write_bytes(data)
        return guard.sha(data)

    def run_cli(self, *args):
        out = StringIO()
        with (
            patch.object(guard, "index", return_value=[self.row]),
            redirect_stdout(out),
        ):
            code = guard.main(["--json", *map(str, args)])
        text = out.getvalue()
        self.assertNotIn("private name", text)
        self.assertNotIn("never print this", text)
        [result] = json.loads(text)
        self.assertEqual(code, 1 if result["status"] == "refuse" else 0)
        return result

    def test_single_and_mirror(self):
        self.assertEqual(self.run_cli(self.labels, self.old)["status"], "pass")
        self.assertEqual(self.run_cli("--cache", self.root)["status"], "pass")
        (self.old / ".zattrs").unlink()
        self.assertEqual(self.run_cli("--cache", self.root)["status"], "refuse")

    def test_both_orders(self):
        self.assertEqual(
            self.run_cli(self.labels, self.old, self.new)["selected_candidate"], 1
        )
        self.assertEqual(
            self.run_cli(self.labels, self.new, self.old)["selected_candidate"], 2
        )

    def test_replacement_and_duplicates(self):
        result = self.run_cli(self.labels, self.new)
        self.assertEqual(result["status"], "refuse")
        self.assertIn("replacement", result["reason"])
        self.assertEqual(
            self.run_cli(self.labels, self.old, self.old)["status"], "refuse"
        )

    def test_changed_same_shape_headers(self):
        for file in (
            self.labels / "zarr.json",
            self.old / ".zattrs",
            self.old / "0" / ".zarray",
        ):
            with self.subTest(header=file.name):
                original = file.read_bytes()
                self.pin(file, {**json.loads(original), "changed": True})
                self.assertEqual(
                    self.run_cli(self.labels, self.old)["status"], "refuse"
                )
                file.write_bytes(original)

    def test_wrong_basename_and_untrusted_extra(self):
        renamed = self.old.rename(self.old.with_name("renamed.zarr"))
        self.assertEqual(self.run_cli(self.labels, renamed)["status"], "refuse")
        renamed.rename(self.old)
        self.assertEqual(
            self.run_cli(self.labels, self.old, renamed)["status"], "refuse"
        )

    def test_stale_axis_order(self):
        self.row["target"]["zattrs_sha256"] = self.pin(
            self.old / ".zattrs", {"canvas_size": [25360, 20520]}
        )
        self.assertEqual(self.run_cli(self.labels, self.old)["status"], "refuse")

    def test_missing_and_oversized(self):
        self.assertEqual(self.run_cli(self.root, self.old)["status"], "refuse")
        (self.labels / "zarr.json").write_bytes(b"x" * (guard.LIMIT + 1))
        self.assertEqual(self.run_cli(self.labels, self.old)["status"], "refuse")


def replay(root):
    """Optional integration check against a complete 80-descriptor mirror."""
    counts = Counter()
    rows = guard.index()

    def probe(kind, expected, labels, *stores):
        result = guard.check(rows, labels, stores)
        status = "pass" if expected else "refuse"
        if result["status"] != status or result.get("selected_candidate") != expected:
            raise AssertionError(f"Unexpected {kind} decision. Check the local mirror.")
        counts[kind] += 1

    for row in rows:
        labels, old, new = [
            root / row[k]["key"] for k in ("labels", "target", "replacement")
        ]
        probe("historical_pass", 1, labels, old)
        probe("both_orders_pass", 1, labels, old, new)
        probe("both_orders_pass", 2, labels, new, old)
        probe("replacement_refused", None, labels, new)
        probe("duplicate_target_refused", None, labels, old, old)
        for other in rows:
            if row != other:
                probe(
                    "cross_segment_refused", None, labels, root / other["target"]["key"]
                )
        with tempfile.TemporaryDirectory() as tmp:
            label_copy = Path(tmp) / "labels"
            render_copy = Path(tmp) / old.name
            copies = [(labels / "zarr.json", label_copy / "zarr.json")]
            copies.extend((old / p, render_copy / p) for p in (".zattrs", "0/.zarray"))
            for src, dst in copies:
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(src.read_bytes())
            for src, dst in copies:
                original = src.read_bytes()
                dst.write_bytes(original + b" ")
                probe("same_shape_altered_bytes_refused", None, label_copy, render_copy)
                dst.write_bytes(original)
            for p in (".zattrs", "0/.zarray"):
                (render_copy / p).write_bytes((new / p).read_bytes())
            probe(
                "replacement_under_historical_name_refused", None, labels, render_copy
            )
    print(
        json.dumps(
            {
                "tests": counts,
                "total": sum(counts.values()),
                "index_sha256": guard.INDEX_SHA256,
            },
            sort_keys=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--replay":
        replay(Path(sys.argv[2]))
    else:
        unittest.main()
