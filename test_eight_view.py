"""Small synthetic fields exercise atlas packing without study classes or CT."""

from __future__ import annotations

import base64
import json
from unittest import TestCase, main

import numpy as np

import eight_view as view
from eight_metrics import CONTEXTS, METHODS, evaluate


def fixture():
    cases = {}
    for j in range(3):
        shape = (2, 128, 128)
        rng = np.random.default_rng(84 + j)
        y = np.zeros(shape, bool)
        m = np.zeros(shape, bool)
        # A cross-seam component and a separate component inside the same tile.
        m[0, 9:16, 126:128] = True
        m[1, 9:16, :7] = True
        m[1, 55:67, 55:67] = True
        if j == 1:
            m[1, 100, 90] = True
        y[:, ::2, :] = True
        y[1, 56:60, 56:60] = True
        valid = {key: np.ones(shape, bool) for key in METHODS}
        valid["native"][0, 11:14, 127] = False
        valid["wide"][1, 10:13, 1:4] = False
        valid["guard"][1, 58:65, 56:60] = False
        cases[str(10000000000001 + j)] = {
            "origins": [[128, 256], [128, 384]],
            "mask": m,
            "labels": y,
            "valid": valid,
            **{
                c: {k: rng.random(shape, dtype="f4") for k in METHODS} for c in CONTEXTS
            },
        }
    return cases


def decode(model, payload, area):
    start = area["offset"] // 4 * 3
    n = area["cells"]
    data = payload[start : start + 27 * n]
    offsets = np.frombuffer(data, dtype="<u4", count=n)
    planes = np.frombuffer(data, dtype="u1", offset=4 * n).reshape(23, n)
    return {
        (
            a // area["shape"][1] * 4 + area["start"][0],
            a % area["shape"][1] * 4 + area["start"][1],
        ): dict(zip(model["channels"], planes[:, j].tolist(), strict=True))
        for j, a in enumerate(offsets.tolist())
    }


class TestViewer(TestCase):
    def test_coarse_cells_across_tiles(self):
        cases = fixture()
        report = evaluate(cases)
        model, payload = view.pack(cases, report)
        self.assertEqual(len(model["areas"]), 7)
        self.assertEqual(len(payload), 27 * sum(a["cells"] for a in model["areas"]))
        for area in model["areas"]:
            case = cases[area["segment"]]
            observed = decode(model, payload, area)
            for (r, c), row in observed.items():
                idx = case["origins"].index([r // 128 * 128, c // 128 * 128])
                p = (idx, slice(r % 128, r % 128 + 4), slice(c % 128, c % 128 + 4))
                use = case["mask"][p]
                self.assertEqual(row["support"], use.sum())
                truth = case["labels"][p][use]
                expected = 0 if len(truth) < 8 else 2 if truth.mean() > 0.5 else 1
                self.assertEqual(row["mark"], expected)
                masks = {m: case["valid"][m][p] & use for m in METHODS}
                for m in ["native", "guard", "wide", "smooth"]:
                    self.assertEqual(row[m], masks[m].sum())
                self.assertEqual(
                    row["restored"], (masks["guard"] & ~masks["native"]).sum()
                )
                self.assertEqual(row["lost"], (masks["native"] & ~masks["guard"]).sum())
                common = np.stack(list(masks.values())).all(axis=0)
                self.assertEqual(row["common"], common.sum())
                for ctx in CONTEXTS:
                    for name in [*METHODS, "primary"]:
                        m = "guard" if name == "primary" else name
                        keep = masks["guard"] if name == "primary" else common
                        values = case[ctx][m][p][keep]
                        q = round(255 * values.mean(dtype=float)) if len(values) else 0
                        self.assertEqual(row[name + "_" + ctx], q)
            self.assertEqual(
                area["total"], sum(p["support"] for p in observed.values())
            )

    def test_suppressed_marks_and_permutation_privacy(self):
        cases = fixture()
        report = evaluate(cases)
        model, data = view.pack(cases, report)
        for c in cases.values():
            c["labels"][~c["mask"]] ^= True
            # Same number of marks inside one fully supervised 4x4 cell.
            c["labels"][1, 60:64, 60:64] = np.roll(
                c["labels"][1, 60:64, 60:64], 1, axis=0
            )
        # Keep the published summary fixed to test the visual derivative alone.
        self.assertEqual((model, data), view.pack(cases, report))
        sparse = [a for a in model["areas"] if a["total"] == 1]
        self.assertEqual(len(sparse), 1)
        self.assertEqual(next(iter(decode(model, data, sparse[0]).values()))["mark"], 0)
        self.assertEqual(
            sparse[0]["stats"]["primary"]["guard"], [[None, None], [None, None]]
        )

    def test_area_membership_is_not_merged_within_one_bin(self):
        cases = fixture()
        c = next(iter(cases.values()))
        c["mask"][0, 0, 0] = c["mask"][0, 3, 3] = True
        report = evaluate(cases)
        model, data = view.pack(cases, report)
        adjacent = [a for a in model["areas"] if a["start"] == [128, 256]]
        self.assertEqual(len(adjacent), 2)
        for a in adjacent:
            cell = decode(model, data, a)[128, 256]
            self.assertEqual((cell["support"], cell["mark"]), (1, 0))

    def test_no_extra_data_and_exact_base64(self):
        cases = fixture()
        report = evaluate(cases)
        report["extra"] = "untrusted-file-location"
        model, payload = view.pack(cases, report)
        page = view.render(model, payload, synthetic=True)
        self.assertEqual(page, view.render(model, payload, synthetic=True))
        self.assertNotIn(b"untrusted-file-location", page)
        self.assertNotIn(b"@@", page)

        def tag(name):
            return (
                page.split(f'id="{name}"'.encode(), 1)[1]
                .split(b">", 1)[1]
                .split(b"</script>", 1)[0]
            )

        self.assertEqual(base64.b64decode(tag("payload"), validate=True), payload)
        self.assertEqual(json.loads(tag("model")), {**model, "synthetic": True})
        self.assertNotIn(b'"labels"', tag("model"))
        self.assertNotIn(b'"ct"', tag("model"))
        self.assertIn(b"connect-src 'none'", page)

    def test_corrupt_inputs_fail_closed(self):
        cases = fixture()
        report = evaluate(cases)
        report["primary"]["pooled"]["n_supervised"] += 1
        with self.assertRaisesRegex(ValueError, "Pooled support"):
            view.pack(cases, report)
        report = evaluate(cases)
        case = next(iter(cases.values()))
        case["fixed"]["guard"][case["mask"]] = np.nan
        with self.assertRaisesRegex(ValueError, "Invalid score"):
            view.pack(cases, report)
        case["origins"][0][1] = 257
        with self.assertRaises(ValueError):
            view.pack(cases, report)


if __name__ == "__main__":
    main()
