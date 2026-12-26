"""Small checks for pooling, schedule coverage, masked placement and tied shortlists."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from sweep_predict import combine
from sweep_views import AXES, ACROSS, MODES, views
from nine_overlap import windows
from w029_check import check
from w029_ct import plan, pool, get
from w029_review import shortlist


class Data(unittest.TestCase):
    def test_roster_and_depth(self):
        self.assertEqual((len(plan()), len(windows(plan()))), (42, 130))
        a = np.broadcast_to(np.arange(109, dtype="u1")[:, None, None], (109, 128, 128))
        x = pool(a.tobytes())
        self.assertEqual(x.shape, (21, 128, 128))
        self.assertEqual(x[:, 0, 0].tolist(), list(range(14, 95, 4)))
        with self.assertRaises(ValueError):
            pool(a[:-1].tobytes())

    def test_bad_cache_stops(self):
        with TemporaryDirectory() as tmp, patch("w029_ct.requests.get") as request:
            p = Path(tmp)
            (p / "a").write_bytes(b"bad")
            with self.assertRaises(ValueError):
                get(p, "a", "0" * 64, 3, True)
            with self.assertRaises(FileNotFoundError):
                get(p, "b", "0" * 64, 3, False)
            request.assert_not_called()

    def test_period(self):
        self.assertEqual(views("weave", 1, 1), AXES)
        self.assertEqual(views("weave", 13, 8), ACROSS)
        self.assertEqual(views("reverse", 13, 8), AXES)
        self.assertEqual(sorted(AXES + ACROSS), list(range(8)))
        self.assertEqual(
            [views("cycle", i, j) for i in range(2) for j in range(2)],
            [(0,), (2,), (1,), (3,)],
        )
        for args in [("weave", True, 0), ("full", -1, 2), ("guess", 1, 1)]:
            with self.assertRaises(ValueError):
                views(*args)

    def test_sparse(self):
        rng = np.random.default_rng(87)
        rc = [(128, 256), (128, 384), (256, 256), (256, 384), (256, 512)]
        keys = list(windows(rc))
        p = rng.random((len(keys), 8, 128, 128), dtype=np.float32)
        valid = rng.random((len(rc), 128, 128)) > 0.15
        taper = rng.uniform(0.001, 1, (128, 128)).astype("f4")
        maps, counts = combine(rc, valid, p, taper)
        errors = check(rc, valid, keys, p, taper, maps, counts)
        self.assertEqual(set(errors), set(MODES))
        self.assertLess(max(errors.values()), 2e-6)
        self.assertEqual(int(counts.max()), 4)
        self.assertFalse(any(a[~valid].any() for a in maps.values()))
        p[-1, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            combine(rc, valid, p, taper)

    def test_ties(self):
        y = np.array([1, 0, 1, 1, 0, 0, 0, 1], bool)
        a = np.array([1, 1, 1, 1, 0, 0, 0, 0], "f4")
        self.assertEqual(
            shortlist(y, a, 25),
            {"positions": 2, "marked": 1, "min_if_tied": 1, "max_if_tied": 2},
        )
        self.assertEqual(shortlist(y, a, 50)["min_if_tied"], 3)


if __name__ == "__main__":
    unittest.main()
