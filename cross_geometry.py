"""Apply the published PHerc0139 revision 2 calibration in level-zero XYZ.

The 2.399 µm volume (20260102150214) is moving. The 9.362 µm volume
(20250728140407) is fixed. The affine already contains the change of scale.
The correction convention follows Villa's volreg schema 1.3.0.
"""

import operator

import numpy as np
from scipy.spatial.distance import cdist


def _array(values, shape):
    a = np.asarray(values, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"Expected finite calibration coefficients of shape {shape}")
    return a


class _Displacement:
    def __init__(self, data):
        self.origin = _array(data["centre"], (3,))
        self.scale = float(data["scale"])
        if not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Invalid normalization radius")
        n = len(data["control_points"])
        if n < 4:
            raise ValueError("Too few control points")
        self.controls = (
            _array(data["control_points"], (n, 3)) - self.origin
        ) / self.scale
        self.weights = _array(data["weights"], (n, 3))
        self.trend = _array(data["affine"], (4, 3))

    def __call__(self, xyz):
        q = (xyz - self.origin) / self.scale
        distance = cdist(q, self.controls)
        trend = np.column_stack((np.ones(len(q)), q)) @ self.trend
        return trend - distance @ self.weights


class Revision2:
    """Batched point mapping. Pass valid XYZ vertices only, omitting missing sentinels.

    Call the instance with an array ending in three coordinates. The result has
    the same shape and float64 precision. The inverse uses its own fitted residual.
    Callers should pin the hash of the exact transform before reading the JSON.
    """

    def __init__(self, transform, batch=8192):
        self.batch = operator.index(batch)
        if self.batch < 1:
            raise ValueError("Nonpositive batch size")
        if transform["schema_version"] != "1.3.0" or not transform[
            "fixed_volume"
        ].startswith("20250728140407-9.362um-"):
            raise ValueError("Unexpected transform version or fixed volume")
        d = transform["deformation"]
        if d.get("model") != "thin-plate-spline" or d.get("kernel") != "-r":
            raise ValueError("Expected a 3-D thin plate spline with kernel -r")
        self.matrix = _array(transform["transformation_matrix"], (3, 4))
        linear = np.linalg.inv(self.matrix[:, :3])
        self._reverse = np.column_stack((linear, -linear @ self.matrix[:, 3]))
        self._forward_field = _Displacement(d)
        self._reverse_field = _Displacement(d["inverse"])

    def _map(self, xyz, matrix, field):
        points = np.asarray(xyz, dtype=np.float64)
        if (
            points.shape[-1:] != (3,)
            or not np.isfinite(points).all()
            or (points < 0).any()
        ):
            raise ValueError("Expected valid nonnegative level-zero XYZ vectors")
        flat = points.reshape(-1, 3)
        out = np.empty_like(flat)
        for start in range(0, len(flat), self.batch):
            sl = slice(start, start + self.batch)
            x = flat[sl]
            out[sl] = x @ matrix[:, :3].T + matrix[:, 3] + field(x)
        return out.reshape(points.shape)

    def __call__(self, moving_xyz):
        """2.399 µm to 9.362 µm, both in absolute level-zero voxel coordinates."""
        return self._map(moving_xyz, self.matrix, self._forward_field)

    def inverse(self, fixed_xyz):
        """Approximate reverse calibration, 9.362 µm to 2.399 µm."""
        return self._map(fixed_xyz, self._reverse, self._reverse_field)
