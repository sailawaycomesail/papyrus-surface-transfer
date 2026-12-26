# SPDX-License-Identifier: MIT
"""Which XY symmetries to run at a particular window in an overlap grid."""

from numbers import Integral

# IDs match ink_orient.Detector. The axial group averages original, row flip,
# column flip and both flips. The other coset applies a quarter turn as well.
AXES = (0, 5, 4, 1)
ACROSS = (2, 7, 6, 3)
MODES = {
    "single": ((0,),),
    "pair": ((0, 1),),
    "mirror": (AXES,),
    "rotations": ((0, 1, 2, 3),),
    "diagonal": ((0, 1, 6, 7),),
    "weave": (AXES, ACROSS),
    "reverse": (ACROSS, AXES),
    "cycle": ((0,), (2,), (1,), (3,)),
    "full": (tuple(range(8)),),
}


def views(mode, row_index, col_index):
    """Use zero-based positions on the full grid, before skipping empty windows."""
    if mode not in MODES or any(
        isinstance(i, bool) or not isinstance(i, Integral) or i < 0
        for i in (row_index, col_index)
    ):
        raise ValueError("Expected a mode and two nonnegative window indices")
    groups = MODES[mode]
    if len(groups) == 1:
        return groups[0]
    if len(groups) == 2:
        return groups[(int(row_index) + int(col_index)) % 2]
    return groups[(int(row_index) % 2) * 2 + int(col_index) % 2]
