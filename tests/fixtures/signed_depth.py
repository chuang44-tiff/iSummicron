"""Synthetic depth helpers for the s35 signed-depth unit tests."""
from __future__ import annotations

import numpy as np

Z_FOCUS = 0.7
Z_FAR = 20.0
FRONT_DP = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0])


def front_distances_with_focus(z_focus: float = Z_FOCUS, dps=FRONT_DP) -> np.ndarray:
    """[z_focus, z_f1 .. z_fF] for front nodes at diopter offsets ``dps``."""
    return np.concatenate([[z_focus], 1.0 / (1.0 / z_focus + np.asarray(dps, dtype=np.float64))])


def mixed_depth(anchor: float = 2.0) -> np.ndarray:
    """Back, focus, front, tiny-front, NaN, +-inf and a very near pixel."""
    tiny = 1.0 / (1.0 / anchor + 1e-12)  # collapses to the anchor in float32
    return np.array(
        [[anchor, 5.0, 1.0, 0.5],
         [tiny, np.nan, np.inf, -np.inf],
         [0.1, 20.0, 1.5, 3.0]],
        dtype=np.float64,
    )
