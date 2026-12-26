"""A known edge is missed by at most 1 px and steps at most 0.35 px from row
to row.

The lamps are centred ``rx - 2`` px beyond the edge, so they reach about 2 px into
the subject: on HIRE ME the deepest taken light reaches 3.1 px at 2048 (3.8 at
full size), while lamps centred at 0.4 rx reached 4.3 to 5.3. Deeper scenes
still miss.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage as ndi

from tests.unit import test_s53_edge_lights as t
from tests.unit.test_s53_edge_curve import EDGE, F4, _curve, _position, _scene

K = 5712 / 2048
ONE = ((80, 4.5, 4.5),)
THREE = ((66, 4.5, 4.5), (80, 4.5, 4.5), (94, 4.5, 4.5))


def _straight(y):
    return EDGE + 0 * y


def _check(edge_of, lamps, k, **scene):
    im, D = _scene(edge_of, lamps, **scene)
    if k > 1:
        def up(a):
            zoom = (k, k) + (1,) * (a.ndim - 2)
            return ndi.zoom(a, zoom, order=1, mode="nearest", grid_mode=True).astype(F4)
        im, D = up(im), up(D)
    edge, _, near, _, stats = t._peel(im, D, True, max(D.shape) / 2048)
    assert edge is not None and stats["edge_outlined"] == edge.spots
    y, x = _position(near[1], k)
    error = x - edge_of(y)
    miss, step = np.abs(error).max(), np.abs(np.diff(error)).max() * k    # per row of the render
    print(f"{len(lamps)} lamps at {k:.3f}: {edge.spots} spots, miss {miss:.2f}, step {step:.2f}")
    assert miss <= 1
    assert step <= .35


@pytest.mark.parametrize("k", [1.0, K])
@pytest.mark.parametrize("lamps", [ONE, THREE], ids=["one", "three"])
@pytest.mark.parametrize("edge_of", [_straight, _curve], ids=["straight", "curved"])
def test_a_known_edge_comes_out_as_one_curve(edge_of, lamps, k):
    _check(edge_of, lamps, k, centre=lambda rx: rx - 2)

