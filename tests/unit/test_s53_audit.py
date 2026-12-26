"""Regression tests for fixes made in 0.6.1."""
from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage as ndi

from summicron.render import _edge_curve as C
from summicron.render import _edge_lights as E
from summicron.render import _layers as L
from tests.unit import test_s53_edge_curve as tc
from tests.unit import test_s53_edge_lights as t

F4 = np.float32


# -- 1: a group with nothing to centre the patch on ---------------------------

def _group(f):
    m = np.zeros((40, 40), bool)
    m[18:23, 18:23] = True
    win = (slice(20, 60), slice(EDGE_X - 20, EDGE_X + 20))
    return [dict(m=m, f=f, win=win, box=(slice(38, 43), slice(EDGE_X - 2, EDGE_X + 3)), touch=True)]


EDGE_X = t.EDGE


@pytest.mark.parametrize("f", [np.tile(np.arange(40.) * 3 - 500, (40, 1)),      # no pixel near the outline
                               np.full((40, 40), .2)],                          # no direction
                         ids=["no outline pixel", "flat outline"])
def test_a_group_without_a_frame_keeps_the_old_outline(f):
    gr, = C.groups(_group(f))
    zero = np.zeros((160, 2048), F4)
    assert C.fit(gr, zero, np.zeros((160, 2048, 3), F4), zero > 1, t.CUT, 1.0, zero.shape, zero, {}) is None


def test_a_curve_that_cannot_be_painted_leaves_the_own_outline(monkeypatch):
    im, D = tc._scene(tc._curve)

    def outlined(name, fake):
        with monkeypatch.context() as mp:
            mp.setattr(C, name, fake)
            _, _, near, rest, stats = t._peel(im, D, True)
        return stats["edge_outlined"], b"".join(x.tobytes() for x in (*near, *rest))

    assert outlined("paint", lambda *a: False) == outlined("fit", lambda *a, **k: None)


# -- 2: a pixel brighter at full size than the light's peak at 2048 -----------

def test_the_own_outline_stays_in_range_above_2048(monkeypatch):
    k = 5712 / 2048
    im, D = tc._scene(lambda y: t.EDGE + 0 * y)

    def up(a):
        zoom = (k, k) + (1,) * (a.ndim - 2)
        return ndi.zoom(a, zoom, order=1, mode="nearest", grid_mode=True).astype(F4)

    im, D = up(im), up(D)
    y, x = int(80 * k), int((t.EDGE - 1.5) * k)
    im[y - 1:y + 2, x - 1:x + 2] *= 2.2          # a filament: smaller than a 2048 pixel
    monkeypatch.setattr(C, "fit", lambda *a, **k: None)
    edge, _, (P, a, *_), _, stats = t._peel(im, D, True, max(D.shape) / 2048)
    assert edge is not None and stats["edge_outlined"] >= 1
    assert a.min() >= 0 and a.max() <= 1
    assert P.min() >= 0


# -- 3: planes smaller than 2048 px are enlarged once per peel -----------------

def test_a_small_render_enlarges_each_plane_once_per_peel(monkeypatch):
    k = 2000 / 2048
    im, D = tc._scene(tc._curve, lamps=((68, 4.5, 4.5), (80, 4.5, 4.5), (92, 4.5, 4.5)))

    def down(a):
        zoom = (k, k) + (1,) * (a.ndim - 2)
        return ndi.zoom(a, zoom, order=1, mode="nearest", grid_mode=True).astype(F4)

    calls = []
    real, step = L._detection_depth, E.outline_step

    def counted(*args):
        with monkeypatch.context() as mp:
            mp.setattr(L, "_detection_depth", lambda a: calls.append(1) or real(a))
            return step(*args)

    monkeypatch.setattr(E, "outline_step", counted)
    edge, _, _, _, stats = t._peel(down(im), down(D), True, k)
    assert stats["edge_outlined"] >= 1
    assert len(calls) <= 7          # D, three colour planes, the light mask, the near opacity twice


# -- 4: the clean columns are counted on what is left -------------------------

def test_clean_columns_are_counted_after_the_spikes(monkeypatch):
    """With every clean column a spike nothing is left to rest a curve on."""
    im, D = tc._scene(tc._curve)
    real, got = C.fit, []
    monkeypatch.setattr(C, "SPIKE_PX", -1.)
    monkeypatch.setattr(C, "MAX_OFF", 1e9)
    monkeypatch.setattr(C, "MISS_RUN", 1000)        # no trimming by missed columns
    monkeypatch.setattr(C, "fit", lambda *a, **k: got.append(real(*a, **k)))
    t._peel(im, D, True)
    assert got and all(e is None for e in got)
