"""``edge_lights`` (added in 0.6.1): one measured edge through neighbouring lights.

Synthetic scenes of ``test_s53_edge_lights`` (160 x 2048, subject left of the edge,
cut at +0.4 D), here with a curved edge, a second object, tinted skin and dots.
"""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image
from scipy import ndimage as ndi

from summicron.depth.guided import smooth_lidar_staircase
from summicron.render import _edge_curve as C
from summicron.render import _edge_lights as E
from summicron.render import _layers as L
from tests.unit import test_s53_edge_lights as t

F4 = np.float32
H, W, EDGE, CUT, THR = t.H, t.W, t.EDGE, t.CUT, t.THR
COLOUR = np.array((2., 2., 1.7), F4)
ROWS = slice(56, 105)       # the rows the edge is judged on


def _curve(y):
    """The subject's true edge (column) of the curved scenes."""
    return EDGE - (y - 80.) ** 2 / 160


def _scene(edge, lamps=((80, 4.5, 4.5),), *, paint=None, delta=3, free=16, centre=None):
    """``(image, D)``: skin left of ``edge(y)``, elliptic lamps ``(row, half height,
    half width)`` centred ``centre(half width)`` px beyond it (default 0.4 of the
    half width), the LiDAR edge ``delta`` px outside the real one. ``paint(image, yy, xx)`` adds things."""
    yy, xx = t._grid()
    x0 = edge(yy)
    near = np.clip(x0 - xx + .5, 0, 1)[..., None]
    im = (t.BG + (np.asarray(t.SUB["skin"], F4) - t.BG) * near).astype(F4)
    solid = xx < x0 + delta
    if paint is not None:
        solid = solid | paint(im, yy, xx)
    for cy, ry, rx in lamps:
        r = np.hypot((yy - cy) / ry, (xx - (edge(cy) + (centre(rx) if centre else .4 * rx))) / rx)
        a = np.clip((1 - r) * min(rx, ry) + .5, 0, 1)[..., None]
        im = im * (1 - a) + COLOUR * a
    im = ndi.gaussian_filter(im, (.6, .6, 0))
    im *= (1 + .03 * np.random.default_rng(1).standard_normal((H, W)))[..., None].astype(F4)
    cell = 8 / 3
    z = np.where(solid, t.FOCUS, t.FAR)
    iy = ((np.arange(int(H / cell)) + .5) * cell).astype(int)
    ix = ((np.arange(int(W / cell)) + .5) * cell).astype(int)
    zc = 1 / ndi.gaussian_filter(1 / z[np.ix_(iy, ix)], .8)
    z = np.asarray(Image.fromarray(zc.astype(F4)).resize((W, H), Image.BILINEAR))
    guide = np.clip(np.clip(im @ L._LUMA, 0, 1) ** (1 / 2.2), 0, 1).astype(F4)
    D = (1 / t.FOCUS - 1 / smooth_lidar_staircase(z, guide)).astype(F4)
    for i in range(free):
        x, y = EDGE + 60 + 22 * (i % 8), 40 + 40 * (i // 8)
        w = np.clip(5 - np.hypot(xx - x, yy - y), 0, 1)[..., None]
        im = im * (1 - w) + COLOUR * w
    return im.astype(F4), D


def _position(a, k=1.0):
    """Edge column of a near opacity, row by row, in px at 2048."""
    lo, hi = int((EDGE - 30) * k), int((EDGE + 30) * k)
    y = (np.arange(int(ROWS.start * k), int(ROWS.stop * k)) + .5) / k
    rows = a[int(ROWS.start * k):int(ROWS.start * k) + len(y), lo:hi]
    return y, lo / k + rows.sum(1) / k


# -- 2 and 3: what must not be cut --------------------------------------------

def test_another_object_at_a_corner_is_kept():
    def paper(im, yy, xx):
        m = (yy < 68) & (xx < EDGE + 16)
        im[m] = np.asarray(t.SUB["paper"], F4)
        return m

    im, D = _scene(lambda y: EDGE + 0 * y, paint=paper)
    off = t._peel(im, D, False)[2][1]
    edge, _, near, _, stats = t._peel(im, D, True)
    assert stats["edge_outlined"] == 1
    block = (slice(48, 67), slice(EDGE - 20, EDGE + 14))
    assert not ((off[block] > .5) & (near[1][block] <= .5)).any()     # no pixel of the other object
    assert near[1][60:92, EDGE - 20:EDGE - 2].min() > .9             # no gap at the corner


def test_dim_tinted_skin_beside_the_light_is_not_cut():
    def tint(im, yy, xx):
        m = (yy > 84) & (yy < 100) & (xx < EDGE)
        im[m] *= np.array((.35, .75, .3), F4)
        return np.zeros_like(m)

    im, D = _scene(lambda y: EDGE + 0 * y, paint=tint)
    edge, _, near, _, stats = t._peel(im, D, True)
    assert stats["edge_outlined"] == 1
    _, x = _position(near[1])
    assert (EDGE - x).max() <= 1


# -- 4: the neighbour rule ----------------------------------------------------

def _direct(im, D, a_near, mark):
    """``outline_step`` on hand-made planes; returns ``(count, [P, a, df, bg, wb])``."""
    planes = [im.copy(), a_near.copy(), D.copy(), im.copy(), np.zeros(D.shape, F4)]
    edge = E.Edge(mark, mark, 1, t._anchor(im), .1)
    n = E.outline_step(D, im, t._bright(im), CUT, 1.0, THR, mark.copy(), edge, *planes)
    return n, planes


@pytest.mark.parametrize("off", [0, 3])
def test_the_neighbour_rule_acts_only_where_near_layer_and_edge_disagree(off):
    im, D = _scene(lambda y: EDGE + 0 * y, lamps=())
    yy, xx = t._grid()
    lamp = np.clip(4.5 - np.hypot(xx - (EDGE + 9), yy - 80), 0, 1)[..., None]
    im = (im * (1 - lamp) + COLOUR * lamp).astype(F4)
    mark = np.hypot(xx - (EDGE + 9), yy - 80) < 4.2
    wrong = (yy > 74) & (yy < 86)
    a_near = np.where(wrong, xx < EDGE + off, xx < EDGE).astype(F4)
    n, planes = _direct(im, D, a_near, mark)
    if not off:
        assert n == 0
        for got, want in zip(planes, (im, a_near, D, im, np.zeros(D.shape, F4))):
            assert got.tobytes() == want.tobytes()
    else:
        assert n == 1
        x = planes[1][75:85, EDGE - 30:EDGE + 6].sum(1) - 30      # px outside the true edge
        assert np.abs(x).max() <= 1


# -- 5 and 8: a failed gate leaves today's outline ----------------------------

def _outlined(monkeypatch, im, D, curve=True):
    """Bytes of everything ``peel`` returns; ``curve`` False: today's outline."""
    with monkeypatch.context() as mp:
        if not curve:
            mp.setattr(C, "fit", lambda *a, **k: None)
        _, _, near, rest, _ = t._peel(im, D, True)
    return b"".join(x.tobytes() for x in (*near, *rest))


GATES = {"length": ("LONG", .5), "colour": ("MIN_SEP", 10.), "clean columns": ("SIDE_COLS", 1000),
         "median miss": ("MAX_OFF", -1.)}


@pytest.mark.parametrize("gate", list(GATES))
def test_a_failed_gate_keeps_todays_outline(monkeypatch, gate):
    im, D = _scene(_curve)
    today = _outlined(monkeypatch, im, D, curve=False)
    assert _outlined(monkeypatch, im, D) != today
    monkeypatch.setattr(C, *GATES[gate])
    assert _outlined(monkeypatch, im, D) == today


def test_a_cut_that_does_not_run_along_the_edge_keeps_todays_outline(monkeypatch):
    """The near-layer gate: no near layer 3 to 6 px inside the curve under the light."""
    im, D = _scene(lambda y: EDGE + 0 * y)
    bw = t._bright(im)
    light, D2 = L._lights(D, im, bw, 1.0, [CUT])
    light, D2, edge = E.lights(D, im, bw, 1.0, [CUT], light, D2, t._anchor(im), .1)
    near = L.peel(D2, im, bw, CUT, 1.0, THR, {}, L.CPU, light.copy())[0][1]
    hole = near.copy()
    hole[74:87, EDGE - 9:EDGE] = 0

    def outlined(a_near):
        planes = [im.copy(), a_near.copy(), D2.copy(), im.copy(), np.zeros(D.shape, F4)]
        n = E.outline_step(D2, im, bw, CUT, 1.0, THR, light.copy(), edge, *planes)
        return n, b"".join(p.tobytes() for p in planes)

    curve_hole, curve_whole = outlined(hole), outlined(near)
    monkeypatch.setattr(C, "fit", lambda *a, **k: None)
    assert curve_hole == outlined(hole)
    assert curve_whole != outlined(near)      # with the near layer there, the curve is used


def test_a_strand_keeps_todays_outline(monkeypatch):
    im, D = _scene(_curve, lamps=((80, 14, 3.5),))
    edge = t._peel(im, D, True)[0]
    assert edge.spots == 1
    assert _outlined(monkeypatch, im, D) == _outlined(monkeypatch, im, D, curve=False)


# -- 6 ------------------------------------------------------------------------

def test_without_a_taken_light_the_outline_step_is_not_called(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("outline_step ran without a taken light")

    monkeypatch.setattr(E, "outline_step", boom)
    im, D = _scene(_curve, free=15)
    assert t._peel(im, D, True)[0] is None


# -- 7: a dot is no edge, a bend is -------------------------------------------

def _fitted_column(rows_wide):
    """Column of the fitted curve at the middle of a 3 px bulge ``rows_wide`` rows long."""
    def bulge(im, yy, xx):
        m = (yy > 92) & (yy < 92 + rows_wide) & (xx >= EDGE) & (xx < EDGE + 3)
        im[m] = np.asarray(t.SUB["skin"], F4)
        return m

    im, D = _scene(lambda y: EDGE + 0 * y, paint=bulge)
    bw = t._bright(im)
    light, D2 = L._lights(D, im, bw, 1.0, [CUT])
    light, D2, edge = E.lights(D, im, bw, 1.0, [CUT], light, D2, t._anchor(im), .1)
    a_near = L.peel(D2, im, bw, CUT, 1.0, THR, {}, L.CPU, light.copy())[0][1]
    gr, = C.groups(E._judge(D2, im, CUT, 1.0, light, edge, {}))
    e = C.fit(gr, D2, im, light, CUT, 1.0, edge.mark.shape, a_near, {})
    assert e is not None
    y = e["c"][0] + e["h"] * e["o"][0] + e["u"] * e["t"][0]
    x = e["c"][1] + e["h"] * e["o"][1] + e["u"] * e["t"][1]
    order = np.argsort(y)
    return float(np.interp(92 + rows_wide / 2, y[order], x[order]))


def test_a_dot_does_not_bend_the_curve_and_a_bend_does():
    assert abs(_fitted_column(4) - EDGE) <= .5
    assert _fitted_column(10) - EDGE >= 1.5
