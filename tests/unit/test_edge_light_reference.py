"""A pinned render with lights on the subject's edge (``edge_lights``).

The pinned photo renders have no such light, so a change to the edge-light code
could pass them all. This scene is built in code: 384 x 2048 (the size at which
the edge-light decisions are made), a subject in two blocks: a dark one ending
mid-picture and a skin-coloured one starting near the right side of the frame.

* two bright lights on each of those two edges. On each edge the one partly
  behind the subject is taken by the edge-light step; the one just touching is
  already a background light to the ordinary rule;
* one dim light on the dark block's other edge, which the filtered depth puts in
  front and only the unfiltered depth puts in the background;
* grids of bright background lights, so each light on an edge has company.

The md5 is of the linear output of the exact engine. If it moves, look at the
picture before pinning the new value.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy import ndimage as ndi

from summicron.depth.guided import smooth_lidar_staircase
from summicron.render import _edge_lights as E
from summicron.render import _layers as L
from summicron.render import convolve as cv
from summicron.render._artifacts import default_tensor_path
from summicron.render._bench import G1_IMAGE

# Linear output of the scene below.
EDGE_LIGHT_MD5 = "09e811497838c9e7ab7629c8fe6f5392"

ROOT = Path(__file__).resolve().parents[2]
F4 = np.float32
H, W = 384, 2048
FOCUS = .63                             # metres
FAR = 1 / (1 / FOCUS - .75)             # background: 0.75 diopters behind
RENDER_FOCUS = .7                       # ``render`` reads depth relative to this
THRESHOLD = 1.32                        # bright pass
SKIN = (.42, .27, .19)
HAIR = (.012, .010, .009)
BACKGROUND = (.045, .06, .03)
LIGHT = (2., 2., 1.7)
R = 4.5                                 # radius of a light on an edge
# (x, y) of the bright lights on the subject edges at x = 1000 and x = 1800
PARTLY_HIDDEN = ((1000 + .4 * R, .3 * H), (1800 - .4 * R, .25 * H))
TOUCHING = ((1000 + R, .7 * H), (1800 - R, .8 * H))
DIM_LIGHT = (300 - R - 3, .5 * H)       # 3 px clear of the subject edge at x = 300
DIM_PEAK = .45
PULLED_D, BEHIND_D = .3, .75            # the dim light's depth: filtered, unfiltered


def _scene():
    """``(linear image, filtered D, unfiltered D)``; D is signed diopters, > 0 behind."""
    yy, xx = np.mgrid[:H, :W] + .5
    near = ((xx > 300) & (xx < 1000)) | (xx > 1800)

    def disc(cx, cy, r=R):
        return np.clip(r + .5 - np.hypot(xx - cx, yy - cy), 0, 1)

    def add(im, alpha, colour):
        a = alpha[..., None]
        return im * (1 - a) + np.array(colour, F4) * a

    subject = np.where(xx[..., None] < 1400, np.array(HAIR, F4), np.array(SKIN, F4))
    im = np.where(near[..., None], subject, np.array(BACKGROUND, F4)).astype(F4)
    for cx, cy in PARTLY_HIDDEN + TOUCHING:
        im = add(im, disc(cx, cy) * ~near, LIGHT)
    dim = disc(*DIM_LIGHT) * ~near
    im = add(im, dim, (DIM_PEAK, DIM_PEAK, DIM_PEAK * .85))
    im = ndi.gaussian_filter(im, (.6, .6, 0))
    im *= (1 + .03 * np.random.default_rng(1).standard_normal((H, W)))[..., None].astype(F4)

    # depth as a phone measures it: a coarse grid, blurred, its edge 3 px outside the
    # subject's, then smoothed with the image as a guide
    z = np.where(ndi.binary_dilation(near, iterations=3), FOCUS, FAR)
    cell = 8 / 3
    iy = ((np.arange(int(H / cell)) + .5) * cell).astype(int)
    ix = ((np.arange(int(W / cell)) + .5) * cell).astype(int)
    zc = 1 / ndi.gaussian_filter(1 / z[np.ix_(iy, ix)], .8)
    z = np.asarray(Image.fromarray(zc.astype(F4)).resize((W, H), Image.BILINEAR))
    guide = np.clip(np.clip(im @ L._LUMA, 0, 1) ** (1 / 2.2), 0, 1).astype(F4)
    D = (1 / FOCUS - 1 / smooth_lidar_staircase(z, guide)).astype(F4)

    spot = (dim > 0) & ~near
    raw = D.copy()
    raw[spot] = BEHIND_D
    D[spot] = PULLED_D

    # company: bright background lights well clear of the subject
    grids = (range(70, 207, 34), range(1060, 1741, 34))
    for x in (x for grid in grids for x in grid):
        for y in range(30, H - 20, 40):
            im = add(im, np.clip(5 - np.hypot(xx - x, yy - y), 0, 1), LIGHT)
    return im.astype(F4), D, raw


def _metres(D):
    return (1.0 / (1.0 / RENDER_FOCUS - np.asarray(D, np.float64))).astype(F4)


def _render(edge_lights="auto"):
    """``(linear output, progress lines, the edge-light result)`` on the exact engine,
    35 mm lens."""
    im, D, raw = _scene()
    taken, lines = [], []
    real = E.lights

    def spy(*args, **kwargs):
        out = real(*args, **kwargs)
        taken.append(out[2])
        return out

    with pytest.MonkeyPatch.context() as mp, contextlib.redirect_stdout(io.StringIO()):
        mp.setattr(E, "lights", spy)
        _, lin = cv.render(
            im, cv.load_tensor(default_tensor_path("35")), depth_m=_metres(D),
            _raw_depth_m=_metres(raw), engine="reference", hdr_source="macos",
            back_blend="tent", box_parity="odd", wedge_blend="linear",
            front_focus=True, front_mask=D < 0, bright_thresh=THRESHOLD,
            bright_stamp_gain=2.0, back_halo="auto", edge_layers="auto",
            edge_lights=edge_lights, on_progress=lambda s: lines.append(str(s)))
    return lin, lines, taken


@pytest.mark.slow
@pytest.mark.pin
def test_edge_light_render_md5(monkeypatch):
    if sys.platform != "darwin" or not (ROOT / G1_IMAGE).is_file():
        pytest.skip("md5 pin: kept in the development tree, on macOS")
    monkeypatch.setenv("ISUMMICRON_MAX_BYTES", str(13 * 2**30))

    lin, lines, taken = _render()

    assert sum(x.startswith("render: edge_layers on") for x in lines) == 1, lines
    # the scene still does what it is for: the partly hidden lights and the dim one taken
    assert len(taken) == 1 and taken[0] is not None, "no light on an edge was taken"
    edge = taken[0]
    assert edge.spots == 3
    assert edge.voted is not None and ndi.label(edge.voted, np.ones((3, 3)))[1] == 1
    for x, y in PARTLY_HIDDEN:
        assert edge.mark[int(y), int(x)] and not edge.voted[int(y), int(x)]
    assert edge.voted[int(DIM_LIGHT[1]), int(DIM_LIGHT[0])]

    got = hashlib.md5(lin.tobytes()).hexdigest()
    assert got == EDGE_LIGHT_MD5, f"linear output md5 {got} != {EDGE_LIGHT_MD5}"
