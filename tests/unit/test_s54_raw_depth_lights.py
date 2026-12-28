"""``edge_lights``: the unfiltered depth votes for a small light the depth filter pulled onto the subject.

Synthetic scenes are 160 x 2048, the detection size: a dark subject left of
``EDGE``, background right of it, one dim compact spot touching the subject and
enough free lights behind. The filtered depth puts the spot itself in front of
the cut; the unfiltered depth has it on the background.
The ``gpu``-marked test runs in ``isummicron-gpu`` with ``ISUMMICRON_REQUIRE_GPU=1``.
"""
from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy import ndimage as ndi

from summicron.depth import estimate
from summicron.render import _edge_lights as E
from summicron.render import _layers as L
from summicron.render import convolve as cv
from summicron.render.api import RenderOptions, render_image
from tests.unit import test_s42_edge_layers as s42
from tests.unit import test_s53_edge_lights as s53
from tests.unit.test_s42_edge_layers import _gpu_ok  # noqa: F401  (fixture)

F4 = np.float32
H, W, EDGE, CUT, THR = s53.H, s53.W, s53.EDGE, s53.CUT, s53.THR
FAR_D, PULLED_D, R, CY = .75, .3, 4.5, 80
X = EDGE + R + 1          # the spot's centre: 1 px clear of the subject


@pytest.fixture(autouse=True)
def _fixed_memory(monkeypatch):
    monkeypatch.setenv("ISUMMICRON_MAX_BYTES", str(13 * 2**30))


def _scene(free=16, peak=.4):
    """``(image, filtered D, unfiltered D, spot pixels)``; the spot is dimmer than
    the company rule's usual minimum and than the bright pass."""
    yy, xx = np.mgrid[:H, :W] + .5
    near = xx < EDGE
    im = np.where(near[..., None], np.asarray(s53.SUB["hair"], F4), s53.BG).astype(F4)
    a = (np.clip(R + .5 - np.hypot(xx - X, yy - CY), 0, 1) * ~near)[..., None]
    im = im * (1 - a) + np.array((peak, peak, peak * .85), F4) * a
    for i in range(free):
        x, y = EDGE + 60 + 22 * (i % 8), 40 + 80 * (i // 8)
        w = np.clip(5 - np.hypot(xx - x, yy - y), 0, 1)[..., None]
        im = im * (1 - w) + np.array((2., 2., 1.7), F4) * w
    spot = ndi.binary_dilation(a[..., 0] > 0, iterations=1) & ~near
    raw = np.where(near, 0, FAR_D).astype(F4)
    D = np.where(spot, PULLED_D, raw).astype(F4)
    return im.astype(F4), D, raw, spot


def _lights(im, D, raw, frac=1.0):
    """``(light, D, Edge)`` of the edge-light step."""
    bw = s53._bright(im)
    light, D2 = L._lights(D, im, bw, frac, [CUT])
    kw = {} if raw is None else {"raw": raw}
    return E.lights(D, im, bw, frac, [CUT], light, D2, s53._anchor(im), .1, **kw)


def _centre(plane, scale=1):
    return plane[CY * scale, int(X * scale)]


def test_a_dim_spot_with_background_raw_depth_becomes_background():
    im, D, raw, _ = _scene()
    assert _centre(im @ L._LUMA) < E.MIN_PEAK
    light, D2, edge = _lights(im, D, raw)
    assert edge is not None and edge.spots == 1
    assert _centre(light) and _centre(edge.mark)
    assert _centre(D2) == pytest.approx(FAR_D)


@pytest.mark.parametrize("case", ["on the subject", "no raw depth"])
def test_the_spot_stays_without_a_background_raw_depth(case):
    im, D, raw, spot = _scene()
    raw = None if case == "no raw depth" else np.where(spot, 0, raw).astype(F4)
    light, D2, edge = _lights(im, D, raw)
    assert edge is None
    assert not _centre(light)
    assert _centre(D2) == pytest.approx(PULLED_D)


def test_the_raw_vote_still_needs_company():
    im, D, raw, _ = _scene(free=8)
    assert _lights(im, D, raw)[2] is None


def test_the_same_spot_is_taken_from_a_larger_render():
    """The decision is made at the detection size, where the raw depth is given."""
    im, D, raw, _ = _scene()
    big_im, big_D = (np.repeat(np.repeat(p, 2, 0), 2, 1) for p in (im, D))
    light, D2, edge = _lights(big_im, big_D, raw, frac=2.0)
    assert edge is not None and edge.spots == 1
    assert edge.mark.shape == (H, W) and edge.full.shape == (2 * H, 2 * W)
    assert _centre(light, 2) and _centre(D2, 2) == pytest.approx(FAR_D)


def _decisions(monkeypatch, engine, edge_lights="auto", raw_on=True):
    """Render through ``render``; return ``(linear, [(spots D, taken mask)])``."""
    im, D, raw, _ = _scene()
    seen = []
    real = E._decide

    def spy(*args, **kwargs):
        out = real(*args, **kwargs)
        seen.append((out[1].copy(), out[2].copy()))
        return out

    monkeypatch.setattr(E, "_decide", spy)
    kw = {"_raw_depth_m": s42._depth(np.asarray(raw, np.float64))} if raw_on else {}
    lin, lines = s42._render(im, D, lens="35", engine=engine, bright_thresh=THR,
                             edge_lights=edge_lights, **kw)
    assert s42._on(lines) == 1
    monkeypatch.setattr(E, "_decide", real)
    return lin, seen


def _same_decision(a, b):
    assert len(a) == len(b) == 1
    np.testing.assert_array_equal(a[0][0], b[0][0])
    np.testing.assert_array_equal(a[0][1], b[0][1])


def test_tiled_and_reference_get_the_same_decision(monkeypatch):
    tiled, a = _decisions(monkeypatch, "tiled")
    _, b = _decisions(monkeypatch, "reference")
    _same_decision(a, b)
    assert a[0][1][CY, int(X)]
    without, c = _decisions(monkeypatch, "tiled", raw_on=False)
    assert not c[0][1].any()
    assert np.abs(tiled - without).max() > 1e-3


@pytest.mark.gpu
def test_gpu_gets_the_same_decision(_gpu_ok, monkeypatch):  # noqa: F811
    _, a = _decisions(monkeypatch, "tiled")
    _, b = _decisions(monkeypatch, "gpu")
    _same_decision(a, b)


def test_off_ignores_the_raw_depth(monkeypatch):
    with_raw, a = _decisions(monkeypatch, "tiled", "off")
    without, b = _decisions(monkeypatch, "tiled", "off", raw_on=False)
    assert not a and not b
    assert with_raw.tobytes() == without.tobytes()


# -- the pipeline ----------------------------------------------------------------

def _passed(monkeypatch, tmp_path, *, lidar=True, **opts):
    """The keywords ``render_image`` hands to ``render``, with a stand-in LiDAR."""
    photo = tmp_path / "grey.png"
    Image.new("RGB", (64, 48), (90, 90, 90)).save(photo)

    def fake(path, target_hw=None, *, depth_guided="off", **kw):
        if not lidar:
            return None
        z = np.full(target_hw, 3.0 if depth_guided == "off" else 2.0, F4)
        z[:, :target_hw[1] // 2] = 1.0
        return z

    monkeypatch.setattr(estimate, "extract_lidar_depth", fake)
    monkeypatch.setattr(cv, "_monocular_depth",
                        lambda image, *a, **k: np.ones(image.shape[:2], F4))
    seen = {}

    class Stop(Exception):
        pass

    def render(*args, **kw):
        seen.update(kw)
        raise Stop

    monkeypatch.setattr(cv, "render", render)
    opts.setdefault("depth_source", "auto")
    with pytest.raises(Stop), contextlib.redirect_stdout(io.StringIO()):
        render_image(RenderOptions(image_path=Path(photo), out_dir=tmp_path, hdr_source="none",
                                   focus_xy=(.25, .5), engine="tiled", **opts),
                     on_progress=lambda _: None)
    return seen


def test_the_pipeline_hands_over_the_unfiltered_depth_at_detection_size(monkeypatch, tmp_path):
    seen = _passed(monkeypatch, tmp_path)
    raw, z = seen["_raw_depth_m"], seen["depth_m"]
    assert raw.shape == (1536, 2048) and z.shape == (48, 64)
    # same units as the filtered depth: diopters from the tapped 1 m, set at the 0.7 m focus
    assert 1 / .7 - 1 / raw[0, -1] == pytest.approx(1 - 1 / 3, abs=1e-5)
    assert 1 / .7 - 1 / z[0, -1] == pytest.approx(1 - 1 / 2, abs=1e-5)


@pytest.mark.parametrize("opts", [
    {"edge_lights": "off"},
    {"edge_layers": "off"},
    {"depth_guided": "off"},
    {"depth_mapping": "linear"},
    {"depth_source": "monocular"},
    {"lidar": False},
])
def test_the_pipeline_hands_over_nothing_otherwise(monkeypatch, tmp_path, opts):
    assert "_raw_depth_m" not in _passed(monkeypatch, tmp_path, **opts)


# -- the outline step ------------------------------------------------------------

def test_a_voted_spot_gets_its_outline_however_dim(monkeypatch):
    """The filtered depth bulges past the subject's edge beside the spot, outside
    it: the outline step takes that background out of the near layer."""
    monkeypatch.setattr(sys.modules[__name__], "X", EDGE + R + .75)   # touching the subject
    im, D, raw, _ = _scene()
    bulge = slice(CY - 12, CY - 8)                                  # just above the spot
    D[bulge, EDGE:EDGE + 2] = PULLED_D
    assert _centre(im @ L._LUMA) < E.OUT_PEAK
    light, D2, edge = _lights(im, D, raw)
    assert edge is not None and edge.voted is not None and edge.voted[CY, int(X)]

    def peel(edge):
        stats: dict = {}
        near, _ = L.peel(D2, im, s53._bright(im), CUT, 1.0, THR, stats, L.CPU, light.copy(), edge)
        return near[1], stats["edge_outlined"]

    a, outlined = peel(edge)
    before, none = peel(edge._replace(voted=None))                  # as a dim spot of the older rules
    assert (outlined, none) == (1, 0)
    assert np.all(a[bulge, EDGE + 1] < before[bulge, EDGE + 1] - .05)
    assert a[CY, EDGE - 3] > .9                                     # the subject keeps its opacity
