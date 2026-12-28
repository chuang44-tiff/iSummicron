"""``edge_lights`` (0.6.1): a background light on the subject's edge becomes its disc.

Synthetic scenes are 160 x 2048 (so the detection size is the render's size):
subject left of ``E``, background right of it, cut at +0.4 D.
The ``gpu``-marked test runs in ``isummicron-gpu`` with ``ISUMMICRON_REQUIRE_GPU=1``.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import itertools
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy import ndimage as ndi

from summicron.depth.guided import smooth_lidar_staircase
from summicron.render import _edge_lights as E
from summicron.render import _layers as L
from summicron.render import convolve as cv
from summicron.render.api import RenderOptions, render_image
from tests.fixtures import tolerance
from tests.unit import test_s42_edge_layers as s42
from tests.unit.test_s42_edge_layers import _gpu_ok  # noqa: F401  (fixture)

F4 = np.float32
H, W = 160, 2048
EDGE = 1000             # the subject's edge (column)
FOCUS = .63             # metres
FAR = 1 / (1 / FOCUS - .75)
CUT = .4
THR = 1.32
SUB = {"skin": (.42, .27, .19), "hair": (.012, .010, .009), "paper": (.80, .72, .66)}
BG = np.array((.045, .06, .03), F4)
KITCHEN = s42.KITCHEN


def _grid():
    yy, xx = np.mgrid[:H, :W] + .5
    return yy, xx


def _scene(sub, kind, g, amp, delta, free=0):
    """``(image, D, light mask, near side)``. ``delta``: the LiDAR edge this far outside
    the real edge (px); ``free``: background lights well clear of the subject."""
    yy, xx = _grid()
    s = np.asarray(SUB[sub], F4)
    near = xx < EDGE
    cy, r = 80, 4.5
    im = np.where(near[..., None], s, BG).astype(F4)

    def disc(cx):
        return np.clip(r + .5 - np.hypot(xx - cx, yy - cy), 0, 1)

    colour = np.array((1., 1., .85), F4) * amp
    if kind == "outside":
        a = disc(EDGE + g + r) * ~near
    elif kind == "cut":                             # g = hidden share of the width
        a = disc(EDGE + r - 2 * r * g) * ~near
    elif kind == "inside":
        a = disc(EDGE - g - r) * near
    elif kind == "strand":
        a = np.clip(1.5 - abs((yy - cy) - (xx - EDGE) * .3), 0, 1) * ((xx > EDGE - 20) & (xx < EDGE + g))
    elif kind == "collar":
        a = ((xx > EDGE - g) & near).astype(F4)
    elif kind == "corner":
        a = ((abs(yy - cy) < 6) & (xx > EDGE - 12) & near).astype(F4)
    elif kind == "gap":
        gap = abs(xx - (EDGE - 30)) < 6
        im[gap] = BG
        a = disc(EDGE - 30) * gap
    elif kind == "earring":                         # a near object hanging over the background
        a = disc(EDGE + g)
    im = im * (1 - a[..., None]) + colour * a[..., None]
    im = ndi.gaussian_filter(im, (.6, .6, 0))
    im *= (1 + .03 * np.random.default_rng(1).standard_normal((H, W)))[..., None].astype(F4)
    cell = 8 / 3                                    # the LiDAR grid, blurred, in metres
    z = np.where(xx < EDGE + delta, FOCUS, FAR)
    iy = ((np.arange(int(H / cell)) + .5) * cell).astype(int)
    ix = ((np.arange(int(W / cell)) + .5) * cell).astype(int)
    zc = 1 / ndi.gaussian_filter(1 / z[np.ix_(iy, ix)], .8)
    z = np.asarray(Image.fromarray(zc.astype(F4)).resize((W, H), Image.BILINEAR))
    guide = np.clip(np.clip(im @ L._LUMA, 0, 1) ** (1 / 2.2), 0, 1).astype(F4)
    D = (1 / FOCUS - 1 / smooth_lidar_staircase(z, guide)).astype(F4)
    for i in range(free):
        x, y = EDGE + 60 + 22 * (i % 8), 40 + 40 * (i // 8)
        w = np.clip(5 - np.hypot(xx - x, yy - y), 0, 1)[..., None]
        im = im * (1 - w) + np.array((2., 2., 1.7), F4) * w
    return im.astype(F4), D, a > .5, near


def _bright(im):
    lum = im @ L._LUMA
    return np.clip((lum - THR) / .3 + .2, 0, 1).astype(F4) * (lum > THR)


def _anchor(im):
    stats: dict = {}
    cv._compute_region_aware_bright_weight(im @ L._LUMA, THR, 31, .1, 99.0, stats=stats)
    return stats["anchor"]


def _peel(im, D, edge_lights, frac=1.0):
    """``(edge, light mask, peel's near tuple, peel's rest tuple, stats)`` at ``CUT``."""
    bw = _bright(im)
    light, D2 = L._lights(D, im, bw, frac, [CUT])
    edge = None
    if edge_lights:
        light, D2, edge = E.lights(D, im, bw, frac, [CUT], light, D2, _anchor(im), .1)
    stats: dict = {}
    seen = light.copy()
    near, rest = L.peel(D2, im, bw, CUT, frac, THR, stats, L.CPU, light.copy(), edge)
    return edge, seen, near, rest, stats


# -- options ------------------------------------------------------------------

def test_option_default_and_validation():
    assert RenderOptions(image_path=Path("x.heic")).edge_lights == "auto"
    for bad in ("on", "Auto", True, None):
        with pytest.raises(ValueError, match="edge_lights must be 'off' or 'auto'"):
            RenderOptions(image_path=Path("x.heic"), edge_lights=bad)
        with pytest.raises(ValueError, match="edge_lights must be 'off' or 'auto'"):
            s42._render(s42._noise(), s42._step_D(), edge_lights=bad)


def test_render_default_is_off():
    import inspect

    assert inspect.signature(cv.render).parameters["edge_lights"].default == "off"


def test_the_anchor_is_reported_and_the_weight_unchanged():
    im = _scene("skin", "outside", 0, 2., 0, free=16)[0]
    lum = im @ L._LUMA
    stats: dict = {}
    w = cv._compute_region_aware_bright_weight(lum, THR, 31, .1, 99.0, stats=stats)
    assert w.tobytes() == cv._compute_region_aware_bright_weight(lum, THR, 31, .1, 99.0).tobytes()
    free = E._free_weight(lum, ndi.grey_opening(lum, size=31), THR, stats["anchor"], .1)
    np.testing.assert_allclose(free, w, atol=2e-6)


# -- the company rule --------------------------------------------------------

@pytest.mark.parametrize("free", [15, 16])
def test_company_is_counted_exactly(free):
    im, D, m, _ = _scene("skin", "cut", .3, 2., 3, free=free)
    off = _peel(im, D, False)
    edge, light, near, rest, stats = _peel(im, D, True)
    if free == 15:
        assert edge is None
        for x, y in zip((*off[2], *off[3]), (*near, *rest)):
            assert x.tobytes() == y.tobytes()
        assert light.tobytes() == off[1].tobytes()
        assert "edge_outlined" not in stats
    else:
        assert edge.spots == 1 and stats["edge_outlined"] == 1
        assert np.abs(near[1] - off[2][1])[m].max() > .1


# kind, g: the near-side scenes of the two tables, and the real lights
NEAR_CASES = {"earring": (("earring", 0), ("earring", 3)),
              "inside": (("inside", 1), ("inside", 2), ("inside", 3), ("inside", 5)),
              "strand": (("strand", 10), ("strand", 30)),
              "collar/corner": (("collar", 3), ("collar", 6), ("corner", 0))}
FAR_CASES = {"outside": (("outside", 0), ("outside", 2), ("outside", 5)),
             "cut": (("cut", .3), ("cut", .5), ("cut", .7))}
SHIFTED = {"inside": (("inside", 1), ("inside", 2), ("inside", 3), ("inside", 5), ("inside", 8)),
           "strand": (("strand", 10),), "corner": (("corner", 0),)}
# wrong scenes allowed with 16 or more free lights: the last column of the table
LIMIT = {"earring": 15, "inside": 0, "strand": 2, "collar/corner": 0, "outside": 15, "cut": 28}
LIMIT_SHIFTED = {"inside": 6, "strand": 2, "corner": 3}
# the real lights must keep moving: at least this many scenes with 16 free lights
AT_LEAST = {"outside": 15, "cut": 28}


def _changed(cases, offsets, free, amps=(2., 1.), subjects=tuple(SUB)):
    """``(scenes whose mean near opacity on the light moved > 0.1, scenes, taken scenes)``."""
    n = total = taken = 0
    for (kind, g), sub, amp, delta in itertools.product(cases, subjects, amps, offsets):
        im, D, m, _ = _scene(sub, kind, g, amp, delta, free=free)
        a0 = _peel(im, D, False)[2][1]
        edge, _, near, _, _ = _peel(im, D, True)
        total += 1
        taken += edge is not None
        n += abs(float(a0[m].mean()) - float(near[1][m].mean())) > .1
    return n, total, taken


def test_company_rule_on_a_sample_of_the_scenes():
    """A part of the full grid below: nothing with 15 free lights; with 16 no
    highlight inside the subject moves and real lights do."""
    near = NEAR_CASES["earring"] + NEAR_CASES["inside"][:2] + NEAR_CASES["collar/corner"]
    kw = dict(amps=(2.,), subjects=("skin",))
    assert _changed(near + FAR_CASES["cut"], (0,), 15, **kw)[::2] == (0, 0)
    assert _changed(NEAR_CASES["inside"] + NEAR_CASES["collar/corner"], (0,), 16, **kw)[0] == 0
    n, _, taken = _changed(FAR_CASES["cut"], (0, 3), 16, **kw)
    assert n > 0 and taken > 0


@pytest.mark.slow
@pytest.mark.parametrize("name", list(LIMIT))
@pytest.mark.parametrize("free", [15, 16])
def test_company_rule_on_every_scene(name, free):
    n, total, taken = _changed({**NEAR_CASES, **FAR_CASES}[name], (-3, 0, 3, 6), free)
    print(f"{name}, {free} free lights: {n}/{total} changed, {taken} taken")
    assert n <= (LIMIT[name] if free == 16 else 0)
    if free == 16:
        assert n >= AT_LEAST.get(name, 0)


@pytest.mark.slow
@pytest.mark.parametrize("name", list(LIMIT_SHIFTED))
@pytest.mark.parametrize("free", [15, 16])
def test_company_rule_with_the_lidar_edge_inside(name, free):
    n, total, taken = _changed(SHIFTED[name], (-9, -6), free)
    print(f"{name}, {free} free lights, edge 6 to 9 px inside: {n}/{total} changed, {taken} taken")
    assert n <= (LIMIT_SHIFTED[name] if free == 16 else 0)


# -- two spots 1 px apart ----------------------------------------------------

def test_spots_one_px_apart_are_outlined_one_by_one():
    im, D, _, _ = _scene("skin", "outside", 0, 2., 0)
    yy, xx = _grid()
    a = sum(np.clip(3.5 - np.hypot(xx - (EDGE + 3), yy - cy), 0, 1) for cy in (76.5, 84.5))
    a = np.minimum(a, 1)[..., None].astype(F4)
    im = im * (1 - a) + 2 * a
    mark = (np.hypot(xx - (EDGE + 3), yy - 76.5) < 3.2) | (np.hypot(xx - (EDGE + 3), yy - 84.5) < 3.2)
    assert ndi.label(mark, np.ones((3, 3)))[1] == 2
    assert ndi.label(ndi.binary_dilation(mark, np.ones((3, 3))), np.ones((3, 3)))[1] == 1
    h, w = D.shape
    P, a_near, bg = im.copy(), (xx < EDGE).astype(F4), im.copy()
    df, wb = D.copy(), np.zeros((h, w), F4)
    edge = E.Edge(mark, mark, 2, 1.0, .1)
    done = E.outline_step(D, im, _bright(im), CUT, 1.0, THR, mark.copy(), edge, P, a_near, df, bg, wb)
    assert done == 2


# -- the same scene at a larger size -----------------------------------------

@pytest.mark.parametrize("g", [.3, .5])
def test_the_outline_is_the_same_at_full_size(g):
    im, D, _, _ = _scene("skin", "cut", g, 2., 3, free=16)
    k = 5712 / 2048

    def up(a):
        return ndi.zoom(a, (k, k) + (1,) * (a.ndim - 2), order=1, mode="nearest", grid_mode=True).astype(F4)

    imf, Df = up(im), up(D)
    frac = max(Df.shape) / 2048
    edge, _, near, _, stats = _peel(im, D, True)
    edge_f, _, near_f, _, stats_f = _peel(imf, Df, True, frac)
    assert edge.spots == edge_f.spots == 1
    assert stats["edge_outlined"] == stats_f["edge_outlined"] == 1
    small = L._detection_depth(near_f[1])
    win = (slice(60, 101), slice(EDGE - 30, EDGE + 30))
    # the near opacity's 0.5 crossing, row by row
    x, xf = ((a[win] > .5).sum(1) for a in (near[1], small))
    assert np.abs(x - xf).max() <= 1


# -- through render() ---------------------------------------------------------

def _lit_scene():
    im, D, _, _ = _scene("skin", "cut", .3, 2., 3, free=16)
    return im, D


def _render_lit(monkeypatch, engine, edge_lights="auto"):
    im, D = _lit_scene()
    taken = []
    real = E.lights

    def spy(*args, **kwargs):
        out = real(*args, **kwargs)
        taken.append(0 if out[2] is None else out[2].spots)
        return out

    monkeypatch.setattr(E, "lights", spy)
    lin, lines = s42._render(im, D, lens="35", engine=engine, bright_thresh=THR,
                             edge_lights=edge_lights)
    assert s42._on(lines) == 1
    if edge_lights == "auto":
        assert taken and taken[0] >= 1
    else:
        assert not taken
    return lin, lines


def test_off_never_runs_the_new_code(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("edge_lights code ran with the switch off")

    for name in ("lights", "light_hole", "outline_step"):
        monkeypatch.setattr(E, name, boom)
    im, D = _lit_scene()
    off, _ = s42._render(im, D, lens="35", bright_thresh=THR, edge_lights="off")
    default, _ = s42._render(im, D, lens="35", bright_thresh=THR)
    assert off.tobytes() == default.tobytes()


def test_auto_changes_the_picture_only_with_a_taken_light(monkeypatch):
    off, off_lines = _render_lit(monkeypatch, "tiled", "off")
    auto, lines = _render_lit(monkeypatch, "tiled")
    assert lines == off_lines
    assert np.abs(auto - off).max() > .01
    plain = s42._noise(), s42._step_D()
    a, _ = s42._render(*plain, edge_lights="auto")
    b, _ = s42._render(*plain, edge_lights="off")
    assert a.tobytes() == b.tobytes()


def test_tiled_matches_reference_on_a_taken_light(monkeypatch):
    ref, _ = _render_lit(monkeypatch, "reference")
    got, _ = _render_lit(monkeypatch, "tiled")
    tol = tolerance.evaluate(ref, got, "B", tolerance.to_u8(ref), tolerance.to_u8(got))
    assert tol["ok"], tolerance.summary(tol)


@pytest.mark.gpu
def test_gpu_matches_reference_on_a_taken_light(_gpu_ok, monkeypatch):  # noqa: F811
    ref, _ = _render_lit(monkeypatch, "reference")
    got, _ = _render_lit(monkeypatch, "gpu")
    s42._tier_c(ref, got)


@pytest.mark.parametrize("opts,passed", [({}, "auto"), ({"edge_lights": "off"}, None)])
def test_the_pipeline_passes_the_switch_to_render(monkeypatch, tmp_path, opts, passed):
    photo = tmp_path / "grey.png"          # synthetic, so that public CI runs this too
    Image.new("RGB", (64, 48), (90, 90, 90)).save(photo)
    monkeypatch.setattr(cv, "_monocular_depth",
                        lambda image, *a, **k: np.zeros(image.shape[:2], F4))
    seen = {}

    class Stop(Exception):
        pass

    def fake(*args, **kw):
        seen.update(kw)
        raise Stop

    monkeypatch.setattr(cv, "render", fake)
    with pytest.raises(Stop), contextlib.redirect_stdout(io.StringIO()):
        render_image(RenderOptions(image_path=photo, out_dir=tmp_path, hdr_source="none",
                                   focus_xy=(.5, .5), engine="tiled", **opts),
                     on_progress=lambda _: None)
    assert seen.get("edge_lights") == passed


# -- the kitchen photo has no taken light ------------------------------------

@pytest.mark.slow
@pytest.mark.parametrize("downres", [2048, None])
@pytest.mark.parametrize("focus", [(.40, .39), (.90, .60)])
def test_kitchen_auto_is_identical_to_off(monkeypatch, tmp_path, focus, downres):
    if not KITCHEN.is_file():
        pytest.skip("kitchen image absent")
    monkeypatch.setenv("ISUMMICRON_MAX_BYTES", str(13 * 2**30))
    taken = []
    real = E.lights

    def spy(*args, **kwargs):
        out = real(*args, **kwargs)
        taken.append(out[2])
        return out

    monkeypatch.setattr(E, "lights", spy)
    digest = {}
    for mode in ("off", "auto"):
        with contextlib.redirect_stdout(io.StringIO()):
            res = render_image(RenderOptions(
                image_path=KITCHEN, downres=downres, focus_xy=focus, engine="tiled", out_dir=tmp_path,
                edge_lights=mode, save=False, return_linear=True), on_progress=lambda _: None)
        digest[mode] = hashlib.md5(res.output_linear.tobytes()).hexdigest()
    assert taken == [None]                      # the detectors ran and took nothing
    assert digest["auto"] == digest["off"]


# -- memory -------------------------------------------------------------------

@pytest.mark.parametrize("engine", ["tiled", "gpu", "reference"])
def test_the_edge_lights_need_no_memory_term_and_full_size_is_admitted(monkeypatch, engine):
    kw = dict(kernel_size=183, front_kernel_size=251, engine=engine, edge_layers=True)
    cv._memory_guard(5712, 4284, 11, **kw, wedge_blend=True)        # the default budget admits it
    want = cv._estimate_peak_bytes(5712, 4284, 11, **kw) + (0 if engine == "reference" else cv._EDGE_LAYERS_BLEND)
    monkeypatch.setattr(cv, "_budget_bytes", lambda: 2**30)
    with pytest.raises(cv.MemoryBudgetError) as refused:
        cv._memory_guard(5712, 4284, 11, **kw, wedge_blend=True)
    assert refused.value.estimated_bytes == want
