"""s42 (0.6.0) ``edge_layers``: depth-ordered edge layers on the tiled, gpu and reference engines.

Small synthetic scenes; the render-based tests zoom the real petzval85 kernels down.
The ``gpu``-marked tests run in ``isummicron-gpu`` with ``ISUMMICRON_REQUIRE_GPU=1``.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import os
import re
import threading
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

from summicron.render import _layers
from summicron.render import convolve as cv
from summicron.render._resolve import BACK_HALO_NOTE_ON, BACK_HALO_NOTE_STRONG
from summicron.render.api import CancelledError, RenderOptions
from tests.fixtures import halo_truth as ht
from tests.fixtures import tolerance

LINE = "render: edge_layers on"
KITCHEN = Path(__file__).resolve().parents[2] / "iphoneImage" / "Demo_input.HEIC"
needs_kitchen = pytest.mark.skipif(not KITCHEN.is_file(), reason="kitchen image absent")
H, W = 576, 768
ANCHOR_D = 0.7          # ``render`` reads depth relative to the tensor's 0.7 m focus node


@lru_cache(maxsize=None)
def _tensor(lens="petzval85"):
    return ht.tensor(lens)


def _depth(D):
    """Equivalent depth for signed diopters ``D`` (> 0 behind the focus)."""
    return (1.0 / (1.0 / ANCHOR_D - D)).astype(np.float32)


def _noise(shape=(H, W), seed=11):
    return np.random.default_rng(seed).uniform(0.05, 0.9, (*shape, 3)).astype(np.float32)


def _step_D():
    """In-focus block over a 1.0 D wall."""
    D = np.full((H, W), 1.0)
    D[144:, 192:576] = 0.0
    return D


def _render(img, D, *, lens="petzval85", edge_layers="auto", back_halo="auto", engine="tiled",
            bright_thresh=1.0, **kw):
    lines = []
    D = np.asarray(D, np.float64)
    kw.setdefault("bright_stamp_gain", 2.0)
    kw.setdefault("box_parity", "odd")
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, lin = cv.render(img, _tensor(lens), depth_m=_depth(D), back_blend="tent", hdr_source="macos",
                           engine=engine, front_focus=True, front_mask=D < 0, back_halo=back_halo,
                           edge_layers=edge_layers, bright_thresh=bright_thresh,
                           on_progress=lambda s: lines.append(str(s)), **kw)
    return lin, lines


def _on(lines):
    return sum(line.startswith(LINE) for line in lines)


# -- options ------------------------------------------------------------------

def test_option_default_and_validation():
    assert RenderOptions(image_path=Path("x.heic")).edge_layers == "auto"
    for bad in ("On", "Auto", True, None):
        with pytest.raises(ValueError, match="edge_layers must be 'off', 'on' or 'auto'"):
            RenderOptions(image_path=Path("x.heic"), edge_layers=bad)
        with pytest.raises(ValueError, match="edge_layers must be 'off', 'on' or 'auto'"):
            _render(_noise(), _step_D(), edge_layers=bad)


def test_render_default_is_off():
    import inspect

    assert inspect.signature(cv.render).parameters["edge_layers"].default == "off"


# -- when "auto" acts ---------------------------------------------------------

@pytest.mark.parametrize("lens", ["35", "50", "petzval35", "petzval85"])
def test_auto_acts_on_every_lens_and_replaces_the_halo_fix(lens):
    img = _noise()
    off, off_lines = _render(img, _step_D(), lens=lens, edge_layers="off")
    auto, lines = _render(img, _step_D(), lens=lens)
    assert _on(lines) == 1 and not [x for x in lines if "back_halo" in x]
    halo = BACK_HALO_NOTE_STRONG if lens == "petzval85" else BACK_HALO_NOTE_ON
    assert off_lines.count(halo) == 1 and _on(off_lines) == 0
    assert np.abs(auto - off).max() > 0.01


@pytest.mark.parametrize("kw", [
    {"back_halo": "off"}, {"back_halo": "on"}, {"box_parity": "legacy"},
    {"bright_stamp_gain": None}, {"occlusion_compositing": "on"},
    {"back_halo": "off", "lens": "35"}, {"back_halo": "on", "lens": "35"},
])
def test_auto_is_inactive_and_identical_to_off(kw):
    img = _noise()
    off, off_lines = _render(img, _step_D(), edge_layers="off", **kw)
    auto, lines = _render(img, _step_D(), **kw)
    assert auto.tobytes() == off.tobytes()
    note = [x for x in lines if x.startswith("note: edge_layers")]
    if kw == {"box_parity": "legacy"}:
        assert note == ["note: edge_layers auto -> off (layers need box_parity='odd')"]
    elif kw == {"bright_stamp_gain": None}:
        assert note == ["note: edge_layers auto -> off (layers need the l1 bright stamp, not peak)"]
    else:
        assert not note
    assert [x for x in lines if x not in note] == off_lines


@pytest.mark.parametrize("lens", ["35", "petzval85"])
@pytest.mark.parametrize("name", ["no-step", "ramp", "front-ramp"])
def test_scene_without_a_step_is_byte_identical_to_off(name, lens):
    D = {"no-step": np.full((H, W), 0.6),
         "ramp": np.tile(np.linspace(0.0, 1.2, W), (H, 1)),
         "front-ramp": np.tile(np.linspace(-0.6, 0.8, W), (H, 1))}[name]
    assert _layers.find_cuts(D.astype(np.float32)) == []
    img = _noise()
    off, off_lines = _render(img, D, lens=lens, edge_layers="off")
    auto, lines = _render(img, D, lens=lens)
    assert auto.tobytes() == off.tobytes()
    assert lines == off_lines


# -- the layers themselves ----------------------------------------------------

@pytest.mark.parametrize("colour", [(0.6, 0.35, 0.28), (2.5, 2.5, 2.5)])
def test_constant_field_is_preserved(colour):
    D = _step_D()
    D[60:510, 90:102] = -0.6                         # a near strap: a front cut too
    img = np.empty((H, W, 3), np.float32)
    img[:] = colour
    lin, lines = _render(img, D, bright_thresh=1e9)
    assert _on(lines) == 1
    assert np.abs(lin / np.float32(colour) - 1).max() < 1e-4


def test_a_near_object_and_a_strap_get_a_front_cut():
    D = np.zeros((768, 1024), np.float32)
    for i, v in enumerate((0.0, 0.35, 0.7, 1.05)):      # three big back steps take the open vote
        D[:, i * 256:(i + 1) * 256] = v
    D[300:380, 40:120] = -0.45                          # small near object
    D[100:260, 200:208] = -0.7                          # short strap
    assert not [q for q in _layers.find_cuts(D, front_cuts=0) if q < 0]
    cuts = _layers.find_cuts(D)
    front = [q for q in cuts if q < 0]
    assert front and len(cuts) <= _layers.MAX_CUTS + _layers.FRONT_CUTS
    assert any(-0.45 < q < 0 for q in front)


def _edge_scene(depth_edge):
    """Red subject left of column 100, grey wall right of it; the depth edge at ``depth_edge``."""
    im = np.empty((128, 192, 3), np.float32)
    im[:, :100] = (0.5, 0.1, 0.1)
    im[:, 100:] = (0.45, 0.45, 0.45)
    n = np.zeros((128, 192), bool)
    n[:, :depth_edge] = True
    D = np.where(n, 0.0, 1.0).astype(np.float32)
    return D, n, im


def test_claim_strip_moves_an_inset_edge_out_to_the_colour_edge():
    D, n, im = _edge_scene(93)
    c = _layers.claim_strip(D, n, im, 1.0)
    assert c[20:-20, 93:99].all()
    assert not c[:, 101:].any() and not c[:, :93].any()


def _lit_edge_scene():
    """2048 px long: a red subject left of column 1000 whose depth edge lies 6 px inside it,
    a grey wall, and coloured lights just beside the colour edge."""
    im = np.empty((256, _layers.CUT_LONG_EDGE, 3), np.float32)
    im[:] = (0.45, 0.45, 0.45)
    im[:, :1000] = (0.5, 0.1, 0.1)
    for y, colour in ((64, (0.1, 0.3, 3.0)), (128, (0.2, 2.5, 0.3)), (192, (3.0, 2.0, 0.2))):
        im[y - 5:y + 6, 1003:1012] = colour
    n = np.zeros(im.shape[:2], bool)
    n[:, :994] = True
    return np.where(n, 0.0, 1.0).astype(np.float32), n, im


def test_claim_strip_is_claim_itself_at_the_detection_size():
    D, n, im = _lit_edge_scene()
    got = _layers.claim_strip(D, n, im, 1.0)
    assert got.any()
    np.testing.assert_array_equal(got, _layers._claim(D, n, im, 1.0))


@pytest.mark.parametrize("k", [2, 3])
def test_claim_strip_claims_the_same_area_at_larger_sizes(k):
    D, n, im = _lit_edge_scene()
    small = _layers.claim_strip(D, n, im, 1.0)
    big = [np.repeat(np.repeat(x, k, 0), k, 1) for x in (D, n, im, small)]
    got = _layers.claim_strip(*big[:3], float(k))
    assert not (got & big[1]).any()
    assert (got ^ big[3]).sum() <= 0.1 * big[3].sum()


def test_claim_strip_leaves_a_correct_edge_alone():
    D, n, im = _edge_scene(100)
    assert not _layers.claim_strip(D, n, im, 1.0).any()


def test_n_channel_gather_equals_separate_three_channel_gathers():
    from summicron.render._engine_tiled import tiled_layered_gather

    rng = np.random.default_rng(5)
    h, w, K, pp = 64, 80, 9, 4
    k = rng.random((2, 2, K, K)).astype(np.float32)
    k /= k.sum((2, 3), keepdims=True)
    img = rng.random((h, w, 6)).astype(np.float32)
    weights = np.zeros((2, h, w), np.float32)
    weights[0] = 0.3
    weights[1, :, 20:] = 0.7
    y, x = np.mgrid[0:h, 0:w]
    geom = dict(radial_frac_map=(np.hypot(y - 31.5, x - 39.5) / np.hypot(31.5, 39.5)).astype(np.float32),
                wedge_idx=((np.arctan2(y - 31.5, x - 39.5) + np.pi) / (2 * np.pi) * cv.N_ANG).astype(np.int32) % cv.N_ANG,
                r_centers=np.array([0.25, 0.75]), H=h, W=w, pix_scale=1.0)

    def gather(im):
        src = np.pad(im, ((pp, pp), (pp, pp), (0, 0)), mode="reflect")
        return tiled_layered_gather(
            depth_m=weights[0], slab_w=weights, img_lin=im, img_padded=src, img_diffuse_padded=src,
            img_bright_padded=np.zeros(src.shape[:2] + (3,), np.float32), kernels=k,
            defocus_ratios=np.array([0.0, 1.0]), kH=K, kW=K, pad=pp, scaled_ksize=K, emit_log=False,
            bright_stamp_gain=2.0, box_parity="odd", _skip_holes=True, exact_empty_skip=True, **geom)[0]

    joint = gather(img)
    split = np.concatenate((gather(img[..., :3]), gather(img[..., 3:])), axis=2)
    assert joint.shape == (h, w, 6)
    np.testing.assert_allclose(joint, split, rtol=0, atol=1e-6)


def test_cancel_stops_the_layers():
    cancel = threading.Event()

    def progress(line):
        if line.startswith(LINE):
            cancel.set()

    D = _step_D()
    with contextlib.redirect_stdout(io.StringIO()), pytest.raises(CancelledError):
        cv.render(_noise(), _tensor(), depth_m=_depth(D), back_blend="tent", box_parity="odd",
                  hdr_source="macos", engine="tiled", front_focus=True, front_mask=D < 0,
                  back_halo="auto", edge_layers="auto", bright_stamp_gain=2.0,
                  cancel=cancel, on_progress=progress)


# -- reference: the independent exact check -----------------------------------

def test_reference_gather_takes_opacity_and_fills_no_holes():
    from summicron.render._engine_tiled import tiled_layered_gather

    rng = np.random.default_rng(5)
    h, w, K, pp = 64, 80, 9, 4
    k = rng.random((2, 3, K, K)).astype(np.float32)
    k /= k.sum((2, 3), keepdims=True)
    img = rng.random((h, w, 4)).astype(np.float32)
    weights = np.zeros((3, h, w), np.float32)
    weights[1, :, 20:] = 0.01                            # columns under 20 have no weight at all
    weights[2, :30] = 0.004                              # under the empty-skip threshold
    y, x = np.mgrid[0:h, 0:w]
    src = np.pad(img, ((pp, pp), (pp, pp), (0, 0)), mode="reflect")
    kw = dict(
        depth_m=weights[0], slab_w=weights, img_lin=img, img_padded=src, img_diffuse_padded=src,
        img_bright_padded=np.zeros(src.shape[:2] + (3,), np.float32), kernels=k,
        defocus_ratios=np.array([0.0, 0.5, 1.0]), kH=K, kW=K, pad=pp, scaled_ksize=K, emit_log=False,
        bright_stamp_gain=2.0, box_parity="odd", _skip_holes=True, exact_empty_skip=True,
        radial_frac_map=(np.hypot(y - 31.5, x - 39.5) / np.hypot(31.5, 39.5)).astype(np.float32),
        wedge_idx=((np.arctan2(y - 31.5, x - 39.5) + np.pi) / (2 * np.pi) * cv.N_ANG).astype(np.int32) % cv.N_ANG,
        r_centers=np.array([0.25, 0.75]), H=h, W=w, pix_scale=1.0)
    got = cv._reference_layers_gather(on_progress=None, cancel=None, active_slab_cap=3, **kw)[0]
    assert got.shape == (h, w, 4) and not cv._LAYER_GATHER.get()
    np.testing.assert_allclose(got, tiled_layered_gather(**kw)[0], rtol=0, atol=2e-6)


@pytest.mark.parametrize("lens", ["35", "petzval85"])
def test_reference_on_matches_tiled_without_the_tiled_gather(monkeypatch, lens):
    from summicron.render import _engine_tiled as et

    D = _step_D()
    D[60:510, 90:102] = -0.6                             # a near strap: a front cut too
    img = _noise()
    img[100:106, 400:406] = 6.0
    tiled, t_lines = _render(img, D, lens=lens, edge_layers="on")

    def boom(**kw):
        raise AssertionError("the reference engine used the tiled gather")

    monkeypatch.setattr(et, "tiled_layered_gather", boom)
    ref, lines = _render(img, D, lens=lens, edge_layers="on", engine="reference")
    assert _on(lines) == 1 and [x for x in lines if x.startswith(LINE)] == [x for x in t_lines if x.startswith(LINE)]
    assert ref.tobytes() != tiled.tobytes()              # an independent convolution
    res = tolerance.evaluate(ref, tiled, "B", tolerance.to_u8(ref), tolerance.to_u8(tiled))
    assert res["ok"], tolerance.summary(res)


def test_reference_auto_acts_like_tiled():
    img, D = _noise(), _step_D()
    auto, lines = _render(img, D, engine="reference")
    assert _on(lines) == 1 and BACK_HALO_NOTE_STRONG not in lines
    assert auto.tobytes() == _render(img, D, engine="reference", edge_layers="on")[0].tobytes()
    auto, lines = _render(img, D, lens="35", engine="reference")
    assert _on(lines) == 1 and not [x for x in lines if "back_halo" in x]
    assert auto.tobytes() == _render(img, D, lens="35", engine="reference", edge_layers="on")[0].tobytes()


def test_reference_scene_without_a_step_is_byte_identical_to_off():
    img, D = _noise(), np.full((H, W), 0.6)
    off, off_lines = _render(img, D, lens="35", edge_layers="off", engine="reference")
    on, lines = _render(img, D, lens="35", edge_layers="on", engine="reference")
    assert on.tobytes() == off.tobytes() and lines == off_lines


# -- gpu ----------------------------------------------------------------------

@pytest.fixture
def _gpu_ok():
    from summicron.render import _engine_gpu

    reason = _engine_gpu.availability()
    if reason is not None:
        if os.environ.get("ISUMMICRON_REQUIRE_GPU") == "1":
            pytest.fail(f"ISUMMICRON_REQUIRE_GPU=1 but the gpu engine is unavailable: {reason}")
        pytest.skip(f"gpu engine unavailable on this machine: {reason}")


def _tier_c(ref, got):
    res = tolerance.evaluate(ref, got, "C", tolerance.to_u8(ref), tolerance.to_u8(got))
    assert res["ok"], tolerance.summary(res)


def test_gpu_adapter_gives_every_non_zero_slab_its_own_gather(monkeypatch):
    """mlx-free: a slab under the empty-skip threshold is rendered at weight 1 and scaled back."""
    from summicron.render import _engine_gpu as eg

    calls = []

    def fake(*, slab_w, kernels, _bank_node=None, **kw):     # the gather's skip and linearity only
        calls.append((eg._SKIP_HOLES.get(), len(slab_w), kernels.shape[1], _bank_node))
        live = [sw for sw in slab_w if float(sw.max()) >= cv._EMPTY_SKIP_THRESH]
        return (sum(live, np.zeros(slab_w.shape[1:], np.float32)),)

    monkeypatch.setattr(eg, "gpu_layered_gather", fake)
    w = np.zeros((4, 8, 8), np.float32)
    w[1] = 0.5
    w[2, :4] = 0.004
    out = eg.gpu_layers_gather(slab_w=w, kernels=np.zeros((2, 4, 3, 3)), _skip_holes=True,
                               exact_empty_skip=True)[0]
    np.testing.assert_allclose(out, w.sum(0), rtol=1e-6)
    assert calls == [(True, 4, 4, None), (True, 1, 1, 2)] and not eg._SKIP_HOLES.get()


@pytest.mark.gpu
def test_gpu_n_channel_gather_matches_tiled(_gpu_ok):
    from summicron.render._engine_gpu import gpu_layers_gather
    from summicron.render._engine_tiled import tiled_layered_gather

    rng = np.random.default_rng(5)
    h, w, K, pp = 64, 80, 9, 4
    k = rng.random((2, 3, K, K)).astype(np.float32)
    k /= k.sum((2, 3), keepdims=True)
    img = rng.random((h, w, 4)).astype(np.float32)
    weights = np.zeros((3, h, w), np.float32)
    weights[0] = 0.3
    weights[1, :, 20:] = 0.7
    weights[2, :30] = 0.004                              # under the empty-skip threshold
    y, x = np.mgrid[0:h, 0:w]
    src = np.pad(img, ((pp, pp), (pp, pp), (0, 0)), mode="reflect")
    kw = dict(
        depth_m=weights[0], slab_w=weights, img_lin=img, img_padded=src, img_diffuse_padded=src,
        img_bright_padded=np.zeros(src.shape[:2] + (3,), np.float32), kernels=k,
        defocus_ratios=np.array([0.0, 0.5, 1.0]), kH=K, kW=K, pad=pp, scaled_ksize=K, emit_log=False,
        bright_stamp_gain=2.0, box_parity="odd", _skip_holes=True, exact_empty_skip=True,
        radial_frac_map=(np.hypot(y - 31.5, x - 39.5) / np.hypot(31.5, 39.5)).astype(np.float32),
        wedge_idx=((np.arctan2(y - 31.5, x - 39.5) + np.pi) / (2 * np.pi) * cv.N_ANG).astype(np.int32) % cv.N_ANG,
        r_centers=np.array([0.25, 0.75]), H=h, W=w, pix_scale=1.0)
    got = gpu_layers_gather(**kw)[0]
    assert got.shape == (h, w, 4)
    np.testing.assert_allclose(got, tiled_layered_gather(**kw)[0], rtol=0, atol=2e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("lens", ["35", "50", "petzval35", "petzval85"])
def test_gpu_on_matches_tiled_and_repeats(_gpu_ok, lens):
    D = _step_D()
    D[60:510, 90:102] = -0.6                             # a near strap: a front cut too
    img = _noise()
    img[100:106, 400:406] = 6.0                          # highlights take the stamp gain
    tiled, t_lines = _render(img, D, lens=lens, edge_layers="on")
    got, lines = _render(img, D, lens=lens, edge_layers="on", engine="gpu")
    assert _on(lines) == 1 and [x for x in lines if x.startswith(LINE)] == [x for x in t_lines if x.startswith(LINE)]
    _tier_c(tiled, got)
    assert _render(img, D, lens=lens, edge_layers="on", engine="gpu")[0].tobytes() == got.tobytes()


@pytest.mark.gpu
def test_gpu_auto_acts_like_tiled(_gpu_ok):
    img, D = _noise(), _step_D()
    on, lines = _render(img, D, engine="gpu")
    assert _on(lines) == 1 and not [x for x in lines if "has no edge layers" in x]
    assert on.tobytes() == _render(img, D, engine="gpu", edge_layers="on")[0].tobytes()
    auto, lines = _render(img, D, lens="35", engine="gpu")
    assert _on(lines) == 1 and not [x for x in lines if "back_halo" in x]
    assert auto.tobytes() == _render(img, D, lens="35", engine="gpu", edge_layers="on")[0].tobytes()


@pytest.mark.gpu
def test_gpu_scene_without_a_step_is_byte_identical_to_off(_gpu_ok):
    img, D = _noise(), np.full((H, W), 0.6)
    off, off_lines = _render(img, D, lens="35", edge_layers="off", engine="gpu")
    on, lines = _render(img, D, lens="35", edge_layers="on", engine="gpu")
    assert on.tobytes() == off.tobytes() and lines == off_lines


# -- memory guard ---------------------------------------------------------------

def test_estimate_counts_the_layers_only_when_asked():
    kw = dict(kernel_size=131, front_kernel_size=141, engine="tiled")
    off = cv._estimate_peak_breakdown(1536, 2048, 11, **kw)
    on = cv._estimate_peak_breakdown(1536, 2048, 11, edge_layers=True, **kw)
    assert off == cv._estimate_peak_breakdown(1536, 2048, 11, edge_layers=False, **kw)
    assert "edge_layers" not in off and on["edge_layers"] > 0
    # measured peak RSS in GiB of the kitchen render (s42): the estimate keeps 10% over it
    for (h, w, k, fk), rss in (((2048, 1536, 131, 141), 3.14), ((2713, 2035, 175, 187), 4.03),
                               ((4032, 3024, 129, 177), 6.24), ((5712, 4284, 183, 251), 9.94)):
        est = cv._estimate_peak_bytes(h, w, 11, kernel_size=k, front_kernel_size=fk,
                                      engine="tiled", edge_layers=True)
        assert 1.1 * rss * 1024**3 <= est <= cv.MAX_BYTES, (h, w, est / 1024**3)


def test_estimate_covers_the_measured_gpu_peaks():
    # measured unified peak (max of footprint and maxrss) in GiB of the kitchen render on gpu (s42 WP2)
    for (h, w, k, fk), peak in (((2048, 1536, 131, 141), 3.06), ((2713, 2035, 175, 187), 3.76),
                                ((5712, 4284, 183, 251), 10.49),
                                ((2048, 1536, 131, 141), 3.12)):          # petzval35, the largest at 2048
        est = cv._estimate_peak_bytes(h, w, 11, kernel_size=k, front_kernel_size=fk,
                                      engine="gpu", edge_layers=True)
        assert 1.08 * peak * 1024**3 <= est <= cv.MAX_BYTES, (h, w, est / 1024**3)


def test_estimate_covers_the_measured_reference_peaks(monkeypatch):
    # largest measured peak RSS in GiB of the kitchen "on" render on reference (s42 WP3);
    # without blended angles; the margin at 5712 px is thin (1.7%), see ``_EDGE_LAYERS_*``
    for (h, w, k, fk), peak in (((2048, 1536, 131, 141), 3.13), ((2713, 2035, 175, 187), 3.80),
                                ((4032, 3024, 129, 177), 5.90), ((5712, 4284, 183, 251), 11.67)):
        est = cv._estimate_peak_bytes(h, w, 11, kernel_size=k, front_kernel_size=fk,
                                      engine="reference", edge_layers=True)
        margin = 1.01 if h == 5712 else 1.06
        assert margin * peak * 1024**3 <= est <= cv.MAX_BYTES, (h, w, est / 1024**3)
    # blended angles, the default, at 5712 px (lens 35): max RSS 13,076,447,232 bytes. The term
    # is the guard's, so the number is read from its own refusal; the default budget admits it.
    kw = dict(kernel_size=183, front_kernel_size=251, engine="reference", edge_layers=True, wedge_blend=True)
    cv._memory_guard(5712, 4284, 11, **kw)
    monkeypatch.setattr(cv, "_budget_bytes", lambda: 2**30)
    with pytest.raises(cv.MemoryBudgetError) as refused:
        cv._memory_guard(5712, 4284, 11, **kw)
    assert 1.01 * 13_076_447_232 <= refused.value.estimated_bytes <= cv.MAX_BYTES


@pytest.mark.parametrize("engine", ["tiled", "reference"])
@pytest.mark.parametrize("lens,edge_layers", [("35", "auto"), ("50", "auto"), ("petzval35", "auto"),
                                              ("petzval85", "auto"), ("petzval85", "on"), ("35", "on")])
def test_too_large_is_a_memory_error_and_never_another_look(monkeypatch, lens, edge_layers, engine):
    real = cv._memory_guard
    calls, lines = [], []

    def spy(*a, **k):
        calls.append(k)
        if k.get("edge_layers"):
            raise cv.MemoryBudgetError("no", estimated_bytes=1, budget_bytes=0, suggested_downres=None)
        return real(*a, **k)

    monkeypatch.setattr(cv, "_memory_guard", spy)
    D = _step_D()
    with contextlib.redirect_stdout(io.StringIO()), pytest.raises(cv.MemoryBudgetError):
        cv.render(_noise(), _tensor(lens), depth_m=_depth(D), back_blend="tent", box_parity="odd",
                  hdr_source="macos", engine=engine, front_focus=True, front_mask=D < 0,
                  back_halo="auto", edge_layers=edge_layers, bright_stamp_gain=2.0,
                  on_progress=lambda s: lines.append(str(s)))
    assert calls[0]["edge_layers"] is True      # the guard sees the layers before anything else runs
    assert len(calls) == 1
    assert not [line for line in lines if "back_halo" in line or "edge_layers" in line]


# -- "on": every lens, strict -----------------------------------------------------

@pytest.mark.parametrize("lens", ["35", "50", "petzval35", "petzval85"])
@pytest.mark.parametrize("back_halo", ["auto", "off"])
def test_on_renders_layers_for_every_lens(lens, back_halo):
    lin, lines = _render(_noise(), _step_D(), lens=lens, edge_layers="on", back_halo=back_halo)
    assert _on(lines) == 1
    assert not [line for line in lines if "back_halo" in line]


@pytest.mark.parametrize("lens", ["35", "petzval85"])
def test_on_without_a_step_is_byte_identical_to_off(lens):
    img, D = _noise(), np.full((H, W), 0.6)
    off, off_lines = _render(img, D, lens=lens, edge_layers="off")
    on, lines = _render(img, D, lens=lens, edge_layers="on")
    assert on.tobytes() == off.tobytes()
    assert lines == off_lines


@pytest.mark.parametrize("lens", ["35", "50"])
def test_a_step_without_a_cut_keeps_the_halo_fix(lens):
    # 1 D between two flat areas over a smoothed 160 px ramp: a step, but no pair of samples votes
    t = np.clip((np.arange(W) - 300) / 160, 0, 1)
    D = np.tile(t * t * (3 - 2 * t), (H, 1))
    assert _layers.find_cuts(D.astype(np.float32)) == []
    img = _noise()
    off, off_lines = _render(img, D, lens=lens, edge_layers="off")
    assert not np.array_equal(off, _render(img, D, lens=lens, edge_layers="off", back_halo="off")[0])
    for mode in ("on", "auto"):
        lin, lines = _render(img, D, lens=lens, edge_layers=mode)
        assert lin.tobytes() == off.tobytes() and lines == off_lines


@pytest.mark.parametrize("kw,match", [
    ({"occlusion_compositing": "on"}, "occlusion"),
    ({"box_parity": "legacy"}, "box_parity"),
    ({"back_halo": "on"}, "back_halo='on'"),
    ({"bright_stamp_gain": None}, "stamp"),
])
def test_on_is_strict_in_render(kw, match):
    with pytest.raises(ValueError, match=match):
        _render(_noise(), _step_D(), lens="35", edge_layers="on", **kw)


@pytest.mark.parametrize("kw", [{}, {"front_focus": False}])
def test_on_is_refused_in_fold_mode_and_with_the_legacy_blend(kw):
    base = dict(depth_m=_depth(_step_D()), hdr_source="macos", engine="tiled", edge_layers="on",
                bright_stamp_gain=2.0, box_parity="odd")
    with pytest.raises(ValueError, match="front_focus" if kw else "back_blend"):
        cv.render(_noise(), _tensor("35"), back_blend="tent" if kw else "legacy", **base, **kw)


@pytest.mark.parametrize("kw", [
    {"occlusion_compositing": "on"}, {"back_blend": "legacy"}, {"box_parity": "legacy"},
    {"back_halo": "on"}, {"front_focus": False}, {"bright_stamp": "peak"}, {"depth_mapping": "linear"},
])
def test_on_is_strict_in_the_options(kw):
    if kw.get("back_blend") == "legacy" or kw.get("front_focus") is False:
        kw = dict(kw, back_halo="auto")
    with pytest.raises(ValueError, match="edge_layers='on'"):
        RenderOptions(image_path=Path("x.heic"), edge_layers="on", **kw)


def test_new_lines_map_to_a_gui_stage():
    from summicron.gui import messages
    from summicron.render._resolve import EDGE_LAYERS_LINE_ON

    line = EDGE_LAYERS_LINE_ON.format(cuts="+0.575")
    assert messages.map_line(line) == [{"code": "prepare", "params": {}}], line


# -- the real pipeline ------------------------------------------------------------

@pytest.mark.slow
@needs_kitchen
def test_kitchen_pipeline_renders_layers_for_every_lens():
    from summicron.render.api import render_image

    for lens in ("35", "50", "petzval35", "petzval85"):
        lines = []
        res = render_image(
            RenderOptions(image_path=KITCHEN, lens=lens, focus_xy=(0.40, 0.39), downres=1024,
                          engine="tiled", save=False),
            on_progress=lines.append)
        assert res.output_u8.shape[:2] == (1024, 768)
        assert sum(str(line).startswith(LINE) for line in lines) == 1, lens


# -- "auto" says why layers cannot apply ------------------------------------------

def test_auto_under_the_linear_mapping_adds_one_note_and_no_bytes():
    from summicron.gui import messages

    img, D = _noise(), _step_D()
    off, off_lines = _render(img, D, edge_layers="off", _linear_depth=True)
    auto, lines = _render(img, D, _linear_depth=True)
    (note,) = [x for x in lines if x.startswith("note: edge_layers")]
    assert "diopter depth mapping" in note and _on(lines) == 0
    assert messages.map_line(note) == [{"code": "prepare", "params": {}}]
    assert auto.tobytes() == off.tobytes() and [x for x in lines if x != note] == off_lines
    # every lens says it; an explicit back_halo asks for the 0.5.5 path and says nothing
    assert note in _render(img, D, lens="35", _linear_depth=True)[1]
    assert not [x for x in _render(img, D, lens="35", back_halo="off", _linear_depth=True)[1]
                if "edge_layers" in x]


@pytest.mark.parametrize("mapping,lin", [("linear", True), ("diopter", False)])
@pytest.mark.parametrize("edge_layers", ["auto", "off"])
@needs_kitchen
def test_the_pipeline_tells_render_the_mapping(monkeypatch, mapping, lin, edge_layers):
    from summicron.render.api import render_image

    class Stop(Exception):
        pass

    seen = {}

    def fake(img, tensor, **kw):
        seen.update(kw)
        raise Stop

    monkeypatch.setattr(cv, "render", fake)
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings(), pytest.raises(Stop):
        warnings.simplefilter("ignore")
        render_image(RenderOptions(image_path=KITCHEN, focus_xy=(0.40, 0.39), downres=256, save=False,
                                   depth_mapping=mapping, edge_layers=edge_layers))
    assert seen.get("edge_layers") == (None if edge_layers == "off" else "auto")
    assert seen.get("_linear_depth", False) is (lin and edge_layers == "auto")


# -- the energy gate --------------------------------------------------------------

@pytest.mark.parametrize("scale,error", [(0.5, None), (200.0, "above 100"), (np.nan, "NaN/Inf")])
def test_low_energy_warns_and_the_other_gates_raise(monkeypatch, scale, error):
    from summicron.gui import messages

    real = _layers.render_layered

    def scaled(*a, **k):
        out, stats = real(*a, **k)
        return out * np.float32(scale), stats

    monkeypatch.setattr(_layers, "render_layered", scaled)
    if error:
        with pytest.raises(RuntimeError, match=error):
            _render(_noise(), _step_D(), edge_layers="on")
        return
    _, lines = _render(_noise(), _step_D(), edge_layers="on")
    (warn,) = [x for x in lines if x.startswith("Warning: edge_layers")]
    assert "below 0.85" in warn
    assert messages.map_line(warn) == [{"code": "finish", "params": {}}]


# -- a known answer: three depths as vertical bands ----------------------------------

_KH, _KW, _KK = 96, 320, 41
_NEAR, _MID, _FAR = (np.float32(c) for c in ((0.8, 0.1, 0.1), (0.1, 0.7, 0.1), (0.1, 0.1, 0.6)))


def _gauss(sigma):
    x = np.arange(_KK) - _KK // 2
    g = np.exp(-0.5 * (x / sigma) ** 2)
    return (g / g.sum()).astype(np.float64)


def _toy_tensor():
    """Round Gaussians, the same in every radial bin: back nodes 0, 0.5, 1.2 D; front node 1.0 D."""
    delta = np.zeros((_KK, _KK))
    delta[_KK // 2, _KK // 2] = 1.0
    def stack(ks):
        return np.repeat(np.stack(ks)[None], 2, axis=0).astype(np.float32)

    def disc(s):
        return np.outer(_gauss(s), _gauss(s))

    return {"kernels": stack([delta, disc(3.0), disc(6.0)]),
            "object_distances_m": [ANCHOR_D, 1 / (1 / ANCHOR_D - 0.5), 1 / (1 / ANCHOR_D - 1.2)],
            "front": {"kernels": stack([disc(4.0)]), "signed_diopters": np.array([1.0])}}


def _bands(dot=0.0, gain=1.0):
    """Render a near, a middle and a far band; return ``(layered, expected)``.

    The expectation is computed here, not by the renderer: the colours vary only
    along x, so each surface's blurred opacity is a 1-D convolution of its band,
    the middle band reaches the left border behind the near one, the far wall is
    everywhere, and they are composited near over far.
    """
    img = np.empty((_KH, _KW, 3), np.float32)
    D = np.empty((_KH, _KW), np.float32)
    for x0, x1, colour, depth in ((0, 100, _NEAR, -1.0), (100, 210, _MID, 0.5), (210, _KW, _FAR, 1.2)):
        img[:, x0:x1], D[:, x0:x1] = colour, depth
    bright = np.zeros((_KH, _KW), np.float32)
    y, x = 48, 265                                      # a highlight on the far wall
    if dot:
        img[y, x], bright[y, x] = dot, 1.0
    zeros = np.zeros((_KH, _KW), np.int32)
    out, _ = _layers.render_layered(
        img, D, [-0.25, 0.85], bright_weight=bright, bright_thresh=1.0, gain=gain,
        tensor=_toy_tensor(), radial_frac_map=zeros.astype(np.float32), r_centers=np.array([0.25, 0.75]),
        wedge_idx=zeros, pix_scale=1.0)

    def alpha(mask, sigma):
        row = ndimage.convolve1d(mask.astype(np.float64), _gauss(sigma), mode="mirror")
        return row[None, :, None]

    col = np.arange(_KW)
    a_near, a_mid = alpha(col < 100, 4.0), alpha(col < 210, 3.0)
    far = np.broadcast_to(_FAR.astype(np.float64), (_KH, _KW, 3)).copy()
    if dot:
        k = np.outer(_gauss(6.0), _gauss(6.0))
        h = _KK // 2
        far[y - h:y + h + 1, x - h:x + h + 1] += k[..., None] * (dot * gain - _FAR)
    return out, a_near * _NEAR + (1 - a_near) * (a_mid * _MID + (1 - a_mid) * far)


def test_layers_give_the_known_answer_near_over_far():
    out, want = _bands()
    assert np.abs(out - want).max() < 0.01


def test_layers_give_the_highlight_its_gain():
    out, want = _bands(dot=20.0, gain=3.0)
    assert np.abs(out - want).max() < 0.01
    unboosted = _bands(dot=20.0)[0]
    np.testing.assert_allclose((out - unboosted).sum((0, 1)), 40.0, rtol=0.02)     # (3 - 1) x 20


def test_peel_moves_an_inset_edge_out():
    D, _, im = _edge_scene(93)
    st = {}
    (P, a, _, _), (_, bg, _) = _layers.peel(D, im, np.zeros_like(D), 0.5, 1.0, 1.0, st)
    assert st["claimed_px"] > 0
    strip = np.s_[20:-20, 93:98]                        # subject the depth map left on the wall (99 = soft edge)
    assert a[strip].min() > 0.95
    np.testing.assert_allclose(P[strip] / a[strip][..., None], np.broadcast_to(im[64, 0], P[strip].shape), atol=1e-6)
    np.testing.assert_allclose(bg[strip], np.broadcast_to(im[64, 150], bg[strip].shape), atol=1e-6)


# -- the cuts do not depend on the render size -----------------------------------------

def _sampled(size, depth_of):
    """A scene defined in 2048-px units, sampled at long edge ``size`` (3:4, pixel centres)."""
    x = (np.arange(size) + 0.5) * 2048 / size
    y = (np.arange(size * 3 // 4) + 0.5) * 2048 / size
    return depth_of(x[None, :], y[:, None]).astype(np.float32)


def test_the_same_scene_is_cut_alike_at_every_size():
    def two_steps(x, y):
        return np.where((y > 400) & (x > 500) & (x < 1500), 0.0, np.where(x > 1800, 1.3, 0.6))

    cuts = _layers.find_cuts(_sampled(2048, two_steps))
    assert len(cuts) == 2
    for size in (512, 1024, 4096, 5712):
        assert _layers.find_cuts(_sampled(size, two_steps)) == cuts, size


def test_fine_structure_is_not_flat_at_a_larger_size():
    def hair(x, _):
        return np.broadcast_to(np.floor(x / 5) % 2 * 0.8, (_.shape[0], x.shape[1]))     # 5-px strands at 2048

    for size in (2048, 4096, 5712):
        assert _layers.find_cuts(_sampled(size, hair)) == [], size


# -- the experimental label ----------------------------------------------------------

def test_petzval85_is_labelled_experimental():
    from summicron.gui import lenses
    from summicron.render._render_args import add_render_arguments

    entries = lenses.list_lenses()
    rows = {e.id: e.as_json() for e in entries}
    assert rows["petzval85"]["design"] == "Experimental" and "tag" not in rows["petzval85"]
    assert [k for k, r in rows.items() if "experimental" in r.get("design", "").lower()] == ["petzval85"]
    assert lenses.with_tags(entries) == entries
    parser = argparse.ArgumentParser()
    add_render_arguments(parser)
    (lens,) = [a for a in parser._actions if "--lens" in a.option_strings]
    assert "(experimental)" in lens.help


@pytest.mark.parametrize("lens", ["35", "petzval85"])
def test_gui_estimate_covers_the_guard_the_renderer_runs(monkeypatch, lens):
    from summicron.gui import _core

    real = cv._memory_guard
    calls = []

    def spy(*a, **k):
        calls.append((a, k))
        return real(*a, **k)

    monkeypatch.setattr(cv, "_memory_guard", spy)
    _render(_noise(), _step_D(), lens=lens)
    a, k = calls[-1]
    assert k.get("edge_layers", False) is True
    k = {key: v for key, v in k.items() if key != "on_progress"}
    assert _core._tensor_shapes(lens)["layers"] is True
    assert _core.estimate_peak_bytes(H, W, lens) >= cv._estimate_peak_bytes(*a, **k)


# -- progress -------------------------------------------------------------------------

def _slabs(lines):
    return [tuple(map(int, m.groups())) for m in (re.match(r"\s*Slab (\d+)/(\d+)$", x) for x in lines) if m]


@pytest.mark.parametrize("engine", ["tiled", "reference"])
def test_slab_count_rises_once_over_all_surfaces(engine):
    D = _step_D()
    D[60:510, 90:102] = -0.6                             # a front cut too: several gathers
    steps = _slabs(_render(_noise(), D, edge_layers="on", engine=engine)[1])
    done = [a for a, _ in steps]
    assert len({b for _, b in steps}) == 1
    assert done == sorted(done) and done[-1] == steps[-1][1]
    assert max(b - a for a, b in zip([0, *done], done)) == 1       # every gather was expected


def test_progress_ignores_the_one_slab_gathers_and_reaches_the_total():
    out = []
    p = _layers._Progress(out.append, [4, 3])
    for line in ("  Slab 1/2", "  Slab 2/2", "  Slab 1/1", "  Slab 1/2", "other"):
        p(line)
    p.next_surface()
    p("  Slab 1/2")
    p.next_surface()
    assert out == ["  Slab 1/7", "  Slab 2/7", "  Slab 2/7", "  Slab 3/7", "other",
                   "  Slab 4/7", "  Slab 5/7", "  Slab 7/7"]


# -- a visible pixel keeps its colour ----------------------------------------------------

@pytest.mark.parametrize("surface_D", [0.64, 0.65])
def test_a_thin_bar_just_beyond_a_cut_keeps_its_colour(surface_D):
    # a near object, a grey surface with a thin red bar just past the cut (inside its opacity
    # ramp), and a sand wall far behind: nothing covers the bar, so nothing may replace it
    near, grey, red, sand = ((0.1, 0.1, 0.5), (0.3, 0.3, 0.3), (0.6, 0.1, 0.1), (0.8, 0.6, 0.3))
    im = np.empty((128, 256, 3), np.float32)
    D = np.empty((128, 256), np.float32)
    for x0, x1, colour, depth in ((0, 40, near, 0.40), (40, 200, grey, surface_D),
                                  (100, 103, red, surface_D), (200, 256, sand, 1.2)):
        im[:, x0:x1], D[:, x0:x1] = colour, depth
    (_, a, _, _), (_, bg, _) = _layers.peel(D, im, np.zeros_like(D), 0.625, 1.0, 1.0, {})
    np.testing.assert_array_equal(bg[:, 50:], im[:, 50:])
    assert a[:, 100:103].max() < 0.5                    # the cut's ramp, not an edge
    # what the near object hides is still filled, from the surface beside it
    np.testing.assert_allclose(bg[:, :38], np.broadcast_to(np.float32(grey), bg[:, :38].shape))


def test_a_near_pixel_thinned_by_the_cut_ramp_shows_through_itself():
    # the near side of the same cut: a red bar on a grey surface just short of it, far from any
    # edge of the near layer, is only part opaque there; what lies beneath it is its own colour
    im = np.empty((128, 256, 3), np.float32)
    D = np.empty((128, 256), np.float32)
    for x0, x1, colour, depth in ((0, 40, (0.1, 0.1, 0.5), 0.40), (40, 200, (0.3, 0.3, 0.3), 0.60),
                                  (100, 103, (0.6, 0.1, 0.1), 0.60), (200, 256, (0.8, 0.6, 0.3), 0.84)):
        im[:, x0:x1], D[:, x0:x1] = colour, depth
    (_, a, _, _), (_, bg, _) = _layers.peel(D, im, np.zeros_like(D), 0.625, 1.0, 1.0, {})
    assert 0.5 < a[:, 100:103].min() and a[:, 100:103].max() < 0.98
    np.testing.assert_array_equal(bg[:, 50:150], im[:, 50:150])


# -- a light beside an occluder ----------------------------------------------------------

@pytest.mark.parametrize("gap,over,ramp", [(2, 4, 0), (3, 6, 0), (6, 8, 0), (2, 2, 10), (4, 4, 10), (6, 2, 0)])
def test_a_light_beside_an_occluder_keeps_its_own_energy(gap, over, ramp):
    # a dark in-focus block, a dark wall far behind and a 7 px light ``gap`` px beside the block.
    # As on LiDAR the depth edge lies ``over`` px outside the block, stepped or as a ``ramp``, so
    # it can run across the light. The light's disc may hold what the light itself sends past the
    # depth outline: no copy of it from the fill, and no sharp part left in the near layer.
    H, W, edge = 128, _layers.CUT_LONG_EDGE, 100       # light sizes are pixel lengths at 2048
    cut = edge + over

    def scene(value):
        img = np.full((H, W, 3), 0.02, np.float32)
        light = np.zeros((H, W), bool)
        light[60:67, edge + gap:edge + gap + 7] = True
        img[light] = value
        x = np.arange(W)
        D = np.clip((x - cut + 1 + ramp / 2) / (ramp + 1), 0, 1).astype(np.float32) * 1.2
        D = np.tile(D, (H, 1))
        zeros = np.zeros((H, W), np.int32)
        out, _ = _layers.render_layered(
            img, D, [0.6], bright_weight=(light & (value > 1)).astype(np.float32), bright_thresh=1.0,
            gain=1.0, tensor=_toy_tensor(), radial_frac_map=zeros.astype(np.float32),
            r_centers=np.array([0.25, 0.75]), wedge_idx=zeros, pix_scale=1.0)
        return out[..., 0].astype(np.float64), light

    lit, light = scene(3.0)
    added = lit - scene(0.02)[0]
    k = _gauss(6.0)
    disc = ndimage.convolve1d(ndimage.convolve1d(np.where(light, 2.98, 0.0), k, axis=0), k, axis=1,
                              mode="constant")
    true = disc[:, cut:].sum()
    assert 0.93 * true < added[:, cut:].sum() < 1.07 * true, added[:, cut:].sum() / true
    assert added.max() < 1.3 * disc.max(), added.max() / disc.max()     # no sharp dot


@pytest.mark.parametrize("x0", [90, 94, 120])
def test_a_light_on_or_before_the_subject_is_left_alone(x0):
    # a near block reaching x = 100 and a 7 px light on it, across its edge with the larger part
    # on it (an earring) and the rest on the depth ramp, or (x0 = 120) a near lamp on its own
    # in front of the far wall
    H, W = 128, _layers.CUT_LONG_EDGE
    img = np.full((H, W, 3), 0.02, np.float32)
    D = np.where(np.arange(W) < 100, 0.0, 1.2).astype(np.float32)
    D = np.tile(D, (H, 1))
    img[60:67, x0:x0 + 7] = 3.0
    if x0 == 120:
        D[58:69, 118:129] = 0.0
    else:
        D[60:67, x0:x0 + 5] = 0.0                       # five of its seven columns read near
        D[60:67, x0 + 5:x0 + 7] = 0.7                   # two read on the depth ramp
    bw = (img[..., 0] > 1).astype(np.float32)
    light, moved = _layers._lights(D, img, bw, 1.0)
    np.testing.assert_array_equal(moved, D)
    near = light & (D < 0.6)
    (_, a, _, _), _ = _layers.peel(D, img, bw, 0.6, 1.0, 1.0, {})
    (_, a0, _, _), _ = _layers.peel(D, img, bw, 0.6, 1.0, 1.0, {}, light=np.zeros_like(light))
    np.testing.assert_array_equal(a[near], a0[near])
    if x0 != 120:
        np.testing.assert_array_equal(a, a0)


@pytest.mark.parametrize("side", [-3, -2, -1])
def test_a_smooth_surface_keeps_its_colour_where_the_cut_crosses_it(side):
    # a floor running through the cut: no occluder, so the far layer keeps the real photo under
    # the near pixels beside the cut line too
    H, W = 64, 256
    D = np.tile((0.625 + 0.004 * (np.arange(W) - 128.0)).astype(np.float32), (H, 1))
    im = np.full((H, W, 3), 0.3, np.float32)
    im[:, 128 + side] = (0.6, 0.1, 0.1)
    (_, a, _, _), (_, bg, _) = _layers.peel(D, im, np.zeros_like(D), 0.625, 1.0, 1.0, {})
    assert 0.02 < a[:, 128 + side].min()                # the near layer has a share of it
    np.testing.assert_array_equal(bg, im)


@pytest.mark.parametrize("frac", [1.0, 2.0])
def test_no_claim_on_the_way_to_a_light(frac):
    # dark subject, a depth edge at x = 100 and a bright patch from 106: an outline to move to,
    # unless the patch is a light, whose glow's rim is no outline
    k = int(frac)
    D = np.full((128, 2048), 0.7, np.float32)
    D[:, :100] = 0.0
    im = np.full((128, 2048, 3), 0.02, np.float32)
    im[:, 106:130] = 0.9
    light = np.zeros(D.shape, bool)
    light[:, 106:130] = True
    D, im, light = (np.repeat(np.repeat(x, k, 0), k, 1) for x in (D, im, light))
    assert _layers.claim_strip(D, D < 0.4, im, frac).sum() > 100 * k * k
    assert not _layers.claim_strip(D, D < 0.4, im, frac, light=light).any()


def test_the_hole_of_a_light_stops_at_an_edge_of_another_colour():
    im = np.full((64, 64, 3), 0.02, np.float32)
    light = np.zeros((64, 64), bool)
    light[28:36, 28:36] = True
    im[light] = 1.0
    im[37:, :] = (0.7, 0.5, 0.45)                       # a subject edge 1 px below the light
    hole = _layers._light_hole(light, im, 1.0)
    assert hole[light].min() == 1.0
    assert hole[31, 26] > 0.9 and hole[26, 31] > 0.9    # over the surround: a little wider than the light
    assert hole[37:, :].max() < 0.05                    # over the edge: nothing
    assert hole[31, 18] == 0.0


# -- a light of the near side is never removed ------------------------------------------------

def _near_scene(kind, a, b, W=_layers.CUT_LONG_EDGE):
    """A small light near the cut of 0.6 D: ``(img, D, light)``, in pixel lengths at 2048.

    ``patch``: a 5 px light on an ``a`` px depth patch at ``b`` D between the subject (D 0,
    up to x = 100) and a wall at 1.2 D. ``rounded``: the depth rises to ``b`` over the
    subject's last 16 px and the light ends ``a`` px inside the edge. ``ramp``: a 7 px
    light starting at x = ``a`` on a ``b`` px ramp from subject to wall.
    """
    s = W / _layers.CUT_LONG_EDGE
    y, x = ((v + 0.5) / s for v in np.mgrid[:round(128 * s), :W].astype(np.float32))
    img = np.full((*x.shape, 3), 0.02, np.float32)
    if kind == "ramp":
        D = np.clip((x - 100 + b / 2) / b, 0, 1) * 1.2
        light = (y > 60) & (y < 67) & (x > a) & (x < a + 7)
    else:
        D = np.where(x < 100, 0.0, 1.2)
        if kind == "patch":
            light = (y > 61) & (y < 66) & (x > 121) & (x < 126)
            o = (a - 5) // 2
            D[(y > 61 - o) & (y < 66 + o) & (x > 121 - o) & (x < 126 + o)] = b
        else:
            D = np.where(x < 100, np.clip((x - 84) / 16, 0, 1) * b, 1.2)
            img[x < 100] = 0.15
            light = (y > 60) & (y < 65) & (x > 95 - a) & (x < 100 - a)
    img[light] = 3.0
    return img, D.astype(np.float32), light


def _cut_light(img, D, W, rule):
    """``peel`` at 0.6 D: ``(opacity, colour of near over rest, rest, light mask)``."""
    bw = (img[..., 0] > 1).astype(np.float32)
    frac = W / _layers.CUT_LONG_EDGE
    mask = _layers._lights(D, img, bw, frac)[0]
    (P, a, _, _), (_, bg, _) = _layers.peel(D.copy(), img.copy(), bw, 0.6, frac, 1.0, {},
                                            light=None if rule else np.zeros(D.shape, bool))
    return a, P + (1 - a[..., None]) * bg, bg, mask


_NEAR_LIGHTS = [("patch", w, d) for w in (7, 9, 11) for d in (0.2, 0.3, 0.5)] + [
    ("rounded", 2, 0.25), ("rounded", 2, 0.35), ("rounded", 6, 0.35),
    ("ramp", 94, 14), ("ramp", 96, 14), ("ramp", 96, 10)]


@pytest.mark.parametrize("kind,a,b", _NEAR_LIGHTS)
def test_a_light_of_the_near_side_is_never_removed(kind, a, b):
    kept = []
    for W in (2048, 5712):
        img, D, light = _near_scene(kind, a, b, W)
        a_off, off, _, _ = _cut_light(img, D, W, rule=False)
        a_on, on, bg, mask = _cut_light(img, D, W, rule=True)
        # the far layer shows whatever the near layer gives up on a light
        gone = mask & (a_on < a_off - 1e-3)
        assert np.array_equal(bg[gone], img[gone]), np.abs(bg[gone] - img[gone]).max()
        assert on[..., 0][light].mean() >= off[..., 0][light].mean() - 0.05, (
            W, on[..., 0][light].mean(), off[..., 0][light].mean())
        if kind != "ramp":                              # no part of these lies beyond the cut
            assert a_on[light].mean() >= a_off[light].mean() - 0.01, (W, a_on[light].mean())
        kept.append(on[..., 0][light].mean() / 3)
    if kind != "ramp":
        assert abs(kept[0] - kept[1]) < 0.1, kept


def test_a_far_light_close_to_the_subject_is_shown_behind_it():
    # the subject near the cut and the light just past it: too close in depth for the hole to open
    # fully, so whatever it takes from the near layer must be in the far one
    W = _layers.CUT_LONG_EDGE
    img = np.full((128, W, 3), 0.02, np.float32)
    D = np.full((128, W), 1.2, np.float32)
    D[:, :100] = 0.55
    D[58:69, 101:112] = 0.62
    img[60:67, 103:110] = 3.0
    a_off = _cut_light(img, D, W, rule=False)[0]
    a_on, _, bg, mask = _cut_light(img, D, W, rule=True)
    gone = mask & (a_on < a_off - 1e-3)
    assert np.array_equal(bg[gone], img[gone])


@pytest.mark.parametrize("kind,a,b", [("patch", 9, 0.3), ("rounded", 2, 0.35), ("ramp", 94, 14)])
@pytest.mark.parametrize("cuts", [[0.6], [-0.4, 0.6], [0.6, 0.9]])
def test_a_near_light_survives_a_full_render(kind, a, b, cuts, monkeypatch):
    img, D, light = _near_scene(kind, a, b)
    zeros = np.zeros(D.shape, np.int32)

    def added():
        out = []
        for value in (3.0, 0.02):
            im = img.copy()
            im[light] = value
            out.append(_layers.render_layered(
                im, D.copy(), cuts, bright_weight=(light & (value > 1)).astype(np.float32),
                bright_thresh=1.0, gain=1.0, tensor=_toy_tensor(),
                radial_frac_map=zeros.astype(np.float32), r_centers=np.array([0.25, 0.75]),
                wedge_idx=zeros, pix_scale=1.0)[0][..., 0].astype(np.float64))
        return (out[0] - out[1]).sum()

    with_rule = added()
    monkeypatch.setattr(_layers, "_light_hole", lambda light, *a, **k: np.zeros(light.shape, np.float32))
    without = added()
    assert with_rule > 0.97 * without, with_rule / without


def test_a_light_moves_only_past_the_cuts_behind_it():
    own = np.array([0.0, 0.1, 0.1, 0.7, 0.7, 1.0, 1.2], np.float32)
    far = np.array([0.5, 0.7, 1.2, 0.8, 1.2, 1.2, 0.7], np.float32)
    assert _layers._takes(own, far, ()).tolist() == [True] * 6 + [False]
    assert _layers._takes(own, far, (0.6,)).tolist() == [False, True, True, True, True, True, False]
    assert _layers._takes(own, far, (0.6, 0.9)).tolist() == [False, True, True, False, True, True, False]
