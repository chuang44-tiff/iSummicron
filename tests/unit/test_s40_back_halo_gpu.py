"""s40 T2 (item 10): the gpu engine's back_halo (H-a) port.

``gpu``-marked rows (run in ``isummicron-gpu`` with ``ISUMMICRON_REQUIRE_GPU=1``;
a missing engine FAILS there): halo on vs the reference within the Tier C
ceilings (full frame and annulus), off unchanged (byte-identical), an identity
mask changes nothing, and a depth cliff differs on vs off through the masked
tile pass.

The gpu "on" refusal is gone (resolver and RenderOptions), so every row
runs through the normal path: ``cv.render(engine="gpu", back_halo="on")`` and
``render_image(RenderOptions(engine="gpu", back_halo="on"))``.
"""
from __future__ import annotations

import inspect
import os

import numpy as np
import pytest

from tests.fixtures import halo_truth as ht
from tests.fixtures import tolerance

_REQUIRE_GPU = os.environ.get("ISUMMICRON_REQUIRE_GPU") == "1"


def _need_gpu():
    from summicron.render import _engine_gpu
    reason = _engine_gpu.availability()
    if reason is not None:
        if _REQUIRE_GPU:
            pytest.fail(f"ISUMMICRON_REQUIRE_GPU=1 but the gpu engine is unavailable: {reason}")
        pytest.skip(f"gpu engine unavailable on this machine: {reason}")


@pytest.fixture
def _gpu_ok():
    _need_gpu()


def _tier_c(ref, got):
    res = tolerance.evaluate(ref, got, "C", tolerance.to_u8(ref), tolerance.to_u8(got))
    assert res["ok"], tolerance.summary(res)


def test_gpu_gather_signature_carries_src_mask():
    """Fast, mlx-free: the gpu gather and its body take the halo inputs."""
    from summicron.render import _engine_gpu as eg
    from summicron.render import convolve as cv
    assert "src_mask" in inspect.signature(eg.gpu_layered_gather).parameters
    assert inspect.signature(eg.gpu_layered_gather).parameters["src_mask"].default is None
    assert "src_mask" in inspect.signature(cv._layered_gather_diffuse).parameters
    assert inspect.signature(eg._gather_body).parameters["halo"].default is None


@pytest.mark.gpu
@pytest.mark.parametrize("lens", ["35", "50"])
@pytest.mark.parametrize("which", ["rim", "ramp", "strip"])
def test_gpu_halo_on_matches_reference_tier_c(_gpu_ok, lens, which):
    sc = ht.syn2(which, lens)
    ref = ht.render_lin(sc.im, sc.depth, lens, halo="on", engine="reference")
    got = ht.render_lin(sc.im, sc.depth, lens, halo="on", engine="gpu")
    _tier_c(ref, got)


@pytest.mark.gpu
@pytest.mark.parametrize("val", [8.0, 100.0])
def test_gpu_halo_on_lights_match_reference_tier_c(_gpu_ok, val):
    c = ht.lights_case("35", "ramp", 3, 1, val)
    ref = ht.render_lin(c.im, c.depth, "35", halo="on", engine="reference")
    got = ht.render_lin(c.im, c.depth, "35", halo="on", engine="gpu")
    _tier_c(ref, got)


@pytest.mark.gpu
def test_gpu_halo_on_matches_reference_on_the_cliff_and_hair(_gpu_ok):
    sc = ht.c2_scene()
    _tier_c(ht.render_lin(sc.im, sc.depth, "35", halo="on", engine="reference"),
            ht.render_lin(sc.im, sc.depth, "35", halo="on", engine="gpu"))
    h = ht.hair_scene("35", 2, 6)
    _tier_c(ht.render_lin(h.im, h.depth, "35", halo="on", engine="reference"),
            ht.render_lin(h.im, h.depth, "35", halo="on", engine="gpu"))


@pytest.mark.gpu
def test_gpu_off_is_byte_identical_to_the_default_and_to_src_mask_none(_gpu_ok):
    from summicron.render import _engine_gpu as eg
    sc = ht.syn2("rim", "35")
    base = ht.render_lin(sc.im, sc.depth, "35", halo="off", engine="gpu")
    again = ht.render_lin(sc.im, sc.depth, "35", halo="off", engine="gpu")
    assert base.tobytes() == again.tobytes()
    orig = eg.gpu_layered_gather
    seen = []

    def wrapped(**k):
        seen.append(k.get("src_mask", "absent"))
        k["src_mask"] = None
        return orig(**k)

    eg.gpu_layered_gather, saved = wrapped, eg.gpu_layered_gather
    try:
        none = ht.render_lin(sc.im, sc.depth, "35", halo="off", engine="gpu")
    finally:
        eg.gpu_layered_gather = saved
    assert seen and all(s == "absent" for s in seen)   # off passes no src_mask at all
    assert none.tobytes() == base.tobytes()


@pytest.mark.gpu
def test_gpu_identity_mask_runs_todays_job(_gpu_ok, monkeypatch):
    """Flat depth at the last node: dsrc / D_d == 1 for every weighted slab, so M == 1
    on every tile and the masked tile pass must never run; on == off byte for byte."""
    from summicron.render import _engine_gpu as eg
    calls = []
    real = eg._windows_masked
    monkeypatch.setattr(eg, "_windows_masked", lambda *a, **k: calls.append(1) or real(*a, **k))
    sc = ht.syn2("rim", "35")
    depth = np.full(sc.depth.shape, 20.0, np.float32)
    off = ht.render_lin(sc.im, depth, "35", halo="off", engine="gpu")
    on = ht.render_lin(sc.im, depth, "35", halo="on", engine="gpu")
    assert not calls
    assert on.tobytes() == off.tobytes()


@pytest.mark.gpu
def test_gpu_depth_cliff_differs_on_vs_off_and_uses_the_masked_pass(_gpu_ok, monkeypatch):
    from summicron.render import _engine_gpu as eg
    calls = []
    real = eg._windows_masked
    monkeypatch.setattr(eg, "_windows_masked", lambda *a, **k: calls.append(1) or real(*a, **k))
    sc = ht.syn2("rim", "35")
    off = ht.render_lin(sc.im, sc.depth, "35", halo="off", engine="gpu")
    n0 = len(calls)
    on = ht.render_lin(sc.im, sc.depth, "35", halo="on", engine="gpu")
    assert n0 == 0 and len(calls) > 0
    assert float(np.abs(on - off).max()) > 1e-2
    assert np.isfinite(on).all()


@pytest.mark.gpu
def test_gpu_back_halo_on_validates_and_renders_through_the_normal_path(_gpu_ok, tmp_path):
    """RenderOptions(engine="gpu", back_halo="on") validates; the resolver admits it and
    the render goes through the production gather (masked pass entered) via render_image."""
    from summicron.render import _engine_gpu as eg
    from summicron.render import _resolve
    from summicron.render.api import RenderOptions
    assert _resolve.resolve_back_halo("on", "off", "tent", "gpu", True) == "on"
    assert _resolve.resolve_back_halo("auto", "off", "tent", "gpu", True) == "auto"
    img = os.path.join(os.path.dirname(__file__), "..", "..", "iphoneImage", "Demo_input.HEIC")
    if not os.path.exists(img):
        pytest.skip("kitchen image not present")
    opts = RenderOptions.canonical_bench(img, (0.40, 0.39), back_halo="on", engine="gpu",
                                         downres=1024, return_linear=True, save=False)
    assert opts.engine == "gpu" and opts.back_halo == "on"
    calls = []
    real = eg._windows_masked
    from unittest import mock
    from summicron.render.api import render_image
    with mock.patch.object(eg, "_windows_masked", lambda *a, **k: calls.append(1) or real(*a, **k)):
        res = render_image(opts)
    assert calls and np.isfinite(res.output_linear).all()
