"""Adversarial: the coarse-tensor size guard, its entry points, the GUI cap and the builder flag.

Written against f0e1281 (+ the trial petzval85 npz, md5 ff63f372...). No test pins an npz hash, so
the clean rebuild does not invalidate them. Only the public kitchen image and synthetics are used.
Found bugs are ``xfail(strict=True)``: they flip to XPASS -> FAIL once fixed.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from summicron.render import _scale_guard as sg
from summicron.render import convolve
from summicron.render._artifacts import LENS_ARTIFACTS, default_tensor_path

ROOT = Path(__file__).resolve().parents[2]
KITCHEN = ROOT / "iphoneImage" / "Demo_input.HEIC"
COARSE_PREFIX = "lens tensor is a coarse build (pitch x2), correct up to 2713 px long edge"
needs_p85 = pytest.mark.skipif("petzval85" not in LENS_ARTIFACTS, reason="petzval85 not registered")
needs_kitchen = pytest.mark.skipif(not KITCHEN.is_file(), reason="kitchen image absent")


class _PastGuard(Exception):
    """Raised by a patched depth function: the render got past the scale guard."""


def _patch_depth(monkeypatch):
    from summicron.depth import estimate

    def past(*a, **k):
        raise _PastGuard()

    for name in ("extract_lidar_depth", "estimate_depth", "load_depth_model"):
        monkeypatch.setattr(estimate, name, past)


def _tensor_copy(tmp_path, lens="35", drop=(), **extra):
    """A full, loadable copy of a shipped tensor with keys dropped / added (so load_tensor's other checks pass)."""
    with np.load(default_tensor_path(lens), allow_pickle=False) as z:
        d = {k: z[k] for k in z.files if k not in drop}
    d.update(extra)
    p = tmp_path / f"t_{lens}.npz"
    np.savez(p, **d)
    return p


# ---------------------------------------------------------------- _scale_guard maths

def test_max_long_edge_matches_renderer_expression_bruteforce():
    """For every corpus_ref 1..20000 the guard's maximum is exactly the last n the renderer would zoom."""
    for c in range(1, 20001):
        mx = sg.max_long_edge(c, 2)
        for ref in (c, float(c), np.int64(c)):
            assert sg.max_long_edge(ref, 2) == mx
        if mx > 0:
            assert max(mx, 1) / c < 0.95, c          # same float expression as convolve.render
        assert (mx + 1) / c >= 0.95, c


@pytest.mark.parametrize("h,w", [(2713, 1), (1, 2713), (2713, 2713)])
def test_2713_accepted_any_orientation(h, w):
    assert sg.refusal(h, w, 2856, 2) is None


@pytest.mark.parametrize("h,w,txt", [(2714, 1000, "this render is 1000x2714;"),
                                     (1000, 2714, "this render is 2714x1000;")])
def test_2714_refused_message_is_w_by_h(h, w, txt):
    m = sg.refusal(h, w, 2856, 2)
    assert m.startswith(COARSE_PREFIX) and txt in m


# ---------------------------------------------------------------- load_tensor validation

def test_load_tensor_pitch_mult_without_corpus_ref_is_rejected_for_that_reason(tmp_path):
    """The unit test of this rule uses an npz missing radial_edges, so it passes for the wrong reason.
    Here every other key is valid."""
    p = _tensor_copy(tmp_path, drop=("corpus_ref_long_edge",), pitch_mult=np.array(2, np.int64))
    with pytest.raises(convolve.TensorValidationError, match="requires corpus_ref_long_edge"):
        convolve.load_tensor(p)


def test_load_tensor_full_copy_with_pitch_mult_2_loads(tmp_path):
    p = _tensor_copy(tmp_path, pitch_mult=np.array(2, np.int64))
    t = convolve.load_tensor(p)
    assert t["pitch_mult"] == 2


@pytest.mark.parametrize("pm", [1.5, 1.9, 2.7])
def test_load_tensor_rejects_fractional_pitch_mult(tmp_path, pm):
    p = _tensor_copy(tmp_path, pitch_mult=np.array(pm))
    with pytest.raises(convolve.TensorValidationError):
        convolve.load_tensor(p)


@pytest.mark.parametrize("pm", [1.5, 1.9, 0, -1, float("nan"), np.array([2]), True])
def test_guard_refuses_bad_pitch_mult_not_silently_full_pitch(pm):
    with pytest.raises(ValueError):
        sg.refusal(10, 3000, 2856, pm)


# ---------------------------------------------------------------- CLI end to end (subprocess)

def _cli(*args, tmp_path):
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    env.pop("ISUMMICRON_DEBUG", None)
    return subprocess.run([sys.executable, "-m", "summicron.render.convolve", *args,
                           "--out-dir", str(tmp_path / "out")],
                          cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)


@needs_p85
@needs_kitchen
@pytest.mark.slow
@pytest.mark.parametrize("engine", ["reference", "tiled", "gpu"])
def test_cli_native_petzval85_one_render_line_exit_2(tmp_path, engine):
    r = _cli("--image", str(KITCHEN), "--lens", "petzval85", "--focus-xy", "0.40", "0.39",
             "--engine", engine, tmp_path=tmp_path)
    lines = [ln for ln in r.stderr.splitlines() if ln.strip()]
    assert r.returncode == 2, r.stderr
    assert len(lines) == 1 and lines[0].startswith("render: " + COARSE_PREFIX), r.stderr
    assert not (tmp_path / "out").exists() or not any((tmp_path / "out").iterdir())


@needs_p85
@needs_kitchen
@pytest.mark.slow
def test_cli_downres_2714_refused_with_actual_shape(tmp_path):
    r = _cli("--image", str(KITCHEN), "--lens", "petzval85", "--focus-xy", "0.40", "0.39",
             "--downres", "2714", tmp_path=tmp_path)
    assert r.returncode == 2 and "render: " + COARSE_PREFIX in r.stderr and "this render is 2036x2714;" in r.stderr  # kitchen is portrait (h 5712, w 4284)


@needs_kitchen
@pytest.mark.slow
def test_cli_tensor_coarse_without_corpus_ref_is_one_line_exit_2(tmp_path):
    p = _tensor_copy(tmp_path, drop=("corpus_ref_long_edge",), pitch_mult=np.array(2, np.int64))
    r = _cli("--image", str(KITCHEN), "--tensor", str(p), "--focus-xy", "0.40", "0.39", tmp_path=tmp_path)
    lines = [ln for ln in r.stderr.splitlines() if ln.strip()]
    assert r.returncode == 2 and len(lines) == 1 and lines[0].startswith("render: "), r.stderr
    assert "Traceback" not in r.stderr


# ---------------------------------------------------------------- pipeline: accept side reaches depth

def _render_opts(**kw):
    from summicron.render.api import RenderOptions

    return RenderOptions(focus_xy=(0.40, 0.39), save=False, **kw)


@needs_p85
@needs_kitchen
@pytest.mark.slow
@pytest.mark.parametrize("engine", ["reference", "tiled", "gpu"])
def test_pipeline_2713_passes_guard_2714_refused(monkeypatch, engine):
    from summicron.render.api import render_image

    _patch_depth(monkeypatch)
    with pytest.raises(_PastGuard):
        render_image(_render_opts(image_path=KITCHEN, lens="petzval85", downres=2713, engine=engine))
    with pytest.raises(ValueError, match="this render is 2036x2714;"):
        render_image(_render_opts(image_path=KITCHEN, lens="petzval85", downres=2714, engine=engine))


@needs_p85
@pytest.mark.slow
@pytest.mark.parametrize("long_edge,ok", [(2713, True), (2714, False)])
def test_pipeline_portrait_png(monkeypatch, tmp_path, long_edge, ok):
    from PIL import Image

    from summicron.render.api import render_image

    rng = np.random.default_rng(0)
    p = tmp_path / "portrait.png"
    Image.fromarray(rng.integers(0, 255, (long_edge, 1200, 3), dtype=np.uint8)).save(p)
    _patch_depth(monkeypatch)
    if ok:   # the monocular fallback wraps the sentinel in a ValueError: either way the guard was passed
        with pytest.raises((_PastGuard, ValueError), match="|_PastGuard") as ei:
            render_image(_render_opts(image_path=p, lens="petzval85"))
        assert ei.type is _PastGuard or "_PastGuard" in str(ei.value), ei.value
    else:
        with pytest.raises(ValueError, match=f"this render is 1200x{long_edge};"):
            render_image(_render_opts(image_path=p, lens="petzval85"))


@needs_kitchen
@pytest.mark.slow
@pytest.mark.parametrize("lens", ["35", "50"])
def test_full_pitch_lenses_never_refused_at_native(monkeypatch, lens):
    from summicron.render.api import render_image

    _patch_depth(monkeypatch)
    with pytest.raises(_PastGuard):
        render_image(_render_opts(image_path=KITCHEN, lens=lens))


@needs_kitchen
@pytest.mark.slow
def test_coarse_tensor_file_refused_and_accepted(monkeypatch, tmp_path):
    """--tensor with a pitch_mult-2 file (a copy of the shipped petzval85 facts)."""
    if "petzval85" not in LENS_ARTIFACTS:
        pytest.skip("petzval85 not registered")
    from summicron.render.api import render_image

    p = tmp_path / "coarse.npz"
    p.write_bytes(default_tensor_path("petzval85").read_bytes())
    with pytest.raises(ValueError, match="this render is 2036x2714;"):
        render_image(_render_opts(image_path=KITCHEN, tensor_path=p, downres=2714))
    _patch_depth(monkeypatch)
    with pytest.raises(_PastGuard):
        render_image(_render_opts(image_path=KITCHEN, tensor_path=p, downres=2713))


@pytest.mark.parametrize("lens", ["35", "50"])
def test_full_pitch_tensor_dicts_refused_only_above_24mp(lens):
    t = convolve.load_tensor(default_tensor_path(lens))
    assert "pitch_mult" not in t
    ref, pm = t["corpus_ref_long_edge"], t.get("pitch_mult", 1)
    assert sg.refusal(4284, 5712, ref, pm) is None
    assert "largest supported size" in sg.refusal(9000, 12000, ref, pm)


# ---------------------------------------------------------------- no upscale at small sizes

@needs_p85
@pytest.mark.parametrize("long_edge", [64, 256, 512, 1024, 2048, 2713])
def test_petzval85_kernels_only_shrink(long_edge):
    t = convolve.load_tensor(default_tensor_path("petzval85"))
    ps = long_edge / t["corpus_ref_long_edge"]
    assert ps < 0.95
    kH = t["kernels"].shape[-1]
    k = max(3, int(round(kH * ps)) | 1)
    assert 3 <= k <= kH


# ---------------------------------------------------------------- GUI (photo edges just above the cap)

COARSE = "50"   # a registry lens patched to look coarse (as in tests/unit/test_s41_gui_lens_limit.py)


@pytest.fixture
def coarse(monkeypatch):
    from summicron.gui import _core

    real = _core._tensor_shapes

    def shapes(lens_id):
        t = dict(real(lens_id))
        if lens_id == COARSE:
            t.update(pitch_mult=2, corpus_ref=2856.0)
        return t

    monkeypatch.setattr(_core, "_tensor_shapes", shapes)


@pytest.mark.parametrize("long_edge", [2049, 2112, 2713])
@pytest.mark.parametrize("size", ["full", "auto", 2048])
def test_real_and_stub_photo_just_above_cap(coarse, tmp_path, monkeypatch, long_edge, size):
    monkeypatch.setattr("summicron.gui._core.physical_memory_bytes", lambda: 64 * 2**30)
    import time

    monkeypatch.syspath_prepend(str(ROOT / "tests" / "unit"))
    from _s36_helpers import FakePool, events, make_bridge, make_real, wait_for

    b, pool, o = make_real(tmp_path, monkeypatch, pool=FakePool(shape=(240, 320)), size=(1000, long_edge))
    try:
        r = b.startFullSize({"imageId": o["imageId"], "lensId": COARSE, "focusXY": [0.4, 0.4], "size": size})
        wait_for(lambda: any(e["type"] in ("done", "error") and e.get("jobId") == r["jobId"] for e in events(b)), 15)
        time.sleep(0.05)
        done = [e for e in events(b, "done") if e["jobId"] == r["jobId"]]
        notes = [e["code"] for e in events(b, "note") if e.get("jobId") == r["jobId"] and e["code"] in ("reduced", "lens-limit")]
        assert pool.reqs[-1]["downres"] == 2048 and done[0]["reducedBy"] == "lens-limit" and notes == ["lens-limit"]
    finally:
        b._close()
    s, _ = make_bridge(tmp_path / "stub")
    try:
        from summicron.gui import bridge as br

        job = br._Job("full", "x", COARSE, (0.4, 0.4), size)
        px = s._target_px(job, False, long_edge, 1000)
        assert px == 2048 and s._reduced_by(job, px, False, long_edge, 1000) == "lens-limit"
    finally:
        s._close()


def test_lens_cap_px_asserts_for_a_coarse_lens_below_2048(monkeypatch):
    """The design mandates the assert; recorded so a future coarse lens with max < 2048 is a known crash
    of listLenses, not a silent cap (a note, not a defect)."""
    from summicron.gui import _core

    monkeypatch.setattr(_core, "_tensor_shapes", lambda lid: {"corpus_ref": 2000.0, "pitch_mult": 2})
    with pytest.raises(AssertionError, match="above the lens maximum 1899"):
        _core.lens_cap_px("x")
