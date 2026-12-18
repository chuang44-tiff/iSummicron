"""s37 C3 (DEP-C3, flagged for the auditor): the contract FLIP of the tier B
refusal tests for the 'gpu' engine.

C1 moved three refusal tests here verbatim (``test_odd_is_refused_on_tiled_and_gpu``,
``test_engine_stubs_raise_on_non_legacy``,
``test_odd_refused_on_fast_engines_even_at_native_or_folded``). C3 makes the gpu
engine honour ``box_parity="odd"``, so each is replaced by the stronger honour
assertion on the SAME inputs (same scenes, same tensors, same parametrisation):

* the render is finite;
* it differs from the gpu legacy-box render where Z is even;
* it equals the gpu legacy-box render byte for byte (same process) where
  nothing is zoomed;
* it lies inside the gpu HARD ceilings (tier C: max e 1e-4, p99.9 1e-5,
  energy 1e-5, u8 1, PSNR >= 70 dB, full frame and annulus) of the
  REFERENCE odd render;
* it is NOT bit-identical to the reference (no fallback).

The keyword-only ``box_parity`` signature assertion stays (fast, mlx-free).
The rendering tests are ``gpu``-marked and use the ``_need_gpu`` guard
(``ISUMMICRON_REQUIRE_GPU=1`` turns a missing engine into a failure).
"""
from __future__ import annotations

import contextlib
import inspect
import io
import os

import numpy as np
import pytest

from summicron.render import convolve as cv
from tests.adversarial.test_s37_blend_box_adversarial import FOCUS
from tests.adversarial.test_s37_blend_box_adversarial import _ramp_scene
from tests.adversarial.test_s37_blend_box_adversarial import _tensor as _adv_tensor
from tests.fixtures import tolerance
from tests.unit.test_s37_box_parity import _render, _scene, _tensor

_REQUIRE_GPU = os.environ.get("ISUMMICRON_REQUIRE_GPU") == "1"


def _need_gpu():
    from summicron.render import _engine_gpu
    reason = _engine_gpu.availability()
    if reason is not None:
        if _REQUIRE_GPU:
            pytest.fail("ISUMMICRON_REQUIRE_GPU=1 but the gpu engine is "
                        f"unavailable: {reason}")
        pytest.skip(f"gpu engine unavailable on this machine: {reason}")


def _honour_checks(lin_ref_odd, lin_gpu_odd, lin_gpu_leg, *, zoomed):
    assert np.isfinite(lin_gpu_odd).all()
    res = tolerance.evaluate(lin_ref_odd, lin_gpu_odd, tier="C")
    assert res["ok"], tolerance.summary(res)
    assert lin_gpu_odd.tobytes() != lin_ref_odd.tobytes(), "gpu must not be bit-identical to the reference"
    if zoomed:
        assert lin_gpu_odd.tobytes() != lin_gpu_leg.tobytes(), "odd must change the gpu render where Z is even"
    else:
        assert lin_gpu_odd.tobytes() == lin_gpu_leg.tobytes(), "odd must equal legacy where nothing is zoomed"


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("ref,zoomed", [(30, True), (24, False)])
def test_odd_is_honoured_on_gpu(ref, zoomed):
    """Flip of ``test_odd_is_refused_on_tiled_and_gpu`` (24 x 16 frame; ref 30
    = ps 0.8, even Z; ref 24 = ps 1.0, nothing zoomed)."""
    _need_gpu()
    img, depth = _scene()
    t = _tensor(ref)
    _, ro, _ = _render(t, img, depth, box_parity="odd", engine="reference")
    _, go, _ = _render(t, img, depth, box_parity="odd", engine="gpu")
    _, gl, _ = _render(t, img, depth, engine="gpu")
    _, gl2, _ = _render(t, img, depth, box_parity="legacy", engine="gpu")
    assert gl.tobytes() == gl2.tobytes()
    _honour_checks(np.asarray(ro), np.asarray(go), np.asarray(gl), zoomed=zoomed)


def test_engine_signatures_honour_odd():
    """Flip of ``test_engine_stubs_raise_on_non_legacy`` (mlx-free): the gpu
    gather and front call keep the keyword-only ``box_parity`` (default
    legacy) and no longer raise the tier-B refusal; bad values still raise."""
    from summicron.render import _engine_gpu as eg

    sig = inspect.signature(eg.gpu_layered_gather).parameters
    assert sig["box_parity"].default == "legacy"
    assert sig["box_parity"].kind is inspect.Parameter.KEYWORD_ONLY
    assert sig["_bank_node"].default is None
    assert sig["_bank_node"].kind is inspect.Parameter.KEYWORD_ONLY
    fs = inspect.signature(eg.gpu_front_call).parameters
    assert fs["box_parity"].default == "legacy"
    assert fs["box_parity"].kind is inspect.Parameter.KEYWORD_ONLY
    kw = {p.name: None for p in sig.values()
          if p.kind is inspect.Parameter.KEYWORD_ONLY and p.default is inspect.Parameter.empty}
    with pytest.raises(ValueError, match="box_parity must be 'legacy' or 'odd'"):
        eg.gpu_layered_gather(box_parity="bogus", **kw)
    with pytest.raises(ValueError, match="bank_node must be None or a non-negative int"):
        eg.gpu_layered_gather(box_parity="odd", _bank_node=-1, **kw)
    try:
        eg.gpu_layered_gather(box_parity="odd", **kw)
    except ValueError as e:                            # reaches later validation
        assert "not supported" not in str(e)
    except Exception:                                  # kw are None: any later failure is fine
        pass


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("ref,ff,plant", [(64, True, True), (64, True, False), (80, False, True)])
def test_odd_honoured_on_gpu_at_native_or_folded(ref, ff, plant):
    """Flip of ``test_odd_refused_on_fast_engines_even_at_native_or_folded``:
    native ps (ref 64 -> ps 1.0, nothing to fix) or folded
    ``front_focus=False`` (ref 80, ps 0.8).

    DEVIATION (for the auditor): the original inputs plant point-like nodes
    (peak/sum 0.8). Under odd those take the 8-wedge path (R10.4) in the
    reference too (measured: reference odd != reference legacy at ref 64 with
    the plant), so "odd == legacy where nothing is zoomed" is asserted on the
    unplanted tensor (plant=False) and the planted row asserts the ceilings
    and that gpu differs from the reference only inside them."""
    _need_gpu()
    img, depth = _ramp_scene()
    t = _adv_tensor(ref, plant=plant)

    def run(engine, **kw):
        with contextlib.redirect_stdout(io.StringIO()):
            _o, lin = cv.render(img, t, depth_m=depth, hdr_source="none", front_focus=ff,
                                front_mask=(depth < np.float32(FOCUS)) if ff else None,
                                engine=engine, **kw)
        return np.asarray(lin)

    ro = run("reference", box_parity="odd")
    go = run("gpu", box_parity="odd")
    gl = run("gpu")
    if ref == 64 and plant:
        assert np.isfinite(go).all()
        res = tolerance.evaluate(ro, go, tier="C")
        assert res["ok"], tolerance.summary(res)
        assert go.tobytes() != ro.tobytes()
        return
    _honour_checks(ro, go, gl, zoomed=(ref == 80))
