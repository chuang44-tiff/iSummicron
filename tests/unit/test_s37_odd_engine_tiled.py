"""s37 C2 (DEP-C3, flagged for the auditor): the tier B refusal tests for the
'tiled' engine, INVERTED into the stronger honour assertions on the same
inputs. Until C2 landed they were moved VERBATIM here by C1 (the engine stub
raised the byte-identical message that render() used to raise). Now tiled
honours ``box_parity="odd"``: it renders, is finite, differs from the tiled
legacy box where the zoomed side is even, equals it byte for byte where
nothing is zoomed, lies within the tiled HARD ceilings of the reference odd
render, and is not bit-identical to the reference (no fallback).
"""
from __future__ import annotations

import contextlib
import inspect
import io

import numpy as np
import pytest

from summicron.render import convolve as cv
from tests.adversarial.test_s37_blend_box_adversarial import FOCUS
from tests.adversarial.test_s37_blend_box_adversarial import _ramp_scene
from tests.adversarial.test_s37_blend_box_adversarial import _tensor as _adv_tensor
from tests.fixtures import tolerance
from tests.unit.test_s37_box_parity import _render, _scene, _tensor


def _within_tiled_ceilings(ref, til, tag):
    res = tolerance.evaluate(ref[1], til[1], tier="B", ref8=ref[0], test8=til[0])
    assert res["ok"], f"{tag}: {tolerance.summary(res)}"


@pytest.mark.slow
def test_odd_is_honoured_on_tiled():
    img, depth = _scene()
    t = _tensor(30)                                       # ps 0.8: back Z 12, front Z 26 (even)
    odd = _render(t, img, depth, box_parity="odd", engine="tiled")
    leg = _render(t, img, depth, engine="tiled")
    ref = _render(t, img, depth, box_parity="odd", engine="reference")
    assert np.isfinite(odd[1]).all()
    assert odd[1].tobytes() != leg[1].tobytes()            # the even-Z box really changed
    assert odd[1].tobytes() != ref[1].tobytes()            # no fallback to reference
    _within_tiled_ceilings(ref[:2], odd[:2], "odd tiled vs odd reference")


@pytest.mark.slow
def test_odd_equals_legacy_on_tiled_where_nothing_is_zoomed():
    img, depth = _scene()
    t = _tensor(24)                                        # ps 1.0: native, no zoom
    odd = _render(t, img, depth, box_parity="odd", engine="tiled")
    leg = _render(t, img, depth, engine="tiled")
    assert odd[1].tobytes() == leg[1].tobytes()
    assert odd[0].tobytes() == leg[0].tobytes()


def test_engine_signature_and_validation_on_tiled():
    from summicron.render import _engine_tiled as et
    sig = inspect.signature(et.tiled_layered_gather).parameters
    assert sig["box_parity"].default == "legacy"
    assert sig["box_parity"].kind is inspect.Parameter.KEYWORD_ONLY
    assert sig["bank_node"].default is None
    assert sig["bank_node"].kind is inspect.Parameter.KEYWORD_ONLY
    kw = {p.name: None for p in sig.values()
          if p.kind is inspect.Parameter.KEYWORD_ONLY and p.default is inspect.Parameter.empty}
    with pytest.raises(ValueError, match="box_parity must be 'legacy' or 'odd'"):
        et.tiled_layered_gather(box_parity="even", **kw)
    with pytest.raises(ValueError, match="bank_node must be None or a non-negative int"):
        et.tiled_layered_gather(box_parity="odd", bank_node=-1, **kw)


@pytest.mark.slow
@pytest.mark.parametrize("ref,ff", [(64, True), (80, False)])
def test_odd_honoured_on_tiled_even_at_native_or_folded(ref, ff):
    """Native ps (nothing to fix) or folded front_focus=False: rendered, within
    the tiled ceilings of the reference odd render."""
    img, depth = _ramp_scene()

    def go(engine, plant=True, **kw):
        with contextlib.redirect_stdout(io.StringIO()):
            out, lin = cv.render(img, _adv_tensor(ref, plant=plant), depth_m=depth, hdr_source="none",
                                 front_focus=ff,
                                 front_mask=(depth < np.float32(FOCUS)) if ff else None,
                                 engine=engine, **kw)
        return np.asarray(out), np.asarray(lin)

    odd = go("tiled", box_parity="odd")
    refo = go("reference", box_parity="odd")
    assert np.isfinite(odd[1]).all()
    assert odd[1].tobytes() != refo[1].tobytes()
    _within_tiled_ceilings(refo, odd, f"ref={ref} ff={ff}")
    if ref == 64:
        # native, nothing zoomed: odd == legacy on tiled, once the planted
        # point-like nodes (R10.4: wedge path under odd, delta under legacy)
        # are out of the tensor
        assert (go("tiled", plant=False, box_parity="odd")[1].tobytes()
                == go("tiled", plant=False)[1].tobytes())
    else:                                                   # zoomed: the box changed
        assert odd[1].tobytes() != go("tiled")[1].tobytes()
