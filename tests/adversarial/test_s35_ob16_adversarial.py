"""Adversarial probes for 895e8ff (OB-16 ruling A, user 2026-12-02): the peak
bright stamp is refused when the front pass runs.

The refusal must key on REAL front content (the float64-sign ``front_mask``
render() is handed), not on the switch or a tensor attribute; it must sit
before ``_memory_guard`` and every gather on every engine; and every
non-refused case must keep rendering byte-identically to the switch-OFF path.
Synthetic scenes only (tests/fixtures/front_engine_scenes.py).
"""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pytest

from summicron.render import convolve
from summicron.render._resolve import (
    PEAK_FRONT_REFUSAL,
    refuse_peak_front,
    resolve_stamp,
)
from summicron.render.api import RenderOptions
from tests.fixtures import front_engine_scenes as fes

N = 96


@pytest.fixture(autouse=True)
def _live_modules():
    import importlib
    globals()["convolve"] = importlib.import_module(
        "summicron.render.convolve")
    yield


def _base(light=True):
    tensor = fes.make_engine_tensor(N)
    u8 = fes.scene_image(N)
    if light:
        fes.put_light(u8, (48, 48), 15, 220)
    return tensor, u8.astype(np.float32) / 255.0


def _render(tensor, img, depth, mask, *, front_focus=True, gain=None,
            thresh=0.5, engine="reference", occ="off"):
    with contextlib.redirect_stdout(io.StringIO()):
        return convolve.render(
            img, tensor, depth_m=depth, front_focus=front_focus,
            front_mask=mask, bright_thresh=thresh, bright_stamp_gain=gain,
            engine=engine, occlusion_compositing=occ)


def _same(a, b):
    return a[0].tobytes() == b[0].tobytes() and a[1].tobytes() == b[1].tobytes()


# ---------------------------------------------------------------------------
# 1. polarity: the refusal keys on the MASK it is handed (real front content)
# ---------------------------------------------------------------------------

def test_p1_depth_in_front_but_mask_empty_renders_and_equals_off():
    """Depth says 'in front' everywhere in a block, but the mask (the
    authority produced by the signed leaf functions) is empty: no front pass,
    so peak must render and equal the switch-OFF render byte for byte."""
    tensor, img = _base()
    depth = np.full((N, N), fes.FOCUS, dtype=np.float32)
    depth[30:66, 30:66] = fes.z_for_dp(1.0)
    empty = np.zeros((N, N), dtype=bool)
    on = _render(tensor, img, depth, empty)
    off = _render(tensor, img, depth, empty, front_focus=False)
    assert _same(on, off)


def test_p2_everything_behind_focus_renders_peak():
    """Anchor/depth put every pixel behind focus: the mask derived the
    fixture way is empty and peak renders (identical to OFF)."""
    tensor, img = _base()
    depth = np.linspace(fes.FOCUS, 20.0, N * N,
                        dtype=np.float32).reshape(N, N)
    mask = depth < np.float32(fes.FOCUS - 1e-9)
    assert not mask.any()
    assert _same(_render(tensor, img, depth, mask),
                 _render(tensor, img, depth, mask, front_focus=False))


def test_p3_one_front_pixel_refuses():
    tensor, img = _base()
    depth = np.full((N, N), fes.FOCUS, dtype=np.float32)
    depth[5, 5] = fes.z_for_dp(0.4)
    mask = depth < np.float32(fes.FOCUS - 1e-9)
    assert int(mask.sum()) == 1
    with pytest.raises(ValueError) as ei:
        _render(tensor, img, depth, mask)
    assert str(ei.value) == PEAK_FRONT_REFUSAL


def test_p4_front_pixels_dark_no_light_still_refused():
    """Over-refusal by design (ruling keys on 'front pass runs', not on a
    bright front pixel): a dark front region far from any light refuses."""
    tensor, img = _base(light=False)
    depth = np.full((N, N), fes.FOCUS, dtype=np.float32)
    depth[2:6, 2:6] = fes.z_for_dp(0.6)
    mask = depth < np.float32(fes.FOCUS - 1e-9)
    with pytest.raises(ValueError):
        _render(tensor, img, depth, mask, thresh=0.99)


def test_p5_v1_tensor_with_mask_renders_equal_off():
    tensor, img = _base()
    tensor.pop("front")
    tensor["schema_version"] = "1.0"
    depth = np.full((N, N), fes.FOCUS, dtype=np.float32)
    depth[41:56, 41:56] = fes.z_for_dp(0.6)
    mask = depth < np.float32(fes.FOCUS - 1e-9)
    assert _same(_render(tensor, img, depth, mask),
                 _render(tensor, img, depth, None, front_focus=False))


def test_p6_v2_schema_but_front_block_missing_renders():
    tensor, img = _base()
    tensor.pop("front")
    depth = np.full((N, N), fes.FOCUS, dtype=np.float32)
    depth[41:56, 41:56] = fes.z_for_dp(0.6)
    mask = depth < np.float32(fes.FOCUS - 1e-9)
    assert _same(_render(tensor, img, depth, mask),
                 _render(tensor, img, depth, None, front_focus=False))


# ---------------------------------------------------------------------------
# 2. boundaries: bright_thresh sentinel, gain types, string handling
# ---------------------------------------------------------------------------

def _front_scene():
    tensor, img = _base()
    depth = np.full((N, N), fes.FOCUS, dtype=np.float32)
    depth[41:56, 41:56] = fes.z_for_dp(0.6)
    return tensor, img, depth, depth < np.float32(fes.FOCUS - 1e-9)


@pytest.mark.parametrize("thresh", [
    float(np.nextafter(1e9, 0)), 1e8, 0.0, -5.0, np.float32(0.5), 1])
def test_b1_thresh_under_sentinel_refuses(thresh):
    tensor, img, depth, mask = _front_scene()
    with pytest.raises(ValueError) as ei:
        _render(tensor, img, depth, mask, thresh=thresh)
    assert str(ei.value) == PEAK_FRONT_REFUSAL


@pytest.mark.parametrize("thresh", [1e9, 1_000_000_000, np.float32(1e9),
                                    1e12])
@pytest.mark.slow
def test_b2_thresh_at_or_over_sentinel_renders(thresh):
    tensor, img, depth, mask = _front_scene()
    u8, lin = _render(tensor, img, depth, mask, thresh=thresh)
    assert np.isfinite(lin).all()


@pytest.mark.parametrize("gain", [2, np.float32(2.0), np.int64(3), 1.0])
@pytest.mark.slow
def test_b3_numeric_gain_never_refused(gain):
    tensor, img, depth, mask = _front_scene()
    u8, lin = _render(tensor, img, depth, mask, gain=gain)
    assert np.isfinite(lin).all()


@pytest.mark.parametrize("gain", [0.0, -1.0, True, float("nan"), "l1"])
def test_b4_bad_gain_rejected_by_validator_not_turned_into_peak(gain):
    tensor, img, depth, mask = _front_scene()
    with pytest.raises(ValueError) as ei:
        _render(tensor, img, depth, mask, gain=gain)
    assert "bright_stamp_gain must be" in str(ei.value)


def test_b5_resolve_stamp_strings():
    class Opts:
        bright_stamp = "peak"
        bright_stamp_gain = None
    assert resolve_stamp(Opts).bright_stamp_gain is None
    Opts.bright_stamp = "l1"
    assert resolve_stamp(Opts).bright_stamp_gain == 2.0
    Opts.bright_stamp = "auto"
    assert resolve_stamp(Opts).bright_stamp_gain == 2.0
    Opts.bright_stamp_gain = 0.5
    assert resolve_stamp(Opts).bright_stamp_gain == 0.5


def test_b6_render_options_peak_plus_gain_rejected():
    with pytest.raises(ValueError):
        RenderOptions(image_path="x.heic", bright_stamp="peak",
                      bright_stamp_gain=2.0)


def test_b7_helper_truthiness_of_front_runs():
    # numpy bool / int truthy values behave like True
    with pytest.raises(ValueError):
        refuse_peak_front(np.bool_(True), None, 0.5)
    refuse_peak_front(np.bool_(False), None, 0.5)
    refuse_peak_front(True, 0.0, 0.5)   # 0.0 is a gain, never peak here


# ---------------------------------------------------------------------------
# 3. ordering: refusal before the memory guard (real budget, not a mock)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("engine", ["reference", "tiled"])
def test_o1_refusal_before_memory_budget(monkeypatch, engine):
    tensor, img, depth, mask = _front_scene()
    monkeypatch.setenv("ISUMMICRON_MAX_BYTES", "1")
    with pytest.raises(ValueError) as ei:
        _render(tensor, img, depth, mask, engine=engine)
    assert str(ei.value) == PEAK_FRONT_REFUSAL
    # control: with L1 the same budget raises MemoryBudgetError
    with pytest.raises(convolve.MemoryBudgetError):
        _render(tensor, img, depth, mask, engine=engine, gain=2.0)


# ---------------------------------------------------------------------------
# 4. engines: occlusion reroute to reference still refuses
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("engine", ["reference", "tiled"])
def test_e1_occlusion_on_refuses(engine):
    tensor, img, depth, mask = _front_scene()
    with pytest.raises(ValueError) as ei:
        _render(tensor, img, depth, mask, engine=engine, occ="on")
    assert str(ei.value) == PEAK_FRONT_REFUSAL


def test_e2_tiled_peak_front_free_equals_off():
    tensor, img = _base()
    depth = np.full((N, N), 3.0, dtype=np.float32)
    mask = np.zeros((N, N), dtype=bool)
    assert _same(_render(tensor, img, depth, mask, engine="tiled"),
                 _render(tensor, img, depth, mask, engine="tiled",
                         front_focus=False))


# ---------------------------------------------------------------------------
# 5. message / help text
# ---------------------------------------------------------------------------

def test_m1_cli_has_no_front_switch_so_cli_cannot_reach_refusal():
    """Ruling Q6: front_focus is API-only. The CLI argument set has no front
    switch, so the help sentence "'peak' is refused when the front pass runs"
    describes a state no CLI invocation can enter today."""
    import argparse
    from summicron.render._render_args import add_render_arguments
    p = add_render_arguments(argparse.ArgumentParser())
    flags = {s for a in p._actions for s in a.option_strings}
    assert not any("front" in f for f in flags), flags
    ns = p.parse_args(["--image", "x.heic", "--bright-stamp", "peak"])
    assert not getattr(ns, "front_focus", False)
