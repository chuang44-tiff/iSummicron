"""s35 B3: the section 2.8 memory model for the front-over composite.

locked-spec-s35-composite.md 2.8: the ``front`` phase of
``_estimate_peak_breakdown`` is the composite's resident set (post-snap
planes + V2b buffers and spectra + per-slab front buffers/spectra/kernel
FFT scratch + C_F/A_F/omega + the composite tail) and the total stays

    total = pipeline + max(prep, gather, over, front) + base

The FRONT-FREE contract is untouched: with ``front_slabs=0`` the dict --
keys and every value -- is the Tier A / pre-B3 dict (the existing tests and
the canonical bench read it), and the SECOND guard call (front_any only) is
the only path that ever asks for the front phase. The RSS comparison is
slow (a real ~1024x2 front render); the estimator must never UNDER-estimate
the render's growth.
"""
from __future__ import annotations

import contextlib
import io
import os
import resource
import sys
import tracemalloc

import numpy as np
import pytest

from summicron.render import convolve

from tests.unit.test_s35_front_composite import (
    FOCUS, N, block_scene, make_tensor_dict, render_it,
)

_GIB = 1024 ** 3


def _est(**kw):
    return convolve._estimate_peak_breakdown(2048, 2048, 11, **kw)


def test_front_slabs_zero_dict_is_unchanged():
    """2.8: no front request -> the exact pre-B3 dict (no ``front`` key,
    the 6-key set and the original max over prep/gather/over)."""
    est = _est()
    assert set(est) == {"pipeline", "prep", "gather", "over", "base",
                        "total"}
    assert est["over"] == 0
    assert est["total"] == (est["pipeline"] + max(est["prep"],
                                                  est["gather"], 0)
                            + est["base"])
    est_on = _est(occlusion=True)
    assert "front" not in est_on
    assert est_on["total"] == (est_on["pipeline"] + max(est_on["prep"],
                                                        est_on["gather"],
                                                        est_on["over"])
                               + est_on["base"])


def test_front_phase_counts_and_total_uses_the_max():
    """2.8 with a front request: the ``front`` key appears, is positive and
    the total takes the max over all four phases (never a sum)."""
    est = _est(front_slabs=12, front_kernel_size=203)
    assert set(est) == {"pipeline", "prep", "gather", "over", "base",
                        "front", "total"}
    assert est["front"] > 0
    assert est["total"] == (est["pipeline"]
                            + max(est["prep"], est["gather"], est["over"],
                                  est["front"]) + est["base"])
    # The V2b half (back planes + spectra held across the gathers) and the
    # per-slab front half both dominate their naive floors:
    P = 2048 * 2048 * 4
    assert est["front"] > 9 * P          # padded planes held through V2b
    # front must exceed the OFF-only gather for a wide front box, so the
    # second guard call can actually bite (A5's reason to exist):
    est_f = _est(front_slabs=12, front_kernel_size=401)
    assert est_f["front"] > est["gather"]
    assert est_f["total"] > _est()["total"]


def test_guard_error_names_the_front_pass_only_for_front(monkeypatch):
    """A5/E7: the SECOND guard call (front_any only) is the one that can
    newly raise, and its error carries ", front pass"; the budget is set
    between the front-free total and the front total, so the front-free
    render must still complete (E7: front-free renders are guarded exactly
    as before)."""
    t1 = convolve._estimate_peak_breakdown(N, N, 11, kernel_size=15)["total"]
    t2 = convolve._estimate_peak_breakdown(N, N, 11, kernel_size=15,
                                           front_slabs=5,
                                           front_kernel_size=31)["total"]
    assert t2 > t1, "the front phase must bite at this geometry"
    monkeypatch.setattr(convolve, "_budget_bytes", lambda: (t1 + t2) // 2)
    tensor, u8, depth, mask = block_scene(0.3, light=5, seed=97)
    with pytest.raises(RuntimeError) as ei_front:
        with contextlib.redirect_stdout(io.StringIO()):
            render_it(tensor, u8, depth, mask)
    assert "front pass" in str(ei_front.value)
    with contextlib.redirect_stdout(io.StringIO()):   # E7: front-free fine
        render_it(tensor, u8, depth, None, front_focus=False)


def test_front_free_guard_emits_the_single_budget_line():
    """E7: the second guard call never re-emits the budget line -- a front
    render with a sink shows exactly ONE Memory-budget line."""
    tensor, u8, depth, mask = block_scene(0.3, light=5, seed=101)
    lines = []
    with contextlib.redirect_stdout(io.StringIO()):
        render_it(tensor, u8, depth, mask, on_progress=lines.append)
    assert sum(1 for line in lines
               if line.startswith("  Memory budget:")) == 1


# ---------------------------------------------------------------------------
# C6R / OB-9 (RULINGS 2026-11-22 OC-1, 2026-11-26 STOP-2/STOP-5; probe-ob9.md
# "C6R" and "C7b"): the front-phase estimate BOUNDS the MEASURED peak RSS of
# switch-ON renders. Every value below is a measured maximum resident set
# size (/usr/bin/time -l) of the FINAL C7b tree, WORST engine of the row
# (reference; tiled and gpu are lower), kitchen scene Demo_input.HEIC, the
# SECOND guard call's defaults (d=11, n_radial=12, occlusion=False,
# front_slabs = F+1 = 13). Fit sizes: 2048, 3072, native; the 4096 rows are
# HELD OUT (not used to set the constants). Sources, GiB = 2^30:
#   2048 lens 35, native lens 35 / 50: runs/s35_front/c7b/chainA.log
#     (reference 3042869248, 12218286080, 12503826432 bytes)
#   3072 lens 35, 4096 lens 35 / 50: runs/s35_front/c6r2/chainA.log
#     (reference 4.571, 6.313, 6.524 GiB; chainB.log tiled / gpu lower)
# ---------------------------------------------------------------------------

_GIB_F = float(_GIB)

# (h, w, kernel_size, front_kernel_size, measured peak RSS GiB, fit?)
_MEASURED_FRONT_ROWS = [
    (2048, 1536, 67, 91, 3042869248 / _GIB_F, True),     # lens 35, ref
    (3072, 2304, 99, 135, 4.571, True),                  # lens 35, ref
    (5712, 4284, 183, 251, 12218286080 / _GIB_F, True),  # lens 35, ref
    (5712, 4284, 183, 243, 12503826432 / _GIB_F, True),  # lens 50, ref
    (4096, 3072, 133, 181, 6.313, False),                # lens 35 held out
    (4096, 3072, 133, 175, 6.524, False),                # lens 50 held out
]


def _front_est(h, w, kernel_size, front_kernel_size):
    """The SECOND (front) guard call's estimate, default switch-ON path."""
    return convolve._estimate_peak_bytes(
        h, w, 11, kernel_size=kernel_size,
        front_slabs=13, front_kernel_size=front_kernel_size,
    )


@pytest.mark.parametrize("h,w,ks,fks,measured_gib,fit", _MEASURED_FRONT_ROWS)
def test_front_estimate_bounds_the_measured_peak(h, w, ks, fks,
                                                 measured_gib, fit):
    """Estimate >= 0.98 x the measured peak RSS on every fit row and on the
    held-out 4096 rows (a size not used to set the constants)."""
    est = _front_est(h, w, ks, fks)
    assert est >= 0.98 * measured_gib * _GIB, (
        f"{h}x{w} K{ks} F{fks} fit={fit}: estimate {est / _GIB:.3f} GiB "
        f"< 0.98 x measured {measured_gib:.3f} GiB")


@pytest.mark.parametrize("h,w,ks,fks,measured_gib,fit", _MEASURED_FRONT_ROWS)
def test_front_estimate_not_wildly_over_the_measured_peak(h, w, ks, fks,
                                                          measured_gib, fit):
    """The estimate is not wildly over the measurement: estimate / measured
    <= 1.10 on every row, fit and held-out."""
    est = _front_est(h, w, ks, fks)
    ratio = est / (measured_gib * _GIB)
    assert ratio <= 1.10, (
        f"{h}x{w} K{ks} F{fks}: estimate/measured = {ratio:.4f} > 1.10")


def test_held_out_size_is_not_a_fit_size():
    """The held-out rows use a size (4096) absent from the fit rows."""
    fit_sizes = {max(r[0], r[1]) for r in _MEASURED_FRONT_ROWS if r[5]}
    held = {max(r[0], r[1]) for r in _MEASURED_FRONT_ROWS if not r[5]}
    assert held and not (held & fit_sizes)


def test_front_slabs_zero_estimates_are_unchanged():
    """C6: the measured-RSS terms are front-branch only; the front-free
    (default, switch OFF) totals keep their exact pre-C6 values."""
    native = convolve._estimate_peak_bytes(5712, 4284, 11, kernel_size=183)
    assert round(native / _GIB, 3) == 9.391, native / _GIB
    k2048 = convolve._estimate_peak_bytes(2048, 1536, 11, kernel_size=67)
    assert round(k2048 / _GIB, 3) == 2.079, k2048 / _GIB


def test_native_front_render_fits_the_budget():
    """C6R (RULINGS 2026-11-26): the native switch-ON render fits the
    budget (12 GiB then, 12.5 since 2026-12-23). The measured native peak RSS of every engine
    is <= 12 GiB (reference 11.38 / 11.65, tiled 10.19 / 9.97, gpu 10.83 /
    10.84 GiB, probe-ob9.md C7b), the second guard ADMITS native front
    scenes by default, and its estimate bounds the recorded measurement.
    No env override."""
    assert convolve.MAX_BYTES == 25 * _GIB // 2
    assert os.environ.get("ISUMMICRON_MAX_BYTES") is None
    native_rows = [r for r in _MEASURED_FRONT_ROWS if r[0] == 5712]
    assert native_rows
    for h, w, ks, fks, measured_gib, _fit in native_rows:
        assert measured_gib * _GIB <= convolve.MAX_BYTES   # measured fits
        est = _front_est(h, w, ks, fks)
        assert est >= 0.98 * measured_gib * _GIB
        assert est <= convolve.MAX_BYTES, (
            f"native front K{ks}/F{fks} estimate {est / _GIB:.3f} GiB "
            f"exceeds the {convolve.MAX_BYTES / _GIB:.1f} GiB budget")
        convolve._memory_guard(h, w, 11, kernel_size=ks,
                               front_slabs=13, front_kernel_size=fks)
    # the original Tier B contract geometry (DC-9: 3024 x 4032, front K 203)
    convolve._memory_guard(3024, 4032, 11, kernel_size=183,
                           front_slabs=13, front_kernel_size=203)
    # and a real switch-ON scene still renders under the default budget
    tensor, u8, depth, mask = block_scene(0.3, light=5, seed=17)
    with contextlib.redirect_stdout(io.StringIO()):
        render_it(tensor, u8, depth, mask)


# ---------------------------------------------------------------------------
# slow: the estimator must never under-estimate a real front render
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_estimator_bounds_a_real_front_render():
    """1024^2 hand-built front render: the projected total must be >= both
    the tracemalloc peak and the RSS growth the render actually caused
    (estimator >= reality; the 12 GiB budget only works if this holds)."""
    n = 1024
    tensor = make_tensor_dict()
    rng = np.random.default_rng(5)
    u8 = rng.integers(0, 256, size=(n, n, 3), dtype=np.uint8)
    depth = np.full((n, n), FOCUS, dtype=np.float32)
    depth[400:640, 380:700] = np.float32(1.0 / (1.0 / FOCUS + 0.3))
    mask = depth < np.float32(FOCUS - 1e-9)
    ks = int(tensor["kernels"].shape[-1])
    fks = int(tensor["front"]["box"])
    d = int(tensor["kernels"].shape[1])
    est = convolve._estimate_peak_breakdown(
        n, n, d, kernel_size=ks, front_slabs=5, front_kernel_size=fks,
    )
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_scale = 1 if sys.platform == "darwin" else 1024   # Linux: KB
    tracemalloc.start()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            render_it(tensor, u8, depth, mask)
        _cur, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert est["total"] >= peak, (est["total"], peak)
    assert est["total"] >= (rss1 - rss0) * rss_scale, (
        est["total"], (rss1 - rss0) * rss_scale)
