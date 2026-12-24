"""s40 (0.5.5): the memory model of ``back_halo`` (locked-spec-r9.md items 5, G-M1R).

Pattern of ``test_s35_front_memory.py``: the estimate must bound the measured peak RSS
(A2.3 / G-M1R: estimate >= measured) and not be runaway over it (<= 1.5 x sanity bound, not
a spec gate). FAST rows pin the estimator's structure; the SLOW rows measure a fresh process through
``scripts/s40/mem_phases.py`` (kitchen 0.40/0.39 at 2048 and 3072, reference engine, halo
on), so no measured constant is frozen in this file.

G-M1R at native: either the guard admits the render and estimate >= measured, or it
refuses before allocation (``MemoryBudgetError``). The native measurement is heavy (12 GiB)
and runs only with ``S40_NATIVE_MEM=1``; the refusal half is always checked.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from summicron.render import convolve

_GIB = 1024 ** 3
ROOT = Path(__file__).resolve().parents[2]

# (h, w, kernel_size, front_kernel_size): the s35 kitchen rows (lens 35, tiled/reference geometry)
ROWS = [
    (2048, 1536, 67, 91),
    (3072, 2304, 99, 135),
]
NATIVE = (5712, 4284, 183, 251)


def _est(h, w, ks, fks, **kw):
    return convolve._estimate_peak_bytes(h, w, 11, kernel_size=ks, front_slabs=13,
                                         front_kernel_size=fks, **kw)


def test_halo_off_estimates_are_unchanged():
    """R-M: every existing constant stays; back_halo=False is the pre-s40 number."""
    for h, w, ks, fks in ROWS + [NATIVE]:
        assert _est(h, w, ks, fks, back_halo=False) == _est(h, w, ks, fks)
    native = convolve._estimate_peak_bytes(5712, 4284, 11, kernel_size=183)
    assert round(native / _GIB, 3) == 9.391


@pytest.mark.parametrize("h,w,ks,fks", ROWS + [NATIVE])
def test_halo_term_is_reference_only_and_never_lowers_the_estimate(h, w, ks, fks):
    base = _est(h, w, ks, fks)
    ref = _est(h, w, ks, fks, engine="reference", back_halo=True)
    assert ref >= base
    # tiled / gpu carry their own (T2) terms: never above the reference's
    assert _est(h, w, ks, fks, engine="tiled", back_halo=True) <= ref


def test_breakdown_carries_a_back_halo_key_only_when_on():
    off = convolve._estimate_peak_breakdown(2048, 1536, 11, kernel_size=67, front_slabs=13,
                                            front_kernel_size=91)
    on = convolve._estimate_peak_breakdown(2048, 1536, 11, kernel_size=67, front_slabs=13,
                                           front_kernel_size=91, engine="reference", back_halo=True)
    assert "back_halo" not in off
    assert on["back_halo"] > 0
    assert on["total"] >= off["total"]


def test_native_reference_halo_render_is_refused_before_any_gather():
    """G-M1R native (what ``auto`` relies on): the reference estimate with the halo terms exceeds
    the 12.5 GiB budget, so an explicit "on" raises MemoryBudgetError (with a --downres hint)
    BEFORE any gather runs. A spy on the gather proves nothing was allocated for the render."""
    import numpy as np
    from unittest import mock
    from summicron.render._artifacts import default_tensor_path
    h, w, ks, fks = NATIVE
    est = _est(h, w, ks, fks, engine="reference", back_halo=True)
    assert est > convolve.MAX_BYTES, f"{est / _GIB:.2f} GiB: the premise (native refuses) changed"
    calls = []
    orig = convolve._layered_gather_diffuse

    def spy(**k):
        calls.append(1)
        return orig(**k)
    T = convolve.load_tensor(default_tensor_path("35"))
    img = np.zeros((h, w, 3), np.uint8)
    depth = np.full((h, w), 2.0, np.float32)
    with mock.patch.object(convolve, "_layered_gather_diffuse", spy):
        with pytest.raises(convolve.MemoryBudgetError) as ei:
            convolve.render(img, T, depth_m=depth, back_blend="tent", box_parity="odd",
                            front_focus=True, front_mask=np.zeros((h, w), bool), back_halo="on")
    assert "--downres" in str(ei.value)
    assert calls == [], "a gather ran before the guard refused"


def _measure(downres, halo="on", engine="reference", lens="35"):
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    p = subprocess.run(
        [sys.executable, str(ROOT / "scripts/s40/mem_phases.py"), "--scene", "kitchen", "--lens", lens,
         "--engine", engine, "--halo", halo, "--json"] + (["--downres", str(downres)] if downres else []),
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=3600)
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


@pytest.mark.slow
@pytest.mark.skipif(not ((ROOT / "scripts/s40/mem_phases.py").is_file()
                         and (ROOT / "iphoneImage/Demo_input.HEIC").is_file()),
                    reason="scripts/s40/mem_phases.py or kitchen image absent")
@pytest.mark.parametrize("downres,row", [(2048, ROWS[0]), (3072, ROWS[1])])
def test_halo_estimate_bounds_the_measured_peak(downres, row):
    h, w, ks, fks = row
    m = _measure(downres)
    est = _est(h, w, ks, fks, engine="reference", back_halo=True)
    peak = m["peak"]
    print(f"G-M1R {downres}: estimate {est} B, measured {peak} B, ratio {est / peak:.3f}")
    assert est >= peak, f"{downres}: estimate {est / _GIB:.3f} GiB < measured {peak / _GIB:.3f} GiB"
    # Upper bound: a sanity check that catches a runaway estimator only. It is NOT a spec gate:
    # G-M1R (locked-spec-r9.md) requires estimate >= measured; R-M permits recalibrating down to
    # measured x 1.10, it does not cap the estimate. Over-estimating is the safe direction.
    # The measured peak at 2048 swings between runs with machine load (ratio 1.132 in one run,
    # 1.323 in another).
    assert est / peak <= 1.5, f"{downres}: estimate/measured = {est / peak:.3f} > 1.5"
    assert {"back_done", "v2b_done", "taper_done"} <= set(m["markers"])


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("S40_NATIVE_MEM") != "1", reason="12 GiB measurement: S40_NATIVE_MEM=1")
def test_halo_native_estimate_bounds_the_measured_peak_when_admitted():
    h, w, ks, fks = NATIVE
    est = _est(h, w, ks, fks, engine="reference", back_halo=True)
    if est > convolve.MAX_BYTES:
        pytest.skip("refused before allocation (covered by the guard test)")
    m = _measure(None)
    assert est >= m["peak"]
    assert m["peak"] <= convolve.MAX_BYTES


# ---------------------------------------------------------------------------
# T2: the tiled engine's own back_halo terms (item 5, G-M1)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("h,w,ks,fks", ROWS + [NATIVE])
def test_tiled_halo_term_raises_the_estimate_and_stays_under_the_cap(h, w, ks, fks):
    base = _est(h, w, ks, fks, engine="tiled")
    on = _est(h, w, ks, fks, engine="tiled", back_halo=True)
    assert on >= base
    # the tiled term is its own (smaller) fit, never the reference's
    assert on < _est(h, w, ks, fks, engine="reference", back_halo=True)
    if (h, w) == NATIVE[:2]:
        assert on <= convolve.MAX_BYTES, f"{on / _GIB:.2f} GiB: tiled native with the halo must be admitted"


def test_tiled_halo_term_values_at_native_front_free():
    """Fitted values (runs/s40/t2A, measured tiled RSS): the front-free native estimate rises from
    9.39 to 9.93 GiB, the taper phase is 7.38 GiB; front scenes keep 11.77 (front phase binds)."""
    bd = convolve._estimate_peak_breakdown(5712, 4284, 11, kernel_size=183, engine="tiled",
                                           back_halo=True)
    assert round(bd["total"] / _GIB, 2) == 9.93
    assert round(bd["back_halo"] / _GIB, 2) == 7.38
    fr = convolve._estimate_peak_breakdown(5712, 4284, 11, kernel_size=183, front_slabs=13,
                                           front_kernel_size=251, engine="tiled", back_halo=True)
    assert round(fr["total"] / _GIB, 2) == 11.77


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("S40_NATIVE_MEM") != "1", reason="12 GiB measurement: S40_NATIVE_MEM=1")
@pytest.mark.parametrize("lens", ["35", "50", "petzval35"])
@pytest.mark.parametrize("scene", ["kitchen", "kitchen_front"])
def test_g_m1_tiled_native(scene, lens):
    """G-M1 (tiled, native): RSS <= 11.5 GiB, estimate >= measured, estimate <= 12 GiB."""
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    p = subprocess.run(
        [sys.executable, str(ROOT / "scripts/s40/mem_phases.py"), "--scene", scene, "--lens", lens,
         "--engine", "tiled", "--halo", "on", "--json"],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=3600)
    assert p.returncode == 0, p.stderr[-2000:]
    m = json.loads(p.stdout.strip().splitlines()[-1])
    est = max(e["bytes"] for e in m["estimates"])
    print(f"G-M1 {scene} {lens}: peak {m['peak'] / _GIB:.2f} GiB, estimate {est / _GIB:.2f} GiB")
    assert m["peak"] <= 11.5 * _GIB
    assert est >= m["peak"]
    assert est <= 12 * _GIB
    assert {"back_done", "v2b_done", "taper_done"} <= set(m["markers"])


def test_gpu_halo_term_bounds_coder_b_measurements_and_stays_admitted():
    """gpu (Coder B, runs/s40/t2B/gpu_mem_halo_c.json): unified peak <= 10.26 GiB, back phase RSS
    <= 8.14 GiB (RSS only, not the unified peak), taper <= 7.62 GiB (RSS) at native. The gpu term is the tiled fit: native estimates 9.93 GiB
    front-free and 11.77 with the front phase, both admitted (< 12 GiB) and >= 1.10 x measured."""
    h, w, ks, fks = NATIVE
    fr = _est(h, w, ks, fks, engine="gpu", back_halo=True)
    assert fr >= 1.10 * 10.26 * _GIB   # the front estimate bounds the measured unified peak
    assert fr <= convolve.MAX_BYTES
    bd = convolve._estimate_peak_breakdown(h, w, 11, kernel_size=ks, engine="gpu", back_halo=True)
    assert bd["total"] >= 8.14 * 1.10 * _GIB and bd["total"] <= convolve.MAX_BYTES
