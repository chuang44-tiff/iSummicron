"""s35 B4 (fast + slow): the V2c front-inpaint of the Tier B composite.

locked-spec-s35-composite.md §2.5 "After B4" / §3 B4 / §4 G-B4, with the
probe-B0 Item 8 fixed values: the G-B4 ceilings (max e
1.8157472057421872e-08, p99.9 e 8.902582205705645e-09 — CEILINGS, a miss is
a STOP reported with numbers, never loosened), the B4 liveness margin
(band_in |signed| drop vs the layered truth >= 0.020 under V2c-front,
probe-B0 Item 1: measured 0.0244 lens 35 / 0.0416 lens 50 on fg_p10) and
the no-inpaint band width <= 3 px (probe says 1-2 px). The chart "sharp
core" ratio (probe-B0 item 5, OPEN at the probe) is GATED here on the
B1 front chart (tests/fixtures/front_chart.py, FIX-5) per the USER
RULINGS 2026-11-21 (RULINGS.md, Tier B audit r5 and r7 STOP rulings; r7
corrects the r5 premise): the slow
test_chart_sharp_core_v2_vs_v2c_gate records every front light's ratio
under V2 and under V2c with the ring CENTRED ON THE LIGHT
(``rr = np.hypot(yy - y, xx - x)`` plus the fail-closed
``assert sub.size > 0``); the checker-patch isolated lights gate ONLY the
V2 -> V2c drop >= 0.020 with their V2c ratio recorded (audit r5,
runs/s35_front/audit-B-r5/sharpcore_fixed.log: 0.7560 lens 35 / 0.5319
lens 50 at (100, 950)); the one isolated light over a FLAT untextured
area (kind flat_light) is gated, per the audit r7 ruling, on
amp_at_light = luminance at the light / light value (1.0) <=
PB0_V2C_AMP_CEIL (0.0533 lens 35 / 0.0199 lens 50, from the probe-B0
V2c-front record), with the V2 -> V2c drop >= 0.020 kept as its liveness
check; the 0.040137 core/ring ceiling (CHART_CORE_CEIL) is RETIRED for
this light — its probe-B0 basis (0.020136571969177862, item2.json:5138,
light1_2.0_r0.9_br) is an out_at_light/window peak over the textured FF
fixture, NOT a flat diffuse background (see the block above
PB0_V2C_SHARP_CORE) — and its values are recorded instead. A miss is a
STOP, never a looser ceiling.
STATUS: the audit-r3 six chart-cell failures were a TEST bug — the chart
scene builder passed the depth through
summicron.depth.estimate.apply_tap_focus_shift, which wraps every near
pixel to the far side (raw mask 62815 px, shifted mask 0 px), so the chart
mask was empty ('the B1 chart must carry front pixels'). FIX-3 (audit r3)
rebuilt the chart scenes from the RAW metric depth with the 3x3-tap anchor
(== float32(0.7)) and the frozen front_pixel_mask_from, in
_chart_scene here and in test_real_gb2_energy_chart_vs_truth. Measured
values ARE recorded: G-B2 chart and G-B12 chart PASS (r4 coder run, and
the auditor r5 slow run); the sharp-core gate follows the 2026-11-21
rulings above, with any miss of G-B2 5e-3 vs truth, G-B12 2e-5 per
window, the isolated-light drop >= 0.020 or the flat_light
amp_at_light ceiling <= PB0_V2C_AMP_CEIL a STOP with numbers, never a
loosening. The
product truth is
``tests/fixtures/front_truth.py`` (independent float64, ``v2c=True`` +
``inpaint()``); the B3 fixtures (hand-built schema-2.0 tensor, scenes,
spy/render helpers) are imported from ``test_s35_front_composite``.
"""
from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import distance_transform_edt

from summicron.render import convolve  # noqa: F401 (rebound by _live_modules)
from summicron.render import _front as front_mod
from tests.fixtures import front_truth as ft
from tests.fixtures import front_expect as fx

from tests.unit.test_s35_front_composite import (
    FOCUS, OD, BOX_F, N, RTOL_E, FRONT_DP,
    make_tensor_dict, scene, put_light, z_for_dp,
    support_of, render_it, kf_with_delta,
    truth_layers, block_scene, _v2, _v2b_scene,
    _gb2_spy,
)
from tests.fixtures import front_chart as FC


@pytest.fixture(autouse=True)
def _live_modules():
    """Same rebind as the B3 file: other tests re-import the render
    modules, so point this file's globals at the live ones every test."""
    import importlib
    g = globals()
    g["convolve"] = importlib.import_module("summicron.render.convolve")
    g["front_mod"] = importlib.import_module("summicron.render._front")
    yield


# probe-B0 Item 8 fixed values (ceilings / margins — never loosened).
GB4_MAX_E = 1.8157472057421872e-08
GB4_P999_E = 8.902582205705645e-09
LIVENESS_DROP = 0.020
NOINPAINT_MAX_W = 3.0

_ROOT = Path(__file__).resolve().parents[2]


def _s35c():
    if not (_ROOT / "scripts" / "s35" / "_s35common.py").is_file():
        pytest.skip("scripts/s35 absent (staged release tree)")
    scripts = _ROOT / "scripts" / "s35"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    import _s35common
    return _s35common


def _spy_composite(store, monkeypatch):
    """Capture the kwargs and the result dict of the ONE
    front_composite call of a render (B3 spy pattern)."""
    real = front_mod.front_composite

    def spy(**kw):
        res = real(**kw)
        store["kw"] = kw
        store["res"] = {k: np.asarray(v).copy() for k, v in res.items()}
        return res

    monkeypatch.setattr(front_mod, "front_composite", spy)


def _v2c_truth_hand(t, u8, depth, mask):
    """Independent V2c truth side for the hand-built tensor: the B3
    (C_F, A_F) truth layers plus the B4 inpaint (B_i, cov_i)."""
    C_F, A_F, img_lin, w_f, a_f = truth_layers(t, u8, depth, mask)
    om = ft.source_omegas(mask, a_f.astype(np.float64),
                          w_f.astype(np.float64))
    radial, wedge, _ = fx.radial_and_wedge(*img_lin.shape[:2])
    rc = fx.r_centers(t["radial_edges"])
    B_i, cov_i = ft.inpaint(
        img_lin, mask, om, w_f.astype(np.float64), kf_with_delta(t),
        a_f=a_f.astype(np.float64),
        box=BOX_F, pix_scale=1.0, radial_frac_map=radial,
        r_centers=rc, wedge_idx=wedge)
    return B_i, cov_i, C_F, A_F, img_lin


def _signed_rel(out, truth, band):
    """probe-B0/_pb0common signed inside-band metric (variant_metrics):
    the channel-mean signed difference over the band, normalised by the
    mean |truth| over the WHOLE frame (the probe's scale), not the band."""
    d = (np.asarray(out, dtype=np.float64)
         - np.asarray(truth, dtype=np.float64)).mean(axis=2)
    num = float(d[band].mean())
    den = max(float(np.abs(truth).mean()), 1e-12)
    return num / den


# ---------------------------------------------------------------------------
# (5) OB-10 ramp unit test + provisional constants
# ---------------------------------------------------------------------------

def test_v2c_constants_provisional():
    assert front_mod._V2C_ENABLED is True
    assert front_mod._INPAINT_RAMP_LO == 0.01      # OB-10 (probe item 4)
    assert front_mod._INPAINT_RAMP_WIDTH == 0.02   # OB-10 (probe item 4)
    assert front_mod._V2B_COV_FLOOR == 1e-3         # OB-2
    assert ft._INPAINT_RAMP_LO == 0.01              # reproduced in truth
    assert ft._INPAINT_RAMP_WIDTH == 0.02


def test_inpaint_ramp_unit():
    cov = np.array([-1.0, 0.0, 0.00999, 0.01, 0.015, 0.02,
                    0.0299999, 0.03, 5.0], dtype=np.float32)
    r = front_mod._inpaint_ramp(cov)
    assert r.dtype == np.float32
    assert (r[:3] == 0.0).all()                  # below the ramp floor
    assert r[3] == 0.0                           # exactly at LO
    assert abs(float(r[4]) - 0.25) < 1e-6        # halfway up
    assert abs(float(r[5]) - 0.5) < 1e-6         # AT 0.02 -> 0.5
    assert abs(float(r[6]) - 0.999995) < 1e-5    # just below 0.03
    assert r[7] == 1.0                           # above 0.03 -> 1
    assert r[8] == 1.0                           # saturation, no overshoot
    assert (np.diff(r) >= 0.0).all()             # monotone
    assert not np.signbit(r[:3]).any()           # no negative zeros


# ---------------------------------------------------------------------------
# result-dict consistency: the composite form, the returned buffers
# ---------------------------------------------------------------------------

def test_v2c_result_dict_and_composite_form(monkeypatch):
    tensor, u8, depth, mask = block_scene(0.6, light=31, seed=19)
    store = {}
    _spy_composite(store, monkeypatch)
    st = {}
    with contextlib.redirect_stdout(io.StringIO()):
        _, lin = render_it(tensor, u8, depth, mask, stats=st)
    res = store["res"]
    for key in ("out", "C_F", "A_F", "den", "B_prime", "cov_i", "B_i",
                "bc", "active_front_slabs", "front_scaled"):
        assert key in res, key
    # the returned accumulators are LIVE (not the mutant zeros): the
    # masked behind reaches the block interior through the 31-px front box.
    assert float(res["cov_i"][mask].max()) > 1e-3, "cov_i dead"
    assert float(np.abs(res["B_i"][mask]).max()) > 1e-4, "B_i dead"
    # den == A_F + t*bc with t = max(0, 1 - A_F) (OB-11); bc == b + m*r*cov.
    A_F = res["A_F"].astype(np.float64)
    t = np.maximum(1.0 - A_F, 0.0)
    m_f = np.where(mask, 1.0, 0.0)
    b = 1.0 - m_f
    r = np.clip((res["cov_i"].astype(np.float64)
                 - float(front_mod._INPAINT_RAMP_LO))
                / float(front_mod._INPAINT_RAMP_WIDTH), 0.0, 1.0)
    bc = b + m_f * r * res["cov_i"].astype(np.float64)
    np.testing.assert_allclose(res["bc"].astype(np.float64), bc,
                               rtol=0, atol=1e-6)   # float32 round-off
    np.testing.assert_allclose(res["den"].astype(np.float64),
                               A_F + t * bc, rtol=0, atol=1e-6)
    assert float(A_F[mask].max()) > 0.05         # the fixture is dense
    assert st["front_coverage_min"] >= 0.0


# ---------------------------------------------------------------------------
# (3) the "V2c disabled" mutant must FAIL the liveness check
# ---------------------------------------------------------------------------

def _v2c_live_scene():
    """A slightly brighter front block (mid-node depth, A_F ~ 0.5) over a
    bright defocused back patch: V2 has NO behind image inside m (b = 0),
    the layered truth has the blurred patch (B_ff), and the V2c inpaint
    gathers the patch from around the block. The patch (56 px) fully
    covers the front kernel's 15 px reach around the 16 px block, so the
    gathered B_i is as bright as the patch itself and the composite is a
    weighted average between two bright layers (block lin 0.716, patch/B_i
    lin ~0.578) — the product's energy gate (output/input in [0.85, 100])
    stays satisfied (a patch smaller than the kernel reach makes B_i
    gather the dark base and legitimately fails that gate)."""
    tensor = make_tensor_dict()
    u8 = scene(seed=13)
    put_light(u8, (48, 48), 56, 200)             # bright back patch
    put_light(u8, (48, 48), 16, 220)             # brighter front block
    depth = np.full((N, N), FOCUS, dtype=np.float32)
    depth[20:76, 20:76] = np.float32(OD[4])      # defocused behind
    depth[40:56, 40:56] = z_for_dp(0.5)          # between front nodes
    mask = depth < np.float32(FOCUS - 1e-9)
    u8_nf = scene(seed=13)
    put_light(u8_nf, (48, 48), 56, 200)          # ff analogue: patch shows
    depth_nf = np.full((N, N), FOCUS, dtype=np.float32)
    depth_nf[20:76, 20:76] = np.float32(OD[4])
    return tensor, u8, depth, mask, u8_nf, depth_nf


@pytest.mark.slow
def test_v2c_disabled_mutant_fails_liveness(monkeypatch):
    tensor, u8, depth, mask, u8_nf, depth_nf = _v2c_live_scene()
    store = {}
    _spy_composite(store, monkeypatch)
    with contextlib.redirect_stdout(io.StringIO()):
        _, lin_on = render_it(tensor, u8, depth, mask)
    monkeypatch.setattr(front_mod, "_V2C_ENABLED", False)
    with contextlib.redirect_stdout(io.StringIO()):
        _, lin_off = render_it(tensor, u8, depth, mask)
    monkeypatch.setattr(front_mod, "_V2C_ENABLED", True)
    with contextlib.redirect_stdout(io.StringIO()):
        _, bff = render_it(tensor, u8_nf, depth_nf, None,
                           front_focus=False)

    res = store["res"]
    C_F = res["C_F"].astype(np.float64)
    A_F = res["A_F"].astype(np.float64)
    pf = int(res["front_scaled"]) // 2
    band = mask & (distance_transform_edt(mask) <= pf)
    truth_lay = C_F + (1.0 - A_F)[:, :, None] * bff.astype(np.float64)
    s_on = _signed_rel(lin_on, truth_lay, band)
    s_off = _signed_rel(lin_off, truth_lay, band)
    print(f"B4 liveness fast scene: |signed| V2 {abs(s_off):.4f} -> "
          f"V2c {abs(s_on):.4f} (drop {abs(s_off) - abs(s_on):.4f})")
    # the mutant (flag False) IS the B3 V2 path: outside m the composite
    # is byte-identical (b is exactly 0/1 there), inside m it must differ.
    outside = ~mask
    assert lin_on[outside].tobytes() == lin_off[outside].tobytes()
    assert (lin_on[mask] != lin_off[mask]).any(), \
        "V2c must change the pixels inside the front mask"
    # the liveness check (|signed| drop >= LIVENESS_DROP vs the layered
    # truth) FAILS for the mutant: flag off ships the V2 baseline itself,
    # so its "V2c" signed value equals the V2 one -> drop 0 < 0.020.
    s_mutant = _signed_rel(lin_off, truth_lay, band)
    assert s_mutant == s_off
    assert abs(s_off) - abs(s_mutant) < LIVENESS_DROP
    assert abs(s_off) - abs(s_on) > 0.0             # real V2c improves


# ---------------------------------------------------------------------------
# (2) product equals the truth with V2c within the G-B4 ceilings
# ---------------------------------------------------------------------------

def _gb4_scene(kind):
    """Dim fixtures (probe-Item-3-like dark frames) for the G-B4
    ceilings: thin lights, a wire, the behind slit and the two planes."""
    tensor = make_tensor_dict()
    u8 = scene(seed=23, base=2)
    depth = np.full((N, N), FOCUS, dtype=np.float32)
    if kind == "thin1":
        put_light(u8, (48, 48), 1, 8)
        depth[48, 48] = z_for_dp(0.6)
    elif kind == "thin3":
        put_light(u8, (48, 48), 3, 8)
        depth[47:50, 47:50] = z_for_dp(0.3)
    elif kind == "wire":
        u8[46:49, 20:76] = 8
        depth[46:49, 20:76] = z_for_dp(0.6)
    elif kind == "slit":
        u8[36:60, 30:45] = 8
        u8[36:60, 47:62] = 8
        u8[36:60, 45:47] = 8                      # the 2 px back slit
        depth[36:60, 30:45] = z_for_dp(0.6)
        depth[36:60, 47:62] = z_for_dp(0.6)       # 2 px back gap between
    elif kind == "two_plane":
        u8[:, :48] = np.minimum(u8[:, :48], 8)
        u8[40:70, 60:90] = 8
        depth[:, :48] = z_for_dp(0.3)
        depth[40:70, 60:90] = z_for_dp(1.0)
    else:
        raise ValueError(kind)
    mask = depth < np.float32(FOCUS - 1e-9)
    return tensor, u8, depth, mask


@pytest.mark.parametrize("kind", ["thin1", "thin3", "wire", "slit",
                                  "two_plane"])
@pytest.mark.slow
def test_gb4_truth_equality_v2c(kind):
    """G-B4 (binding, PROVISIONAL ceilings fixed by probe-B0 Item 8):
    the V2c product equals the independent float64 V2c truth within
    max e 1.8157472057421872e-08 / p99.9 e 8.902582205705645e-09. A miss
    is a STOP reported with numbers — the assert is never loosened.
    occlusion ON keeps V2b out of the comparison (B' = back_out, exactly
    the truth side); the back pass is a delta chain at FOCUS."""
    tensor, u8, depth, mask = _gb4_scene(kind)
    with contextlib.redirect_stdout(io.StringIO()):
        _, lin = render_it(tensor, u8, depth, mask, occlusion="on")
    B_i, cov_i, C_F, A_F, img_lin = _v2c_truth_hand(
        tensor, u8, depth, mask)
    S = support_of(mask)
    truth = ft.composite(img_lin.astype(np.float64), C_F, A_F, mask, S,
                         v2c=True, B_i=B_i, cov_i=cov_i)
    e = ft.e_metric(lin, truth)[S]
    mx = float(e.max())
    p999 = float(np.percentile(e, 99.9))
    print(f"G-B4 {kind}: max e {mx:.6e} (ceiling {GB4_MAX_E:.6e}), "
          f"p99.9 e {p999:.6e} (ceiling {GB4_P999_E:.6e})")
    assert mx <= GB4_MAX_E, (kind, "max e", mx)
    assert p999 <= GB4_P999_E, (kind, "p99.9 e", p999)


# ---------------------------------------------------------------------------
# (4) mutant: back kernels at the folded offset in the inpaint must FAIL
# ---------------------------------------------------------------------------

def test_mutant_inpaint_back_kernel_folded_fails():
    tensor, u8, depth, mask = block_scene(0.6, light=31, seed=19)
    with contextlib.redirect_stdout(io.StringIO()):
        _, lin = render_it(tensor, u8, depth, mask, occlusion="on")
    C_F, A_F, img_lin, w_f, a_f = truth_layers(tensor, u8, depth, mask)
    om = ft.source_omegas(mask, a_f.astype(np.float64),
                          w_f.astype(np.float64))
    radial, wedge, _ = fx.radial_and_wedge(N, N)
    rc = fx.r_centers(tensor["radial_edges"])
    S = support_of(mask)
    kw = dict(box=BOX_F, pix_scale=1.0, radial_frac_map=radial,
              r_centers=rc, wedge_idx=wedge)
    B_i, cov_i = ft.inpaint(img_lin, mask, om, w_f.astype(np.float64),
                            kf_with_delta(tensor), a_f=a_f.astype(np.float64),
                            **kw)
    truth_good = ft.composite(img_lin.astype(np.float64), C_F, A_F, mask,
                              S, v2c=True, B_i=B_i, cov_i=cov_i)
    e_good = float(ft.e_metric(lin, truth_good)[S].max())
    # MUTANT (B4 §3): the inpaint gathers with the BACK kernel at the
    # folded defocus offset d = argmin |x_b - dp_j|, centred in the box.
    kfa = kf_with_delta(tensor)
    od_b = np.asarray(tensor["object_distances_m"], dtype=np.float64)
    x_b = np.abs(1.0 / od_b - 1.0 / FOCUS)
    kmm = kfa.copy()
    for j in range(1, len(FRONT_DP) + 1):
        d = int(np.argmin(np.abs(x_b - FRONT_DP[j - 1])))
        off = (BOX_F - 15) // 2                   # back box is 15 (BOX_B)
        kmm[:, j, off:off + 15, off:off + 15] = tensor["kernels"][:, d]
    B_mut, cov_mut = ft.inpaint(img_lin, mask, om, w_f.astype(np.float64),
                                kmm, a_f=a_f.astype(np.float64), **kw)
    truth_mut = ft.composite(img_lin.astype(np.float64), C_F, A_F, mask,
                             S, v2c=True, B_i=B_mut, cov_i=cov_mut)
    e_mut = float(ft.e_metric(lin, truth_mut)[S].max())
    print(f"V2c folded-back-kernel mutant: e_good {e_good:.3e}, "
          f"e_mutant {e_mut:.3e}")
    assert e_good <= RTOL_E, e_good
    assert e_mut > 1e-3, e_mut
    assert e_mut > 100.0 * max(e_good, 1e-12), (e_good, e_mut)


# ---------------------------------------------------------------------------
# (6) OB-11: A_F > 1 (overlapping front depths) stays non-negative
# ---------------------------------------------------------------------------

def test_af_above_one_clamp_product_nonnegative(monkeypatch):
    tensor = make_tensor_dict()
    u8 = scene(seed=41)
    depth = np.full((N, N), FOCUS, dtype=np.float32)
    depth[:, :60] = z_for_dp(0.3)                # half plane
    depth[40:70, 40:90] = z_for_dp(0.6)          # overlapping strip
    mask = depth < np.float32(FOCUS - 1e-9)
    store = {}
    _spy_composite(store, monkeypatch)
    st = {}
    with contextlib.redirect_stdout(io.StringIO()):
        _, lin = render_it(tensor, u8, depth, mask, stats=st)
    assert st["front_coverage_max"] > 1.0, st["front_coverage_max"]
    assert np.isfinite(lin).all()
    assert st["front_out_min"] >= 0.0
    assert float(store["res"]["den"].min()) >= 0.0, "clamped den went < 0"
    assert float(store["res"]["out"].min()) >= 0.0


def test_ob11_clamp_vs_literal_v2c_truth():
    """Deterministic clamp-vs-literal check of the V2c composite form:
    A_F = 1.4, C = 0.1, behind = 1.0, cov_i = 1 -> the LITERAL (1 - A_F)
    gives -0.3 (negative), the OB-11 clamp gives 0.1/1.4 >= 0."""
    H = W = 4
    m = np.zeros((H, W), dtype=bool)
    m[1:3, 1:3] = True
    S = np.ones((H, W), dtype=bool)
    C_F = np.full((H, W, 3), 0.1)
    A_F = np.full((H, W), 1.4)
    back = np.full((H, W, 3), 1.0)
    B_i = np.ones((H, W, 3))
    cov_i = np.full((H, W), 1.0)
    lit = ft.composite(back, C_F, A_F, m, S, t_clamp=False, v2c=True,
                       B_i=B_i, cov_i=cov_i)
    cla = ft.composite(back, C_F, A_F, m, S, t_clamp=True, v2c=True,
                       B_i=B_i, cov_i=cov_i)
    assert lit[1, 1, 0] == pytest.approx(-0.3, abs=1e-12)
    assert (cla >= 0.0).all()
    assert cla[1, 1, 0] == pytest.approx(0.1 / 1.4, abs=1e-12)


# ---------------------------------------------------------------------------
# (8) under ON the same inpaint buffers are used as under OFF
# ---------------------------------------------------------------------------

def test_v2c_same_buffers_under_on(monkeypatch):
    tensor, u8, depth, mask = _v2b_scene()
    store = {}
    _spy_composite(store, monkeypatch)
    with contextlib.redirect_stdout(io.StringIO()):
        render_it(tensor, u8, depth, mask, occlusion="off")
        cov_off = store["res"]["cov_i"].tobytes()
        bi_off = store["res"]["B_i"].tobytes()
        render_it(tensor, u8, depth, mask, occlusion="on")
        cov_on = store["res"]["cov_i"].tobytes()
        bi_on = store["res"]["B_i"].tobytes()
    assert cov_off == cov_on, "cov_i must not depend on the occlusion mode"
    assert bi_off == bi_on, "B_i must not depend on the occlusion mode"


# ---------------------------------------------------------------------------
# slow (1): liveness on fg_p10 through the pipeline, both lenses
# ---------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.parametrize("lens", ["35", "50"])
def test_liveness_fg_p10_v2c_vs_v2(tmp_path, monkeypatch, lens):
    """B4 liveness (probe-B0 Item 8): on fg_p10 the band_in |signed|
    against the layered truth C_F + (1 - A_F) * B_ff drops by >= 0.020
    under V2c-front vs the V2 baseline (measured 0.0244 lens 35 /
    0.0416 lens 50). C_F/A_F are the product's OWN captured front layers;
    B_ff is the ff render with the switch OFF."""
    from tests.unit.test_s35_back_invariance import _render, _tensor
    C = _s35c()
    v2 = _tensor(lens, "v2")            # skips with a reason when absent
    u8_fg, z_fg = C.fixture_arrays("fg_p10")
    u8_ff, z_ff = C.fixture_arrays("ff")
    store = {}
    _spy_composite(store, monkeypatch)
    res_off, _s, _w = _render(tmp_path, monkeypatch, u8_fg, v2,
                              focus_xy=C.FIX_FOCUS, front_focus=True,
                              occlusion="off", patch_depth=z_fg)
    res_ff, _s, _w = _render(tmp_path, monkeypatch, u8_ff, v2,
                             focus_xy=C.FIX_FOCUS, front_focus=False,
                             occlusion="off", patch_depth=z_ff)
    # the flag-off render must be the mutant: re-render with the flag down
    monkeypatch.setattr(front_mod, "_V2C_ENABLED", False)
    res_v2, _s, _w = _render(tmp_path, monkeypatch, u8_fg, v2,
                             focus_xy=C.FIX_FOCUS, front_focus=True,
                             occlusion="off", patch_depth=z_fg)
    monkeypatch.setattr(front_mod, "_V2C_ENABLED", True)
    res = store["res"]
    C_F = res["C_F"].astype(np.float64)
    A_F = res["A_F"].astype(np.float64)
    m = np.asarray(store["kw"]["front_mask"], dtype=bool)
    pf = int(res["front_scaled"]) // 2
    band = m & (distance_transform_edt(m) <= pf)
    assert int(band.sum()) > 1000
    B_ff = res_ff.output_linear.astype(np.float64)
    truth_lay = C_F + (1.0 - A_F)[:, :, None] * B_ff
    s_v2c = _signed_rel(res_off.output_linear, truth_lay, band)
    s_v2 = _signed_rel(res_v2.output_linear, truth_lay, band)
    drop = abs(s_v2) - abs(s_v2c)
    print(f"B4 liveness lens {lens}: |signed| V2 {abs(s_v2):.4f} -> "
          f"V2c {abs(s_v2c):.4f}, drop {drop:.4f} "
          f"(floor {LIVENESS_DROP})")
    assert drop >= LIVENESS_DROP, (lens, s_v2, s_v2c, drop)


# ---------------------------------------------------------------------------
# slow (7): the no-inpaint band (r 0.5 / r 0.9 per lens), width <= 3 px
# ---------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.parametrize("lens", ["35", "50"])
@pytest.mark.parametrize("r_pos", [0.5, 0.9])
def test_no_inpaint_band_width(lens, r_pos, monkeypatch):
    """OB-10 continuous gate: front pixels the inpaint cannot reach
    (A_F below 0.99 AND cov_i below the ramp floor) form a band no
    WIDER than 3 px (probe-B0 measured 1-2 px). Plane rectangle at
    radial position r_pos, +0.6 D."""
    t = _v2(lens)
    focus = float(np.asarray(t["object_distances_m"], dtype=np.float64)[0])
    n = 256
    u8 = scene(n=n, seed=37)
    depth = np.full((n, n), focus, dtype=np.float32)
    half = 56
    cx = int(n // 2 + r_pos * (n // 2 - half - 8))
    x0 = min(max(cx - half, 1), n - 2 * half - 1)
    depth[8:248, x0:x0 + 2 * half] = np.float32(
        1.0 / (1.0 / focus + 0.6))
    mask = depth < np.float32(focus - 1e-9)
    store = {}
    _spy_composite(store, monkeypatch)
    with contextlib.redirect_stdout(io.StringIO()):
        _, lin = render_it(t, u8, depth, mask)
    A_F = store["res"]["A_F"].astype(np.float64)
    cov_i = store["res"]["cov_i"].astype(np.float64)
    bad = mask & (A_F < 0.99) & (cov_i < 0.01)
    good_front = mask & ~bad
    if bad.any():
        width = float(distance_transform_edt(~good_front)[bad].max())
    else:
        width = 0.0
    print(f"no-inpaint band lens {lens} r {r_pos}: width {width:.1f} px "
          f"({int(bad.sum())} px), ceiling {NOINPAINT_MAX_W}")
    assert np.isfinite(lin).all()
    assert width <= NOINPAINT_MAX_W, (lens, r_pos, width)


# ---------------------------------------------------------------------------
# slow: chart "sharp core" ratio — OPEN margin, REPORTED, never gated
# ---------------------------------------------------------------------------

def _sharp_core_ratio(lin, yx, pf):
    y, x = yx
    core = float(lin[max(y - 1, 0):y + 2, max(x - 1, 0):x + 2].max())
    lo, hi = max(pf // 2, 2), pf
    yy, xx = np.mgrid[y - hi:y + hi + 1, x - hi:x + hi + 1]
    # USER RULING 2026-11-21 (RULINGS.md, Tier B audit r5 STOP ruling): the
    # ring is centred ON THE LIGHT. The old form subtracted the local ring
    # offset hi from the ABSOLUTE mgrid coordinates, measuring the distance
    # from pixel (pf, pf) instead of from the light, so at (100, 950) with
    # pf 45 the ring mask was EMPTY, spill fell to 0 and the ratio became
    # core / 1e-12 (runs/s35_front/audit-B-r5/sharpcore_fixed.log).
    rr = np.hypot(yy - y, xx - x)
    ring = (rr >= lo) & (rr <= hi) & (yy >= 0) & (yy < lin.shape[0]) \
        & (xx >= 0) & (xx < lin.shape[1])
    sub = lin[yy[ring], xx[ring]]
    assert sub.size > 0, (yx, pf)          # fail closed: never core/1e-12
    spill = float(sub.max())
    return core / max(spill, 1e-12)


def _lum(a):
    """Luminance over the last (RGB) axis — the probe-B0 definition
    (weights 0.2126 / 0.7152 / 0.0722, item2_thin.py:49-50, the same
    function the audit r7 flat_light record used, runs/s35_front/
    audit-B-r7/flat_metric.py:12-13). amp_at_light is this at the light,
    over the light value (user ruling 2026-11-21, Tier B audit r7)."""
    return a[..., 0] * 0.2126 + a[..., 1] * 0.7152 + a[..., 2] * 0.0722


@pytest.mark.slow
@pytest.mark.parametrize("lens", ["35", "50"])
def test_chart_sharp_core_ratio_report(lens):
    """probe-B0 OPEN item 5 (chart sharp-core ratio): REPORT-ONLY — the
    margin was never fixed, so this measures the per-light core/spill
    ratio with the same helper shape and prints it; nothing is gated
    beyond finiteness (DEVIATION in the B4 report)."""
    t = _v2(lens)
    focus = float(np.asarray(t["object_distances_m"], dtype=np.float64)[0])
    n = 256
    u8 = np.full((n, n, 3), 2, dtype=np.uint8)
    lights = [(64, 64), (128, 192), (192, 64), (128, 128)]
    for y, x in lights:
        u8[y - 1:y + 2, x - 1:x + 2] = 250
    depth = np.full((n, n), focus, dtype=np.float32)
    depth[96:160, 96:160] = np.float32(1.0 / (1.0 / focus + 0.9))
    mask = depth < np.float32(focus - 1e-9)
    store = {}

    real = front_mod.front_composite

    def spy(**kw):
        res = real(**kw)
        store["res"] = {k: np.asarray(v).copy() for k, v in res.items()}
        return res

    front_mod.front_composite = spy
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            _, lin = render_it(t, u8, depth, mask)
    finally:
        front_mod.front_composite = real
    pf = int(store["res"]["front_scaled"]) // 2
    ratios = []
    for yx in lights:
        r = _sharp_core_ratio(lin.astype(np.float64), yx, pf)
        ratios.append(r)
        inside = mask[yx[0], yx[1]]
        print(f"chart sharp-core lens {lens} light {yx} "
              f"{'inside-front' if inside else 'behind'}: ratio {r:.4f} "
              f"(OPEN margin — reported only)")
    assert np.isfinite(ratios).all()
    assert all(r >= 0.0 for r in ratios)


# ---------------------------------------------------------------------------
# slow: FIX-5 (auditor list) — the chart sharp-core V2-vs-V2c gate and the
# G-B12 chart local energy, both on the REAL B1 front chart
# (tests/fixtures/front_chart.py)
# ---------------------------------------------------------------------------

# P-B0 record (probe-B0.md item 8 / item 2): the V2c sharp-core ratio
# (out_at_light / peak_spill) reached 0.020136571969177862 on the
# light1 +2.0 D r 0.9 case, item2.json:5138 — the recorded liveness
# margin of this section is LIVENESS_DROP = 0.020. CORRECTED PREMISE
# (USER RULING 2026-11-21, RULINGS.md "2026-11-21: Tier B audit r7 STOP
# rulings"): the audit r5 premise that this value was measured "on a
# light +2.0 D at r 0.9 over a FLAT diffuse background" was WRONG.
# item2.json:5138 carries the tag light1_2.0_r0.9_br (BRIGHT, lens 50);
# its diffuse lens-35 sibling is item2.json:1576 (light1_2.0_r0.9_df,
# out_at_light 0.0266 at :1571, ratio 0.026733178719588364). Both are
# out_at_light / window-peak measurements over the TEXTURED FF fixture,
# not a flat diffuse background, so the 0.040137 core/ring ceiling is
# RETIRED for the flat chart light (r7): CHART_CORE_CEIL stays defined
# below as the documented retired value only, no assert uses it, and the
# audit r7 core/ring pair is RECORDED (runs/s35_front/audit-B-r7/
# flat_metric.log, flat_light (777, 1380), rf 0.300, +2.0 D, pf 45/43,
# light value 1.0: core/ring V2 235.6115 -> V2c 1.5295 lens 35, V2
# 237.6305 -> V2c 0.9003 lens 50). The flat_light population is instead
# gated on amp_at_light = luminance at the light / light value (1.0)
# with the per-lens ceilings below, from the probe-B0 V2c-front record
# (item2.json:1573 amp_at_light 0.05327903479337692 -> 0.0533 lens 35;
# item2.json:5135 amp_at_light 0.019924357533454895 -> 0.0199 lens 50;
# CEILINGS, never loosened; audit r7 measured 0.00646 and 0.00378), and
# the V2 -> V2c core/ring drop >= LIVENESS_DROP is kept as its liveness
# check. The checker-patch isolated lights stay gated on the drop alone,
# with their V2c ratio recorded (audit r5, RULINGS.md 2026-11-21).
PB0_V2C_SHARP_CORE = 0.020136571969177862  # recorded ratio (item2.json:5138)
CHART_CORE_CEIL = PB0_V2C_SHARP_CORE + LIVENESS_DROP  # 0.040137 — RETIRED
# for the flat light by the audit r7 ruling; documented value only, no
# assert uses it any more.
PB0_V2C_AMP_CEIL = {"35": 0.0533, "50": 0.0199}  # per-lens flat_light
# amp_at_light ceilings (probe-B0 V2c-front record, user ruling
# 2026-11-21 audit r7 — ceilings, never loosened)
FLAT_LIGHT_VALUE = 1.0  # the chart's 3x3 lights are white at 1.0 linear
# (tests/fixtures/front_chart.py:9, painted at :567), so dividing the
# luminance at the light by 1.0 is the probe-B0 amp_at_light
# (item2_thin.py:110).


def _chart_scene(t):
    """(lin inputs) for the B1 chart through render_it, built the way the
    FIXED SYNTHETIC ENTRY builds it under diopter mapping (FIX-3, audit
    r3): the RAW metric ch.depth goes to the render, the focus anchor is
    the 3x3 tap under the tap patch (== float32(0.7), the ruled trace
    focus of STOP-5, exactly the value FC.ANCHOR_M stores and the frozen
    _s35common chart self-check asserts), and the mask is the frozen
    front-pixel definition front_pixel_mask_from(ch.depth, anchor) on the
    RAW depth.

    FIX-3 (audit r3) root cause: this builder used to pass ch.depth
    through summicron.depth.estimate.apply_tap_focus_shift, which WRAPS
    every near pixel to the far side — the auditor measured anchor
    0.699999988079071 with raw-depth mask 62815 px vs shifted-depth mask
    0 px — so the mask came back empty and all six chart cells failed
    with 'the B1 chart must carry front pixels'. The old docstring claim
    'the shift is the identity at the new anchor' was false."""
    ch = FC.build_chart()
    tap3 = ch.depth[FC.TAP_ROW - 1:FC.TAP_ROW + 2,
                    FC.TAP_COL - 1:FC.TAP_COL + 2]
    anchor = float(np.median(tap3))
    assert anchor == float(np.float32(FC.ANCHOR_M)), anchor
    C = _s35c()
    mask = C.front_pixel_mask_from(ch.depth, anchor)
    assert mask.any(), "the B1 chart must carry front pixels"
    print(f"chart scene: anchor {anchor!r}, front pixels "
          f"{int(mask.sum())} (raw metric depth, no tap shift)")
    return ch, ch.depth, mask


@pytest.mark.slow
@pytest.mark.parametrize("lens", ["35", "50"])
def test_real_gb2_gb12_chart_vs_truth(lens):
    """G-B2 (frame energy vs truth, 5e-3, FIX-2/FIX-3) and G-B12 (per-light
    window vs truth, 2e-05, FIX-5(b)) on the B1 chart, both lenses. One ON
    render under the front_composite spy, one float64 truth, one OFF render
    feed both gates (the two tests used to build the same scene, spy and
    truth twice). The scene is the FIXED SYNTHETIC ENTRY form of
    ``_chart_scene`` (raw metric depth, 3x3-tap anchor, frozen front mask);
    the bright pass is off in product and truth.

    G-B2: |E - E_truth| / E_truth <= 5e-3 (the fold delta and S sums are
    printed, never gated; r1 record 2.58e-2 / 3.10e-2).
    G-B12: every front-kind light window (r = pf + 1) at <= 2e-05 against
    the truth (probe-B0 ceiling). Above 2e-05 is a STOP: report with
    numbers, never loosen."""
    import json
    from tests.unit.test_s35_front_composite import (
        _MANIFEST, _V2_DIR, _gb2_assert, _gb2_pair,
    )
    t = _v2(lens)
    ch, depth, mask = _chart_scene(t)
    raw = np.load(_V2_DIR / json.loads(_MANIFEST.read_text())["lenses"][lens]["file"])

    def on():
        with contextlib.redirect_stdout(io.StringIO()):
            _u8, lin = render_it(t, ch.image, depth, mask, bright_thresh=1e9)
        return lin

    def off():
        with contextlib.redirect_stdout(io.StringIO()):
            _u8, lin = render_it(t, ch.image, depth, mask, front_focus=False,
                                 bright_thresh=1e9)
        return lin
    extras = {}
    e_prod, e_truth, e_fold, s_prod, s_truth = _gb2_pair(
        on, off, ref=(t, raw), extras=extras)
    _gb2_assert(f"chart[lens {lens}]", e_prod, e_truth, e_fold,
                s_prod, s_truth)

    # G-B12 on the same ON render and truth
    lin, truth, store = extras["lin_on"], extras["truth"], extras["store"]
    ps = float(store["pix_scale"])
    Kf = max(3, int(round(int(t["front"]["box"]) * ps) | 1)) \
        if ps < 0.95 else int(t["front"]["box"])
    yy, xx = np.mgrid[0:FC.H, 0:FC.W]
    worst = 0.0
    for ln in ch.front_lights():
        win = (np.maximum(np.abs(yy - ln.row), np.abs(xx - ln.col))
               <= Kf // 2 + 1)
        e_loc = abs(float(lin[win].sum()) - float(truth[win].sum())) \
            / max(float(truth[win].sum()), 1.0)
        worst = max(worst, e_loc)
        print(f"G-B12 chart lens {lens} {ln.kind} ({ln.row},{ln.col}) "
              f"dp {ln.dp:+.2f} D: window e {e_loc:.3e} (ceiling 2e-05)")
        assert e_loc <= 2e-5, (lens, ln.kind, ln.row, ln.col, ln.dp, e_loc)
    print(f"G-B12 chart lens {lens}: worst front-light window e "
          f"{worst:.3e} over {len(ch.front_lights())} lights")


@pytest.mark.slow
@pytest.mark.parametrize("lens", ["35", "50"])
def test_chart_sharp_core_v2_vs_v2c_gate(lens):
    """FIX-5(a), shaped by the USER RULINGS 2026-11-21 (RULINGS.md, Tier B
    audit r5 and r7 STOP rulings; r7 corrects the r5 premise): measure the
    B1 chart sharp-core ratio (§0 fact 8) under V2 (``_V2C_ENABLED`` False)
    and under V2c (shipped), RECORD every front light's pair, and gate by
    population.
    * the checker-patch ISOLATED lights (kind isolated_light): gate ONLY the
      V2 -> V2c drop >= LIVENESS_DROP = 0.020 (this is what catches the "V2c
      disabled" mutation) and record the V2c ratio as a measured value. No
      ratio ceiling gates them: the 0.040137 core/ring ceiling does not
      transfer to a light over a textured subject (audit r5,
      runs/s35_front/audit-B-r5/sharpcore_fixed.log: V2c 0.7560 lens 35 /
      0.5319 lens 50 at (100, 950)) and is RETIRED for the flat light too
      (audit r7, see the block above PB0_V2C_SHARP_CORE).
    * the FLAT-untextured-area light (kind flat_light, tests/fixtures/
      front_chart.py FLAT_KIND), per the USER RULING 2026-11-21 audit r7:
      gate amp_at_light = luminance at the light / light value (1.0) <=
      PB0_V2C_AMP_CEIL[lens] (0.0533 lens 35 / 0.0199 lens 50, from the
      probe-B0 V2c-front record, never loosened), and keep the V2 -> V2c
      core/ring drop >= LIVENESS_DROP as the liveness check. The core/ring
      ceiling 0.040137 is retired for this light; its pair is printed as a
      recorded value (audit r7, runs/s35_front/audit-B-r7/flat_metric.log,
      light (777, 1380), rf 0.300, +2.0 D, pf 45/43: core/ring V2 235.6115
      -> V2c 1.5295 lens 35, V2 237.6305 -> V2c 0.9003 lens 50;
      amp_at_light V2 1.00000 -> V2c 0.00646 lens 35, V2 0.99999 -> V2c
      0.00378 lens 50). A miss is a STOP: never adjust a ceiling or the
      light to pass it, report the number."""
    t = _v2(lens)
    ch, depth, mask = _chart_scene(t)
    lights = ch.front_lights()

    def _render_core(v2c_on):
        store = {}
        spy, real = _gb2_spy(store)
        front_mod.front_composite = spy
        orig = front_mod._V2C_ENABLED
        front_mod._V2C_ENABLED = bool(v2c_on)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                _, lin = render_it(t, ch.image, depth, mask,
                                   bright_thresh=1e9)
        finally:
            front_mod._V2C_ENABLED = orig
            front_mod.front_composite = real
        ps = float(store["pix_scale"])
        Kf = max(3, int(round(int(t["front"]["box"]) * ps) | 1)) \
            if ps < 0.95 else int(t["front"]["box"])
        pf = Kf // 2
        lin64 = np.asarray(lin, dtype=np.float64)
        cores = [_sharp_core_ratio(lin64, (ln.row, ln.col), pf)
                 for ln in lights]
        # luminance at each light pixel (the probe-B0 amp_at_light base,
        # item2_thin.py:107-110; the flat light's value over 1.0 is the
        # audit r7 gated metric) — the full-frame luminance is computed
        # ONCE here, not once per light
        L = _lum(lin64)
        amps = [float(L[ln.row, ln.col]) for ln in lights]
        return cores, amps

    core_v2, amps_v2 = _render_core(False)
    core_v2c, amps_v2c = _render_core(True)
    iso = [i for i, ln in enumerate(lights) if ln.kind == "isolated_light"]
    assert iso, "the chart must carry isolated front lights"
    flat = [i for i, ln in enumerate(lights) if ln.kind == FC.FLAT_KIND]
    assert len(flat) == 1, (
        "the chart must carry exactly one flat_light (user ruling "
        f"2026-11-21), found {len(flat)}")
    for i, ln in enumerate(lights):
        print(f"chart sharp-core lens {lens} {ln.kind} ({ln.row},{ln.col}) "
              f"dp {ln.dp:+.2f} D: V2 {core_v2[i]:.4f}, "
              f"V2c {core_v2c[i]:.4f}, drop "
              f"{core_v2[i] - core_v2c[i]:.4f}")
    for i in iso:
        # USER RULING 2026-11-21 (RULINGS.md, Tier B audit r5 STOP ruling):
        # on the checker-patch lights gate ONLY the V2 -> V2c drop and
        # RECORD the V2c ratio (measured with the centred ring in
        # runs/s35_front/audit-B-r5/sharpcore_fixed.log: V2c 0.7560 lens 35
        # / 0.5319 lens 50 at (100, 950), drops 1.4877 / 1.7123). No
        # ceiling assert here: the 0.040137 core/ring ceiling does not
        # transfer to a light over the textured subject, and it is RETIRED
        # for the flat light too by the audit r7 ruling — its probe-B0
        # item 2 basis (0.020136571969177862, item2.json:5138, tag
        # light1_2.0_r0.9_br) is an out_at_light/window peak over the
        # TEXTURED FF fixture, not a flat diffuse background (see the block
        # above PB0_V2C_SHARP_CORE). The ruled amp_at_light ceiling is
        # carried by the flat_light below.
        ln = lights[i]
        drop = core_v2[i] - core_v2c[i]
        print(f"chart sharp-core GATE lens {lens} isolated ({ln.row},"
              f"{ln.col}) dp {ln.dp:+.2f} D: V2 {core_v2[i]:.4f} -> V2c "
              f"{core_v2c[i]:.4f} (drop {drop:.4f} >= {LIVENESS_DROP}; "
              f"V2c {core_v2c[i]:.4f} RECORDED, no ceiling on the checker "
              "patch — user ruling 2026-11-21)")
        assert drop >= LIVENESS_DROP, (lens, ln.row, ln.col, ln.dp, drop)
    for i in flat:
        # USER RULING 2026-11-21, Tier B audit r7 (RULINGS.md): the
        # isolated light over the FLAT untextured area is gated on
        # amp_at_light = luminance at the light / light value (1.0) with
        # the per-lens probe-B0 V2c-front ceilings PB0_V2C_AMP_CEIL
        # (0.0533 lens 35 / 0.0199 lens 50, never loosened), and the
        # V2 -> V2c core/ring drop >= LIVENESS_DROP is kept as the
        # liveness check. The 0.040137 core/ring ceiling is RETIRED for
        # this light (its r5 premise was wrong — see the block above
        # PB0_V2C_SHARP_CORE); its pair is printed as a recorded value
        # (audit r7, runs/s35_front/audit-B-r7/flat_metric.log: core/ring
        # V2 235.6115 -> V2c 1.5295 lens 35, V2 237.6305 -> V2c 0.9003
        # lens 50; amp_at_light V2 1.00000 -> V2c 0.00646 lens 35, V2
        # 0.99999 -> V2c 0.00378 lens 50). A miss is a STOP: report the
        # number, never loosen a ceiling or move the light.
        ln = lights[i]
        ceil = PB0_V2C_AMP_CEIL[lens]
        amp_v2 = amps_v2[i] / FLAT_LIGHT_VALUE
        amp_at_light = amps_v2c[i] / FLAT_LIGHT_VALUE
        print(f"chart flat_light GATE lens {lens} ({ln.row},{ln.col}) "
              f"dp {ln.dp:+.2f} D: amp_at_light V2 {amp_v2:.5f} -> V2c "
              f"{amp_at_light:.5f} (ceiling {ceil:.4f}, user ruling "
              f"2026-11-21 audit r7); RETIRED core/ring recorded V2 "
              f"{core_v2[i]:.4f} -> V2c {core_v2c[i]:.4f}, drop "
              f"{core_v2[i] - core_v2c[i]:.4f} >= {LIVENESS_DROP} "
              "(liveness; the 0.040137 ceiling is retired for this "
              "light)")
        assert amp_at_light <= ceil, (
            "STOP: flat_light misses the amp_at_light ceiling — report "
            "with numbers, never loosen (user ruling 2026-11-21, Tier B "
            "audit r7)",
            lens, ln.row, ln.col, ln.dp, amp_at_light, ceil)
        assert core_v2[i] - core_v2c[i] >= LIVENESS_DROP, (
            "STOP: flat_light V2 -> V2c core/ring drop below the liveness "
            "margin — report with numbers, never loosen (user ruling "
            "2026-11-21, Tier B audit r7)",
            lens, ln.row, ln.col, ln.dp, core_v2[i], core_v2c[i])
