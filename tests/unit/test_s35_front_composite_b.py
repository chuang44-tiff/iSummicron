"""s35 B3 front-composite tests, part 2 (V2b, stamp, bright split; split from test_s35_front_composite.py).
"""
from __future__ import annotations

import contextlib
import dataclasses
import io

import numpy as np
import pytest
from scipy.ndimage import binary_dilation

from summicron.render import convolve
from summicron.render import _front as front_mod
from tests.fixtures import front_truth as ft
from tests.fixtures import front_expect as fx
from tests.fixtures import front_composite_common as common
from tests.fixtures.front_composite_common import *  # noqa: F401,F403
from tests.fixtures.front_composite_common import _v2b_scene  # noqa: F401


@pytest.fixture(autouse=True)
def _live_modules():
    """Rebind this file's (and the helpers') convolve/front_mod to the live modules."""
    import importlib
    g = globals()
    g["convolve"] = importlib.import_module("summicron.render.convolve")
    g["front_mod"] = importlib.import_module("summicron.render._front")
    common.convolve = g["convolve"]
    common.front_mod = g["front_mod"]
    yield

# ---------------------------------------------------------------------------
# V2b (G-B8 "V2b disabled" fast half; the real factor-20 gate is slow below)
# ---------------------------------------------------------------------------

def test_v2b_disabled_mutant_changes_the_band():
    tensor, u8, depth, mask = _v2b_scene()
    orig = convolve._v2b_behind
    with contextlib.redirect_stdout(io.StringIO()):
        _, lin = render_it(tensor, u8, depth, mask)
        convolve._v2b_behind = lambda **kw: None
        try:
            _, off = render_it(tensor, u8, depth, mask)
        finally:
            convolve._v2b_behind = orig
    S_b = binary_dilation(mask, structure=np.ones((3, 3), dtype=bool),
                          iterations=PB + 1) & ~mask
    changed = (lin != off).any(axis=-1) & S_b
    assert int(changed.sum()) > 0, "V2b must change the S_b band"


def test_v2b_behind_mask_is_the_continuous_form():
    """OB-3 (user ruling 2026-12-02): the V2b coverage source is
    u = 1 - m*(1 - a_f), the same form V2c uses (OB-15): exactly 1.0 off
    the front mask, clip(a_f) on it."""
    tensor, u8, depth, mask = _v2b_scene()
    seen = {}
    orig_b = convolve._v2b_behind
    orig_g = convolve._layered_gather_diffuse
    grabs = []

    def spy_b(**kw):
        seen["m"] = np.asarray(kw["front_mask"], dtype=bool).copy()
        seen["a_f"] = np.asarray(kw["a_f"], dtype=np.float32).copy()
        seen["pad"] = kw["pad"]
        return orig_b(**kw)

    def spy_g(**kw):
        grabs.append(np.array(kw["img_padded"][..., 0], copy=True))
        return orig_g(**kw)

    convolve._v2b_behind = spy_b
    convolve._layered_gather_diffuse = spy_g
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            render_it(tensor, u8, depth, mask, occlusion="off")
    finally:
        convolve._v2b_behind = orig_b
        convolve._layered_gather_diffuse = orig_g
    # the back pass, then V2b's colour gather, then V2b's coverage gather
    assert len(grabs) == 3, "back pass + the two V2b gathers"
    pad = seen["pad"]
    u = grabs[2][pad:-pad, pad:-pad]
    m, a_f = seen["m"], seen["a_f"]
    expect = (np.float32(1.0)
              - m.astype(np.float32)
              * (np.float32(1.0) - np.clip(a_f, 0.0, 1.0)))
    assert m.any() and (~m).any()
    assert (u[~m] == np.float32(1.0)).all(), "exactly 1.0 off the front"
    assert (u[m] == np.clip(a_f, 0.0, 1.0)[m]).all(), "a_f where m = 1"
    assert np.allclose(u, expect, atol=1e-7, rtol=0)
    assert (a_f[m] > 0).any(), "scene must have a nonzero a_f on the front"


def test_v2b_not_applied_under_on():
    """OB-4 / §2.4: under ON the V2b gathers are not run at all."""
    tensor, u8, depth, mask = _v2b_scene()
    calls = []
    orig = convolve._v2b_behind

    def spy(**kw):
        calls.append(1)
        return orig(**kw)

    convolve._v2b_behind = spy
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            render_it(tensor, u8, depth, mask, occlusion="off")
        assert len(calls) == 1
        with contextlib.redirect_stdout(io.StringIO()):
            render_it(tensor, u8, depth, mask, occlusion="on")
        assert len(calls) == 1, "V2b must not run under ON"
    finally:
        convolve._v2b_behind = orig


# ---------------------------------------------------------------------------
# G-B13 (fast half): two front planes vs the independent ADDITIVE truth;
# G-B14 non-negativity under the OB-11 form
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_two_planes_vs_additive_truth_and_nonnegative():
    tensor = make_tensor_dict()
    u8 = scene(seed=17)
    depth = np.full((N, N), FOCUS, dtype=np.float32)
    depth[:, :48] = z_for_dp(0.3)                 # half plane
    depth[30:60, 20:50] = z_for_dp(1.0)           # 30 px strip over it
    mask = depth < np.float32(FOCUS - 1e-9)
    st = {}
    with contextlib.redirect_stdout(io.StringIO()):
        _, lin = render_it(tensor, u8, depth, mask, stats=st)
    S = support_of(mask)
    truth, C_F, A_F, img_lin, _, _ = truth_v2c(tensor, u8, depth, mask, S)
    # FIX-1 (STOP-2 ruling): THIN-family fixture (two-plane) — assert the
    # ruled G-B4 ceilings directly (max e 1.8157e-08 AND p99.9 e 8.903e-09)
    # over the FULL frame (as before the diff — outside S both sides are the
    # byte copy of the back render, so the comparison is meaningful frame-
    # wide; no region reduction is authorized), never the §317 disc-identity
    # rtol 1e-6. A miss is a STOP.
    e_full = ft.e_metric(lin, truth)
    e = float(e_full.max())
    e999 = float(np.percentile(e_full, 99.9))
    print(f"G-B4 two-plane: max e {e:.3e} (<= {GB4_THIN_MAX_E:.3e}), "
          f"p99.9 e {e999:.3e} (<= {GB4_THIN_P999_E:.3e})")
    assert e <= GB4_THIN_MAX_E, e
    assert e999 <= GB4_THIN_P999_E, e999
    assert np.isfinite(lin).all()
    assert st["front_out_min"] >= 0.0             # G-B14 under the OB-11 form
    assert np.isfinite(st["front_coverage_max"])
    # G-B13 OVER tripwire: product vs the per-group OVER truth (Porter-Duff,
    # nearest first — the strip over the plane) is the STATED inter-object
    # error of ONE additive group. P-B0 item 9 records the max abs of
    # |prod - OVER| as 0.23879981207832301 (two_plane r 0.0, lens 35; the
    # 0.121/0.127 pair is the §0-fact-9 float64 SKEPTIC TOY, not the
    # recorded anchor). Gate: 1.5 x the RECORDED value; larger is a STOP.
    # The product must also track the ADDITIVE truth, never the OVER one.
    strip = np.zeros((N, N), dtype=bool)
    strip[30:60, 20:50] = True                     # the nearer (1.0 D) plane
    m_plane = mask & ~strip
    m_strip = mask & strip
    assert m_plane.any() and m_strip.any()
    w_f, a_f = front_partition_and_alpha(depth, mask, tensor)
    a6, w6 = a_f.astype(np.float64), w_f.astype(np.float64)
    radial, wedge, _ = fx.radial_and_wedge(N, N)
    rc = fx.r_centers(tensor["radial_edges"])
    groups = []
    for m_i in (m_strip, m_plane):                 # NEAREST first (1.0 D)
        om_i = ft.source_omegas(m_i, a6, w6)
        C_i, A_i = ft.scatter_layers(img_lin, om_i, kf_with_delta(tensor),
                                     box=BOX_F, pix_scale=1.0,
                                     radial_frac_map=radial, r_centers=rc,
                                     wedge_idx=wedge)
        groups.append((C_i, A_i))
    acc_over = ft.over_truth(img_lin.astype(np.float64), groups)
    err_over = float(np.max(np.abs(lin.astype(np.float64) - acc_over)[S]))
    # B4 (V2c-front, clamp form): probe-B0 item 8 G-B13 records for B4
    # 0.7193520367103119 (two_plane r 0.9 lens 35, tripwire 1.079...)
    _OVER_ANCHOR = 0.7193520367103119
    assert err_over <= 1.5 * _OVER_ANCHOR, err_over   # tripwire / STOP
    assert e <= err_over                               # additive is closer


# ---------------------------------------------------------------------------
# G-B8 mutants on the synthetic tensor (real-tensor mutants: kernels_live)
# ---------------------------------------------------------------------------

def _good_and_bad(mutated, dp=0.6, light=21, seed=29):
    good = make_tensor_dict()
    tensor, u8, depth, mask = block_scene(dp, light=light, seed=seed)
    good_err, _, _, _, _ = disc_error(good, u8, depth, mask, good)
    bad_err, _, _, _, _ = disc_error(mutated, u8, depth, mask, good,
                                     mutant=True)
    return good_err, bad_err


@pytest.mark.slow
def test_mutant_reused_back_kernels_fails():
    good = make_tensor_dict()
    # the back block's node 1 slice, embedded OFF-CENTRE in the 31-px front
    # box (shape stays (R, F, Hf, Hf) as the engine requires; the disc is a
    # back-kernel disc at the wrong offset, not the front one)
    src = good["kernels"][:, 1]                      # (R, 15, 15)
    emb = np.zeros((R, BOX_F, BOX_F), dtype=np.float32)
    emb[:, 4:4 + BOX_B, 9:9 + BOX_B] = src
    bad_kf = np.repeat(emb[:, None], len(FRONT_DP), axis=1).astype(
        np.float32)
    bad = make_tensor_dict(front_kernels=bad_kf)
    good_err, bad_err = _good_and_bad(bad)
    assert good_err <= RTOL_E
    assert bad_err > 1e-3, bad_err


@pytest.mark.slow
def test_mutant_mirrored_front_fails():
    good = make_tensor_dict()
    bad = make_tensor_dict(
        front_kernels=good["front"]["kernels"][:, :, :, ::-1].copy())
    good_err, bad_err = _good_and_bad(bad)
    assert good_err <= RTOL_E
    assert bad_err > 1e-3, bad_err


@pytest.mark.slow
def test_mutant_radial_reversed_fails():
    good = make_tensor_dict()
    bad = make_tensor_dict(
        front_kernels=good["front"]["kernels"][::-1].copy())
    good_err, bad_err = _good_and_bad(bad)
    assert good_err <= RTOL_E
    assert bad_err > 1e-3, bad_err


@pytest.mark.slow
def test_mutant_rot_deg_flipped_fails(monkeypatch):
    good = make_tensor_dict()
    tensor, u8, depth, mask = block_scene(0.6, light=21, seed=29)
    good_err, _, _, _, _ = disc_error(good, u8, depth, mask, good)
    assert good_err <= RTOL_E
    real_rot = convolve.ndimage_rotate
    monkeypatch.setattr(
        convolve, "ndimage_rotate",
        lambda k, deg, **kw: real_rot(k, -float(deg), **kw))
    S = support_of(mask)
    truth = truth_v2c(good, u8, depth, mask, S)[0]
    with contextlib.redirect_stdout(io.StringIO()):
        _, lin = render_it(good, u8, depth, mask)
    assert float(ft.e_metric(lin, truth)[S].max()) > 1e-3


def test_mutant_coverage_independent_of_stamp():
    """Coverage must be L1-only (§2.3): a stamp change must not move it."""
    tensor, u8, depth, mask = block_scene(0.6, light=21, seed=31)
    st = {}
    with contextlib.redirect_stdout(io.StringIO()):
        render_it(tensor, u8, depth, mask, stats=st)
    real_stamp = convolve._bright_stamp
    convolve._bright_stamp = lambda r, g: real_stamp(r, g) * np.float32(3.0)
    try:
        st2 = {}
        with contextlib.redirect_stdout(io.StringIO()):
            render_it(tensor, u8, depth, mask, stats=st2)
    finally:
        convolve._bright_stamp = real_stamp
    assert st2["front_coverage_min"] == st["front_coverage_min"]
    assert st2["front_coverage_max"] == st["front_coverage_max"]


def test_mutant_l1_for_bright_colour_fails():
    """The bright colour must go through the STAMP: replacing the stamp by
    the L1 kernel must change the render (with the bright pass live)."""
    tensor, u8, depth, mask = block_scene(0.6, yx=(48, 48), light=15,
                                          seed=37, bright=True,
                                          base=BASE_V2C)
    with contextlib.redirect_stdout(io.StringIO()):
        _, lin = render_it(tensor, u8, depth, mask, bright_thresh=0.5,
                           bright_stamp_gain=2.0)
    real_stamp = convolve._bright_stamp
    convolve._bright_stamp = lambda r, g: np.asarray(r, dtype=np.float32)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            _, mut = render_it(tensor, u8, depth, mask, bright_thresh=0.5,
                               bright_stamp_gain=2.0)
    finally:
        convolve._bright_stamp = real_stamp
    assert not np.array_equal(lin, mut), "bright colour must use the stamp"


def test_bright_split_front_and_back_agree_in_the_core():
    """§0 fact 3 / OB-13 / B3 proof (Skeptic 8): the composite recomputes
    the region-aware bright split on the FRONT-padded luminance (per-pass
    split, D-B9). Interior pixels whose region windows never see the pad
    must split BYTE-IDENTICALLY in front and back passes (Skeptic measured
    no difference on fg_p10); any difference beyond that core is PRINTED,
    not gated (the kitchen / chart rule)."""
    tensor, u8, depth, mask = block_scene(0.6, light=21, seed=31,
                                          bright=True)
    calls = []
    real_bw = convolve._compute_region_aware_bright_weight

    def spy(lum, *a, **kw):
        w = real_bw(lum, *a, **kw)
        calls.append((np.array(lum, copy=True), np.array(w, copy=True), a))
        return w

    convolve._compute_region_aware_bright_weight = spy
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            render_it(tensor, u8, depth, mask, bright_thresh=0.5,
                      bright_stamp_gain=2.0)
    finally:
        convolve._compute_region_aware_bright_weight = real_bw
    by_pad = {}
    for lum, w, a in calls:
        for pad in (PF, PB):
            if lum.shape[:2] == (N + 2 * pad, N + 2 * pad):
                by_pad.setdefault(pad, (lum, w, a))
    assert PF in by_pad and PB in by_pad, "front and back split both run"
    lum_f, w_f_bw, a_f_bw = by_pad[PF]
    lum_b, w_b_bw, a_b_bw = by_pad[PB]
    # same rules (thresh / region size / floor / norm pct) on both calls:
    assert a_f_bw == a_b_bw, "the bright split must use the render's params"
    rs = int(a_b_bw[1])                            # bright_pass_region_size
    core0, core1 = rs, N - rs
    assert core1 > core0, (N, rs)                  # core exists at this N
    cut_f = (slice(PF + core0, PF + core1), slice(PF + core0, PF + core1))
    cut_b = (slice(PB + core0, PB + core1), slice(PB + core0, PB + core1))
    # the unpadded luminance the two passes see must be the SAME image:
    np.testing.assert_array_equal(lum_f[PF:-PF or None, PF:-PF or None],
                                  lum_b[PB:-PB or None, PB:-PB or None])
    wf = w_f_bw[cut_f]
    wb = w_b_bw[cut_b]
    assert wf.tobytes() == wb.tobytes(), (
        "front and back bright splits must agree byte-for-byte in the core")
    # printed, not gated, beyond the core:
    full_f = w_f_bw[PF:PF + N, PF:PF + N]
    full_b = w_b_bw[PB:PB + N, PB:PB + N]
    print(f"bright split front-vs-back, whole frame: max abs diff "
          f"{float(np.max(np.abs(full_f - full_b))):.3e} (not gated)")

