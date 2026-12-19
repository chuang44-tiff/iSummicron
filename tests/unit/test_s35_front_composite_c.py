"""s35 B3 front-composite tests, part 3 (mutants vs truth; split from test_s35_front_composite.py).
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


def test_mutant_mask_polarity_swapped_fails():
    """G-B8 'mask polarity swapped (front pixels treated as back)' (§B3
    proof list): flipping m inside the composite must be CAUGHT — either a
    §2.6 gate raises, or the output moves by more than the structural
    detail of the fixture."""
    tensor, u8, depth, mask = block_scene(0.6, light=21, seed=59)
    real = front_mod.front_composite

    def flipped(**kw):
        kw = dict(kw)
        kw["front_mask"] = ~np.asarray(kw["front_mask"], dtype=bool)
        return real(**kw)

    front_mod.front_composite = flipped
    caught = False
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                _, lin_bad = render_it(tensor, u8, depth, mask)
            except RuntimeError as e:
                assert "Gate FAIL" in str(e), e
                caught = True
    finally:
        front_mod.front_composite = real
    if not caught:
        with contextlib.redirect_stdout(io.StringIO()):
            _, lin_good = render_it(tensor, u8, depth, mask)
        d = float(np.max(np.abs(lin_bad - lin_good)[support_of(mask)]))
        assert d > 0.05, d                         # polarity swap must show


def test_mutant_coverage_gathered_at_output_fails():
    """G-B8 'coverage gathered at the output instead of scattered' (§B3
    proof list): the gather model weights the coverage by omega AT THE
    OUTPUT pixel, so BACK pixels beside the front block are never covered
    (A_gat = 0 off the mask). On the full-contrast edge fixture the gather
    composite then misses the A_F * 1.0 spill correction on the ring — the
    product must follow the SCATTER coverage."""
    tensor = make_tensor_dict()
    u8 = np.full((N, N, 3), 255, dtype=np.uint8)
    y0, x0, light = 38, 38, 21
    u8[y0:y0 + light, x0:x0 + light] = 0
    depth = np.full((N, N), FOCUS, dtype=np.float32)
    depth[y0:y0 + light, x0:x0 + light] = z_for_dp(0.6)
    mask = depth < np.float32(FOCUS - 1e-9)
    S = support_of(mask)
    with contextlib.redirect_stdout(io.StringIO()):
        _, lin = render_it(tensor, u8, depth, mask)
    truth, C_F, A_F, img_lin, B_i, cov_i = truth_v2c(tensor, u8, depth,
                                                     mask, S)
    img64 = img_lin.astype(np.float64)
    assert float(ft.e_metric(lin, truth)[S].max()) <= RTOL_E
    mut = ft.composite(img64, C_F, A_F * mask.astype(np.float64), mask, S,
                       v2c=True, B_i=B_i, cov_i=cov_i)
    back_ring = S & ~mask
    err = float(np.max(np.abs(mut - truth)[back_ring]))
    assert err > 1e-3, err     # the gather mutant must be distinguishable


@pytest.mark.slow
def test_mutant_wedge_shifted_fails(monkeypatch):
    """G-B8 'wedge shifted' (§317 mutant list): the wedge a pixel draws its
    rotated kernel from is perturbed by one sector (mod 8); the disc must
    be caught against the independent truth (the hand-built kernels are
    asymmetric per rotation angle, so a shifted assignment is wrong)."""
    good = make_tensor_dict()
    tensor, u8, depth, mask = block_scene(0.6, light=21, seed=29)
    good_err, _, _, _, _ = disc_error(good, u8, depth, mask, good)
    assert good_err <= RTOL_E
    real_sc = convolve._scatter_one_slab_fixed_d_basis

    def shifted(*a, **kw):
        if "wedge_idx" in kw:
            kw = dict(kw)
            wi = np.asarray(kw["wedge_idx"])
            kw["wedge_idx"] = ((wi + 1) % convolve.N_ANG).astype(wi.dtype)
        return real_sc(*a, **kw)

    monkeypatch.setattr(convolve, "_scatter_one_slab_fixed_d_basis", shifted)
    S = support_of(mask)
    truth = truth_v2c(good, u8, depth, mask, S)[0]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            _, lin = render_it(good, u8, depth, mask)
    except RuntimeError as exc:
        # B4: a §2.6 gate raised by the mutant render is a catch as well
        assert "Gate FAIL" in str(exc), exc
        return
    err = float(ft.e_metric(lin, truth)[S].max())
    assert err > 1e-3, err         # wrong wedge per pixel must be caught


@pytest.mark.slow
def test_depth_ramp_through_focus_matches_truth():
    """G-B4 fixture list: the DEPTH-RAMP-THROUGH-FOCUS case (P-B0 item 3;
    it was never measured — recorded DEVIATION). A diopter-linear ramp
    from -0.3 D (defocused back) through focus to +1.0 D (the nearest front
    node, no beyond pixels). Gated on S against the independent float64
    scatter + composite; the BEHIND input of the composite truth is the
    render's own back_out (captured) — the back pass is Tier A territory
    gated elsewhere, the front math stays independent (recorded DEVIATION).
    No thin/epsilon regime exists here: every front pixel has front
    neighbours as sources, so A_F is O(1) and the B3 gate applies.

    FIX-1 (composite audit r3, B4 test contract RULINGS 2026-11-20 'tests
    that assert the V2 form are re-derived to V2c'): the truth is the
    SHIPPED V2c form — ft.composite(..., v2c=True, B_i=B_i, cov_i=cov_i)
    with (B_i, cov_i) from the independent ft.inpaint (OB-1 option ii,
    OB-10 ramp), mirroring truth_v2c on this hand tensor except that the
    behind image is the captured back_out (the recorded DEVIATION above).
    The r3 audit measured the product against THIS truth at max e
    8.071e-10 / p99.9 5.401e-10 (under the thin ceilings); against the
    stale V2 truth it was 1.628e-05 / 1.220e-05 — the OB-15 effect (the
    ruled continuous V2c mask), not a product error. The ruled thin
    ceilings 1.8157e-08 / 8.903e-09 stay unchanged, and _V2C_ENABLED is
    never disabled here."""
    good = make_tensor_dict()
    u8 = scene(seed=27)
    depth = np.empty((N, N), dtype=np.float32)
    for i, dp in enumerate(np.linspace(-0.3, 1.0, N)):
        depth[i, :] = np.float32(1.0 / (1.0 / FOCUS + dp))
    mask = depth < np.float32(FOCUS - 1e-9)
    assert mask.any() and (~mask).any()
    captured = []
    real_fc = front_mod.front_composite

    def spy(**kw):
        captured.append(np.array(kw["back_out"], copy=True))
        return real_fc(**kw)

    front_mod.front_composite = spy
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            _, lin = render_it(good, u8, depth, mask)
    finally:
        front_mod.front_composite = real_fc
    assert len(captured) == 1
    C_F, A_F, img_lin, w_f, a_f = truth_layers(good, u8, depth, mask)
    S = support_of(mask)
    # FIX-1 (audit r3): V2c truth (B4 test contract). B_i and cov_i come
    # from the independent ft.inpaint exactly as truth_v2c builds them
    # (front-kernel OB-1 ii inpaint at the pixel's own front node), with
    # a_f / w_f from truth_layers' 4th and 5th outputs.
    om = ft.source_omegas(mask, a_f.astype(np.float64),
                          w_f.astype(np.float64))
    radial, wedge, _ = fx.radial_and_wedge(*img_lin.shape[:2])
    rc = fx.r_centers(good["radial_edges"])
    B_i, cov_i = ft.inpaint(
        img_lin, mask, om, w_f.astype(np.float64), kf_with_delta(good),
        a_f=a_f.astype(np.float64), box=BOX_F, pix_scale=1.0,
        radial_frac_map=radial, r_centers=rc, wedge_idx=wedge)
    truth = ft.composite(captured[0].astype(np.float64), C_F, A_F, mask, S,
                         v2c=True, B_i=B_i, cov_i=cov_i)
    # FIX-1 (STOP-2 ruling): DEPTH-RAMP is a thin-family fixture — assert the
    # ruled G-B4 ceilings (max 1.8157e-08 AND p99.9 8.903e-09) over S, not
    # the §317 disc-identity rtol 1e-6. A miss is a STOP.
    eS = ft.e_metric(lin, truth)[S]
    err = float(eS.max())
    err999 = float(np.percentile(eS, 99.9))
    print(f"G-B4 depth-ramp measured max e: {err:.3e} "
          f"(<= {GB4_THIN_MAX_E:.3e}), p99.9 e: {err999:.3e} "
          f"(<= {GB4_THIN_P999_E:.3e})")
    assert err <= GB4_THIN_MAX_E, err
    assert err999 <= GB4_THIN_P999_E, err999
    assert np.isfinite(lin).all()


@pytest.mark.slow
def test_mutant_snap_at_output_fails():
    """§2.2 source-side snap: an output-side snap model must be
    distinguishable from the product at the front block."""
    # dp chosen so the snap alpha is ~0.5 (dmap 0.05 on this coarse back
    # grid): the source-side snap then genuinely redistributes weight
    # between the delta row and the node rows.
    tensor, u8, depth, mask = block_scene(0.52, light=5, seed=41, base=BASE_V2C)
    w_f, a_f = front_partition_and_alpha(depth, mask, tensor)
    assert 0.2 < float(a_f[mask].mean()) < 0.8
    S = support_of(mask)
    with contextlib.redirect_stdout(io.StringIO()):
        _, lin = render_it(tensor, u8, depth, mask)
    truth, C_F, A_F, img_lin, B_i, cov_i = truth_v2c(tensor, u8, depth,
                                                     mask, S)
    assert float(ft.e_metric(lin, truth).max()) <= RTOL_E
    omega_m = np.zeros_like(w_f, dtype=np.float64)
    omega_m[0] = mask * w_f[0]
    for j in range(1, w_f.shape[0]):
        omega_m[j] = mask * w_f[j]
    radial, wedge, _ = fx.radial_and_wedge(N, N)
    rc = fx.r_centers(tensor["radial_edges"])
    Cm, Am = ft.scatter_layers(img_lin, omega_m, kf_with_delta(tensor),
                               box=BOX_F, pix_scale=1.0,
                               radial_frac_map=radial, r_centers=rc,
                               wedge_idx=wedge)
    base = ft.composite(img_lin.astype(np.float64), Cm, Am, mask, S,
                        v2c=True, B_i=B_i, cov_i=cov_i)
    af6 = a_f.astype(np.float64)[:, :, None]
    mut = np.where(S[:, :, None], af6 * img_lin + (1.0 - af6) * base, base)
    assert float(ft.e_metric(mut, truth).max()) > 1e-4


def test_mutant_omega_at_output_fails():
    """G-B8 "omega applied at the output instead of at the source" — the
    Tier A gather model: conv(img, K) * omega_j(y). It puts NO spill on the
    back pixels beside an isolated light; the product must."""
    tensor, u8, depth, mask = block_scene(0.6, yx=(48, 48), light=3, seed=43)
    with contextlib.redirect_stdout(io.StringIO()):
        _, lin = render_it(tensor, u8, depth, mask)
    # back pixel 8 px from the light, inside S: the scatter spills (bytes
    # differ from B); an output-side omega would copy B there exactly.
    y, x = 48, 48
    depth_back = np.where(mask, np.float32(FOCUS), depth).astype(np.float32)
    with contextlib.redirect_stdout(io.StringIO()):
        _, ref = render_it(tensor, u8, depth_back, None)
    assert not np.array_equal(lin[y + 8, x], ref[y + 8, x])


def test_mutant_field_at_source_fails():
    """Ruling 11.5 (output-side field weights): the source-side mutant must
    be distinguishable from the product on the disc."""
    tensor, u8, depth, mask = block_scene(0.6, light=21, seed=47)
    S = support_of(mask)
    with contextlib.redirect_stdout(io.StringIO()):
        _, lin = render_it(tensor, u8, depth, mask)
    truth, C_F, A_F, img_lin, B_i, cov_i = truth_v2c(tensor, u8, depth,
                                                     mask, S)
    assert float(ft.e_metric(lin, truth).max()) <= RTOL_E
    w_f, a_f = front_partition_and_alpha(depth, mask, tensor)
    om = ft.source_omegas(mask, a_f.astype(np.float64),
                          w_f.astype(np.float64))
    radial, wedge, _ = fx.radial_and_wedge(N, N)
    rc = fx.r_centers(tensor["radial_edges"])
    Cm, Am = ft.scatter_layers(img_lin, om, kf_with_delta(tensor),
                               box=BOX_F, pix_scale=1.0,
                               radial_frac_map=radial, r_centers=rc,
                               wedge_idx=wedge, field_at_source=True)
    mut = ft.composite(img_lin.astype(np.float64), Cm, Am, mask, S,
                       v2c=True, B_i=B_i, cov_i=cov_i)
    assert float(ft.e_metric(mut, truth)[S].max()) > 1e-4


def test_support_ring_and_pad_relation_detected():
    """G-B8 "S too small by 1 px" / "pads swapped in S": the outermost ring
    of S is COMPUTED (bytes differ from the copy-B render), and pixels
    outside the back band but inside the front reach change too — shrinking
    S to max(pb,pb)+1 or pb+1 would be caught."""
    tensor, u8, depth, mask = block_scene(0.6, yx=(48, 48), light=9, seed=53,
                                          base=BASE_V2C)
    yy, xx = np.mgrid[:N, :N]
    dist = np.maximum(np.abs(yy - 48), np.abs(xx - 48))
    S = support_of(mask)
    ring = dist == max(PF, PB) + 1
    inside_far = (dist > PB + 1) & (dist <= PF)
    depth_back = np.where(mask, np.float32(FOCUS), depth).astype(np.float32)
    with contextlib.redirect_stdout(io.StringIO()):
        _, lin = render_it(tensor, u8, depth, mask)
        _, ref = render_it(tensor, u8, depth_back, None)
    assert S[ring].any()
    changed = (lin != ref).any(axis=-1)
    assert changed[ring].any(), "outer S ring must be computed, not copied"
    assert changed[inside_far].any(), "front reach beyond the back band"


def test_mutant_back_over_front_detected():
    """'back OVER front' must fail: the normalised scatter averages the
    neighbourhood (a dark inset inside a bright block renders GREY), while
    a back-over-front copy keeps every subject pixel sharp. A uniform block
    would not discriminate (the normalised mean equals the block value), so
    the fixture carries structure."""
    # the block must span the kernel footprint (21 px vs the lobes at
    # 6-14 px offset): a 5 px block has ~zero node-kernel self-overlap and
    # the delta row would dominate the ratio legitimately.
    tensor, u8, depth, mask = block_scene(0.6, light=21, seed=59)
    u8[47:50, 47:50] = 8                    # dark 3x3 inset, block centre
    img_lin = fx.srgb_to_linear(u8.astype(np.float32) / 255.0)
    with contextlib.redirect_stdout(io.StringIO()):
        _, lin = render_it(tensor, u8, depth, mask)
    d = float(np.max(np.abs(lin[mask] - img_lin[mask])))
    assert d > 0.05, d   # a back-over-front product keeps every pixel sharp

