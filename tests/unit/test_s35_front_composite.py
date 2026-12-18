"""s35 B3 (fast + slow): the Tier B front-over composite, V2 + V2b.

locked-spec-s35-composite.md §4 G-B1..G-B14 (except the V2c gates, which are
B4's). The fast half uses a hand-built schema-2.0 tensor dict and small
images at pix_scale 1 (K >= 15, asymmetric front kernels) and compares the
product against the INDEPENDENT float64 scatter truth in
``tests/fixtures/front_truth.py`` (which imports nothing from the render
package). The metric is probe-B0's ``e = |d| / max(truth, 1)``; the task
binding for this package is rtol 1e-6 on the full-disc footprint (the P-B0
G-B4 ceilings re-measure the real tensors in the slow tests and in
``test_s35_front_kernels_live.py``). Isolated thin lights (den ~ A_F near
epsilon) are the G-B7 report-only case at B3 — they are never value-gated
(gates from B4 on, per §4 G-B4).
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



@pytest.fixture(autouse=True)
def _live_modules():
    """Other tests re-import summicron.render.convolve, so the module bound at
    collection time can be stale while _front reaches the live one. Rebind the
    globals of this file to the live modules before every test."""
    import importlib
    g = globals()
    g["convolve"] = importlib.import_module("summicron.render.convolve")
    g["front_mod"] = importlib.import_module("summicron.render._front")
    yield


FOCUS = 0.7
R = 12
D = 11
BOX_B = 15
BOX_F = 31
PF, PB = BOX_F // 2, BOX_B // 2          # pf >= pb (G-B5 pad relation)
FRONT_DP = (0.1, 0.3, 0.6, 1.0)          # hand-built front nodes
# B4: under V2c a front pixel's own light is no longer amplified by 1/A_F
# (the V2 form divided C_F by A_F < 1 inside m); the hand-built kernels
# spread a small light over a footprint whose coverage sums to ~0.5 of |m|,
# so on the default dark frame (u8 ~ 2..5) the light carries most of the
# frame energy and the §2.6 total-energy gate [0.85, 100] cannot hold.
# Scenes with small lights therefore get a brighter dark-ish background
# (u8 ~ 40..43). The gate and its range are untouched.
BASE_V2C = 40
N = 96
RTOL_E = 1e-6                              # task: footprint vs truth, rtol 1e-6
# FIX-1 (RULINGS 2026-11-20, STOP-2): the G-B4 e-ceilings are RULED numbers,
# asserted directly — never the loose rtol 1e-6 of the §317 disc-identity
# proofs. Thin/wire/slit/two-plane/depth-ramp family: max e 1.8157e-08 and
# p99.9 e 8.903e-09 (probe-B0 measurements). Dense planes (dense_block,
# two_rows_plane and alike): max e 2e-7. A miss is a STOP, never a looser
# tolerance.
GB4_THIN_MAX_E = 1.8157472057421872e-08
GB4_THIN_P999_E = 8.902582205705645e-09
GB4_DENSE_MAX_E = 2e-7
FLAT_CEIL = 2e-6                           # G-B1, tightened by probe-B0 item 8
OD = np.linspace(FOCUS, 20.0, D)           # increasing back object distances


# ---------------------------------------------------------------------------
# hand-built v2 tensor dict (the render only reads kernels / metadata / the
# front block; the loader's schema rules are exercised elsewhere)
# ---------------------------------------------------------------------------

def _gauss(size, cy, cx, sy, sx):
    ys = np.arange(size, dtype=np.float64) - cy
    xs = np.arange(size, dtype=np.float64) - cx
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    return np.exp(-(yy * yy / (2.0 * sy * sy) + xx * xx / (2.0 * sx * sx)))


def make_back_kernels():
    k = np.zeros((R, D, BOX_B, BOX_B), dtype=np.float32)
    c = BOX_B // 2
    k[:, 0, c, c] = 1.0
    for r in range(R):
        for d in range(1, D):
            oy = 1 + (d % 3) + (r % 2)
            ox = -(1 + (d % 2) + (r % 3))
            sy = 1.4 + 0.06 * r + 0.02 * d
            sx = 1.9 + 0.05 * r + 0.03 * d
            g = _gauss(BOX_B, c + oy, c + ox, sy, sx)
            k[r, d] = g / g.sum()
    return k


def make_front_kernels():
    kf = np.zeros((R, len(FRONT_DP), BOX_F, BOX_F), dtype=np.float64)
    c = BOX_F // 2
    for r in range(R):
        for j in range(len(FRONT_DP)):
            oy1 = 6 + 2 * j + (r % 3)
            ox1 = -(7 + j + (r % 4))
            oy2 = -(8 + j + ((r // 3) % 3))
            ox2 = 7 + 2 * j + ((r // 4) % 4)
            sy = 2.6 + 0.4 * j + 0.05 * r
            sx = 3.4 + 0.3 * j + 0.07 * r
            g = _gauss(BOX_F, c + oy1, c + ox1, sy, sx)
            g = g + 0.5 * _gauss(BOX_F, c + oy2, c + ox2, sx, sy)
            g = g + 0.02 * _gauss(BOX_F, c, c, 9.0, 9.0)   # tail
            kf[r, j] = g / g.sum()
    return kf.astype(np.float32)


def make_tensor_dict(front_kernels=None):
    kf = make_front_kernels() if front_kernels is None else front_kernels
    od_front = np.array([1.0 / (1.0 / FOCUS + dp) for dp in FRONT_DP],
                        dtype=np.float64)          # strictly decreasing
    return {
        "kernels": make_back_kernels(),
        "radial_edges": np.linspace(0.0, 1.0, R + 1),
        "defocus_ratios": np.linspace(0.0, 1.0, D),
        "object_distances_m": OD.copy(),
        "corpus_ref_long_edge": np.int64(N),        # -> pix_scale = 1
        "focus_distance_m": np.array(FOCUS),
        "schema_version": "2.0",
        "front": {
            "kernels": kf,
            "signed_diopters": np.array(FRONT_DP, dtype=np.float64),
            "object_distances_m": od_front,
            "labels": np.array(FRONT_DP, dtype=np.float64),
            "box": BOX_F,
        },
    }


def z_for_dp(dp: float) -> np.float32:
    return np.float32(1.0 / (1.0 / FOCUS + dp))


def scene(n=N, *, seed=11, base=2):
    """Deterministic dark image (values strictly positive -> G-B14 safe)."""
    rng = np.random.default_rng(seed)
    u8 = np.full((n, n, 3), base, dtype=np.uint8)
    u8 += rng.integers(0, 4, size=(n, n, 3), dtype=np.uint8)
    return u8


def put_light(u8, yx, size, value_u8):
    y, x = yx
    h = size // 2
    u8[y - h:y - h + size, x - h:x - h + size] = value_u8


def front_partition_and_alpha(depth, front_mask, tensor):
    """Independent w_f (smoothstep front partition, Q3 clamp) and the Q2c-b
    front snap alpha, rebuilt from the published formulas (never imported)."""
    H, W = depth.shape
    F = len(FRONT_DP)
    od_front = tensor["front"]["object_distances_m"]
    od_f_wf = np.concatenate(([FOCUS], od_front))
    grid32 = -np.asarray(od_f_wf, dtype=np.float32)
    w_f = np.zeros((F + 1, H, W), dtype=np.float32)
    yy, xx = np.nonzero(front_mask)
    for y, x in zip(yy, xx):
        zt = min(float(depth[y, x]), FOCUS)
        for row, wgt in fx.pou_weights(-zt, grid32):
            w_f[row, y, x] = np.float32(wgt)
    # front dmap = the BACK curve at |dD| (piecewise linear, LINEARLY
    # extrapolated past the farthest back node), then the cos^2 snap alpha.
    od_b = np.asarray(tensor["object_distances_m"], dtype=np.float64)
    rat_b = np.asarray(tensor["defocus_ratios"], dtype=np.float64)
    x_b = np.abs(1.0 / od_b - 1.0 / FOCUS)
    alpha_f = np.zeros((H, W), dtype=np.float32)
    for y, x in zip(yy, xx):
        zt = min(float(depth[y, x]), FOCUS)
        dp = max(1.0 / zt - 1.0 / FOCUS, 0.0)
        dmap = float(np.interp(dp, x_b, rat_b))
        if dp > x_b[-1]:
            slope = (rat_b[-1] - rat_b[-2]) / (x_b[-1] - x_b[-2])
            dmap = rat_b[-1] + (dp - x_b[-1]) * slope
        alpha_f[y, x] = np.float32(
            np.cos(0.5 * np.pi * min(dmap / 0.10, 1.0)) ** 2
        )
    return w_f, alpha_f


def support_of(front_mask, pf=PF, pb=PB):
    st = np.ones((3, 3), dtype=bool)
    return binary_dilation(front_mask, structure=st,
                           iterations=max(pf, pb) + 1)


def render_it(tensor, image_u8, depth, mask, *, occlusion="off", stats=None,
              on_progress=None, front_focus=True, bright_thresh=1e9,
              bright_stamp_gain=None):
    img = image_u8.astype(np.float32) / 255.0
    return convolve.render(
        img, tensor, depth_m=depth.astype(np.float32),
        occlusion_compositing=occlusion, front_focus=front_focus,
        front_mask=mask, stats=stats, on_progress=on_progress,
        bright_thresh=bright_thresh, bright_stamp_gain=bright_stamp_gain,
    )


def kf_with_delta(tensor):
    """The front block plus the shared row-0 delta at Hf (D-B10) — the block
    the truth scatters through, mirroring the engine's kf_all."""
    kf = np.asarray(tensor["front"]["kernels"], dtype=np.float32)
    R_, F_, Hf, Wf = kf.shape
    assert Hf == Wf
    kf_all = np.zeros((R_, F_ + 1, Hf, Wf), dtype=np.float32)
    kf_all[:, 1:] = kf
    kf_all[:, 0, Hf // 2, Wf // 2] = 1.0
    return kf_all


def truth_layers(tensor, image_u8, depth, mask):
    """Independent (C_F, A_F) + img_lin for a scene (bright off, exactly the
    render's defaults)."""
    img_lin = fx.srgb_to_linear(image_u8.astype(np.float32) / 255.0)
    w_f, a_f = front_partition_and_alpha(depth, mask, tensor)
    omega = ft.source_omegas(mask, a_f.astype(np.float64),
                             w_f.astype(np.float64))
    radial, wedge, _ = fx.radial_and_wedge(*img_lin.shape[:2])
    rc = fx.r_centers(tensor["radial_edges"])
    C_F, A_F = ft.scatter_layers(
        img_lin, omega, kf_with_delta(tensor), box=BOX_F, pix_scale=1.0,
        radial_frac_map=radial, r_centers=rc, wedge_idx=wedge,
    )
    return C_F, A_F, img_lin, w_f, a_f


def truth_v2c(tensor, image_u8, depth, mask, S=None, *, truth_tensor=None):
    """Independent float64 V2c composite truth on the hand tensor (B4: the
    shipped form, OB-1 ii inpaint + OB-10 ramp). Back pass is the delta
    chain at FOCUS, so B' = img_lin. ``tensor`` builds the layers and the
    inpaint (pass the GOOD tensor for mutant comparisons). Returns
    (truth, C_F, A_F, img_lin, B_i, cov_i)."""
    t = tensor if truth_tensor is None else truth_tensor
    C_F, A_F, img_lin, w_f, a_f = truth_layers(t, image_u8, depth, mask)
    om = ft.source_omegas(mask, a_f.astype(np.float64),
                          w_f.astype(np.float64))
    radial, wedge, _ = fx.radial_and_wedge(*img_lin.shape[:2])
    rc = fx.r_centers(t["radial_edges"])
    B_i, cov_i = ft.inpaint(
        img_lin, mask, om, w_f.astype(np.float64), kf_with_delta(t),
        a_f=a_f.astype(np.float64),
        box=BOX_F, pix_scale=1.0, radial_frac_map=radial, r_centers=rc,
        wedge_idx=wedge)
    if S is None:
        S = support_of(mask)
    truth = ft.composite(img_lin.astype(np.float64), C_F, A_F, mask, S,
                         v2c=True, B_i=B_i, cov_i=cov_i)
    return truth, C_F, A_F, img_lin, B_i, cov_i


def block_scene(dp, yx=(48, 48), light=21, *, seed=11, bright=False,
                base=2):
    """Dense front BLOCK (A_F >> epsilon -> safe for the e-gated truth
    comparisons; thin fixtures are G-B7 report-only at B3)."""
    tensor = make_tensor_dict()
    u8 = scene(seed=seed, base=base)
    put_light(u8, yx, light, 200 if bright else 158)
    depth = np.full((N, N), FOCUS, dtype=np.float32)
    y, x = yx
    h = light // 2
    depth[y - h:y - h + light, x - h:x - h + light] = z_for_dp(dp)
    mask = depth < np.float32(FOCUS - 1e-9)
    return tensor, u8, depth, mask


def disc_error(tensor, u8, depth, mask, truth_tensor, *, mutant=False):
    """(max e, e-array over S, lin, img_lin, S) of the product (front-pass
    render with `tensor`) against the independent truth built from
    `truth_tensor`; the e array is returned so FIX-1 tests can assert both
    G-B4 ceilings (max AND p99.9), never just the max. B4: with
    ``mutant=True`` a §2.6 ``Gate FAIL`` raised by the mutant render counts
    as CAUGHT (error ``inf``): V2c no longer amplifies C_F/A_F inside the
    front mask, so a wrong kernel can push the total energy below the
    [0.85, 100] gate; the GOOD render never uses this path."""
    st = {}
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            _, lin = render_it(tensor, u8, depth, mask, stats=st)
    except RuntimeError as exc:
        if not (mutant and "Gate FAIL" in str(exc)):
            raise
        return float("inf"), None, None, None, None
    S = support_of(mask)
    truth, _, _, img_lin, _, _ = truth_v2c(tensor, u8, depth, mask, S,
                                           truth_tensor=truth_tensor)
    eS = ft.e_metric(lin, truth)[S]
    return float(eS.max()), eS, lin, img_lin, S


# ---------------------------------------------------------------------------
# branch skip + stdout lines (G-B9, E6)
# ---------------------------------------------------------------------------

def test_front_free_render_is_byte_identical_and_silent():
    """No pixel nearer than the focus -> today's path unchanged (branch)."""
    tensor = make_tensor_dict()
    u8 = scene(seed=5)
    depth = np.full((N, N), FOCUS, dtype=np.float32)
    empty = np.zeros((N, N), dtype=bool)
    st_on, st_off = {}, {}
    with contextlib.redirect_stdout(io.StringIO()):
        u8_on, lin_on = render_it(tensor, u8, depth, empty, stats=st_on)
        u8_off, lin_off = render_it(tensor, u8, depth, empty,
                                    front_focus=False, stats=st_off)
    assert u8_on.tobytes() == u8_off.tobytes()
    assert lin_on.tobytes() == lin_off.tobytes()
    for key in ("front_support_px", "front_coverage_min", "front_out_min",
                "front_energy_ratio"):
        assert key not in st_on and key not in st_off


def test_front_composite_line_exact_and_positioned():
    tensor, u8, depth, mask = block_scene(0.3, light=5)
    lines = []
    with contextlib.redirect_stdout(io.StringIO()):
        render_it(tensor, u8, depth, mask, on_progress=lines.append)
    fp = [i for i, l in enumerate(lines) if l.startswith("  front-pass:")]
    fc = [i for i, l in enumerate(lines) if l.startswith("  front-composite:")]
    assert len(fp) == 1 and len(fc) == 1
    assert fc[0] == fp[0] + 1, "front-composite: sits DIRECTLY after"
    import re
    assert re.fullmatch(
        r"  front-composite: front_px=\d+\.\d{3}%, front_slabs=\d+/4, "
        r"coverage_min=\d+\.\d{4}, front_energy_ratio=\d+\.\d{4}",
        lines[fc[0]],
    ), lines[fc[0]]
    assert lines[fp[0]].startswith(
        "  front-pass: active_front_slabs=")
    assert any(l.startswith("  Slab ") for l in lines)


def test_v2b_emits_nothing_to_the_sink():
    """§0 fact 5 / G-B9: the two extra V2b gathers add no sink message."""
    tensor, u8, depth, mask = block_scene(0.3, light=5)
    a, b = [], []
    with contextlib.redirect_stdout(io.StringIO()):
        render_it(tensor, u8, depth, mask, on_progress=a.append)
        orig = convolve._v2b_behind
        convolve._v2b_behind = lambda **kw: None
        try:
            render_it(tensor, u8, depth, mask, on_progress=b.append)
        finally:
            convolve._v2b_behind = orig
    sa = [l for l in a if l.startswith("  Slab ")]
    sb = [l for l in b if l.startswith("  Slab ")]
    assert sa == sb, "the V2b gathers must add no Slab lines"


# ---------------------------------------------------------------------------
# G-B4/G-B5: independent float64 scatter truth + support/copy
# ---------------------------------------------------------------------------

def test_full_disc_vs_independent_truth_dense_block():
    """Full-disc footprint vs the independent truth. FIX-1 (STOP-2 ruling):
    a DENSE PLANE fixture, gated at the ruled dense-plane ceiling max e
    <= 2e-7 — not the §317 disc-identity rtol 1e-6 (that rtol is reserved
    for the disc-identity proofs themselves). A miss is a STOP."""
    good = make_tensor_dict()
    _, u8, depth, mask = block_scene(0.6, light=21)
    err, eS, lin, img_lin, S = disc_error(good, u8, depth, mask, good)
    p999 = float(np.percentile(eS, 99.9))
    print(f"G-B4-scope measured max e on this fixture: {err:.3e} "
          f"(dense-plane ruled ceiling 2e-7, FIX-1; p99.9 {p999:.3e})")
    assert err <= GB4_DENSE_MAX_E, err


@pytest.mark.slow
def test_full_disc_vs_independent_truth_two_rows_plane():
    """Front plane at an off-node depth: the delta row (via omega_0 = the
    snap part) and the node rows all contribute through the SOURCE-side
    weights (§2.2). FIX-1 (STOP-2 ruling): dense plane, gated at the ruled
    max e <= 2e-7. A miss is a STOP."""
    good = make_tensor_dict()
    tensor, u8, depth, mask = block_scene(0.2, light=31, seed=19)
    err, eS, lin, img_lin, S = disc_error(good, u8, depth, mask, good)
    p999 = float(np.percentile(eS, 99.9))
    print(f"G-B4-scope measured max e (two-row plane): {err:.3e} "
          f"(dense-plane ruled ceiling 2e-7, FIX-1; p99.9 {p999:.3e})")
    st = {}
    with contextlib.redirect_stdout(io.StringIO()):
        render_it(good, u8, depth, mask, stats=st)
    assert err <= GB4_DENSE_MAX_E, err
    assert st["front_support_px"] == int(S.sum())
    # scatter (not an output-side gather): coverage lands on BACK pixels
    # inside S, several px from any front pixel.
    C_F, A_F, _, _, _ = truth_layers(good, u8, depth, mask)
    # the block spans rows/cols 33..63 (centre 48, size 31): row 68 is a BACK
    # pixel 5 px outside it, inside the 15-px kernel reach.
    assert not mask[68, 48]
    assert float(A_F[68, 48]) > 1e-4     # scatter lands on back pixels too


def test_outside_support_is_byte_identical_to_the_back_output():
    """G-B5: outside S, byte-identity to the SAME back pass in the same
    process; the pad relation pf >= pb is asserted; V2b cannot touch
    anything outside S / m / S_b."""
    assert PF >= PB
    tensor, u8, depth, mask = block_scene(0.6, light=5, base=BASE_V2C)
    S = support_of(mask)
    depth_back = np.where(mask, np.float32(FOCUS), depth).astype(np.float32)
    with contextlib.redirect_stdout(io.StringIO()):
        _, lin = render_it(tensor, u8, depth, mask)
        _, ref = render_it(tensor, u8, depth_back, None)
    assert (~S).any()
    assert lin[~S].tobytes() == ref[~S].tobytes()
    orig = convolve._v2b_behind
    convolve._v2b_behind = lambda **kw: None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            _, lin2 = render_it(tensor, u8, depth, mask)
        outside = ~S & ~mask
        assert lin2[outside].tobytes() == lin[outside].tobytes()
        # G-B5 bullet 2 governs the region OUTSIDE the V2b write-set:
        # (S U m) \ S_b must be byte-UNAFFECTED by V2b (B is copied there
        # per §2.4/D-B3), so the stubbed render must match the real one.
        s_b = binary_dilation(mask, structure=np.ones((3, 3), dtype=bool),
                              iterations=PB + 1) & ~mask
        region = (S | mask) & ~s_b
        assert region.any()
        assert lin2[region].tobytes() == lin[region].tobytes(), (
            "V2b must not touch pixels of (S U m) \\ S_b")
    finally:
        convolve._v2b_behind = orig


def test_edge_profile_matches_layered_and_differs_from_fold():
    """G-B6 spill liveness + G-B3 subject-side band (unit-scope analogue of
    the fg_p10 edge profile): a dark front block over a UNIFORM bright
    subject. The 6-px profile starting at the block edge, over subject
    pixels, (i) matches the layered truth within the G-B3 band (mean abs /
    truth mean <= 1e-6) and (ii) differs from the V0 fold (front pixels at
    focus — the sharp copy) at x = 0 by at least the P-B0 FIXED margin
    0.08 (probe-B0 item 6: below the measured minimum 0.08225096762;
    research C's stand-in pair was 0.211 vs 0.124)."""
    tensor = make_tensor_dict()
    # FULL dynamic range (255 -> linear 1.0 vs 0 -> 0.0): the fold-vs-spill
    # difference at x = 0 is A_F * contrast, and the measured A_F ~ 0.2 at
    # the edge needs the full 1.0 contrast to reach the 0.08 profile
    # margin (u8 158/8 caps it at ~0.07 — same physics, half the range).
    u8 = np.full((N, N, 3), 255, dtype=np.uint8)   # uniform bright subject
    y0, x0, light = 38, 38, 21                     # dark front block
    u8[y0:y0 + light, x0:x0 + light] = 0
    depth = np.full((N, N), FOCUS, dtype=np.float32)
    depth[y0:y0 + light, x0:x0 + light] = z_for_dp(0.6)
    mask = depth < np.float32(FOCUS - 1e-9)
    depth_back = np.where(mask, np.float32(FOCUS), depth).astype(np.float32)
    with contextlib.redirect_stdout(io.StringIO()):
        _, lin = render_it(tensor, u8, depth, mask)
        _, fold = render_it(tensor, u8, depth_back, None)
    C_F, A_F, img_lin, _, _ = truth_layers(tensor, u8, depth, mask)
    layered = ft.layered_truth(img_lin.astype(np.float64), C_F, A_F)
    S = support_of(mask)
    subj = S & ~mask                               # out-band over the subject
    prof = np.zeros((N, N), dtype=bool)
    prof[y0 - 5:y0 + light + 5, x0 + light:x0 + light + 6] = True
    region = subj & prof
    assert region.sum() >= 6 * 6, int(region.sum())
    d = float(np.abs(lin.astype(np.float64) - layered)[region].mean())
    band = d / max(float(layered[region].mean()), 1e-12)
    assert band <= 1e-6, band                      # G-B3 band error
    # the fold keeps the subject sharp at the edge (x = 0 column); the
    # composite blurs the block/subject transition there — the spill the
    # fold cannot produce. Metric: the STRAIGHT-EDGE interior rows at
    # x = 0 (corners excluded; rows far from the block agree sharp/sharp in
    # both renders and dilute a column mean). The P-B0 margin 0.08 is a
    # profile magnitude (research C: 0.211 vs 0.124), read here as the peak
    # edge difference — the fold-vs-spill signal at the edge is flat along
    # the straight run of the boundary, so the peak is its representative.
    rows = np.zeros((N, N), dtype=bool)
    rows[y0 + 3:y0 + light - 3, :] = True
    col0 = subj & (np.arange(N)[None, :] == (x0 + light)) & rows
    assert col0.sum() >= 8, int(col0.sum())
    diff0 = float(np.max(np.abs(lin - fold)[col0]))
    assert diff0 >= 0.08, diff0


# ---------------------------------------------------------------------------
# G-B1 flat field (2e-6 per probe-B0 item 8) and G-B2 energy
# ---------------------------------------------------------------------------

def _flat_scene(dp):
    tensor = make_tensor_dict()
    u8 = np.full((N, N, 3), 102, dtype=np.uint8)     # uniform pre-gamma
    depth = np.full((N, N), FOCUS, dtype=np.float32)
    depth[20:60, 30:70] = z_for_dp(dp)
    mask = depth < np.float32(FOCUS - 1e-9)
    return tensor, u8, depth, mask


@pytest.mark.parametrize("occlusion", ["off", "on"])
def test_flat_field_within_two_e_minus_six(occlusion):
    """G-B1 runs OFF and ON (a uniform scene keeps the ON occlusion blend
    at the same constant, so the same ceiling applies to both paths)."""
    tensor, u8, depth, mask = _flat_scene(0.2)
    with contextlib.redirect_stdout(io.StringIO()):
        _, lin = render_it(tensor, u8, depth, mask, occlusion=occlusion)
    c = float(fx.srgb_to_linear(np.float32(102) / np.float32(255)))
    err = float(np.max(np.abs(lin - c)) / c)
    assert err <= FLAT_CEIL, (occlusion, err)


def test_flat_field_distinguishes_the_unnormalised_mutant():
    """G-B8 "no normalisation (V2u)" — the flat field must catch it: the
    un-normalised numerator at front pixels is c*A_F with A_F < 1."""
    tensor, u8, depth, mask = _flat_scene(0.2)
    C_F, A_F, img_lin, _, _ = truth_layers(tensor, u8, depth, mask)
    b = np.where(mask, 0.0, 1.0)
    t = np.maximum(1.0 - A_F, 0.0)
    tb = t * b
    B = img_lin.astype(np.float64)
    num = C_F + tb[:, :, None] * B                    # mutant: no denominator
    S = support_of(mask)
    mut = np.where(S[:, :, None], num, B)
    c = float(fx.srgb_to_linear(np.float32(102) / np.float32(255)))
    err = float(np.max(np.abs(mut[mask] - c)) / c)
    assert err > 10 * FLAT_CEIL, err   # the flat-field gate must catch it


@pytest.mark.slow
def test_energy_within_half_percent_of_the_layered_truth():
    """G-B2 on the synthetic scenes (real scenes are the Tier-A gates' job):
    the ENERGY THE COMPOSITE CARRIES — its sum on S — must agree with the
    layered truth ``C_F + (1 - A_F) * back`` (front_truth, literal form) to
    0.5%. The composite is NOT energy-equal to the bare back base (the
    additive front layer spills the block's light onto the dark ring — that
    is its point; the production gate is the [0.85, 100] total range, which
    is asserted here too)."""
    for dp, light in ((0.6, 21), (0.2, 31)):
        tensor, u8, depth, mask = block_scene(dp, light=light)
        with contextlib.redirect_stdout(io.StringIO()):
            _, lin = render_it(tensor, u8, depth, mask)
        S = support_of(mask)
        # B4: the V2c composite truth (front-kernel inpaint inside m, OB-10
        # ramp) replaces the literal layered form, which keeps the sharp
        # light inside m and so double-counts it.
        layered, _, _, img_lin, _, _ = truth_v2c(tensor, u8, depth, mask, S)
        tot_l = float(layered[S].sum())
        tot_p = float(lin[S].sum())
        assert abs(tot_p - tot_l) <= 5e-3 * max(abs(tot_l), 1.0), (
            dp, light, tot_p, tot_l)
        ratio = float(lin.sum()) / float(img_lin.sum())
        assert 0.85 <= ratio <= 100.0, (dp, light, ratio)


# ---------------------------------------------------------------------------
# G-B7 thin objects + stats + gates (§2.6)
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_thin_objects_finite_with_stats():
    """G-B7 at B3: 1 px / 3x3 / 9x9 render finite; coverage_min and den_min
    are REPORTED — no floor, no clamp is ever added (the epsilon regime)."""
    for light, dp in ((1, 0.6), (3, 0.3), (9, 1.0), (1, 1.0)):
        tensor, u8, depth, mask = block_scene(dp, light=light,
                                              base=BASE_V2C)
        st = {}
        with contextlib.redirect_stdout(io.StringIO()):
            _, lin = render_it(tensor, u8, depth, mask, stats=st)
        assert np.isfinite(lin).all()
        for key in ("front_px", "front_support_px", "front_coverage_min",
                    "front_coverage_max", "front_den_min", "front_out_min",
                    "front_energy_ratio"):
            assert key in st, (key, light, dp)
        assert st["front_out_min"] >= 0.0     # G-B14 on this fixture
        # G-B7: the bright amplification at the light centre is REPORTED
        # (OB-6) — never clamped, never gated at B3. With the bright pass
        # live (thresh 0.5, light 158-200 above it) the stamp path runs too.
        img_lin = fx.srgb_to_linear(u8.astype(np.float32) / 255.0)
        c_in = float(img_lin[48, 48].max())
        amp = float(lin[48, 48].max()) / max(c_in, 1e-12)
        # the bright-pass variant uses value 200 (linear 0.578 > thresh 0.5)
        # so the stamp path actually runs
        t_b, u8_b, d_b, m_b = block_scene(dp, light=light, bright=True,
                                            base=BASE_V2C)
        img_b = fx.srgb_to_linear(u8_b.astype(np.float32) / 255.0)
        c_in_b = float(img_b[48, 48].max())
        st_b = {}
        with contextlib.redirect_stdout(io.StringIO()):
            _, lin_b = render_it(t_b, u8_b, d_b, m_b, stats=st_b,
                                 bright_thresh=0.5, bright_stamp_gain=2.0)
        amp_b = float(lin_b[48, 48].max()) / max(c_in_b, 1e-12)
        print(f"G-B7 bright amplification dp={dp} light={light}: "
              f"diffuse {amp:.4f}, bright-pass-on {amp_b:.4f} "
              f"(reported, no clamp, OB-6)")
        assert np.isfinite(lin_b).all()


def test_stats_and_line_are_consistent():
    tensor, u8, depth, mask = block_scene(0.3, light=5)
    st = {}
    lines = []
    with contextlib.redirect_stdout(io.StringIO()):
        render_it(tensor, u8, depth, mask, stats=st, on_progress=lines.append)
    fc = [l for l in lines if l.startswith("  front-composite:")][0]
    assert f"coverage_min={st['front_coverage_min']:.4f}" in fc
    assert f"front_energy_ratio={st['front_energy_ratio']:.4f}" in fc
    n = int(mask.sum())
    assert f"front_px={100.0 * n / (N * N):.3f}%" in fc
    fp = [l for l in lines if l.startswith("  front-pass:")][0]
    assert f"{st['front_px']}%" not in fp      # the pass line keeps its text


@pytest.mark.parametrize("kind", ["nan", "inf", "negative", "energy"])
@pytest.mark.slow
def test_post_composite_gates_raise(monkeypatch, kind):
    """§2.6 gates: NaN / Inf / non-negativity (out < 0 while B' >= 0) /
    the composite energy range."""
    tensor, u8, depth, mask = block_scene(0.3, light=5)
    real = front_mod.front_composite

    def fake(**kw):
        res = real(**kw)
        if kind == "nan":
            res["out"][0, 0, 0] = np.float32(np.nan)
        elif kind == "inf":
            res["out"][0, 0, 0] = np.float32(np.inf)
        elif kind == "negative":
            # a FRONT pixel: B' there is back_out (front pixels are not in
            # S_b) and the dark base keeps it >= 0 -> the gate must fire
            yy, xx = np.nonzero(kw["front_mask"])
            res["out"][yy[0], xx[0]] = -np.float32(1.0)
        elif kind == "energy":
            res["out"] = (res["out"] * np.float32(1e5)).astype(np.float32)
        return res

    monkeypatch.setattr(front_mod, "front_composite", fake)
    msg = {"nan": "Gate FAIL: NaN in front composite",
           "inf": "Gate FAIL: Inf in front composite",
           "negative": "Gate FAIL: negative front composite",
           "energy": "outside [0.85, 100.0]"}[kind]
    with pytest.raises(RuntimeError) as ei:
        with contextlib.redirect_stdout(io.StringIO()):
            render_it(tensor, u8, depth, mask)
    assert msg in str(ei.value)


def test_all_zero_front_image_energy_gate_fires():
    """Edge case for the §2.6 ratio (no zero-input exemption): an all-zero
    image with front pixels gives sum(out)/sum(img_lin) = 0/0 = nan, which
    is outside [0.85, 100.0] -> the gate RAISES; it never reports 0.0."""
    tensor = make_tensor_dict()
    u8 = np.zeros((N, N, 3), dtype=np.uint8)
    depth = np.full((N, N), FOCUS, dtype=np.float32)
    depth[40:60, 40:60] = z_for_dp(0.6)
    mask = depth < np.float32(FOCUS - 1e-9)
    with pytest.raises(RuntimeError) as ei:
        with contextlib.redirect_stdout(io.StringIO()):
            render_it(tensor, u8, depth, mask)
    assert "outside [0.85, 100.0]" in str(ei.value)


def test_weight_sums_byte_equal_per_slab(monkeypatch):
    """§2.3: the colour and the coverage scatter calls of every front slab
    return byte-equal weight sums (captured around the real scatter; front
    geometry only — the 31-px kernel box distinguishes them from back)."""
    tensor, u8, depth, mask = block_scene(0.2, light=31, seed=19)
    seen = {}
    real = convolve._scatter_one_slab_fixed_d_basis

    def spy(*args, **kw):
        out = real(*args, **kw)
        if int(kw.get("kH", 0)) == BOX_F:
            # copy AFTER the call: weight_sum is accumulated in place by
            # _apply_kernel (the array arrives as zeros)
            seen.setdefault(int(kw["d_idx"]), []).append(
                kw["weight_sum"].copy())
        return out

    monkeypatch.setattr(convolve, "_scatter_one_slab_fixed_d_basis", spy)
    with contextlib.redirect_stdout(io.StringIO()):
        render_it(tensor, u8, depth, mask)
    assert seen, "no front scatter seen"
    for j, pairs in seen.items():
        # B4 V2c: per active row the colour + coverage calls (§2.3) AND the
        # two inpaint calls (inpaint colour + inpaint coverage); all four
        # weight sums are byte-equal (same radial basis / wedge masks).
        assert len(pairs) == 4, (
            f"row {j}: colour+coverage+inpaint colour+inpaint coverage "
            "calls expected")
        for q in pairs[1:]:
            assert pairs[0].tobytes() == q.tobytes()


def test_apply_kernel_spy_sees_12_bins_x_8_wedges(monkeypatch):
    """§0 fact 4 / B3 proof: active front rows reach the kernels through
    _scatter_one_slab_fixed_d_basis -> _apply_kernel with 12 radial bins and
    8 wedge rotations each, in front file order."""
    tensor, u8, depth, mask = block_scene(0.35, light=31, seed=23)
    recs = []
    real_kernel = convolve._apply_kernel
    real_rot = convolve.ndimage_rotate
    state = {"n": 0}

    def rot_spy(k, deg, **kw):
        state["n"] += 1
        return real_rot(k, deg, **kw)

    def kernel_spy(kernel_base, w, *a, **kw):
        n0 = state["n"]
        out = real_kernel(kernel_base, w, *a, **kw)
        recs.append((state["n"] - n0, np.array(kernel_base, copy=True),
                     np.array(w, copy=True)))
        return out

    monkeypatch.setattr(convolve, "_apply_kernel", kernel_spy)
    monkeypatch.setattr(convolve, "ndimage_rotate", rot_spy)
    with contextlib.redirect_stdout(io.StringIO()):
        render_it(tensor, u8, depth, mask)
    kf = tensor["front"]["kernels"]
    # which NODE rows (j >= 1) the engine activates, derived from the same
    # ruled formulas independently (the delta row rotates nothing): a row is
    # active iff its omega reaches the empty-skip threshold.
    w_f, a_f = front_partition_and_alpha(depth, mask, tensor)
    omg = ft.source_omegas(mask, a_f.astype(np.float64),
                           w_f.astype(np.float64))
    node_rows = [j for j in range(1, w_f.shape[0])
                 if float(omg[j].max()) >= convolve._EMPTY_SKIP_THRESH]
    assert len(node_rows) >= 2, node_rows   # the fixture must exercise >1
    node = [r for r in recs if r[0] == 8 and r[2].shape == (N, N)]
    # drop the back-pass delta-slab records (0 rotations) automatically
    per_bin = [r for r in node if r[1].shape == (BOX_F, BOX_F)]
    # FOUR scatter calls per active row x 12 bins (B4 V2c): colour +
    # coverage (§2.3) then the inpaint colour + inpaint coverage (OB-1 ii,
    # the same FRONT kernel column, never a back kernel)
    assert len(per_bin) == 4 * R * len(node_rows), (
        len(per_bin), node_rows)
    for i, (_, kb, _) in enumerate(per_bin):
        # call order: row COLOUR (bins 0..11), row COVERAGE (bins 0..11),
        # row INPAINT COLOUR, row INPAINT COVERAGE, next row ... — bin
        # index i % R, row block i // (4R); row j uses front kernel column
        # j - 1 (row 0 is the delta).
        ri = i % R
        jj = node_rows[i // (4 * R)] - 1
        assert np.array_equal(kb, kf[ri, jj]), (i, ri, jj, node_rows)


# ---------------------------------------------------------------------------
# V2b (G-B8 "V2b disabled" fast half; the real factor-20 gate is slow below)
# ---------------------------------------------------------------------------

def _v2b_scene():
    """Front block over a DEFOCUSED back patch: the V2b masked behind must
    differ from B on S_b (front colour removed from the back blur)."""
    tensor = make_tensor_dict()
    u8 = scene(seed=13)
    depth = np.full((N, N), FOCUS, dtype=np.float32)
    depth[40:60, 40:64] = np.float32(OD[3])            # defocused back patch
    put_light(u8, (50, 52), 5, 158)
    depth[48:53, 50:55] = z_for_dp(0.3)
    mask = depth < np.float32(FOCUS - 1e-9)
    return tensor, u8, depth, mask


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


# ---------------------------------------------------------------------------
# slow: real v2 tensors / harness scenes
# ---------------------------------------------------------------------------

_ROOT = convolve.Path(__file__).resolve().parents[2]
_V2_DIR = _ROOT / "runs" / "s35_front" / "tensors" / "v2"
_MANIFEST = _ROOT / "doc/plan/phase2/section35_front-focus-053" \
    / "tensors-v2-manifest.json"


def _v2(lens):
    import json
    if not (_V2_DIR.exists() and _MANIFEST.exists()):
        pytest.skip(f"real v2 tensors for lens {lens} not present")
    entry = json.loads(_MANIFEST.read_text())["lenses"][lens]
    p = _V2_DIR / entry["file"]
    if not p.exists():
        pytest.skip(f"real v2 tensor {p.name} not present")
    return convolve.load_tensor(p)


@pytest.mark.slow
@pytest.mark.parametrize("lens", ["35", "50"])
def test_real_two_planes_coverage_and_nonnegativity(lens):
    """G-B13/G-B14 on the real tensors: two overlapping front planes — the
    product is finite and non-negative under the OB-11 form;
    front_coverage_max > 1 marks the overlapping depths (Skeptic 6).

    FIX-2 (composite audit r3, B4 test contract RULINGS 2026-11-20): the
    binding G-B13 additive-truth comparison uses the SHIPPED V2c truth
    truth_v2c_rt(t, u8, depth, mask, S)[0] instead of the stale V2
    ft.composite: the audit measured 8.835e-05 (lens 35) / 8.987e-05
    (lens 50) against the V2 truth (RTOL_E 1e-6 binds — the OB-15 effect,
    not a product error), and max e 7.712e-10 / 8.146e-10 against the V2c
    truth. RTOL_E 1e-6 is UNCHANGED; the G-B13 OVER tripwire below is
    re-checked after this change (err_over is model-side, and the e-vs-
    err_over ordering still holds at the V2c-truth e)."""
    t = _v2(lens)
    od = np.asarray(t["object_distances_m"], dtype=np.float64)
    focus = float(od[0])
    n = 256
    u8 = scene(n=n, seed=23)
    depth = np.full((n, n), focus, dtype=np.float32)
    depth[:, :n // 2] = np.float32(1.0 / (1.0 / focus + 0.2))
    depth[60:90, 40:70] = np.float32(1.0 / (1.0 / focus + 1.6))
    mask = depth < np.float32(focus - 1e-9)
    st = {}
    with contextlib.redirect_stdout(io.StringIO()):
        _, lin = render_it(t, u8, depth, mask, stats=st)
    assert np.isfinite(lin).all()
    assert st["front_out_min"] >= 0.0
    assert st["front_coverage_max"] > 1.0
    # G-B13 (binding): product vs the independent ADDITIVE truth on the
    # real tensor (task disk-proof metric rtol 1e-6 on S).
    ps = n / int(t["corpus_ref_long_edge"])
    kf_ = max(3, int(round(int(t["front"]["box"]) * ps) | 1)) \
        if ps < 0.95 else int(t["front"]["box"])
    kb_ = max(3, int(round(int(t["kernels"].shape[-1]) * ps) | 1)) \
        if ps < 0.95 else int(t["kernels"].shape[-1])
    C_F, A_F, img_lin, w_f, a_f = truth_layers_rt(t, u8, depth, mask)
    S = support_of(mask, kf_ // 2, kb_ // 2)
    # FIX-2 (audit r3): the shipped V2c truth (independent OB-1 ii inpaint
    # + OB-10 ramp via truth_v2c_rt), not the stale V2 composite.
    truth = truth_v2c_rt(t, u8, depth, mask, S)[0]
    e = float(ft.e_metric(lin, truth)[S].max())
    assert e <= RTOL_E, (lens, e)
    # G-B13 OVER tripwire on the real planes (1.5 x the RECORDED
    # item-9 value, anchored below).
    strip = np.zeros((n, n), dtype=bool)
    strip[60:90, 40:70] = True
    a6, w6 = a_f.astype(np.float64), w_f.astype(np.float64)
    radial, wedge, _ = fx.radial_and_wedge(n, n)
    rc = fx.r_centers(t["radial_edges"])
    groups = []
    for m_i in (mask & strip, mask & ~strip):      # nearest (1.6 D) first
        om_i = ft.source_omegas(m_i, a6, w6)
        C_i, A_i = ft.scatter_layers(
            img_lin, om_i, kf_with_delta(t),
            box=int(t["front"]["box"]), pix_scale=ps,
            radial_frac_map=radial, r_centers=rc, wedge_idx=wedge)
        groups.append((C_i, A_i))
    acc_over = ft.over_truth(img_lin.astype(np.float64), groups)
    err_over = float(np.max(np.abs(lin.astype(np.float64) - acc_over)[S]))
    _OVER_ANCHOR = 0.23879981207832301   # probe-B0 item 9, two_plane r0 l35
    assert err_over <= 1.5 * _OVER_ANCHOR, (lens, err_over)
    assert e <= err_over


@pytest.mark.slow
@pytest.mark.parametrize("lens", ["35", "50"])
def test_real_g12_local_energy_ceilings(lens):
    """G-B12 (B3 scope): isolated 9x9 AND 3x3 diffuse front lights at EVERY
    front node (both positions at the first/last node), plus the BRIGHT
    (stamp) variant of the 9x9 light at three nodes (bright pass live in
    product AND truth) — local energy in the pf+1 window against the
    independent truth at or below the probe-B0 ceiling 2e-5. A 1 px light
    at the SAME node is the epsilon regime: REPORTED (finite, stats) and
    never value-gated at B3 (§4: the thin/epsilon gates are B4's). The B2
    item-2 CHART lights are B1 script fixtures without unit access —
    recorded as a DEVIATION (diffuse-only coverage was the prior gap)."""
    t = _v2(lens)
    od = np.asarray(t["object_distances_m"], dtype=np.float64)
    focus = float(od[0])
    fdp = np.asarray(t["front"]["signed_diopters"], dtype=np.float64)
    n = 256
    yy, xx = np.mgrid[:n, :n]
    ps = n / int(t["corpus_ref_long_edge"])
    Kf = max(3, int(round(int(t["front"]["box"]) * ps) | 1)) if ps < 0.95 \
        else int(t["front"]["box"])
    Kb = max(3, int(round(int(t["kernels"].shape[-1]) * ps) | 1)) \
        if ps < 0.95 else int(t["kernels"].shape[-1])
    last = len(fdp) - 1
    mid = len(fdp) // 2
    for i in range(len(fdp)):
        dp = float(fdp[i])
        positions = ((64, 64), (128, 192)) if i in (0, last) else ((64, 64),)
        for yx in positions:
            for bright_on in ((False, True) if i in (0, mid, last)
                              else (False,)):
                u8 = scene(n=n, seed=61)
                yx3 = (yx[0] + 40, yx[1] + 40)
                yx1 = (yx[0] - 40, yx[1] - 40)
                put_light(u8, yx, 9, 200)
                put_light(u8, yx3, 3, 200)
                put_light(u8, yx1, 1, 200)          # report-only (G-B7)
                zt = np.float32(1.0 / (1.0 / focus + dp))
                depth = np.full((n, n), focus, dtype=np.float32)
                h9 = 9 // 2
                depth[yx[0] - h9:yx[0] - h9 + 9,
                      yx[1] - h9:yx[1] - h9 + 9] = zt
                h3 = 3 // 2
                depth[yx3[0] - h3:yx3[0] - h3 + 3,
                      yx3[1] - h3:yx3[1] - h3 + 3] = zt
                depth[yx1] = zt
                mask = depth < np.float32(focus - 1e-9)
                bt = 0.5 if bright_on else 1e9
                sg = 2.0 if bright_on else None
                st = {}
                with contextlib.redirect_stdout(io.StringIO()):
                    _, lin = render_it(t, u8, depth, mask, stats=st,
                                       bright_thresh=bt,
                                       bright_stamp_gain=sg)
                assert np.isfinite(lin).all()
                for key in ("front_coverage_min", "front_den_min"):
                    assert np.isfinite(st[key]), (key, dp, yx)   # reported
                truth = truth_v2c_rt(
                    t, u8, depth, mask, support_of(mask, Kf // 2, Kb // 2),
                    bright_thresh=bt, bright_stamp_gain=sg)[0]
                win9 = None
                for center in (yx, yx3):           # the dense lights gated
                    win = (np.maximum(np.abs(yy - center[0]),
                                      np.abs(xx - center[1]))
                           <= Kf // 2 + 1)
                    if center == yx:
                        win9 = win
                    e_loc = abs(float(lin[win].sum())
                                - float(truth[win].sum())) \
                        / max(float(truth[win].sum()), 1.0)
                    assert e_loc <= 2e-5, (lens, dp, yx, bright_on,
                                           center, e_loc)
                if (i in (0, mid, last) and yx == (64, 64)
                        and not bright_on and win9 is not None):
                    # G-B12 (Skeptic 3): the ratio to the SAME lights
                    # BEHIND focus at the same |dD| is REPORTED, never
                    # gated (front and back PSFs differ by physics).
                    zb = (float(od[-1]) if dp >= 1.0 / focus - 1.0 / od[-1]
                          else 1.0 / (1.0 / focus - dp))
                    depth_b = np.full((n, n), focus, dtype=np.float32)
                    depth_b[yx[0] - h9:yx[0] - h9 + 9,
                            yx[1] - h9:yx[1] - h9 + 9] = np.float32(zb)
                    depth_b[yx3[0] - h3:yx3[0] - h3 + 3,
                            yx3[1] - h3:yx3[1] - h3 + 3] = np.float32(zb)
                    depth_b[yx1] = np.float32(zb)
                    no_front = np.zeros((n, n), dtype=bool)
                    with contextlib.redirect_stdout(io.StringIO()):
                        _, lin_b = render_it(t, u8, depth_b, no_front)
                    e_f = float(lin[win9].sum())
                    e_k = float(lin_b[win9].sum())
                    print(f"G-B12 reported behind-focus ratio (lens {lens}, "
                          f"dp {dp:.4f}, |dD|-matched back at {zb:.4f} m): "
                          f"{e_f / max(e_k, 1e-12):.4f} (not gated)")


def truth_layers_rt(t, image_u8, depth, mask, *, bright_thresh=1e9,
                    bright_pass_region_size=31, bright_pass_floor=0.10,
                    bright_pass_norm_pct=99.0, bright_stamp_gain=None):
    """truth_layers() on a REAL tensor dict (zoom path included); the
    bright-pass parameters mirror the product's render kwargs (defaults =
    the bright pass off, exactly render_it's)."""
    img_lin = fx.srgb_to_linear(image_u8.astype(np.float32) / 255.0)
    n = img_lin.shape[0]
    ps = max(n, n) / int(t["corpus_ref_long_edge"])
    od = np.asarray(t["object_distances_m"], dtype=np.float64)
    focus = float(od[0])
    fdp = np.asarray(t["front"]["signed_diopters"], dtype=np.float64)
    F = len(fdp)
    od_f_wf = np.concatenate(([focus], np.asarray(
        t["front"]["object_distances_m"], dtype=np.float64)))
    grid32 = -np.asarray(od_f_wf, dtype=np.float32)
    w_f = np.zeros((F + 1, n, n), dtype=np.float32)
    alpha_f = np.zeros((n, n), dtype=np.float32)
    od_b, rat_b = od, np.asarray(t["defocus_ratios"], dtype=np.float64)
    x_b = np.abs(1.0 / od_b - 1.0 / focus)
    for y, x in zip(*np.nonzero(mask)):
        zt = min(float(depth[y, x]), focus)
        for row, wgt in fx.pou_weights(-zt, grid32):
            w_f[row, y, x] = np.float32(wgt)
        dp = max(1.0 / zt - 1.0 / focus, 0.0)
        dmap = float(np.interp(dp, x_b, rat_b))
        if dp > x_b[-1]:
            slope = (rat_b[-1] - rat_b[-2]) / (x_b[-1] - x_b[-2])
            dmap = rat_b[-1] + (dp - x_b[-1]) * slope
        alpha_f[y, x] = np.float32(
            np.cos(0.5 * np.pi * min(dmap / 0.10, 1.0)) ** 2)
    om = ft.source_omegas(mask, alpha_f.astype(np.float64),
                          w_f.astype(np.float64))
    radial, wedge, _ = fx.radial_and_wedge(n, n)
    rc = fx.r_centers(t["radial_edges"])
    C_F, A_F = ft.scatter_layers(
        img_lin, om, kf_with_delta(t),
        box=int(t["front"]["box"]), pix_scale=ps,
        radial_frac_map=radial, r_centers=rc, wedge_idx=wedge,
        bright_thresh=bright_thresh,
        bright_pass_region_size=bright_pass_region_size,
        bright_pass_floor=bright_pass_floor,
        bright_pass_norm_pct=bright_pass_norm_pct,
        bright_stamp_gain=bright_stamp_gain)
    return C_F, A_F, img_lin, w_f, alpha_f


def truth_v2c_rt(t, image_u8, depth, mask, S, *, bright_thresh=1e9,
                 bright_pass_region_size=31, bright_pass_floor=0.10,
                 bright_pass_norm_pct=99.0, bright_stamp_gain=None,
                 back_out=None):
    """B4 V2c truth on a REAL tensor dict: truth_layers_rt() plus the
    independent OB-1 (ii) inpaint and the V2c composite. ``back_out`` is
    the behind image B' (default img_lin: the delta back chain at focus).
    Returns (truth, C_F, A_F, img_lin, B_i, cov_i)."""
    C_F, A_F, img_lin, w_f, alpha_f = truth_layers_rt(
        t, image_u8, depth, mask, bright_thresh=bright_thresh,
        bright_pass_region_size=bright_pass_region_size,
        bright_pass_floor=bright_pass_floor,
        bright_pass_norm_pct=bright_pass_norm_pct,
        bright_stamp_gain=bright_stamp_gain)
    n = img_lin.shape[0]
    ps = n / int(t["corpus_ref_long_edge"])
    om = ft.source_omegas(mask, alpha_f.astype(np.float64),
                          w_f.astype(np.float64))
    radial, wedge, _ = fx.radial_and_wedge(n, n)
    rc = fx.r_centers(t["radial_edges"])
    B_i, cov_i = ft.inpaint(
        img_lin, mask, om, w_f.astype(np.float64), kf_with_delta(t),
        a_f=alpha_f.astype(np.float64),
        box=int(t["front"]["box"]), pix_scale=ps, radial_frac_map=radial,
        r_centers=rc, wedge_idx=wedge, bright_thresh=bright_thresh,
        bright_pass_region_size=bright_pass_region_size,
        bright_pass_floor=bright_pass_floor,
        bright_pass_norm_pct=bright_pass_norm_pct,
        bright_stamp_gain=bright_stamp_gain)
    back = img_lin if back_out is None else back_out
    truth = ft.composite(np.asarray(back, dtype=np.float64), C_F, A_F, mask,
                         S, v2c=True, B_i=B_i, cov_i=cov_i)
    return truth, C_F, A_F, img_lin, B_i, cov_i


@pytest.mark.slow
@pytest.mark.parametrize("lens", ["35", "50"])
def test_real_v2b_disabled_band_factor(lens):
    """B3 mutation 'V2b disabled' on the REAL v2 tensors (§337): the
    background-band RELATIVE MAE against the layered truth (the
    band_out_bg_mae_rel family used by probe-B0:645-655, where the factor
    20 was fixed from the fg_p03/fg_p10 rows x24.7..x35.2) must rise by at
    least 20x when the V2b gathers are stubbed off (B_m -> None, the ON
    form). DEVIATIONS (both recorded in the B3 decision log): the scene is
    a REAL-TENSOR ANALOGUE of fg_p10 (bright front block over a defocused
    BACKGROUND patch — the script-built fg fixture has no unit access, and
    the band region here is background by construction); the truth takes
    the ENABLED render's own back_out and B_m as INPUTS, the layered math
    staying independent."""
    t = _v2(lens)
    od = np.asarray(t["object_distances_m"], dtype=np.float64)
    focus = float(od[0])
    n = 256
    u8 = scene(n=n, seed=43)
    put_light(u8, (48, 40), 5, 220)              # back structure in the band
    u8[40:61, 48:73] = 220                       # BRIGHT front block: V2b
    #   must strip its (physically wrong) blurred contribution from the
    #   defocused ring gathers — the band correction is its real signal.
    depth = np.full((n, n), float(od[3]), dtype=np.float32)  # defocused back
    depth[40:61, 48:73] = np.float32(1.0 / (1.0 / focus + 0.3))
    mask = depth < np.float32(focus - 1e-9)
    ps = n / int(t["corpus_ref_long_edge"])
    Kf = max(3, int(round(int(t["front"]["box"]) * ps) | 1)) if ps < 0.95 \
        else int(t["front"]["box"])
    Kb = max(3, int(round(int(t["kernels"].shape[-1]) * ps) | 1)) \
        if ps < 0.95 else int(t["kernels"].shape[-1])
    captured = {}
    real_fc = front_mod.front_composite

    def spy(**kw):
        captured["back_out"] = np.array(kw["back_out"], copy=True)
        captured["B_m"] = (None if kw["B_m"] is None
                           else np.array(kw["B_m"], copy=True))
        captured["S_b"] = kw["S_b"]
        return real_fc(**kw)

    front_mod.front_composite = spy
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            _, lin_on = render_it(t, u8, depth, mask)
    finally:
        front_mod.front_composite = real_fc
    assert captured["B_m"] is not None, "V2b must run OFF-gated here"
    C_F, A_F, img_lin, _, _ = truth_layers_rt(t, u8, depth, mask)
    S = support_of(mask, Kf // 2, Kb // 2)
    truth = ft.composite(captured["back_out"].astype(np.float64), C_F, A_F,
                         mask, S, B_m=captured["B_m"].astype(np.float64),
                         S_b=captured["S_b"])
    band = np.asarray(captured["S_b"])
    # Gated quantity = the RELATIVE band MAE, the band_out_bg_mae_rel
    # family probe-B0 used to fix the factor (its band there is the
    # out-band over BACKGROUND; in this scene the band is entirely
    # background - there is no subject).
    denom = max(float(truth[band].mean()), 1e-12)

    def _mae_rel(arr):
        return float(np.abs(arr.astype(np.float64) - truth)[band].mean()
                     / denom)

    mae_on = _mae_rel(lin_on)
    orig_v2b = convolve._v2b_behind
    convolve._v2b_behind = lambda **kw: None     # mutant: V2b disabled
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            _, lin_off = render_it(t, u8, depth, mask)
    finally:
        convolve._v2b_behind = orig_v2b
    mae_off = _mae_rel(lin_off)
    print(f"G-B8 V2b-disabled band mae_rel: on {mae_on:.3e}, "
          f"off {mae_off:.3e} (lens {lens}; probe-B0 fg rows: "
          f"~6e-05 -> ~2e-03..4e-03, factor 20 fixed)")
    assert mae_off >= 20.0 * mae_on, (mae_on, mae_off)  # factor-20 gate
    assert mae_off > 1e-3, mae_off               # the band must actually move


@pytest.mark.slow
@pytest.mark.parametrize("lens", ["35", "50"])
@pytest.mark.parametrize("dp", [0.3, 1.0])
def test_real_gb2_energy_fg_analogue(lens, dp):
    """G-B2 (|E - E_fold| / E_fold <= 5e-3) on the REAL v2 tensors with
    fg_p03 / fg_p10 ANALOGUE scenes (script-built fg fixtures have no unit
    access — recorded DEVIATION). E/E_fold reduces to sum(lin_on)/sum(lin_off)
    because both renders share the same img_lin denominator; the fold is
    the SAME v2 tensor with the switch OFF."""
    t = _v2(lens)
    od = np.asarray(t["object_distances_m"], dtype=np.float64)
    focus = float(od[0])
    n = 256
    u8 = scene(n=n, seed=71)
    depth = np.full((n, n), focus, dtype=np.float32)
    depth[60:76, 100:116] = np.float32(1.0 / (1.0 / focus + dp))  # 16 px
    mask = depth < np.float32(focus - 1e-9)
    with contextlib.redirect_stdout(io.StringIO()):
        _, lin_on = render_it(t, u8, depth, mask)
        _, lin_off = render_it(t, u8, depth, mask, front_focus=False)
    e = float(lin_on.sum()) / float(lin_off.sum())
    assert abs(e - 1.0) <= 5e-3, (lens, dp, e)


@pytest.mark.slow
@pytest.mark.parametrize("lens", ["35", "50"])
def test_real_gb2_energy_kitchen(tmp_path, monkeypatch, lens):
    """G-B2 on the named REAL scene kitchen @ 0.40 0.39 (HEIC via the api,
    same helpers as the invariance tests; absent -> skip with a reason)."""
    from tests.unit.test_s35_back_invariance import KITCHEN, _render, _tensor
    if not KITCHEN.is_file():
        pytest.skip(f"real scene absent: {KITCHEN}")
    v2 = _tensor(lens, "v2")
    on, _s1, _w = _render(tmp_path, monkeypatch, KITCHEN, v2,
                          focus_xy=(0.40, 0.39), front_focus=True,
                          occlusion="off")
    off, _s2, _w = _render(tmp_path, monkeypatch, KITCHEN, v2,
                           focus_xy=(0.40, 0.39), front_focus=False,
                           occlusion="off")
    e = float(on.output_linear.sum()) / float(off.output_linear.sum())
    assert abs(e - 1.0) <= 5e-3, (lens, e)


@pytest.mark.slow
@pytest.mark.parametrize("lens", ["35", "50"])
def test_real_bright_split_p10_analogue(lens):
    """spec:329 (Skeptic 8) on the REAL v2 tensors with an fg_p10-analogue
    scene (front plane + bright front lights): the front-pass and back-pass
    region-aware bright splits must agree BYTE-FOR-BYTE in the
    pad-invariant core (Skeptic measured no difference on fg_p10); the
    whole-frame difference is PRINTED, not gated (kitchen / chart rule —
    chart assets have no unit access, recorded DEVIATION)."""
    t = _v2(lens)
    od = np.asarray(t["object_distances_m"], dtype=np.float64)
    focus = float(od[0])
    n = 256
    u8 = scene(n=n, seed=89)
    put_light(u8, (100, 100), 5, 230)
    put_light(u8, (140, 140), 3, 240)
    depth = np.full((n, n), focus, dtype=np.float32)
    depth[80:180, 80:180] = np.float32(1.0 / (1.0 / focus + 1.0))
    mask = depth < np.float32(focus - 1e-9)
    ps = n / int(t["corpus_ref_long_edge"])
    Kf = max(3, int(round(int(t["front"]["box"]) * ps) | 1)) if ps < 0.95 \
        else int(t["front"]["box"])
    Kb = max(3, int(round(int(t["kernels"].shape[-1]) * ps) | 1)) \
        if ps < 0.95 else int(t["kernels"].shape[-1])
    pf, pb = Kf // 2, Kb // 2
    calls = []
    real_bw = convolve._compute_region_aware_bright_weight

    def spy(lum, *a, **kw):
        w = real_bw(lum, *a, **kw)
        calls.append((np.array(lum, copy=True), np.array(w, copy=True), a))
        return w

    convolve._compute_region_aware_bright_weight = spy
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            render_it(t, u8, depth, mask, bright_thresh=0.5,
                      bright_stamp_gain=2.0)
    finally:
        convolve._compute_region_aware_bright_weight = real_bw
    by_pad = {}
    for lum, w, a in calls:
        for pad in (pf, pb):
            if lum.shape[:2] == (n + 2 * pad, n + 2 * pad):
                by_pad.setdefault(pad, (lum, w, a))
    assert pf in by_pad and pb in by_pad, "front and back split both run"
    lum_f, w_f_bw, a_f_bw = by_pad[pf]
    lum_b, w_b_bw, a_b_bw = by_pad[pb]
    assert a_f_bw == a_b_bw, "the bright split must use the render's params"
    np.testing.assert_array_equal(lum_f[pf:-pf, pf:-pf],
                                  lum_b[pb:-pb, pb:-pb])
    rs = int(a_b_bw[1])
    # core: pixels >= rs inside the UNPADDED frame (windows never see the
    # pad in either pass)
    assert n - 2 * rs > 0, (n, rs)
    wf = w_f_bw[pf + rs:pf + n - rs, pf + rs:pf + n - rs]
    wb = w_b_bw[pb + rs:pb + n - rs, pb + rs:pb + n - rs]
    assert wf.tobytes() == wb.tobytes(), (
        "real-tensor front and back bright splits must agree byte-for-byte "
        "in the pad-invariant core (Skeptic 8 / fg_p10)")
    full_f = w_f_bw[pf:pf + n, pf:pf + n]
    full_b = w_b_bw[pb:pb + n, pb:pb + n]
    print(f"bright split front-vs-back, real tensor {lens}, whole frame: "
          f"max abs diff {float(np.max(np.abs(full_f - full_b))):.3e} "
          f"(printed, not gated — kitchen/chart rule)")


# ---------------------------------------------------------------------------
# FIX-2 (RULINGS 2026-11-20, STOP-1): G-B2 on the NAMED scenes against the
# INDEPENDENT float64 front truth at the UNCHANGED 5e-3 ceiling.
#
# The user ruling: G-B2 measures against the independent front truth; the
# delta against the switch-OFF fold is PRINTED per scene, NEVER gated
# (E_ref = truth; this rules over the auditor FIX-2 text, which described
# the gate against the fold). The existing analogue tests above
# (test_real_gb2_energy_fg_analogue, test_real_gb2_energy_kitchen) are KEPT
# as extras. Truth construction obeys the recorded B3 D7 conformance: the
# front math (source omegas, scatter, inpaint, composite) is the
# INDEPENDENT front_truth implementation; the engine's own inputs — the
# linear image, the back output, the V2b behind gather, the support and the
# front weights w_f/a_f (product of the Tier A mapping) — are captured
# through a front_composite spy and enter the truth as INPUTS.
# ---------------------------------------------------------------------------

_GB2_CAPTURE = ("front_mask", "img_lin", "back_out", "a_f", "w_f", "B_m",
                "S_b", "S", "radial_frac_map", "r_centers", "wedge_idx",
                "pix_scale", "bright_thresh", "bright_pass_region_size",
                "bright_pass_floor", "bright_pass_norm_pct",
                "bright_stamp_gain")


def _cap(v):
    """Copy an array capture; pass scalars/None through."""
    if v is None or np.ndim(v) == 0:
        return v
    return np.array(v, copy=True)


def _gb2_capture_parts(c):
    """The shared independent-truth parts from a CAPTURED front_composite
    call (B3 D7 scope: the engine inputs are inherited, the scatter math is
    tests/fixtures/front_truth's, never the render module's): the mask, the
    linear image, the snap alphas/partition, the source omegas, the front
    kernel stack with the shared focus delta row 0, and the scatter kwargs."""
    mask = np.asarray(c["front_mask"], dtype=bool)
    img = np.asarray(c["img_lin"], dtype=np.float32)
    a64 = np.asarray(c["a_f"], dtype=np.float64)
    w64 = np.asarray(c["w_f"], dtype=np.float64)
    om = ft.source_omegas(mask, a64, w64)
    fb = c["front_block"]
    kf = np.asarray(fb["kernels"], dtype=np.float32)
    R_, F_, Hf, _ = kf.shape
    kf_all = np.zeros((R_, F_ + 1, Hf, Hf), dtype=np.float32)
    kf_all[:, 1:] = kf
    kf_all[:, 0, Hf // 2, Hf // 2] = 1.0
    kw = dict(box=int(fb["box"]), pix_scale=float(c["pix_scale"]),
              radial_frac_map=c["radial_frac_map"],
              r_centers=c["r_centers"], wedge_idx=c["wedge_idx"],
              bright_thresh=c["bright_thresh"],
              bright_pass_region_size=c["bright_pass_region_size"],
              bright_pass_floor=c["bright_pass_floor"],
              bright_pass_norm_pct=c["bright_pass_norm_pct"],
              bright_stamp_gain=c["bright_stamp_gain"])
    return mask, img, a64, w64, om, kf_all, kw


def _gb2_layers_from_capture(c):
    """Independent (C_F, A_F) front layers from a CAPTURED front_composite
    call. G-B6/G-B3 compare edge profiles against the LAYERED truth built on
    these layers (front_truth.layered_truth — the front group OVER
    render(ff)), which is the spec's defined object, not the composite
    truth."""
    mask, img, _a64, _w64, om, kf_all, kw = _gb2_capture_parts(c)
    return ft.scatter_layers(img, om, kf_all, **kw)


def _gb2_truth_from_capture(c):
    """Independent V2c composite truth from a CAPTURED front_composite
    call (see the FIX-2 block header for the B3 D7 scope)."""
    mask, img, a64, w64, om, kf_all, kw = _gb2_capture_parts(c)
    C_F, A_F = ft.scatter_layers(img, om, kf_all, **kw)
    B_i, cov_i = ft.inpaint(img, mask, om, w64, kf_all, a_f=a64, **kw)
    B_m, S_b = c["B_m"], c["S_b"]
    return ft.composite(np.asarray(c["back_out"], dtype=np.float64),
                        C_F, A_F, mask, np.asarray(c["S"], dtype=bool),
                        B_m=(None if B_m is None
                             else np.asarray(B_m, dtype=np.float64)),
                        S_b=(None if S_b is None
                             else np.asarray(S_b, dtype=bool)),
                        v2c=True, B_i=B_i, cov_i=cov_i)


def _gb2_spy(store):
    """Build the capturing spy over the live front_composite."""
    real_fc = front_mod.front_composite

    def spy(**kw):
        if not store:                      # first (only) call of the ON pass
            store.update({k: _cap(kw[k]) for k in _GB2_CAPTURE})
            store["front_block"] = {kk: _cap(vv)
                                    for kk, vv in kw["front_block"].items()}
        return real_fc(**kw)

    return spy, real_fc


def _v2_raw(lens):
    """(loaded dict, raw npz) for the real v2 tensor, manifest-driven,
    skip-if-absent (same rules as _v2)."""
    import json
    if not (_V2_DIR.exists() and _MANIFEST.exists()):
        pytest.skip(f"real v2 tensors for lens {lens} not present")
    entry = json.loads(_MANIFEST.read_text())["lenses"][lens]
    p = _V2_DIR / entry["file"]
    if not p.exists():
        pytest.skip(f"real v2 tensor {p.name} not present")
    return convolve.load_tensor(p), np.load(p)


def _gb2_input_checks(store, t, raw):
    """Audit-r2 hardening of the B3 D7 capture scope: the truth inherits
    the captured inputs, so the captured inputs are themselves gated —
    the engine must have passed the FILE's front block unaltered, the
    front partition must be a partition, and the snap alphas must be
    valid. (The depth->w_f/a_f MAPPING model itself is Tier A territory,
    gated in the Tier A mapping tests; re-deriving it here would not
    change what the 5e-3 energy gate can see.)"""
    fb = store["front_block"]
    assert np.array_equal(fb["kernels"], np.asarray(raw["kernels_front"])), \
        "engine front kernels != file kernels_front (file order)"
    assert np.array_equal(fb["kernels"], np.asarray(t["front"]["kernels"]))
    assert int(fb["box"]) == int(np.asarray(raw["front_kernel_box"]).item())
    m = np.asarray(store["front_mask"], dtype=bool)
    assert m.any(), "the ON render carried no front pixels"
    ws = np.asarray(store["w_f"], dtype=np.float64).sum(axis=0)
    assert np.max(np.abs(ws[m] - 1.0)) <= 1e-6, \
        float(np.max(np.abs(ws[m] - 1.0)))
    af = np.asarray(store["a_f"], dtype=np.float64)
    assert np.isfinite(af[m]).all() and (af[m] >= 0.0).all() \
        and (af[m] <= 1.0).all(), "a_f outside [0, 1] or non-finite on m"


def _gb2_pair(render_on, render_off, *, ref=None):
    """Render ON (front_composite spied) and OFF; return
    (e_prod, e_truth, e_fold, s_prod, s_truth): the whole-frame energy
    ratios E = sum(out_lin) / sum(img_lin) for the product, the independent
    truth and the switch-OFF fold (same captured img_lin denominator), plus
    the SUPPORT-REstricted sums sum(out[S]) and sum(truth[S]) (the
    frame-wide ratio dilutes an S-only error by |S|/frame — the synthetic
    test_energy_within_half_percent gate is S-restricted, so this is too).
    ``ref=(t, raw)`` additionally runs _gb2_input_checks on the capture."""
    store = {}
    spy, real_fc = _gb2_spy(store)
    front_mod.front_composite = spy
    try:
        lin_on = np.asarray(render_on(), dtype=np.float64)
    finally:
        front_mod.front_composite = real_fc
    assert store, "the front branch never ran (front_composite not called)"
    if ref is not None:
        _gb2_input_checks(store, *ref)
    lin_off = np.asarray(render_off(), dtype=np.float64)
    truth = _gb2_truth_from_capture(store)
    S = np.asarray(store["S"], dtype=bool)
    s_img = float(np.asarray(store["img_lin"], dtype=np.float64).sum())
    assert s_img > 0.0, "empty frame"
    return (float(lin_on.sum()) / s_img, float(truth.sum()) / s_img,
            float(lin_off.sum()) / s_img,
            float(lin_on[S].sum()), float(truth[S].sum()))


def _gb2_assert(tag, e_prod, e_truth, e_fold, s_prod, s_truth):
    """The ruled gate, and ONLY the ruled gate: |E - E_truth| / E_truth
    <= 5e-3 with E_ref = TRUTH (STOP-1). Everything else is diagnostic:
    the fold delta and the S-restricted sums are PRINTED per scene, never
    gated (the ruling sanctioned gating the frame ratio vs truth only —
    an extra gate could STOP on a number the user never ruled)."""
    miss = abs(e_prod - e_truth) / e_truth
    fold = abs(e_prod / e_fold - 1.0)
    s_err = abs(s_prod - s_truth)
    print(f"G-B2 {tag}: E={e_prod:.6f} E_ref(truth)={e_truth:.6f} "
          f"E_fold={e_fold:.6f} | truth miss {miss:.3e} (ceiling 5e-3, "
          f"GATED) | S-energy diagnostic |{s_prod:.6f} - {s_truth:.6f}| = "
          f"{s_err:.3e} (PRINTED only, never gated) | fold delta "
          f"{fold:.3e} (PRINTED only, never gated; r1 record: chart "
          f"2.58e-2/3.10e-2, kitchen 0.90 0.60 lens 50 6.28e-3)")
    assert miss <= 5e-3, (tag, miss, e_prod, e_truth)


def _s35c():
    """Read-only import of the frozen synthetic-entry helpers."""
    if not (_ROOT / "scripts" / "s35" / "_s35common.py").is_file():
        pytest.skip("scripts/s35 absent (staged release tree)")
    import sys
    p = str(_ROOT / "scripts" / "s35")
    if p not in sys.path:
        sys.path.insert(0, p)
    import _s35common as C
    return C


def _gb2_fixture_render(kind, lens, *, front_on, depth_override=None):
    """One render of a script-built synthetic fixture through the FIXED
    SYNTHETIC ENTRY (api + patched_lidar; the pipeline applies
    apply_tap_focus_shift itself — the harness's frozen behaviour)."""
    import warnings
    C = _s35c()
    from summicron.render.api import RenderOptions, render_image
    if not C.front_field_present():
        pytest.skip("RenderOptions has no front_focus field")
    try:
        opts = RenderOptions.canonical_bench(
            str(C.fixture_png(kind)), C.FIX_FOCUS, return_linear=True,
            save=False, depth_source="lidar", depth_guided="off",
            depth_mapping="diopter", depth_gain=1.0, hdr_source="none")
        opts = C.tensor_opts(opts, "v2", lens)
        opts = C.apply_front(opts, front_on)
        # s37 REPIN: the v2 fixture truth models the 0.5.3 (legacy) blend and box
        opts = dataclasses.replace(opts, back_blend="legacy", box_parity="legacy")
    except C.Unavailable as e:
        pytest.skip(f"v2 tensor / front switch unavailable: {e}")
    depth = C.fixture_arrays(kind)[1]
    if depth_override is not None:
        depth = depth_override
    out, err = io.StringIO(), io.StringIO()
    with warnings.catch_warnings(record=True), C.patched_lidar(depth), \
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        warnings.simplefilter("always")
        res = render_image(opts)
    assert res.output_linear is not None, kind
    return np.ascontiguousarray(res.output_linear)


@pytest.mark.slow
@pytest.mark.parametrize("lens", ["35", "50"])
@pytest.mark.parametrize("kind", ["fg_p03", "fg_p10"])
def test_real_gb2_energy_fg_named_vs_truth(lens, kind):
    """FIX-2 G-B2 on the REAL fg_p03 / fg_p10 fixtures (script-built,
    reached through the fixed synthetic entry, read-only import) — gated
    against the independent float64 front truth at 5e-3; the fold delta is
    printed (the analogue tests above stay as extras)."""
    ref = _v2_raw(lens)
    e_prod, e_truth, e_fold, s_prod, s_truth = _gb2_pair(
        lambda: _gb2_fixture_render(kind, lens, front_on=True),
        lambda: _gb2_fixture_render(kind, lens, front_on=False),
        ref=ref)
    _gb2_assert(f"fg[{kind}, lens {lens}]", e_prod, e_truth, e_fold,
                s_prod, s_truth)


@pytest.mark.slow
@pytest.mark.parametrize("lens", ["35", "50"])
def test_real_gb2_energy_chart_vs_truth(lens):
    """FIX-2 G-B2 on the B1 front chart (tests/fixtures/front_chart.py,
    the 0.7 m trace-focus anchor of the STOP-5 ruling). The bright pass is
    off in product and truth exactly as in render_it's defaults; the chart
    is its own scene — the fold delta (r1 record 2.58e-2 / 3.10e-2) is
    printed, the gate is against the truth.

    FIX-3 (audit r3): the scene is built the way the FIXED SYNTHETIC
    ENTRY builds it under diopter mapping — the RAW metric ch.depth and
    the 3x3-tap anchor (== float32(0.7)) with the frozen
    front_pixel_mask_from on the RAW depth, exactly as
    tests/unit/test_s35_front_inpaint.py::_chart_scene now does. The old
    builder shifted the depth through apply_tap_focus_shift, which wraps
    every near pixel to the far side (raw mask 62815 px, shifted mask
    0 px per the auditor), leaving the chart with no front pixels."""
    from tests.fixtures import front_chart as FC
    t = _v2(lens)
    ch = FC.build_chart()
    tap3 = ch.depth[FC.TAP_ROW - 1:FC.TAP_ROW + 2,
                    FC.TAP_COL - 1:FC.TAP_COL + 2]
    depth = ch.depth
    anchor = float(np.median(tap3))
    assert anchor == float(np.float32(FC.ANCHOR_M)), anchor
    C = _s35c()
    mask = C.front_pixel_mask_from(depth, anchor)
    assert mask.any(), "the B1 chart must carry front pixels"
    print(f"chart G-B2 scene: anchor {anchor!r}, front pixels "
          f"{int(mask.sum())} (raw metric depth, no tap shift)")

    def on():
        with contextlib.redirect_stdout(io.StringIO()):
            _u8, lin = render_it(t, ch.image, depth, mask, bright_thresh=1e9)
        return lin

    def off():
        with contextlib.redirect_stdout(io.StringIO()):
            _u8, lin = render_it(t, ch.image, depth, mask, front_focus=False,
                                 bright_thresh=1e9)
        return lin
    import json
    entry = json.loads(_MANIFEST.read_text())["lenses"][lens]
    raw = np.load(_V2_DIR / entry["file"])
    e_prod, e_truth, e_fold, s_prod, s_truth = _gb2_pair(
        on, off, ref=(t, raw))
    _gb2_assert(f"chart[lens {lens}]", e_prod, e_truth, e_fold,
                s_prod, s_truth)


@pytest.mark.slow
@pytest.mark.parametrize("lens", ["35", "50"])
@pytest.mark.parametrize("focus_xy", [(0.40, 0.39), (0.90, 0.60)])
def test_real_gb2_energy_kitchen_vs_truth(tmp_path, monkeypatch, lens,
                                          focus_xy):
    """FIX-2 G-B2 on the named REAL scene kitchen at 0.40 0.39 and at
    0.90 0.60, both lenses (the STOP-1 r1 record includes kitchen
    0.90 0.60 lens 50 with fold delta 6.28e-3 — printed here; the gate is
    against the independent truth)."""
    from tests.unit.test_s35_back_invariance import KITCHEN, _render, _tensor
    if not KITCHEN.is_file():
        pytest.skip(f"real scene absent: {KITCHEN}")
    v2 = _tensor(lens, "v2")

    def _go(front_on):
        res, _s, _w = _render(tmp_path, monkeypatch, KITCHEN, v2,
                              focus_xy=focus_xy, front_focus=front_on,
                              occlusion="off")
        return np.ascontiguousarray(res.output_linear)
    e_prod, e_truth, e_fold, s_prod, s_truth = _gb2_pair(
        lambda: _go(True), lambda: _go(False),
        ref=(convolve.load_tensor(v2), np.load(v2)))
    _gb2_assert(f"kitchen[{focus_xy}, lens {lens}]", e_prod, e_truth, e_fold,
                s_prod, s_truth)


# ---------------------------------------------------------------------------
# FIX-6 (auditor list): G-B6 / G-B8 (V2b disabled) on the REAL fg_p10
# fixture through the fixed entry. The n=256 analogues above stay as the
# fast/real-tensor counterparts.
# ---------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.parametrize("lens", ["35", "50"])
def test_real_gb6_edge_profile_fg_p10(lens):
    """G-B6 on the REAL fg_p10 fixture (fixed synthetic entry): the 6-px
    profile starting at the right edge of the lower-left front plane, over
    subject pixels (i) matches the LAYERED TRUTH — front_truth.layered_truth,
    the front group OVER render(ff): C_F + (1 - A_F) * fold — within the
    G-B3 band (mean abs / truth mean <= 1e-6; probe-B0 item 6 measured the
    real-fixture agreement at 3.0781610149688277e-08 / 1.752281697520175e-08
    for lenses 35/50). The layers C_F / A_F come from
    front_truth.scatter_layers on the B3 D7 captured engine inputs
    (front_block / img_lin / w_f / a_f / radial maps); the fold render(ff)
    supplies the back. (ii) the composite must differ from that fold (front
    plane at the anchor, switch OFF — the sharp copy) at x = 0 by at least
    the probe-B0 fixed margin 0.08 (measured minimum 0.08225096762)."""
    C = _s35c()
    _u8, depth0 = C.fixture_arrays("fg_p10")
    h, w = depth0.shape
    z_front = np.float32(1.0 / (1.0 / C.ANCHOR_M
                               + C.FRONT_OFFSETS_D["fg_p10"]))
    plane = depth0 == z_front                      # the fixture's front rect
    assert plane.any()
    x_e = int(round(0.50 * w))                     # plane right edge column
    yy, xx = np.mgrid[0:h, 0:w]
    prof = (~plane) & (xx >= x_e) & (xx <= x_e + 5) \
        & (yy >= int(0.45 * h) + 6) & (yy < int(0.80 * h) - 6)
    assert prof.sum() >= 6 * 100, int(prof.sum())

    store = {}
    spy, real_fc = _gb2_spy(store)
    front_mod.front_composite = spy
    try:
        lin_on = _gb2_fixture_render("fg_p10", lens, front_on=True)
    finally:
        front_mod.front_composite = real_fc
    # the fold: front plane AT the anchor (sharp copy), switch OFF — this
    # render(ff) is also the base of the layered truth (G-B6's spec object)
    depth_fold = np.where(plane, np.float32(C.ANCHOR_M), depth0)
    lin_off = _gb2_fixture_render("fg_p10", lens, front_on=False,
                                  depth_override=depth_fold)
    C_F, A_F = _gb2_layers_from_capture(store)
    truth = ft.layered_truth(np.asarray(lin_off, dtype=np.float64), C_F, A_F)
    d = float(np.abs(lin_on.astype(np.float64) - truth)[prof].mean())
    band = d / max(float(truth[prof].mean()), 1e-12)
    print(f"G-B6 fg_p10 lens {lens}: edge-profile band vs LAYERED truth "
          f"(C_F + (1 - A_F) * fold) {band:.3e} (<= 1e-6; probe-B0 item 6 "
          f"measured 3.08e-08 / 1.75e-08)")
    assert band <= 1e-6, (lens, band)
    col0 = prof & (xx == x_e)
    assert col0.sum() >= 100, int(col0.sum())
    diff0 = float(np.max(np.abs(lin_on - lin_off)[col0]))
    print(f"G-B6 fg_p10 lens {lens}: peak edge difference vs fold at x = 0 "
          f"{diff0:.4f} (margin 0.08; P-B0 item 6 minimum 0.08225096762)")
    assert diff0 >= 0.08, (lens, diff0)


@pytest.mark.slow
@pytest.mark.parametrize("lens", ["35", "50"])
def test_real_gb8_v2b_disabled_factor_fg_p10(lens):
    """G-B8 mutation 'V2b disabled' on the REAL fg_p10 fixture (fixed
    entry): the RELATIVE band MAE on the V2b write-set S_b must rise by at
    least the fixed factor 20 when convolve._v2b_behind is stubbed off
    (probe-B0 fg rows: ~6e-05 -> ~2e-03..4e-03, measured factor 24.7).
    USER RULING 2026-11-20 (RULINGS.md, audit r3 STOP-3): the REAL-fixture
    test keeps ONLY the ruled factor-20 gate; the coder-added absolute
    floor mae_off > 1e-3 was removed here (it measured 7.80e-4 at lens 35
    with the factor at 13738.7 — the ruled gate passed; the floor was not
    ruled). The hand-fixture analogue test
    (test_real_v2b_disabled_band_factor) keeps its floor unchanged.
    Same B3 D7 capture scope as the G-B6 test above."""
    store = {}
    spy, real_fc = _gb2_spy(store)
    front_mod.front_composite = spy
    try:
        lin_on = _gb2_fixture_render("fg_p10", lens, front_on=True)
    finally:
        front_mod.front_composite = real_fc
    assert store.get("B_m") is not None, "V2b must run on fg_p10"
    truth = _gb2_truth_from_capture(store)
    band = np.asarray(store["S_b"], dtype=bool)
    assert band.any()
    denom = max(float(truth[band].mean()), 1e-12)

    def _mae_rel(arr):
        return float(np.abs(arr.astype(np.float64) - truth)[band].mean()
                     / denom)

    mae_on = _mae_rel(lin_on)
    orig_v2b = convolve._v2b_behind
    convolve._v2b_behind = lambda **kw: None       # mutant: V2b disabled
    try:
        lin_off = _gb2_fixture_render("fg_p10", lens, front_on=True)
    finally:
        convolve._v2b_behind = orig_v2b
    mae_off = _mae_rel(lin_off)
    print(f"G-B8 V2b-disabled on fg_p10 lens {lens}: mae_rel on {mae_on:.3e}, "
          f"off {mae_off:.3e}, factor {mae_off / max(mae_on, 1e-30):.1f} "
          f"(gate 20; probe-B0 fg rows x24.7; ruled r3 STOP-3: factor gate "
          f"only, no absolute floor on the REAL fixture)")
    assert mae_off >= 20.0 * mae_on, (lens, mae_on, mae_off)


# ---------------------------------------------------------------------------
# RULED xfail removals, gated HERE in the unit suite. Both ruled tests live
# canonically in tests/adversarial/test_s35_composite_adversarial.py (whose
# strict xfail markers were removed per the 2026-11-20 rulings; that file is
# never edited further by the coder). The RULINGS audit checks run these two
# names under tests/unit, so the same test functions are executed here
# unchanged — a single implementation, imported, never duplicated, never
# skipped, never xfailed.
# ---------------------------------------------------------------------------

def test_far_front_light_continuous_across_focus_of_its_surface():
    """OB-15 (STOP-3 ruling): the V2c behind mask is the continuous
    u = 1 - m*(1 - a_f), so a far-front light over a surface must blur
    continuously across the focus of that surface. Executes the adversarial
    test function (hand-built tensor only, no fixtures, no assets)."""
    from tests.adversarial.test_s35_composite_adversarial import (
        test_far_front_light_continuous_across_focus_of_its_surface as _t,
    )
    _t()


@pytest.mark.slow
def test_memory_estimate_bounds_front_phase_many_nodes():
    """FIX-4 (STOP-4 ruling): the estimator counts the front-phase resident
    set as rendered, so the BUG-2 many-node case (F = 48) must hold at the
    0.98 contract with no xfail. Executes the adversarial test function."""
    from tests.adversarial.test_s35_composite_adversarial import (
        test_memory_estimate_bounds_front_phase_many_nodes as _t,
    )
    _t()
