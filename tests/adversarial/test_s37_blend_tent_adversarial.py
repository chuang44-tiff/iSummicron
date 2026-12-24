"""s37 Tier B adversarial lens L1 "tent" (locked-spec-s37-blend.md §2.1, §5).

Attacks ``back_blend="tent"`` (diopter tents on both sides of the focus plus the
R10.2 diopter-knee identity snap) at two levels:

* weights: the combined SIGNED partition (back tents for pixels behind the
  focus, ``TentFrontPartition`` for front pixels, sharing the focus delta) must
  be a barycentric hat partition over the signed node list: rows sum to 1, at
  most two ADJACENT nodes bracket the pixel, and the first moment reproduces the
  pixel's signed diopter offset (this catches a swapped tent side, a tent peaked
  between nodes, a metre-space blend that merely looks smooth, and a seam at 0);
* render: an end-to-end "sharp fraction" read on a white-noise texture at a
  uniform depth plane (zero-lag projection onto the in-focus render). Under
  tent on the v3 grid the sharp copy must be gone at |dD| >= the first node on
  BOTH sides (delta weight AND snap), 0.75 at +-0.05 D, and the same on both
  sides; v2 under tent follows O-4b (never silently legacy); a custom first
  node moves the knee (DEP-2).

The 0.5 D bump is report-only (R10.1, R11.1, spec §1): nothing here asserts its
absence. Self-contained: synthetic tensors built in-test, nothing under runs/.
Grids: R1 literals (v3, the same node list for lens 35 and lens 50) and the
0.5.3 geometric grid (v2); front nodes are the FH2 list.
"""
from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

from summicron.psf_model import ray_kernel as rk
from summicron.render import _front as fr
from summicron.render import convolve as cv
from summicron.render.api import RenderOptions

FOCUS = 0.7
# R1 (both lenses): 10 traced back nodes behind the 0.7 m focus; last = the 20 m cap.
BACK_DD = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.0 / FOCUS - 1.0 / 20.0])
V3_OD = np.concatenate(([FOCUS], 1.0 / (1.0 / FOCUS - BACK_DD)))
# 0.5.3 geometric metre grid (v1/v2 files).
V2_OD = np.array([0.70, 0.98, 1.37, 1.91, 2.68, 3.74, 5.23, 7.32, 10.23, 14.30, 20.00])
# FH2 front list (both lenses).
FRONT_DD = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0])
FRONT_OD = 1.0 / (1.0 / FOCUS + FRONT_DD)
OD_F_WF = np.concatenate(([FOCUS], FRONT_OD))


def _z(dd):
    """Object distance at signed offset dd (D); dd > 0 = BEHIND the focus."""
    return 1.0 / (1.0 / FOCUS - np.asarray(dd, dtype=np.float64))


def _signed_partition(dd, od_back=V3_OD, od_f_wf=OD_F_WF):
    """Combined signed weights as render() builds them for a pixel at signed
    offset ``dd`` (> 0 behind, < 0 in front), on the signed node coordinate
    list ``[-front ..., 0, +back ...]`` expressed here as 'behind-positive'.

    Back pixels: compute_slab_weights_tent on their depth. Front pixels: the
    back pass sees od[0] (F4) and TentFrontPartition carries the weights;
    its row 0 is the shared delta. Returns (nodes, W) with W (Nn, N)."""
    dd = np.asarray(dd, dtype=np.float64).ravel()
    z = _z(dd).astype(np.float32)
    front = dd < 0
    depth_back = np.where(front, np.float32(od_back[0]), z).astype(np.float32)
    wb = cv.compute_slab_weights_tent(depth_back[None, :], od_back)[:, 0, :].astype(np.float64)
    zf = np.where(front, z, np.float32(od_back[0])).astype(np.float32)
    part = fr.TentFrontPartition(zf[None, :], front[None, :], od_f_wf)
    wf = np.stack([part.row(j)[0] for j in range(len(od_f_wf))]).astype(np.float64)
    nb = 1.0 / od_back[0] - 1.0 / np.asarray(od_back, dtype=np.float64)      # >= 0 behind
    od_f32 = np.asarray(od_f_wf, dtype=np.float32).astype(np.float64)
    nf = 1.0 / od_f32 - 1.0 / od_f32[0]                                       # >= 0 in front
    # node order ascending in 'behind-positive' coordinates: front far .. focus .. back far
    nodes = np.concatenate((-nf[:0:-1], [0.0], nb[1:]))
    W = np.zeros((nodes.size, dd.size))
    F = len(od_f_wf) - 1
    W[:F] = wf[:0:-1]                         # front rows j=F..1
    W[F] = np.where(front, wf[0], wb[0])      # the shared focus delta
    W[F + 1:] = wb[1:]                        # back rows k=1..D-1
    return nodes, W


# ---------------------------------------------------------------------------
# weights: the combined signed partition
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("od_back", [V3_OD, V2_OD], ids=["v3", "v2"])
def test_signed_partition_is_barycentric_on_both_sides(od_back):
    rng = np.random.default_rng(371)
    x_b = 1.0 / FOCUS - 1.0 / od_back[-1]
    dd = np.concatenate((rng.uniform(-2.0, x_b, 20000),
                         np.linspace(-0.3, 0.3, 6001)))
    nodes, W = _signed_partition(dd, od_back)
    s = W.sum(axis=0)
    assert np.abs(s - 1.0).max() <= 2e-6, f"sum-to-1 broken: max |sum-1| = {np.abs(s - 1).max():.3g}"
    nz = W > 1e-6
    assert nz.sum(axis=0).max() <= 2
    # the (at most two) nonzero rows are ADJACENT nodes that bracket dd
    for i in np.flatnonzero(nz.sum(axis=0) == 2)[:5000]:
        k = np.flatnonzero(nz[:, i])
        assert k[1] - k[0] == 1, f"non-adjacent support {k} at dd={dd[i]:.5f}"
        assert nodes[k[0]] - 1e-6 <= dd[i] <= nodes[k[1]] + 1e-6
    # first moment reproduces dd: a swapped side, a tent peaked between nodes
    # or a metre-space cross-fade all break it
    m1 = (W * nodes[:, None]).sum(axis=0)
    err = np.abs(m1 - dd)
    assert err.max() <= 5e-5, f"first-moment error {err.max():.3g} at dd={dd[np.argmax(err)]:.5f}"


@pytest.mark.parametrize("od_back", [V3_OD, V2_OD], ids=["v3", "v2"])
def test_every_row_peaks_at_its_own_node_with_weight_one(od_back):
    nodes_all, _ = _signed_partition([0.0], od_back)
    _, Wn = _signed_partition(nodes_all, od_back)
    # at node i, row i is 1 and every other row is ~0
    np.testing.assert_allclose(Wn, np.eye(nodes_all.size), atol=2e-6)
    # dense sweep: argmax of each row sits at its node (never between nodes)
    dd = np.linspace(nodes_all[0], nodes_all[-1], 40001)
    _, Ws = _signed_partition(dd, od_back)
    step = dd[1] - dd[0]
    for k in range(nodes_all.size):
        peak = dd[np.argmax(Ws[k])]
        assert abs(peak - nodes_all[k]) <= 1.5 * step, (k, peak, nodes_all[k])


def test_no_seam_at_focus_or_across_the_front_back_boundary():
    """The delta weight is continuous through 0 and symmetric on v3 (both
    first nodes are 0.1 D); every row is Lipschitz with slope 1/(node gap)."""
    dd = np.linspace(-0.12, 0.12, 24001)
    nodes, W = _signed_partition(dd)
    F = len(OD_F_WF) - 1
    w0 = W[F]
    assert w0[np.argmin(np.abs(dd))] == pytest.approx(1.0, abs=1e-5)
    step = dd[1] - dd[0]
    jumps = np.abs(np.diff(W, axis=1)).max(axis=1)
    assert jumps.max() <= step / 0.1 * 1.05 + 2e-6, f"seam: max jump {jumps.max():.3g}"
    np.testing.assert_allclose(w0, w0[::-1], atol=2e-5)        # symmetric across focus
    np.testing.assert_allclose(w0, np.clip(1 - np.abs(dd) / 0.1, 0, 1), atol=2e-5)


def test_v3_sharp_fraction_zero_from_the_first_node_on_both_sides():
    """Delta weight AND snap alpha (as render builds them) on both sides:
    sharp = alpha + (1-alpha)*w_delta is monotone in |dD|, 0.75 at 0.05 D and
    exactly zero from 0.1 D (no snap re-adding sharp image past the knee)."""
    t = {"signed": {"back_diopters": BACK_DD.copy()}}
    kb, kf = cv._tent_knees(t, V3_OD, OD_F_WF)
    assert kb == pytest.approx(0.1, abs=1e-9) and kf == pytest.approx(0.1, abs=1e-9)
    a = np.linspace(0.0, 1.379, 13791)
    for sign, knee in ((+1, kb), (-1, kf)):
        dd = sign * a
        nodes, W = _signed_partition(dd)
        w0 = W[len(OD_F_WF) - 1]
        alpha = cv._tent_knee_alpha(a, knee).astype(np.float64)
        sharp = alpha + (1 - alpha) * w0
        assert np.all(np.diff(sharp) <= 1e-6), "sharp fraction rises with |dD|"
        assert sharp[a >= 0.1 + 1e-9].max() <= 1e-6
        i = np.argmin(np.abs(a - 0.05))
        assert sharp[i] == pytest.approx(0.75, abs=2e-4)


def test_v2_under_tent_is_o4b_never_silently_legacy():
    """v2 (no back_diopters): knee 0.10, delta weight is the tent to 0.407 D;
    the legacy metre smoothstep keeps the delta at full weight there."""
    t = {"signed": {"focus_index": 10}}
    assert cv._tent_knees(t, V2_OD, OD_F_WF) == (0.10, 0.10)
    assert cv._tent_knees({}, V2_OD) == (0.10, 0.10)
    assert cv._tent_knees({"signed": None}, V2_OD) == (0.10, 0.10)
    n1 = 1.0 / FOCUS - 1.0 / V2_OD[1]
    z = _z(np.array([0.05, 0.2, 0.3, n1])).astype(np.float32)[None, :]
    wt = cv.compute_slab_weights_tent(z, V2_OD)[:, 0, :]
    wl = cv.compute_slab_weights(z, V2_OD)[:, 0, :]
    np.testing.assert_allclose(wt[0], 1 - np.array([0.05, 0.2, 0.3, n1]) / n1, atol=2e-6)
    assert wl[0, 1] > 0.7                        # legacy: flat-top delta slab at 0.2 D
    assert abs(wt[0, 1] - wl[0, 1]) > 0.2


@pytest.mark.parametrize("first", [0.05, 0.2])
def test_custom_first_back_node_moves_the_knee(first):
    """DEP-2 (R10.2 literal): a v3 dict whose first traced node is not 0.1 D
    gets that node as its back knee; the front knee follows the front list."""
    bd = np.array([first] + [x for x in BACK_DD if x > first + 1e-9])[:10]
    if bd.size < 10:
        bd = np.concatenate(([first], BACK_DD[1:]))
    od = np.concatenate(([FOCUS], 1.0 / (1.0 / FOCUS - bd)))
    t = {"signed": {"back_diopters": bd}}
    od_f = np.concatenate(([FOCUS], 1.0 / (1.0 / FOCUS + np.array([0.15, 0.3]))))
    kb, kf = cv._tent_knees(t, od, od_f)
    assert kb == pytest.approx(first, abs=1e-9)
    assert kf == pytest.approx(0.15, abs=1e-9)
    # alpha is 0 exactly from the knee, never before it
    a = np.array([first * 0.5, first, first * 1.5])
    al = cv._tent_knee_alpha(a, kb)
    assert al[0] == pytest.approx(0.5, abs=1e-6) and al[1] <= 1e-7 and al[2] <= 1e-7


def test_nonfinite_and_out_of_range_depth():
    z = np.array([[np.nan, 0.0, -1.0, -np.inf, 0.3, np.inf, 20.0, 1e6]], dtype=np.float32)
    for od in (V3_OD, V2_OD):
        w = cv.compute_slab_weights_tent(z, od)[:, 0, :]
        assert np.isfinite(w).all()
        assert (w[:, 0] == 0).all()                           # NaN: every row 0 (F11)
        np.testing.assert_array_equal(w[:, 0], cv.compute_slab_weights(z, od)[:, 0, 0])
        for i in (1, 2, 3, 4):                                # 0, <0, -inf, < od[0]
            assert w[0, i] == 1.0 and w[1:, i].sum() == 0.0
        for i in (5, 6, 7):                                   # +inf, cap, beyond cap
            assert w[-1, i] == pytest.approx(1.0, abs=1e-6) and w[:-1, i].sum() <= 1e-6
    # front: NaN z on an active pixel gives zero rows (as the legacy partition)
    zf = np.array([[np.nan, 0.6, 0.2]], dtype=np.float32)
    front = np.ones_like(zf, dtype=bool)
    tp = fr.TentFrontPartition(zf, front, OD_F_WF)
    lp = fr.FrontPartition(zf, front, OD_F_WF)
    for j in range(len(OD_F_WF)):
        assert tp.row(j)[0, 0] == 0.0 and lp.row(j)[0, 0] == 0.0
        # beyond the last node (0.2 m < 0.292 m): inactive in both
        assert tp.row(j)[0, 2] == lp.row(j)[0, 2] == 0.0
    # a front pixel farther than the focus beyond rounding raises in both
    bad = np.array([[0.9]], dtype=np.float32)
    with pytest.raises(ValueError):
        fr.FrontPartition(bad, np.ones_like(bad, bool), OD_F_WF)
    with pytest.raises(ValueError):
        fr.TentFrontPartition(bad, np.ones_like(bad, bool), OD_F_WF)


def test_tent_front_partition_rows_cache_and_lazy_stack():
    rng = np.random.default_rng(5)
    dd = rng.uniform(0.0, 2.0, (40, 30))
    z = (1.0 / (1.0 / FOCUS + dd)).astype(np.float32)
    front = rng.uniform(size=z.shape) < 0.7
    p = fr.TentFrontPartition(z, front, OD_F_WF)
    assert isinstance(p, fr.FrontPartition)
    assert fr._weights_f32(p) is p
    r3 = p.row(3).copy()
    _ = p.row(7)
    np.testing.assert_array_equal(p.row(3), r3)              # cache switch is exact
    stack = np.asarray(p)
    assert stack.shape == (len(OD_F_WF),) + z.shape and stack.dtype == np.float32
    s = stack.sum(axis=0)
    np.testing.assert_allclose(s[front], 1.0, atol=2e-6)
    assert (s[~front] == 0).all()
    assert ((stack > 1e-6).sum(axis=0) <= 2).all()
    np.testing.assert_array_equal(p[5], stack[5])


def test_tent_front_partition_memory_not_above_legacy_on_a_full_spread():
    """Resident bytes and the one-row transient with pixels spread over EVERY
    front node (the B1 test's inputs aside)."""
    H, W = 384, 512
    rng = np.random.default_rng(9)
    dd = rng.uniform(0.0, 2.0, (H, W))
    z = (1.0 / (1.0 / FOCUS + dd)).astype(np.float32)
    front = np.ones((H, W), bool)

    def measure(cls):
        tracemalloc.start()
        p = cls(z, front, OD_F_WF)
        resident = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        base = tracemalloc.get_traced_memory()[0]
        worst = 0
        for j in range(len(OD_F_WF)):
            tracemalloc.reset_peak()
            p.row(j)
            worst = max(worst, tracemalloc.get_traced_memory()[1] - base)
        tracemalloc.stop()
        return resident, worst

    rl, tl = measure(fr.FrontPartition)
    rt, tt = measure(fr.TentFrontPartition)
    assert rt <= rl * 1.01 + 4096, f"resident tent {rt} > legacy {rl}"
    assert tt <= tl * 1.01 + 4096, f"row transient tent {tt} > legacy {tl}"


def test_back_weights_at_most_two_adjacent_rows_on_a_real_frame():
    rng = np.random.default_rng(11)
    for od in (V3_OD, V2_OD):
        z = rng.uniform(0.5, 30.0, (96, 128)).astype(np.float32)
        w = cv.compute_slab_weights_tent(z, od)
        nz = w > 1e-6
        cnt = nz.sum(axis=0)
        assert cnt.max() <= 2 and cnt.min() >= 1
        two = cnt == 2
        idx = np.argmax(nz, axis=0)
        assert nz[np.minimum(idx + 1, len(od) - 1), np.arange(96)[:, None],
                  np.arange(128)[None, :]][two].all()


# ---------------------------------------------------------------------------
# render level: sharp fraction on white noise at a uniform depth plane
# ---------------------------------------------------------------------------

R_, D_ = 12, 11
BOX = 15
N = 32
SIG = 3.0


def _g(size, s):
    c = size // 2
    y = np.arange(size, dtype=np.float64) - c
    yy, xx = np.meshgrid(y, y, indexing="ij")
    k = np.exp(-(yy * yy + xx * xx) / (2 * s * s))
    return k / k.sum()


def _tensor(od=V3_OD, back_dd=BACK_DD, v3=True, front_box=BOX):
    k = np.zeros((R_, D_, BOX, BOX))
    k[:, 0, BOX // 2, BOX // 2] = 1.0
    for d in range(1, D_):
        k[:, d] = _g(BOX, SIG)
    kf = np.zeros((R_, FRONT_DD.size, front_box, front_box))
    for j in range(FRONT_DD.size):
        kf[:, j] = _g(front_box, SIG)
    ratios = np.linspace(0.0, 1.0, D_)
    t = {
        "kernels": k.astype(np.float32),
        "radial_edges": np.linspace(0.0, 1.0, R_ + 1),
        "defocus_ratios": ratios,
        "object_distances_m": np.asarray(od, dtype=np.float64).copy(),
        "corpus_ref_long_edge": np.int64(N),          # pix_scale 1
        "focus_distance_m": np.array(FOCUS),
        "schema_version": "2.0",
        "front": {
            "kernels": kf.astype(np.float32),
            "signed_diopters": FRONT_DD.copy(),
            "object_distances_m": FRONT_OD.copy(),
            "labels": rk.front_labels_from_back_curve(np.asarray(od), ratios, FOCUS,
                                                      tuple(FRONT_DD)),
            "box": front_box,
        },
    }
    if v3:
        t["signed"] = {"back_diopters": np.asarray(back_dd, dtype=np.float64).copy(),
                       "focus_index": 10}
    return t


_IMG = np.random.default_rng(1).uniform(0.2, 0.6, (N, N, 3)).astype(np.float32)


def _render_plane(dd, tensor, **kw):
    z = np.float32(_z(dd))
    depth = np.full((N, N), z, np.float32)
    mask = np.full((N, N), dd < 0)
    msgs: list[str] = []
    _, lin = cv.render(_IMG, tensor, depth_m=depth, front_focus=True, front_mask=mask,
                       on_progress=msgs.append, **kw)
    return np.asarray(lin, dtype=np.float64), msgs


@pytest.fixture(scope="module")
def sharp_ref():
    lin0, _ = _render_plane(0.0, _tensor())
    return lin0


def _sharp(lin, ref, m=8):
    a = lin[m:-m, m:-m] - lin[m:-m, m:-m].mean((0, 1))
    b = ref[m:-m, m:-m] - ref[m:-m, m:-m].mean((0, 1))
    return float((a * b).sum() / (b * b).sum())


@pytest.fixture(scope="module")
def floor(sharp_ref):
    """The pure-blur reading (no sharp copy): kernel centre value."""
    lin, _ = _render_plane(0.5, _tensor(), back_blend="tent")
    return _sharp(lin, sharp_ref)


def test_render_floor_is_the_kernel_centre(floor):
    assert 0.0 < floor < 0.03


@pytest.mark.parametrize("dd", [0.1, 0.15, 0.2, 0.3, -0.1, -0.15, -0.2, -0.3])
def test_render_tent_no_sharp_copy_from_the_first_node(dd, sharp_ref, floor):
    lin, msgs = _render_plane(dd, _tensor(), back_blend="tent")
    s = _sharp(lin, sharp_ref)
    assert abs(s - floor) <= 2e-3, f"sharp copy survives at {dd:+} D: {s:.4f} vs blur floor {floor:.4f}"


@pytest.mark.parametrize("dd", [0.05, -0.05])
def test_render_tent_sharp_075_at_half_node_both_sides(dd, sharp_ref, floor):
    lin, _ = _render_plane(dd, _tensor(), back_blend="tent")
    s = _sharp(lin, sharp_ref)
    expect = 0.75 + 0.25 * floor
    assert s == pytest.approx(expect, abs=0.01), (dd, s, expect)


@pytest.mark.parametrize("dd", [0.1, -0.1])
def test_render_negative_control_legacy_keeps_the_sharp_copy(dd, sharp_ref, floor):
    """The metric discriminates: legacy weights on the v3 grid keep a large
    sharp copy at the first node on both sides (the 0.5.3 plateau)."""
    lin, _ = _render_plane(dd, _tensor())
    assert _sharp(lin, sharp_ref) - floor > 0.2


def test_render_tent_symmetric_across_focus(sharp_ref):
    for a in (0.03, 0.08):
        sb = _sharp(_render_plane(+a, _tensor(), back_blend="tent")[0], sharp_ref)
        sf = _sharp(_render_plane(-a, _tensor(), back_blend="tent")[0], sharp_ref)
        assert abs(sb - sf) <= 0.01, (a, sb, sf)


def test_render_v2_under_tent_follows_o4b(sharp_ref, floor):
    """v2 grid (first back node 0.407 D), no back_diopters: knee 0.10, so at
    0.2 D behind the sharp fraction is the tent's 1 - 0.2/0.407 (alpha 0),
    not legacy's full copy; in front the first node is 0.1 D."""
    t = _tensor(od=V2_OD, v3=False)
    n1 = 1.0 / FOCUS - 1.0 / V2_OD[1]
    w0 = 1.0 - 0.2 / n1
    s = _sharp(_render_plane(0.2, t, back_blend="tent")[0], sharp_ref)
    assert s == pytest.approx(w0 + (1 - w0) * floor, abs=0.01)
    s_leg = _sharp(_render_plane(0.2, t)[0], sharp_ref)
    assert s_leg - s > 0.3, f"legacy negative control does not discriminate: {s_leg:.4f} vs tent {s:.4f}"
    s_f = _sharp(_render_plane(-0.1, t, back_blend="tent")[0], sharp_ref)
    assert abs(s_f - floor) <= 2e-3


def test_render_custom_first_node_moves_the_knee(sharp_ref, floor):
    """DEP-2: back list starting at 0.05 D: no sharp copy from 0.05 D."""
    bd = np.concatenate(([0.05], BACK_DD[:-1][:8], [BACK_DD[-1]]))
    assert bd.size == 10 and np.all(np.diff(bd) > 0)
    od = np.concatenate(([FOCUS], 1.0 / (1.0 / FOCUS - bd)))
    lin, msgs = _render_plane(0.05, _tensor(od=od, back_dd=bd), back_blend="tent")
    assert abs(_sharp(lin, sharp_ref) - floor) <= 2e-3
    assert any(m.startswith("  α-blend: tent knee 0.05 D,") for m in msgs)


def test_render_front_q3_clamp_under_tent(sharp_ref):
    """Past +2.0 D the front clamps to the last node (Q3): same render as at
    +2.0 D (the clamp note itself is the s35 Q3 tests' concern)."""
    t = _tensor()
    a, _ = _render_plane(-2.0, t, back_blend="tent")
    b, _ = _render_plane(-2.6, t, back_blend="tent")
    np.testing.assert_allclose(a, b, atol=1e-6)


def test_render_nan_depth_behaves_as_legacy():
    """NaN depth: tent never produces a silent NaN-weighted image; it fails
    or succeeds exactly as legacy does."""
    t = _tensor()
    depth = np.full((N, N), np.float32(_z(0.3)), np.float32)
    depth[10, 10] = np.nan
    mask = np.zeros((N, N), bool)
    outcomes = []
    for kw in ({}, {"back_blend": "tent"}):
        try:
            _, lin = cv.render(_IMG, t, depth_m=depth, front_focus=True, front_mask=mask,
                               on_progress=lambda m: None, **kw)
            outcomes.append(("ok", bool(np.isfinite(np.asarray(lin)).all())))
        except Exception as e:  # noqa: BLE001 - the type is what is compared
            outcomes.append((type(e).__name__, None))
    assert outcomes[0] == outcomes[1], outcomes
    if outcomes[1][0] == "ok":
        assert outcomes[1][1], "tent produced a non-finite image silently"


@pytest.mark.parametrize("kw", [
    dict(front_focus=False),
    pytest.param(dict(occlusion_compositing="on"), marks=pytest.mark.slow),
])
def test_render_legacy_keyword_byte_identity_off_the_default_path(kw):
    """Legacy switch byte identity on the folded and occlusion-ON paths too."""
    t = _tensor()
    dd = np.linspace(-0.6, 1.3, N)[None, :] + 0.0 * np.arange(N)[:, None]
    depth = _z(dd).astype(np.float32)
    mask = dd < 0
    base = dict(depth_m=depth, front_focus=True, front_mask=mask)
    base.update(kw)
    if base["front_focus"] is False:
        base.pop("front_mask")
        base["depth_m"] = _z(np.abs(dd)).astype(np.float32)

    def run(**extra):
        msgs: list[str] = []
        u8, lin = cv.render(_IMG, t, on_progress=msgs.append, **base, **extra)
        return np.asarray(u8), np.asarray(lin), msgs

    ua, a, ma = run()
    ub, b, mb = run(back_blend="legacy", box_parity="legacy")
    uc, c, mc = run(back_blend="tent")
    assert a.tobytes() == b.tobytes() and ua.tobytes() == ub.tobytes() and ma == mb
    assert c.tobytes() != a.tobytes()
    assert np.isfinite(c).all()


def test_render_options_defaults_are_legacy():
    import dataclasses

    f = {x.name: x.default for x in dataclasses.fields(RenderOptions)}
    assert f["back_blend"] == "tent" and f["box_parity"] == "odd"   # s37 REPIN flip (R15.1); render() keeps legacy
    assert f["wedge_blend"] == "linear"                             # s44; render() keeps legacy


@pytest.mark.slow
def test_render_tracemalloc_peak_tent_not_above_legacy():
    """Memory: the guard estimate never sees the switch, so the measured
    peak under tent must not exceed legacy's on the same ramp scene (front
    and back present)."""
    n = 96
    t = _tensor()
    t["corpus_ref_long_edge"] = np.int64(n)
    img = np.random.default_rng(3).uniform(0.2, 0.6, (n, n, 3)).astype(np.float32)
    dd = np.linspace(-1.0, 1.3, n)[None, :] + 0.0 * np.arange(n)[:, None]
    depth = _z(dd).astype(np.float32)
    mask = dd < 0

    def peak(**kw):
        tracemalloc.start()
        cv.render(img, t, depth_m=depth, front_focus=True, front_mask=mask,
                  on_progress=lambda m: None, **kw)
        p = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        return p

    peak()  # warm caches/imports
    pl = peak()
    pt = peak(back_blend="tent")
    assert pt <= pl * 1.02 + 65536, f"tent peak {pt} > legacy {pl}"


# ---------------------------------------------------------------------------
# in-file mutants: the weight tests must discriminate
# ---------------------------------------------------------------------------

def _metre_tent_back(depth_m, od):
    """Mutant: linear hats in METRES (looks smooth, wrong closed form)."""
    z = np.clip(np.asarray(depth_m, dtype=np.float64), od[0], od[-1])
    eye = np.eye(len(od))
    return np.stack([np.interp(z, od, eye[k]) for k in range(len(od))]).astype(np.float32)


_TENT_BACK = cv.compute_slab_weights_tent


def _swapped_side_back(depth_m, od):
    """Mutant: the tents of nodes 0 and 1 swapped (a swapped tent side)."""
    w = _TENT_BACK(depth_m, od)
    return w[[1, 0] + list(range(2, len(od)))]


@pytest.mark.parametrize("mutant", ["legacy_back", "legacy_front", "metre_back", "swapped"])
def test_first_moment_check_catches_mutants(monkeypatch, mutant):
    if mutant == "legacy_back":
        monkeypatch.setattr(cv, "compute_slab_weights_tent", cv.compute_slab_weights)
    elif mutant == "legacy_front":
        monkeypatch.setattr(fr, "TentFrontPartition", fr.FrontPartition)
    elif mutant == "metre_back":
        monkeypatch.setattr(cv, "compute_slab_weights_tent", _metre_tent_back)
    else:
        monkeypatch.setattr(cv, "compute_slab_weights_tent", _swapped_side_back)
    dd = np.linspace(-2.0, 1.37, 20001)
    nodes, W = _signed_partition(dd)
    m1 = (W * nodes[:, None]).sum(axis=0)
    assert np.abs(m1 - dd).max() > 1e-2, f"mutant {mutant} not caught"


def test_occlusion_on_argmax_is_a_bracketing_node_and_tie_picks_nearer():
    """_layered_composite takes argmax(slab_w): under tent it must only ever
    pick one of the two bracketing nodes, and an exact tie the nearer one."""
    n = 1.0 / V3_OD[0] - 1.0 / V3_OD
    rng = np.random.default_rng(17)
    x = rng.uniform(0.0, n[-1], 20000)
    z = _z(x).astype(np.float32)[None, :]
    w = cv.compute_slab_weights_tent(z, V3_OD)[:, 0, :]
    am = np.argmax(w, axis=0)
    xz = 1.0 / FOCUS - 1.0 / z[0].astype(np.float64)
    k = np.clip(np.searchsorted(n, xz, side="right") - 1, 0, len(n) - 2)
    assert np.all((am == k) | (am == k + 1))
    # nearest node wins away from the midpoint
    mid = 0.5 * (n[k] + n[k + 1])
    far = np.abs(xz - mid) > 1e-4 * (n[k + 1] - n[k])
    assert np.all(am[far] == np.where(xz[far] < mid[far], k[far], k[far] + 1))
    # exact tie in float64 weights: numpy's first maximum = the nearer node
    tie = np.zeros((3, 1, 1), np.float32)
    tie[1] = tie[2] = 0.5
    assert int(np.argmax(tie, axis=0)[0, 0]) == 1


def test_render_v1_under_tent_follows_o4a(sharp_ref, floor):
    """v1 (no front block, schema 1.0) under tent: the same back tent and
    0.10 D knee as v2, never silently legacy."""
    t = _tensor(od=V2_OD, v3=False)
    t.pop("front")
    t["schema_version"] = "1.0"
    n1 = 1.0 / FOCUS - 1.0 / V2_OD[1]
    w0 = 1.0 - 0.2 / n1
    depth = np.full((N, N), np.float32(_z(0.2)), np.float32)
    _, lin = cv.render(_IMG, t, depth_m=depth, back_blend="tent", on_progress=lambda m: None)
    s = _sharp(np.asarray(lin, dtype=np.float64), sharp_ref)
    assert s == pytest.approx(w0 + (1 - w0) * floor, abs=0.01)
    _, lin_l = cv.render(_IMG, t, depth_m=depth, on_progress=lambda m: None)
    assert _sharp(np.asarray(lin_l, dtype=np.float64), sharp_ref) - s > 0.3
