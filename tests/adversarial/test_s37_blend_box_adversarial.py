"""s37 Tier B adversarial lens L2 "box" (locked-spec-s37-blend.md §2.2, §5 L2).

Attacks ``box_parity="odd"`` (R7, Q-C1 ``trans``): even zoomed sides anywhere
(back or front block, every node, every real long edge), a rule that
re-introduces the -0.5 px bias or the F1 seam (on synthetic CENTRED kernels
only; real-kernel bias and the hard-disc wedge residual are P9 / report-only),
the block-order trap (a common box before the resample), the S2 exact delta at
ps < 0.95, ``is_delta`` re-derived from zoomed content, a point-like traced
kernel skipping the wedges or the stamp, the front-bank row 0 losing its delta
branch, a silent legacy box on tiled/gpu, legacy byte identity, and field
dependence (12 bins, every node, 8 wedges, ``rot_deg`` unchanged, tails kept).

Note on "pad before renorm": zero padding commutes with an L1 renorm, so a
literal pad-then-renorm mutant is invisible by construction. The mutants that
DO change the result are (a) padding the raw kernel to a common box before the
resample and (b) resampling into an even side and padding to odd afterwards
(the legacy box). Both are attacked here (render-level per-block geometry and
values; the centroid-mapping test).

Self-contained: synthetic tensors built in the test, nothing under ``runs/``,
no other checkout. Bytes are only compared between same-shape reference
renders/builds in one process.
"""
from __future__ import annotations

import contextlib
import io
import itertools

import numpy as np
import pytest
import scipy.ndimage
from scipy.ndimage import affine_transform

from summicron.psf_model import ray_kernel as rk
from summicron.render import convolve as cv
from tests.fixtures import front_expect as fe
from tests.fixtures.synthetic_tensor_v2 import FRONT_DIOPTERS

FOCUS = 0.7
REF = 5712                      # corpus_ref_long_edge of the shipped tensors
REAL_BOXES = (183, 243, 251)    # back box, lens 50 front, lens 35 front


# ---------------------------------------------------------------------------
# independent helpers (never the code under test)
# ---------------------------------------------------------------------------

def _gauss(box, sig=None, dy=0.0, dx=0.0):
    r = np.arange(box) - (box - 1) / 2.0
    sig = box / 12.0 if sig is None else sig
    g = np.exp(-((r[:, None] - dy) ** 2 + (r[None, :] - dx) ** 2) / (2 * sig * sig))
    return (g / g.sum()).astype(np.float32)


def _K(N, ps):
    """The renderer's documented job-pitch side (odd, floor 3)."""
    return max(3, int(round(N * ps)) | 1)


def _centroid(k):
    c = (np.asarray(k.shape) - 1) / 2.0
    ys, xs = np.indices(k.shape)
    s = float(k.sum())
    return float((ys * k).sum() / s - c[0]), float((xs * k).sum() / s - c[1])


def _closed_form_even(kb, ps):
    """Resample (centre to centre, s = (Z-1)/(N-1)) -> clip -> L1 renorm, K = Z + 1."""
    N = kb.shape[0]
    Z = int(round(N * ps))
    K = Z + 1
    s = (Z - 1) / (N - 1)
    out = affine_transform(
        np.asarray(kb, np.float32), [1.0 / s, 1.0 / s],
        offset=(N - 1) / 2.0 - ((K - 1) / 2.0) / s,
        output_shape=(K, K), order=3, mode="constant", cval=0.0).astype(np.float32)
    out = np.maximum(out, 0.0)
    return out / out.sum()


def _expect(raw, N, ps):
    """Independent expectation for one built kernel under odd."""
    K = _K(N, ps) if ps < 0.95 else N
    if ps >= 0.95:
        return np.asarray(raw, np.float32)
    if int(round(N * ps)) % 2 == 0 and not cv_strict(raw):
        return _closed_form_even(raw, ps)
    return fe.scaled_kernel(raw, K, ps, N)


def cv_strict(k):
    """Strict centred delta, rewritten (not the renderer's helper)."""
    k = np.asarray(k)
    nz = np.argwhere(k != 0)
    c = k.shape[0] // 2
    return len(nz) == 1 and tuple(nz[0]) == (c, c) and k[c, c] > 0


def _bank1(kernel):
    N = kernel.shape[-1]
    b = np.zeros((1, 2, N, N), np.float32)
    b[0, 0, N // 2, N // 2] = 1.0
    b[0, 1] = kernel
    return b


def _build(bank, ri, d, ps, parity=None, K=None):
    N = bank.shape[-1]
    kw = {} if parity is None else {"box_parity": parity}
    K = (_K(N, ps) if ps < 0.95 else N) if K is None else K
    return cv._build_basis_kernel(ri, d, True, np.arange(bank.shape[1], dtype=np.float64),
                                  bank, N, N, ps, K, **kw)


def _long_edges_for_every_z(N):
    """One real long edge (ps = L/5712) per distinct zoomed side Z of box N."""
    seen, out = set(), []
    for L in range(8, int(0.95 * REF)):
        Z = int(round(N * (L / REF)))
        if Z in seen:
            continue
        seen.add(Z)
        out.append(L)
    return out


# ---------------------------------------------------------------------------
# 1. every real long edge, every block box: odd side, == scaled_ksize, unbiased
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("N", REAL_BOXES)
def test_every_real_long_edge_gives_an_odd_unbiased_side(N):
    """Sweep EVERY distinct zoomed side Z >= 2 of the real boxes at real pixel
    scales (L / 5712): the odd side equals the renderer's scaled_ksize, the
    centred-Gaussian centroid stays within 0.05 px (R7 / ceiling) and L1 = 1.
    Legacy at every even Z >= 12 is the negative control (>= 0.5 px)."""
    g = _gauss(N)
    bank = _bank1(g)
    n_even = 0
    for L in _long_edges_for_every_z(N):
        ps = L / REF
        Z = int(round(N * ps))
        if Z < 2:
            continue                   # Z = 0 is a separate (xfail) finding
        odd = _build(bank, 0, 1, ps, "odd")
        assert odd.shape == (_K(N, ps),) * 2, (N, L, Z, odd.shape)
        assert odd.shape[0] % 2 == 1
        assert np.hypot(*_centroid(odd)) <= 0.05, (N, L, Z)
        assert abs(float(odd.sum()) - 1.0) < 1e-5 and float(odd.min()) >= 0.0
        if Z % 2 == 0 and Z >= 12:     # below ~12 px the Gaussian is sub-pixel
            n_even += 1
            leg = _build(bank, 0, 1, ps)
            assert np.hypot(*_centroid(leg)) >= 0.5, (N, L, Z)
    assert n_even >= 50


@pytest.mark.parametrize("N", REAL_BOXES)
@pytest.mark.parametrize("L", [1024, 2048, 2856, 4032])
def test_named_long_edges_incl_exact_half_rounding(N, L):
    """2856 / 5712 = 0.5 puts N * ps exactly on .5 (91.5, 121.5, 125.5): the
    builder's Z, its K = Z + 1 and the renderer's own ``max(3, round|1)``
    (convolve.render scaled_ksize and _front._front_plan front_scaled) must
    agree; an inconsistent rounding rule raises or mis-sizes here."""
    ps = L / REF
    k = _build(_bank1(_gauss(N)), 0, 1, ps, "odd")
    assert k.shape == (_K(N, ps),) * 2
    assert np.hypot(*_centroid(k)) <= 0.05


# ---------------------------------------------------------------------------
# 2. orientation and scale of the resample (kills flips, transposes, Z/N, K/N)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("N,Z", [(183, 66), (183, 92), (243, 122), (251, 90), (251, 126)])
@pytest.mark.parametrize("dy,dx", [(7.0, -11.0), (-13.0, 4.0)])
def test_offcentre_centroid_maps_by_exactly_s_per_axis(N, Z, dy, dx):
    """An off-centre (traced-like) blob: its centroid offset must map by
    s = (Z-1)/(N-1) on each axis separately (no -0.5 px, no flip, no
    transpose, not Z/N). Legacy at the same even Z is off by about -0.5 px."""
    ps = Z / N
    kb = _gauss(N, sig=N / 14.0, dy=dy, dx=dx)
    cy, cx = _centroid(kb)
    s = (Z - 1) / (N - 1)
    oy, ox = _centroid(_build(_bank1(kb), 0, 1, ps, "odd"))
    assert abs(oy - cy * s) <= 1e-3 and abs(ox - cx * s) <= 1e-3, (oy, ox, cy * s, cx * s)
    # a Z/N-scale rule reads 0.01-0.04 px off: s is pinned, not just "close"
    assert abs(oy - cy * ps) > 5e-3 or abs(ox - cx * ps) > 5e-3
    ly, lx = _centroid(_build(_bank1(kb), 0, 1, ps))
    assert min(abs(ly - cy * ps), abs(lx - cx * ps)) >= 0.4     # legacy keeps the bias


# ---------------------------------------------------------------------------
# 3. every (ri, node) of both blocks: own-box closed form, distinct, delta row 0
# ---------------------------------------------------------------------------

def _unique_bank(R, D, N, seed, delta_row0=True):
    rng = np.random.default_rng(seed)
    b = np.zeros((R, D, N, N), np.float32)
    for r in range(R):
        for d in range(D):
            if d == 0 and delta_row0:
                b[r, 0, N // 2, N // 2] = 1.0
                continue
            b[r, d] = _gauss(N, sig=N / (10.0 + 0.3 * d + 0.07 * r),
                             dy=rng.uniform(-6, 6), dx=rng.uniform(-6, 6))
    return b


@pytest.mark.parametrize("N,D,L", [(183, 11, 2048), (251, 13, 2048), (243, 13, 2856), (251, 13, 2856)])
def test_every_ri_node_matches_its_own_closed_form_and_stays_distinct(N, D, L):
    """Back (12 x 11, box 183) and front kf_all (12 x 13 = delta row + 12 nodes,
    boxes 243/251): each built kernel under odd equals the closed form of its
    OWN raw slice (no common box, no re-use), node 0 is the exact centred delta
    at the job side, and no two (ri, node) kernels collapse to the same array
    (field dependence)."""
    R = 12
    ps = L / REF
    bank = _unique_bank(R, D, N, seed=N + L)
    K = _K(N, ps)
    built = {}
    for ri, d in itertools.product(range(R), range(D)):
        k = _build(bank, ri, d, ps, "odd")
        assert k.shape == (K, K) and K % 2 == 1
        if d == 0:
            assert np.array_equal(k, cv._make_delta(K))
            assert cv._basis_is_delta(bank, ri, 0, k, "odd") is True
            continue
        np.testing.assert_allclose(k, _expect(bank[ri, d], N, ps), rtol=0, atol=2e-7)
        assert cv._basis_is_delta(bank, ri, d, k, "odd") is False
        built[(ri, d)] = k
    keys = list(built)
    for a, b in itertools.combinations(keys, 2):
        assert not np.array_equal(built[a], built[b]), (a, b)


@pytest.mark.parametrize("N", (183, 251))
@pytest.mark.parametrize("ps", [0.95, 0.97, 1.0])
def test_native_and_near_native_scales_are_byte_identical_to_legacy(N, ps):
    """ps >= 0.95: no zoom under either value, every node, bytes equal."""
    bank = _unique_bank(2, 4, N, seed=3)
    for ri, d in itertools.product(range(2), range(4)):
        a = _build(bank, ri, d, ps)
        b = _build(bank, ri, d, ps, "odd")
        assert a.tobytes() == b.tobytes() and a.shape == (N, N)


def test_just_below_0p95_still_zooms_to_an_odd_side():
    """ps = 0.9499 on box 183: Z = 174 (even) -> K = 175 under odd; no
    off-by-one at the zoom threshold."""
    ps = 0.9499
    k = _build(_bank1(_gauss(183)), 0, 1, ps, "odd")
    assert k.shape == (175, 175) and np.hypot(*_centroid(k)) <= 0.05


def test_legacy_explicit_equals_implicit_every_node_even_and_odd_z():
    bank = _unique_bank(3, 4, 183, seed=9)
    for ps in (66 / 183, 91 / 183, 0.5, 1.0):
        for ri, d in itertools.product(range(3), range(4)):
            a = _build(bank, ri, d, ps)
            b = _build(bank, ri, d, ps, "legacy")
            assert a.tobytes() == b.tobytes()
            if ps < 0.95:
                K = _K(183, ps)
                want = fe.scaled_kernel(bank[ri, d], K, ps, 183)
                assert np.array_equal(a, want)


# ---------------------------------------------------------------------------
# 4. PSFs as-is: tails reach the output, nothing cropped
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("N,Z", [(183, 66), (251, 90), (243, 122)])
def test_tails_at_the_box_edge_survive_the_odd_resample(N, Z):
    """A thin ring 2 px inside the raw box edge plus a core: the fraction of
    energy in the outer ring must survive the resample (within cubic error),
    so the odd rule never crops a tail (a resample into K - 2, or a centre
    crop, loses it)."""
    r = np.hypot(*(np.indices((N, N)) - (N - 1) / 2.0))
    edge = (N - 1) / 2.0 - 2.0
    kb = (np.exp(-r ** 2 / (2 * (N / 16) ** 2)) + 0.02 * (np.abs(r - edge) < 1.0)).astype(np.float32)
    kb /= kb.sum()
    frac_in = float(kb[r > 0.85 * (N - 1) / 2.0].sum())
    out = _build(_bank1(kb), 0, 1, Z / N, "odd")
    K = out.shape[0]
    ro = np.hypot(*(np.indices((K, K)) - (K - 1) / 2.0))
    frac_out = float(out[ro > 0.85 * (Z - 1) / 2.0].sum())
    assert frac_in > 0.01
    assert abs(frac_out / frac_in - 1.0) < 0.08, (frac_in, frac_out)


# ---------------------------------------------------------------------------
# 5. render level: per-block geometry (no common box), mixed parity, every
#    node and bin reached, is_delta only at node 0 of each bank, point-like
#    traced nodes take the wedges and the stamp
# ---------------------------------------------------------------------------

BOX_B, BOX_F = 15, 33
R, D = 12, 11
BACK_DD = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.0 / FOCUS - 1.0 / 20.0])
V3_OD = np.concatenate(([FOCUS], 1.0 / (1.0 / FOCUS - BACK_DD)))
FRONT_OD = 1.0 / (1.0 / FOCUS + np.asarray(FRONT_DIOPTERS, dtype=np.float64))
PLANT_BACK = 4          # back node whose kernels are point-like (peak/sum 0.8)
PLANT_FRONT = 3         # front node (kernels_front index) likewise -> kf_all index 4


def _pointlike(N):
    k = np.zeros((N, N), np.float32)
    c = N // 2
    k[c, c] = 0.8
    k[c, c + 1] = 0.12
    k[c - 1, c] = 0.08
    return k


def _tensor(ref, plant=True, centred=False):
    rng = np.random.default_rng(37)
    kb = np.zeros((R, D, BOX_B, BOX_B), np.float32)
    kb[:, 0, BOX_B // 2, BOX_B // 2] = 1.0
    nf = len(FRONT_DIOPTERS)
    kf = np.zeros((R, nf, BOX_F, BOX_F), np.float32)
    for r in range(R):
        for d in range(1, D):
            kb[r, d] = (_gauss(BOX_B, sig=BOX_B / 8.0) if centred else
                        _gauss(BOX_B, sig=1.0 + 0.15 * d + 0.02 * r,
                               dy=rng.uniform(-1.5, 1.5), dx=rng.uniform(-1.5, 1.5)))
        for j in range(nf):
            kf[r, j] = (_gauss(BOX_F, sig=BOX_F / 8.0) if centred else
                        _gauss(BOX_F, sig=1.8 + 0.3 * j + 0.04 * r,
                               dy=rng.uniform(-4, 4), dx=rng.uniform(-4, 4)))
    if plant:
        kb[:, PLANT_BACK] = _pointlike(BOX_B)
        kf[:, PLANT_FRONT] = _pointlike(BOX_F)
    ratios = np.linspace(0.0, 1.0, D)
    return {
        "kernels": kb,
        "radial_edges": np.linspace(0.0, 1.0, R + 1),
        "defocus_ratios": ratios,
        "object_distances_m": V3_OD.copy(),
        "corpus_ref_long_edge": np.int64(ref),
        "focus_distance_m": np.array(FOCUS),
        "schema_version": "2.0",
        "front": {
            "kernels": kf,
            "signed_diopters": np.asarray(FRONT_DIOPTERS, dtype=np.float64),
            "object_distances_m": FRONT_OD.copy(),
            "labels": rk.front_labels_from_back_curve(V3_OD, ratios, FOCUS, FRONT_DIOPTERS),
            "box": BOX_F,
        },
        "signed": {"back_diopters": BACK_DD.copy(), "focus_index": 10},
    }


def _ramp_scene(w=64, h=48):
    rng = np.random.default_rng(5)
    img = rng.uniform(0.2, 0.5, size=(h, w, 3)).astype(np.float32)
    img[::7, ::9] = 1.0                                    # bright points
    dd = np.linspace(2.05, -1.40, w)[None, :] + 0.0 * np.arange(h)[:, None]
    depth = (1.0 / np.maximum(1.0 / FOCUS + dd, 1.0 / 25.0)).astype(np.float32)
    return img, depth


def _render(t, img, depth, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        out, lin = cv.render(img, t, depth_m=depth, hdr_source="none", front_focus=True,
                             front_mask=depth < np.float32(FOCUS), **kw)
    return np.asarray(out), np.asarray(lin)


class _Spy:
    def __init__(self, monkeypatch):
        self.builds, self.flags, self.applies = [], [], []
        self.rot = 0
        self.stamp = 0
        real_b, real_d, real_a = cv._build_basis_kernel, cv._basis_is_delta, cv._apply_kernel
        real_rot, real_st = cv.ndimage_rotate, cv._bright_stamp
        sp = self

        def bb(ri, d, use_idx, dr, kernels, kH, kW, ps, K, **kw):
            out = real_b(ri, d, use_idx, dr, kernels, kH, kW, ps, K, **kw)
            sp.builds.append(dict(ri=int(ri), d=int(d), kH=int(kH), K=int(K), ps=float(ps),
                                  parity=kw.get("box_parity", "legacy"), shape=out.shape,
                                  raw=np.asarray(kernels[int(ri), int(d)]), out=out))
            return out

        def fd(kernels, ri, d_idx, kernel_base, box_parity):
            res = real_d(kernels, ri, d_idx, kernel_base, box_parity)
            sp.flags.append((int(kernels.shape[-1]), int(d_idx), int(ri), res))
            return res

        def ak(kernel_base, *a, **kw):
            r0, s0 = sp.rot, sp.stamp
            out = real_a(kernel_base, *a, **kw)
            sp.applies.append(dict(
                flag=kw.get("delta_flag"), K=kernel_base.shape[0],
                content=bool(kernel_base.max() > 0.5 * kernel_base.sum()),
                rot=sp.rot - r0, stamp=sp.stamp - s0, key=id(kernel_base)))
            return out

        def rot(*a, **kw):
            sp.rot += 1
            return real_rot(*a, **kw)

        def st(*a, **kw):
            sp.stamp += 1
            return real_st(*a, **kw)

        monkeypatch.setattr(cv, "_build_basis_kernel", bb)
        monkeypatch.setattr(cv, "_basis_is_delta", fd)
        monkeypatch.setattr(cv, "_apply_kernel", ak)
        monkeypatch.setattr(cv, "ndimage_rotate", rot)
        monkeypatch.setattr(cv, "_bright_stamp", st)
        monkeypatch.setattr(scipy.ndimage, "rotate", rot)     # the ON path imports it per call


@pytest.mark.slow   # ~3.5 s each on the dev machine
@pytest.mark.parametrize("ref,back_even,front_even", [
    (80, True, True),       # ps 0.8: back 12 even, front 26 even
    (79, True, False),      # ps 0.81: back 12 even, front 27 odd (lens 50 @ 2048 class)
])
@pytest.mark.parametrize("back_blend", ["legacy", "tent"])
def test_render_per_block_geometry_every_node_and_true_delta_only(
        monkeypatch, ref, back_even, front_even, back_blend):
    img, depth = _ramp_scene()
    t = _tensor(ref)
    ps = 64 / ref
    spy = _Spy(monkeypatch)
    _, lin = _render(t, img, depth, box_parity="odd", back_blend=back_blend)
    assert np.isfinite(lin).all()

    Kb, Kf = _K(BOX_B, ps), _K(BOX_F, ps)
    assert (int(round(BOX_B * ps)) % 2 == 0) is back_even
    assert (int(round(BOX_F * ps)) % 2 == 0) is front_even
    back = [b for b in spy.builds if b["kH"] == BOX_B]
    front = [b for b in spy.builds if b["kH"] == BOX_F]
    assert len(back) + len(front) == len(spy.builds)      # no common / foreign box
    assert {b["parity"] for b in spy.builds} == {"odd"}
    assert {(b["K"], b["shape"]) for b in back} == {(Kb, (Kb, Kb))}
    assert {(b["K"], b["shape"]) for b in front} == {(Kf, (Kf, Kf))}
    # every node of each block, every radial bin
    assert {b["d"] for b in back} >= set(range(1, D)), sorted({b["d"] for b in back})
    assert {b["d"] for b in front} >= set(range(1, len(FRONT_DIOPTERS) + 1)), \
        sorted({b["d"] for b in front})
    assert {b["ri"] for b in back} == set(range(R)) and {b["ri"] for b in front} == set(range(R))
    # values: each built kernel is its OWN raw slice through the odd rule
    for b in spy.builds:
        if cv_strict(b["raw"]):
            assert np.array_equal(b["out"], cv._make_delta(b["K"]))
        else:
            np.testing.assert_allclose(b["out"], _expect(b["raw"], b["kH"], b["ps"]),
                                       rtol=0, atol=2e-7)
    # is_delta: True exactly at node 0 of each bank (front row 0 = kf_all delta)
    assert spy.flags, "odd never consulted _basis_is_delta"
    for box, d, ri, res in spy.flags:
        assert res is (d == 0), (box, d, ri, res)
    assert {(box, d) for box, d, _, res in spy.flags if res} >= {(BOX_B, 0)}
    # point-like traced nodes: content test trips, flag says not a delta, so
    # they rotate through the wedges and take the stamp
    planted = [a for a in spy.applies if a["flag"] is False and a["content"]]
    assert planted, "no point-like traced kernel reached _apply_kernel"
    # (a unit whose wedge weights miss the slab support skips all work before
    # the rotation, legacy included, so 0 rotations alone is not a delta)
    assert all(a["stamp"] == a["rot"] for a in planted)      # stamp with every wedge
    for K in (Kb, Kf):
        assert any(a["rot"] > 0 for a in planted if a["K"] == K), K
    assert max(a["rot"] for a in planted) == 8
    assert all(a["rot"] == 0 for a in spy.applies if a["flag"] is True)


@pytest.mark.slow   # ~3.5 s each on the dev machine
def test_render_legacy_negative_control_point_like_nodes_take_the_delta_branch(monkeypatch):
    """Legacy: the same planted node trips the content test and takes the
    delta branch (0 rotations) -- proves the planted kernel is point-like."""
    img, depth = _ramp_scene()
    spy = _Spy(monkeypatch)
    _render(_tensor(80), img, depth)
    assert not spy.flags
    assert {b["parity"] for b in spy.builds} == {"legacy"}
    pts = [a for a in spy.applies if a["flag"] is None and a["content"]]
    assert pts and all(a["rot"] == 0 for a in pts)
    assert any(b["d"] == PLANT_BACK and b["kH"] == BOX_B for b in spy.builds)


@pytest.mark.slow   # ~3.5 s each on the dev machine
def test_occlusion_on_point_like_node_rotates_under_odd(monkeypatch):
    """ON path (_layered_composite): the flag comes from _basis_is_delta under
    odd; the planted back node must rotate (8 wedges somewhere), node 0 never."""
    img, depth = _ramp_scene()
    spy = _Spy(monkeypatch)
    _, lin = _render(_tensor(80), img, depth, box_parity="odd", occlusion_compositing="on")
    assert np.isfinite(lin).all()
    on_flags = [f for f in spy.flags if f[0] == BOX_B]
    assert on_flags and all(res is (d == 0) for _, d, _, res in on_flags)
    assert any(d == PLANT_BACK and res is False for _, d, _, res in on_flags)
    assert spy.rot > 0


# ---------------------------------------------------------------------------
# 6. F1 seam, a miniature of the gated recipe (not the gate itself)
# ---------------------------------------------------------------------------

def _seam(ref, node, parity, W=64, H=48, edge=24):
    t = _tensor(ref, plant=False, centred=True)
    img = np.empty((H, W, 3), np.float32)
    img[...] = np.array([0.30, 0.55, 0.20], np.float32)
    img[:, :edge] = np.array([0.85, 0.35, 0.65], np.float32)
    mask = np.zeros((H, W), bool)
    mask[:, :edge] = True
    depth = np.full((H, W), np.float32(FOCUS), np.float32)
    depth[mask] = np.float32(FRONT_OD[node])
    kw = {} if parity is None else {"box_parity": parity}
    with contextlib.redirect_stdout(io.StringIO()):
        _u, lin = cv.render(img, t, depth_m=depth, hdr_source="none", front_focus=True,
                            front_mask=mask, occlusion_compositing="off", **kw)
    lin = np.asarray(lin, np.float64)
    lin_in = cv.srgb_to_linear(img).astype(np.float64)
    pf = int(round(BOX_F * max(H, W) / ref)) // 2
    step = float(np.max(np.abs(lin_in[0, 0] - lin_in[0, -1])))
    cols = range(max(0, edge - pf), min(W, edge + pf))
    return max(float(np.max(np.ptp(lin[:, c], axis=0))) for c in cols) / step


@pytest.mark.parametrize("node", [1, 11])
def test_mini_f1_seam_gone_under_odd_and_present_under_legacy(node):
    """Centred Gaussians in every node, front half-plane over an in-focus
    field, even front side (33 -> 26 at ps 0.8). Odd must read <= 1e-5 (the
    seam_synth ceiling); legacy is the negative control (>= 1e-2)."""
    odd = _seam(80, node, "odd")
    leg = _seam(80, node, None)
    assert odd <= 1e-5, odd
    assert leg >= 1e-2, leg


def test_mini_f1_seam_odd_side_control():
    """Odd front side (33 -> 27): no seam under either value (the seam is the
    parity mechanism, not the wedges)."""
    assert _seam(79, 1, None) <= 1e-5
    assert _seam(79, 1, "odd") <= 1e-5


# ---------------------------------------------------------------------------
# 7. engines: odd is refused on tiled/gpu unconditionally (never a silent box)
# ---------------------------------------------------------------------------

# s37 C1 (DEP-C3): test_odd_refused_on_fast_engines_even_at_native_or_folded
# moved verbatim, split per engine, to tests/unit/test_s37_odd_engine_tiled.py
# and tests/unit/test_s37_odd_engine_gpu.py.


# ---------------------------------------------------------------------------
# 8. DEP-16 (fixed, R16.1): a zoomed side of 0 (tiny frames) renders under odd
# ---------------------------------------------------------------------------

def test_tiny_frame_renders_under_odd_wherever_legacy_renders():
    img = np.full((16, 24, 3), 0.4, np.float32)
    depth = np.full((16, 24), 3.0, np.float32)
    t = _tensor(24 * 40, plant=False)          # ps 0.025: back 15 -> Z 0, front 33 -> Z 1
    with contextlib.redirect_stdout(io.StringIO()):
        _u, leg = cv.render(img, t, depth_m=depth, hdr_source="none")
    assert np.isfinite(np.asarray(leg)).all()
    with contextlib.redirect_stdout(io.StringIO()):
        _u, odd = cv.render(img, t, depth_m=depth, hdr_source="none", box_parity="odd")
    assert np.isfinite(np.asarray(odd)).all()
