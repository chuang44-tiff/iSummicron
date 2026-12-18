"""s37 Tier C adversarial lens "engines" (locked-spec-s37-engines.md §5).

Attacks the tiled and gpu engines on the NEW path (v3 back grid, diopter
tents, ``box_parity="odd"``):

* tent weights per tile vs per frame: tile seams forced (``_tile_n``) through
  the focus contour (0 / +-0.05 D), a back tent midpoint and a front tent
  midpoint; a slab whose weight is tiny in one tile and full in another; a
  slab whose FRAME max is just under the 0.01 empty-slab skip;
* the first back node at 0.1 D (half delta, half node 1) with the exact
  accumulators bit-equal to the reference;
* ``slab_bank`` on the v3 grid: every node 0..10 reached, node 0 the only
  delta under odd, the planted point-like node 4 on the wedge path, kernel
  sha256 equal to a CAPTURE from the reference gather;
* odd sides through the tile schedule: an even zoomed side reaching the bank
  under odd shows up as a centroid bias (back 183 at 2048, front 251 at 2048,
  front 243 at ps 0.5) through the ENGINE front call; K / N / tile plan fixed;
* the E3 trap through the engine front calls (planted strict delta at a
  front row >= 1 takes wedges; row 0 stays the delta unit);
* field-edge lights at radial_frac > 0.9 and at tile corners;
* a short stress subset (ratio rule against the s37 float64 truth);
* cancel and progress lines;
* the memory-guard arguments are identical across the four switch
  combinations and the engines;
* a silent fallback (engine entry point swapped for the reference gather) is
  caught by the detector, and the real engines never enter the reference;
* an engine that drops ``box_parity`` on ONE path (back, V2b, front
  colour/coverage, front inpaint) or drops the node (``bank_node``) fails the
  tolerance at ps 0.5 (2856 geometry) and at 2048;
* the tiny-frame odd error (DEP-16, open) is the same ValueError on all
  three engines, mirrored per engine as a strict xfail.

Tolerances only (never bit-identity across FFT tile sizes). Self-contained:
synthetic tensors from ``tests/fixtures/s37_truth.py`` (read-only), nothing
under ``runs/``. gpu cases carry the ``gpu`` marker and the ``_need_gpu``
guard (fail under ``ISUMMICRON_REQUIRE_GPU=1``, skip otherwise).
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import os
import threading
import warnings

import numpy as np
import pytest

from summicron.render import _engine_tiled as et
from summicron.render import _front as front_mod
from summicron.render import _tile_schedule as ts
from summicron.render import convolve as cv
from summicron.render.api import CancelledError
from tests.fixtures import s37_truth as T
from tests.fixtures import tolerance

_REQUIRE_GPU = os.environ.get("ISUMMICRON_REQUIRE_GPU") == "1"
FOCUS = T.FOCUS
BACK_DD = np.asarray(T.BACK_DD, dtype=np.float64)
NODES_B = np.concatenate(([0.0], BACK_DD))           # diopters behind focus, node d
FD = np.asarray(T.rk_front_diopters(), dtype=np.float64)
H, W = 48, 64
BOX_B, BOX_F = 33, 49                                  # T.tiny_v3_tensor boxes
PS_2856 = 0.5                                          # 2856 / 5712
PS_2048 = T.PS_2048
ENGINES = ["tiled", pytest.param("gpu", marks=pytest.mark.gpu)]
NEW = dict(back_blend="tent", box_parity="odd")


def _need_gpu():
    from summicron.render import _engine_gpu
    reason = _engine_gpu.availability()
    if reason is not None:
        if _REQUIRE_GPU:
            pytest.fail("ISUMMICRON_REQUIRE_GPU=1 but the gpu engine is "
                        f"unavailable: {reason}")
        pytest.skip(f"gpu engine unavailable on this machine: {reason}")


def _need(engine):
    if engine == "gpu":
        _need_gpu()


def _eng_mod(engine):
    if engine == "gpu":
        from summicron.render import _engine_gpu as eg   # lazy: mlx optional
        return eg
    return et


def _gather_name(engine):
    return "gpu_layered_gather" if engine == "gpu" else "tiled_layered_gather"


def _front_name(engine):
    return "gpu_front_call" if engine == "gpu" else "tiled_front_call"


def _node_kw(engine):
    """The node keyword of the engine GATHER. Spec §2.2 names it ``bank_node``
    on both; C3 used ``_bank_node`` on gpu (E6 signature test). Reported, not
    pinned here."""
    return "_bank_node" if engine == "gpu" else "bank_node"


def _tier(engine):
    return "C" if engine == "gpu" else "B"


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _z(s):
    """Depth (m) of signed diopter offset ``s`` (front positive)."""
    return 1.0 / (1.0 / FOCUS + np.asarray(s, dtype=np.float64))


def _noise(h=H, w=W, seed=11):
    return np.random.default_rng(seed).uniform(0.15, 0.5, (h, w, 3)).astype(np.float32)


def _tensor(plant_front_delta=None, centred=False):
    t = T.tiny_v3_tensor()
    t = dict(t)
    t["front"] = dict(t["front"])
    if plant_front_delta is not None:
        kf = np.array(t["front"]["kernels"], copy=True)
        kf[:, plant_front_delta] = 0.0
        kf[:, plant_front_delta, BOX_F // 2, BOX_F // 2] = 1.0
        t["front"]["kernels"] = kf
    return t


def _kw(img, depth, ps, *, gain=2.0, thresh=0.5, odd=True, tent=True, tensor=None):
    t = _tensor() if tensor is None else tensor
    K = T.scaled_k(BOX_B, ps)
    if odd:
        assert T.even_z(BOX_B, ps), "the case must exercise an EVEN zoomed back side"
    return T.gather_kw(img, depth, tensor=t, K=K, ps=ps, gain=gain, thresh=thresh,
                       tent=tent, odd=odd)


def _run(engine, kw, **extra):
    _need(engine)
    if engine == "gpu":
        _eng_mod("gpu")
    return T.run_engine_gather(engine, kw, **extra)


def _total(o5):
    return (np.asarray(o5[0], np.float64) + np.asarray(o5[1], np.float64)).astype(np.float32)


def _assert_close(ref5, got5, engine, what, centers=()):
    res = tolerance.evaluate(_total(ref5), _total(got5), tier=_tier(engine))
    loc = tolerance.local_max_e(_total(ref5), _total(got5), list(centers)) if centers else []
    assert res["ok"], f"{engine} {what}: {tolerance.summary(res)} local_max_e={loc}"
    # the exact accumulators are bit-equal (s33 assert_stress rule)
    for i, nm in ((2, "weight_sum"), (3, "delta_weight_sum"), (4, "acc_alpha")):
        assert np.array_equal(np.asarray(ref5[i]), np.asarray(got5[i])), f"{engine} {what}: {nm}"
    return res


# ---------------------------------------------------------------------------
# 1. tile seams through the transition region; lights at tile corners and at
#    radial_frac > 0.9 (fast, gather level)
# ---------------------------------------------------------------------------

def _seam_scene(Tt):
    """Signed-diopter map whose tile-seam columns / rows straddle the focus
    contour, a back tent midpoint, a back node and a front tent midpoint;
    1.0 lights at every tile corner and at the 4 frame corners (rf ~ 0.97)."""
    s = np.linspace(0.35, -0.55, W)[None, :].repeat(H, 0)
    pairs = [(0.05, -0.05), (-0.15, -0.15), (0.0, -0.1), (0.15, 0.15),
             (-0.25, -0.35), (0.0, 0.0), (-0.45, -0.55)]
    for k, (a, b) in enumerate(pairs, start=1):
        x = k * Tt
        if x < W:
            s[:, x - 1], s[:, x] = a, b
    for k, (a, b) in enumerate([(0.05, -0.05), (-0.15, -0.05), (0.0, 0.0), (0.15, -0.15)], start=1):
        y = k * Tt
        if y < H:
            s[y - 1, :], s[y, :] = a, b
    s = np.maximum(s, -float(BACK_DD[-1]))
    img = _noise()
    centers = []
    for y in range(Tt, H, Tt):
        for x in range(Tt, W, Tt):
            img[y - 1:y + 1, x - 1:x + 1] = 1.0
            centers.append((y, x))
    for (y, x) in ((1, 1), (1, W - 2), (H - 2, 1), (H - 2, W - 2)):
        img[y - 1:y + 2, x - 1:x + 2] = 1.0
        centers.append((y, x))
    return img, _z(s).astype(np.float32), s, centers


@pytest.mark.parametrize("ps", [PS_2856, PS_2048], ids=["ps0.5", "ps2048"])
@pytest.mark.parametrize("engine", ENGINES)
def test_tile_seams_through_focus_and_tent_midpoints(engine, ps):
    _need(engine)
    K = T.scaled_k(BOX_B, ps)
    n_small = K + 7
    Tt = n_small - K + 1
    img, depth, s, centers = _seam_scene(Tt)
    # the field-edge lights really sit at radial_frac > 0.9
    cy, cx = (H - 1) / 2.0, (W - 1) / 2.0
    rf = [np.hypot(y - cy, x - cx) / np.hypot(cy, cx) for (y, x) in centers[-4:]]
    assert min(rf) > 0.9, rf
    # the seams carry both front and back pixels and the focus delta
    assert (s > 0).any() and (s < 0).any() and (s == 0).any()
    kw = _kw(img, depth, ps)
    ref5, ref_lines = _run("reference", kw)
    small5, _ = _run(engine, kw, _tile_n=n_small)
    dflt5, eng_lines = _run(engine, kw)
    _assert_close(ref5, small5, engine, f"tile_n={n_small} seams", centers)
    _assert_close(ref5, dflt5, engine, "default tile", centers)
    # tile size changes only FFT round-off: tolerance between the two engine runs
    res = tolerance.evaluate(_total(dflt5), _total(small5), tier=_tier(engine))
    assert res["ok"], tolerance.summary(res)
    assert eng_lines == ref_lines


def _skip_scene(kind):
    """(a) node 6 at weight 0.005 inside tile (0, 0) only and at full weight
    in the right half: per-frame skip keeps it, a per-tile skip would drop the
    tile-(0,0) sliver. (b) node 8 at weight 0.009 everywhere it appears (FRAME
    max under 0.01): the reference skips it; the engine must too."""
    s = np.linspace(0.2, -0.75, W)[None, :].repeat(H, 0)
    if kind == "per_tile":
        n5, n6 = NODES_B[5], NODES_B[6]
        s[:8, :8] = -(n5 + 0.005 * (n6 - n5))
        s[:, 40:] = -n6
        node, lo, hi = 6, 0.004, 0.006
    else:
        n7, n8 = NODES_B[7], NODES_B[8]
        s[:, 44:] = -(n7 + 0.009 * (n8 - n7))
        node, lo, hi = 8, 0.0085, 0.0095
    img = _noise(seed=3)
    img[4:7, 4:7] = 1.0
    img[20:23, 50:53] = 1.0
    return img, _z(s).astype(np.float32), node, lo, hi


@pytest.mark.parametrize("kind", ["per_tile", "frame_under_skip"])
@pytest.mark.parametrize("engine", ENGINES)
def test_tent_weight_skips_are_per_frame_not_per_tile(engine, kind):
    _need(engine)
    img, depth, node, lo, hi = _skip_scene(kind)
    kw = _kw(img, depth, PS_2856)
    sw = kw["slab_w"]
    if kind == "per_tile":
        assert lo < float(sw[node, :8, :8].max()) < hi
        assert float(sw[node].max()) > 0.99
    else:
        assert lo < float(sw[node].max()) < hi < cv._EMPTY_SKIP_THRESH
    K = kw["scaled_ksize"]
    ref5, _ = _run("reference", kw)
    for n in (K + 7, None):
        got5, _ = _run(engine, kw, **({"_tile_n": n} if n else {}))
        _assert_close(ref5, got5, engine, f"{kind} tile_n={n}")


@pytest.mark.parametrize("engine", ENGINES)
def test_first_back_node_half_delta_half_node1(engine):
    """Every pixel 0.05 D behind focus: tent = 0.5 on the focus delta and 0.5
    on the first traced node (0.1 D)."""
    img = _noise(seed=4)
    img[10:13, 10:13] = 1.0
    img[40:43, 55:58] = 1.0
    depth = np.full((H, W), _z(-0.05), np.float32)
    kw = _kw(img, depth, PS_2856)
    sw = kw["slab_w"]
    assert np.allclose(sw[0], 0.5, atol=1e-5) and np.allclose(sw[1], 0.5, atol=1e-5)
    _need(engine)
    ref5, _ = _run("reference", kw)
    got5, _ = _run(engine, kw, _tile_n=kw["scaled_ksize"] + 7)
    _assert_close(ref5, got5, engine, "0.05 D behind focus")


# ---------------------------------------------------------------------------
# 2. slab_bank on the v3 grid vs a CAPTURE from the reference gather
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def _capture_reference(rec):
    """Spy the REFERENCE kernel pipeline: key (node, ri, a | 'delta') ->
    {(sha(kernel), sha(stamped) | None)}."""
    cur: dict = {}
    real_b, real_a = cv._build_basis_kernel, cv._apply_kernel
    real_r, real_s = cv.ndimage_rotate, cv._bright_stamp

    def b(*a, **k):
        cur.update(ri=int(a[0]), node=int(a[1]))
        return real_b(*a, **k)

    def ap(kernel_base, *a, delta_flag=None, **k):
        flag = (bool(delta_flag) if delta_flag is not None
                else bool(kernel_base.max() > 0.5 * kernel_base.sum()))
        if flag:
            rec.setdefault((cur["node"], cur["ri"], "delta"), set()).add((_sha(kernel_base), None))
        return real_a(kernel_base, *a, delta_flag=delta_flag, **k)

    def rot(x, rot_deg, *a, **k):
        cur["a"] = int(round((-rot_deg - 90.0) / 45.0 + cv.N_ANG / 2 - 0.5))
        return real_r(x, rot_deg, *a, **k)

    def stamp(rotated, gain):
        out = real_s(rotated, gain)
        rec.setdefault((cur["node"], cur["ri"], cur["a"]), set()).add((_sha(rotated), _sha(out)))
        return out

    cv._build_basis_kernel, cv._apply_kernel = b, ap
    cv.ndimage_rotate, cv._bright_stamp = rot, stamp
    try:
        yield rec
    finally:
        cv._build_basis_kernel, cv._apply_kernel = real_b, real_a
        cv.ndimage_rotate, cv._bright_stamp = real_r, real_s


@contextlib.contextmanager
def _capture_bank(rec, unbanked):
    real = ts.slab_bank

    def sb(d, **kw):
        units = real(d, **kw)
        bn = kw.get("bank_node")
        node = int(d if bn is None else bn)
        for u in units:
            key = (node, u.ri, "delta" if u.a is None else u.a)
            if not u.bank:
                unbanked.add(key)
                continue
            rec.setdefault(key, set()).add(
                (_sha(u.kernel), None if u.a is None else _sha(u.kernel_bright)))
        return units

    ts.slab_bank = sb
    try:
        yield rec
    finally:
        ts.slab_bank = real


def _full_range_scene():
    s = np.linspace(0.0, -float(BACK_DD[-1]), W)[None, :].repeat(H, 0)
    img = _noise(seed=8)
    img[5:8, 3:6] = 1.0
    img[38:41, 58:61] = 1.0
    return img, _z(s).astype(np.float32)


@pytest.mark.parametrize("ps", [PS_2856, PS_2048], ids=["ps0.5", "ps2048"])
@pytest.mark.parametrize("parity", ["odd", "legacy"])
@pytest.mark.parametrize("engine", ENGINES)
def test_bank_sha_every_v3_node_vs_reference_capture(engine, parity, ps):
    _need(engine)
    img, depth = _full_range_scene()
    kw = _kw(img, depth, ps, odd=(parity == "odd"))
    if parity == "legacy":
        assert "box_parity" not in kw
    # every node 0..10 carries weight >= 0.5 somewhere (the far node too)
    assert all(float(kw["slab_w"][d].max()) >= 0.5 for d in range(11))
    ref_rec: dict = {}
    with _capture_reference(ref_rec):
        _run("reference", kw)
    _need(engine)
    eng_rec: dict = {}
    unb: set = set()
    with _capture_bank(eng_rec, unb):
        _run(engine, kw)
    for rec in (ref_rec, eng_rec):
        for key, v in rec.items():
            assert len(v) == 1, (key, v)
    for key, v in eng_rec.items():
        assert key in ref_rec, f"{engine} banked {key}; the reference never built it"
        assert v == ref_rec[key], f"{engine} kernel sha differs from the reference at {key}"
    for key in set(ref_rec) - set(eng_rec):
        assert key in unb, f"reference built {key}; {engine} neither banked it nor flagged it empty"
    nodes = {k[0] for k in eng_rec}
    assert nodes == set(range(11)), sorted(nodes)
    assert {k[1] for k in eng_rec} == set(range(12))
    assert {k[2] for k in eng_rec if k[2] != "delta"} == set(range(cv.N_ANG))
    deltas = {k[0] for k in eng_rec if k[2] == "delta"}
    if parity == "odd":
        # R10.4: only node 0 (the strict centred delta) is a delta unit; the
        # planted point-like node 4 and the first traced node 1 take wedges
        assert deltas == {0}, sorted(deltas)
        assert {k[0] for k in eng_rec if k[2] != "delta"} == set(range(1, 11))
    else:
        assert 0 in deltas, sorted(deltas)                  # legacy content test (control)


def test_slab_bank_unit_order_on_the_v3_grid():
    """Units in reference order (ri ascending, then a ascending) for every
    node; node 0 one delta unit per ri; K-square kernels; odd only."""
    t = _tensor()
    ps = PS_2856
    K = T.scaled_k(BOX_B, ps)
    flags = np.ones((12, cv.N_ANG + 1), bool)
    gri = np.ones(12, np.float32)
    gria = np.ones((12, cv.N_ANG), np.float32)
    for d in range(11):
        units = ts.slab_bank(d, nr=12, kernels=t["kernels"], defocus_ratios=t["defocus_ratios"],
                             kH=BOX_B, kW=BOX_B, pix_scale=ps, scaled_ksize=K,
                             bright_stamp_gain=2.0, gmax_ri=gri, gmax_ria=gria,
                             bank_flags=flags, box_parity="odd")
        order = [(u.ri, -1 if u.a is None else u.a) for u in units]
        assert order == sorted(order), d
        if d == 0:
            assert order == [(ri, -1) for ri in range(12)]
        else:
            assert order == [(ri, a) for ri in range(12) for a in range(cv.N_ANG)], d
        for u in units:
            assert u.kernel.shape == (K, K) and K % 2 == 1


# ---------------------------------------------------------------------------
# 3. odd sides through the engine: no even zoomed side reaches the bank
# ---------------------------------------------------------------------------

def _centred_gauss(box, sig):
    r = np.arange(box) - (box - 1) / 2.0
    g = np.exp(-(r[:, None] ** 2 + r[None, :] ** 2) / (2 * sig * sig))
    return (g / g.sum()).astype(np.float32)


def _front_call_kwargs(kf_all, ps, n=40):
    box = kf_all.shape[-1]
    K = T.scaled_k(box, ps)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    c = (n - 1) / 2.0
    rad = np.hypot(yy - c, xx - c)
    rf = (rad / rad.max()).astype(np.float32)
    th = np.arctan2(yy - c, xx - c)
    wedge = np.clip(((th + np.pi) // (np.pi / cv.N_ANG)).astype(np.int64), 0, cv.N_ANG - 1)
    edges = np.array([0.0, 0.15076] + [np.sqrt(k / 11.0) for k in range(1, 12)])
    rc = 0.5 * (edges[:-1] + edges[1:])
    z = np.zeros((n + K - 1, n + K - 1, 3), np.float32)
    z[K // 2 + 5:K // 2 + 30, K // 2 + 8:K // 2 + 33] = 0.5
    return dict(kind="colour", img_diffuse_pad=z, img_bright_pad=z, img_full_pad=z,
                region=np.ones((n, n), bool), radial_frac_map=rf, r_centers=rc,
                wedge_idx=wedge, front_scaled=K, front_pad=K // 2, pix_scale=ps, H=n, W=n,
                bright_stamp_gain=2.0)


def _centroid_bias(k):
    c = (np.asarray(k.shape) - 1) / 2.0
    ys, xs = np.indices(k.shape)
    s = float(k.sum())
    return float(np.hypot((ys * k).sum() / s - c[0], (xs * k).sum() / s - c[1]))


@pytest.mark.parametrize("box,ps", [(183, PS_2048), (251, PS_2048), (243, 0.5)],
                         ids=["back183@2048", "front251@2048", "front243@ps0.5"])
@pytest.mark.parametrize("engine", ENGINES)
def test_even_zoomed_side_never_reaches_the_engine_bank_under_odd(engine, box, ps):
    """A centred isotropic kernel through the ENGINE front call (Route A):
    under odd every banked unit is K-square, K odd, centroid within 0.05 px
    of centre (the ruled box-bias ceiling); under legacy the even side shows
    the half-pixel shift (negative control)."""
    _need(engine)
    assert T.even_z(box, ps)
    K = T.scaled_k(box, ps)
    kf = np.stack([np.stack([_centred_gauss(box, box / 10.0 + 0.3 * j) for j in range(3)])
                   for _ri in range(12)])
    mod = _eng_mod(engine)
    for parity, lo, hi in (("odd", 0.0, 0.05), ("legacy", 0.2, 10.0)):
        seen = []
        real = ts.slab_bank

        def spy(d, **k):
            units = real(d, **k)
            # snapshot at return: the engine frees u.kernel once it is transformed
            seen.extend((u.ri, u.a, u.kernel.shape, _centroid_bias(u.kernel))
                        for u in units if u.bank)
            return units

        ts.slab_bank = spy
        try:
            getattr(mod, _front_name(engine))(
                kf_all=kf, j=2, box_parity=parity, **_front_call_kwargs(kf, ps))
        finally:
            ts.slab_bank = real
        assert seen, parity
        for ri, a, shape, b in seen:
            assert shape == (K, K)
            assert lo <= b <= hi, f"{parity}: ri {ri} a {a} centroid bias {b:.4f} px"
    # geometry is parity-free: K, N and the tile plan
    N = ts.tile_n_for_ksize(K)
    assert ts.plan_tiles(H, W, K, N) == ts.plan_tiles(H, W, T.scaled_k(box, ps), N)


# ---------------------------------------------------------------------------
# 4. the E3 trap through the engine front calls
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("engine", ENGINES)
def test_planted_front_delta_takes_wedges_row0_stays_delta(engine):
    _need(engine)
    box, ps = 243, 0.5
    kf = np.stack([np.stack([_centred_gauss(box, box / 12.0 + 0.5 * j) for j in range(5)])
                   for _ri in range(12)])
    kf[:, 0] = 0.0
    kf[:, 0, box // 2, box // 2] = 1.0                 # row 0: the true delta (front focus row)
    kf[:, 3] = 0.0
    kf[:, 3, box // 2, box // 2] = 1.0                 # planted strict raw delta at row 3
    mod = _eng_mod(engine)
    for j, want_delta in ((3, False), (0, True), (2, False)):
        seen = []
        real = ts.slab_bank

        def spy(d, **k):
            u = real(d, **k)
            seen.append((dict(k), u))
            return u

        ts.slab_bank = spy
        try:
            getattr(mod, _front_name(engine))(
                kf_all=kf, j=j, box_parity="odd", **_front_call_kwargs(kf, ps))
        finally:
            ts.slab_bank = real
        assert len(seen) == 1
        k, units = seen[0]
        assert k.get("bank_node") == j and k.get("box_parity") == "odd"
        n_delta = sum(u.a is None for u in units)
        n_wedge = sum(u.a is not None for u in units)
        if want_delta:
            assert n_delta == 12 and n_wedge == 0, (j, n_delta, n_wedge)
        else:
            assert n_delta == 0 and n_wedge > 0, (j, n_delta, n_wedge)


# ---------------------------------------------------------------------------
# 5. stress subset (ratio rule vs the s37 float64 truth)
# ---------------------------------------------------------------------------

@pytest.mark.slow                       # ~1.2-1.6 s here at load ~5; ~3 s on CI
@pytest.mark.parametrize("row", ["l1g8_hdr16", "peak_hdr8"])
@pytest.mark.parametrize("engine", ENGINES)
def test_stress_subset_ratio_rule_with_forced_seams(engine, row):
    _need(engine)
    amp, gain = {"l1g8_hdr16": (16.0, 8.0), "peak_hdr8": (8.0, None)}[row]
    t = _tensor()
    img, depth, _m = T.tiny_scene()
    img = img.copy()
    img[img >= 0.999] = amp
    kw = _kw(img, depth, PS_2856, gain=gain, tensor=t)
    for n in (kw["scaled_ksize"] + 7, None):
        T.gather_row(engine, kw, f"{row} tile_n={n}", tile_n=n)


# ---------------------------------------------------------------------------
# 6. cancel and progress (gather level)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("engine", ENGINES)
def test_cancel_preset_and_mid_gather(engine):
    _need(engine)
    img, depth = _full_range_scene()
    kw = _kw(img, depth, PS_2856)
    ev = threading.Event()
    ev.set()
    with pytest.raises(CancelledError):
        _run(engine, kw, cancel=ev)
    ev2 = threading.Event()
    n = {"k": 0}

    def prog(line):
        n["k"] += 1
        if n["k"] >= 3:
            ev2.set()

    with pytest.raises(CancelledError):
        _run(engine, kw, cancel=ev2, on_progress=prog)


@pytest.mark.parametrize("engine", ENGINES)
def test_progress_lines_equal_reference_under_tent_odd(engine):
    _need(engine)
    img, depth = _full_range_scene()
    kw = _kw(img, depth, PS_2048)
    _r, ref_lines = _run("reference", kw)
    _g, eng_lines = _run(engine, kw)
    assert ref_lines and eng_lines == ref_lines


# ---------------------------------------------------------------------------
# 7. the memory guard estimate is identical across the switch combinations
# ---------------------------------------------------------------------------

class _Stop(Exception):
    pass


def _guard_calls(engine, back_blend, box_parity, monkeypatch):
    calls = []
    real = cv._memory_guard

    def g(*a, **k):
        k = dict(k)
        k.pop("on_progress", None)
        calls.append((a, tuple(sorted(k.items()))))
        real(*a, on_progress=None, **k)
        if len(calls) == 2:
            raise _Stop()

    monkeypatch.setattr(cv, "_memory_guard", g)
    t = _tensor()
    img, depth, mask = T.tiny_scene()
    with pytest.raises(_Stop), contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cv.render(img, t, depth_m=depth, front_focus=True, front_mask=mask, engine=engine,
                  back_blend=back_blend, box_parity=box_parity, hdr_source="none",
                  bright_thresh=0.5, bright_stamp_gain=2.0)
    monkeypatch.setattr(cv, "_memory_guard", real)
    return calls


@pytest.mark.parametrize("engine", ["reference", "tiled", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_memory_guard_args_identical_across_switches(engine, monkeypatch):
    _need(engine)
    base = None
    for bb in ("legacy", "tent"):
        for bp in ("legacy", "odd"):
            c = _guard_calls(engine, bb, bp, monkeypatch)
            assert len(c) == 2, "the front guard call (front pixels present) must run"
            if base is None:
                base = c
            assert c == base, (engine, bb, bp, c, base)
    if engine != "reference":
        assert base == _guard_calls("reference", "legacy", "legacy", monkeypatch)


# ---------------------------------------------------------------------------
# 8. no silent fallback (detector + mutant)
# ---------------------------------------------------------------------------

def _fallback_evidence(fn, ref_total):
    """Run ``fn()`` (an engine run) with spies on the reference entry points.
    Returns a list of reasons the run looks like the reference."""
    hits = {"gather": 0, "apply": 0, "executor": 0}
    real_g, real_a = cv._layered_gather_diffuse, cv._apply_kernel
    real_e = front_mod.reference_executor

    def g(**k):
        hits["gather"] += 1
        return real_g(**k)

    def a(*x, **k):
        hits["apply"] += 1
        return real_a(*x, **k)

    def e(*x, **k):
        hits["executor"] += 1
        return real_e(*x, **k)

    cv._layered_gather_diffuse, cv._apply_kernel = g, a
    front_mod.reference_executor = e
    try:
        total = fn()
    finally:
        cv._layered_gather_diffuse, cv._apply_kernel = real_g, real_a
        front_mod.reference_executor = real_e
    why = [f"{k} entered {v}x" for k, v in hits.items() if v]
    if np.asarray(total).tobytes() == np.asarray(ref_total).tobytes():
        why.append("output bit-identical to the reference")
    return why


@pytest.mark.parametrize("engine", ENGINES)
def test_engine_gather_never_falls_back_and_the_detector_catches_a_mutant(engine, monkeypatch):
    _need(engine)
    img, depth = _full_range_scene()
    kw = _kw(img, depth, PS_2856)
    ref5, _ = _run("reference", kw)
    ref_total = _total(ref5)
    why = _fallback_evidence(lambda: _total(_run(engine, kw)[0]), ref_total)
    assert why == [], why
    mod = _eng_mod(engine)

    def fake(**k):
        for x in ("threads", "_tile_n", "_skip_holes", "bank_node", "_bank_node",
                  "_tile_chunk", "_host_acc", "_cache_limit"):
            k.pop(x, None)
        k["fft_state"] = cv._build_image_fft_state(
            k["img_padded"], k["img_diffuse_padded"], k["img_bright_padded"], k["scaled_ksize"])
        return cv._layered_gather_diffuse(**k)

    monkeypatch.setattr(mod, _gather_name(engine), fake)
    why = _fallback_evidence(lambda: _total(_run(engine, kw)[0]), ref_total)
    assert "gather entered 1x" in why and "output bit-identical to the reference" in why, why


# ---------------------------------------------------------------------------
# 9. tiny frame (DEP-16, fixed R16.1): odd renders on all three engines
# ---------------------------------------------------------------------------

def _tiny_frame(engine, parity):
    img = np.full((16, 24, 3), 0.4, np.float32)
    depth = np.full((16, 24), 3.0, np.float32)
    t = _tensor()
    t["corpus_ref_long_edge"] = np.int64(2400)          # ps 0.01: back 33 -> Z 0, front 49 -> Z 0
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _u, lin = cv.render(img, t, depth_m=depth, hdr_source="none", engine=engine,
                            box_parity=parity)
    return np.asarray(lin)


@pytest.mark.parametrize("engine", ENGINES)
def test_tiny_frame_renders_under_odd_on_fast_engines(engine):
    _need(engine)
    assert np.isfinite(_tiny_frame(engine, "legacy")).all()
    assert np.isfinite(_tiny_frame(engine, "odd")).all()


@pytest.mark.parametrize("engine", ENGINES)
def test_tiny_frame_odd_renders_finite_and_agrees_with_the_reference(engine):
    """R16.1 (was: the K=1 ValueError identical on every engine). After the
    DEP-16 fix the reference, tiled and gpu all render the tiny frame finite
    under odd and agree within the engine tier ceilings."""
    _need(engine)
    ref = _tiny_frame("reference", "odd")
    got = _tiny_frame(engine, "odd")
    assert np.isfinite(ref).all() and np.isfinite(got).all()
    assert np.isfinite(_tiny_frame(engine, "legacy")).all()
    r = tolerance.evaluate(ref, got, tier=_tier(engine))
    assert r["ok"], r


# ---------------------------------------------------------------------------
# 10. render level (slow): one-path mutants at 2856 and 2048, no fallback,
#     forced seams, progress
# ---------------------------------------------------------------------------

_RCACHE: dict = {}


def _render_tensor(ps_name, plant=None):
    t = _tensor(plant_front_delta=plant)
    if ps_name == "ps2048":
        t = T.with_ps(t, H, W, PS_2048)
    ps = W / float(t["corpus_ref_long_edge"])
    assert T.even_z(BOX_B, ps) and T.even_z(BOX_F, ps), (ps_name, ps)
    return t


def _render(engine, t, img, depth, cancel=None, on_progress=None):
    lines: list[str] = []
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        o, lin = cv.render(img, t, depth_m=depth, front_focus=True,
                           front_mask=depth < np.float32(FOCUS - 1e-9), engine=engine,
                           hdr_source="none", bright_thresh=0.5, bright_stamp_gain=2.0,
                           cancel=cancel, on_progress=on_progress or lines.append, **NEW)
    return np.asarray(o), np.asarray(lin), lines


def _ref_render(ps_name, plant=None):
    key = (ps_name, plant)
    if key not in _RCACHE:
        img, depth, _m = T.tiny_scene()
        t = _render_tensor(ps_name, plant)
        _RCACHE[key] = (t, img, depth, _render("reference", t, img, depth))
    return _RCACHE[key]


def _rcheck(ref, got, engine):
    return tolerance.evaluate(ref[1], got[1], tier=_tier(engine), ref8=ref[0], test8=got[0])


def _mutant_render(engine, which, ps_name, monkeypatch):
    mod = _eng_mod(engine)
    plant = 4 if which == "bank_node" else None
    t, img, depth, ref = _ref_render(ps_name, plant)
    real_g = getattr(mod, _gather_name(engine))
    real_f = getattr(mod, _front_name(engine))
    st = {"back": 0, "front": 0, "kinds": set()}
    nk = _node_kw(engine)

    def g(**kw):
        is_front = int(kw["kernels"].shape[-1]) == BOX_F
        if not is_front:
            st["back"] += 1
            if (which == "back" and st["back"] == 1) or (which == "v2b" and st["back"] > 1):
                kw.pop("box_parity", None)
                kw.pop(nk, None)
        else:
            st["front"] += 1
            if which == "bank_node":
                assert nk in kw, f"the front call did not pass {nk}"
                kw.pop(nk, None)
        return real_g(**kw)

    def f(**kw):
        kind = kw.get("kind")
        st["kinds"].add(kind)
        if which == "front" and kind in ("colour", "coverage"):
            kw.pop("box_parity", None)
        if which == "inpaint" and kind in ("inpaint_colour", "inpaint_coverage"):
            kw.pop("box_parity", None)
        return real_f(**kw)

    monkeypatch.setattr(mod, _gather_name(engine), g)
    monkeypatch.setattr(mod, _front_name(engine), f)
    got = _render(engine, t, img, depth)
    monkeypatch.setattr(mod, _gather_name(engine), real_g)
    monkeypatch.setattr(mod, _front_name(engine), real_f)
    return ref, got, st


@pytest.mark.slow
@pytest.mark.parametrize("ps_name", ["ps0.5", "ps2048"])
@pytest.mark.parametrize("engine", ENGINES)
def test_unmutated_render_within_hard_ceilings(engine, ps_name):
    _need(engine)
    t, img, depth, ref = _ref_render(ps_name)
    got = _render(engine, t, img, depth)
    res = _rcheck(ref, got, engine)
    assert res["ok"], f"{engine} {ps_name}: {tolerance.summary(res)}"
    assert got[1].tobytes() != ref[1].tobytes()
    assert got[2] == ref[2]                              # progress lines unchanged


@pytest.mark.slow
@pytest.mark.parametrize("which", ["back", "v2b", "front", "inpaint", "bank_node"])
@pytest.mark.parametrize("ps_name", ["ps0.5", "ps2048"])
@pytest.mark.parametrize("engine", ENGINES)
def test_engine_dropping_parity_on_one_path_fails(engine, ps_name, which, monkeypatch):
    _need(engine)
    ref, got, st = _mutant_render(engine, which, ps_name, monkeypatch)
    if which == "v2b":
        assert st["back"] > 1, "the scene never reached the V2b gather"
    if which == "inpaint":
        assert st["kinds"] & {"inpaint_colour", "inpaint_coverage"}, st["kinds"]
    if which == "bank_node":
        assert st["front"] > 0
    res = _rcheck(ref, got, engine)
    assert not res["ok"], f"mutant {which} still within the ceilings: {tolerance.summary(res)}"


@pytest.mark.slow
@pytest.mark.parametrize("engine", ENGINES)
def test_planted_front_delta_render_within_ceilings(engine):
    """The unmutated control of the bank_node mutant: the strict raw delta at
    front row 4 takes wedges on the engine as on the reference."""
    _need(engine)
    t, img, depth, ref = _ref_render("ps0.5", 4)
    got = _render(engine, t, img, depth)
    res = _rcheck(ref, got, engine)
    assert res["ok"], tolerance.summary(res)


@pytest.mark.slow
@pytest.mark.parametrize("engine", ENGINES)
def test_render_never_enters_the_reference(engine):
    _need(engine)
    t, img, depth, ref = _ref_render("ps0.5")
    holder = {}

    def run():
        holder["r"] = _render(engine, t, img, depth)
        return holder["r"][1]

    why = _fallback_evidence(run, ref[1])
    assert why == [], why


@pytest.mark.slow
@pytest.mark.parametrize("engine", ENGINES)
def test_render_with_forced_small_tiles_back_and_front(engine, monkeypatch):
    """Every engine gather (back, V2b, every front call) at N = K + 7: seams
    everywhere, through the transition and at the 8-azimuth lights."""
    _need(engine)
    mod = _eng_mod(engine)
    t, img, depth, ref = _ref_render("ps2048")
    real_g = getattr(mod, _gather_name(engine))
    ns = []

    def g(**kw):
        kw["_tile_n"] = int(kw["scaled_ksize"]) + 7
        ns.append(kw["_tile_n"])
        return real_g(**kw)

    monkeypatch.setattr(mod, _gather_name(engine), g)
    got = _render(engine, t, img, depth)
    assert len(set(ns)) == 2, ns                         # back and front geometries both forced
    res = _rcheck(ref, got, engine)
    assert res["ok"], tolerance.summary(res)


@pytest.mark.slow
@pytest.mark.parametrize("engine", ENGINES)
def test_render_cancel_at_the_front_pass(engine):
    _need(engine)
    t, img, depth, _ref = _ref_render("ps0.5")
    ev = threading.Event()

    def prog(line):
        if "α-blend" in line or "front" in line:
            ev.set()

    with pytest.raises(CancelledError):
        _render(engine, t, img, depth, cancel=ev, on_progress=prog)
