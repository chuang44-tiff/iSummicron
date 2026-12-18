"""s37 Tier C, package C1 (locked-spec-s37-engines.md §2.1, §2.3, §3 C1 item 3).

``slab_bank`` takes the keyword-only ``box_parity`` / ``bank_node``; the front
executors thread ``box_parity``; ``render()`` no longer refuses odd on the fast
engines (the engine stubs do, until C2/C3). Proof file:

(a) bank identity vs a reference-path CAPTURE (spies on the reference
    ``_build_basis_kernel`` / ``_apply_kernel`` / ``ndimage_rotate`` /
    ``_bright_stamp``; the convolutions are stubbed because only the kernels
    matter), both parities, even/odd zoomed sides, ps >= 0.95;
(b) the E3 trap (front Route A passes a one-node view) with a ``bank_node``
    negative control, planted deltas at back and front nodes, a low-ps case;
(c) legacy: no keyword == ``legacy`` == ``legacy`` + ``bank_node``; exactly 9
    positionals and no keyword to the builder; sha literals captured at 3bf0b0b;
(d) geometry (K and tile N do not move with parity);
(e) validation;
(f) refusal handoff to the engine stub;
(g) executor spies.

Capture of the legacy literal table (reproducible at 3bf0b0b, where
``slab_bank`` has no new keyword):
    git archive 3bf0b0b summicron tests/fixtures tests/conftest.py into an
    empty dir D, ``mkdir -p D/tests/unit`` (the archive creates no such
    directory), copy this file to D/tests/unit/, then
    cd D && PYTHONPATH=D python -m tests.unit.test_s37_tile_schedule_parity

Synthetic and self-contained (nothing under ``runs/``, no mlx).
"""
from __future__ import annotations

import contextlib
import hashlib
import inspect

import numpy as np
import pytest

from summicron.render import _tile_schedule as ts
from summicron.render import convolve as cv

NR = 12
REF = 5712
GAIN = 2.0
EDGES = np.array([0.0, 0.15076] + [np.sqrt(k / 11.0) for k in range(1, 12)])
R_CENTERS = 0.5 * (EDGES[:-1] + EDGES[1:])
PS_SET = (2048 / REF, 0.5, 1024 / REF, 1.0, 0.97)      # Z even/odd mixes + >= 0.95


# ---------------------------------------------------------------------------
# synthetic, field-varying, non-symmetric banks
# ---------------------------------------------------------------------------

def _lobe(box, cy, cx, sy, sx, ang):
    ys, xs = np.mgrid[0:box, 0:box].astype(np.float64)
    y, x = ys - cy, xs - cx
    c, s = np.cos(ang), np.sin(ang)
    u, v = c * y + s * x, -s * y + c * x
    g = np.exp(-(u * u / (2 * sy * sy) + v * v / (2 * sx * sx)))
    return g


def _node_kernel(box, ri, n):
    """Off-centre elliptical lobe whose centre, size and angle depend on (ri, n)."""
    c = box // 2
    g = _lobe(box, c + 2 + (n % 3) - ri % 4, c - 3 + (ri % 3),
              box / 22.0 + 0.4 * n, box / 14.0 + 0.2 * ri, 0.25 * ri + 0.3 * n)
    g += 0.4 * _lobe(box, c - 5 + ri % 5, c + 4 - n % 3, box / 30.0, box / 19.0, -0.4 * ri)
    return (g / g.sum()).astype(np.float32)


def _delta_kernel(box):
    k = np.zeros((box, box), np.float32)
    k[box // 2, box // 2] = 1.0
    return k


def _bank(box, nodes=4):
    """(NR, nodes, box, box): node 0 the strict centred delta, nodes >= 1 lobes."""
    k = np.zeros((NR, nodes, box, box), np.float32)
    for ri in range(NR):
        k[ri, 0] = _delta_kernel(box)
        for n in range(1, nodes):
            k[ri, n] = _node_kernel(box, ri, n)
    return k


def _scaled_ksize(box, ps):
    return max(3, int(round(box * ps)) | 1) if ps < 0.95 else box


def _frame(n=96):
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    cy = cx = (n - 1) / 2.0
    rad = np.hypot(yy - cy, xx - cx)
    rf = (rad / rad.max()).astype(np.float32)
    th = np.arctan2(yy - cy, xx - cx)
    wedge = np.clip(((th + np.pi) // (np.pi / cv.N_ANG)).astype(np.int64), 0, cv.N_ANG - 1)
    return rf, wedge


def _gmax(rf, wedge):
    basis_w = cv._radial_basis_weights(rf, R_CENTERS)
    gri = np.array([basis_w[ri].astype(np.float32).max() for ri in range(NR)])
    gria = np.zeros((NR, cv.N_ANG), np.float32)
    for ri in range(NR):
        w = basis_w[ri].astype(np.float32)
        for a in range(cv.N_ANG):
            gria[ri, a] = (w * (wedge == a).astype(np.float32)).astype(np.float32).max()
    return gri, gria


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


# ---------------------------------------------------------------------------
# the reference-path capture
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def _ref_spies():
    """Record, per (ri, a | 'delta'), what the REFERENCE path builds:
    ``(sha(kernel), sha(stamped) | None, is_delta)``. Convolutions are stubbed."""
    rec: dict = {}
    cur: dict = {}
    real_b, real_a = cv._build_basis_kernel, cv._apply_kernel
    real_r, real_s, real_f = cv.ndimage_rotate, cv._bright_stamp, cv.fftconvolve

    def b(ri, *a, **k):
        cur["ri"] = int(ri)
        return real_b(ri, *a, **k)

    def ap(kernel_base, *a, delta_flag=None, **k):
        flag = (bool(delta_flag) if delta_flag is not None
                else bool(kernel_base.max() > 0.5 * kernel_base.sum()))
        if flag:
            rec[(cur["ri"], "delta")] = (_sha(kernel_base), None, True)
        return real_a(kernel_base, *a, delta_flag=delta_flag, **k)

    def rot(x, rot_deg, *a, **k):
        cur["a"] = int(round((-rot_deg - 90.0) / 45.0 + cv.N_ANG / 2 - 0.5))
        return real_r(x, rot_deg, *a, **k)

    def stamp(rotated, gain):
        out = real_s(rotated, gain)
        rec[(cur["ri"], cur["a"])] = (_sha(rotated), _sha(out), False)
        return out

    def fconv(x, k, mode="same"):
        return np.zeros(x.shape, np.float64)

    cv._build_basis_kernel, cv._apply_kernel = b, ap
    cv.ndimage_rotate, cv._bright_stamp, cv.fftconvolve = rot, stamp, fconv
    try:
        yield rec
    finally:
        cv._build_basis_kernel, cv._apply_kernel = real_b, real_a
        cv.ndimage_rotate, cv._bright_stamp, cv.fftconvolve = real_r, real_s, real_f


def _reference_back(kernels, ps, d, parity):
    box = kernels.shape[-1]
    K = _scaled_ksize(box, ps)
    rf, wedge = _frame()
    H = W = rf.shape[0]
    pad = K // 2
    z = np.zeros((H + 2 * pad, W + 2 * pad, 3), np.float32)
    D = kernels.shape[1]
    slab_w = np.zeros((D, H, W), np.float32)
    slab_w[d] = 1.0
    extra = {} if parity == "legacy" else {"box_parity": parity}
    with _ref_spies() as rec:
        cv._layered_gather_diffuse(
            depth_m=np.ones((H, W), np.float32), slab_w=slab_w,
            img_lin=np.zeros((H, W, 3), np.float32),
            img_padded=z, img_diffuse_padded=z, img_bright_padded=z,
            kernels=kernels, defocus_ratios=np.linspace(0, 1, D),
            radial_frac_map=rf, r_centers=R_CENTERS, wedge_idx=wedge,
            kH=box, kW=box, pad=pad, pix_scale=ps, scaled_ksize=K, H=H, W=W,
            fft_state=None, slab_batch_size=None, on_progress=None, cancel=None,
            emit_log=False, bright_stamp_gain=GAIN, **extra)
    return rec


def _reference_front(kf_all, ps, j, parity):
    """What ``_front.reference_executor`` runs for row j: one
    ``_scatter_one_slab_fixed_d_basis(d_idx=j, kernels=kf_all)``."""
    box = kf_all.shape[-1]
    K = _scaled_ksize(box, ps)
    rf, wedge = _frame()
    H = W = rf.shape[0]
    pad = K // 2
    z = np.zeros((H + 2 * pad, W + 2 * pad, 3), np.float32)
    extra = {} if parity == "legacy" else {"box_parity": parity}
    outs = [np.zeros((H, W, 3), np.float32) for _ in range(2)]
    ws = [np.zeros((H, W), np.float32) for _ in range(2)]
    with _ref_spies() as rec:
        cv._scatter_one_slab_fixed_d_basis(
            d_idx=j, img_diffuse_pad=z, img_bright_pad=z, img_full_pad=z,
            kernels=kf_all, defocus_ratios=np.linspace(0, 1, kf_all.shape[1]),
            radial_frac_map=rf, r_centers=R_CENTERS, wedge_idx=wedge,
            kH=box, kW=box, pad=pad, pix_scale=ps, scaled_ksize=K, H=H, W=W,
            output=outs[0], output_bright=outs[1], weight_sum=ws[0],
            delta_weight_sum=ws[1], bright_stamp_gain=GAIN, **extra)
    return rec


def _bank_args(kernels, ps, nr=NR):
    box = kernels.shape[-1]
    rf, wedge = _frame()
    gri, gria = _gmax(rf, wedge)
    return dict(
        nr=nr, kernels=kernels, defocus_ratios=np.linspace(0, 1, kernels.shape[1]),
        kH=box, kW=box, pix_scale=ps, scaled_ksize=_scaled_ksize(box, ps),
        bright_stamp_gain=GAIN, gmax_ri=gri, gmax_ria=gria,
        bank_flags=np.ones((nr, cv.N_ANG + 1), bool))


def _engine_dict(units):
    out = {}
    for u in units:
        if not u.bank:
            continue
        if u.a is None:
            out[(u.ri, "delta")] = (_sha(u.kernel), None, True)
        else:
            out[(u.ri, u.a)] = (_sha(u.kernel), _sha(u.kernel_bright), False)
    return out


# ---------------------------------------------------------------------------
# (a) bank identity
# ---------------------------------------------------------------------------

_BACK_BANK = {}
_FRONT_BANK = {}


def _back_bank(box):
    if box not in _BACK_BANK:
        _BACK_BANK[box] = _bank(box, 4)
    return _BACK_BANK[box]


def _front_bank(box):
    """Front rows: row 0 the shared delta, rows 1..3 traced-like lobes."""
    if box not in _FRONT_BANK:
        _FRONT_BANK[box] = _bank(box, 4)
    return _FRONT_BANK[box]


@pytest.mark.parametrize("parity", ["legacy", "odd"])
@pytest.mark.parametrize("ps", PS_SET)
@pytest.mark.parametrize("kind,box", [("back", 183), ("front", 251), ("front", 243)])
def test_bank_identity_vs_reference_capture(kind, box, ps, parity):
    kernels = _back_bank(box) if kind == "back" else _front_bank(box)
    nodes = (0, 1, 3) if kind == "back" else (0, 1, 2)
    kw = {} if parity == "legacy" else {"box_parity": parity}
    n_wedge = 0
    for n in nodes:
        if kind == "back":
            ref = _reference_back(kernels, ps, n, parity)
            got = _engine_dict(ts.slab_bank(n, **_bank_args(kernels, ps), **kw))
        else:
            ref = _reference_front(kernels, ps, n, parity)
            got = _engine_dict(ts.slab_bank(
                0, **_bank_args(kernels[:, n:n + 1], ps), **kw,
                **({"bank_node": n} if parity == "odd" else {})))
        assert got == ref, (kind, box, ps, parity, n)
        n_wedge += sum(1 for k in ref if k[1] != "delta")
        assert {k[0] for k in ref} >= set(range(NR - 1)) - {0} or n == 0
    assert n_wedge > 0


# ---------------------------------------------------------------------------
# (b) E3 trap, bank_node, planted deltas, low ps
# ---------------------------------------------------------------------------

def _count(units):
    return (sum(1 for u in units if u.a is None),
            sum(1 for u in units if u.a is not None))


def test_e3_trap_front_row_planted_delta_needs_bank_node():
    box, ps, j = 251, 2048 / REF, 3
    kf = _bank(box, 5).copy()
    kf[:, j] = _delta_kernel(box)                          # strict raw delta at row 3
    # reference R10.4: only node 0 can be a delta under odd
    kb = cv._build_basis_kernel(0, j, True, np.linspace(0, 1, 5), kf, box, box,
                                ps, _scaled_ksize(box, ps), box_parity="odd")
    assert cv._basis_is_delta(kf, 0, j, kb, "odd") is False
    args = _bank_args(kf[:, j:j + 1], ps)
    ok = ts.slab_bank(0, **args, box_parity="odd", bank_node=j)
    assert _count(ok) == (0, NR * cv.N_ANG) or _count(ok)[0] == 0
    assert _count(ok)[1] > 0
    # negative control: without bank_node the one-node view reads d = 0 -> delta unit
    bad = ts.slab_bank(0, **args, box_parity="odd")
    assert _count(bad)[0] == NR and _count(bad)[1] == 0
    # row 0 with bank_node=0 stays a delta unit under odd
    kf0 = _bank(box, 5)
    z = ts.slab_bank(0, **_bank_args(kf0[:, 0:1], ps), box_parity="odd", bank_node=0)
    assert _count(z) == (NR, 0)


def test_planted_back_delta_wedges_under_odd_delta_under_legacy():
    box, ps, d = 183, 2048 / REF, 2
    k = _bank(box, 4).copy()
    k[:, d] = _delta_kernel(box)
    args = _bank_args(k, ps)
    odd = ts.slab_bank(d, **args, box_parity="odd")
    leg = ts.slab_bank(d, **args)
    assert _count(odd)[0] == 0 and _count(odd)[1] > 0
    assert _count(leg) == (NR, 0)


def test_low_ps_point_like_node_takes_wedges_under_odd():
    box, ps = 183, 1024 / REF
    k = _bank(box, 3).copy()
    c = box // 2
    for ri in range(NR):
        g = _lobe(box, c, c, 2.4, 2.4, 0.0)
        k[ri, 1] = (g / g.sum()).astype(np.float32)
    kb = cv._build_basis_kernel(0, 1, True, np.linspace(0, 1, 3), k, box, box, ps,
                                _scaled_ksize(box, ps))
    frac = float(kb.max() / kb.sum())
    assert 0.70 <= frac <= 0.88, frac                       # research D section 6 range
    args = _bank_args(k, ps)
    leg = ts.slab_bank(1, **args)
    odd = ts.slab_bank(1, **args, box_parity="odd")
    assert _count(leg)[0] == NR                              # legacy: content test fires
    assert _count(odd)[0] == 0 and _count(odd)[1] > 0        # odd: 8 wedges + stamp
    assert all(u.kernel_bright is not None for u in odd if u.bank)


# ---------------------------------------------------------------------------
# (c) legacy
# ---------------------------------------------------------------------------

def _units_blob(units):
    return [(u.ri, u.a, bool(u.bank),
             None if u.kernel is None else _sha(u.kernel),
             None if u.kernel_bright is None else _sha(u.kernel_bright))
            for u in units]


def test_legacy_keywords_are_byte_identical_to_no_keyword():
    for box, ps, d in ((183, 2048 / REF, 1), (251, 0.5, 2), (183, 1.0, 1)):
        k = _bank(box, 4)
        args = _bank_args(k, ps)
        base = _units_blob(ts.slab_bank(d, **args))
        assert _units_blob(ts.slab_bank(d, **args, box_parity="legacy")) == base
        assert _units_blob(ts.slab_bank(d, **args, box_parity="legacy", bank_node=5)) == base


def test_legacy_builder_gets_exactly_nine_positionals_and_no_keyword(monkeypatch):
    seen = []
    real = cv._build_basis_kernel

    def spy(*a, **kw):
        seen.append((len(a), dict(kw)))
        return real(*a, **kw)

    monkeypatch.setattr(cv, "_build_basis_kernel", spy)
    k = _bank(183, 3)
    args = _bank_args(k, 2048 / REF)
    ts.slab_bank(1, **args)
    ts.slab_bank(1, **args, box_parity="legacy", bank_node=2)
    assert seen and all(n == 9 and kw == {} for n, kw in seen)
    seen.clear()
    ts.slab_bank(1, **args, box_parity="odd")
    assert seen and all(n == 9 and kw == {"box_parity": "odd"} for n, kw in seen)


_LEGACY_CASES = (
    ("back", 183, 2048 / REF, 1), ("back", 183, 0.5, 2), ("back", 183, 1.0, 1),
    ("back", 183, 1024 / REF, 0), ("front", 251, 2048 / REF, 1),
    ("front", 243, 0.5, 2), ("front", 243, 2048 / REF, 0),
)


def _legacy_digest(kind, box, ps, n):
    k = _bank(box, 4)
    if kind == "back":
        units = ts.slab_bank(n, **_bank_args(k, ps))
    else:
        units = ts.slab_bank(0, **_bank_args(k[:, n:n + 1], ps))
    kh = hashlib.sha256()
    sh = hashlib.sha256()
    fl = hashlib.sha256()
    for u in units:
        kh.update(b"-" if u.kernel is None else _sha(u.kernel).encode())
        sh.update(b"-" if u.kernel_bright is None else _sha(u.kernel_bright).encode())
        fl.update(f"{u.ri},{u.a},{u.bank};".encode())
    return {"n": len(units), "ndelta": sum(1 for u in units if u.a is None),
            "kernels": kh.hexdigest()[:16], "stamped": sh.hexdigest()[:16],
            "flags": fl.hexdigest()[:16]}


# captured from the 3bf0b0b slab_bank BEFORE the C1 edit (see module docstring)
_LEGACY_TABLE = {
    "('back', 183, 0.3585434173669468, 1)": {'n': 84, 'ndelta': 0, 'kernels': '7a548a4e56728b0e', 'stamped': '5c30579a6d3542ba', 'flags': 'b00e924473722510'},
    "('back', 183, 0.5, 2)": {'n': 84, 'ndelta': 0, 'kernels': '51b1515b5ef17e26', 'stamped': '93141de0d63d96b1', 'flags': 'b00e924473722510'},
    "('back', 183, 1.0, 1)": {'n': 84, 'ndelta': 0, 'kernels': '09028659ef293766', 'stamped': 'c447346b2be8b388', 'flags': 'b00e924473722510'},
    "('back', 183, 0.1792717086834734, 0)": {'n': 12, 'ndelta': 12, 'kernels': '7d0be17e21766c02', 'stamped': '14d4636814c23951', 'flags': '6d6ad4df6f3f1b0b'},
    "('front', 251, 0.3585434173669468, 1)": {'n': 84, 'ndelta': 0, 'kernels': 'c614c122d86c3f87', 'stamped': '58c1db5bc4d7fb2a', 'flags': 'b00e924473722510'},
    "('front', 243, 0.5, 2)": {'n': 84, 'ndelta': 0, 'kernels': '579e8b0578d253de', 'stamped': '9e98ca1f24ce5184', 'flags': 'b00e924473722510'},
    "('front', 243, 0.3585434173669468, 0)": {'n': 12, 'ndelta': 12, 'kernels': '7cc6b99c6b7c5d43', 'stamped': '14d4636814c23951', 'flags': '6d6ad4df6f3f1b0b'},
}


@pytest.mark.parametrize("case", _LEGACY_CASES, ids=lambda c: "-".join(f"{x:.3g}" if isinstance(x, float) else str(x) for x in c))
def test_legacy_unit_shas_match_the_3bf0b0b_capture(case):
    key = repr(case)
    assert key in _LEGACY_TABLE, "literal table not captured"
    assert _legacy_digest(*case) == _LEGACY_TABLE[key]


# ---------------------------------------------------------------------------
# (d) geometry
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("edge", [1024, 2048, 2856, 4032, 5712])
@pytest.mark.parametrize("box", [183, 243, 251])
def test_geometry_k_and_tile_n_do_not_move_with_parity(box, edge):
    ps = edge / REF
    K = _scaled_ksize(box, ps)
    kern = np.zeros((2, 2, box, box), np.float32)
    kern[:, 1] = _node_kernel(box, 3, 1)
    kern[:, 0] = _delta_kernel(box)
    dr = np.linspace(0, 1, 2)
    leg = cv._build_basis_kernel(0, 1, True, dr, kern, box, box, ps, K)
    odd = cv._build_basis_kernel(0, 1, True, dr, kern, box, box, ps, K, box_parity="odd")
    assert leg.shape == odd.shape == (K, K)
    assert ts.tile_n_for_ksize(leg.shape[0]) == ts.tile_n_for_ksize(odd.shape[0])


# ---------------------------------------------------------------------------
# (e) validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad", ["Odd", "even", "", None, 1])
def test_bad_box_parity_is_rejected(bad):
    k = _bank(183, 2)
    with pytest.raises(ValueError, match="box_parity must be 'legacy' or 'odd'"):
        ts.slab_bank(1, **_bank_args(k, 0.5), box_parity=bad)


@pytest.mark.parametrize("bad", [-1, 1.5, "3", True, np.float32(2)])
def test_bad_bank_node_is_rejected(bad):
    k = _bank(183, 2)
    with pytest.raises(ValueError, match="bank_node must be None or a non-negative int"):
        ts.slab_bank(1, **_bank_args(k, 0.5), box_parity="odd", bank_node=bad)


def test_signature_is_keyword_only_with_legacy_defaults():
    p = inspect.signature(ts.slab_bank).parameters
    assert p["box_parity"].kind is inspect.Parameter.KEYWORD_ONLY
    assert p["box_parity"].default == "legacy"
    assert p["bank_node"].kind is inspect.Parameter.KEYWORD_ONLY
    assert p["bank_node"].default is None


# ---------------------------------------------------------------------------
# (f) refusal handoff, (g) executor spies
# ---------------------------------------------------------------------------

def test_render_odd_on_tiled_reaches_the_executor_not_a_refusal(monkeypatch):
    # DEP-C2: the C1 refusal ("not supported by engine 'tiled' yet") is gone;
    # box_parity='odd' on the tiled engine now reaches the front executor.
    from tests.unit.test_s37_box_parity import _render, _scene, _tensor
    entered = []
    monkeypatch.setattr(cv, "_tiled_front_executor",
                        lambda *a, **k: entered.append(1) or (_ for _ in ()).throw(AssertionError))
    img, depth = _scene()
    with pytest.raises(AssertionError):
        _render(_tensor(30), img, depth, box_parity="odd", engine="tiled")
    assert entered == [1]


class _Stop(Exception):
    pass


def _plan(box_parity=None):
    n = 4
    p = dict(kf_all=np.zeros((2, 2, 3, 3), np.float32), radial_frac_map=np.zeros((n, n), np.float32),
             r_centers=R_CENTERS, wedge_idx=np.zeros((n, n), np.int64),
             front_scaled=3, front_pad=1, pix_scale=1.0, H=n, W=n,
             bright_stamp_gain=GAIN, region_cc=None)
    if box_parity is not None:
        p["box_parity"] = box_parity
    return p


@pytest.mark.parametrize("which", ["tiled", "gpu"])
@pytest.mark.parametrize("parity", [None, "odd"])
def test_front_executors_thread_box_parity_only_under_odd(which, parity, monkeypatch):
    if which == "tiled":
        from summicron.render import _engine_tiled as eng
        fn_name, exe = "tiled_front_call", cv._tiled_front_executor
    else:
        from summicron.render import _engine_gpu as eng
        fn_name, exe = "gpu_front_call", cv._gpu_front_executor
    seen = []

    def stub(**kw):
        seen.append(kw)
        raise _Stop

    monkeypatch.setattr(eng, fn_name, stub)
    zero = np.zeros((6, 6, 3), np.float32)
    row = dict(col_diff=zero, col_bright=zero, col_full=zero)
    with pytest.raises(_Stop):
        exe(_plan(parity), 2, row)
    assert len(seen) == 1 and seen[0]["j"] == 2
    if parity is None:
        assert "box_parity" not in seen[0]
    else:
        assert seen[0]["box_parity"] == "odd"


if __name__ == "__main__":                                  # capture helper (3bf0b0b)
    import json
    import summicron
    from pathlib import Path
    assert Path(summicron.__file__).resolve().parent == Path(__file__).resolve().parents[2] / "summicron"
    print(json.dumps({repr(c): _legacy_digest(*c) for c in _LEGACY_CASES}, indent=1))
