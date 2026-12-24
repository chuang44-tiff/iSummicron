"""s37 B2 (locked-spec-s37-blend.md §2.2, §3.2): ``box_parity="odd"``.

The Q-C1 ``trans`` rule for even zoomed sides (one affine cubic resample into
K = Z + 1, then clip, then L1 renorm) and the true-delta-only ``is_delta``
(node 0 of either bank, read raw), behind the API-only switch
``RenderOptions.box_parity`` / ``render(box_parity=)`` (default "legacy").
The tiled and gpu engines refuse "odd" until tier C.

Everything here is synthetic (no ``runs/``) except one real-tensor native test
that skips when the accepted v3clean files are absent.
"""
from __future__ import annotations

import dataclasses
import inspect
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import affine_transform

from summicron.psf_model import ray_kernel as rk
from summicron.render import convolve as cv
from summicron.render.api import RenderOptions
from tests.fixtures import front_expect as fe
from tests.fixtures.synthetic_tensor_v2 import FRONT_DIOPTERS

ROOT = Path(__file__).resolve().parents[2]
FOCUS = 0.7
V3CLEAN = ROOT / "runs" / "s37" / "tensors" / "v3clean"
EVEN_Z = (44, 66, 90, 92, 122, 126, 160, 172, 220)
BOXES = (183, 243, 251)


# ---------------------------------------------------------------------------
# helpers (independent of the code under test)
# ---------------------------------------------------------------------------

def _gauss(box: int) -> np.ndarray:
    """The harness ``_gauss`` recipe: a perfectly centred Gaussian."""
    r = np.arange(box) - (box - 1) / 2.0
    g = np.exp(-(r[:, None] ** 2 + r[None, :] ** 2) / (2 * (box / 12.0) ** 2)).astype(np.float32)
    return g / g.sum()


def _disc(box: int, radius: float) -> np.ndarray:
    """A hard disc: the cubic resample rings negative on it (clip matters)."""
    r = np.arange(box) - (box - 1) / 2.0
    d = (r[:, None] ** 2 + r[None, :] ** 2 <= radius ** 2).astype(np.float32)
    return d / d.sum()


def _bank(kernel: np.ndarray, R: int = 2, D: int = 3) -> np.ndarray:
    """(R, D, N, N) bank: node 0 the strict centred delta, nodes >= 1 ``kernel``."""
    N = kernel.shape[-1]
    k = np.zeros((R, D, N, N), np.float32)
    k[:, 0, N // 2, N // 2] = 1.0
    k[:, 1:] = kernel
    return k


def _K(N: int, ps: float) -> int:
    return max(3, int(round(N * ps)) | 1)


def _build(bank, ri, d, ps, parity=None):
    N = bank.shape[-1]
    kw = {} if parity is None else {"box_parity": parity}
    return cv._build_basis_kernel(
        ri, d, True, np.arange(bank.shape[1], dtype=np.float64), bank,
        N, N, ps, _K(N, ps), **kw)


def _centroid_bias(k: np.ndarray) -> float:
    """Distance (px) of the L1 centroid from the geometric centre of the box."""
    c = (np.asarray(k.shape) - 1) / 2.0
    ys, xs = np.indices(k.shape)
    s = k.sum()
    return float(np.hypot((ys * k).sum() / s - c[0], (xs * k).sum() / s - c[1]))


def _closed_form_even(kb: np.ndarray, ps: float) -> np.ndarray:
    """Independent closed form: resample (affine cubic, centre to centre),
    clip, then L1 renorm; K = Z + 1."""
    N = kb.shape[0]
    Z = int(round(N * ps))
    K = Z + 1
    s = (Z - 1) / (N - 1)
    out = affine_transform(
        kb.astype(np.float32), [1.0 / s, 1.0 / s],
        offset=(N - 1) / 2.0 - ((K - 1) / 2.0) / s,
        output_shape=(K, K), order=3, mode="constant", cval=0.0).astype(np.float32)
    out = np.maximum(out, 0.0)
    return out / out.sum()


# ---------------------------------------------------------------------------
# bias (synthetic centred kernels only)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("box", BOXES)
def test_odd_removes_the_half_pixel_bias_and_legacy_keeps_it(box):
    seen = 0
    for Z in EVEN_Z:
        ps = Z / box
        if ps >= 0.95:
            continue
        seen += 1
        bank = _bank(_gauss(box), R=1, D=2)
        assert int(round(box * ps)) == Z
        odd = _build(bank, 0, 1, ps, "odd")
        leg = _build(bank, 0, 1, ps)
        assert odd.shape == leg.shape == (Z + 1, Z + 1)          # K unchanged vs legacy
        assert odd.shape[0] % 2 == 1 and odd.shape[0] == _K(box, ps)
        assert _centroid_bias(odd) <= 0.05, (box, Z)
        assert _centroid_bias(leg) >= 0.5, (box, Z)               # negative control
        assert odd.dtype == np.float32
        assert abs(float(odd.sum()) - 1.0) < 1e-5 and odd.min() >= 0.0
    assert seen >= 5


@pytest.mark.parametrize("box,ps", [(183, 0.3585), (243, 0.36), (251, 0.5), (183, 0.8), (251, 0.6)])
def test_odd_zoomed_side_is_odd_and_equals_scaled_ksize(box, ps):
    bank = _bank(_disc(box, box * 0.3))
    for d in (0, 1, 2):
        k = _build(bank, 0, d, ps, "odd")
        assert k.shape == (_K(box, ps),) * 2 and k.shape[0] % 2 == 1


# ---------------------------------------------------------------------------
# order: resample -> clip -> renorm; a pad-before-resample variant fails
# ---------------------------------------------------------------------------

def test_odd_matches_the_closed_form_and_the_wrong_orders_fail():
    box, Z = 183, 66
    ps = Z / box
    disc = _disc(box, 55.0)
    bank = _bank(disc, R=1, D=2)
    got = _build(bank, 0, 1, ps, "odd")
    np.testing.assert_allclose(got, _closed_form_even(disc, ps), rtol=0, atol=1e-7)
    # (a) pad to a larger common odd box BEFORE the resample (the block-order
    # trap): same Z, different kernel.
    M = 251
    p = np.zeros((M, M), np.float32)
    o = (M - box) // 2
    p[o:o + box, o:o + box] = disc
    padded = _closed_form_even(p, Z / M)          # not even-K-comparable: crop to centre
    c = padded.shape[0] // 2
    h = got.shape[0] // 2
    cut = padded[c - h:c + h + 1, c - h:c + h + 1]
    cut = cut / cut.sum()
    assert cut.shape == got.shape and np.abs(cut - got).max() > 1e-5
    # (b) renorm BEFORE the clip: negative ringing changes the sum
    s = (Z - 1) / (box - 1)
    raw = affine_transform(disc, [1 / s, 1 / s], offset=(box - 1) / 2.0 - ((Z) / 2.0) / s,
                           output_shape=(Z + 1, Z + 1), order=3, mode="constant").astype(np.float32)
    assert raw.min() < 0                            # the disc really rings
    wrong = np.maximum(raw / raw.sum(), 0.0)
    assert np.abs(wrong - got).max() > 1e-6


# ---------------------------------------------------------------------------
# independent legacy oracle (front_expect.scaled_kernel), both blocks
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("box", [183, 251])
@pytest.mark.parametrize("ps", [66 / 183, 91 / 183, 0.4, 0.99, 1.0])   # even Z, odd Z, other, native
def test_legacy_builder_equals_the_independent_oracle(box, ps):
    k2d = _disc(box, box * 0.28) * 1.0
    bank = _bank(k2d, R=1, D=2)
    K = _K(box, ps) if ps < 0.95 else box
    leg = cv._build_basis_kernel(0, 1, True, np.arange(2.0), bank, box, box, ps, K)
    want = fe.scaled_kernel(k2d, K, ps, box)
    assert leg.shape == want.shape and np.array_equal(leg, want)
    odd = cv._build_basis_kernel(0, 1, True, np.arange(2.0), bank, box, box, ps, K,
                                 box_parity="odd")
    if ps >= 0.95 or int(round(box * ps)) % 2 == 1:
        assert np.array_equal(odd, want)             # odd Z / native: the legacy bytes
    else:
        assert odd.shape == want.shape and not np.array_equal(odd, want)


def test_s2_delta_and_errors():
    box, ps = 183, 66 / 183
    bank = _bank(_gauss(box), R=1, D=2)
    K = _K(box, ps)
    d = cv._build_basis_kernel(0, 0, True, np.arange(2.0), bank, box, box, ps, K,
                               box_parity="odd")
    assert np.array_equal(d, cv._make_delta(K)) and d.shape == (K, K)
    with pytest.raises(ValueError, match="K=67 != scaled_ksize=69"):
        cv._build_basis_kernel(0, 1, True, np.arange(2.0), bank, box, box, ps, K + 2,
                               box_parity="odd")
    ns = np.zeros((1, 2, 183, 181), np.float32)
    ns[:, 1] = 1.0 / (183 * 181)
    with pytest.raises(ValueError, match="square"):
        cv._build_basis_kernel(0, 1, True, np.arange(2.0), ns, 183, 181, ps, K,
                               box_parity="odd")
    # the same non-square kernel under legacy keeps its legacy behaviour (no new raise)
    cv._build_basis_kernel(0, 1, True, np.arange(2.0), ns, 183, 181, ps, K)


def test_ps_at_least_0p95_ignores_parity():
    bank = _bank(_disc(183, 50.0))
    a = cv._build_basis_kernel(0, 1, True, np.arange(3.0), bank, 183, 183, 1.0, 183)
    b = cv._build_basis_kernel(0, 1, True, np.arange(3.0), bank, 183, 183, 1.0, 183,
                               box_parity="odd")
    assert np.array_equal(a, b)


# ---------------------------------------------------------------------------
# is_delta: one definition under odd, scale independent, node 0 of either bank
# ---------------------------------------------------------------------------

def test_basis_is_delta_only_node_zero_and_scale_independent():
    box = 183
    peaked = np.zeros((box, box), np.float32)
    peaked[box // 2 + 1, box // 2] = 0.8                 # off-centre: not the strict delta
    peaked[box // 2 - 5, box // 2 + 3] = 0.2
    bank = _bank(peaked, R=2, D=3)
    for ps in (0.36, 1.0):
        for parity in ("legacy", "odd"):
            for ri in range(2):
                k0 = _build(bank, ri, 0, ps, parity if parity == "odd" else None)
                k1 = _build(bank, ri, 1, ps, parity if parity == "odd" else None)
                assert cv._basis_is_delta(bank, ri, 0, k0, parity) is True
                if parity == "odd":
                    assert cv._basis_is_delta(bank, ri, 1, k1, parity) is False
                else:
                    assert cv._basis_is_delta(bank, ri, 1, k1, parity) == bool(
                        k1.max() > 0.5 * k1.sum())
    # the front bank: row 0 is _make_delta(Hf), the same strict focus delta
    Hf = 251
    kf = np.zeros((1, 3, Hf, Hf), np.float32)
    kf[:, 0] = cv._make_delta(Hf)
    kf[:, 1:] = _gauss(Hf)
    assert cv._basis_is_delta(kf, 0, 0, kf[0, 0], "odd") is True
    assert cv._basis_is_delta(kf, 0, 1, kf[0, 1], "odd") is False
    # a strict-delta kernel at node >= 1 is NOT a delta under odd (only node 0)
    assert cv._basis_is_delta(kf.copy() * 0 + cv._make_delta(Hf), 0, 1, kf[0, 0], "odd") is False
    # off-centre single nonzero at node 0 is not strict
    assert cv._strict_delta_raw(np.pad(np.ones((1, 1), np.float32), 0)) is True
    off = np.zeros((9, 9), np.float32)
    off[3, 4] = 1.0
    assert cv._strict_delta_raw(off) is False
    neg = np.zeros((9, 9), np.float32)
    neg[4, 4] = -1.0
    assert cv._strict_delta_raw(neg) is False


def test_planted_peaked_kernel_takes_wedges_and_stamp_under_odd(monkeypatch):
    """A traced-like kernel with peak > 0.5 * sum must rotate through the 8
    wedges and take the bright stamp when ``delta_flag=False``; with no flag
    (legacy) the content test calls it a delta (negative control)."""
    k = np.zeros((7, 7), np.float32)
    k[3, 3] = 0.7
    k[3, 4] = 0.3
    H = Wd = 16
    pad = 3
    wedge = (np.indices((H, Wd))[1] // 2 % 8).astype(np.int64)
    rotated, stamps = [], []
    real_rot, real_stamp = cv.ndimage_rotate, cv._bright_stamp
    monkeypatch.setattr(cv, "ndimage_rotate", lambda *a, **kw: (rotated.append(a[1]), real_rot(*a, **kw))[1])
    monkeypatch.setattr(cv, "_bright_stamp", lambda *a, **kw: (stamps.append(1), real_stamp(*a, **kw))[1])

    def run(**kw):
        rotated.clear()
        stamps.clear()
        img = np.random.default_rng(0).uniform(0.1, 0.9, (H + 2 * pad, Wd + 2 * pad, 3)).astype(np.float32)
        out = np.zeros((H, Wd, 3), np.float32)
        ob = np.zeros_like(out)
        ws = np.zeros((H, Wd), np.float32)
        dw = np.zeros((H, Wd), np.float32)
        cv._apply_kernel(k, np.ones((H, Wd), np.float32), img, img, img, wedge, pad, H, Wd,
                         out, ob, ws, dw, **kw)
        return len(rotated), len(stamps), list(rotated)

    n_rot, n_st, rots = run()                                   # legacy: content test says delta
    assert (n_rot, n_st) == (0, 0)
    n_rot, n_st, rots = run(delta_flag=False)
    assert n_rot == 8 and n_st == 8
    expect = [-(((a + 0.5) * (2 * np.pi / 8) - np.pi) * 180.0 / np.pi + 90.0) for a in range(8)]
    np.testing.assert_allclose(sorted(rots), sorted(expect), atol=1e-9)    # rot_deg unchanged
    n_rot, n_st, _ = run(delta_flag=True)
    assert (n_rot, n_st) == (0, 0)


def test_apply_kernel_keeps_the_literal_is_delta_line():
    src = inspect.getsource(cv._apply_kernel)
    assert "is_delta = kernel_base.max() > 0.5 * kernel_base.sum()" in src
    assert src.index("is_delta = kernel_base.max()") < src.index("delta_flag is not None")
    assert inspect.signature(cv._apply_kernel).parameters["delta_flag"].default is None


# ---------------------------------------------------------------------------
# validation, signatures, defaults
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad", ["Odd", "even", "", None, 1, b"odd", ("odd",)])
def test_bad_box_parity_is_rejected(bad):
    with pytest.raises(ValueError, match="box_parity must be 'legacy' or 'odd'"):
        RenderOptions(image_path=Path("x.png"), box_parity=bad)
    img = np.zeros((4, 4, 3), np.float32)
    with pytest.raises(ValueError, match="box_parity must be 'legacy' or 'odd'"):
        cv.render(img, _tensor(30), depth_m=np.ones((4, 4), np.float32), box_parity=bad)


def test_defaults_and_signatures():
    assert RenderOptions(image_path=Path("x.png")).box_parity == "odd"   # s37 REPIN flip (R15.1); render() keeps legacy
    assert inspect.signature(cv.render).parameters["box_parity"].default == "legacy"
    sig = inspect.signature(cv._build_basis_kernel).parameters
    assert sig["box_parity"].kind is inspect.Parameter.KEYWORD_ONLY and sig["box_parity"].default == "legacy"
    f = {f.name for f in dataclasses.fields(RenderOptions)}
    assert "box_parity" in f and "wedge_blend" in f
    assert RenderOptions(image_path=Path("x.png")).wedge_blend == "linear"               # s44
    assert inspect.signature(cv.render).parameters["wedge_blend"].default == "legacy"
    for fn in (cv._scatter_one_slab_fixed_d_basis, cv._layered_gather_diffuse, cv._v2b_behind):
        assert inspect.signature(fn).parameters["box_parity"].default == "legacy"
    from summicron.render import _front as fr
    for fn in (fr.front_composite, fr._front_plan):
        assert inspect.signature(fn).parameters["box_parity"].default == "legacy"
    from summicron.render import _layered_composite as lc
    for fn in (lc._layered_composite, lc._over_scatter_slab):
        assert inspect.signature(fn).parameters["box_parity"].default == "legacy"


# ---------------------------------------------------------------------------
# tiny renders (24 x 16, ps 0.8: back Z = 12 even, front Z = 26 even)
# ---------------------------------------------------------------------------

BOX_B, BOX_F = 15, 33
R, D = 12, 11
W_, H_ = 24, 16
BACK_DD = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.0 / FOCUS - 1.0 / 20.0])
V3_OD = np.concatenate(([FOCUS], 1.0 / (1.0 / FOCUS - BACK_DD)))
FRONT_OD = 1.0 / (1.0 / FOCUS + np.asarray(FRONT_DIOPTERS, dtype=np.float64))


def _g(size, cy, cx, sy, sx):
    ys = np.arange(size, dtype=np.float64) - cy
    xs = np.arange(size, dtype=np.float64) - cx
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    return np.exp(-(yy * yy / (2 * sy * sy) + xx * xx / (2 * sx * sx)))


def _tensor(ref):
    k = np.zeros((R, D, BOX_B, BOX_B))
    c = BOX_B // 2
    k[:, 0, c, c] = 1.0
    for r in range(R):
        for d in range(1, D):
            g = _g(BOX_B, c + d % 3 - 1, c - d % 2, 0.9 + 0.16 * d + 0.03 * r, 1.2 + 0.11 * d + 0.02 * r)
            k[r, d] = g / g.sum()
    kf = np.zeros((R, len(FRONT_DIOPTERS), BOX_F, BOX_F))
    c = BOX_F // 2
    for r in range(R):
        for j in range(len(FRONT_DIOPTERS)):
            g = _g(BOX_F, c + 3 + j % 3, c - 4 - j % 2, 1.8 + 0.3 * j + 0.05 * r, 2.4 + 0.2 * j)
            g = g + 0.5 * _g(BOX_F, c - 5 - j % 3, c + 4 + j % 2, 2.4 + 0.2 * j, 1.8 + 0.3 * j)
            kf[r, j] = g / g.sum()
    ratios = np.linspace(0.0, 1.0, D)
    return {
        "kernels": k.astype(np.float32),
        "radial_edges": np.linspace(0.0, 1.0, R + 1),
        "defocus_ratios": ratios,
        "object_distances_m": V3_OD.copy(),
        "corpus_ref_long_edge": np.int64(ref),
        "focus_distance_m": np.array(FOCUS),
        "schema_version": "2.0",
        "front": {
            "kernels": kf.astype(np.float32),
            "signed_diopters": np.asarray(FRONT_DIOPTERS, dtype=np.float64),
            "object_distances_m": FRONT_OD.copy(),
            "labels": rk.front_labels_from_back_curve(V3_OD, ratios, FOCUS, FRONT_DIOPTERS),
            "box": BOX_F,
        },
        "signed": {"back_diopters": BACK_DD.copy(), "focus_index": 10},
    }


def _scene(w=W_, h=H_):
    rng = np.random.default_rng(37)
    img = rng.uniform(0.25, 0.45, size=(h, w, 3)).astype(np.float32)
    img[h // 5:h // 5 + 3, w // 5:w // 5 + 3] = 0.9
    dd = np.linspace(-0.6, 1.3, w)[None, :] + 0.0 * np.arange(h)[:, None]
    depth = (1.0 / (1.0 / FOCUS - dd)).astype(np.float32)
    return img, depth


def _render(t, img, depth, **kw):
    msgs: list[str] = []
    out, lin = cv.render(img, t, depth_m=depth, front_focus=True,
                         front_mask=depth < np.float32(FOCUS), on_progress=msgs.append, **kw)
    return np.asarray(out), np.asarray(lin), msgs


@pytest.mark.slow
def test_render_legacy_keyword_is_byte_identical_to_no_keyword():
    img, depth = _scene()
    t = _tensor(30)                                      # ps 0.8
    a = _render(t, img, depth)
    b = _render(t, img, depth, box_parity="legacy")
    assert a[0].tobytes() == b[0].tobytes() and a[1].tobytes() == b[1].tobytes() and a[2] == b[2]


@pytest.mark.slow
def test_render_odd_differs_at_even_z_and_keeps_energy_and_field_dependence(monkeypatch):
    img, depth = _scene()
    t = _tensor(30)
    leg = _render(t, img, depth)
    seen_nodes: dict[str, set] = {"back": set(), "front": set()}
    seen_bins: set[int] = set()
    flags: list[tuple[int, int, bool]] = []
    rots: list[float] = []
    real_b = cv._build_basis_kernel
    real_rot = cv.ndimage_rotate

    def bb(ri, d, use_idx, dr, kernels, kH, kW, ps, K, **kw):
        assert kw.get("box_parity") == "odd"
        seen_bins.add(int(ri))
        seen_nodes["front" if kH == BOX_F else "back"].add(int(d))
        return real_b(ri, d, use_idx, dr, kernels, kH, kW, ps, K, **kw)

    monkeypatch.setattr(cv, "_build_basis_kernel", bb)
    monkeypatch.setattr(cv, "ndimage_rotate", lambda *a, **kw: (rots.append(round(a[1], 6)), real_rot(*a, **kw))[1])
    odd = _render(t, img, depth, box_parity="odd")
    assert np.isfinite(odd[1]).all() and odd[1].tobytes() != leg[1].tobytes()
    assert abs(odd[1].sum() / leg[1].sum() - 1.0) < 0.02
    assert seen_bins == set(range(R))                           # 12 radial bins reached
    assert seen_nodes["back"] == set(range(D)) or seen_nodes["back"] >= set(range(1, D - 1))
    assert len(seen_nodes["front"]) >= 2
    expect = {round(-(((a + 0.5) * (2 * np.pi / 8) - np.pi) * 180.0 / np.pi + 90.0), 6) for a in range(8)}
    assert set(rots) == expect                                  # 8 wedges, rot_deg unchanged


@pytest.mark.slow
def test_render_odd_equals_legacy_at_native_ps():
    """ps >= 0.95 (ref = frame width): no zoom, and no synthetic kernel trips
    the content test, so odd == legacy byte for byte (F10)."""
    img, depth = _scene()
    t = _tensor(W_)
    a = _render(t, img, depth)
    b = _render(t, img, depth, box_parity="odd")
    assert a[1].tobytes() == b[1].tobytes() and a[0].tobytes() == b[0].tobytes()


def test_run_render_pipeline_passes_box_parity_only_when_not_legacy(tmp_path, monkeypatch):
    from PIL import Image

    from summicron.depth import estimate as est
    from tests.fixtures.synthetic_tensor_v2 import write_synthetic_tensor_v2

    npz = write_synthetic_tensor_v2(tmp_path / "v2.npz")
    n = 48
    Image.fromarray(np.full((n, n, 3), 40, np.uint8), "RGB").save(tmp_path / "in.png")
    monkeypatch.setattr(est, "extract_lidar_depth",
                        lambda p, target_hw=None, **kw: np.full((n, n), 2.0, np.float32))

    class _Stop(Exception):
        pass

    for parity, expect in (("legacy", False), ("odd", True)):
        seen: dict = {}

        def spy(*a, **kw):
            seen.update(kw)
            raise _Stop

        monkeypatch.setattr(cv, "render", spy)
        opts = RenderOptions(
            image_path=tmp_path / "in.png", tensor_path=npz, focus_xy=(0.5, 0.5),
            depth_source="lidar", depth_guided="off", depth_mapping="diopter", depth_gain=1.0,
            hdr_source="none", tonemap="ci", box_parity=parity, save=False,
            out_dir=tmp_path / "out")
        with pytest.raises(_Stop):
            cv._run_render_pipeline(opts)
        assert ("box_parity" in seen) is expect
        if expect:
            assert seen["box_parity"] == "odd"


# ---------------------------------------------------------------------------
# engines: refused until tier C; ON hands off to the reference first
# ---------------------------------------------------------------------------

# s37 C1 (DEP-C3): test_odd_is_refused_on_tiled_and_gpu and
# test_engine_stubs_raise_on_non_legacy moved verbatim, split per engine, to
# tests/unit/test_s37_odd_engine_tiled.py and tests/unit/test_s37_odd_engine_gpu.py.


@pytest.mark.slow
def test_occlusion_on_with_tiled_runs_on_reference_honouring_odd(monkeypatch):
    img, depth = _scene(32, 24)
    t = _tensor(40)                                           # ps 0.8
    kinds: list[str] = []
    real_b = cv._build_basis_kernel

    def bb(*a, **kw):
        kinds.append(kw.get("box_parity", "legacy"))
        return real_b(*a, **kw)

    monkeypatch.setattr(cv, "_build_basis_kernel", bb)
    leg = _render(t, img, depth, occlusion_compositing="on", engine="tiled")
    assert set(kinds) == {"legacy"}
    kinds.clear()
    odd = _render(t, img, depth, occlusion_compositing="on", engine="tiled", box_parity="odd")
    assert "odd" in kinds
    assert np.isfinite(odd[1]).all() and odd[1].tobytes() != leg[1].tobytes()
    assert abs(odd[1].sum() / leg[1].sum() - 1.0) < 0.03
    assert any("engine" in m and "occlusion" in m.lower() for m in odd[2]) or odd[2] == leg[2]


@pytest.mark.slow
def test_occlusion_on_odd_threads_parity_through_every_builder_path(monkeypatch):
    """occlusion ON + box_parity='odd' at an even zoomed side: every non-S2
    ``_build_basis_kernel`` call (OVER scatter and ON gather, attributed by
    caller) carries box_parity='odd'; a planted point-like traced node takes
    the wedge rotation in ``_over_scatter_slab`` under odd, and the delta
    branch under legacy (negative control)."""
    import sys

    from scipy import ndimage

    img, depth = _scene(32, 24)
    t = _tensor(40)                                           # ps 0.8: even zoomed sides
    k = np.array(t["kernels"])
    c = BOX_B // 2
    k[:, 1:] = 0.0                                            # planted point-like traced nodes
    k[:, 1:, c, c] = 1.0
    t["kernels"] = k
    calls: list[tuple[str, str, bool]] = []                   # (caller, parity, is_s2)
    rot_callers: list[str] = []
    real_b, real_rot = cv._build_basis_kernel, ndimage.rotate

    def bb(*a, **kw):
        caller = sys._getframe(1).f_code.co_name
        calls.append((caller, kw.get("box_parity", "legacy"), bool(a[2]) and a[1] == 0))
        return real_b(*a, **kw)

    def rot(*a, **kw):
        rot_callers.append(sys._getframe(1).f_code.co_name)
        return real_rot(*a, **kw)

    monkeypatch.setattr(cv, "_build_basis_kernel", bb)
    monkeypatch.setattr(ndimage, "rotate", rot)

    def run(**kw):
        calls.clear()
        rot_callers.clear()
        out = _render(t, img, depth, occlusion_compositing="on", **kw)
        return out, list(calls), list(rot_callers)

    leg, lcalls, lrot = run()
    odd, ocalls, orot = run(box_parity="odd")
    assert np.isfinite(odd[0]).all() and np.isfinite(leg[0]).all()
    assert all(par == "legacy" for _, par, _ in lcalls)
    by = {}
    for caller, par, s2 in ocalls:
        if not s2:
            by.setdefault(caller, set()).add(par)
    assert "_over_scatter_slab" in by, sorted(by)
    assert by["_over_scatter_slab"] == {"odd"}, by
    assert any(cl != "_over_scatter_slab" for cl in by), by       # the ON gather path ran
    assert all(v == {"odd"} for v in by.values()), by
    # planted point-like node: wedges under odd, delta branch under legacy
    assert lrot.count("_over_scatter_slab") == 0, lrot
    assert orot.count("_over_scatter_slab") > 0, orot


@pytest.mark.slow
def test_occlusion_on_under_tent_and_odd(monkeypatch):
    img, depth = _scene(32, 24)
    t = _tensor(40)
    flagged: list[str] = []
    import summicron.render._layered_composite as lc
    real = lc._over_scatter_slab

    def spy(**kw):
        flagged.append(kw.get("box_parity", "legacy"))
        return real(**kw)

    monkeypatch.setattr(lc, "_over_scatter_slab", spy)
    leg = _render(t, img, depth, occlusion_compositing="on")
    both = _render(t, img, depth, occlusion_compositing="on", back_blend="tent", box_parity="odd")
    assert np.isfinite(both[1]).all()
    assert abs(both[1].sum() / leg[1].sum() - 1.0) < 0.03
    assert flagged and "odd" in flagged


@pytest.mark.slow
def test_native_ps_odd_equals_legacy_on_real_v3clean_tensor():
    f = V3CLEAN / "psf_lens50_doublegauss_fu0.4.npz"
    if not f.exists():
        pytest.skip("v3clean tensor absent")
    t = cv.load_tensor(f)
    w, h = 48, 32
    t["corpus_ref_long_edge"] = np.int64(w)               # ps = 1: native
    img, depth = _scene(w, h)
    a = _render(t, img, depth)
    b = _render(t, img, depth, box_parity="odd")
    assert a[1].tobytes() == b[1].tobytes()
