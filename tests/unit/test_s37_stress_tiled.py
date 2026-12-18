"""s37 Tier C, package C4 (locked-spec-s37-engines.md section 2.4, section 3 C4):
the STRESS family of the tiled engine on the v3 grid under
``back_blend="tent"`` and ``box_parity="odd"``, gated by the 0.5.2 ratio rule

    (tiled error vs float64 truth) / (reference error vs the same truth) <= 1.5

on p99.9 of e, full frame AND the field-edge annulus. The per-pixel max is
printed, never gated. The truth is ``tests/fixtures/s37_truth.py`` (parity- and
tent-aware, both blocks, R10.4 through ``cv._basis_is_delta``, the product's
Q-C1 ``trans`` builder, the diopter-knee alphas written in the fixture).

Rows (every one under tent + odd on a synthetic v3-grid tensor: R1 back node
literals, field-varying non-symmetric back kernels in the shipped 183 box, the
SHIPPED front block of the lens; back Z 66 / front Z 90 (lens 35) at the 2048
scale, so both blocks of lens 35 are EVEN):

* the s33 gather-level family at unreduced amplitudes (forced tiles and
  production N), the dense HDR 16x field, the 1e3 extreme light, lens 50 LDR
  peak dense on a small frame;
* the s35 ``STRESS_FRONT`` family (G-C9 verbatim: CONTROL rows reported, FRONT
  rows at max(1.5, same-scene CONTROL ratio, gather-level ratio), OB-16 peak
  rows assert the refusal on the reference and the engine) plus the ps 1.0 and
  mixed-N rows per lens;
* the four tent rows: a light on a back node, at a back tent midpoint, on a
  front node and at a front tent midpoint, at the l1g8_hdr16 amplitude;
* one row per lens on the real v3clean files (skip when absent).

Validity (section 2.4(c), hard): truth agreement on a non-stress case per lens
(reference vs truth p99.9 <= 1e-6, full frame and annulus), planted
``truth + k*(ref - truth)`` fails at k = 2 and passes at k = 1, the planted
parity and weight controls (more than 10x), preconditions per row. A
reference render-gate trip is reported by name (OC-8 style), never dropped.

Fast tests need no render; every render row is slow.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import summicron
import summicron.render.convolve as cv
from tests.fixtures import s37_truth as T

ROOT = Path(__file__).resolve().parents[2]
TREE = str(ROOT)
V3CLEAN = ROOT / "runs" / "s37" / "tensors" / "v3clean"
ENGINE = "tiled"
LENSES = ("35", "50")


def _assert_tree():
    assert summicron.__file__ is not None
    assert summicron.__file__.startswith(TREE + "/"), (
        f"wrong tree: summicron loaded from {summicron.__file__}")


# ---------------------------------------------------------------------------
# FAST: the fixture itself (no render)
# ---------------------------------------------------------------------------

def test_precond_summicron_tree():
    _assert_tree()


def test_fixture_knee_default_is_the_product_constant():
    assert T.KNEE_DEFAULT == cv.D_KNEE_DIOPTERS_V12


def test_fixture_signature_and_legacy_delta_is_content_keyed():
    """``truth_gather_s37`` hands ``box_parity`` to the builder only under
    odd, and uses ``cv._basis_is_delta``: a planted point-like node is a
    delta under legacy (content test) and a wedge node under odd (R10.4)."""
    t = T.tiny_v3_tensor()
    kb = t["kernels"]
    assert cv._basis_is_delta(kb, 3, 4, kb[3, 4], "legacy") is True
    assert cv._basis_is_delta(kb, 3, 4, kb[3, 4], "odd") is False
    assert cv._basis_is_delta(kb, 3, 0, kb[3, 0], "odd") is True
    with pytest.raises(ValueError):
        T.truth_gather_s37({}, box_parity="even")


def test_precond_synth_tensor_is_v3_grid_with_shipped_front():
    from summicron.render._artifacts import KERNELS_FRONT_SHA256
    import hashlib
    for lens in LENSES:
        t = T.v3_synth_tensor(lens)
        od = np.asarray(t["object_distances_m"])
        assert od.shape == (11,) and od[0] == pytest.approx(0.7)
        assert np.allclose(od, [0.7, 0.7527, 0.8140, 0.8861, 0.9722, 1.0769, 1.2069, 1.5909,
                                2.3333, 4.375, 20.0], atol=2e-4)
        assert t["kernels"].shape == (12, 11, 183, 183)
        # node 0 an exact centred delta, nodes 1.. non-symmetric
        assert t["kernels"][:, 0].sum() == pytest.approx(12.0) and t["kernels"][0, 0, 91, 91] == 1.0
        k = t["kernels"][5, 4]
        assert not np.allclose(k, k[::-1]) and not np.allclose(k, k[:, ::-1])
        # the shipped front block, byte for byte
        sha = hashlib.sha256(np.ascontiguousarray(t["front"]["kernels"]).tobytes()).hexdigest()
        assert sha == KERNELS_FRONT_SHA256[lens]


@pytest.mark.parametrize("lens", LENSES)
def test_precond_geometry_is_even_z_at_2048(lens):
    t = T.v3_synth_tensor(lens)
    assert T.even_z(183, T.PS_2048) and T.scaled_k(183, T.PS_2048) == 67
    fb = int(t["front"]["box"])
    assert T.scaled_k(fb, T.PS_2048) == (91 if lens == "35" else 87)
    assert T.even_z(fb, T.PS_2048) == (lens == "35")


@pytest.mark.parametrize("kind", list(T.TENT_ROWS))
@pytest.mark.parametrize("lens", LENSES)
def test_precond_tent_row_weights(kind, lens):
    """The row's depth lands exactly on a node (one slab / one front row at
    weight 1) or exactly at a tent midpoint (two at 0.5)."""
    sc = T.tent_row_scene(kind, lens)
    rfs = sc["rfs"]
    assert min(rfs) >= 0.6 and max(rfs) <= 0.98, (min(rfs), max(rfs))
    assert len(rfs) >= 8
    side, idx = T.TENT_ROWS[kind]
    t = sc["t"]
    z = np.full((4, 4), np.float32(sc["z_row"]), dtype=np.float32)
    if side == "back":
        w = cv.compute_slab_weights_tent(z, t["object_distances_m"])[:, 0, 0]
        top = np.sort(w)[::-1]
    else:
        from summicron.render import _front
        od_f = np.concatenate(([float(t["object_distances_m"][0])],
                               np.asarray(t["front"]["object_distances_m"], dtype=np.float64)))
        part = _front.TentFrontPartition(z, np.ones((4, 4), bool), od_f)
        w = np.array([part.row(j)[0, 0] for j in range(part.shape[0])])
        top = np.sort(w)[::-1]
    if float(idx).is_integer():
        assert top[0] > 0.999 and top[1] < 1e-3, (kind, top[:3])
    else:
        assert abs(top[0] - 0.5) < 5e-3 and abs(top[1] - 0.5) < 5e-3, (kind, top[:3])
    assert (side == "front") == bool(sc["mask"].any())


# FAST: planted errors on synthetic arrays and on a tiny real gather

def _planted_arrays(seed=7):
    rng = np.random.default_rng(seed)
    truth = 1.0 + rng.uniform(0.0, 1.0, (64, 80, 3))
    err = rng.uniform(1e-7, 5e-5, (64, 80, 3)) * rng.choice([-1.0, 1.0], (64, 80, 3))
    return truth, truth + err


def test_planted_render_k2_fails_tiled_rule_and_k1_passes():
    truth, ref = _planted_arrays()
    res = T.assert_render_ratio(truth, ref, ref.copy(), "planted k=1", ceiling=T.TILED_RATIO_CEILING)
    for reg in ("full", "edge"):
        assert res[reg]["ratio"][1] == pytest.approx(1.0) and res[reg]["ref"][0] > 0.0
    with pytest.raises(AssertionError):
        T.assert_render_ratio(truth, ref, truth + 2.0 * (ref - truth), "planted k=2",
                              ceiling=T.TILED_RATIO_CEILING)


def test_planted_render_k8_fails_gpu_rule_k2_passes_it():
    truth, ref = _planted_arrays(seed=8)
    T.assert_render_ratio(truth, ref, truth + 2.0 * (ref - truth), "planted k=2 gpu",
                          ceiling=T.GPU_RATIO_CEILING)
    with pytest.raises(AssertionError):
        T.assert_render_ratio(truth, ref, truth + 8.0 * (ref - truth), "planted k=8",
                              ceiling=T.GPU_RATIO_CEILING)


def test_planted_render_per_pixel_max_is_reported_not_gated():
    truth, ref = _planted_arrays(seed=10)
    got = ref.copy()
    got[3, 5, 0] = truth[3, 5, 0] + 1e6
    res = T.assert_render_ratio(truth, ref, got, "spike row", ceiling=T.TILED_RATIO_CEILING)
    assert res["full"]["eng"][0] > 1e3


def _tiny_gather():
    t = T.tiny_v3_tensor()
    img, depth, _m = T.tiny_scene()
    kw = T.gather_kw(img, depth, tensor=t, K=17, ps=0.5, gain=2.0)
    ref5, _ = T.run_engine_gather("reference", kw)
    return t, depth, kw, ref5


def _planted5(kw, ref5, k):
    td, tb = T.truth_gather_s37(kw, box_parity="odd")
    return (td + k * (ref5[0] - td), tb + k * (ref5[1] - tb), ref5[2], ref5[3], ref5[4])


@pytest.mark.slow
def test_planted_gather_k1_passes_k2_fails_tiled_k8_fails_gpu():
    """The gather-level assert function itself (``assert_stress_s37``) on a
    tiny real gather: truth + k*(ref - truth) at k = 1 passes both rules,
    k = 2 fails the tiled rule (and passes the gpu rule), k = 8 fails both."""
    _t, _d, kw, ref5 = _tiny_gather()
    res = T.assert_stress_s37(kw, ref5, _planted5(kw, ref5, 1.0), "planted k=1",
                              box_parity="odd", ceiling=T.TILED_RATIO_CEILING)
    for reg in ("full", "edge"):
        assert res[reg]["ratio"][1] == pytest.approx(1.0, abs=0.05) and res[reg]["ref"][1] > 0
    with pytest.raises(AssertionError):
        T.assert_stress_s37(kw, ref5, _planted5(kw, ref5, 2.0), "planted k=2",
                            box_parity="odd", ceiling=T.TILED_RATIO_CEILING)
    T.assert_stress_s37(kw, ref5, _planted5(kw, ref5, 2.0), "planted k=2 gpu",
                        box_parity="odd", ceiling=T.GPU_RATIO_CEILING)
    with pytest.raises(AssertionError):
        T.assert_stress_s37(kw, ref5, _planted5(kw, ref5, 8.0), "planted k=8",
                            box_parity="odd", ceiling=T.GPU_RATIO_CEILING)


def test_sensitivity_truth_self_consistency_tiny_gather():
    """The truth is round-off-close to the reference on a tiny frame at an
    even-Z scale under tent + odd (section 2.4(c)(a))."""
    _t, _d, kw, ref5 = _tiny_gather()
    res = T.stress_ratio_s37(kw, ref5, ref5, box_parity="odd")
    for reg in ("full", "edge"):
        assert res[reg]["ref"][1] <= T.REF_TRUTH_BOUND, (reg, res[reg]["ref"])


def test_sensitivity_wrong_truth_is_caught_before_the_ratio():
    """``ref_truth_bound`` fails when the reference is not round-off-close to
    the truth (a planted 1e-3 relative error in the reference), BEFORE any
    ratio is judged."""
    _t, _d, kw, ref5 = _tiny_gather()
    bad = (ref5[0] * np.float32(1.001), ref5[1], ref5[2], ref5[3], ref5[4])
    with pytest.raises(AssertionError, match="WRONG TRUTH"):
        T.assert_stress_s37(kw, bad, bad, "planted wrong truth", box_parity="odd",
                            ceiling=T.TILED_RATIO_CEILING, ref_truth_bound=T.REF_TRUTH_BOUND)
    T.assert_stress_s37(kw, ref5, ref5, "honest reference", box_parity="odd",
                        ceiling=T.TILED_RATIO_CEILING, ref_truth_bound=T.REF_TRUTH_BOUND)


def test_planted_parity_control_gather():
    """A truth built with legacy parity against a reference rendered with
    odd is more than 10x off the parity-aware truth (even Z)."""
    _t, _d, kw, ref5 = _tiny_gather()
    ref = (ref5[0] + ref5[1]).astype(np.float32)
    good = T._err(ref, sum(T.truth_gather_s37(kw, box_parity="odd")), None)[1]
    bad = T._err(ref, sum(T.truth_gather_s37(kw, box_parity="legacy")), None)[1]
    print(f"[s37-control] parity: aware {good:.3g} legacy-truth {bad:.3g} ratio {bad / good:.3g}")
    assert bad > 10.0 * good, (good, bad)


def test_planted_weight_control_gather():
    """A truth with legacy weights against a tent reference is more than
    10x off the tent-weight truth."""
    t, depth, kw, ref5 = _tiny_gather()
    ref = (ref5[0] + ref5[1]).astype(np.float32)
    good = T._err(ref, sum(T.truth_gather_s37(kw, box_parity="odd")), None)[1]
    kwl = dict(kw, slab_w=cv.compute_slab_weights(depth, t["object_distances_m"]))
    bad = T._err(ref, sum(T.truth_gather_s37(kwl, box_parity="odd")), None)[1]
    print(f"[s37-control] weights: aware {good:.3g} legacy-weight truth {bad:.3g} ratio {bad / good:.3g}")
    assert bad > 10.0 * good, (good, bad)


def test_precond_bank_node_names_the_front_node():
    """E3: a one-row sliced front bank is judged on ``bank_node``, not on
    index 0 of the view: a planted point-like kernel in view slot 0 is a
    wedge kernel under odd unless bank_node names the true delta row 0."""
    t = T.tiny_v3_tensor()
    kf = t["front"]["kernels"][:, 3:4]            # view slot 0 holds front node 3 (planted)
    kb = kf[0, 0]
    assert cv._basis_is_delta(kf, 0, 3, kb, "odd") is False       # a front node: never a delta
    assert cv._basis_is_delta(kf, 0, 0, kb, "odd") is False       # not strict-centred raw: not a delta


# ---------------------------------------------------------------------------
# SLOW: render-level controls and truth agreement
# ---------------------------------------------------------------------------

def _tiny_render(back_blend="tent", box_parity="odd"):
    import contextlib
    import io
    t = T.tiny_v3_tensor()
    img, depth, mask = T.tiny_scene()
    with contextlib.redirect_stdout(io.StringIO()):
        _u8, lin = cv.render(img, dict(t), depth_m=depth, hdr_source="none", bright_thresh=0.5,
                             bright_stamp_gain=2.0, occlusion_compositing="off",
                             front_focus=True, front_mask=mask, back_blend="tent", box_parity="odd")
    return t, img, depth, mask, lin


@pytest.mark.slow
def test_planted_render_parity_and_weight_controls_front():
    """Render level, both blocks: the parity-aware tent truth is round-off
    close (<= 1e-6); a legacy-parity truth and a legacy-weight truth are each
    more than 10x off, full frame and annulus."""
    from tests.fixtures import tolerance as tol
    t, img, depth, mask, lin = _tiny_render()
    ann = tol.annulus_mask(*lin.shape[:2])
    kw = dict(depth_m=depth, front_mask=mask, bright_thresh=0.5, bright_stamp_gain=2.0)
    good = T.truth_render_s37(img, dict(t), back_blend="tent", box_parity="odd", **kw)
    g_full, g_edge = T._err(lin, good, None)[1], T._err(lin, good, ann)[1]
    assert g_full <= T.REF_TRUTH_BOUND and g_edge <= T.REF_TRUTH_BOUND, (g_full, g_edge)
    for label, (bb, bp) in {"parity": ("tent", "legacy"), "weights": ("legacy", "odd")}.items():
        bad = T.truth_render_s37(img, dict(t), back_blend=bb, box_parity=bp, **kw)
        b_full, b_edge = T._err(lin, bad, None)[1], T._err(lin, bad, ann)[1]
        print(f"[s37-control] render {label}: aware ({g_full:.3g},{g_edge:.3g}) "
              f"wrong ({b_full:.3g},{b_edge:.3g})")
        assert b_full > 10.0 * g_full and b_edge > 10.0 * g_edge, (label, g_full, g_edge, b_full, b_edge)


@pytest.mark.slow
@pytest.mark.parametrize("lens", LENSES)
def test_sensitivity_truth_agreement(lens):
    """Section 2.4(c)(a): on one NON-stress fg-type case per lens under
    tent + odd at an even-Z scale, reference-vs-truth p99.9 e <= 1e-6, full
    frame AND annulus. Above that the truth is not round-off-close: STOP."""
    from tests.fixtures import tolerance as tol
    from tests.unit import test_s35_front_stress as s35
    sc = T.agreement_scene(lens)
    ref, lines, stats = T.render_cached("reference", sc)
    s35._assert_front_preconditions(sc, stats, lines)
    truth = T.scene_truth(sc)
    ann = tol.annulus_mask(sc["h"], sc["w"])
    full, edge = T._err(ref, truth, None), T._err(ref, truth, ann)
    print(f"[s37-stress] truth agreement lens {lens}: full (max,p99.9)=({full[0]:.3g},{full[1]:.3g}) "
          f"edge=({edge[0]:.3g},{edge[1]:.3g})")
    assert full[1] <= T.REF_TRUTH_BOUND and edge[1] <= T.REF_TRUTH_BOUND, (
        f"STOP: reference vs truth p99.9 above {T.REF_TRUTH_BOUND:g}: {full} {edge}")


# ---------------------------------------------------------------------------
# SLOW: the s33 gather-level family under tent + odd
# ---------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.parametrize("geom", [(260, 220), (700, 640)])
@pytest.mark.parametrize("lens", LENSES)
def test_sensitivity_gather_truth_agreement_twin(lens, geom):
    """Section 2.4(c)(a) for the gather-level geometries: a stress row is above
    1e-6 by definition (float32 round-off at L1 gain >= 8 / HDR lights), so the
    bound is held on the non-stress twin (same chart, amplitude 1, L1 gain 2).
    DEVIATION reported: the spec text 'per row' cannot hold for the stress
    amplitudes themselves."""
    T.twin_agreement(T.twin_kw(*geom, lens), f"lens {lens} {geom}")


@pytest.mark.slow
@pytest.mark.parametrize("name", list(T.GATHER_STRESS))
@pytest.mark.parametrize("lens", LENSES)
def test_gather_stress_forced_tiles(lens, name):
    """K = 67 (back Z 66), N = 96 on a 260 x 220 frame (3 x 3 non-multiple tiles)."""
    kw = T.gather_stress_case(name, 260, 220, lens)
    T.gather_row(ENGINE, kw, f"{name} 260x220 N=96 lens {lens}", tile_n=96)


@pytest.mark.slow
@pytest.mark.parametrize("name", list(T.GATHER_STRESS))
@pytest.mark.parametrize("lens", LENSES)
def test_gather_stress_production_n(lens, name):
    """Production N (324) on a 700 x 640 frame holding 3 x 3 tiles."""
    kw = T.gather_stress_case(name, 700, 640, lens)
    T.gather_row(ENGINE, kw, f"{name} 700x640 N=324 lens {lens}")


_PS_K17 = 16.0 / 183.0      # back Z 16 (even), K 17


@pytest.mark.slow
@pytest.mark.parametrize("hw", [(130, 110), (110, 130)])
@pytest.mark.parametrize("lens", LENSES)
def test_gather_hdr16_dense_light_field(lens, hw):
    """Ten 3x3 16x lights on a noise frame at L1 gain 2 (dense-highlight family)."""
    h, w = hw
    rng = np.random.default_rng(11)
    img = T.noise_image(h, w, 11)
    for _ in range(10):
        y, x = int(rng.integers(1, h - 4)), int(rng.integers(1, w - 4))
        img[y:y + 3, x:x + 3] = 16.0
    t = T.v3_synth_tensor(lens)
    kw = T.gather_kw(img, T.ramp_depth(h, w, t["object_distances_m"]), tensor=t, K=17,
                     ps=_PS_K17, gain=2.0)
    T.gather_row(ENGINE, kw, f"hdr16 dense lens {lens} {hw}", tile_n=43)


@pytest.mark.slow
@pytest.mark.parametrize("lens", LENSES)
def test_gather_extreme_highlight_1e3(lens):
    """The 1000x single light (the 1e5x light is out of scope)."""
    h, w = 90, 80
    img = T.noise_image(h, w, 1, 0.0, 0.5)
    img[44:47, 38:41] = 1e3
    t = T.v3_synth_tensor(lens)
    od = t["object_distances_m"]
    depth = np.broadcast_to(np.geomspace(od[0], od[-1], w, dtype=np.float32)[None, :], (h, w)).copy()
    kw = T.gather_kw(img, depth, tensor=t, K=17, ps=_PS_K17, gain=2.0)
    T.gather_row(ENGINE, kw, f"extreme amp 1000 lens {lens}", tile_n=40)


@pytest.mark.slow
@pytest.mark.parametrize("hw", [(360, 320), (320, 360)])
def test_gather_lens50_ldr_peak_dense_small_frame(hw):
    """16 lights on a 360 x 320 frame, lens 50 LDR peak stamp, N = 128."""
    from tests.unit.test_s33_tiled_field_character import build_chart
    t = T.v3_synth_tensor("50")
    img, depth, _ = build_chart(*hw, 1.0, n_lights=16, tensor=t)
    kw = T.gather_kw(img, depth, tensor=t, K=67, ps=T.PS_2048, gain=None)
    ref5, _ = T.run_engine_gather("reference", kw)
    assert float(ref5[1].max()) > 0.01
    T.gather_row(ENGINE, kw, f"lens50 ldr_peak dense {hw}", tile_n=128)


# ---------------------------------------------------------------------------
# SLOW: the s35 STRESS_FRONT family (G-C9) under tent + odd
# ---------------------------------------------------------------------------

def _front_rows():
    from tests.unit import test_s35_front_stress as s35
    out = []
    for lens in LENSES:
        for name in s35.STRESS_FRONT:
            only = s35.LENS_ONLY.get(name)
            if only and lens not in only:
                continue
            out.append(pytest.param(lens, name, id=f"lens{lens}-{name}"))
    return out


@pytest.mark.slow
@pytest.mark.parametrize("lens,name", _front_rows())
def test_stress_family_front_layers(lens, name):
    T.front_row(ENGINE, name, lens, "small")


@pytest.mark.slow
@pytest.mark.parametrize("lens", LENSES)
def test_stress_scale_row_pix_scale_1(lens):
    """pix_scale 1.0 (front K 251 / 243, N = 512): nothing is zoomed, so odd
    equals legacy there; the row still runs end to end under tent."""
    from tests.unit import test_s35_front_stress as s35
    sc = T.front_stress_scene(lens, "l1g8_hdr16", "ps1", control=False)
    s35._assert_ps1_scale(lens, sc)
    T.front_row(ENGINE, "l1g8_hdr16", lens, "ps1")


@pytest.mark.slow
@pytest.mark.parametrize("lens", LENSES)
def test_stress_scale_row_mixed_n(lens):
    """Mixed N: front K > 99 (N 512) with back K <= 99 (N 324) in ONE render."""
    from tests.unit import test_s35_front_stress as s35
    sc = T.front_stress_scene(lens, "l1g8_hdr16", "mixed", control=False)
    s35._assert_mixed_scale(lens, sc)
    T.front_row(ENGINE, "l1g8_hdr16", lens, "mixed")


@pytest.mark.parametrize("lens,name", _front_rows())
def test_precond_stress_scene_builders(lens, name):
    """Every FRONT scene has front pixels and every CONTROL none; the 2048
    scale is the even-Z one on the back block."""
    sc_f = T.front_stress_scene(lens, name, "small", control=False)
    sc_c = T.front_stress_scene(lens, name, "small", control=True)
    assert sc_f["mask"].any() and not sc_c["mask"].any()
    assert sc_f["t"]["kernels"].shape[2] == 183
    assert T.scaled_k(183, sc_f["ps_target"]) == 67 and T.even_z(183, sc_f["ps_target"])
    assert sc_f["t"]["front"]["kernels"].shape[2] == int(sc_f["t"]["front"]["box"])


# ---------------------------------------------------------------------------
# SLOW: the four tent rows (section 2.4(d))
# ---------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.parametrize("kind", list(T.TENT_ROWS))
@pytest.mark.parametrize("lens", LENSES)
def test_tent_rows(lens, kind):
    T.tent_row(ENGINE, kind, lens)


# ---------------------------------------------------------------------------
# SLOW: one row per lens on the real v3clean file
# ---------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.parametrize("lens", LENSES)
def test_real_v3clean_row(lens):
    import json
    man = V3CLEAN / "manifest.json"
    if not man.exists():
        pytest.skip(f"v3clean manifest not present: {man}")
    entry = json.loads(man.read_text())["tensors"][lens]
    p = V3CLEAN / Path(entry["file"]).name
    if not p.exists():
        pytest.skip(f"v3clean tensor not present: {p.name}")
    t = cv.load_tensor(p)
    T.front_row(ENGINE, "l1g8_hdr16", lens, "small", tensor=t)
