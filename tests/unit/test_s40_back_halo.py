"""s40 (0.5.5, Part H): unit and gate tests for ``back_halo``.

locked-spec-r9.md section 5 plus Amendment r9-A1. FAST rows exercise the pure
functions (mask weights, lsf_slope, the taper), the API validation and G-B on
tiny scenes. The synthetic gates (G-HR ... G-HSEAM) render the 768 / 512 x 2048
research scenes against float64 truths (``tests/fixtures/halo_truth.py``) and
are marked ``slow``; truths are cached on disk after the first run
(``S40_TRUTH_CACHE_DIR``).

Coder A's names used: ``render(back_halo=)``, ``_halo.mask_weights(dsrc, D_d)``,
``_halo.lsf_slope(tensor)``, ``_halo.spill_taper(out, depth_m, front_mask, focus_od, s_px)``,
``_resolve.resolve_back_halo(back_halo, occlusion, back_blend, engine)`` and the
``src_mask`` keyword of ``_layered_gather_diffuse``.
"""
from __future__ import annotations

import contextlib
import io
import warnings

import numpy as np
import pytest

from summicron.render import api
from summicron.render import convolve as cv
from tests.fixtures import halo_truth as ht
from tests.fixtures import s37_truth as s37

LENSES = ht.LENSES


def _halo():
    from summicron.render import _halo as h
    return h


# ---------------------------------------------------------------------------
# lsf_slope (spec "S from the tensor", check [m] 6.7206 / 6.6380 / 9.4682)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("lens", LENSES)
def test_lsf_slope_matches_the_measured_values(lens):
    s = float(_halo().lsf_slope(ht.tensor(lens)))
    assert s == pytest.approx(ht.S_2048_MEASURED[lens], abs=6e-4)
    assert s == pytest.approx(ht.lsf_slope_ref(ht.tensor(lens)), rel=1e-9)


def test_lsf_slope_scales_with_the_corpus_reference_edge():
    """S_2048 carries 2048 / corpus_ref_long_edge: doubling the reference edge halves S."""
    T = dict(ht.tensor("35"))
    T["corpus_ref_long_edge"] = np.int64(2 * int(T["corpus_ref_long_edge"]))
    assert float(_halo().lsf_slope(T)) == pytest.approx(0.5 * ht.S_2048_MEASURED["35"], abs=6e-4)


# ---------------------------------------------------------------------------
# H-a mask weights
# ---------------------------------------------------------------------------

def test_mask_weights_smoothstep_values():
    D = 0.5
    dsrc = np.array([-0.3, 0.0, 0.2, 0.25, 0.3, 0.35, 0.4, 0.8], np.float64)   # dsrc / D = -.6 ... 1.6
    m = np.asarray(_halo().mask_weights(dsrc, D))
    ref = ht.mask_weights_ref(dsrc, D)
    assert m.dtype == np.float32
    np.testing.assert_allclose(m, ref, atol=1e-6)
    assert m[0] == 0.0 and m[1] == 0.0          # front pixels (dsrc < 0) and the focus plane
    assert m[2] == 0.0                          # ratio 0.4 is the lower edge
    assert m[3] == pytest.approx(0.5, abs=1e-6)  # ratio 0.5 is the midpoint
    assert m[4] == 1.0 and m[-1] == 1.0         # ratio >= 0.6


def test_mask_weights_monotone_in_dsrc():
    d = np.linspace(-0.2, 1.2, 400)
    m = np.asarray(_halo().mask_weights(d, 0.9))
    assert (np.diff(m) >= -1e-7).all() and m.min() == 0.0 and m.max() == 1.0


# ---------------------------------------------------------------------------
# H-c taper: vs the independent transcription, and the structural properties
# ---------------------------------------------------------------------------

def _cliff_scene(h=48, w=2048, edge=1000, sd_near=-0.12, sd_far=-1.15, seed=3):
    rng = np.random.default_rng(seed)
    out = rng.uniform(0.1, 0.6, (h, w, 3)).astype(np.float32)
    sd = np.where(np.arange(w)[None, :] >= edge, sd_near, sd_far) * np.ones((h, 1))
    depth = (1.0 / (1.0 / 0.7 + sd)).astype(np.float32)
    return out, depth


@pytest.mark.parametrize("lens", LENSES)
def test_taper_matches_the_independent_transcription(lens):
    T = ht.tensor(lens)
    out, depth = _cliff_scene()
    fm = np.zeros(depth.shape, bool)
    # the sign convention of depth: sD = 1/z - 1/F, near arm at -0.12 D
    S_px = ht.lsf_slope_ref(T) * max(depth.shape) / 2048.0
    got = np.asarray(ht.call_taper(out, depth, fm, lens))
    ref = ht.taper_ref(out, depth, fm, float(T["object_distances_m"][0]), S_px)
    assert got.dtype == np.float32
    assert np.abs(got - ref).max() <= 1e-6
    assert not np.array_equal(got, out)          # the cliff does get a spill


def test_taper_is_the_identity_without_a_depth_cliff():
    out, depth = _cliff_scene(sd_near=-0.30, sd_far=-0.45)      # J = 0.15 < 0.4
    fm = np.zeros(depth.shape, bool)
    assert np.array_equal(ht.call_taper(out, depth, fm, "35"), out)


def test_taper_leaves_the_front_mask_untouched_and_never_sources_from_it():
    """G-HF (A2.5): near and far never contain front pixels, as sets, on a scene with near
    pixels and front pixels within reach (see ht.gate_hf_struct)."""
    for lens in LENSES:
        ok, detail = ht.gate_hf_struct(lens)
        assert ok, (lens, detail)
    # the fixture mutants do change the output, i.e. the check bites
    from unittest import mock
    from summicron.render import _halo
    for mut in (dict(exclude_fm=False), dict(exclude_fm=False, raw_sd=True), dict(far_keeps_fm=True)):
        with mock.patch.object(_halo, "spill_taper", ht.mutant_taper(**mut)):
            assert not ht.gate_hf_struct("35")[0], mut


def test_taper_is_zero_where_the_near_layer_is_at_focus():
    """G-H0D structural half: sigma = S_px * |sD_near| = 0 -> a == 0 -> the identity."""
    out, depth = _cliff_scene(sd_near=0.0, sd_far=-0.55)
    fm = np.zeros(depth.shape, bool)
    assert np.array_equal(ht.call_taper(out, depth, fm, "35"), out)


def test_taper_returns_float32_and_does_not_mutate_its_input():
    out, depth = _cliff_scene()
    keep = out.copy()
    got = ht.call_taper(out, depth, np.zeros(depth.shape, bool), "35")
    assert got.dtype == np.float32 and np.array_equal(out, keep)


# ---------------------------------------------------------------------------
# API: RenderOptions.back_halo
# ---------------------------------------------------------------------------

def _opts(**kw):
    return api.RenderOptions(image_path="x.heic", **kw)


def test_back_halo_default_is_auto_after_the_flip():
    assert _opts().back_halo == "auto"


@pytest.mark.parametrize("v", ["off", "on", "auto"])
def test_back_halo_accepts_the_three_values(v):
    assert _opts(back_halo=v).back_halo == v


@pytest.mark.parametrize("v", ["yes", "ON", "", None, True, 1])
def test_back_halo_rejects_anything_else(v):
    with pytest.raises((ValueError, TypeError)):
        _opts(back_halo=v)


def test_back_halo_on_refuses_occlusion_compositing_on():
    with pytest.raises(ValueError):
        _opts(back_halo="on", occlusion_compositing="on")


def test_back_halo_on_refuses_legacy_back_blend():
    with pytest.raises(ValueError):
        _opts(back_halo="on", back_blend="legacy")


@pytest.mark.parametrize("occ,blend", [("on", "tent"), ("off", "legacy"), ("on", "legacy")])
def test_back_halo_auto_resolves_silently_to_off(occ, blend, capsys):
    """A1.3: auto -> off, no note, whenever occlusion is on or the blend is legacy; the
    explicit "on" raises in the same cases."""
    from summicron.render import _resolve
    assert _resolve.resolve_back_halo("auto", occ, blend, "reference") == "off"
    assert "note:" not in capsys.readouterr().out
    with pytest.raises(ValueError):
        _resolve.resolve_back_halo("on", occ, blend, "reference")


def test_back_halo_resolution_on_the_reference_engine():
    from summicron.render import _resolve
    assert _resolve.resolve_back_halo("off", "off", "tent", "reference") == "off"
    assert _resolve.resolve_back_halo("on", "off", "tent", "reference") == "on"
    # auto stays a candidate (the effective engine's memory guard decides, spec section 1)
    assert _resolve.resolve_back_halo("auto", "off", "tent", "reference") in ("auto", "on")


# ---------------------------------------------------------------------------
# G-B: off is byte-identical; src_mask=None is byte-identical
# ---------------------------------------------------------------------------

def _tiny_render(**extra):
    T = s37.tiny_v3_tensor()
    img, depth, mask = s37.tiny_scene()
    u8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, lin = cv.render(u8, T, depth_m=depth, back_blend="tent", box_parity="odd",
                           front_focus=True, front_mask=mask, **extra)
    return np.asarray(lin)


def test_gb_off_is_byte_identical_to_the_default_render():
    base = _tiny_render()
    off = _tiny_render(back_halo="off")
    assert base.tobytes() == off.tobytes()


def test_gb_src_mask_none_is_byte_identical(monkeypatch):
    base = _tiny_render()
    orig = cv._layered_gather_diffuse

    def wrapped(**k):
        k["src_mask"] = None
        return orig(**k)
    monkeypatch.setattr(cv, "_layered_gather_diffuse", wrapped)
    assert _tiny_render().tobytes() == base.tobytes()


def _tiny(halo, **extra):
    """Reference render of the tiny depth-cliff scene (signed mode, empty front mask)."""
    T = s37.tiny_v3_tensor()
    img, depth = ht.tiny_cliff()
    kw = dict(depth_m=depth, back_blend="tent", box_parity="odd", hdr_source="macos",
              front_focus=True, front_mask=np.zeros(depth.shape, bool), back_halo=halo)
    kw.update(extra)
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, lin = cv.render(img, T, **kw)
    return np.asarray(lin)


def test_back_halo_is_visible_to_fast_on_a_depth_cliff():
    """P1-2 / A2.4: FAST sees back_halo. On a real depth cliff, ON differs from OFF, the masked
    gather received a source mask, the mask weights were evaluated, and the taper ran AND
    changed the frame. A mutant that drops the mask or the taper turns this red."""
    from unittest import mock
    from summicron.render import _halo
    seen = {"mask_kw": 0, "mask_w": 0, "taper": 0, "taper_changed": False}
    og, om, ot = cv._layered_gather_diffuse, _halo.mask_weights, _halo.spill_taper

    def gather(**k):
        if k.get("src_mask") is not None:
            seen["mask_kw"] += 1
        return og(**k)

    def mask(*a, **k):
        seen["mask_w"] += 1
        return om(*a, **k)

    def taper(out, *a, **k):
        seen["taper"] += 1
        res = ot(out, *a, **k)
        seen["taper_changed"] = not np.array_equal(res, out)
        return res

    off = _tiny("off")
    with mock.patch.object(cv, "_layered_gather_diffuse", gather), \
            mock.patch.object(_halo, "mask_weights", mask), \
            mock.patch.object(_halo, "spill_taper", taper):
        on = _tiny("on")
    assert not np.array_equal(on, off)
    assert seen["mask_kw"] >= 1 and seen["mask_w"] >= 1, seen
    assert seen["taper"] == 1 and seen["taper_changed"], seen


def test_halo_is_a_noop_on_flat_depth():
    """M == 1 everywhere and no near class: ON is byte-identical to OFF on a flat-depth scene."""
    T = s37.tiny_v3_tensor()
    rng = np.random.default_rng(1)
    img = rng.uniform(0, 1, (48, 64, 3)).astype(np.float32)
    flat = np.full((48, 64), float(1.0 / (1.0 / 0.7 - 0.4)), np.float32)
    outs = []
    for halo in ("off", "on"):
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, lin = cv.render(img, T, depth_m=flat, back_blend="tent", box_parity="odd",
                               hdr_source="macos", front_focus=True,
                               front_mask=np.zeros(flat.shape, bool), back_halo=halo)
        outs.append(np.asarray(lin).tobytes())
    assert outs[0] == outs[1]


def test_fold_mode_on_raises_and_auto_is_off():
    """A2.2: front_focus=False (folded mapping): explicit "on" raises, auto resolves to off."""
    from summicron.render import _resolve
    assert _resolve.resolve_back_halo("auto", "off", "tent", "reference", front_focus=False) == "off"
    with pytest.raises(ValueError):
        _resolve.resolve_back_halo("on", "off", "tent", "reference", front_focus=False)
    img, depth = ht.tiny_cliff()
    with pytest.raises(ValueError):
        cv.render(img, s37.tiny_v3_tensor(), depth_m=depth, back_blend="tent", box_parity="odd",
                  hdr_source="macos", front_focus=False, back_halo="on")


def _v1_tensor():
    """The tiny tensor as a schema-1.0 dict (no front block): the signed mapping cannot run."""
    T = dict(s37.tiny_v3_tensor())
    for k in ("front", "signed"):
        T.pop(k, None)
    T["schema_version"] = "1.0"
    return T


def _cliff_render(T, halo, *, front_focus, notes=None):
    img, depth = ht.tiny_cliff()
    kw = dict(depth_m=depth, back_blend="tent", box_parity="odd", hdr_source="macos",
              front_focus=front_focus, back_halo=halo)
    if front_focus:
        kw["front_mask"] = np.zeros(depth.shape, bool)
    if notes is not None:
        kw["on_progress"] = notes.append
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(cv.render(img, T, **kw)[1])


@pytest.mark.parametrize("which", ["flag_off", "v1_tensor"])
def test_fold_mode_is_decided_by_the_mapping_that_runs(which):
    """Auditor fix 1 (A2.2): the resolver sees the signed mapping, not the flag. With the
    folded mapping running (front_focus False, or a schema-1.0 tensor with the flag True),
    explicit "on" raises ValueError and "auto" is byte-equal to "off"."""
    T, ff = (s37.tiny_v3_tensor(), False) if which == "flag_off" else (_v1_tensor(), True)
    with pytest.raises(ValueError):
        _cliff_render(T, "on", front_focus=ff)
    off = _cliff_render(T, "off", front_focus=ff)
    auto = _cliff_render(T, "auto", front_focus=ff)
    assert off.tobytes() == auto.tobytes()


def test_auto_memory_guard_branch(monkeypatch):
    """R-MEM: with the budget between the off and on estimates, "auto" is byte-equal to "off" and
    prints BACK_HALO_NOTE_GUARD exactly once; with room it is byte-equal to "on"."""
    from summicron.render._resolve import BACK_HALO_NOTE_GUARD
    from summicron.render import _halo as halo_rule
    # s41 R-HO: the tiny tensor (128 px reference) is far above the blur-strength limit; lift it so
    # "auto" reaches the memory guard, which is what this test is about.
    monkeypatch.setattr(halo_rule, "AUTO_MAX_SLOPE", float("inf"))
    T = s37.tiny_v3_tensor()
    calls = []
    og = cv._memory_guard

    def spy(h, w, d, **k):
        calls.append((h, w, d, dict(k)))
        return og(h, w, d, **k)
    monkeypatch.setattr(cv, "_memory_guard", spy)
    off = _cliff_render(T, "off", front_focus=True)
    h, w, d, k = calls[0]
    k = {x: y for x, y in k.items() if x != "on_progress"}
    k.pop("back_halo", None)
    est_off = cv._estimate_peak_bytes(h, w, d, **k)
    est_on = cv._estimate_peak_bytes(h, w, d, engine="reference", back_halo=True, **k)
    assert est_on > est_off, "the halo term must raise the estimate"
    monkeypatch.setattr(cv, "_memory_guard", og)
    on = _cliff_render(T, "on", front_focus=True)
    assert not np.array_equal(on, off)
    # admitted: plenty of room
    notes = []
    assert _cliff_render(T, "auto", front_focus=True, notes=notes).tobytes() == on.tobytes()
    assert notes.count(BACK_HALO_NOTE_GUARD) == 0
    # refused by the guard: budget between the two estimates
    monkeypatch.setattr(cv, "_budget_bytes", lambda: (est_off + est_on) // 2)
    notes = []
    got = _cliff_render(T, "auto", front_focus=True, notes=notes)
    assert got.tobytes() == off.tobytes()
    assert notes.count(BACK_HALO_NOTE_GUARD) == 1, notes


def test_taper_coarse_grid_blocked_equals_whole_frame_and_spares_front(monkeypatch):
    """A2.4: k > 1. The 256 px blocked path equals one whole-frame block (EDT over the frame);
    front pixels are untouched."""
    from summicron.render import _halo
    h, w = 96, 4200                                     # k = 3
    assert _halo.taper_scale(h, w) == 3
    rng = np.random.default_rng(6)
    out = rng.uniform(0.1, 0.6, (h, w, 3)).astype(np.float32)
    sd = np.where(np.arange(w)[None, :] >= 2100, -0.12, -1.15) * np.ones((h, 1))
    depth = (1.0 / (1.0 / 0.7 + sd)).astype(np.float32)
    fm = np.zeros((h, w), bool)
    fm[30:60, 2085:2100] = True
    depth[fm] = 0.7
    s_px = _halo.lsf_slope(ht.tensor("35")) * w / 2048.0
    blocked = _halo.spill_taper(out, depth, fm, 0.7, s_px)
    monkeypatch.setattr(_halo, "_BLOCK", 10 ** 6)
    whole = _halo.spill_taper(out, depth, fm, 0.7, s_px)
    assert not np.array_equal(blocked, out), "vacuous scene"
    assert np.array_equal(blocked, whole)
    assert np.array_equal(blocked[fm], out[fm])


# ---------------------------------------------------------------------------
# fixture self-checks (FAST, tiny): the truth is the research construction
# ---------------------------------------------------------------------------

def test_truth_of_a_single_layer_is_energy_preserving():
    """A uniform image at one depth keeps its value (L1-normalised kernels)."""
    H, Wd = 64, 96
    im = np.full((H, Wd, 3), 0.3, np.float32)
    d = np.full((H, Wd), float(ht.z(0.12)), np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = ht.truth_render(im, "35", d, bt=1e9)
    assert np.abs(t - 0.3).max() < 1e-4


# ---------------------------------------------------------------------------
# the synthetic gates (slow: 768 / 512 x 2048 scenes, float64 truths)
# ---------------------------------------------------------------------------

def _assert_gate(res, what):
    ok, detail = res
    assert ok, f"{what}: {detail}"


@pytest.mark.slow
@pytest.mark.parametrize("lens", LENSES)
def test_g_hr_rim(lens):
    _assert_gate(ht.gate_hr(lens), f"G-HR {lens}")


@pytest.mark.slow
@pytest.mark.parametrize("lens", LENSES)
def test_g_hk_ramp(lens):
    _assert_gate(ht.gate_hk(lens), f"G-HK {lens}")


@pytest.mark.slow
@pytest.mark.parametrize("lens", LENSES)
def test_g_hs_strip(lens):
    _assert_gate(ht.gate_hs(lens), f"G-HS {lens}")


@pytest.mark.slow
@pytest.mark.parametrize("val", [8.0, 100.0])
@pytest.mark.parametrize("lens", LENSES)
def test_g_he_lights(lens, val):
    _assert_gate(ht.gate_he(lens, val), f"G-HE {lens} x{val:g}")


@pytest.mark.slow
@pytest.mark.parametrize("lens", LENSES)
def test_g_h0d_zero_diopter_edge(lens):
    _assert_gate(ht.gate_h0d(lens), f"G-H0D {lens}")


@pytest.mark.slow
@pytest.mark.parametrize("lens", LENSES)
def test_g_hj_j_cliff(lens):
    _assert_gate(ht.gate_hj(lens), f"G-HJ {lens}")


@pytest.mark.slow
@pytest.mark.parametrize("lens", LENSES)
def test_g_hh_hair(lens):
    _assert_gate(ht.gate_hh(lens), f"G-HH {lens}")


@pytest.mark.slow
@pytest.mark.parametrize("lens", LENSES)
def test_g_ht_textured(lens):
    _assert_gate(ht.gate_ht(lens), f"G-HT {lens}")


@pytest.mark.slow
@pytest.mark.parametrize("lens", LENSES)
def test_g_hd_noisy_lidar(lens):
    _assert_gate(ht.gate_hd(lens), f"G-HD {lens}")


@pytest.mark.slow
@pytest.mark.parametrize("lens", LENSES)
def test_g_hm_smooth_ramps(lens):
    _assert_gate(ht.gate_hm(lens), f"G-HM {lens}")


@pytest.mark.slow
@pytest.mark.parametrize("edge", ["hard", "ramp10"])
@pytest.mark.parametrize("lens", LENSES)
def test_g_h3l_h_three_layer_strap(lens, edge):
    (a, b, c), detail = ht.gate_h3l(lens, edge)
    assert a, f"G-H3L-H (a) {lens}/{edge}: {detail}"
    assert b, f"G-H3L-H (b) {lens}/{edge}: {detail}"
    assert c, f"G-H3L-H (c) {lens}/{edge}: {detail}"


@pytest.mark.slow
@pytest.mark.parametrize("edge", ["hard", "ramp10"])
@pytest.mark.parametrize("lens", LENSES)
def test_g_hseam(lens, edge):
    """|B_m - back_out| across the S_b boundary is no larger than today's."""
    on = ht.seam_values(lens, edge, halo="on")
    off = ht.seam_values(lens, edge, halo="off")
    assert on <= off + 1e-7, (lens, edge, on, off)
    assert on <= ht.SEAM_ON_MAX, (lens, edge, on)


@pytest.mark.slow
@pytest.mark.parametrize("lens", LENSES)
def test_g_hf_front_mask_is_never_touched_in_a_real_render(lens):
    """a == 0 on front_mask: the ON render equals the taper-free path there. Proxy: pixels
    of the front strap are bit-equal between ON and OFF in the strap interior."""
    sc = ht.strap_scene(lens, "hard")
    kw = dict(bt=1e9, front_mask=sc.strap)
    on = ht.render_lin(sc.im, sc.depth, lens, halo="on", **kw)
    off = ht.today_lin(sc.key, sc.im, sc.depth, lens, **kw)
    from scipy.ndimage import binary_erosion
    inner = binary_erosion(sc.strap, iterations=10)
    assert inner.sum() > 1000 and (inner & sc.z_a).any(), "fixture must have front pixels at the halo zone"
    assert np.abs(on[inner] - off[inner]).max() <= 1e-6
