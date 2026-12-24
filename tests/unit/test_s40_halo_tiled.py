"""s40 T2 (0.5.5, locked-spec-r9.md items 9 and 5, gate G-T): ``back_halo`` on the tiled engine.

The tiled port of H-a is the ``effmask2`` design (masked spectra, a 4th coverage channel in the
diffuse inverse batch, the bright channel un-normalised, the unmasked fallback computed only where
read); H-c, the spill taper, is engine independent (it runs in ``render()``). FAST rows use the tiny
depth-cliff scene; the SLOW rows run tiled vs the reference engine, both with the halo on, over the
research fixtures (``tests/fixtures/halo_truth.py``) and the kitchen at 2048, against the s33 tiled
ceilings (Tier B: max e <= 1e-5, p99.9 <= 1e-6, energy within 1e-5, u8 max|d| <= 1, full frame and
the radial_frac > 0.8 annulus). No fallback to the reference engine exists.

What is gated, exactly:
* every fixture and kitchen row except the 100x lights: Tier B vs the reference, hard on max e,
  p99.9, energy and u8, full frame and annulus (render level, the whole ``render()`` output);
* the 8x lights: the same Tier B (they are inside it);
* the 100x lights (the s33 stress family): the render-level Tier B numbers are PRINTED, not asserted
  (the per-pixel max can exceed 1e-5, s33 final rule 2026-11-13 r3). The hard gate is the s33 ratio at
  gather level, p99.9 of (tiled vs float64 masked truth) / (reference vs the same truth) <= 1.5, full
  frame and annulus (``halo_truth.stress_ratio_gather``; the float64 masked truth is cached). The
  ratio with halo off (unmasked truth, same rows) is printed next to it.
* Rule R-ST (user ruling 2026-12-21) replaces the strict xfails: a row passes if ratio_on <= 1.5,
  or if ratio_on - ratio_off <= 0.1 (three rows use that branch).
"""
from __future__ import annotations

import contextlib
import io
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from summicron.render import _engine_tiled as et
from summicron.render import convolve as cv
from tests.fixtures import halo_truth as ht
from tests.fixtures import s37_truth as s37
from tests.fixtures import tolerance as tol

LENSES = ht.LENSES


@contextlib.contextmanager
def _no_truth():
    """G-T compares two engines, not either against a float64 truth: stub the fixtures' truth
    constructors (the slow part, and the on-disk truth cache is keyed on source hashes) and build the
    scenes through the lru_cache-free ``__wrapped__`` so no stub result is ever cached."""
    base = ht._lights_base.__wrapped__
    with mock.patch.object(ht, "_lights_base", base), \
            mock.patch.object(ht, "truth_render", lambda im, *a, **k: np.zeros(np.shape(im), np.float32)), \
            mock.patch.object(ht, "coverage", lambda m, *a, **k: np.zeros(np.shape(m), np.float32)), \
            mock.patch.object(ht, "two_layer", lambda a, *r, **k: np.zeros(np.shape(a), np.float32)):
        yield


def _scene(fn, *a):
    with _no_truth():
        return getattr(fn, "__wrapped__", fn)(*a)


def _tier_b(ref, got, what, stress=False):
    """Tier B (frozen s33 ceilings) on the linear output, full frame and annulus. ``stress=True``
    (the 100x lights): printed only; the ratio test below is the gate."""
    res = tol.evaluate(np.asarray(ref, np.float32), np.asarray(got, np.float32), "B")
    print(f"[G-T] {what}: {tol.summary(res)}")
    if not stress:
        assert res["ok"], f"{what}: {tol.summary(res)}"
    else:
        assert "error" not in res, res


def _tiny(halo, engine, **extra):
    T = s37.tiny_v3_tensor()
    img, depth = ht.tiny_cliff()
    kw = dict(depth_m=depth, back_blend="tent", box_parity="odd", hdr_source="macos",
              front_focus=True, front_mask=np.zeros(depth.shape, bool), back_halo=halo,
              engine=engine)
    kw.update(extra)
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, lin = cv.render(img, T, **kw)
    return np.asarray(lin)


# ---------------------------------------------------------------------------
# FAST
# ---------------------------------------------------------------------------

def test_tiled_halo_on_differs_from_off_and_the_masked_job_runs():
    """Not vacuous: the cliff scene gets masked tile jobs, the taper runs, ON != OFF."""
    seen = {"jobs": 0}
    oj = et._tile_job_halo

    def spy(*a, **k):
        seen["jobs"] += 1
        return oj(*a, **k)
    off = _tiny("off", "tiled")
    with mock.patch.object(et, "_tile_job_halo", spy):
        on = _tiny("on", "tiled")
    assert seen["jobs"] >= 1, "no tile took the masked path"
    assert not np.array_equal(on, off)


def test_tiled_halo_on_matches_reference_halo_on():
    ref = _tiny("on", "reference")
    til = _tiny("on", "tiled")
    _tier_b(ref, til, "tiny cliff")


def test_tiled_off_never_enters_the_masked_path_and_is_deterministic():
    seen = {"jobs": 0}
    oj = et._tile_job_halo

    def spy(*a, **k):
        seen["jobs"] += 1
        return oj(*a, **k)
    with mock.patch.object(et, "_tile_job_halo", spy):
        a = _tiny("off", "tiled")
        b = _tiny("auto", "tiled", occlusion_compositing="on")   # auto -> off silently
    assert seen["jobs"] == 0
    assert a.tobytes() == _tiny("off", "tiled").tobytes()
    assert b.size  # renders


def test_tiled_gather_src_mask_none_is_byte_identical_to_an_identity_mask():
    """src_mask=None is today's job; an od whose masks are all ones for the scene (every pixel far
    behind every slab's cut) never reaches the masked job, so the gather's bytes are unchanged."""
    from tests.unit.test_s33_tiled_core import _gather_kwargs, _tensor
    h, w = 80, 96
    t = _tensor("35")
    od = t["object_distances_m"]
    rng = np.random.default_rng(2)
    img = rng.uniform(0, 0.8, (h, w, 3)).astype(np.float32)
    depth = np.full((h, w), float(od[-1]), np.float32)   # everything at the far node: M == 1 for all d
    kw = _gather_kwargs(img, depth, K=67)
    kw["fft_state"] = None
    base = et.tiled_layered_gather(**kw)
    oj = et._tile_job_halo
    seen = []
    with mock.patch.object(et, "_tile_job_halo", lambda *a, **k: seen.append(1) or oj(*a, **k)):
        masked = et.tiled_layered_gather(src_mask=od, **kw)
    assert not seen, "an identity mask must run today's job"
    for x, y in zip(base, masked):
        assert np.array_equal(x, y)


def test_tiled_src_mask_rejects_a_wrong_length_od():
    from tests.unit.test_s33_tiled_core import _gather_kwargs, _tensor
    t = _tensor("35")
    kw = _gather_kwargs(np.zeros((40, 40, 3), np.float32), np.full((40, 40), 1.0, np.float32), K=67)
    kw["fft_state"] = None
    with pytest.raises(ValueError):
        et.tiled_layered_gather(src_mask=np.asarray(t["object_distances_m"])[:-1], **kw)


def test_tiled_halo_resolution():
    from summicron.render import _resolve
    assert _resolve.resolve_back_halo("on", "off", "tent", "tiled") == "on"
    assert _resolve.resolve_back_halo("auto", "off", "tent", "tiled") == "auto"
    # the gpu port landed (T2 Coder B): same resolution as tiled
    assert _resolve.resolve_back_halo("on", "off", "tent", "gpu") == "on"
    assert _resolve.resolve_back_halo("auto", "off", "tent", "gpu") == "auto"


def test_tiled_auto_follows_the_memory_guard(monkeypatch):
    """R-MEM for tiled: on when the guard admits it, off with one note when it does not."""
    from summicron.render._resolve import BACK_HALO_NOTE_GUARD
    from summicron.render import _halo as halo_rule
    # s41 R-HO: the tiny tensor (128 px reference) is far above the blur-strength limit; lift it so
    # "auto" reaches the memory guard, which is what this test is about.
    monkeypatch.setattr(halo_rule, "AUTO_MAX_SLOPE", float("inf"))
    T = s37.tiny_v3_tensor()
    img, depth = ht.tiny_cliff()
    calls = []
    og = cv._memory_guard

    def spy(h, w, d, **k):
        calls.append((h, w, d, dict(k)))
        return og(h, w, d, **k)

    def run(halo, notes=None):
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, lin = cv.render(img, T, depth_m=depth, back_blend="tent", box_parity="odd",
                               hdr_source="macos", front_focus=True, engine="tiled",
                               front_mask=np.zeros(depth.shape, bool), back_halo=halo,
                               on_progress=(notes.append if notes is not None else None))
        return np.asarray(lin)
    monkeypatch.setattr(cv, "_memory_guard", spy)
    off = run("off")
    h, w, d, k = calls[0]
    k = {x: y for x, y in k.items() if x not in ("on_progress", "back_halo", "engine")}
    est_off = cv._estimate_peak_bytes(h, w, d, engine="tiled", **k)
    est_on = cv._estimate_peak_bytes(h, w, d, engine="tiled", back_halo=True, **k)
    assert est_on > est_off, "the tiled halo term must raise the estimate"
    monkeypatch.setattr(cv, "_memory_guard", og)
    on = run("on")
    assert not np.array_equal(on, off)
    notes = []
    assert run("auto", notes).tobytes() == on.tobytes()
    assert notes.count(BACK_HALO_NOTE_GUARD) == 0
    monkeypatch.setattr(cv, "_budget_bytes", lambda: (est_off + est_on) // 2)
    notes = []
    assert run("auto", notes).tobytes() == off.tobytes()
    assert notes.count(BACK_HALO_NOTE_GUARD) == 1


# ---------------------------------------------------------------------------
# SLOW: G-T on the fixtures (tiled vs reference, halo on)
# ---------------------------------------------------------------------------

def _cmp(lens, name, im, dep, stress=False, **kw):
    ref = ht.render_lin(im, dep, lens, halo="on", engine="reference", **kw)
    til = ht.render_lin(im, dep, lens, halo="on", engine="tiled", **kw)
    _tier_b(ref, til, f"{name} lens {lens}", stress=stress)


@pytest.mark.slow
@pytest.mark.parametrize("lens", LENSES)
@pytest.mark.parametrize("case", ["rim", "ramp", "strip"])
def test_g_t_syn2(lens, case):
    sc = _scene(ht.syn2, case, lens)
    _cmp(lens, f"syn2-{case}", sc.im, sc.depth)


@pytest.mark.slow
@pytest.mark.parametrize("lens", LENSES)
@pytest.mark.parametrize("val", [8.0, 100.0])
@pytest.mark.parametrize("geom,sz,off", [("rim", 2, 0), ("rim", 3, -3), ("ramp", 3, 2), ("ramp", 2, 1),
                                         ("ramp", 2, -3)])
def test_g_t_lights(lens, val, geom, sz, off):
    with _no_truth():
        c = ht.lights_case(lens, geom, sz, off, val)
    _cmp(lens, f"lights{val:g}-{geom}{sz}@{off}", c.im, c.depth, stress=val >= 100.0)


_STRESS_ROWS = [(g, sz, o) for g, sz, o in (("rim", 2, 0), ("rim", 3, -3), ("ramp", 3, 2),
                                           ("ramp", 2, 1), ("ramp", 2, -3))]
# rows whose halo-on ratio lands just above 1.5 and are admitted by the R-ST second branch
_R_ST_ROWS = {("50", "rim", 2, 0), ("50", "ramp", 2, 1), ("petzval35", "ramp", 2, 1)}


@pytest.mark.slow
@pytest.mark.parametrize("lens,geom,sz,off_", [
    pytest.param(lens, g, sz, o)
    for lens in LENSES for g, sz, o in _STRESS_ROWS])
def test_g_t_stress_ratio_100x_lights(lens, geom, sz, off_):
    """The s33 stress ratio vs the float64 MASKED truth (gather level): p99.9 of (tiled vs truth) /
    (reference vs truth), full frame and annulus. Rule R-ST (user, RULINGS.md 2026-12-21): a row
    passes if ratio_on <= 1.5 OR ratio_on - ratio_off <= 0.1
    (the fix adds at most 0.1 to the halo-off ratio; off = halo off, unmasked truth, same row). Both ratios are printed."""
    with _no_truth():
        c = ht.lights_case(lens, geom, sz, off_, 100.0)
    res = ht.stress_ratio_gather(lens, c.im, c.depth)
    for halo in ("on", "off"):
        rows = res[halo]["tiled"]
        print(f"[G-T ratio] lights100-{geom}{sz}@{off_} lens {lens} halo {halo}: " + "; ".join(
            f"{reg}: ref(max,p99.9)=({r[0]:.3g},{r[1]:.3g}) til=({g[0]:.3g},{g[1]:.3g}) "
            f"ratio=({ra[0]:.3g},{ra[1]:.3g})" for reg, (r, g, ra) in rows.items()))
    second_branch = False
    for reg, (_r, _g, ra) in res["on"]["tiled"].items():
        on = ra[1]
        off = res["off"]["tiled"][reg][2][1]
        if on <= 1.5:
            continue
        # R-ST (RULINGS 2026-12-21): admitted only if the fix adds at most 0.1 to the halo-off ratio.
        second_branch = True
        assert on - off <= 0.1, f"{reg}: on {on:.4g} - off {off:.4g} > 0.1"
    if (lens, geom, sz, off_) in _R_ST_ROWS:
        assert second_branch, "R-ST row no longer exercises the second branch (update _R_ST_ROWS)"


@pytest.mark.slow
@pytest.mark.parametrize("lens", LENSES)
def test_g_t_c1_c2_checker_smooth(lens):
    sc = _scene(ht.c1_scene, lens)
    _cmp(lens, "c1", sc.im, sc.depth)
    sc = ht.c2_scene()
    _cmp(lens, "c2", sc.im, sc.depth)
    sc = _scene(ht.chk_scene, lens)
    _cmp(lens, "d1", sc.im, sc.dep_noisy, bt=1e9)
    _cmp(lens, "e", sc.im_e, sc.dep_e, bt=1e9)
    sc = ht.smooth_scene()
    _cmp(lens, "smooth", sc.im, sc.depth, bt=1e9)


@pytest.mark.slow
@pytest.mark.parametrize("lens", LENSES)
@pytest.mark.parametrize("edge", ["hard", "ramp10"])
def test_g_t_three_layer_strap(lens, edge):
    sc = _scene(ht.strap_scene, lens, edge)
    _cmp(lens, f"strap-{edge}", sc.im, sc.depth, bt=1e9, front_mask=sc.strap)


@pytest.mark.slow
@pytest.mark.skipif(not all((Path(__file__).resolve().parents[2] / p).is_file()
                            for p in ("iphoneImage/Demo_input.HEIC", "scripts/s40/_common.py")),
                    reason="kitchen image or scripts/s40/_common.py absent")
@pytest.mark.parametrize("lens", LENSES)
@pytest.mark.parametrize("scene,xy", [("kitchen", (0.40, 0.39)), ("kitchen_front", (0.90, 0.60))])
def test_g_t_kitchen_2048(lens, scene, xy):
    import importlib.util
    import sys
    # Unique module name: scripts/s33 has its own _common (bare import would collide).
    C = sys.modules.get("s40_common")
    if C is None:
        path = Path(__file__).resolve().parents[2] / "scripts" / "s40" / "_common.py"
        spec = importlib.util.spec_from_file_location("s40_common", path)
        C = importlib.util.module_from_spec(spec)
        sys.modules["s40_common"] = C
        spec.loader.exec_module(C)
    ref, _ = C.render(scene, lens=lens, halo="on", engine="reference", downres=2048)
    til, _ = C.render(scene, lens=lens, halo="on", engine="tiled", downres=2048)
    _tier_b(ref.output_linear, til.output_linear, f"{scene} 2048 lens {lens}")
