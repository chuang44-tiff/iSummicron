"""s35 Tier C adversarial (engines lens): break the tiled and gpu FRONT path.

locked-spec-s35-engines.md §2-§4 (G-C3 .. G-C11). Every comparison is a
tolerance (the frozen 0.5.2 ceilings through ``tests/fixtures/tolerance.py``,
never loosened), never bit-identity across engines, batch or chunk sizes.
Synthetic, hand-built schema-2.0 tensor dicts only (``front_engine_scenes``),
nothing under ``runs/``. gpu legs are marked ``gpu`` and skip where mlx is
absent (a failure with ``ISUMMICRON_REQUIRE_GPU=1``).

Attacks:

* tile SEAMS through a foreground silhouette (a front disc centred on the
  tile corner, a diagonal front band crossing every seam, lights ON the tile
  corner, front lights at radial_frac > 0.9 in every frame corner), square and
  non-square, bright pass LIVE (``bright_thresh`` set; the ``render()`` default
  1e9 would leave the bright units dead);
* per-frame coverage statistics (``front_coverage_*``, ``front_den_min``)
  computed per frame, not per tile;
* the HALO of the largest front box (251 lens-35 class, 243 lens-50 class),
  with a ring kernel whose mass reaches the box edge, light 3 px before the
  FRONT tile edge, at 2048 scale (K 91 / 87, even-zoom paste) and at
  pix_scale 1.0 (K 251 / 243, N 512);
* slab ORDER and RANK with signed nodes: non-contiguous active rows, one
  distinct kernel per row, call order per row, a planted row swap must fail;
* the full-frame omega row skip: a row with ``w_f`` near 0.5 but ``omega`` <
  0.01 everywhere runs NO call (fact 2);
* partial fallback: exact gather/front-call counts, reference entry points
  patched to raise, the engine not bit-identical to the reference inside S;
* the gpu executor wiring simulated in FAST (no mlx): every front call goes
  through ``gpu_front_call``, a mid-render gpu failure propagates (no
  fallback);
* the memory guard: engine-agnostic refusal before any gather; estimator
  monotone; the front-box metadata vs the kernel side;
* cancel during V2b and during the third call of a row;
* the stress family with a front light at the N 512 tile corner (slow; the
  RULINGS 2026-11-25 max() rule with the gather-level ratio measured here).
"""
from __future__ import annotations

import contextlib
import io
import os
import threading
import warnings

import numpy as np
import pytest

from summicron.render import convolve
from summicron.render import _engine_tiled as eng_mod
from summicron.render import _front as front_mod
from summicron.render import _tile_schedule as ts
from summicron.render.api import CancelledError
from tests.fixtures import front_engine_scenes as fes
from tests.fixtures import tolerance

FOCUS = fes.FOCUS
KINDS = ("colour", "coverage", "inpaint_colour", "inpaint_coverage")
LDR_KW = dict(bright_thresh=0.5, bright_stamp_gain=2.0)   # L1 gain 2: hard tier
SEAM = 294                     # T for K = 31 (N 324) and K = 219 (N 512)


@pytest.fixture(autouse=True)
def _live_modules():
    """Spies must patch the LIVE modules (other tests may reload them)."""
    import importlib
    g = globals()
    g["convolve"] = importlib.import_module("summicron.render.convolve")
    g["eng_mod"] = importlib.import_module("summicron.render._engine_tiled")
    g["front_mod"] = importlib.import_module("summicron.render._front")
    yield


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _render(engine, scene, **kw):
    """One switch-ON render; also captures the shared front plan (by a
    pass-through wrapper restored on exit) so tests can check it."""
    tensor, img, depth, mask = scene
    lines, stats, plans = [], {}, []
    out = io.StringIO()
    real_plan = front_mod._front_plan

    def plan_rec(*a, **k):
        p = real_plan(*a, **k)
        plans.append(p)
        return p

    front_mod._front_plan = plan_rec
    try:
        with contextlib.redirect_stdout(out):
            u8, lin = convolve.render(
                img, tensor, depth_m=depth, front_focus=True,
                front_mask=mask, engine=engine, on_progress=lines.append,
                stats=stats, **kw)
    finally:
        front_mod._front_plan = real_plan
    return dict(u8=u8, lin=lin, lines=lines, stats=stats,
                stdout=out.getvalue(), plan=plans[-1] if plans else None)


def _front_line(res):
    fl = [ln for ln in res["lines"] if ln.startswith("  front-pass:")]
    assert len(fl) == 1, res["lines"]
    return fl[0]


def _assert_live(res, *, bright=True):
    """The front pass ran (one front-pass line, front pixels) and, when
    asked, the bright pass transformed something."""
    _front_line(res)
    assert res["stats"]["front_px"] > 0
    if bright:
        # the bright mask is live (the render() default thresh 1e9 would
        # give 0); the FRONT bright buffers are checked on the plan
        assert res["stats"]["bright_pixels_pct"] > 0.0, res["stats"]
        if res.get("plan") is not None:
            assert float(np.abs(res["plan"]["img_bright"]).sum()) > 0.0


def _u8(res):
    return res["u8"] if res["u8"] is not None else tolerance.to_u8(res["lin"])


def _eval(ref, got, tier):
    return tolerance.evaluate(ref["lin"], got["lin"], tier=tier,
                              ref8=_u8(ref), test8=_u8(got))


def _need_gpu():
    from summicron.render import _engine_gpu
    reason = _engine_gpu.availability()
    if reason is not None:
        if os.environ.get("ISUMMICRON_REQUIRE_GPU") == "1":
            pytest.fail(f"ISUMMICRON_REQUIRE_GPU=1 but gpu unavailable: {reason}")
        pytest.skip(f"gpu engine unavailable on this machine: {reason}")


def _img(u8):
    return (np.asarray(u8, dtype=np.float32) / np.float32(255.0))


# ---------------------------------------------------------------------------
# scenes (deterministic; numpy only)
# ---------------------------------------------------------------------------

def seam_scene(h=320, w=320, *, box_f=fes.BOX_F, corner=(SEAM, SEAM)):
    """A foreground SILHOUETTE through the tile seams at pix_scale 1:

    * a front disc (+1.6 D) centred ON the tile corner;
    * a diagonal front band (+0.6 D) crossing every seam it meets;
    * 3x3 lights ON the tile corner and on the disc rim across each seam;
    * 3x3 front lights (+2.0 D) in every frame corner (radial_frac > 0.9).
    """
    tensor = fes.make_engine_tensor(max(h, w), box_f=box_f)
    u8 = fes.scene_image(max(h, w), seed=61)[:h, :w].copy()
    depth = np.full((h, w), FOCUS, dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = corner
    depth[(yy - cy) ** 2 + (xx - cx) ** 2 < 24 ** 2] = fes.z_for_dp(1.6)
    depth[np.abs(yy - xx) < 3] = fes.z_for_dp(0.6)
    for (y, x) in ((cy, cx), (cy - 23, cx), (cy, cx - 23), (cy + 20, cx),
                   (cy, cx + 20)):
        if 1 <= y < h - 1 and 1 <= x < w - 1:
            u8[y - 1:y + 2, x - 1:x + 2] = 255
    for (y, x) in ((2, 2), (2, w - 3), (h - 3, 2), (h - 3, w - 3)):
        depth[y - 1:y + 2, x - 1:x + 2] = fes.z_for_dp(2.0)
        u8[y - 1:y + 2, x - 1:x + 2] = 255
    return tensor, _img(u8), depth, depth < np.float32(FOCUS - 1e-9)


def sparse_rows_scene(n=96):
    """Pixels on the nodes +0.2, +0.6, +1.4 D: the active front rows are
    non-contiguous (the ruled partition shares a node with its neighbour
    row; rows in between stay empty)."""
    tensor = fes.make_engine_tensor(n)
    u8 = fes.scene_image(n, seed=67)
    depth = np.full((n, n), FOCUS, dtype=np.float32)
    for (y, x, dp) in ((20, 20, 0.2), (50, 62, 0.6), (72, 28, 1.4)):
        depth[y - 4:y + 5, x - 4:x + 5] = fes.z_for_dp(dp)
        u8[y - 1:y + 2, x - 1:x + 2] = 255
    return tensor, _img(u8), depth, depth < np.float32(FOCUS - 1e-9)


def omega_skip_scene(n=96):
    """A patch at +0.08 D: ``w_f[1]`` about 0.48 but ``omega[1]`` < 0.01
    everywhere (a_f near 1), so row 1 must run NO call (fact 2); plus a
    +0.6 D patch so the front pass has a non-trivial row."""
    tensor = fes.make_engine_tensor(n)
    u8 = fes.scene_image(n, seed=71)
    depth = np.full((n, n), FOCUS, dtype=np.float32)
    depth[20:50, 20:50] = fes.z_for_dp(0.08)
    u8[30:33, 30:33] = 255
    depth[60:80, 60:80] = fes.z_for_dp(0.6)
    u8[68:71, 68:71] = 255
    return tensor, _img(u8), depth, depth < np.float32(FOCUS - 1e-9)


def _ring_front(box, F=12):
    """Front kernels whose mass is a RING reaching the box edge for the last
    row (the largest halo), a distinct radius per row, azimuthal modulation
    per radial bin (field dependence kept), a faint wide pedestal."""
    c = box // 2
    yy, xx = np.mgrid[0:box, 0:box] - c
    rr = np.hypot(yy, xx)
    th = np.arctan2(yy, xx)
    kf = np.zeros((fes.R, F, box, box), dtype=np.float64)
    for r in range(fes.R):
        for j in range(F):
            rad = c - 1 - (F - 1 - j) * 2
            g = np.exp(-((rr - rad) ** 2) / (2 * 1.2 ** 2)) * (
                1.0 + 0.3 * np.cos(th + r))
            g[rr > c] = 0.0
            g = g + 1e-4 * np.exp(-rr ** 2 / (2 * (c / 2.0) ** 2))
            kf[r, j] = g / g.sum()
    return kf.astype(np.float32)


_RING_CACHE: dict = {}


def ring_halo_scene(box, n, corpus_ref):
    """One 3x3 +2.0 D light 3 px BEFORE the front tile edge (row T - 3),
    the ring halo crosses the edge out to about pf; two corner lights."""
    tensor = fes.make_engine_tensor(n, box_f=box, corpus_ref=corpus_ref)
    if box not in _RING_CACHE:
        _RING_CACHE[box] = _ring_front(box)
    tensor["front"]["kernels"] = _RING_CACHE[box]
    tensor["front"]["box"] = box
    ps = n / float(corpus_ref if corpus_ref is not None else n)
    K = box if ps >= 0.95 else max(3, int(round(box * ps)) | 1)
    N = ts.tile_n_for_ksize(K)
    T = N - K + 1
    img = np.full((n, n, 3), 0.05, dtype=np.float32)
    depth = np.full((n, n), FOCUS, dtype=np.float32)
    y, x = T - 3, n // 2
    img[y - 1:y + 2, x - 1:x + 2] = 1.0
    depth[y - 1:y + 2, x - 1:x + 2] = fes.z_for_dp(2.0)
    for (cy, cx) in ((2, 2), (n - 3, n - 3)):
        img[cy - 1:cy + 2, cx - 1:cx + 2] = 1.0
        depth[cy - 1:cy + 2, cx - 1:cx + 2] = fes.z_for_dp(2.0)
    scene = (tensor, img, depth, depth < np.float32(FOCUS - 1e-9))
    return scene, dict(K=K, N=N, T=T, y=y, x=x)


_PAIRS: dict = {}


def _pair(key, build, engine="tiled", **kw):
    k = (key, engine)
    if k not in _PAIRS:
        scene = build()
        _PAIRS[k] = (scene, _render("reference", scene, **kw),
                     _render(engine, scene, **kw))
    return _PAIRS[k]


# ---------------------------------------------------------------------------
# 1. tile seams through a foreground silhouette (tiled)
# ---------------------------------------------------------------------------

_SEAM_BUILDS = {
    "square_320": lambda: seam_scene(320, 320),
    "wide_120x620": lambda: seam_scene(120, 620, corner=(60, SEAM)),
}


@pytest.mark.parametrize("name", sorted(_SEAM_BUILDS))
@pytest.mark.slow
def test_seam_silhouette_within_tiled_ceilings(name):
    _, ref, til = _pair(name, _SEAM_BUILDS[name], **LDR_KW)
    for r in (ref, til):
        _assert_live(r)
    assert _front_line(ref) == _front_line(til)
    res = _eval(ref, til, "B")
    assert res["ok"], tolerance.summary(res)


@pytest.mark.parametrize("name", sorted(_SEAM_BUILDS))
@pytest.mark.slow
def test_seam_coverage_stats_are_per_frame(name):
    """The per-frame composite statistics: integer counts equal, convolved
    values within rtol 1e-5 (an engine that normalised coverage per TILE
    would move coverage_min / den_min by far more than round-off)."""
    _, ref, til = _pair(name, _SEAM_BUILDS[name], **LDR_KW)
    for k in ("front_px", "front_support_px"):
        assert ref["stats"][k] == til["stats"][k], k
    for k in ("front_coverage_min", "front_coverage_max", "front_den_min",
              "front_energy_ratio", "front_out_min"):
        a, b = float(ref["stats"][k]), float(til["stats"][k])
        assert abs(a - b) <= 1e-5 * max(1.0, abs(a)), (k, a, b)


@pytest.mark.slow
def test_seam_progress_lines_parity():
    """on_progress: same line sequence (labels), non-convolved lines
    text-identical; front calls add no sink line (§2.4)."""
    _, ref, til = _pair("square_320", _SEAM_BUILDS["square_320"], **LDR_KW)
    lab = [ln.split("=")[0] for ln in ref["lines"]]
    lab_t = [ln.split("=")[0] for ln in til["lines"]]
    assert lab == lab_t, (ref["lines"], til["lines"])
    for a, b in zip(ref["lines"], til["lines"]):
        if a.startswith(("  front-pass:", "  layered_gather:")):
            assert a == b


@pytest.mark.slow
def test_tile_corner_light_local_error_in_all_four_quadrants():
    """The light sits ON the tile corner (294, 294): each of the four
    quadrant windows around it (each in a different tile) carries real
    spill (above the dark background) and stays inside the tiled max e."""
    _, ref, til = _pair("square_320", _SEAM_BUILDS["square_320"], **LDR_KW)
    r = ref["lin"].astype(np.float64)
    t = til["lin"].astype(np.float64)
    bg = float(np.median(r[100:140, 20:60]))
    pf = fes.PF
    c = SEAM
    for (ys, xs) in ((slice(c - pf, c), slice(c - pf, c)),
                     (slice(c - pf, c), slice(c + 1, c + 1 + pf)),
                     (slice(c + 1, c + 1 + pf), slice(c - pf, c)),
                     (slice(c + 1, c + 1 + pf), slice(c + 1, c + 1 + pf))):
        rw, tw = r[ys, xs], t[ys, xs]
        assert rw.size and float(rw.max()) > 2.0 * bg, (ys, xs, rw.max(), bg)
        e = np.abs(tw - rw) / np.maximum(rw, 1.0)
        assert float(e.max()) <= 1e-5, (ys, xs, float(e.max()))


# ---------------------------------------------------------------------------
# 2. the halo of the largest front box (ring kernel to the box edge)
# ---------------------------------------------------------------------------

def _check_ring(engine, box, n, corpus_ref, tier):
    scene, g = ring_halo_scene(box, n, corpus_ref)
    ref = _render("reference", scene, bright_thresh=0.5, bright_stamp_gain=2.0)
    got = _render(engine, scene, bright_thresh=0.5, bright_stamp_gain=2.0)
    for r in (ref, got):
        _assert_live(r)
        assert f"K={g['K']}" in _front_line(r), (_front_line(r), g)
    res = _eval(ref, got, tier)
    assert res["ok"], tolerance.summary(res)
    pf = g["K"] // 2
    r = ref["lin"].astype(np.float64)
    t = got["lin"].astype(np.float64)
    bg = float(np.median(r[n // 2 - 4:n // 2 + 4, 6:14]))
    # rows beyond the front tile edge, at distance pf-6 .. pf-2 from the
    # light centre: only the outer ring reaches there
    band = (slice(g["y"] + pf - 6, g["y"] + pf - 1),
            slice(g["x"] - 8, g["x"] + 9))
    assert g["y"] + pf - 6 > g["T"], g        # strictly beyond the tile edge
    ex_r = float((r[band] - bg).clip(0).sum())
    ex_t = float((t[band] - bg).clip(0).sum())
    assert ex_r > 1e-4, (ex_r, g)             # the ring halo is there
    assert abs(ex_t - ex_r) <= 1e-3 * ex_r, (ex_t, ex_r, g)


# 2048 scale: corpus_ref 892 at n = 320 -> pix_scale 0.35874; front K 91
# (251: round 90, |1 -> the even-zoom paste) / 87 (243), N 324, T 234 / 238.
@pytest.mark.parametrize("box", [251, 243])
@pytest.mark.slow
def test_largest_front_box_halo_at_2048_scale(box):
    _check_ring("tiled", box, 320, 892, "B")


@pytest.mark.slow
@pytest.mark.parametrize("box", [251, 243])
def test_largest_front_box_halo_at_native_scale(box):
    """pix_scale 1.0: K 251 / 243, N 512, T 262 / 270."""
    _check_ring("tiled", box, 400, None, "B")


# ---------------------------------------------------------------------------
# 3. slab order and rank with signed nodes
# ---------------------------------------------------------------------------

def _spy_front_calls(monkeypatch, module, name):
    calls = []
    real = getattr(module, name)

    def spy(**kw):
        calls.append((int(kw["j"]), kw["kind"]))
        return real(**kw)

    monkeypatch.setattr(module, name, spy)
    return calls


def _spy_plan(monkeypatch):
    plans = []
    real = front_mod._front_plan

    def spy(*a, **kw):
        p = real(*a, **kw)
        plans.append(p)
        return p

    monkeypatch.setattr(front_mod, "_front_plan", spy)
    return plans


@pytest.mark.slow
def test_sparse_rows_order_and_rank_tiled(monkeypatch):
    scene = sparse_rows_scene()
    plans = _spy_plan(monkeypatch)
    ref = _render("reference", scene, **LDR_KW)
    calls = _spy_front_calls(monkeypatch, eng_mod, "tiled_front_call")
    til = _render("tiled", scene, **LDR_KW)
    rows_ref, rows_til = plans[0]["rows"], plans[1]["rows"]
    assert rows_ref == rows_til
    # non-contiguous: at least one skipped row between two active ones
    assert any(b - a > 1 for a, b in zip(rows_til, rows_til[1:])), rows_til
    assert rows_til == sorted(rows_til)
    assert calls == [(j, k) for j in rows_til for k in KINDS], calls
    _assert_live(til)
    res = _eval(ref, til, "B")
    assert res["ok"], tolerance.summary(res)


@pytest.mark.slow
def test_planted_row_swap_is_detected(monkeypatch):
    """Sensitivity: an engine that fed row 9's kernel to row 5 (and back)
    must FAIL the ceilings, so a rank error cannot hide as round-off."""
    scene = sparse_rows_scene()
    ref = _render("reference", scene, **LDR_KW)
    real = eng_mod.tiled_front_call
    swap = {5: 9, 9: 5}

    def swapped(**kw):
        kw = dict(kw)
        kw["j"] = swap.get(int(kw["j"]), int(kw["j"]))
        return real(**kw)

    monkeypatch.setattr(eng_mod, "tiled_front_call", swapped)
    bad = _render("tiled", scene, **LDR_KW)
    res = _eval(ref, bad, "B")
    assert not res["ok"], "a row swap passed the ceilings: test is blind"


def test_omega_skipped_row_runs_no_call_tiled(monkeypatch):
    scene = omega_skip_scene()
    plans = _spy_plan(monkeypatch)
    ref = _render("reference", scene, **LDR_KW)
    calls = _spy_front_calls(monkeypatch, eng_mod, "tiled_front_call")
    til = _render("tiled", scene, **LDR_KW)
    p = plans[-1]
    # precondition (fact 2): row 1 has w_f up to ~0.48 but omega < 0.01
    assert float(p["w_f32"][1].max()) > 0.4
    assert float(p["omega"][1].max()) < convolve._EMPTY_SKIP_THRESH
    assert 1 not in p["rows"] and 5 in p["rows"]
    assert 1 not in {j for j, _ in calls}, calls
    assert calls == [(j, k) for j in p["rows"] for k in KINDS]
    res = _eval(ref, til, "B")
    assert res["ok"], tolerance.summary(res)


# ---------------------------------------------------------------------------
# 4. partial fallback
# ---------------------------------------------------------------------------

def _forbid_reference(monkeypatch):
    def boom(name):
        def f(*a, **k):
            raise AssertionError(f"reference entry {name} used by an engine")
        return f
    for name in ("_apply_kernel", "_scatter_one_slab_fixed_d_basis",
                 "_layered_gather_diffuse", "_build_image_fft_state",
                 "_fftconvolve_hoisted", "_irfft2_rows",
                 "_kernel_rfft2_staged"):
        monkeypatch.setattr(convolve, name, boom(name))
    monkeypatch.setattr(front_mod, "reference_executor",
                        boom("reference_executor"))


@pytest.mark.slow
def test_exact_call_counts_and_no_partial_fallback_tiled(monkeypatch):
    scene = sparse_rows_scene()
    ref = _render("reference", scene, **LDR_KW)
    plans = _spy_plan(monkeypatch)
    gathers = []
    real_g = eng_mod.tiled_layered_gather

    def g_spy(**kw):
        gathers.append(int(np.asarray(kw["slab_w"]).shape[0]))
        return real_g(**kw)

    monkeypatch.setattr(eng_mod, "tiled_layered_gather", g_spy)
    calls = _spy_front_calls(monkeypatch, eng_mod, "tiled_front_call")
    _forbid_reference(monkeypatch)
    til = _render("tiled", scene, **LDR_KW)
    rows = plans[-1]["rows"]
    D = int(scene[0]["kernels"].shape[1])
    # 1 back gather + 2 V2b gathers (D-slab stacks), then one ONE-row gather
    # per front call, 4 per active row
    assert gathers[:3] == [D, D, D], gathers
    assert gathers[3:] == [1] * (4 * len(rows)), gathers
    assert len(calls) == 4 * len(rows)
    S = plans[-1]["S"]
    assert not np.array_equal(ref["lin"][S], til["lin"][S]), \
        "tiled bit-identical to the reference inside S: a hidden fallback?"
    res = _eval(ref, til, "B")
    assert res["ok"], tolerance.summary(res)


# ---------------------------------------------------------------------------
# 5. the gpu executor wiring, simulated in FAST (no mlx needed)
# ---------------------------------------------------------------------------

def _simulate_gpu(monkeypatch, *, fail_at=None):
    """availability() -> usable; the gpu gathers stand in by the tiled ones
    (same Route A contract), counted. ``fail_at``: the gpu_front_call index
    that raises a simulated device failure."""
    from summicron.render import _engine_gpu as gmod
    monkeypatch.setattr(gmod, "availability", lambda: None)
    rec = {"gather": 0, "front": []}
    real_g = eng_mod.tiled_layered_gather
    real_f = eng_mod.tiled_front_call

    def g(**kw):
        rec["gather"] += 1
        return real_g(**kw)

    def f(**kw):
        rec["front"].append((int(kw["j"]), kw["kind"]))
        if fail_at is not None and len(rec["front"]) == fail_at:
            raise RuntimeError("simulated Metal command buffer failure")
        return real_f(**kw)

    monkeypatch.setattr(gmod, "gpu_layered_gather", g)
    monkeypatch.setattr(gmod, "gpu_front_call", f)
    return rec


@pytest.mark.slow
def test_gpu_executor_routes_every_front_call_simulated(monkeypatch):
    scene = sparse_rows_scene()
    ref = _render("reference", scene, **LDR_KW)
    plans = _spy_plan(monkeypatch)
    rec = _simulate_gpu(monkeypatch)
    tiled_direct = _spy_front_calls(monkeypatch, eng_mod, "tiled_front_call")
    _forbid_reference(monkeypatch)
    got = _render("gpu", scene, **LDR_KW)
    rows = plans[-1]["rows"]
    assert rec["gather"] == 3, rec          # back + 2 V2b, all gpu gathers
    assert rec["front"] == [(j, k) for j in rows for k in KINDS], rec
    # the gpu executor never reaches the tiled front call directly (the
    # stand-in delegates to the unspied original)
    assert tiled_direct == [], tiled_direct
    _assert_live(got)
    res = _eval(ref, got, "B")
    assert res["ok"], tolerance.summary(res)


def test_gpu_midrender_failure_propagates_no_fallback(monkeypatch):
    scene = sparse_rows_scene()
    rec = _simulate_gpu(monkeypatch, fail_at=3)
    _forbid_reference(monkeypatch)
    with pytest.raises(RuntimeError, match="simulated Metal"):
        _render("gpu", scene, **LDR_KW)
    assert len(rec["front"]) == 3


def test_gpu_unavailable_with_front_pixels_is_strict(monkeypatch):
    from summicron.render import _engine_gpu as gmod
    monkeypatch.setattr(gmod, "availability", lambda: "mlx is not importable")
    _forbid_reference(monkeypatch)
    with pytest.raises(ValueError, match="engine 'gpu' is not available:"):
        _render("gpu", sparse_rows_scene(), **LDR_KW)


# ---------------------------------------------------------------------------
# 6. the memory guard
# ---------------------------------------------------------------------------

def _guard_kw(scene):
    tensor = scene[0]
    H, W = scene[2].shape
    kb = int(tensor["kernels"].shape[-1])
    return H, W, int(tensor["kernels"].shape[1]), dict(
        kernel_size=kb, n_radial=int(tensor["kernels"].shape[0]))


def test_memory_guard_front_refusal_is_engine_agnostic(monkeypatch):
    """A budget between the front-free and the front estimate refuses the
    front render with the SAME message on every engine, before any gather."""
    monkeypatch.delenv("ISUMMICRON_MAX_BYTES", raising=False)
    scene = sparse_rows_scene()
    H, W, D, kw = _guard_kw(scene)
    F1 = int(scene[0]["front"]["kernels"].shape[1]) + 1
    free = convolve._estimate_peak_bytes(H, W, D, **kw)
    front = convolve._estimate_peak_bytes(
        H, W, D, front_slabs=F1, front_kernel_size=fes.BOX_F, **kw)
    assert front > free
    monkeypatch.setattr(convolve, "MAX_BYTES", (free + front) // 2)
    from summicron.render import _engine_gpu as gmod
    monkeypatch.setattr(gmod, "availability", lambda: None)
    touched = []
    for mod, name in ((eng_mod, "tiled_layered_gather"),
                      (eng_mod, "tiled_front_call"),
                      (gmod, "gpu_layered_gather"), (gmod, "gpu_front_call")):
        monkeypatch.setattr(mod, name,
                            lambda *a, _n=name, **k: touched.append(_n))
    _forbid_reference(monkeypatch)
    msgs = {}
    for engine in ("reference", "tiled", "gpu"):
        with pytest.raises(convolve.MemoryBudgetError) as ei:
            _render(engine, scene, **LDR_KW)
        msgs[engine] = str(ei.value)
    assert len(set(msgs.values())) == 1, msgs
    assert "front pass" in msgs["tiled"]
    assert touched == [], touched


def test_memory_estimate_monotone_and_front_free_unchanged():
    base = dict(kernel_size=67, n_radial=12)
    free = convolve._estimate_peak_bytes(1536, 2048, 11, **base)
    for fk in (3, 91, 251):
        assert convolve._estimate_peak_bytes(
            1536, 2048, 11, front_slabs=0, front_kernel_size=fk, **base) == free
    prev = free
    for fs in (1, 2, 7, 13):
        e = convolve._estimate_peak_bytes(
            1536, 2048, 11, front_slabs=fs, front_kernel_size=91, **base)
        assert e >= prev, (fs, e, prev)
        prev = e
    prev = 0
    for fk in (31, 91, 151, 251):
        e = convolve._estimate_peak_bytes(
            1536, 2048, 11, front_slabs=13, front_kernel_size=fk, **base)
        assert e >= prev, (fk, e, prev)
        prev = e
    prev = 0
    for (h, w) in ((256, 256), (512, 768), (1536, 2048), (3024, 4032)):
        e = convolve._estimate_peak_bytes(
            h, w, 11, front_slabs=13, front_kernel_size=91, **base)
        assert e > prev, ((h, w), e, prev)
        prev = e


@pytest.mark.parametrize("engine", ["reference", "tiled"])
@pytest.mark.slow
def test_front_box_metadata_mismatch_raises_or_is_ignored(engine):
    scene = sparse_rows_scene()
    good = _render(engine, scene, **LDR_KW)
    t2 = dict(scene[0])
    t2["front"] = dict(scene[0]["front"])
    t2["front"]["box"] = 7            # kernels are 31 x 31
    try:
        bad = _render(engine, (t2,) + scene[1:], **LDR_KW)
    except ValueError as e:
        assert "box" in str(e)
        return
    np.testing.assert_allclose(bad["lin"], good["lin"], rtol=1e-6, atol=1e-7)


# ---------------------------------------------------------------------------
# 7. cancel during V2b and during the third call of a row
# ---------------------------------------------------------------------------

def _no_leftover_pool(before):
    for _ in range(40):
        left = [t for t in threading.enumerate()
                if t.ident not in before
                and t.name.startswith("ThreadPoolExecutor")]
        if not left:
            return
        threading.Event().wait(0.05)
    raise AssertionError([t.name for t in left])


def test_cancel_during_v2b_gather_tiled(monkeypatch):
    ev = threading.Event()
    before = {t.ident for t in threading.enumerate()}
    real_g = eng_mod.tiled_layered_gather
    n = []

    def g(**kw):
        n.append(1)
        if len(n) == 2:               # the first V2b gather
            ev.set()
        return real_g(**kw)

    monkeypatch.setattr(eng_mod, "tiled_layered_gather", g)
    front_calls = _spy_front_calls(monkeypatch, eng_mod, "tiled_front_call")
    with pytest.raises(CancelledError):
        _render("tiled", sparse_rows_scene(), cancel=ev, **LDR_KW)
    assert len(n) == 2 and front_calls == [], (len(n), front_calls)
    _no_leftover_pool(before)


def test_cancel_at_third_call_of_a_row_tiled(monkeypatch):
    ev = threading.Event()
    before = {t.ident for t in threading.enumerate()}
    real = eng_mod.tiled_front_call
    seen = []

    def f(**kw):
        seen.append(kw["kind"])
        if kw["kind"] == "inpaint_colour":
            ev.set()
        return real(**kw)

    monkeypatch.setattr(eng_mod, "tiled_front_call", f)
    with pytest.raises(CancelledError):
        _render("tiled", sparse_rows_scene(), cancel=ev, **LDR_KW)
    assert seen == ["colour", "coverage", "inpaint_colour"], seen
    _no_leftover_pool(before)


# ---------------------------------------------------------------------------
# 8. stress family: a front light on the N 512 tile corner (slow)
# ---------------------------------------------------------------------------

def _stress_corner_scene(box_f=219, val=100.0, n=400):
    """100x HDR lights (the s33 stress family, gain 2): one ON the front tile
    corner (294, 294) inside a +1.0 D front block, plus four +2.0 D corner
    lights (radial_frac > 0.9, the Q12d corner)."""
    tensor = fes.make_engine_tensor(n, box_f=box_f)
    img = np.full((n, n, 3), 0.02, dtype=np.float32)
    depth = np.full((n, n), FOCUS, dtype=np.float32)
    e = SEAM
    depth[e - 40:e + 40, e - 40:e + 40] = fes.z_for_dp(1.0)
    img[e - 1:e + 2, e - 1:e + 2] = val
    depth[e - 1:e + 2, e - 1:e + 2] = fes.z_for_dp(2.0)
    for (cy, cx) in ((2, 2), (2, n - 3), (n - 3, 2), (n - 3, n - 3)):
        depth[cy - 1:cy + 2, cx - 1:cx + 2] = fes.z_for_dp(2.0)
        img[cy - 1:cy + 2, cx - 1:cx + 2] = val
    return tensor, img, depth, depth < np.float32(FOCUS - 1e-9)


def _err_vs_truth(x, truth, mask):
    t = truth if mask is None else truth[mask]
    v = x if mask is None else x[mask]
    e = np.abs(v.astype(np.float64) - t) / np.maximum(t, 1.0)
    return float(e.max()), float(np.percentile(e, 99.9))


def _gather_level_ratio(engine, scene, kw, rows):
    """The 0.5.2 GATHER-level p99.9 ratio for the SAME light image through
    each front kernel row used by the scene (RULINGS 2026-11-25 rule (2)),
    max over the rows, per region."""
    from tests.fixtures.truth import stress_ratio
    from tests.unit.test_s33_tiled_core import (
        _gather_kwargs, _run_ref, _run_tiled)
    tensor, img, _, _ = scene
    kf = tensor["front"]["kernels"]
    box = int(kf.shape[-1])
    n = img.shape[0]
    out = {"full": 0.0, "edge": 0.0}
    for j in rows:
        k = np.zeros((fes.R, 2, box, box), dtype=np.float32)
        k[:, 0] = convolve._make_delta(box)
        k[:, 1] = kf[:, j - 1]
        t = dict(kernels=k, radial_edges=tensor["radial_edges"],
                 defocus_ratios=np.array([0.0, 1.0]),
                 object_distances_m=np.array([FOCUS, 1.0]))
        sw = np.zeros((2, n, n), dtype=np.float32)
        sw[1] = 1.0
        gkw = _gather_kwargs(img, np.ones((n, n), np.float32), K=box,
                             thresh=kw["bright_thresh"], slab_w=sw, tensor=t,
                             bright_stamp_gain=kw["bright_stamp_gain"])
        r5, _ = _run_ref(gkw)
        if engine == "tiled":
            g5, _ = _run_tiled(gkw)
        else:
            from summicron.render._engine_gpu import gpu_layered_gather
            g = dict(gkw)
            g["fft_state"] = None
            g["on_progress"] = None
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                g5 = gpu_layered_gather(**g)
        res = stress_ratio(gkw, r5, g5)
        for reg in out:
            out[reg] = max(out[reg], float(res[reg]["ratio"][1]))
    return out


def _stress_corner(engine, base_ceiling, box_f):
    from tests.fixtures.front_stress_truth import truth_front_render
    scene = _stress_corner_scene(box_f=box_f)
    kw = dict(hdr_source="macos", bright_thresh=1.0, bright_stamp_gain=2.0)
    tensor, img, depth, mask = scene
    truth = truth_front_render(img, tensor, depth_m=depth, front_mask=mask,
                               **kw)
    ref = _render("reference", scene, **kw)
    got = _render(engine, scene, **kw)
    for r in (ref, got):
        _assert_live(r)
    n = img.shape[0]
    am = tolerance.annulus_mask(n, n)
    gl = _gather_level_ratio(engine, scene, kw, rows=(7, 12))
    report, bad = [], []
    for reg, m in (("full", None), ("edge", am)):
        re_ = _err_vs_truth(ref["lin"], truth, m)
        ge_ = _err_vs_truth(got["lin"], truth, m)
        ratio = ge_[1] / max(re_[1], 1e-9)
        lim = max(base_ceiling, gl[reg])
        report.append(f"{reg}: ref p99.9 {re_[1]:.3g} {engine} p99.9 "
                      f"{ge_[1]:.3g} ratio {ratio:.4f} (gather-level "
                      f"{gl[reg]:.4f}, limit {lim:.4f}); max e ref "
                      f"{re_[0]:.3g} {engine} {ge_[0]:.3g}")
        if ratio > lim:
            bad.append(reg)
    print(f"[s35-adv-stress] {engine} box {box_f}: " + "; ".join(report))
    assert not bad, report


@pytest.mark.slow
@pytest.mark.parametrize("box_f", [fes.BOX_F, 219])
def test_stress_front_light_on_tile_corner_tiled(box_f):
    """box 31 -> N 324, box 219 -> N 512 (both T = 294). Measured at
    authoring (box 219): front ratio full 1.551 vs gather-level 1.552 —
    inside the 2026-11-25 max() rule by ~0.001 (synthetic lens)."""
    _stress_corner("tiled", 1.5, box_f)


_GPU_STRESS_BUG = pytest.mark.xfail(strict=True, reason=(
    "BUG (STOP for the user, G-C9 gpu): front light on the N 512 tile corner "
    "plus +2.0 D corner lights, 100x HDR, L1 gain 2, synthetic box 219: "
    "field-edge annulus p99.9 ratio gpu/reference vs float64 truth = 7.3875 "
    "> limit max(7.0, gather-level 5.6939) (gpu p99.9 3.01e-06, ref "
    "4.08e-07); full frame 5.2939 passes (gather-level 4.7091). Reproduced "
    "twice on one machine; the N 324 box-31 case passes (edge 5.79)."))


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.parametrize("box_f", [
    fes.BOX_F, pytest.param(219, marks=_GPU_STRESS_BUG)])
def test_stress_front_light_on_tile_corner_gpu(box_f):
    _need_gpu()
    _stress_corner("gpu", 7.0, box_f)


# ---------------------------------------------------------------------------
# 9. gpu legs (real mlx)
# ---------------------------------------------------------------------------

@pytest.mark.gpu
@pytest.mark.parametrize("name", sorted(_SEAM_BUILDS))
def test_gpu_seam_silhouette_within_gpu_ceilings(name):
    _need_gpu()
    _, ref, got = _pair(name, _SEAM_BUILDS[name], engine="gpu", **LDR_KW)
    _assert_live(got)
    assert _front_line(ref) == _front_line(got)
    res = _eval(ref, got, "C")
    assert res["ok"], tolerance.summary(res)
    for k in ("front_coverage_min", "front_coverage_max", "front_den_min"):
        a, b = float(ref["stats"][k]), float(got["stats"][k])
        assert abs(a - b) <= 1e-4 * max(1.0, abs(a)), (k, a, b)


@pytest.mark.gpu
def test_gpu_sparse_rows_order_and_rank(monkeypatch):
    _need_gpu()
    from summicron.render import _engine_gpu as gmod
    scene = sparse_rows_scene()
    plans = _spy_plan(monkeypatch)
    ref = _render("reference", scene, **LDR_KW)
    calls = _spy_front_calls(monkeypatch, gmod, "gpu_front_call")
    got = _render("gpu", scene, **LDR_KW)
    rows = plans[-1]["rows"]
    assert plans[0]["rows"] == rows and rows == sorted(rows)
    assert calls == [(j, k) for j in rows for k in KINDS], calls
    res = _eval(ref, got, "C")
    assert res["ok"], tolerance.summary(res)


@pytest.mark.gpu
@pytest.mark.parametrize("box", [251, 243])
def test_gpu_largest_front_box_halo_at_2048_scale(box):
    _need_gpu()
    _check_ring("gpu", box, 320, 892, "C")


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.parametrize("box", [251, 243])
def test_gpu_largest_front_box_halo_at_native_scale(box):
    _need_gpu()
    _check_ring("gpu", box, 400, None, "C")


@pytest.mark.gpu
def test_gpu_cancel_during_v2b_gather(monkeypatch):
    _need_gpu()
    from summicron.render import _engine_gpu as gmod
    ev = threading.Event()
    real_g = gmod.gpu_layered_gather
    n = []

    def g(**kw):
        n.append(1)
        if len(n) == 2:
            ev.set()
        return real_g(**kw)

    monkeypatch.setattr(gmod, "gpu_layered_gather", g)
    with pytest.raises(CancelledError):
        _render("gpu", sparse_rows_scene(), cancel=ev, **LDR_KW)
    assert len(n) == 2


# ---------------------------------------------------------------------------
# 10. round 2 (after C7b / C6R / CF): the lazy front plan, the per-row V2c
#     rebuilds, the skip-holes front gathers, the field-edge tile corner,
#     empty front slabs and the per-frame intermediates
# ---------------------------------------------------------------------------

def _spy_tail(monkeypatch):
    """Capture the per-frame accumulators handed to the shared tail
    (C_F, A_F, col_i, cov_i) — copies, so later in-place work cannot hide
    a per-tile normalisation."""
    got = []
    real = front_mod._front_tail

    def spy(plan, C_F, A_F, col_i, cov_i, B_m, active_nodes):
        got.append(dict(
            C_F=np.array(C_F, copy=True), A_F=np.array(A_F, copy=True),
            col_i=None if col_i is None else np.array(col_i, copy=True),
            cov_i=None if cov_i is None else np.array(cov_i, copy=True),
            rows=list(plan["rows"]), S=np.array(plan["S"], copy=True)))
        return real(plan, C_F, A_F, col_i, cov_i, B_m, active_nodes)

    monkeypatch.setattr(front_mod, "_front_tail", spy)
    return got


def _e(ref, got):
    r = np.asarray(ref, dtype=np.float64)
    g = np.asarray(got, dtype=np.float64)
    return float((np.abs(g - r) / np.maximum(np.abs(r), 1.0)).max())


def _check_intermediates(ri, gi, cap):
    """Per-frame accumulators within the engine's max-e ceiling, PER PIXEL,
    and the transmission t = max(0, 1 - A_F) with them."""
    assert ri["rows"] == gi["rows"]
    assert np.array_equal(ri["S"], gi["S"])
    out = {}
    for k in ("C_F", "A_F", "col_i", "cov_i"):
        if ri[k] is None:
            assert gi[k] is None, k
            continue
        out[k] = _e(ri[k], gi[k])
    t_r = np.maximum(0.0, 1.0 - ri["A_F"].astype(np.float64))
    t_g = np.maximum(0.0, 1.0 - gi["A_F"].astype(np.float64))
    out["t"] = float(np.abs(t_g - t_r).max())
    bad = {k: v for k, v in out.items() if not v <= cap}
    assert not bad, (out, cap)
    return out


@pytest.mark.slow
def test_per_frame_accumulators_across_seams_tiled(monkeypatch):
    """A_F, the transmission, C_F and the V2c col_i/cov_i are PER-FRAME
    sums: compared per pixel across the tile seams through the silhouette
    (a per-tile normalised coverage would move A_F at the seam by far more
    than the tiled max e 1e-5)."""
    scene = _SEAM_BUILDS["square_320"]()
    tails = _spy_tail(monkeypatch)
    ref = _render("reference", scene, **LDR_KW)
    til = _render("tiled", scene, **LDR_KW)
    ri, ti = tails
    # precondition: the coverage straddles the tile seam row/col 294
    a = ri["A_F"]
    assert float(a[SEAM - 10:SEAM, SEAM - 10:SEAM + 10].max()) > 0.2
    assert float(a[SEAM + 1:SEAM + 11, SEAM - 10:SEAM + 10].max()) > 0.2
    assert ri["col_i"] is not None          # V2c live
    _check_intermediates(ri, ti, 1e-5)
    res = _eval(ref, til, "B")
    assert res["ok"], tolerance.summary(res)


# A tile corner at radial_frac > 0.9: front K 31 -> N 324, T 294, so the
# tile corner (588, 588) of a 600 x 600 frame sits at radial_frac 0.96.
FE_N = 600
FE_C = 2 * SEAM                    # 588


def field_edge_corner_scene(n=FE_N):
    tensor = fes.make_engine_tensor(n)
    u8 = fes.scene_image(n, seed=83)
    depth = np.full((n, n), FOCUS, dtype=np.float32)
    yy, xx = np.mgrid[0:n, 0:n]
    c = FE_C
    depth[(yy - c) ** 2 + (xx - c) ** 2 < 20 ** 2] = fes.z_for_dp(1.6)
    depth[(yy - SEAM) ** 2 + (xx - c) ** 2 < 14 ** 2] = fes.z_for_dp(0.6)
    for (y, x) in ((c, c), (c - 17, c), (c, c - 17), (c + 8, c + 8),
                   (SEAM, c), (c, SEAM)):
        u8[y - 1:y + 2, x - 1:x + 2] = 255
        depth[y - 1:y + 2, x - 1:x + 2] = fes.z_for_dp(2.0)
    return tensor, _img(u8), depth, depth < np.float32(FOCUS - 1e-9)


def _radial_frac(y, x, h, w):
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    return float(np.hypot(y - cy, x - cx) / np.hypot(cy, cx))


def test_field_edge_tile_corner_scene_geometry():
    _, _, depth, mask = field_edge_corner_scene()
    assert _radial_frac(FE_C, FE_C, FE_N, FE_N) > 0.9
    assert mask[FE_C, FE_C] and mask[SEAM, FE_C]
    T, tiles = ts.plan_tiles(FE_N, FE_N, fes.BOX_F,
                             ts.tile_n_for_ksize(fes.BOX_F))
    assert T == SEAM, T


def _field_edge_check(engine, tier, cap, monkeypatch):
    scene = field_edge_corner_scene()
    tails = _spy_tail(monkeypatch)
    ref = _render("reference", scene, **LDR_KW)
    got = _render(engine, scene, **LDR_KW)
    for r in (ref, got):
        _assert_live(r)
    assert _front_line(ref) == _front_line(got)
    _check_intermediates(tails[0], tails[1], cap)
    res = _eval(ref, got, tier)
    assert res["ok"], tolerance.summary(res)
    # the four quadrant windows around the field-edge corner: real spill,
    # each inside the engine's per-pixel max e
    r = ref["lin"].astype(np.float64)
    g = got["lin"].astype(np.float64)
    pf, c = fes.PF, FE_C
    for (ys, xs) in ((slice(c - pf, c), slice(c - pf, c)),
                     (slice(c - pf, c), slice(c + 1, FE_N)),
                     (slice(c + 1, FE_N), slice(c - pf, c)),
                     (slice(c + 1, FE_N), slice(c + 1, FE_N))):
        e = np.abs(g[ys, xs] - r[ys, xs]) / np.maximum(r[ys, xs], 1.0)
        assert float(e.max()) <= cap, (ys, xs, float(e.max()))


@pytest.mark.slow
def test_field_edge_tile_corner_front_lights_tiled(monkeypatch):
    _field_edge_check("tiled", "B", 1e-5, monkeypatch)


@pytest.mark.gpu
def test_field_edge_tile_corner_front_lights_gpu(monkeypatch):
    _need_gpu()
    _field_edge_check("gpu", "C", 1e-4, monkeypatch)


# --- empty / degenerate front slabs ---------------------------------------

def near_focus_only_scene(n=96, dp=0.004):
    """Every front pixel a hair in front of focus (the IMG_6915 class,
    max 0.004 D): every row j >= 1 is omega-skipped, only the focus delta
    row runs."""
    tensor = fes.make_engine_tensor(n)
    u8 = fes.scene_image(n, seed=89)
    depth = np.full((n, n), FOCUS, dtype=np.float32)
    depth[30:60, 30:60] = fes.z_for_dp(dp)
    u8[44:47, 44:47] = 255
    return tensor, _img(u8), depth, depth < np.float32(FOCUS - 1e-9)


def single_pixel_scene(n=96, dp=1.0):
    tensor = fes.make_engine_tensor(n)
    u8 = fes.scene_image(n, seed=97)
    depth = np.full((n, n), FOCUS, dtype=np.float32)
    depth[50, 41] = fes.z_for_dp(dp)
    u8[50, 41] = 255
    return tensor, _img(u8), depth, depth < np.float32(FOCUS - 1e-9)


def beyond_last_node_scene(n=96, dp=3.0):
    """Every front pixel NEARER than the last traced node (+2.0 D): the Q3
    clamp puts all of them on the last row."""
    tensor = fes.make_engine_tensor(n)
    u8 = fes.scene_image(n, seed=101)
    depth = np.full((n, n), FOCUS, dtype=np.float32)
    depth[20:44, 52:76] = fes.z_for_dp(dp)
    u8[31:34, 63:66] = 255
    return tensor, _img(u8), depth, depth < np.float32(FOCUS - 1e-9)


_DEGENERATE = {
    "near_focus_only": near_focus_only_scene,
    "single_pixel": single_pixel_scene,
    "beyond_last_node": beyond_last_node_scene,
}


@pytest.mark.parametrize("name", sorted(_DEGENERATE))
@pytest.mark.slow
def test_degenerate_front_slabs_tiled(name, monkeypatch):
    scene = _DEGENERATE[name]()
    plans = _spy_plan(monkeypatch)
    tails = _spy_tail(monkeypatch)
    ref = _render("reference", scene, **LDR_KW)
    calls = _spy_front_calls(monkeypatch, eng_mod, "tiled_front_call")
    til = _render("tiled", scene, **LDR_KW)
    rows = plans[-1]["rows"]
    assert plans[0]["rows"] == rows
    if name == "near_focus_only":
        assert rows == [0], rows           # only the focus delta row runs
        assert "active_front_slabs=0/" in _front_line(til)
    if name == "beyond_last_node":
        assert rows[-1] == len(fes.FRONT_DP), rows
    assert calls == [(j, k) for j in rows for k in KINDS], calls
    assert _front_line(ref) == _front_line(til)
    for k in ("front_px", "front_support_px"):
        assert ref["stats"][k] == til["stats"][k], k
    _check_intermediates(tails[0], tails[1], 1e-5)
    res = _eval(ref, til, "B")
    assert res["ok"], tolerance.summary(res)


# --- the gpu front call with the REAL gpu_front_call (FAST, no mlx) ---------

def _simulate_gpu_real_front(monkeypatch, *, fail_kind=None):
    """availability() -> usable; ONLY ``gpu_layered_gather`` stands in (by
    the tiled gather, the same Route A contract), so the REAL
    ``gpu_front_call`` and ``_gpu_front_executor`` run. Records, per gather,
    whether it was a front call and the C7b ``_SKIP_HOLES`` value it saw."""
    from summicron.render import _engine_gpu as gmod
    monkeypatch.setattr(gmod, "availability", lambda: None)
    rec = []
    real_g = eng_mod.tiled_layered_gather

    def g(**kw):
        n_slab = int(np.asarray(kw["slab_w"]).shape[0])
        rec.append((n_slab, bool(gmod._SKIP_HOLES.get())))
        if fail_kind is not None and len(rec) == fail_kind:
            raise RuntimeError("simulated Metal command buffer failure")
        return real_g(**kw)

    monkeypatch.setattr(gmod, "gpu_layered_gather", g)
    return gmod, rec


@pytest.mark.slow
def test_gpu_skip_holes_is_scoped_to_front_calls_simulated(monkeypatch):
    """The C7b ContextVar is True inside every front gather and False for
    the back and V2b gathers (a leak into the back pass would drop its
    holes fill); the real gpu front executor stays within the ceilings."""
    scene = sparse_rows_scene()
    ref = _render("reference", scene, **LDR_KW)
    plans = _spy_plan(monkeypatch)
    gmod, rec = _simulate_gpu_real_front(monkeypatch)
    _forbid_reference(monkeypatch)
    got = _render("gpu", scene, **LDR_KW)
    rows = plans[-1]["rows"]
    D = int(scene[0]["kernels"].shape[1])
    assert rec[:3] == [(D, False)] * 3, rec
    assert rec[3:] == [(1, True)] * (4 * len(rows)), rec
    assert gmod._SKIP_HOLES.get() is False
    _assert_live(got)
    res = _eval(ref, got, "B")
    assert res["ok"], tolerance.summary(res)


@pytest.mark.parametrize("fail_at", [4, 6])
def test_gpu_skip_holes_resets_after_a_front_failure(monkeypatch, fail_at):
    """A device failure inside a front gather propagates (no fallback) and
    leaves ``_SKIP_HOLES`` reset, so the NEXT render's back pass still
    fills holes."""
    scene = sparse_rows_scene()
    gmod, rec = _simulate_gpu_real_front(monkeypatch, fail_kind=fail_at)
    _forbid_reference(monkeypatch)
    with pytest.raises(RuntimeError, match="simulated Metal"):
        _render("gpu", scene, **LDR_KW)
    assert len(rec) == fail_at and rec[-1] == (1, True), rec
    assert gmod._SKIP_HOLES.get() is False


def test_gpu_skip_holes_resets_after_cancel(monkeypatch):
    ev = threading.Event()
    scene = sparse_rows_scene()
    gmod, rec = _simulate_gpu_real_front(monkeypatch)
    real_call = gmod.gpu_front_call
    kinds = []

    def f(**kw):
        kinds.append(kw["kind"])
        if kw["kind"] == "inpaint_coverage":
            ev.set()
        return real_call(**kw)

    monkeypatch.setattr(gmod, "gpu_front_call", f)
    with pytest.raises(CancelledError):
        _render("gpu", scene, cancel=ev, **LDR_KW)
    assert kinds == list(KINDS), kinds
    assert gmod._SKIP_HOLES.get() is False


# --- the reference V2c spectra cap does not move the engine comparison -----

@pytest.mark.slow
def test_reference_v2c_cap_crossing_keeps_tiled_inside_ceilings(monkeypatch):
    """C7b: above ``_V2C_SPECTRA_CACHE_BYTES`` the reference rebuilds the
    V2c spectra per call. Forced below the cap the reference must agree
    with its cached self (rtol 1e-6) and the tiled engine must stay inside
    its ceilings against BOTH."""
    scene = sparse_rows_scene()
    ref_cached = _render("reference", scene, **LDR_KW)
    monkeypatch.setattr(front_mod, "_V2C_SPECTRA_CACHE_BYTES", 0)
    built = []
    real_b = convolve._build_image_fft_state

    def b(*a, **k):
        built.append(1)
        return real_b(*a, **k)

    monkeypatch.setattr(convolve, "_build_image_fft_state", b)
    ref_percall = _render("reference", scene, **LDR_KW)
    rows = ref_percall["plan"]["rows"]
    # colour + coverage + 2 V2c states per row (none cached across rows)
    assert len(built) >= 4 * len(rows), (len(built), rows)
    np.testing.assert_allclose(ref_percall["lin"], ref_cached["lin"],
                               rtol=1e-6, atol=1e-7)
    monkeypatch.setattr(convolve, "_build_image_fft_state", real_b)
    til = _render("tiled", scene, **LDR_KW)
    for r in (ref_cached, ref_percall):
        res = _eval(r, til, "B")
        assert res["ok"], tolerance.summary(res)


# --- the memory guard through the environment variable --------------------

def test_memory_guard_env_budget_is_engine_agnostic(monkeypatch):
    """``ISUMMICRON_MAX_BYTES`` (read per call) between the front-free and
    the front estimate refuses the front render identically on every
    engine, before any gather; a budget at the front estimate admits it."""
    scene = sparse_rows_scene()
    H, W, D, kw = _guard_kw(scene)
    F1 = int(scene[0]["front"]["kernels"].shape[1]) + 1
    free = convolve._estimate_peak_bytes(H, W, D, **kw)
    front = convolve._estimate_peak_bytes(
        H, W, D, front_slabs=F1, front_kernel_size=fes.BOX_F, **kw)
    assert front > free
    monkeypatch.setenv("ISUMMICRON_MAX_BYTES", str((free + front) // 2))
    from summicron.render import _engine_gpu as gmod
    monkeypatch.setattr(gmod, "availability", lambda: None)
    touched = []
    for mod, name in ((eng_mod, "tiled_layered_gather"),
                      (eng_mod, "tiled_front_call"),
                      (gmod, "gpu_layered_gather"), (gmod, "gpu_front_call")):
        monkeypatch.setattr(mod, name,
                            lambda *a, _n=name, **k: touched.append(_n))
    msgs = {}
    for engine in ("reference", "tiled", "gpu"):
        with pytest.raises(convolve.MemoryBudgetError) as ei:
            _render(engine, scene, **LDR_KW)
        msgs[engine] = str(ei.value)
    assert len(set(msgs.values())) == 1, msgs
    assert touched == [], touched
    monkeypatch.undo()
    monkeypatch.setenv("ISUMMICRON_MAX_BYTES", str(front))
    _assert_live(_render("tiled", scene, **LDR_KW))


@pytest.mark.slow
def test_planted_per_tile_coverage_is_caught(monkeypatch):
    """Sensitivity of the per-frame accumulator check: a coverage call
    whose output is rescaled by 1e-3 inside ONE front tile (a per-tile
    normalisation stand-in) must fail it."""
    scene = _SEAM_BUILDS["square_320"]()
    tails = _spy_tail(monkeypatch)
    _render("reference", scene, **LDR_KW)
    real = eng_mod.tiled_front_call

    def mut(**kw):
        D, Bt, w = real(**kw)
        if kw["kind"] == "coverage":
            D = D.copy()
            D[SEAM:, SEAM:] *= np.float32(1.001)
        return D, Bt, w

    monkeypatch.setattr(eng_mod, "tiled_front_call", mut)
    _render("tiled", scene, **LDR_KW)
    with pytest.raises(AssertionError):
        _check_intermediates(tails[0], tails[1], 1e-5)


# --- the kernel bank with a ring to the box edge at the 2048 even-zoom K ----

def _ring_bank_scene(box, k):
    scene = fes.flat_fg(0.3, n=64, box_f=box,
                        corpus_ref=int(round(64 * float(box) / k)))
    if box not in _RING_CACHE:
        _RING_CACHE[box] = _ring_front(box)
    scene[0]["front"]["kernels"] = _RING_CACHE[box]
    return scene


@pytest.mark.parametrize("box,k", [(251, 91), (243, 87)])
@pytest.mark.slow
def test_ring_bank_hashes_equal_reference_at_2048_k_tiled(box, k):
    """G-C4 with the HALO kernel (mass on a ring reaching the box edge,
    where an even-zoom paste or a crop would bite first): every front label
    the tiled engine transforms hashes equal to the reference's."""
    from tests.unit.test_s35_front_bank import (
        _capture_reference, _capture_tiled, _compare_front_hashes)
    scene = _ring_bank_scene(box, k)
    tiled = _capture_tiled(scene)
    ref = _capture_reference(scene)
    assert any(f"K={k}" in ln for ln in tiled["lines"]), tiled["lines"]
    assert _compare_front_hashes(tiled, ref) > 20


# ---------------------------------------------------------------------------
# 11. round 3 (after CF2): bad front stacks on every engine, the macOS
#     pressure relief on the front path only, the C7b ContextVar across
#     threads, concurrent renders, frames smaller than the front kernel,
#     the pix_scale 0.95 zoom boundary, extreme depth values, tall / one-px
#     tile seams, and the real-mlx cancel inside a front call
# ---------------------------------------------------------------------------

def _bad_stack_scene(*, front, shape=None, box=None, n=64):
    """A hand-built v2 dict whose front stack is non-square (``shape``)
    and / or whose ``box`` disagrees with the kernel side; ``front`` puts a
    +1.5 D patch in front of focus, else the whole frame is behind it."""
    tensor = fes.make_engine_tensor(n)
    u8 = fes.scene_image(n, seed=5)
    depth = np.full((n, n), FOCUS if front else FOCUS + 0.5,
                    dtype=np.float32)
    if front:
        depth[28:36, 28:36] = fes.z_for_dp(1.5)
        u8[31:34, 31:34] = 255
    kf = tensor["front"]["kernels"]
    if shape is not None:
        tensor["front"]["kernels"] = np.ascontiguousarray(
            kf[..., :shape[0], :shape[1]])
        tensor["front"]["box"] = shape[1]
    if box is not None:
        tensor["front"]["box"] = box
    return tensor, _img(u8), depth, depth < np.float32(FOCUS - 1e-9)


def _count_gathers(monkeypatch):
    """Sim gpu (availability usable, the gather by the tiled one) and count
    every gather of every engine."""
    from summicron.render import _engine_gpu as gmod
    monkeypatch.setattr(gmod, "availability", lambda: None)
    n = []
    real_t = eng_mod.tiled_layered_gather

    def t(**kw):
        n.append("tiled")
        return real_t(**kw)

    def g(**kw):
        n.append("gpu")
        return real_t(**kw)

    monkeypatch.setattr(eng_mod, "tiled_layered_gather", t)
    monkeypatch.setattr(gmod, "gpu_layered_gather", g)
    return n


def _render_plain(engine, scene, **kw):
    tensor, img, depth, mask = scene
    with contextlib.redirect_stdout(io.StringIO()):
        return convolve.render(img, tensor, depth_m=depth, front_focus=True,
                               front_mask=mask, engine=engine, stats={},
                               **LDR_KW, **kw)


@pytest.mark.parametrize("occ", ["off", "on"])
@pytest.mark.parametrize("engine", ["reference", "tiled", "gpu"])
@pytest.mark.parametrize("shape", [(31, 29), (29, 31)])
def test_nonsquare_front_stack_with_front_pixels_refused_before_any_gather(
        shape, engine, occ, monkeypatch):
    """CF2 FIX-3(c): a non-square front stack with front pixels is refused
    on EVERY engine (and with --occlusion-compositing on), one ValueError,
    before any gather runs."""
    n = _count_gathers(monkeypatch)
    with pytest.raises(ValueError, match="square"):
        _render_plain(engine, _bad_stack_scene(front=True, shape=shape),
                      occlusion_compositing=occ)
    assert n == [], n


@pytest.mark.parametrize("occ", ["off", "on"])
@pytest.mark.parametrize("front", [True, False])
@pytest.mark.parametrize("engine", ["reference", "tiled", "gpu"])
def test_box_mismatch_refused_on_every_engine_before_any_gather(
        engine, front, occ, monkeypatch):
    """CF FIX-2: a square stack whose ``box`` disagrees with the kernel
    side is refused on every engine, with and without front pixels, with
    the SAME message, before any gather."""
    n = _count_gathers(monkeypatch)
    with pytest.raises(ValueError) as ei:
        _render_plain(engine, _bad_stack_scene(front=front, box=29),
                      occlusion_compositing=occ)
    assert str(ei.value) == ("front box metadata 29 != front kernel side 31; "
                             "refusing a clipped front support")
    assert n == [], n


@pytest.mark.parametrize("occ", ["off", "on"])
@pytest.mark.parametrize("engine", ["tiled", "gpu"])
def test_nonsquare_front_stack_front_free_refused_like_reference(
        engine, occ, monkeypatch):
    _count_gathers(monkeypatch)
    scene = _bad_stack_scene(front=False, shape=(31, 29))
    assert not scene[3].any()
    with pytest.raises(ValueError, match="square"):
        _render_plain("reference", scene, occlusion_compositing=occ)
    with pytest.raises(ValueError, match="square"):
        _render_plain(engine, scene, occlusion_compositing=occ)


# --- the macOS pressure relief runs on the FRONT path only ----------------

def _count_relief(monkeypatch, *, raise_it=False):
    n = []

    def fn(zone, goal):
        n.append((zone, goal))
        if raise_it:
            raise OSError("simulated malloc_zone_pressure_relief failure")
        return 0

    monkeypatch.setattr(front_mod, "_RELIEF_FN", fn)
    return n


@pytest.mark.parametrize("engine", ["reference", "tiled", "gpu"])
@pytest.mark.slow
def test_pressure_relief_runs_on_the_front_path_only(engine, monkeypatch):
    """RULINGS 2026-12-01 (DC-17 item 2): the relief call is 'front path
    only'. Switch OFF and switch ON on a FRONT-FREE v2 scene call it zero
    times on every engine; a front render calls it (so the counter is
    live)."""
    _count_gathers(monkeypatch)
    calls = _count_relief(monkeypatch)
    free = _bad_stack_scene(front=False)
    t, img, depth, _ = free
    with contextlib.redirect_stdout(io.StringIO()):
        convolve.render(img, t, depth_m=depth, front_focus=False,
                        engine=engine, stats={}, **LDR_KW)
    assert calls == [], ("switch OFF", len(calls))
    _render_plain(engine, free)
    assert calls == [], ("switch ON, front-free", len(calls))
    _render_plain(engine, sparse_rows_scene())
    assert len(calls) > 0
    assert all(c == (None, 0) for c in calls), calls[:3]


@pytest.mark.parametrize("engine", ["reference", "tiled"])
@pytest.mark.slow
def test_pressure_relief_failure_never_changes_the_render(engine,
                                                          monkeypatch):
    scene = sparse_rows_scene()
    good = _render(engine, scene, **LDR_KW)
    calls = _count_relief(monkeypatch, raise_it=True)
    bad = _render(engine, scene, **LDR_KW)
    assert len(calls) > 0
    _assert_live(bad)
    np.testing.assert_allclose(bad["lin"], good["lin"], rtol=1e-6, atol=1e-7)


# --- the C7b ContextVar is per thread ----------------------------------------

def test_gpu_skip_holes_contextvar_isolated_across_threads(monkeypatch):
    """Thread F sits INSIDE a gpu front gather (``_SKIP_HOLES`` True) while
    thread B runs a front-free gpu render: every back gather of B must see
    ``_SKIP_HOLES`` False (a leak would drop B's holes fill)."""
    from summicron.render import _engine_gpu as gmod
    monkeypatch.setattr(gmod, "availability", lambda: None)
    real_g = eng_mod.tiled_layered_gather
    rec, lock = [], threading.Lock()
    f_in, b_done = threading.Event(), threading.Event()

    def g(**kw):
        name = threading.current_thread().name
        n_slab = int(np.asarray(kw["slab_w"]).shape[0])
        with lock:
            rec.append((name, n_slab, bool(gmod._SKIP_HOLES.get())))
        if name == "adv-F" and n_slab == 1 and not f_in.is_set():
            f_in.set()
            assert b_done.wait(120), "thread B never finished"
        return real_g(**kw)

    monkeypatch.setattr(gmod, "gpu_layered_gather", g)
    scene_f = sparse_rows_scene()
    t, img, depth, _ = _bad_stack_scene(front=False, n=96)
    out, errs = {}, []

    def run_f():
        try:
            out["F"] = convolve.render(
                scene_f[1], scene_f[0], depth_m=scene_f[2], front_focus=True,
                front_mask=scene_f[3], engine="gpu", stats={}, **LDR_KW)[1]
        except Exception as e:      # pragma: no cover - reported below
            errs.append(("F", repr(e)))
            f_in.set()

    def run_b():
        try:
            assert f_in.wait(120)
            out["B"] = convolve.render(
                img, t, depth_m=depth, front_focus=True,
                front_mask=np.zeros(depth.shape, bool), engine="gpu",
                stats={}, **LDR_KW)[1]
        except Exception as e:      # pragma: no cover - reported below
            errs.append(("B", repr(e)))
        finally:
            b_done.set()

    with contextlib.redirect_stdout(io.StringIO()):
        tf = threading.Thread(target=run_f, name="adv-F")
        tb = threading.Thread(target=run_b, name="adv-B")
        tf.start()
        tb.start()
        tf.join(300)
        tb.join(300)
    assert not errs, errs
    b = [r for r in rec if r[0] == "adv-B"]
    assert b and all(not s for (_, _, s) in b), b
    assert any(n == 1 and s for (nm, n, s) in rec if nm == "adv-F"), rec
    assert gmod._SKIP_HOLES.get() is False


# --- concurrent front renders --------------------------------------------------

@pytest.mark.slow
def test_concurrent_front_renders_match_serial():
    """Module state (the lazy plan, the V2c spectra cache, the relief
    lookup, the tiled pools) shared across concurrent renders must not
    leak: four renders (reference / tiled x two scenes) in parallel each
    equal their serial self within rtol 1e-6."""
    scenes = {"rows": sparse_rows_scene(), "omega": omega_skip_scene()}
    jobs = [(e, k) for e in ("reference", "tiled") for k in scenes]

    def one(e, k):
        tensor, img, depth, mask = scenes[k]
        return convolve.render(img, tensor, depth_m=depth, front_focus=True,
                               front_mask=mask, engine=e, stats={},
                               **LDR_KW)[1]

    out, errs = {}, []
    with contextlib.redirect_stdout(io.StringIO()):
        serial = {j: one(*j) for j in jobs}

        def run(j):
            try:
                out[j] = one(*j)
            except Exception as e:  # pragma: no cover - reported below
                errs.append((j, repr(e)))

        ths = [threading.Thread(target=run, args=(j,)) for j in jobs]
        for t in ths:
            t.start()
        for t in ths:
            t.join(300)
    assert not errs, errs
    for j in jobs:
        np.testing.assert_allclose(out[j], serial[j], rtol=1e-6, atol=1e-7,
                                   err_msg=str(j))


# --- frames smaller than the front kernel; lights on the frame border ------

def _small_frame_scene(n, light, *, box_f=fes.BOX_F, corpus_ref=None):
    tensor = fes.make_engine_tensor(n, box_f=box_f, corpus_ref=corpus_ref)
    u8 = fes.scene_image(n, seed=5)
    depth = np.full((n, n), FOCUS, dtype=np.float32)
    y, x = light
    ys, xs = slice(max(0, y - 2), y + 3), slice(max(0, x - 2), x + 3)
    depth[ys, xs] = fes.z_for_dp(1.5)
    u8[max(0, y - 1):y + 2, max(0, x - 1):x + 2] = 255
    return tensor, _img(u8), depth, depth < np.float32(FOCUS - 1e-9)


_SMALL = {
    "n12_centre": (12, (6, 6)),           # frame < pf (15) < K (31)
    "n20_centre": (20, (10, 10)),
    "n31_centre": (31, (15, 15)),         # frame == K
    "n40_corner": (40, (0, 0)),           # light ON the frame corner pixel
    "n40_last_px": (40, (39, 39)),
}


def _small_check(engine, tier, name, monkeypatch):
    n, light = _SMALL[name]
    scene = _small_frame_scene(n, light)
    ref = _render("reference", scene, **LDR_KW)
    got = _render(engine, scene, **LDR_KW)
    for r in (ref, got):
        _assert_live(r)
        assert "K=31" in _front_line(r)
    assert _front_line(ref) == _front_line(got)
    res = _eval(ref, got, tier)
    assert res["ok"], tolerance.summary(res)
    # the front light spreads (non-trivial comparison)
    assert float(np.abs(ref["lin"] - scene[1]).max()) > 1e-3


@pytest.mark.parametrize("name", sorted(_SMALL))
@pytest.mark.slow
def test_frame_smaller_than_front_kernel_tiled(name, monkeypatch):
    _small_check("tiled", "B", name, monkeypatch)


@pytest.mark.gpu
@pytest.mark.parametrize("name", sorted(_SMALL))
def test_frame_smaller_than_front_kernel_gpu(name, monkeypatch):
    _need_gpu()
    _small_check("gpu", "C", name, monkeypatch)


# --- the pix_scale 0.95 zoom boundary of the front K ----------------------

_PS = {"ps0.970": (99, 31), "ps0.951": (101, 31), "ps0.941": (102, 29)}


def _ps_check(engine, tier, name):
    corpus_ref, k = _PS[name]
    scene = _small_frame_scene(96, (48, 70), corpus_ref=corpus_ref)
    ref = _render("reference", scene, **LDR_KW)
    got = _render(engine, scene, **LDR_KW)
    for r in (ref, got):
        _assert_live(r)
        assert f"K={k}" in _front_line(r), _front_line(r)
    assert _front_line(ref) == _front_line(got)
    res = _eval(ref, got, tier)
    assert res["ok"], tolerance.summary(res)


@pytest.mark.parametrize("name", sorted(_PS))
@pytest.mark.slow
def test_front_zoom_boundary_tiled(name):
    _ps_check("tiled", "B", name)


@pytest.mark.gpu
@pytest.mark.parametrize("name", sorted(_PS))
def test_front_zoom_boundary_gpu(name):
    _need_gpu()
    _ps_check("gpu", "C", name)


# --- extreme depth values inside the front region -------------------------

@pytest.mark.parametrize("val", [np.inf, 0.0, -1.0, 1e-6])
@pytest.mark.parametrize("engine", ["tiled", "gpu"])
@pytest.mark.slow
def test_extreme_depth_values_engine_parity(engine, val, monkeypatch):
    """z = 0 / negative / 1e-6 m (beyond every front node: Q3 clamp) and
    +inf (behind) next to a real front patch: the engine matches the
    reference within its ceilings (gpu simulated by the tiled gather)."""
    _count_gathers(monkeypatch)
    t, img, depth, _ = _bad_stack_scene(front=True)
    depth = depth.copy()
    depth[10, 10] = np.float32(val)
    mask = depth < np.float32(FOCUS - 1e-9)
    scene = (t, img, depth, mask)
    ref = _render("reference", scene, **LDR_KW)
    got = _render(engine, scene, **LDR_KW)
    _assert_live(got)
    assert _front_line(ref) == _front_line(got)
    assert np.isfinite(got["lin"]).all()
    res = _eval(ref, got, "B")
    assert res["ok"], tolerance.summary(res)


@pytest.mark.parametrize("engine", ["reference", "tiled", "gpu"])
def test_nan_depth_raises_the_same_gate_on_every_engine(engine, monkeypatch):
    _count_gathers(monkeypatch)
    t, img, depth, _ = _bad_stack_scene(front=True)
    depth = depth.copy()
    depth[10, 10] = np.nan
    with pytest.raises(RuntimeError, match="Gate FAIL: NaN in layered output"):
        _render_plain(engine, (t, img, depth,
                               depth < np.float32(FOCUS - 1e-9)))


# --- tall frames and a ONE-pixel last tile column -------------------------

_SEAM_R3 = {
    "tall_620x120": lambda: seam_scene(620, 120, corner=(SEAM, 60)),
    "w295_one_px_column": lambda: seam_scene(300, SEAM + 1,
                                             corner=(150, SEAM)),
}


@pytest.mark.parametrize("name", sorted(_SEAM_R3))
@pytest.mark.slow
def test_seam_tall_and_one_px_tile_tiled(name, monkeypatch):
    scene = _SEAM_R3[name]()
    H, W = scene[2].shape
    T, tiles = ts.plan_tiles(H, W, fes.BOX_F, ts.tile_n_for_ksize(fes.BOX_F))
    assert T == SEAM and (H > T or W > T)
    tails = _spy_tail(monkeypatch)
    ref = _render("reference", scene, **LDR_KW)
    til = _render("tiled", scene, **LDR_KW)
    for r in (ref, til):
        _assert_live(r)
    assert _front_line(ref) == _front_line(til)
    _check_intermediates(tails[0], tails[1], 1e-5)
    res = _eval(ref, til, "B")
    assert res["ok"], tolerance.summary(res)


# --- real mlx: a cancel INSIDE a front call restores the gpu state --------

@pytest.mark.gpu
@pytest.mark.parametrize("at_kind", ["colour", "inpaint_coverage"])
def test_gpu_cancel_inside_a_front_call_restores_state(at_kind, monkeypatch):
    """G-C11 on the real device: the cancel is set while a front gather is
    RUNNING (from inside it), the render raises CancelledError, the cache
    limit depth is back to 0 and the C7b ContextVar is reset; the next gpu
    render still runs and matches the reference."""
    _need_gpu()
    from summicron.render import _engine_gpu as gmod
    ev = threading.Event()
    real_call = gmod.gpu_front_call

    def f(**kw):
        if kw["kind"] == at_kind:
            ev.set()
        return real_call(**kw)

    monkeypatch.setattr(gmod, "gpu_front_call", f)
    scene = sparse_rows_scene()
    with pytest.raises(CancelledError):
        _render("gpu", scene, cancel=ev, **LDR_KW)
    assert gmod._CACHE_DEPTH == 0
    assert gmod._SKIP_HOLES.get() is False
    monkeypatch.undo()
    got = _render("gpu", scene, **LDR_KW)
    ref = _render("reference", scene, **LDR_KW)
    _assert_live(got)
    res = _eval(ref, got, "C")
    assert res["ok"], tolerance.summary(res)
