"""s35 Tier C (C2): the tiled engine's front pass, engine-vs-reference
(locked-spec-s35-engines.md §3 C2 step 1 + §4 G-C3/G-C7/G-C8/G-C11/G-C12 for
tiled).

FAST (this file's checklist half):

* STEP 1 — the Route A equivalence smoke, FIRST: ``_tiled_front_executor``
  vs ``_front.reference_executor`` on the SAME shared plan and rows (built
  via ``_front._front_plan`` / ``_front._front_row_buffers``) on a block
  scene, a 9x9 light and the two-plane fixture, all four call kinds:
  ``D_j``/``Bt_j`` within the tiled ceilings ON the read region, EXACTLY 0
  outside it, and the ``W_j`` pair byte-equal (``wsum_c == wsum_v``,
  ``wsum_i == wsum_iv``). Every scene renders at pix_scale 1.0 (the tensor
  dict's ``corpus_ref_long_edge`` equals the frame long edge) AND at the
  2048-geometry scale (pix_scale 0.35854 by the C5 method: ``corpus_ref``
  set on a small frame), so the kernel-shrink branch of
  ``_build_basis_kernel`` (pix_scale < 0.95) is inside the smoke.
* the front-row coverage assertion: a ``tiled_front_call`` spy records ``j``
  across the fixtures — every row 0..F (with max omega_j >=
  ``_EMPTY_SKIP_THRESH``) is exercised.
* G-C3-style tiled-vs-reference sweeps over ``tests/fixtures/
  front_engine_scenes`` (full frame AND the field-edge annulus,
  tests/fixtures/tolerance.py TIERS["B"], never loosened).
* G-C7 stdout parity (non-convolved text identical across engines: line set,
  order, labels, integer counts; convolved-value fields reported, not
  asserted), G-C8 (outside S the tiled output equals tiled's OWN back
  output in the same render) and the G-C12 threads hook (1 vs 8, rtol 1e-6).

SLOW: the 2048-geometry legs (the C5 method: ``corpus_ref_long_edge`` set so
pix_scale matches the 2048 render), the mixed-N (long edge 2600) renders on
both real tensors, the depth-ramp scene and the thread-stability renders at
those sizes. Ceilings are never loosened; a miss is a STOP with numbers.

C3 GPU HALF (locked-spec-s35-engines.md §3 C3): the same gates for the gpu
engine — step-1 Route-A equivalence at the GPU ceilings (max e 1e-4,
p99.9 1e-5, ruling 5), front-row coverage through a ``gpu_front_call`` spy
(synthetic scenes AND both real lenses' chart legs, which tie rows 0..12 to
each lens), G-C3-style gpu-vs-reference sweeps at tier C (incl. two_planes,
the depth ramp and the OFF/ON headroom table, whose front-chart row runs on
the real v2 tensors of both lenses — never a synthetic-tensor stand-in), the
G-C3 EXTENDED scene set
— on the REAL v2 tensors of both lenses at the 2048-geometry scale by the
C5 method AND on the synthetic fixtures at pix_scale 1.0: 1 px / 3 px wires
at the ruled 4 diopters +0.3/+1.0/+1.6/+2.0 D, isolated pixels (single
front pixels) at +1.0/+1.6/+2.0 D, the 1 px / 3x3 / 9x9 light grid diffuse
and bright at +0.6/+1.0/+2.0 D at r 0/0.5/0.9, the behind slit at widths
1-3 px — every render printing its low-den (composite den < 1e-2) and
low-coverage (V2b cov < 1e-2 on S_b) populations separately with the
subset max_e / p99.9, G-C5's
geometry legs (the tile-edge impulse spill, the plane end and light 1 px
outside the tile, the rf >= 0.9 isolated light, the front-K N/T table incl.
mixed-N), G-C7 stdout
parity, G-C8's own-back copy and G-C12 determinism at the FIXED batch
configuration (two renders, rtol 1e-6 — no bit-identity across engines,
thread counts, batch or chunk settings, task rule). The G-C5 gpu legs live
HERE because C3's file list does not include
tests/unit/test_s35_engines_geometry.py (the tiled half; DEVIATION entry in
the C3 report). Every gpu leg is marked ``gpu`` and skips with a printed
reason where mlx is absent.
"""
from __future__ import annotations

import contextlib
import io

import numpy as np
import pytest
from scipy.ndimage import binary_dilation

from summicron.render import convolve
from summicron.render import _engine_tiled as eng_mod
from summicron.render import _front as front_mod
from summicron.render import _tile_schedule as ts
from tests.fixtures import front_engine_scenes as fes
from tests.fixtures import front_expect as fx
from tests.fixtures import tolerance

_STRUCT3 = np.ones((3, 3), dtype=bool)


@pytest.fixture(autouse=True)
def _live_modules():
    """W3: rebind the live modules every test (B3/B4/C1 file pattern)."""
    import importlib
    g = globals()
    g["convolve"] = importlib.import_module("summicron.render.convolve")
    g["front_mod"] = importlib.import_module("summicron.render._front")
    g["eng_mod"] = importlib.import_module("summicron.render._engine_tiled")
    g["gpu_mod"] = importlib.import_module("summicron.render._engine_gpu")
    yield


# ---------------------------------------------------------------------------
# shared scene render harness (cached: one render pair serves several tests)
# ---------------------------------------------------------------------------

def _render(engine, scene, *, front_focus=True, cancel=None, lines=None):
    tensor, u8, depth, mask = scene
    img = u8.astype(np.float32) / 255.0
    if lines is None:
        lines = []
    with contextlib.redirect_stdout(io.StringIO()):
        u8o, lin = convolve.render(
            img, tensor, depth_m=depth.astype(np.float32),
            occlusion_compositing="off", front_focus=front_focus,
            front_mask=mask if front_focus else None, engine=engine,
            on_progress=lines.append, cancel=cancel)
    return u8o, lin, lines


_PAIRS: dict = {}


def _pair(name):
    """Cached (reference, tiled) renders of a scene name, ON."""
    if name not in _PAIRS:
        scene = _scene(name)
        _PAIRS[name] = {
            "reference": _render("reference", scene),
            "tiled": _render("tiled", scene),
            "scene": scene,
        }
    return _PAIRS[name]


def _b4e_dark_lights(*, n=96, seed=89):
    """The B4E dark-scene front lights (spec §4 line 359 "the B4E dark-scene
    front lights"): the dark-scene conditions of the B4E package — a
    strictly-positive dark frame (values 2..5, the G-B14 energy-gate rule of
    test_s35_front_composite.py:144-149), a bright textured patch, and front
    lights over both: a bright 5x5 front light at +1.6 D on the dark base, a
    3x3 light at +0.6 D, and a DARK 3x3 front inset inside the bright patch
    (the additive front layer over a dark base, where a zeroed frame would
    trip the energy gate but a strictly-positive one must not)."""
    tensor = fes.make_engine_tensor(n)
    rng = np.random.default_rng(seed)
    u8 = np.full((n, n, 3), 2, dtype=np.uint8)
    u8 += rng.integers(0, 4, size=(n, n, 3), dtype=np.uint8)   # 2..5, > 0
    u8[20:40, 20:40] = 180
    u8[20:40, 20:40] += rng.integers(0, 40, size=(20, 20, 3), dtype=np.uint8)
    depth = np.full((n, n), fes.FOCUS, dtype=np.float32)
    depth[60:65, 46:51] = fes.z_for_dp(1.6)      # bright light, dark base
    u8[60:65, 46:51] = 250
    depth[70:73, 80:83] = fes.z_for_dp(0.6)      # smaller light
    u8[70:73, 80:83] = 210
    depth[30:33, 60:63] = fes.z_for_dp(1.0)      # DARK inset, bright patch
    u8[30:33, 60:63] = 10
    return tensor, u8, depth, depth < np.float32(fes.FOCUS - 1e-9)


_SCENES = {
    "thin_1px_1.0": lambda: fes.thin_wire(1.0, 1),
    "thin_3px_0.3": lambda: fes.thin_wire(0.3, 3),
    "behind_slit": lambda: fes.behind_slit(2),
    "two_planes": fes.two_planes,
    "dense_block": lambda: fes.dense_block(dp=0.6, light=15),
    "two_rows_plane": fes.two_rows_plane,
    "flat_fg_p03": lambda: fes.flat_fg(0.3),
    "flat_fg_p10": lambda: fes.flat_fg(1.0),
    "flat_fg_p005": lambda: fes.flat_fg(0.05),
    "b4e_dark_lights": _b4e_dark_lights,
    "q3_clamped": fes.q3_clamped,
    "corner_lights": lambda: fes.corner_light_scene(1.0),
    "row_sweep": fes.row_sweep,
    "tile_halo": fes.tile_halo_scene,
}


def _scene(name):
    return _SCENES[name]()


FAST_SCENES = [n for n in _SCENES if n not in ("row_sweep", "tile_halo",
                                               "two_planes")]


@pytest.mark.parametrize("name", FAST_SCENES)
@pytest.mark.slow
def test_scene_within_tiled_ceilings(name):
    """G-C3-style tiled-vs-reference over the fixtures: full frame and the
    field-edge annulus, TIERS["B"] ceilings (max e <= 1e-5, p99.9 <= 1e-6)."""
    p = _pair(name)
    res = tolerance.evaluate(p["reference"][1], p["tiled"][1], tier="B",
                             ref8=p["reference"][0], test8=p["tiled"][0])
    assert res["ok"], f"{name}: {tolerance.summary(res)}"
    assert any(ln.startswith("  front-pass:") for ln in p["tiled"][2]), name
    assert "not implemented" not in "\n".join(p["tiled"][2])


@pytest.mark.slow
def test_two_planes_and_ramp_within_ceilings():
    for name in ("two_planes",):
        p = _pair(name)
        res = tolerance.evaluate(p["reference"][1], p["tiled"][1], tier="B",
                                 ref8=p["reference"][0], test8=p["tiled"][0])
        assert res["ok"], f"{name}: {tolerance.summary(res)}"
    # the depth ramp crosses every node on a full frame: heavy, slow
    p = {e: _render(e, _scene("row_sweep")) for e in ("reference", "tiled")}
    res = tolerance.evaluate(p["reference"][1], p["tiled"][1], tier="B")
    assert res["ok"], tolerance.summary(res)
    ramp = _render("tiled", fes.depth_ramp())
    ramp_ref = _render("reference", fes.depth_ramp())
    res = tolerance.evaluate(ramp_ref[1], ramp[1], tier="B")
    assert res["ok"], "depth_ramp: " + tolerance.summary(res)


# ---------------------------------------------------------------------------
# STEP 1: Route A equivalence smoke — executor vs executor on one plan
# ---------------------------------------------------------------------------

def _scaled_k(kbox, ps):
    return max(3, int(round(kbox * ps)) | 1) if ps < 0.95 else int(kbox)


def _plan_for(scene, *, bright_thresh=1e9, bright_stamp_gain=None):
    """Build the shared plan + img_lin the way the call site does (E2/Q3/
    Q2c-b forms mirrored by the C1 test file's harness)."""
    tensor, u8, depth, mask = scene
    H = W = depth.shape[0]
    cr = tensor.get("corpus_ref_long_edge")
    ps = (max(H, W) / float(cr)) if cr is not None else 1.0
    od_f_wf = np.concatenate(
        ([fes.FOCUS],
         np.asarray(tensor["front"]["object_distances_m"], dtype=np.float64)))
    zt = np.minimum(np.asarray(depth, dtype=np.float32),
                    np.float32(fes.FOCUS)).astype(np.float32)
    _, beyond = front_mod.front_slab_weights(zt, mask, od_f_wf)
    ztw = np.where(beyond, np.float32(float(od_f_wf[-1])), zt).astype(
        np.float32)
    w_f, _ = front_mod.front_slab_weights(ztw, mask, od_f_wf)
    # the Q2c-b front dmap: the BACK curve at |dD| (mirrors convolve.render)
    od_b = np.asarray(tensor["object_distances_m"], dtype=np.float64)
    rat_b = np.asarray(tensor["defocus_ratios"], dtype=np.float64)
    x_b = np.abs(1.0 / od_b - 1.0 / fes.FOCUS)
    with np.errstate(divide="ignore", invalid="ignore"):
        dp = np.maximum(1.0 / ztw.astype(np.float64) - 1.0 / fes.FOCUS, 0.0)
    dmap_f = np.interp(dp, x_b, rat_b)
    over = dp > x_b[-1]
    if over.any():
        slope = (rat_b[-1] - rat_b[-2]) / (x_b[-1] - x_b[-2])
        dmap_f = dmap_f.copy()
        dmap_f[over] = rat_b[-1] + (dp[over] - x_b[-1]) * slope
    dmap_f = dmap_f.astype(np.float32)
    a_f = (np.cos(0.5 * np.pi * np.minimum(
        dmap_f / convolve.D_KNEE_LAYERED, 1.0)) ** 2).astype(np.float32)
    # S / S_b exactly as the call site (§2.4/§2.5): pf from the FRONT box,
    # pb from the back pass's own pad.
    pf = _scaled_k(int(tensor["front"]["box"]), ps) // 2
    pb = _scaled_k(int(tensor["kernels"].shape[2]), ps) // 2
    S = binary_dilation(mask, structure=_STRUCT3,
                        iterations=max(pf, pb) + 1)
    S_b = (binary_dilation(mask, structure=_STRUCT3, iterations=pb + 1)
           & ~mask)
    img_lin = convolve.srgb_to_linear(u8.astype(np.float32) / 255.0)
    radial, wedge, _ = fx.radial_and_wedge(H, W)
    rc = fx.r_centers(tensor["radial_edges"])
    plan = front_mod._front_plan(
        front_mask=mask, img_lin=img_lin, back_out=img_lin.copy(),
        a_f=a_f, w_f=w_f, front_block=tensor["front"],
        S_b=S_b, S=S,
        radial_frac_map=radial, r_centers=rc, wedge_idx=wedge,
        pix_scale=ps, H=H, W=W,
        bright_thresh=bright_thresh, bright_pass_region_size=31,
        bright_pass_floor=0.10, bright_pass_norm_pct=99.0,
        bright_stamp_gain=bright_stamp_gain,
        v2c=bool(front_mod._V2C_ENABLED),
    )
    return plan, img_lin


def _metric(a, b, region, tag):
    """e = |d| / max(ref, 1) on the read region (the frozen metric), tiled
    ceilings max e <= 1e-5, p99.9 <= 1e-6 — never loosened."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    e = np.abs(a - b) / np.maximum(b, 1.0)
    ev = e[region]
    if ev.size == 0:
        return          # empty read region: vacuously equal (engine is 0 there)
    mx = float(ev.max())
    p999 = float(np.percentile(ev, 99.9))
    assert mx <= 1e-5, f"{tag}: max e {mx:.3e} > 1e-5"
    assert p999 <= 1e-6, f"{tag}: p99.9 e {p999:.3e} > 1e-6"


def _assert_zero_outside(a, region, tag):
    out = ~region
    vals = a[out] if a.ndim == 2 else a[out]
    assert not vals.any(), f"{tag}: non-zero outside the read region"


_CR_2048 = round(96 / (2048 / 5712.0))   # 268 -> pix_scale 96/268 = 0.3582


_STEP1_SCENES = (
    ("block", lambda: fes.dense_block(dp=0.6, light=15, bright=True)),
    ("block_ps0.36", lambda: fes.dense_block(dp=0.6, light=15, bright=True,
                                             corpus_ref=_CR_2048)),
    ("light9x9_r0.9", lambda: fes.isolated_light(dp=2.0, size=9, rf=0.9,
                                                 bright=True)),
    ("light9x9_r0.9_ps0.36", lambda: fes.isolated_light(
        dp=2.0, size=9, rf=0.9, bright=True, corpus_ref=_CR_2048)),
    ("two_planes", fes.two_planes),
    ("two_planes_ps0.36", lambda: fes.two_planes(corpus_ref=_CR_2048)),
)


@pytest.mark.parametrize("name,mk", _STEP1_SCENES)
@pytest.mark.slow
def test_step1_route_a_equivalence(name, mk):
    """C2 step 1 (FIRST proof): the tiled executor matches the reference
    executor on the same plan and rows — every row, all four call kinds:
    values within the tiled ceilings ON the read region, EXACTLY zero
    outside it, and the closed-form W_j pairs byte-equal."""
    scene = mk()
    plan, _img = _plan_for(scene, bright_thresh=0.5,
                           bright_stamp_gain=2.0)
    assert plan["rows"], "no front row was active"
    v2c = plan["v2c"]
    S = plan["region_cc"]
    for j in plan["rows"]:
        row = front_mod._front_row_buffers(plan, j)
        t = convolve._tiled_front_executor(plan, j, row)
        r = front_mod.reference_executor(plan, j, row)
        tag = f"{name} row {j}"
        # the W_j pair byte-equality (engine-internal, §2.1/§2.3):
        assert t["wsum_c"].tobytes() == t["wsum_v"].tobytes(), tag
        if v2c:
            assert t["wsum_i"].tobytes() == t["wsum_iv"].tobytes(), tag
        # colour / coverage on the read region S:
        _metric(t["col"], r["col"], S, f"{tag} colour")
        _metric(t["col_bright"], r["col_bright"], S, f"{tag} bright")
        _metric(t["cov"], r["cov"], S, f"{tag} coverage")
        _assert_zero_outside(t["col"], S, f"{tag} col")
        _assert_zero_outside(t["col_bright"], S, f"{tag} col_bright")
        _assert_zero_outside(t["cov"], S, f"{tag} cov")
        if v2c:
            reg = row["region_v2c"]
            _metric(t["inp_col"], r["inp_col"], reg, f"{tag} inpaint colour")
            _metric(t["inp_cov"], r["inp_cov"], reg, f"{tag} inpaint cov")
            if reg.any():
                _assert_zero_outside(t["inp_col"], reg, f"{tag} inp_col")
                _assert_zero_outside(t["inp_cov"], reg, f"{tag} inp_cov")


# ---------------------------------------------------------------------------
# front-row coverage (spy on tiled_front_call records j)
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_every_front_row_is_exercised():
    """Across the fixtures every row 0..F with max omega_j >=
    _EMPTY_SKIP_THRESH is exercised by the tiled engine (G-C3 row coverage;
    the sweep scene lights every node at a bin centre)."""
    js = set()

    real = eng_mod.tiled_front_call

    def spy(**kw):
        js.add(int(kw["j"]))
        return real(**kw)

    eng_mod.tiled_front_call = spy
    try:
        _pair("row_sweep")
        _pair("dense_block")
        _pair("corner_lights")
    finally:
        eng_mod.tiled_front_call = real
    F = len(fes.FRONT_DP)
    assert js >= set(range(F + 1)), (
        f"front rows never exercised by any engine render: "
        f"{sorted(set(range(F + 1)) - js)}")


# ---------------------------------------------------------------------------
# G-C7: stdout parity of the non-convolved text
# ---------------------------------------------------------------------------

_CONVOLVED_LABELS = ("Center SSIM",)
_CONVOLVED_MARKS = ("bright_energy_ratio", "acc_alpha mean", "Center SSIM",
                    "coverage_min", "front_energy_ratio")


def _line_identity(line):
    """(label, sorted non-convolved fields) of one progress line. A line
    whose label prints a convolved quantity (Center SSIM) is compared by
    label only (§2.4: reported side by side, never asserted equal)."""
    label = line.split(":", 1)[0].strip()
    if label in _CONVOLVED_LABELS:
        return label, ()
    rest = line.split(":", 1)[1] if ":" in line else ""
    fields = []
    for part in rest.split(","):
        part = part.strip()
        if "=" in part:
            k, v = part.split("=", 1)
            if any(m in part for m in _CONVOLVED_MARKS):
                continue
            fields.append((k.strip(), v.strip()))
        elif part:
            fields.append(("", part))
    return label, tuple(fields)


@pytest.mark.parametrize("name", ["dense_block", "corner_lights",
                                  "behind_slit", "q3_clamped", "row_sweep"])
@pytest.mark.slow
def test_stdout_parity_non_convolved(name):
    """G-C7 (text rule §2.4): identical line set and order, identical labels
    and identical non-convolved fields (active_slabs/holes/integer counts,
    the front-pass line, the front-focus line). Convolved-value fields are
    printed side by side in the failure text only — never asserted equal."""
    p = _pair(name)
    lr = [ln for ln in p["reference"][2]]
    lt = [ln for ln in p["tiled"][2]]
    assert [x.split(":", 1)[0].strip() for x in lr] == \
           [x.split(":", 1)[0].strip() for x in lt], (lr, lt)
    for a, b in zip(lr, lt):
        la, fa = _line_identity(a)
        lb, fb = _line_identity(b)
        assert la == lb
        assert fa == fb, f"{name}: non-convolved text differs:\n{a}\n{b}"
    # the two front lines are present on both engines with the integer
    # counts identical:
    fp_r = [ln for ln in lr if ln.startswith("  front-pass:")]
    fp_t = [ln for ln in lt if ln.startswith("  front-pass:")]
    assert fp_r and fp_t == fp_r, (fp_r, fp_t)


def test_front_gathers_silent_and_stderr_warnings_parity(capsys):
    """G-C7 tail (§2.4): (a) every tiled FRONT gather (rank-1 ``slab_w``)
    runs with ``emit_log=False`` and ``on_progress=None`` AND emits ZERO
    ``on_progress`` lines while it runs — the sink is provably silent for
    the front calls (the back pass's own "Slab k/D" log is legitimate and
    parity-checked in the stdout test); (b) after the ``front-pass:``
    marker the sink receives no per-slab batch line again (V2b and the
    front pass stay silent); (c) stderr and warnings are PARITY across the
    two engines on the same signed inputs (both empty)."""
    lines = []
    seen = []
    grew = []
    real = eng_mod.tiled_layered_gather

    def spy(*a, **kw):
        sw = kw.get("slab_w")
        rank1 = int(np.shape(sw)[0]) == 1       # the one-row front indicator
        before = len(lines)
        out = real(*a, **kw)
        if rank1:
            seen.append((kw.get("emit_log"), kw.get("on_progress")))
            grew.append(len(lines) - before)
        return out

    eng_mod.tiled_layered_gather = spy
    scene = _scene("dense_block")
    try:
        _u8, _lin, lines_t = _render("tiled", scene, lines=lines)
    finally:
        eng_mod.tiled_layered_gather = real
    assert lines is lines_t
    assert len(seen) >= 8, seen                 # >= 2 rows x 4 kinds
    for (el, op) in seen:
        assert el is False and op is None, seen
    assert all(g == 0 for g in grew), (grew, seen)
    joined = "\n".join(lines)
    assert "front-pass:" in joined
    fp = [i for i, ln in enumerate(lines)
          if ln.startswith("  front-pass:")]
    assert fp, lines
    tail = "\n".join(lines[fp[0]:])
    assert "Slab" not in tail, tail             # silent AFTER the front marker

    import warnings as _warnings
    with _warnings.catch_warnings(record=True) as rec_r:
        _warnings.simplefilter("always")
        _render("reference", scene)
    wr = [str(x.message) for x in rec_r]
    er = capsys.readouterr().err
    with _warnings.catch_warnings(record=True) as rec_t:
        _warnings.simplefilter("always")
        _render("tiled", scene)
    wt = [str(x.message) for x in rec_t]
    et = capsys.readouterr().err
    assert er == et == "", (er, et)
    assert wr == wt, (wr, wt)


# ---------------------------------------------------------------------------
# G-C8: outside S the tiled output equals tiled's own back output
# ---------------------------------------------------------------------------

def test_outside_S_equals_own_back_output():
    captured = {}
    real_tail = front_mod._front_tail

    def tail_spy(plan, *a, **kw):
        captured["S"] = np.array(plan["S"], copy=True)
        captured["back_out"] = np.array(plan["back_out"], copy=True)
        return real_tail(plan, *a, **kw)

    front_mod._front_tail = tail_spy
    try:
        _u8, lin, _lines = _render("tiled", _scene("dense_block"))
    finally:
        front_mod._front_tail = real_tail
    S = captured["S"]
    assert S.any() and (~S).any()
    assert lin[:, :, :][~S].tobytes() == captured["back_out"][~S].tobytes(), \
        "outside S the tiled output is not a byte copy of tiled's own back"


# ---------------------------------------------------------------------------
# G-C12 (fast half): threads 1 vs 8 at the fixed tile N/chunk, rtol 1e-6
# ---------------------------------------------------------------------------

def _threads_sweep(plan, j, row):
    """threads 1 vs 8 on one front colour call at the fixed tile N/chunk,
    rtol 1e-6. Task rule: no bit-identity ACROSS thread/chunk settings —
    every comparison (including the closed-form wsum) uses rtol 1e-6; the
    WITHIN-run W_j pair gate (wsum_c == wsum_v of one call set) stays
    byte-equal and is checked in step 1."""
    kw = dict(kf_all=plan["kf_all"], j=j, kind="colour",
              img_diffuse_pad=row["col_diff"],
              img_bright_pad=row["col_bright"],
              img_full_pad=row["col_full"],
              region=plan["region_cc"],
              radial_frac_map=plan["radial_frac_map"],
              r_centers=plan["r_centers"], wedge_idx=plan["wedge_idx"],
              front_scaled=plan["front_scaled"], front_pad=plan["front_pad"],
              pix_scale=plan["pix_scale"], H=plan["H"], W=plan["W"],
              bright_stamp_gain=plan["bright_stamp_gain"])
    d1, b1, w1 = eng_mod.tiled_front_call(**kw, threads=1)
    d8, b8, w8 = eng_mod.tiled_front_call(**kw, threads=8)
    np.testing.assert_allclose(d8, d1, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(b8, b1, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(w8, w1, rtol=1e-6, atol=1e-6)


def _bright_plan(**scene_kw):
    # bright pass ON with a genuinely bright block (u8 220 -> linear ~0.72
    # > thresh): Bt must be a real signal, not an all-zero vacuous check.
    scene = fes.dense_block(dp=1.0, light=15, bright=True, **scene_kw)
    plan, _img = _plan_for(scene, bright_thresh=0.5, bright_stamp_gain=2.0)
    j = plan["rows"][-1]
    return plan, j, front_mod._front_row_buffers(plan, j)


def test_threads_1_vs_8_rtol():
    """The engine exposes the test-only ``threads`` hook (and ``_tile_n``);
    outputs must agree at rtol 1e-6 (the s33 determinism rule: fixed tile N
    and chunk, one thread pool per gather call) — at pix_scale 1.0."""
    plan, j, row = _bright_plan()
    _threads_sweep(plan, j, row)


def test_threads_1_vs_8_at_2048_geometry():
    """The thread sweep AT THE 2048-GEOMETRY scale (C5 method: pix_scale
    0.35854, the shrunk front K of that geometry): threads 1 vs 8, rtol
    1e-6 — G-C12 must not exist only at the pix_scale-1.0 synthetic scale."""
    cr = int(round(96 / (2048.0 / 5712.0)))
    plan, j, row = _bright_plan(corpus_ref=cr)
    ps = 96.0 / cr
    assert ps < 0.95, ps
    assert plan["front_scaled"] == 11, plan["front_scaled"]
    assert ts.tile_n_for_ksize(11) == 324
    _threads_sweep(plan, j, row)


def test_threads_1_vs_8_at_mixed_n_scale():
    """The thread sweep AT THE MIXED-N scale (long edge 2600 -> pix_scale
    0.4552): front K 101 (N 512) with back K 7 (N 324); threads 1 vs 8,
    rtol 1e-6."""
    cr = int(round(96 / (2600.0 / 5712.0)))
    plan, j, row = _bright_plan(box_f=219, corpus_ref=cr)
    ps = 96.0 / cr
    assert abs(ps - 2600.0 / 5712.0) < 1e-3, ps
    k_f = int(plan["front_scaled"])
    assert k_f == 101, k_f                       # front class N 512
    assert ts.tile_n_for_ksize(k_f) == 512
    k_b = max(3, int(round(fes.BOX_B * ps)) | 1)
    assert k_b <= 99 and ts.tile_n_for_ksize(k_b) == 324, k_b
    _threads_sweep(plan, j, row)


# ---------------------------------------------------------------------------
# G-C3 headroom table (OFF/ON, synthetic public-family; printed + gated)
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_headroom_table_off_on():
    """Switch-OFF vs switch-ON tiled-vs-reference p99.9 and max e, side by
    side, full frame and annulus (item 7). Any miss is a STOP with numbers;
    the ceilings stay TIERS["B"]. The kitchen / IMG_6651 legs of this table
    are the background workflow gate (spec §3: long checks run outside the
    coder checklist), not a unit test."""
    rows = []
    for name in ("dense_block", "corner_lights", "flat_fg_p03"):
        scene = _scene(name)
        u8r_off, linr_off, _ = _render("reference", scene,
                                       front_focus=False)
        u8t_off, lint_off, _ = _render("tiled", scene, front_focus=False)
        off = tolerance.evaluate(linr_off, lint_off, tier="B")
        p = _pair(name)
        on = tolerance.evaluate(p["reference"][1], p["tiled"][1], tier="B")
        rows.append((name, off, on))
        print(f"headroom {name}: OFF full p99.9={off['full']['p999_e'][0]:.3e}"
              f" max_e={off['full']['max_e'][0]:.3e} |"
              f" edge p99.9={off['edge']['p999_e'][0]:.3e};"
              f" ON full p99.9={on['full']['p999_e'][0]:.3e}"
              f" max_e={on['full']['max_e'][0]:.3e} |"
              f" edge p99.9={on['edge']['p999_e'][0]:.3e}")
        assert off["ok"], f"{name} OFF: {tolerance.summary(off)}"
        assert on["ok"], f"{name} ON: {tolerance.summary(on)}"


# ---------------------------------------------------------------------------
# SLOW legs: 2048-geometry and mixed-N on the real tensors, thread-stability
# ---------------------------------------------------------------------------

def _v2(lens):
    """The real v2 tensors through the committed manifest (the B3 file's
    pattern); skip with a printed reason where absent (Tier C reads them
    only through tensor_path-style loading, never rebuilt)."""
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    v2_dir = root / "runs" / "s35_front" / "tensors" / "v2"
    man = (root / "doc/plan/phase2/section35_front-focus-053"
           / "tensors-v2-manifest.json")
    if not (v2_dir.exists() and man.exists()):
        pytest.skip(f"real v2 tensors for lens {lens} not present "
                    "(workflow-provided, gitignored)")
    entry = json.loads(man.read_text())["lenses"][lens]
    p = v2_dir / entry["file"]
    if not p.exists():
        pytest.skip(f"real v2 tensor {p.name} not present")
    return convolve.load_tensor(p)


def _real_scene(lens, *, long_edge, kind):
    """Small-frame scene on the REAL tensor at the 2048-geometry
    (long_edge 2048 -> pix_scale 0.35854) or the mixed-N scale, using the
    C5 method (``corpus_ref_long_edge`` set so pix_scale matches). The two
    ruled scene types are built by tests/fixtures/front_engine_scenes.py:
    ``kind="fg_p10"`` (flat foreground field at +1.0 D) and
    ``kind="chart"`` (front test chart: every bin x wedge cell)."""
    t = _v2(lens)
    ps_target = long_edge / 5712.0
    n = 256
    t = dict(t)
    t["corpus_ref_long_edge"] = np.int64(int(round(n / ps_target)))
    focus = float(t["focus_distance_m"])
    dps = np.asarray(t["front"]["signed_diopters"], dtype=np.float64)
    if kind == "fg_p10":
        u8, depth = fes.fg_p10_layer(n, focus=focus)
    elif kind == "chart":
        u8, depth = fes.front_chart_layer(n, focus=focus, dps=dps)
    else:                                   # the old inline plane+wire
        u8 = fes.scene_image(n, seed=7)
        depth = np.full((n, n), focus, dtype=np.float32)
        z = np.float32(1.0 / (1.0 / focus + 1.0))
        depth[100:130, 60:190] = z
        depth[:, 210:211] = np.float32(1.0 / (1.0 / focus + dps[-1]))
        u8[100:130, 60:190] = 160
    mask = depth < np.float32(focus - 1e-9)
    return t, u8, depth, mask


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["fg_p10", "chart"])
@pytest.mark.parametrize("lens", ["35", "50"])
def test_2048_geometry_real_tensor_within_ceilings(lens, kind):
    """The two ruled scene types (fg_p10, front chart) at the 2048-geometry
    scale (pix_scale 0.35854: front K 91/87, N 324) on the real tensors,
    small frame (C5 method)."""
    t, u8, depth, mask = _real_scene(lens, long_edge=2048, kind=kind)
    k_f = _scaled_k(int(t["front"]["box"]), 2048 / 5712.0)
    assert k_f in (91, 87), k_f
    _r8, lin_r, _ = _render("reference", (t, u8, depth, mask))
    _t8, lin_t, lines = _render("tiled", (t, u8, depth, mask))
    assert any(ln.startswith("  front-pass:") for ln in lines)
    res = tolerance.evaluate(lin_r, lin_t, tier="B")
    assert res["ok"], f"lens {lens} 2048-geometry: {tolerance.summary(res)}"


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["fg_p10", "chart"])
@pytest.mark.parametrize("lens", ["35", "50"])
def test_mixed_n_real_tensor(lens, kind):
    """The mixed-N render (long edge 2600 -> pix_scale 0.4552) on BOTH
    ruled scene types (fg_p10, front chart): front K > 99 (N 512) with back
    K <= 99 (N 324) IN ONE render; a spy on the engine's
    ``_kernel_spectra`` must see BOTH N values; tiled vs reference within
    the ceilings."""
    ps = 2600.0 / 5712.0
    t, u8, depth, mask = _real_scene(lens, long_edge=2600, kind=kind)
    k_f = _scaled_k(int(t["front"]["box"]), ps)
    k_b = _scaled_k(int(t["kernels"].shape[2]), ps)
    assert k_f > 99 and ts.tile_n_for_ksize(k_f) == 512, k_f
    assert k_b <= 99 and ts.tile_n_for_ksize(k_b) == 324, k_b
    ns = []
    real = eng_mod._kernel_spectra

    def spy(arrays, n, labels=None, workers=1):
        ns.append(int(n))
        return real(arrays, n, labels, workers)

    eng_mod._kernel_spectra = spy
    try:
        _r8, lin_r, _ = _render("reference", (t, u8, depth, mask))
        _t8, lin_t, lines = _render("tiled", (t, u8, depth, mask))
    finally:
        eng_mod._kernel_spectra = real
    assert {324, 512} <= set(ns), sorted(set(ns))
    assert any(ln.startswith("  front-pass:") for ln in lines)
    res = tolerance.evaluate(lin_r, lin_t, tier="B")
    assert res["ok"], f"lens {lens} mixed-N: {tolerance.summary(res)}"


@pytest.mark.slow
def test_threads_1_vs_8_full_render():
    """G-C12 at the render level: threads 1 vs 8 forced through the engine's
    hooks for the back gather AND every front call, same fixed tile N and
    chunk, rtol 1e-6."""
    def render_with_threads(threads):
        calls = []
        real_tfc = eng_mod.tiled_front_call
        real_g = eng_mod.tiled_layered_gather

        def tfc(**kw):
            kw["threads"] = threads
            return real_tfc(**kw)

        def g(**kw):
            kw["threads"] = threads
            return real_g(**kw)

        eng_mod.tiled_front_call = tfc
        eng_mod.tiled_layered_gather = g
        try:
            _u8, lin, lines = _render("tiled", _scene("dense_block"))
        finally:
            eng_mod.tiled_front_call = real_tfc
            eng_mod.tiled_layered_gather = real_g
        assert any(ln.startswith("  front-pass:") for ln in lines)
        calls.append(lin)
        return lin

    lin1 = render_with_threads(1)
    lin8 = render_with_threads(8)
    np.testing.assert_allclose(lin8, lin1, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# C3 gpu half (locked-spec-s35-engines.md §3 C3): step 1 (gpu ceilings),
# front-row coverage, G-C3 sweeps, G-C7 parity, G-C8 copy and G-C12
# determinism for the gpu engine. Marked gpu; skipped with a printed reason
# where mlx is absent. Ceilings are the gpu (tier C) ones — never loosened;
# no bit-identity across engines, batch or chunk settings is asserted
# anywhere (task rule; rtol 1e-6 for the two-renders comparison).
# ---------------------------------------------------------------------------

_GPU_MAX_E, _GPU_P999 = 1e-4, 1e-5      # ruling 5 == tests/fixtures TIERS C


def _need_gpu():
    from summicron.render import _engine_gpu
    reason = _engine_gpu.availability()
    if reason is not None:
        pytest.skip(f"gpu engine unavailable on this machine: {reason}")


def _gpu_metric(a, b, region, tag):
    """e = |d| / max(ref, 1) on the read region (the frozen metric), gpu
    ceilings max e <= 1e-4, p99.9 <= 1e-5 — never loosened (ruling 5)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    e = np.abs(a - b) / np.maximum(b, 1.0)
    ev = e[region]
    if ev.size == 0:
        return          # empty read region: vacuously equal (engine is 0 there)
    mx = float(ev.max())
    p999 = float(np.percentile(ev, 99.9))
    assert mx <= _GPU_MAX_E, f"{tag}: max e {mx:.3e} > {_GPU_MAX_E:.0e}"
    assert p999 <= _GPU_P999, \
        f"{tag}: p99.9 e {p999:.3e} > {_GPU_P999:.0e}"


@pytest.mark.gpu
@pytest.mark.parametrize("name,mk", _STEP1_SCENES)
def test_step1_route_a_equivalence_gpu(name, mk):
    """C3 step 1 (FIRST proof; the gpu mirror of C2 step 1): the gpu
    executor matches the reference executor on the SAME shared plan and
    rows — every row, all four call kinds: ``D_j``/``Bt_j`` within the gpu
    ceilings ON the read region, EXACTLY zero outside it, and the ``W_j``
    pair byte-equal (``wsum_c == wsum_v``, ``wsum_i == wsum_iv``; engine-
    internal, §2.1/§2.3). Fail -> STOP with numbers (§3 C3)."""
    _need_gpu()
    scene = mk()
    plan, _img = _plan_for(scene, bright_thresh=0.5,
                           bright_stamp_gain=2.0)
    assert plan["rows"], "no front row was active"
    v2c = plan["v2c"]
    S = plan["region_cc"]
    for j in plan["rows"]:
        row = front_mod._front_row_buffers(plan, j)
        t = convolve._gpu_front_executor(plan, j, row)
        r = front_mod.reference_executor(plan, j, row)
        tag = f"{name} row {j}"
        assert t["wsum_c"].tobytes() == t["wsum_v"].tobytes(), tag
        if v2c:
            assert t["wsum_i"].tobytes() == t["wsum_iv"].tobytes(), tag
        _gpu_metric(t["col"], r["col"], S, f"{tag} colour")
        _gpu_metric(t["col_bright"], r["col_bright"], S, f"{tag} bright")
        _gpu_metric(t["cov"], r["cov"], S, f"{tag} coverage")
        _assert_zero_outside(t["col"], S, f"{tag} col")
        _assert_zero_outside(t["col_bright"], S, f"{tag} col_bright")
        _assert_zero_outside(t["cov"], S, f"{tag} cov")
        if v2c:
            reg = row["region_v2c"]
            _gpu_metric(t["inp_col"], r["inp_col"], reg,
                        f"{tag} inpaint colour")
            _gpu_metric(t["inp_cov"], r["inp_cov"], reg, f"{tag} inpaint cov")
            if reg.any():
                _assert_zero_outside(t["inp_col"], reg, f"{tag} inp_col")
                _assert_zero_outside(t["inp_cov"], reg, f"{tag} inp_cov")


_GPU_PAIRS: dict = {}


def _gpu_pair(name):
    """Cached (reference, gpu) renders of a scene (the reference side is
    the SAME deterministic render the tiled pair caches)."""
    if name not in _GPU_PAIRS:
        p = _pair(name)
        _GPU_PAIRS[name] = {"reference": p["reference"],
                            "gpu": _render("gpu", p["scene"]),
                            "scene": p["scene"]}
    return _GPU_PAIRS[name]


@pytest.mark.gpu
@pytest.mark.parametrize("name", FAST_SCENES)
def test_scene_within_gpu_ceilings(name):
    """G-C3-style gpu-vs-reference over the fixtures: full frame and the
    field-edge annulus, TIERS["C"] ceilings (max e <= 1e-4, p99.9 <= 1e-5,
    u8 <= 1, PSNR >= 70) — never loosened."""
    _need_gpu()
    p = _gpu_pair(name)
    res = tolerance.evaluate(p["reference"][1], p["gpu"][1], tier="C",
                             ref8=p["reference"][0], test8=p["gpu"][0])
    assert res["ok"], f"{name}: {tolerance.summary(res)}"
    assert any(ln.startswith("  front-pass:") for ln in p["gpu"][2]), name
    assert "not implemented" not in "\n".join(p["gpu"][2])


@pytest.mark.gpu
def test_every_front_row_is_exercised_gpu():
    """Across the fixtures every row 0..F with max omega_j >=
    _EMPTY_SKIP_THRESH is exercised by the GPU engine (G-C3 row coverage;
    a ``gpu_front_call`` spy records j)."""
    _need_gpu()
    js = set()

    real = gpu_mod.gpu_front_call

    def spy(**kw):
        js.add(int(kw["j"]))
        return real(**kw)

    gpu_mod.gpu_front_call = spy
    try:
        _gpu_pair("row_sweep")
        _gpu_pair("dense_block")
        _gpu_pair("corner_lights")
    finally:
        gpu_mod.gpu_front_call = real
    F = len(fes.FRONT_DP)
    assert js >= set(range(F + 1)), (
        f"front rows never exercised by any gpu render: "
        f"{sorted(set(range(F + 1)) - js)}")


@pytest.mark.gpu
@pytest.mark.parametrize("name", ["dense_block", "corner_lights",
                                  "behind_slit", "q3_clamped", "row_sweep"])
def test_stdout_parity_non_convolved_gpu(name):
    """G-C7 for gpu (text rule §2.4): identical line set and order,
    identical labels and identical non-convolved fields against the
    reference. Convolved-value fields printed side by side in the failure
    text only — never asserted equal (DC-10)."""
    _need_gpu()
    p = _gpu_pair(name)
    lr = [ln for ln in p["reference"][2]]
    lg = [ln for ln in p["gpu"][2]]
    assert [x.split(":", 1)[0].strip() for x in lr] == \
           [x.split(":", 1)[0].strip() for x in lg], (lr, lg)
    for a, b in zip(lr, lg):
        la, fa = _line_identity(a)
        lb, fb = _line_identity(b)
        assert la == lb
        assert fa == fb, f"{name}: non-convolved text differs:\n{a}\n{b}"
    fp_r = [ln for ln in lr if ln.startswith("  front-pass:")]
    fp_g = [ln for ln in lg if ln.startswith("  front-pass:")]
    assert fp_r and fp_g == fp_r, (fp_r, fp_g)


@pytest.mark.gpu
def test_gpu_front_gathers_silent_and_stderr_warnings_parity(capsys):
    """G-C7 tail for gpu (§2.4): (a) every gpu FRONT gather (rank-1
    ``slab_w``) runs with ``emit_log=False`` and ``on_progress=None`` and
    emits ZERO ``on_progress`` lines while it runs; (b) after the
    ``front-pass:`` marker the sink receives no per-slab batch line again
    (V2b and the front pass stay silent); (c) stderr and warnings are
    PARITY across gpu and the reference on the same signed inputs."""
    _need_gpu()
    lines = []
    seen = []
    grew = []
    real = gpu_mod.gpu_layered_gather

    def spy(*a, **kw):
        sw = kw.get("slab_w")
        rank1 = int(np.shape(sw)[0]) == 1       # the one-row front indicator
        before = len(lines)
        out = real(*a, **kw)
        if rank1:
            seen.append((kw.get("emit_log"), kw.get("on_progress")))
            grew.append(len(lines) - before)
        return out

    gpu_mod.gpu_layered_gather = spy
    scene = _scene("dense_block")
    try:
        _u8, _lin, lines_g = _render("gpu", scene, lines=lines)
    finally:
        gpu_mod.gpu_layered_gather = real
    assert lines is lines_g
    assert len(seen) >= 8, seen                 # >= 2 rows x 4 kinds
    for (el, op) in seen:
        assert el is False and op is None, seen
    assert all(g == 0 for g in grew), (grew, seen)
    joined = "\n".join(lines)
    assert "front-pass:" in joined
    fp = [i for i, ln in enumerate(lines)
          if ln.startswith("  front-pass:")]
    assert fp, lines
    tail = "\n".join(lines[fp[0]:])
    assert "Slab" not in tail, tail             # silent AFTER the front marker

    import warnings as _warnings
    with _warnings.catch_warnings(record=True) as rec_r:
        _warnings.simplefilter("always")
        _render("reference", scene)
    wr = [str(x.message) for x in rec_r]
    er = capsys.readouterr().err
    with _warnings.catch_warnings(record=True) as rec_g:
        _warnings.simplefilter("always")
        _render("gpu", scene)
    wg = [str(x.message) for x in rec_g]
    eg = capsys.readouterr().err
    assert er == eg == "", (er, eg)
    assert wr == wg, (wr, wg)


@pytest.mark.gpu
def test_gpu_outside_S_equals_own_back_output():
    """G-C8 for gpu (same engine, same run): outside S the gpu output is
    byte-equal to the GPU's own back output in that render (spy on the
    tail's ``back_out``). Branch-copy property, not cross-engine identity."""
    _need_gpu()
    captured = {}
    real_tail = front_mod._front_tail

    def tail_spy(plan, *a, **kw):
        captured["S"] = np.array(plan["S"], copy=True)
        captured["back_out"] = np.array(plan["back_out"], copy=True)
        return real_tail(plan, *a, **kw)

    front_mod._front_tail = tail_spy
    try:
        _u8, lin, _lines = _render("gpu", _scene("dense_block"))
    finally:
        front_mod._front_tail = real_tail
    S = captured["S"]
    assert S.any() and (~S).any()
    assert lin[:, :, :][~S].tobytes() == captured["back_out"][~S].tobytes(), \
        "outside S the gpu output is not a byte copy of gpu's own back"


def _gpu_front_call_pair(plan, j, row):
    """Two identical gpu_front_call invocations (the FIXED batch
    configuration: the same N -> the same _config_for constants), returns
    both (D, Bt, W) triples."""
    kw = dict(kf_all=plan["kf_all"], j=j, kind="colour",
              img_diffuse_pad=row["col_diff"],
              img_bright_pad=row["col_bright"],
              img_full_pad=row["col_full"],
              region=plan["region_cc"],
              radial_frac_map=plan["radial_frac_map"],
              r_centers=plan["r_centers"], wedge_idx=plan["wedge_idx"],
              front_scaled=plan["front_scaled"], front_pad=plan["front_pad"],
              pix_scale=plan["pix_scale"], H=plan["H"], W=plan["W"],
              bright_stamp_gain=plan["bright_stamp_gain"])
    one = gpu_mod.gpu_front_call(**kw)
    two = gpu_mod.gpu_front_call(**kw)
    return one, two


def _gpu_two_call_rtol(plan, j, row):
    (d1, b1, w1), (d2, b2, w2) = _gpu_front_call_pair(plan, j, row)
    np.testing.assert_allclose(d2, d1, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(b2, b1, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(w2, w1, rtol=1e-6, atol=1e-6)


@pytest.mark.gpu
def test_gpu_determinism_fixed_batch_config():
    """G-C12 gpu at pix_scale 1.0: two front calls at the fixed batch
    configuration, rtol 1e-6 (the s33 determinism rule: deterministic per
    configuration; no bit-identity across batch/chunk settings asserted)."""
    _need_gpu()
    plan, j, row = _bright_plan()
    _gpu_two_call_rtol(plan, j, row)


@pytest.mark.gpu
def test_gpu_determinism_at_2048_geometry():
    """G-C12 gpu AT THE 2048-GEOMETRY scale (C5 method, pix_scale
    0.35854): two front calls at the fixed batch configuration, rtol
    1e-6."""
    _need_gpu()
    cr = int(round(96 / (2048.0 / 5712.0)))
    plan, j, row = _bright_plan(corpus_ref=cr)
    assert 96.0 / cr < 0.95
    _gpu_two_call_rtol(plan, j, row)


@pytest.mark.gpu
def test_gpu_determinism_at_mixed_n_scale():
    """G-C12 gpu AT THE MIXED-N scale (long edge 2600 -> pix_scale
    0.4552): front K 101 (N 512) with back K 7 (N 324); two front calls at
    the fixed batch configuration, rtol 1e-6 (the per-gather
    configuration switch of fact 6 must stay deterministic)."""
    _need_gpu()
    cr = int(round(96 / (2600.0 / 5712.0)))
    plan, j, row = _bright_plan(box_f=219, corpus_ref=cr)
    ps = 96.0 / cr
    assert abs(ps - 2600.0 / 5712.0) < 1e-3, ps
    k_f = int(plan["front_scaled"])
    assert k_f == 101, k_f                       # front class N 512
    assert ts.tile_n_for_ksize(k_f) == 512
    k_b = max(3, int(round(fes.BOX_B * ps)) | 1)
    assert k_b <= 99 and ts.tile_n_for_ksize(k_b) == 324, k_b
    _gpu_two_call_rtol(plan, j, row)


@pytest.mark.slow
@pytest.mark.gpu
def test_gpu_determinism_full_render_twice():
    """G-C12 gpu at the RENDER level: the same front scene rendered twice
    on gpu in one process, rtol 1e-6 (deterministic per fixed batch
    configuration; the s33 bit-level thread test stays untouched)."""
    _need_gpu()
    _u8a, lin_a, lines_a = _render("gpu", _scene("dense_block"))
    _u8b, lin_b, _lines_b = _render("gpu", _scene("dense_block"))
    assert any(ln.startswith("  front-pass:") for ln in lines_a)
    np.testing.assert_allclose(lin_b, lin_a, rtol=1e-6, atol=1e-6)


@pytest.mark.slow
@pytest.mark.gpu
def test_gpu_determinism_full_render_twice_at_2048_geometry():
    """G-C12 gpu at the RENDER level AT THE 2048-GEOMETRY SCALE (C5 method:
    corpus_ref_long_edge on the 96 px frame, pix_scale 2048/5712, scaled
    front K 11 asserted): the same front scene rendered TWICE on gpu in one
    process, rtol 1e-6 — the two-CALL comparison of
    ``_gpu_two_call_rtol`` at this scale does not substitute for two full
    renders (per-render gather ordering, spectra caches, batch config)."""
    _need_gpu()
    scene = _at_2048(fes.dense_block(dp=0.6, light=15))
    ps = 96.0 / _CR_2048
    assert abs(ps - 2048.0 / 5712.0) < 1e-3, ps
    assert _scaled_k(fes.BOX_F, ps) == 11
    _u8a, lin_a, lines_a = _render("gpu", scene)
    _u8b, lin_b, _lines_b = _render("gpu", scene)
    assert any(ln.startswith("  front-pass:") for ln in lines_a)
    np.testing.assert_allclose(lin_b, lin_a, rtol=1e-6, atol=1e-6)


@pytest.mark.slow
@pytest.mark.gpu
def test_gpu_determinism_full_render_twice_at_mixed_n():
    """G-C12 gpu at the RENDER level AT THE MIXED-N SCALE (long edge 2600
    -> pix_scale 0.4552): front K 101 (N 512) with back K 7 (N 324) in one
    render — the condition is ASSERTED from the fixture parameters, never
    assumed — rendered TWICE on gpu in one process, rtol 1e-6 (the per-
    gather configuration switch of fact 6 must be render-deterministic)."""
    _need_gpu()
    cr = int(round(96 / (2600.0 / 5712.0)))
    scene = fes.dense_block(dp=0.6, light=15, bright=True, box_f=219,
                            corpus_ref=cr)
    ps = 96.0 / cr
    assert abs(ps - 2600.0 / 5712.0) < 1e-3, ps
    k_f = max(3, int(round(219 * ps)) | 1)
    k_b = max(3, int(round(fes.BOX_B * ps)) | 1)
    assert k_f == 101 and ts.tile_n_for_ksize(k_f) == 512, k_f
    assert k_b <= 99 and ts.tile_n_for_ksize(k_b) == 324, k_b
    _u8a, lin_a, lines_a = _render("gpu", scene)
    _u8b, lin_b, _lines_b = _render("gpu", scene)
    assert any(ln.startswith("  front-pass:") for ln in lines_a)
    np.testing.assert_allclose(lin_b, lin_a, rtol=1e-6, atol=1e-6)


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["fg_p10", "chart"])
@pytest.mark.parametrize("lens", ["35", "50"])
def test_gpu_2048_geometry_real_tensor_within_ceilings(lens, kind):
    """The two ruled scene types at the 2048-geometry scale (pix_scale
    0.35854: front K 91/87, N 324) on the real tensors, gpu vs reference
    within the tier-C ceilings (the C5 method; skips with a printed reason
    where the gitignored tensors are absent). The chart leg also RECORDS
    the front row index per lens through a ``gpu_front_call`` spy (G-C3
    row coverage tied to BOTH real lenses: the chart cycles every front
    node and the half-weight focus row 0)."""
    _need_gpu()
    t, u8, depth, mask = _real_scene(lens, long_edge=2048, kind=kind)
    k_f = _scaled_k(int(t["front"]["box"]), 2048 / 5712.0)
    assert k_f in (91, 87), k_f
    js = set()
    plan_rows = {}
    real_call = gpu_mod.gpu_front_call
    real_tail_f = front_mod._front_tail

    def spy(**kw):
        js.add(int(kw["j"]))
        return real_call(**kw)

    def tail_spy(plan, *a, **kw):
        plan_rows["rows"] = list(plan["rows"])
        plan_rows["omega"] = np.asarray(plan["omega"])
        return real_tail_f(plan, *a, **kw)

    _r8, lin_r, _ = _render("reference", (t, u8, depth, mask))
    gpu_mod.gpu_front_call = spy
    front_mod._front_tail = tail_spy
    try:
        _g8, lin_g, lines = _render("gpu", (t, u8, depth, mask))
    finally:
        gpu_mod.gpu_front_call = real_call
        front_mod._front_tail = real_tail_f
    assert any(ln.startswith("  front-pass:") for ln in lines)
    if kind == "chart":
        _assert_chart_rows(js, int(t["front"]["kernels"].shape[1]) + 1,
                           plan_rows, f"lens {lens} gpu 2048-geometry chart")
    res = tolerance.evaluate(lin_r, lin_g, tier="C")
    assert res["ok"], f"lens {lens} gpu 2048-geometry: {tolerance.summary(res)}"


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["fg_p10", "chart"])
@pytest.mark.parametrize("lens", ["35", "50"])
def test_gpu_mixed_n_real_tensor(lens, kind):
    """The mixed-N render (long edge 2600 -> pix_scale 0.4552) on BOTH
    ruled scene types on the gpu engine: front K > 99 (N 512) with back
    K <= 99 (N 324) IN ONE render; a spy on ``_gpu_kernel_spectra`` must
    see BOTH N values (fact 6: the engine switches batch configuration and
    cache limit between gathers); gpu vs reference within the tier-C
    ceilings. The chart leg also RECORDS the front row index per lens
    through a ``gpu_front_call`` spy (G-C3 row coverage tied to BOTH real
    lenses)."""
    _need_gpu()
    ps = 2600.0 / 5712.0
    t, u8, depth, mask = _real_scene(lens, long_edge=2600, kind=kind)
    k_f = _scaled_k(int(t["front"]["box"]), ps)
    k_b = _scaled_k(int(t["kernels"].shape[2]), ps)
    assert k_f > 99 and ts.tile_n_for_ksize(k_f) == 512, k_f
    assert k_b <= 99 and ts.tile_n_for_ksize(k_b) == 324, k_b
    ns = []
    js = set()
    plan_rows = {}
    real = gpu_mod._gpu_kernel_spectra
    real_call = gpu_mod.gpu_front_call
    real_tail_f = front_mod._front_tail

    def spy(arrays, n, labels=None):
        ns.append(int(n))
        return real(arrays, n, labels)

    def call_spy(**kw):
        js.add(int(kw["j"]))
        return real_call(**kw)

    def tail_spy(plan, *a, **kw):
        plan_rows["rows"] = list(plan["rows"])
        plan_rows["omega"] = np.asarray(plan["omega"])
        return real_tail_f(plan, *a, **kw)

    gpu_mod._gpu_kernel_spectra = spy
    gpu_mod.gpu_front_call = call_spy
    front_mod._front_tail = tail_spy
    try:
        _r8, lin_r, _ = _render("reference", (t, u8, depth, mask))
        _g8, lin_g, lines = _render("gpu", (t, u8, depth, mask))
    finally:
        gpu_mod._gpu_kernel_spectra = real
        gpu_mod.gpu_front_call = real_call
        front_mod._front_tail = real_tail_f
    assert {324, 512} <= set(ns), sorted(set(ns))
    assert any(ln.startswith("  front-pass:") for ln in lines)
    if kind == "chart":
        _assert_chart_rows(js, int(t["front"]["kernels"].shape[1]) + 1,
                           plan_rows, f"lens {lens} gpu mixed-N chart")
    res = tolerance.evaluate(lin_r, lin_g, tier="C")
    assert res["ok"], f"lens {lens} gpu mixed-N: {tolerance.summary(res)}"


# ---------------------------------------------------------------------------
# C3 gpu half — G-C3 slow mirrors (two_planes, the depth ramp) and the
# OFF/ON headroom table at the gpu (tier C) ceilings
# ---------------------------------------------------------------------------

def _assert_all_front_rows(js, rows, tag):
    """G-C3 row coverage: every front row 0..rows-1 (row 0 is the focus
    delta, rows 1.. the node bank, _front.py:239-241) must have been
    exercised by gpu front calls. A missing row is reported by name —
    never skipped (ceilings rule)."""
    expected = set(range(rows))
    missing = sorted(expected - set(js))
    assert not missing, f"{tag}: gpu front rows never exercised: {missing}"


def _assert_chart_rows(js, rows_exp, plan_rows, tag):
    """G-C3 row coverage for a real-tensor chart render, in two stages so a
    miss is DIAGNOSABLE: first the SHARED PLAN (same plan both engines get;
    _front.py:253-254, omega at :265) must have activated every row — with
    max omega printed per row on a miss (a fixture/tensor fact to report);
    then the gpu engine must have EXERCISED every plan row (an engine bug if
    the plan had it but no gpu_front_call carried that j)."""
    if "rows" in plan_rows:
        missing_plan = sorted(set(range(rows_exp)) - set(plan_rows["rows"]))
        assert not missing_plan, (
            f"{tag}: the shared plan skipped rows {missing_plan}; "
            "max omega per row: "
            + str({j: float(plan_rows["omega"][j].max())
                   for j in range(rows_exp)}))
    _assert_all_front_rows(js, rows_exp, tag)


@pytest.mark.slow
@pytest.mark.gpu
def test_gpu_two_planes_and_ramp_within_ceilings():
    """The gpu mirror of the tiled slow ceilings leg (the FAST sweep
    excludes these names): two overlapping front planes (A_F > 1, OB-11
    clamp), the row sweep (every front node crossed) and the depth ramp
    through focus, gpu vs reference at TIERS["C"] — never loosened."""
    _need_gpu()
    p = _gpu_pair("two_planes")
    res = tolerance.evaluate(p["reference"][1], p["gpu"][1], tier="C",
                             ref8=p["reference"][0], test8=p["gpu"][0])
    assert res["ok"], f"two_planes: {tolerance.summary(res)}"
    pr = {e: _render(e, _scene("row_sweep")) for e in ("reference", "gpu")}
    res = tolerance.evaluate(pr["reference"][1], pr["gpu"][1], tier="C")
    assert res["ok"], "row_sweep: " + tolerance.summary(res)
    ramp_g = _render("gpu", fes.depth_ramp())
    ramp_r = _render("reference", fes.depth_ramp())
    res = tolerance.evaluate(ramp_r[1], ramp_g[1], tier="C")
    assert res["ok"], "depth_ramp: " + tolerance.summary(res)


@pytest.mark.gpu
def test_gpu_headroom_table_off_on():
    """Switch-OFF vs switch-ON gpu-vs-reference p99.9 and max e, side by
    side, full frame and annulus (the gpu mirror of the tiled G-C3 headroom
    table). Printed, and gated at TIERS["C"] — any miss is a STOP with
    numbers; the ceilings stay as ruled. The ruled SYNTHETIC-family rows
    stand in for the internal photos here exactly as the tiled half does;
    the FRONT CHART row runs on the REAL v2 tensors in
    ``test_gpu_headroom_front_chart_off_on`` (spec §4 line 354: "v2
    tensors, both lenses"), and the kitchen / IMG_6651 legs of this table
    are the background workflow gate (D9), not a unit test."""
    _need_gpu()
    for name in ("dense_block", "corner_lights", "flat_fg_p03"):
        scene = _scene(name)
        u8r_off, linr_off, _ = _render("reference", scene, front_focus=False)
        u8g_off, ling_off, _ = _render("gpu", scene, front_focus=False)
        off = tolerance.evaluate(linr_off, ling_off, tier="C",
                                 ref8=u8r_off, test8=u8g_off)
        p = _gpu_pair(name)
        on = tolerance.evaluate(p["reference"][1], p["gpu"][1], tier="C",
                                ref8=p["reference"][0], test8=p["gpu"][0])
        print(f"gpu headroom {name}: OFF full p99.9={off['full']['p999_e'][0]:.3e}"
              f" max_e={off['full']['max_e'][0]:.3e} |"
              f" edge p99.9={off['edge']['p999_e'][0]:.3e};"
              f" ON full p99.9={on['full']['p999_e'][0]:.3e}"
              f" max_e={on['full']['max_e'][0]:.3e} |"
              f" edge p99.9={on['edge']['p999_e'][0]:.3e}")
        assert off["ok"], f"{name} OFF: {tolerance.summary(off)}"
        assert on["ok"], f"{name} ON: {tolerance.summary(on)}"


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.parametrize("lens", ["35", "50"])
def test_gpu_headroom_front_chart_off_on(lens):
    """The FRONT CHART row of the G-C3 headroom table on the REAL v2 tensor
    of each lens (spec §4 line 354 "v2 tensors, both lenses"; the chart is
    the 12 x 8 node chart the ruled K classes demand), at the 2048-geometry
    scale by the C5 method (``_real_scene``): switch-OFF vs switch-ON
    gpu-vs-reference p99.9 and max e, side by side, full frame and annulus,
    printed and gated at TIERS["C"]. No synthetic-tensor stand-in for this
    row (the hand-made ``make_engine_tensor`` bank is not a v2 tensor);
    skips with a printed reason where the gitignored tensors are absent."""
    _need_gpu()
    scene = _real_scene(lens, long_edge=2048, kind="chart")
    u8r_off, linr_off, _ = _render("reference", scene, front_focus=False)
    u8g_off, ling_off, _ = _render("gpu", scene, front_focus=False)
    off = tolerance.evaluate(linr_off, ling_off, tier="C",
                             ref8=u8r_off, test8=u8g_off)
    u8r_on, linr_on, _l = _render("reference", scene)
    u8g_on, ling_on, lines_on = _render("gpu", scene)
    assert any(ln.startswith("  front-pass:") for ln in lines_on), lens
    on = tolerance.evaluate(linr_on, ling_on, tier="C",
                            ref8=u8r_on, test8=u8g_on)
    print(f"gpu headroom front_chart lens {lens}: "
          f"OFF full p99.9={off['full']['p999_e'][0]:.3e}"
          f" max_e={off['full']['max_e'][0]:.3e} |"
          f" edge p99.9={off['edge']['p999_e'][0]:.3e};"
          f" ON full p99.9={on['full']['p999_e'][0]:.3e}"
          f" max_e={on['full']['max_e'][0]:.3e} |"
          f" edge p99.9={on['edge']['p999_e'][0]:.3e}")
    assert off["ok"], f"front_chart lens {lens} OFF: {tolerance.summary(off)}"
    assert on["ok"], f"front_chart lens {lens} ON: {tolerance.summary(on)}"


# ---------------------------------------------------------------------------
# C3 gpu half — G-C5 geometry: the front pass has its OWN tile plan (§2.3,
# fact 6). An engine that reused the back pad / back tile plan fails on the
# spill bands. The tiled half lives in tests/unit/test_s35_engines_geometry.py
# (NOT on C3's file list — DEVIATION entry: the gpu legs live here).
# ---------------------------------------------------------------------------

def _gpu_halo_pair(box_f):
    """Cached (reference, gpu) renders of the G-C5 combined geometry scene
    (frame 320; tile edge T = N - box_f + 1 = 294 for BOTH N classes)."""
    key = ("halo", box_f)
    if key not in _GPU_PAIRS:
        scene = fes.tile_halo_scene(box_f=box_f)
        _GPU_PAIRS[key] = {"reference": _render("reference", scene),
                           "gpu": _render("gpu", scene),
                           "scene": scene}
    return _GPU_PAIRS[key]


def _gpu_assert_band(pair, band):
    """Per-pixel + aggregate agreement beyond the tile edge, gpu vs
    reference (the G-C5 criteria; the frozen ceilings themselves are the
    tier-C full-frame gate below, never loosened)."""
    ref = np.abs(pair["reference"][1][band])
    test = np.abs(pair["gpu"][1][band])
    nz = ref != 0.0
    assert nz.any(), f"reference band {band} is all zero"
    assert (test[nz] != 0.0).all(), (
        f"gpu zeroed {int((~(test[nz] != 0.0)).sum())} pixel(s) the "
        f"reference lights in band {band} (a back-pad clip?)")
    ref_s, test_s = float(ref.sum()), float(test.sum())
    assert ref_s > 1e-3, band
    assert test_s > 0.99 * ref_s, (band, test_s, ref_s)
    assert test_s <= 1.01 * ref_s + 1e-6, (band, test_s, ref_s)


@pytest.mark.gpu
def test_gpu_tile_edge_halo_n324_class():
    """G-C5 for gpu, N = 324 front class (box 31, tile edge 294): the 5x5
    impulse 12 px before the edge (pb 7 < 12 < pf 15) spills across it, the
    dense plane ENDS 1 px outside the edge and a 3x3 light sits 1 px
    outside it — non-zero output wherever the reference is non-zero beyond
    the edge (per pixel), band L1 within 1 %, full frame and annulus inside
    TIERS["C"]. An engine that reused the back pad (7) has NOTHING beyond
    edge + 5."""
    _need_gpu()
    pair = _gpu_pair("tile_halo")        # tile_halo_scene() at the default box_f
    edge = fes.TILE_EDGE
    for band in ((slice(edge + 1, edge + 6), slice(95, 106)),        # spill
                 (slice(edge + 1, edge + 4), slice(40, 43)),         # light
                 (slice(edge + 1, edge + 2), slice(180, 260))):      # plane
        _gpu_assert_band(pair, band)
    res = tolerance.evaluate(pair["reference"][1], pair["gpu"][1], tier="C",
                             ref8=pair["reference"][0], test8=pair["gpu"][0])
    assert res["ok"], tolerance.summary(res)
    for eng in ("reference", "gpu"):
        assert any(ln.startswith("  front-pass:")
                   for ln in pair[eng][2]), eng


@pytest.mark.slow
@pytest.mark.gpu
def test_gpu_tile_edge_halo_n512_class():
    """G-C5 tile-edge geometry ON the N = 512 front class: box 219 keeps
    T = 512 - 219 + 1 = 294 = TILE_EDGE, so the same three crossings hit a
    real 512-class tile boundary; per-pixel spill agreement + tier C."""
    _need_gpu()
    pair = _gpu_halo_pair(219)
    edge = fes.TILE_EDGE
    for band in ((slice(edge + 1, edge + 6), slice(95, 106)),        # spill
                 (slice(edge + 1, edge + 4), slice(40, 43)),         # light
                 (slice(edge + 1, edge + 2), slice(180, 260))):      # plane
        _gpu_assert_band(pair, band)
    res = tolerance.evaluate(pair["reference"][1], pair["gpu"][1], tier="C",
                             ref8=pair["reference"][0], test8=pair["gpu"][0])
    assert res["ok"], tolerance.summary(res)


@pytest.mark.gpu
def test_gpu_isolated_light_rf09_within_ceilings():
    """G-C5's rf >= 0.9 leg for gpu: one isolated 9x9 front light at field
    radius 0.9 (dp 2.0), full frame and field-edge annulus inside TIERS
    ["C"] with the ceiling NUMBERS asserted unchanged (1e-4 / 1e-5)."""
    _need_gpu()
    scene = fes.isolated_light(dp=2.0, size=9, rf=0.9)
    u8r, linr, _ = _render("reference", scene)
    u8g, ling, lines = _render("gpu", scene)
    assert any(ln.startswith("  front-pass:") for ln in lines)
    res = tolerance.evaluate(linr, ling, tier="C", ref8=u8r, test8=u8g)
    assert res["ok"], tolerance.summary(res)
    assert res["edge"]["max_e"][1] == _GPU_MAX_E       # ceiling unchanged
    assert res["edge"]["p999_e"][1] == _GPU_P999


@pytest.mark.gpu
def test_gpu_front_k_n_t_table():
    """G-C5's N/T table for gpu: every ruled front K — 91/87 (the real
    lenses at the 2048-geometry scale, N 324) and 251/243 (native, N 512),
    plus the mixed-N front K 101 (N 512) with back K 7 (N 324) — lands in
    the ruled class with T = N - K + 1 (fact 6; the front pass sizes its
    own tiles, never the back plan)."""
    _need_gpu()
    for k, n_exp, t_exp in ((91, 324, 234), (87, 324, 238),
                            (251, 512, 262), (243, 512, 270),
                            (101, 512, 412)):
        n = ts.tile_n_for_ksize(k)
        assert n == n_exp, (k, n)
        t, _tiles = ts.plan_tiles(2048, 2048, k, n)
        assert t == t_exp, (k, t)
    # the mixed-N CONDITION of fact 6: at long edge 2600 (pix_scale
    # 2600/5712) the front pass runs N 512 while the back pass stays N 324.
    ps = 2600.0 / 5712.0
    k_f = max(3, int(round(219 * ps)) | 1)
    k_b = max(3, int(round(fes.BOX_B * ps)) | 1)
    assert k_f == 101 and ts.tile_n_for_ksize(k_f) == 512, k_f
    assert k_b == 7 and ts.tile_n_for_ksize(k_b) == 324, k_b
    # the small-frame N = 324 class edge tested by the halo legs above
    assert ts.tile_n_for_ksize(fes.BOX_F) == 324
    t, _tiles = ts.plan_tiles(fes.HALO_N, fes.HALO_N, fes.BOX_F, 324)
    assert t == fes.TILE_EDGE


# ---------------------------------------------------------------------------
# C3 gpu half — G-C3 extended scene set (spec §4 line "the thin family at
# 2048 geometry"): 1 px / 3 px WIRES at the four ruled diopters, isolated
# pixels, the 1 px / 3x3 / 9x9 LIGHT grid (diffuse and BRIGHT) at r =
# 0 / 0.5 / 0.9, and the same family AT 2048 GEOMETRY (C5 method)
# ---------------------------------------------------------------------------

_GPU_WIRE_DPS = (0.3, 1.0, 1.6, 2.0)     # the ruled 4-diopter wire sweep
_GPU_PIX_DPS = (1.0, 1.6, 2.0)           # isolated pixels at the ruled D
_GPU_LIGHT_DPS = (0.6, 1.0, 2.0)         # lights at the ruled D
_GPU_RADII = (0.0, 0.5, 0.9)             # field radii r = 0 / 0.5 / 0.9
_CR_2048 = int(round(96 / (2048.0 / 5712.0)))   # 96 px frame at 2048 geometry


# The one known OC-8-class reference trip (96 px frame, 9 px bright light at
# +1.0 D, r 0.0): reference total energy ratio 0.8331 < 0.85. Ruled
# 2026-11-26 (STOP-4), recorded in open-items-tierC.md.
_REF_GATE_TRIP_ALLOW = {"light 9px +1.0D r0.0 bright=True": "0.8331"}


def _gpu_sweep_pair(scene, tag, *, want_v2b=True):
    """One (reference, gpu) render pair, front switch ON, gated at TIERS
    ["C"] full frame and annulus — PLUS the two G-C3 tail populations
    reported SEPARATELY for this render (§4: "The low-den pixels
    (den < 1e-2) and the slit's low-coverage pixels (V2b cov < 1e-2) are
    reported separately"):

    * LOW-DEN: the composite denominator ``den`` returned by the tail
      (``_front.py:604/610, 624`` — ``A_F + t*bc``; the 1/den round-off
      amplification population), pixels with ``den < 1e-2``;
    * LOW-COVERAGE: pixels of the behind band S_b (as the call site
      computes it, convolve.py:3070-3071) where the V2b coverage gather's
      ``cov[..., 0]`` sits below 1e-2 (fact 14: V2b amplification 1/cov on
      the slit).

    Each is PRINTED per render with n_px and the reference-vs-gpu max_e /
    p99.9_e ON THAT SUBSET (probe-B0 style) — a report, never a ceiling;
    the full-frame tier-C gates above stay exactly as ruled. Printing
    n_px=0 for an empty population is correct."""
    tensor, _u8, depth, mask = scene
    mask = np.asarray(mask, dtype=bool)
    n = max(int(depth.shape[0]), int(depth.shape[1]))
    cr = tensor.get("corpus_ref_long_edge")
    ps = (n / float(cr)) if cr is not None else 1.0
    k_b = _scaled_k(int(np.asarray(tensor["kernels"]).shape[2]), ps)
    pb = max(1, k_b // 2)
    S_b = binary_dilation(mask, structure=_STRUCT3,
                          iterations=pb + 1) & ~mask
    got_r, got_g = {}, {}
    real_tail_f = front_mod._front_tail
    real_gather = gpu_mod.gpu_layered_gather
    real_ref_gather = convolve._layered_gather_diffuse

    def _tail_spy(box):
        def tail_spy(plan, *a, **kw):
            ret = real_tail_f(plan, *a, **kw)
            # the COMPOSITE denominator (the 1/den amplification subset)
            box["den"] = np.asarray(ret["den"], dtype=np.float64)
            return ret
        return tail_spy

    def _gather_spy(box, real):
        def gather_spy(*a, **kw):
            out = real(*a, **kw)
            sw = kw.get("slab_w")
            rank1 = sw is not None and int(np.shape(sw)[0]) == 1
            if (want_v2b and not rank1
                    and kw.get("img_padded") is kw.get("img_diffuse_padded")):
                # the V2b COVERAGE gather: _v2b_behind passes u_full as BOTH
                # the image and the diffuse plane (convolve.py:2136-2140)
                # WITH the multi-row back-view slab_w. The gpu front
                # coverage and inpaint-coverage calls ALSO pass one array as
                # both planes (convolve.py:2266-2269 cov_img, 2283-2286
                # inp_u3; gpu_front_call maps img_full_pad -> img_padded)
                # but they are the only other such calls and carry the
                # rank-1 Route-A indicator slab_w (fact 3) — excluded by
                # rank. Works for the gpu gather's ((arrays...), n_waves)
                # and the reference gather's plain 5-tuple alike.
                res = out[0] if isinstance(out[0], tuple) else out
                box.setdefault("covs", []).append(
                    np.abs(np.asarray(res[0], dtype=np.float64))[..., 0])
            return out
        return gather_spy

    front_mod._front_tail = _tail_spy(got_r)
    convolve._layered_gather_diffuse = _gather_spy(got_r, real_ref_gather)
    try:
        try:
            u8r, linr, _ = _render("reference", scene)
        except RuntimeError as exc_ref:
            # A cell the REFERENCE's own shipped front-composite gate
            # rejects (e.g. total energy ratio < 0.85 on a tiny 96 px
            # frame) is not a gpu comparison: the gpu engine must reject
            # it identically (same gate, same text), never fall back.
            # CF FIX-5 (RULINGS 2026-11-26 STOP-4): ONLY the one named
            # cell below is allowed to trip the reference gate; any other
            # reference raise fails the test.
            if (tag not in _REF_GATE_TRIP_ALLOW
                    or not str(exc_ref).startswith(
                        "Gate FAIL (front composite)")):
                raise
            print(f"  reference-gate trip allow-listed [{tag}]: "
                  f"{str(exc_ref)!r} (expected energy ratio "
                  f"{_REF_GATE_TRIP_ALLOW[tag]})")
            assert _REF_GATE_TRIP_ALLOW[tag] in str(exc_ref), str(exc_ref)
            front_mod._front_tail = real_tail_f
            convolve._layered_gather_diffuse = real_ref_gather
            with pytest.raises(RuntimeError) as exc_gpu:
                _render("gpu", scene)
            assert str(exc_gpu.value).startswith(
                "Gate FAIL (front composite)"), (tag, str(exc_gpu.value))
            print(f"  reference-gate cell [{tag}]: both engines raise "
                  f"{str(exc_ref)!r} / {str(exc_gpu.value)!r}")
            return
    finally:
        front_mod._front_tail = real_tail_f
        convolve._layered_gather_diffuse = real_ref_gather
    front_mod._front_tail = _tail_spy(got_g)
    gpu_mod.gpu_layered_gather = _gather_spy(got_g, real_gather)
    try:
        u8g, ling, lines = _render("gpu", scene)
    finally:
        front_mod._front_tail = real_tail_f
        gpu_mod.gpu_layered_gather = real_gather
    assert any(ln.startswith("  front-pass:") for ln in lines), tag
    res = tolerance.evaluate(linr, ling, tier="C", ref8=u8r, test8=u8g)
    assert res["ok"], f"{tag}: {tolerance.summary(res)}"
    # the frozen metric (the file's _gpu_metric): |d| / max(ref, 1)
    e = np.abs(linr - ling) / np.maximum(linr, 1.0)

    def _report(m, label):
        if not m.any():
            print(f"  {label} [{tag}]: n_px=0")
            return
        v = e[m]
        print(f"  {label} [{tag}]: n_px={int(v.size)}"
              f" max_e={float(v.max()):.3e}"
              f" p999_e={float(np.percentile(v, 99.9)):.3e}")

    assert "den" in got_r and "den" in got_g, tag   # non-vacuity
    _report(got_r["den"] < 1e-2,
            "low-den (den < 1e-2) reference render")
    _report(got_g["den"] < 1e-2,
            "low-den (den < 1e-2) gpu render")
    if want_v2b:
        # EXACTLY one multi-row same-plane gather per render: the V2b
        # coverage call (the V2b colour call passes different planes; the
        # rank-1 front gathers cannot match; the back gather passes
        # distinct planes). Anything else means the identification broke.
        assert len(got_r.get("covs", [])) == 1, (tag, "ref", got_r.keys())
        assert len(got_g.get("covs", [])) == 1, (tag, "gpu", got_g.keys())
        _report(S_b & (got_r["covs"][0] < 1e-2),
                "low-coverage (V2b cov < 1e-2) reference render")
        _report(S_b & (got_g["covs"][0] < 1e-2),
                "low-coverage (V2b cov < 1e-2) gpu render")


def _real_thin_scene(lens, *, kind, dp, width=1, size=9, rf=0.9,
                     bright=False, long_edge=2048, n=96, seed=5):
    """A thin-family scene built on the REAL v2 tensor (spec §4 line 354:
    the extended set runs "v2 tensors, both lenses") at the 2048-geometry
    scale via the C5 method (``corpus_ref_long_edge`` set so pix_scale =
    long_edge/5712; skips with a printed reason where the gitignored
    tensors are absent). ``kind``: ``"wire"`` (vertical wire of side
    ``width`` through the frame, bright variant lights rows 20..75) or
    ``"light"`` (one isolated front light of side ``size`` — size 1 is the
    ISOLATED PIXEL of the ruled set, a single front pixel, not a mask hole)
    at field radius ``rf``."""
    t = dict(_v2(lens))
    ps = long_edge / 5712.0
    t["corpus_ref_long_edge"] = np.int64(int(round(n / ps)))
    focus = float(t["focus_distance_m"])
    z = np.float32(1.0 / (1.0 / focus + dp))
    u8 = fes.scene_image(n, seed=seed)
    depth = np.full((n, n), np.float32(focus), dtype=np.float32)
    if kind == "wire":
        depth[:, 40:40 + width] = z
        if bright:
            u8[20:76, 40:40 + width] = 240
    elif kind == "light":
        cy = cx = (n - 1) / 2.0
        rmax = float(np.hypot(cy, cx))
        ang = np.deg2rad(45.0)
        y = int(round(cy + rf * rmax * np.sin(ang)))
        x = int(round(cx + rf * rmax * np.cos(ang)))
        y = min(max(y, size // 2), n - 1 - size // 2)
        x = min(max(x, size // 2), n - 1 - size // 2)
        depth[y - size // 2:y - size // 2 + size,
              x - size // 2:x - size // 2 + size] = z
        u8[y - size // 2:y - size // 2 + size,
           x - size // 2:x - size // 2 + size] = 250 if bright else 190
    else:
        raise ValueError(kind)
    return t, u8, depth, depth < np.float32(focus - 1e-9)


def _at_2048(scene):
    """The C5 method on a fixture scene: ``corpus_ref_long_edge`` set on a
    96 px frame so pix_scale = 2048/5712 (0.35854) — the thin family at the
    2048-geometry scale, small-frame cheap (the harness fixtures are fixed
    at 1365 x 2048 and cannot be used, §4)."""
    tensor, u8, depth, mask = scene
    t = dict(tensor)
    t["corpus_ref_long_edge"] = np.int64(_CR_2048)
    return t, u8, depth, mask


@pytest.mark.slow
@pytest.mark.gpu
def test_gpu_wires_and_isolated_pixels():
    """The ruled 4-diopter sweep for gpu: 1 px and 3 px front WIRES at
    +0.3 / +1.0 / +1.6 / +2.0 D, and ISOLATED 1 px lights at +1.0 / +1.6 /
    +2.0 D (r 0.9), each gpu vs reference inside TIERS["C"] — never
    loosened (a miss is reported with numbers)."""
    _need_gpu()
    for width in (1, 3):
        for dp in _GPU_WIRE_DPS:
            _gpu_sweep_pair(
                fes.thin_wire(dp, width), f"wire {width}px +{dp}D")
    for dp in _GPU_PIX_DPS:
        _gpu_sweep_pair(
            fes.isolated_light(dp, size=1, rf=0.9), f"isolated pixel +{dp}D")


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.parametrize("size,bright", [(1, False), (1, True),
                                         (3, False), (3, True),
                                         (9, False), (9, True)])
def test_gpu_light_grid_sizes_radii_dps(size, bright):
    """G-C3's light grid for gpu: 1 px, 3x3 and 9x9 lights, DIFFUSE and
    BRIGHT, at +0.6 / +1.0 / +2.0 D at field radii r = 0 / 0.5 / 0.9 —
    every (dp, r) cell of the ruled grid, gpu vs reference inside TIERS
    ["C"] full frame and annulus."""
    _need_gpu()
    for dp in _GPU_LIGHT_DPS:
        for rf in _GPU_RADII:
            _gpu_sweep_pair(
                fes.isolated_light(dp, size=size, rf=rf, bright=bright),
                f"light {size}px +{dp}D r{rf} bright={bright}")


@pytest.mark.slow
@pytest.mark.gpu
def test_gpu_thin_family_at_2048_geometry():
    """The thin family AT 2048 GEOMETRY (C5 method: corpus_ref_long_edge on
    the 96 px frame, pix_scale 2048/5712 — the SCALED front K 11 asserted,
    never assumed): 1 px and 3 px wires across all four ruled diopters and
    the 9x9 light at r 0.9, gpu vs reference inside TIERS["C"]."""
    _need_gpu()
    ps = 96.0 / _CR_2048
    assert abs(ps - 2048.0 / 5712.0) < 1e-3, ps
    assert _scaled_k(fes.BOX_F, ps) == 11     # shrunk front K of this scale
    for width in (1, 3):
        for dp in _GPU_WIRE_DPS:
            _gpu_sweep_pair(
                _at_2048(fes.thin_wire(dp, width)),
                f"2048-geometry wire {width}px +{dp}D")
    _gpu_sweep_pair(
        fes.isolated_light(1.0, size=9, rf=0.9, corpus_ref=_CR_2048),
        "2048-geometry 9x9 light +1.0D r0.9")


# ---------------------------------------------------------------------------
# C3 gpu half — G-C3 tail: "The low-den pixels (den < 1e-2) and the slit's
# low-coverage pixels (V2b cov < 1e-2) are reported separately" (§4)
# ---------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.gpu
def test_gpu_slit_widths_low_den_and_low_coverage_reported():
    """The behind slit at EVERY ruled width 1-3 px (spec §4 line 359,
    fact 14), each through ``_gpu_sweep_pair``: the low-den population
    (composite ``den < 1e-2``) and the slit's low-coverage population
    (V2b ``cov < 1e-2`` on S_b) are PRINTED SEPARATELY with the
    reference-vs-gpu max_e / p99.9 on those subsets — a report, never a
    ceiling; the tier-C full-frame gates inside the helper stay as ruled.
    The same two populations print for EVERY render of the extended set
    through this same helper."""
    _need_gpu()
    for w in (1, 2, 3):
        _gpu_sweep_pair(fes.behind_slit(w), f"behind_slit({w}px)",
                        want_v2b=True)


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.parametrize("lens", ["35", "50"])
def test_gpu_thin_family_real_tensors_at_2048_geometry(lens):
    """The G-C3 EXTENDED set on the REAL v2 tensors, both lenses (spec §4
    line 354: "v2 tensors, both lenses, live reference vs engine"), the
    thin family AT 2048 GEOMETRY (line 358 governs EVERY item: wires,
    isolated pixels and the light grid all run at pix_scale 0.35854 by the
    C5 method — the scaled front K 91/87 is asserted from the tensor's own
    front box): 1 px and 3 px wires at +0.3/+1.0/+1.6/+2.0 D, isolated
    pixels (single front pixels) at +1.0/+1.6/+2.0 D, and the 1 px / 3x3 /
    9x9 light grid, diffuse and bright, at +0.6/+1.0/+2.0 D at r 0/0.5/0.9.
    Every render prints its low-den and low-coverage populations
    (``_gpu_sweep_pair``); skips with a printed reason where the gitignored
    tensors are absent."""
    _need_gpu()
    probe = _v2(lens)                       # the skip lives here
    ps = 2048.0 / 5712.0
    k_f = _scaled_k(int(np.asarray(probe["front"]["box"])), ps)
    assert k_f in (91, 87), k_f             # the ruled 2048-geometry Ks
    for width in (1, 3):
        for dp in _GPU_WIRE_DPS:
            _gpu_sweep_pair(
                _real_thin_scene(lens, kind="wire", dp=dp, width=width),
                f"lens {lens} 2048geo wire {width}px +{dp}D")
    for dp in _GPU_PIX_DPS:
        _gpu_sweep_pair(
            _real_thin_scene(lens, kind="light", dp=dp, size=1, rf=0.9),
            f"lens {lens} 2048geo isolated pixel +{dp}D")
    for size in (1, 3, 9):
        for bright in (False, True):
            for dp in _GPU_LIGHT_DPS:
                for rf in _GPU_RADII:
                    _gpu_sweep_pair(
                        _real_thin_scene(lens, kind="light", dp=dp, size=size,
                                         rf=rf, bright=bright),
                        f"lens {lens} 2048geo light {size}px +{dp}D "
                        f"r{rf} bright={bright}")


# ---------------------------------------------------------------------------
# CF2 FIX-3(c): the reference path refuses a non-square or box-mismatched
# front stack, as the tiled and gpu engines do (DC-16).
# ---------------------------------------------------------------------------

def test_reference_refuses_non_square_front_stack():
    tensor, u8, depth, mask = _scene("flat_fg_p03")
    t = dict(tensor)
    fb = dict(t["front"])
    k = np.asarray(fb["kernels"])
    fb["kernels"] = k[..., :-2, :].copy()      # (R, F, K-2, K): not square
    t["front"] = fb
    with pytest.raises(ValueError, match="square"):
        _render("reference", (t, u8, depth, mask))


def test_reference_refuses_box_mismatch_front_stack():
    tensor, u8, depth, mask = _scene("flat_fg_p03")
    t = dict(tensor)
    fb = dict(t["front"])
    fb["box"] = int(fb["box"]) - 2
    t["front"] = fb
    with pytest.raises(ValueError, match="front box metadata"):
        _render("reference", (t, u8, depth, mask))
