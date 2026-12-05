"""s35 Tier C adversarial (FIELD lens): the tiled and gpu engines keep field
dependence for the FRONT layers.

locked-spec-s35-engines.md §2.1 (Route A), §2.2, §2.7 (field dependence,
forbidden list), §4 G-C4 / G-C5. The existing G-C4 test
(``tests/unit/test_s35_front_bank.py``) compares engine and reference bank
HASHES; both sides build through the same ``_build_basis_kernel`` /
``slab_bank`` lines, so a defect shared by both would hash equal. This file
attacks what that comparison cannot see:

1. **Bank vs an INDEPENDENT source, with completeness.** Every kernel the
   engine transforms on a front call (spy on ``_kernel_spectra`` /
   ``_gpu_kernel_spectra``, the row and call kind from the
   ``tiled_front_call`` / ``gpu_front_call`` arguments) equals the test's own
   ``front_expect.rotate_renorm`` of the SOURCE front kernel
   ``tensor["front"]["kernels"][ri, j - 1]`` (bright = that times the L1
   gain; row 0 = the strict centred delta), at the front box side, never the
   back box. The label set equals the set derived independently from the read
   region, the wedge map and the radial bracket: every row 0..12, all four
   call kinds, all 12 bins, all 8 wedges.
2. **Crop / tail-zeroing is proven on the bank** (a faint zeroed tail sits
   under the ``e = |d|/max(ref, 1)`` ceilings): a planted ring-zeroing mutant
   must be caught by check 1.
3. **Physical direction on ENGINE output.** Front comets stored INWARD
   (``ray_kernel.OUTWARD_ROW_SIGN``) render inward in tiled and gpu at the 8
   wedge centres and at the 4 corners (radial_frac > 0.9); a cat-eye
   (two-disc intersection, clipped side stored outward) renders with its
   major axis tangential and its clipped side outward. Whole-frame front and
   front patches OVER a sharp textured subject. Engine displacement equals
   the reference's to 1e-3 px; the 0.5.2 ceilings hold full frame and
   annulus.
4. **Planted mutants FAIL the ceilings** (so 1-3 are not blind): corner bins
   mirrored, a back kernel reused for the corner bins, two bins swapped, the
   wedge index shifted in the annulus, the rot_deg sign flipped.
5. **Engine weight geometry** with test-only small tiles (``T = 36``, the
   tile seams run through the optical centre, so the wedge boundaries at 0 /
   90 / 180 / 270 deg lie ON tile seams; a tile holds the optical centre with
   all 8 wedges): lights at the centre, inside the first r-centre, beyond the
   last r-centre and on the seams, non-square odd frame 145 x 217.

Hand-built schema-2.0 tensor dicts only (nothing under ``runs/``, no real
tensor). gpu legs are marked ``gpu`` and skip where mlx is absent (a failure
with ``ISUMMICRON_REQUIRE_GPU=1``). Every engine comparison is a tolerance
(``tests/fixtures/tolerance.py``, the frozen 0.5.2 ceilings), never
bit-identity across engines.
"""
from __future__ import annotations

import contextlib
import io
import os

import numpy as np
import pytest

from summicron.psf_model import ray_kernel as rk
from summicron.render import convolve
from summicron.render import _engine_tiled as eng_mod
from summicron.render import _tile_schedule as ts
from tests.fixtures import front_engine_scenes as fes
from tests.fixtures import front_expect as fx
from tests.fixtures import tolerance

FOCUS = fes.FOCUS
R = fes.R
F = len(fes.FRONT_DP)
N_ANG = fx.N_ANG
OUT = rk.OUTWARD_ROW_SIGN          # outward = row c + OUT * L
H, W = 145, 217                    # non-square, odd; centre (72, 108)
BOX_F = 31
BOX_B = fes.BOX_B
GAIN = 2.0
LDR_KW = dict(bright_thresh=0.5, bright_stamp_gain=GAIN)   # bright pass LIVE
T_SMALL = 36                       # 72 = 2T, 108 = 3T: seams through centre
KINDS = ("colour", "coverage", "inpaint_colour", "inpaint_coverage")


@pytest.fixture(autouse=True)
def _live_modules():
    """Spies must patch the LIVE modules (other tests may reload them)."""
    import importlib
    g = globals()
    g["convolve"] = importlib.import_module("summicron.render.convolve")
    g["eng_mod"] = importlib.import_module("summicron.render._engine_tiled")
    g["ts"] = importlib.import_module("summicron.render._tile_schedule")
    yield


def _need_gpu():
    from summicron.render import _engine_gpu
    reason = _engine_gpu.availability()
    if reason is not None:
        if os.environ.get("ISUMMICRON_REQUIRE_GPU") == "1":
            pytest.fail(f"ISUMMICRON_REQUIRE_GPU=1 but gpu unavailable: {reason}")
        pytest.skip(f"gpu engine unavailable on this machine: {reason}")


def _tier(engine):
    return {"tiled": "B", "gpu": "C"}[engine]


# ---------------------------------------------------------------------------
# independent geometry
# ---------------------------------------------------------------------------

RADIAL, WEDGE, MAXR = fx.radial_and_wedge(H, W)
CY, CX = (H - 1) / 2.0, (W - 1) / 2.0
DIAG = float(np.arctan2(CY, CX))
RC = fx.r_centers(np.linspace(0.0, 1.0, R + 1))


def _basis():
    """(R, H, W) two-tap linear radial bracket, end-clamped (independent)."""
    rcf = np.asarray(RC, dtype=np.float32)
    rf = RADIAL.astype(np.float32)
    lo = np.clip(np.searchsorted(rcf, rf, side="right") - 1, 0, R - 2)
    hi = lo + 1
    t = np.clip((rf - rcf[lo]) / (rcf[hi] - rcf[lo]), 0.0, 1.0).astype(np.float32)
    b = np.zeros((R, H, W), dtype=np.float32)
    yy, xx = np.indices((H, W))
    b[lo, yy, xx] += (1.0 - t)
    b[hi, yy, xx] += t
    return b


BASIS = _basis()


def _light_at(rf, th):
    return (int(round(CY + rf * MAXR * np.sin(th))),
            int(round(CX + rf * MAXR * np.cos(th))))


def _wedge_centre(a):
    return (a + 0.5) * (2 * np.pi / N_ANG) - np.pi


def _field_lights(corner_rf=0.92):
    """8 wedge centres at rf 0.5 + 4 corner lights at ``corner_rf`` (diagonal
    angle 33.7 deg: not a wedge seam in this frame). The cat-eye uses 0.85
    (still in the annulus): its disc (radius ~8.6 px) must not touch the
    frame edge, or the reflect pad and the clipped window bend the moments
    of the REFERENCE itself (measured: major-axis |cos| 0.33 at rf 0.92)."""
    pts = [(_light_at(0.5, _wedge_centre(a)), "wedge") for a in range(N_ANG)]
    for th in (DIAG, np.pi - DIAG, -DIAG, -np.pi + DIAG):
        pts.append((_light_at(corner_rf, th), "corner"))
    return pts


# ---------------------------------------------------------------------------
# hand-built tensors: inward comets, cat-eyes (distinct per (r, k))
# ---------------------------------------------------------------------------

def _g(n, cy, cx, s):
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    return np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * s * s))


def _comet(r, k):
    """Core + lobe stored INWARD (row c - OUT*L) + a faint ring at radius 13
    holding about 2 % of the mass (the tail a crop / zeroing would lose)."""
    n = BOX_F
    c = n // 2
    L = 6 + (k % 3) + (r % 2)
    body = _g(n, c, c, 1.5 + 0.03 * k) + _g(n, c - OUT * L, c, 1.6 + 0.02 * r)
    body /= body.sum()
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64) - c
    ring = np.exp(-((np.hypot(yy, xx) - 13.0) ** 2) / (2.0 * 0.6 ** 2))
    ring /= ring.sum()
    k2 = 0.98 * body + 0.02 * ring
    return k2 / k2.sum()


def _sig(x, s=0.6):
    return 1.0 / (1.0 + np.exp(-x / s))


def _cateye(r, k):
    """Intersection of the aperture disc (radius Rd, centred) and a
    vignetting disc of the same radius centred ``sh`` px INWARD: the clipped
    side is OUTWARD, the shape is elongated tangentially (columns)."""
    n = BOX_F
    c = n // 2
    Rd = 7.5 + 0.1 * k + 0.05 * r
    sh = 5.0 + 0.1 * (r % 3)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    d1 = np.hypot(yy - c, xx - c)
    d2 = np.hypot(yy - (c - OUT * sh), xx - c)
    k2 = _sig(Rd - d1) * _sig(Rd - d2)
    return k2 / k2.sum()


_FK = {}


def _front_kernels(kind):
    if kind not in _FK:
        fn = {"comet": _comet, "cateye": _cateye}[kind]
        kf = np.zeros((R, F, BOX_F, BOX_F), dtype=np.float64)
        for r in range(R):
            for k in range(F):
                kf[r, k] = fn(r, k)
        _FK[kind] = kf.astype(np.float32)
    return _FK[kind]


def _tensor(kind):
    t = fes.make_engine_tensor(W, box_f=BOX_F)          # pix_scale 1.0
    t["front"]["kernels"] = _front_kernels(kind).copy()
    t["front"]["box"] = BOX_F
    return t


# ---------------------------------------------------------------------------
# render
# ---------------------------------------------------------------------------

_SMALL_SEEN: set = set()


@contextlib.contextmanager
def _small_tiles(on):
    """Test-only tile side N = K + T_SMALL - 1 (T = 36) for every gather of
    the render (back, V2b and front), both engines: the tile seams then run
    through the optical centre row and column of the 145 x 217 frame."""
    if not on:
        yield
        return
    real = ts.tile_n_for_ksize
    seen = []

    def small_n(K):
        seen.append(int(K))
        return int(K) + T_SMALL - 1

    ts.tile_n_for_ksize = small_n
    try:
        yield
    finally:
        ts.tile_n_for_ksize = real
    _SMALL_SEEN.update(seen)


def _render(engine, scene, *, small=False, **kw):
    tensor, img, depth, mask = scene
    kw = {**LDR_KW, **kw}
    with _small_tiles(small), contextlib.redirect_stdout(io.StringIO()):
        u8, lin = convolve.render(
            img, tensor, depth_m=depth, front_focus=True, front_mask=mask,
            engine=engine, **kw)
    return dict(u8=u8, lin=np.asarray(lin, dtype=np.float64),
                lin32=np.asarray(lin))


def _u8(res):
    return res["u8"] if res["u8"] is not None else tolerance.to_u8(res["lin32"])


def _eval(ref, got, tier):
    return tolerance.evaluate(ref["lin32"], got["lin32"], tier=tier,
                              ref8=_u8(ref), test8=_u8(got))


# ---------------------------------------------------------------------------
# scenes
# ---------------------------------------------------------------------------

def field_scene(kind, dp=0.7):
    """Whole frame in front at one depth between two front nodes, a black
    image with 1-px unit lights (the composite reduces to the front layer:
    A_F = 1, t = 0, so the rendered spread IS the rotated kernel)."""
    corner_rf = 0.85 if kind == "cateye" else 0.92
    lights = _field_lights(corner_rf)
    img = np.zeros((H, W, 3), dtype=np.float32)
    for (y, x), _k in lights:
        img[y, x] = 1.0
    depth = np.full((H, W), fes.z_for_dp(dp), dtype=np.float32)
    return (_tensor(kind), img, depth, np.ones((H, W), dtype=bool)), lights


def subject_scene(kind, *, lit, dp=0.7, patch=7):
    """Front PATCHES (7 x 7, +0.7 D) at the light positions OVER a sharp
    textured in-focus subject; ``lit`` puts a 3x3 bright light in each patch
    (the control has the patch at the subject's own colour)."""
    lights = _field_lights()
    u8 = fes.scene_image(max(H, W), seed=83)[:H, :W].copy()
    depth = np.full((H, W), FOCUS, dtype=np.float32)
    h = patch // 2
    for (y, x), _k in lights:
        depth[max(0, y - h):y + h + 1, max(0, x - h):x + h + 1] = fes.z_for_dp(dp)
        if lit:
            u8[y - 1:y + 2, x - 1:x + 2] = 250
    img = u8.astype(np.float32) / np.float32(255.0)
    return (_tensor(kind), img, depth, depth < np.float32(FOCUS - 1e-9)), lights


def scramble_scene():
    """Whole frame in front, per-pixel scrambled depth over 0.01 .. 2.0 D
    (fixed seed): every front row 0..12 owns pixels in every (bin, wedge)
    cell, so every reachable unit has read-region support in all four call
    kinds; a random image keeps the bright pass live everywhere."""
    rng = np.random.default_rng(97)
    dp = rng.uniform(0.01, 2.0, size=(H, W))
    depth = (1.0 / (1.0 / FOCUS + dp)).astype(np.float32)
    img = rng.uniform(0.0, 1.0, size=(H, W, 3)).astype(np.float32)
    return (_tensor("comet"), img, depth, np.ones((H, W), dtype=bool))


def geometry_scene():
    """Engine weight geometry (small tiles): front lights at the optical
    centre, inside the first r-centre (rf 0.02), ON the wedge boundaries at
    0 / 90 / 180 / 270 deg (these lie on the tile seams through the centre)
    at rf 0.3 and 0.6, beyond the last r-centre (rf 0.985 on the diagonals),
    at several front depths, over a sharp textured subject."""
    u8 = fes.scene_image(max(H, W), seed=89)[:H, :W].copy()
    depth = np.full((H, W), FOCUS, dtype=np.float32)
    pts = [((int(CY), int(CX)), 1.6), (_light_at(0.02, 0.7), 0.4)]
    for i, th in enumerate((0.0, np.pi / 2, np.pi, -np.pi / 2)):
        pts.append((_light_at(0.3, th), fes.FRONT_DP[(2 * i) % F]))
        pts.append((_light_at(0.6, th), fes.FRONT_DP[(2 * i + 5) % F]))
    for i, th in enumerate((DIAG, np.pi - DIAG, -DIAG, -np.pi + DIAG)):
        pts.append((_light_at(0.985, th), fes.FRONT_DP[(3 * i + 1) % F]))
    centres = []
    for (y, x), dp in pts:
        y = min(max(y, 2), H - 3)
        x = min(max(x, 2), W - 3)
        depth[y - 2:y + 3, x - 2:x + 3] = fes.z_for_dp(dp)
        u8[y - 1:y + 2, x - 1:x + 2] = 245
        centres.append((y, x))
    img = u8.astype(np.float32) / np.float32(255.0)
    return (_tensor("comet"), img, depth,
            depth < np.float32(FOCUS - 1e-9)), centres


# ---------------------------------------------------------------------------
# measurements (independent of the renderer)
# ---------------------------------------------------------------------------

def _moments(lum, y, x, win=12):
    y0, y1 = max(0, y - win), min(H, y + win + 1)
    x0, x1 = max(0, x - win), min(W, x + win + 1)
    s = np.clip(lum[y0:y1, x0:x1], 0.0, None)
    e = float(s.sum())
    assert e > 0.0
    ys, xs = np.indices(s.shape)
    ys = ys + y0 - y
    xs = xs + x0 - x
    dy = float((s * ys).sum() / e)
    dx = float((s * xs).sum() / e)
    cyy = float((s * (ys - dy) ** 2).sum() / e)
    cxx = float((s * (xs - dx) ** 2).sum() / e)
    cxy = float((s * (ys - dy) * (xs - dx)).sum() / e)
    return np.array([dx, dy]), np.array([[cxx, cxy], [cxy, cyy]])


def _measure(lum, lights):
    """Per light: kind, displacement (x, y), cos(displacement, radial),
    |cos(major axis, radial)|, aspect sqrt(l_max / l_min)."""
    out = []
    for (y, x), kind in lights:
        v, cov = _moments(lum, y, x)
        u = np.array([x - CX, y - CY], dtype=np.float64)
        u /= np.linalg.norm(u)
        n = float(np.linalg.norm(v))
        c = float(v @ u / n) if n > 0 else 0.0
        ev, evec = np.linalg.eigh(cov)
        major = evec[:, 1]
        out.append(dict(kind=kind, v=v, cos=c, n=n,
                        major_cos=abs(float(major @ u)),
                        aspect=float(np.sqrt(ev[1] / max(ev[0], 1e-12)))))
    return out


def _lum(res):
    return res["lin"].mean(axis=2)


# ---------------------------------------------------------------------------
# cached renders (one reference per scene serves every engine)
# ---------------------------------------------------------------------------

_CACHE: dict = {}


def _cached(key, build, engine, **kw):
    k = (key, engine, tuple(sorted(kw.items())))
    if k not in _CACHE:
        _CACHE[k] = _render(engine, build(), **kw)
    return _CACHE[k]


# ---------------------------------------------------------------------------
# 1. the bank vs an independent source, with completeness
# ---------------------------------------------------------------------------

def _capture_bank(engine, scene, *, mutate=None):
    """Run one switch-ON render on ``engine`` and record, per front call,
    (j, kind, region, [(label, array)]). ``mutate(kw)`` may rewrite the
    front-call kwargs (planted mutants)."""
    calls = []
    cur = [None]
    if engine == "tiled":
        mod, call_name, spec_name = eng_mod, "tiled_front_call", "_kernel_spectra"
    else:
        import importlib
        mod = importlib.import_module("summicron.render._engine_gpu")
        call_name, spec_name = "gpu_front_call", "_gpu_kernel_spectra"
    real_call = getattr(mod, call_name)
    real_spec = getattr(mod, spec_name)

    def spec_spy(arrays, n, labels=None, *a, **k):
        if cur[0] is not None and labels is not None:
            for arr, lab in zip(arrays, labels):
                cur[0]["kernels"].append((tuple(lab), np.array(arr, copy=True)))
        return real_spec(arrays, n, labels, *a, **k)

    def call_spy(**kw):
        if mutate is not None:
            kw = mutate(dict(kw))
        rec = {"j": int(kw["j"]), "kind": kw["kind"],
               "region": np.asarray(kw["region"], dtype=bool).copy(),
               "K": int(kw["front_scaled"]), "kernels": []}
        cur[0] = rec
        try:
            return real_call(**kw)
        finally:
            cur[0] = None
            calls.append(rec)

    setattr(mod, spec_name, spec_spy)
    setattr(mod, call_name, call_spy)
    try:
        res = _render(engine, scene)
    finally:
        setattr(mod, spec_name, real_spec)
        setattr(mod, call_name, real_call)
    return calls, res


def _expected_labels(region):
    """Independent unit set of one front call: (ri, a) is banked iff the
    full-frame bin/wedge weight reaches 0.01 (the reproduced global skips)
    AND (weight > 0) meets the read region somewhere (joint support)."""
    out = set()
    for ri in range(R):
        b = BASIS[ri]
        if float(b.max()) < 0.01:
            continue
        for a in range(N_ANG):
            wa = b * (WEDGE == a)
            if float(wa.max()) < 0.01:
                continue
            if bool(((wa > 0) & region).any()):
                out.add((ri, a))
    return out


def _expected_delta_bins(region):
    return {ri for ri in range(R)
            if float(BASIS[ri].max()) >= 0.01
            and bool(((BASIS[ri] > 0) & region).any())}


_EXP_ROT: dict = {}


def _expected_kernel(src_kind_key, kf, ri, j, a, stamp):
    """The test's own expectation for (row j, bin ri, wedge a): row 0 is the
    strict centred delta, rows 1..F are ``rotate_renorm(kf[ri, j-1], a)``
    (pix_scale 1.0: no zoom), the bright stamp is that times the L1 gain."""
    key = (src_kind_key, ri, j, a)
    if key not in _EXP_ROT:
        if j == 0:
            d = np.zeros((BOX_F, BOX_F), dtype=np.float32)
            d[BOX_F // 2, BOX_F // 2] = 1.0
            _EXP_ROT[key] = d
        else:
            k2 = fx.scaled_kernel(kf[ri, j - 1], BOX_F, 1.0, BOX_F)
            _EXP_ROT[key] = fx.rotate_renorm(k2, a).astype(np.float32)
    e = _EXP_ROT[key]
    return e * np.float32(GAIN) if stamp == "bright" else e


def _bank_problems(calls, kf, src_key="comet"):
    """Every mismatch between the engine's transformed front kernels and the
    independent expectation, plus every missing / extra label."""
    probs = []
    for c in calls:
        j, kind = c["j"], c["kind"]
        if c["K"] != BOX_F:
            probs.append(("front K", j, kind, c["K"]))
        got = {}
        for lab, arr in c["kernels"]:
            got[lab] = arr
            if arr.shape != (BOX_F, BOX_F):
                probs.append(("shape", j, kind, lab, arr.shape))
                continue
            _d, ri, a, stamp = lab
            if (j == 0) != (a == "delta"):
                probs.append(("row 0 <-> delta unit mismatch", j, lab))
                continue
            exp = _expected_kernel(src_key, kf, ri, j, a, stamp)
            if not np.allclose(arr, exp, rtol=1e-6, atol=1e-9):
                probs.append(("kernel", j, kind, lab,
                              float(np.abs(arr - exp).max())))
        # completeness
        region = c["region"]
        if j == 0:
            exp_d = {(0, ri, "delta", "diffuse") for ri in _expected_delta_bins(region)}
            have = {lab for lab in got if lab[3] == "diffuse"}
            if have != exp_d:
                probs.append(("row-0 label set", kind, sorted(exp_d ^ have)))
        else:
            exp_u = _expected_labels(region)
            have = {(lab[1], lab[2]) for lab in got if lab[3] == "diffuse"}
            if have != exp_u:
                probs.append(("label set", j, kind, sorted(exp_u ^ have)[:8]))
            have_b = {(lab[1], lab[2]) for lab in got if lab[3] == "bright"}
            if have_b and have_b != exp_u:
                probs.append(("bright label set", j, kind,
                              sorted(exp_u ^ have_b)[:8]))
            if kind == "colour" and not have_b:
                probs.append(("no bright stamp on a colour call", j))
    return probs


def _check_bank(engine):
    scene = scramble_scene()
    kf = scene[0]["front"]["kernels"]
    calls, _res = _capture_bank(engine, scene)
    rows = sorted({c["j"] for c in calls})
    assert rows == list(range(F + 1)), f"front rows used by {engine}: {rows}"
    per_row = {}
    for c in calls:
        per_row.setdefault(c["j"], []).append(c["kind"])
    for j, ks in per_row.items():
        assert tuple(ks) == KINDS, (j, ks)
    # all 12 bins and all 8 wedges are banked on every front row 1..F
    for j in range(1, F + 1):
        labs = {lab for c in calls if c["j"] == j for lab, _a in c["kernels"]}
        assert {lab[1] for lab in labs} == set(range(R)), (j, "bins")
        assert {lab[2] for lab in labs if lab[2] != "delta"} == set(range(N_ANG)), \
            (j, "wedges")
    probs = _bank_problems(calls, kf)
    assert not probs, f"{engine}: {len(probs)} bank problems, first: {probs[:6]}"
    # no front unit is a back kernel, and none a flipped source kernel
    back = scene[0]["kernels"]
    n_front = sum(len(c["kernels"]) for c in calls)
    assert n_front > 4 * F * R * N_ANG // 2, n_front
    for c in calls:
        for lab, arr in c["kernels"]:
            if lab[2] == "delta" or lab[3] != "diffuse" or lab[2] != 0:
                continue
            ri = lab[1]
            flipped = fx.rotate_renorm(kf[ri, c["j"] - 1][::-1, :], 0)
            assert not np.allclose(arr, flipped, rtol=1e-3, atol=1e-6), \
                ("mirrored front kernel", c["j"], lab)
            assert arr.shape != back.shape[-2:]


@pytest.mark.slow
def test_front_bank_is_the_traced_kernel_rotated_tiled():
    _check_bank("tiled")


@pytest.mark.gpu
def test_front_bank_is_the_traced_kernel_rotated_gpu():
    _need_gpu()
    _check_bank("gpu")


def _zero_ring(kw):
    """Planted mutant: the front kernels' tails beyond radius 10 zeroed and
    the rest renormalised (the 'crop to pass a gate' the rules forbid)."""
    kf = np.array(kw["kf_all"], dtype=np.float32, copy=True)
    c = kf.shape[-1] // 2
    yy, xx = np.mgrid[0:kf.shape[-1], 0:kf.shape[-1]] - c
    keep = (np.hypot(yy, xx) <= 10.0).astype(np.float32)
    j = int(kw["j"])
    if j > 0:
        kf[:, j] = kf[:, j] * keep
        kf[:, j] /= kf[:, j].sum(axis=(-2, -1), keepdims=True)
    kw["kf_all"] = kf
    return kw


@pytest.mark.slow
def test_planted_tail_zeroing_is_caught_by_the_bank_check():
    scene = scramble_scene()
    kf = scene[0]["front"]["kernels"]
    calls, _res = _capture_bank("tiled", scene, mutate=_zero_ring)
    probs = [p for p in _bank_problems(calls, kf) if p[0] == "kernel"]
    assert len(probs) > 100, "a zeroed front tail passed the bank check: blind"


# ---------------------------------------------------------------------------
# 2. physical direction on engine output (whole-frame front)
# ---------------------------------------------------------------------------

def _field_pair(kind, engine):
    def build():
        return field_scene(kind)[0]
    ref = _cached(("field", kind), build, "reference", small=True)
    got = _cached(("field", kind), build, engine, small=True)
    return ref, got, field_scene(kind)[1]


def _assert_inward_comets(m, who):
    bad = [(x["kind"], round(x["cos"], 3), round(x["n"], 2)) for x in m
           if x["n"] <= 1.0 or x["cos"] > -0.9]
    assert not bad, f"{who}: front comet not inward: {bad}"
    assert sum(1 for x in m if x["kind"] == "corner") == 4


def _assert_field_rotates(m):
    """Field dependence: the displacement turns with the azimuth (no single
    global kernel): the 8 wedge-centre lights point 8 different ways."""
    ang = sorted(float(np.degrees(np.arctan2(x["v"][1], x["v"][0])))
                 for x in m if x["kind"] == "wedge")
    gaps = np.diff(ang + [ang[0] + 360.0])
    assert len(ang) == N_ANG and float(gaps.min()) > 30.0, ang


def _check_comets(engine):
    ref, got, lights = _field_pair("comet", engine)
    mr, mg = _measure(_lum(ref), lights), _measure(_lum(got), lights)
    _assert_inward_comets(mr, "reference")
    _assert_inward_comets(mg, engine)
    _assert_field_rotates(mg)
    dv = max(float(np.abs(a["v"] - b["v"]).max()) for a, b in zip(mr, mg))
    assert dv < 1e-3, f"{engine} displacement differs from reference by {dv} px"
    res = _eval(ref, got, _tier(engine))
    assert res["ok"], tolerance.summary(res)
    # the engine really ran the front pass on small tiles (no hidden
    # reference fallback, the test-only tile side reached the front K)
    assert not np.array_equal(ref["lin32"], got["lin32"])
    assert BOX_F in _SMALL_SEEN and BOX_B in _SMALL_SEEN, _SMALL_SEEN


def test_front_comets_inward_at_wedges_and_corners_tiled():
    _check_comets("tiled")


@pytest.mark.gpu
def test_front_comets_inward_at_wedges_and_corners_gpu():
    _need_gpu()
    _check_comets("gpu")


def _check_cateye(engine):
    ref, got, lights = _field_pair("cateye", engine)
    mr, mg = _measure(_lum(ref), lights), _measure(_lum(got), lights)
    for who, m in (("reference", mr), (engine, mg)):
        bad = [(x["kind"], round(x["major_cos"], 3), round(x["aspect"], 3),
                round(x["cos"], 3)) for x in m
               if x["major_cos"] > 0.3 or x["aspect"] < 1.15 or x["cos"] > -0.9]
        assert not bad, (f"{who}: cat-eye lost (major axis not tangential, "
                         f"round, or clipped side not outward): {bad}")
    for a, b in zip(mr, mg):
        assert abs(a["aspect"] - b["aspect"]) < 1e-4, (a, b)
        assert abs(a["major_cos"] - b["major_cos"]) < 1e-3, (a, b)
        assert float(np.abs(a["v"] - b["v"]).max()) < 1e-3, (a, b)
    res = _eval(ref, got, _tier(engine))
    assert res["ok"], tolerance.summary(res)


def test_front_cateye_tangential_clip_outward_tiled():
    _check_cateye("tiled")


@pytest.mark.gpu
def test_front_cateye_tangential_clip_outward_gpu():
    _need_gpu()
    _check_cateye("gpu")


# ---------------------------------------------------------------------------
# 3. front patches OVER a sharp subject (composite live)
# ---------------------------------------------------------------------------

def _check_subject(engine):
    lights = _field_lights()
    pair = {}
    for lit in (True, False):
        def build(lit=lit):
            return subject_scene("comet", lit=lit)[0]
        ref = _cached(("subject", lit), build, "reference", small=True)
        got = _cached(("subject", lit), build, engine, small=True)
        res = _eval(ref, got, _tier(engine))
        assert res["ok"], (lit, tolerance.summary(res))
        pair[lit] = (ref, got)
    dref = _lum(pair[True][0]) - _lum(pair[False][0])
    dgot = _lum(pair[True][1]) - _lum(pair[False][1])
    mr, mg = _measure(dref, lights), _measure(dgot, lights)
    _assert_inward_comets(mr, "reference (over subject)")
    _assert_inward_comets(mg, f"{engine} (over subject)")
    dv = max(float(np.abs(a["v"] - b["v"]).max()) for a, b in zip(mr, mg))
    assert dv < 1e-3, f"{engine} displacement over subject differs by {dv} px"


@pytest.mark.slow
def test_front_comets_over_sharp_subject_tiled():
    _check_subject("tiled")


@pytest.mark.gpu
def test_front_comets_over_sharp_subject_gpu():
    _need_gpu()
    _check_subject("gpu")


# ---------------------------------------------------------------------------
# 4. planted mutants must FAIL the ceilings (tiled; the metric is engine-blind)
# ---------------------------------------------------------------------------

CORNER_BINS = (10, 11)          # the bracket of rf 0.92 (centres 0.875, 0.958)


def _mut_mirror(kw):
    kf = np.array(kw["kf_all"], copy=True)
    if int(kw["j"]) > 0:
        for ri in CORNER_BINS:
            kf[ri, int(kw["j"])] = kf[ri, int(kw["j"])][::-1, :]
    kw["kf_all"] = kf
    return kw


def _mut_back_reuse(back):
    def f(kw):
        kf = np.array(kw["kf_all"], copy=True)
        j = int(kw["j"])
        if j > 0:
            s = (BOX_F - BOX_B) // 2
            for ri in CORNER_BINS:
                big = np.zeros((BOX_F, BOX_F), dtype=np.float32)
                big[s:s + BOX_B, s:s + BOX_B] = back[ri, min(j, back.shape[1] - 1)]
                kf[ri, j] = big
        kw["kf_all"] = kf
        return kw
    return f


def _mut_bin_swap(kw):
    kf = np.array(kw["kf_all"], copy=True)
    kf[[3, 11]] = kf[[11, 3]]
    kw["kf_all"] = kf
    return kw


def _mut_wedge_shift(kw):
    w = np.array(kw["wedge_idx"], copy=True)
    ann = RADIAL > 0.8
    w[ann] = (w[ann] + 1) % N_ANG
    kw["wedge_idx"] = w
    return kw


_MUTANTS = ("mirror_corner_bins", "back_kernel_corner_bins", "bin_swap_3_11",
            "wedge_shift_annulus", "rot_sign_flip")


@pytest.mark.parametrize("name", _MUTANTS)
@pytest.mark.slow
def test_planted_field_mutant_fails_the_ceilings(name):
    def build():
        return field_scene("comet")[0]
    scene = build()
    lights = field_scene("comet")[1]
    ref = _cached(("field", "comet"), build, "reference", small=True)
    real_call = eng_mod.tiled_front_call
    cv = ts._cv
    real_rot = cv.ndimage_rotate
    flag = [False]
    mut = {"mirror_corner_bins": _mut_mirror,
           "back_kernel_corner_bins": _mut_back_reuse(scene[0]["kernels"]),
           "bin_swap_3_11": _mut_bin_swap,
           "wedge_shift_annulus": _mut_wedge_shift,
           "rot_sign_flip": None}[name]

    def call(**kw):
        if mut is not None:
            kw = mut(dict(kw))
        flag[0] = True
        try:
            return real_call(**kw)
        finally:
            flag[0] = False

    def rot(k, deg, *a, **k2):
        return real_rot(k, -deg if flag[0] else deg, *a, **k2)

    eng_mod.tiled_front_call = call
    if name == "rot_sign_flip":
        cv.ndimage_rotate = rot
    try:
        bad = _render("tiled", scene, small=True)
    finally:
        eng_mod.tiled_front_call = real_call
        cv.ndimage_rotate = real_rot
    res = _eval(ref, bad, "B")
    assert not res["ok"], f"mutant {name} passed the ceilings: the gate is blind"
    if name in ("mirror_corner_bins", "back_kernel_corner_bins",
                "wedge_shift_annulus"):
        # confined to the field edge: the ANNULUS metric must see it
        ann = tolerance.annulus_mask(H, W)
        e = np.abs(bad["lin"] - ref["lin"]) / np.maximum(np.abs(ref["lin"]), 1.0)
        assert float(e[ann].max()) > tolerance.TIERS["B"]["max_e"], name
    if name == "mirror_corner_bins":
        m = _measure(_lum(bad), lights)
        flipped = [x for x in m if x["kind"] == "corner" and x["cos"] > 0.0]
        assert len(flipped) == 4, [round(x["cos"], 3) for x in m]


# ---------------------------------------------------------------------------
# 5. engine weight geometry (small tiles: centre tile, end clamps, seams)
# ---------------------------------------------------------------------------

def _check_geometry(engine):
    def build():
        return geometry_scene()[0]
    centres = geometry_scene()[1]
    ref = _cached(("geometry",), build, "reference", small=True)
    got = _cached(("geometry",), build, engine, small=True)
    res = _eval(ref, got, _tier(engine))
    assert res["ok"], tolerance.summary(res)
    assert not np.array_equal(ref["lin32"], got["lin32"])
    lim = tolerance.TIERS[_tier(engine)]["max_e"]
    loc = tolerance.local_max_e(ref["lin32"], got["lin32"], centres, half=6)
    assert float(np.max(loc)) <= lim, (loc, lim)
    # the front spread is live at every light (not an identity pass)
    off = np.abs(ref["lin"] - geometry_scene()[0][1].astype(np.float64))
    for (y, x) in centres:
        assert float(off[max(0, y - 6):y + 7, max(0, x - 6):x + 7].max()) > 1e-3, (y, x)


@pytest.mark.slow
def test_engine_geometry_centre_tile_end_clamps_seams_tiled():
    _check_geometry("tiled")


@pytest.mark.gpu
def test_engine_geometry_centre_tile_end_clamps_seams_gpu():
    _need_gpu()
    _check_geometry("gpu")


# ===========================================================================
# Round 2 (after C7 / C7b / C6R / CF): the lazy row buffers, the omega row
# helper, the front K from the kernel side, the holes skip of the front calls
# ===========================================================================
#
# 6. **Row <-> signed node pairing against an independent expectation.** C7b
#    rebuilds row j's source weight through ``plan["omega_row"](j)`` (a
#    closure over ``front_source_weight_row``) and the row buffers are a
#    non-caching lazy dict. The reference shares ``_front_row_buffers`` with
#    both engines, so a row-index slip there hashes equal and passes
#    engine-vs-reference. Each traced front node k gets a kernel whose
#    inward lobe length is unique to k (L = 1 + k px, radially uniform), the
#    whole frame sits EXACTLY on node k, and the rendered displacement of
#    every light (8 wedge centres + 4 corners) must equal the centroid of the
#    test's own ``rotate_renorm`` of node k's kernel, for every node 1..12,
#    on the reference AND on the engine. A planted ``omega_row`` off-by-one
#    must fail it.
# 7. **pix_scale < 0.95** (the shipped regime; CF FIX-2 touched the front-K
#    derivation): every banked front kernel equals ``scaled_kernel`` (zoom to
#    K = round(31 ps) | 1) then ``rotate_renorm``; row 0 is the exact centred
#    K x K delta; all 12 bins x 8 wedges x 13 rows x 4 kinds are banked; the
#    corner comets still render inward; the ceilings hold.
# 8. **Holes skip (C7b).** The front calls now skip the gather's holes path
#    (tiled ``_skip_holes=True``, gpu ``_SKIP_HOLES`` context var). Forcing
#    the old path must change nothing: every front-call ``acc_alpha`` is
#    >= 0.02 inside its read region and the render equals the forced-holes
#    render; a planted in-region hole is caught.
# 9. **FIX-2 / FIX-3 contracts on the engines.** A front ``box`` that
#    disagrees with the kernel side is refused on every engine (never a
#    clipped support); the tiled front call returns ``weight_sum`` zeroed
#    outside its read region, equal to the gpu one.

from summicron.render import _front as _front_mod   # noqa: E402


@pytest.fixture(autouse=True)
def _live_front():
    import importlib
    globals()["_front_mod"] = importlib.import_module("summicron.render._front")
    yield


# ---------------------------------------------------------------------------
# 6. row <-> node pairing
# ---------------------------------------------------------------------------

def _node_kernel(k):
    """Node-tagged front kernel: core + inward lobe at L = 1 + k (k = 0..11
    is node index - 1), equal masses, radially uniform (every bin the same,
    so only the NODE decides the lobe length)."""
    n = BOX_F
    c = n // 2
    L = 1.0 + k
    body = _g(n, c, c, 1.4) + _g(n, c - OUT * L, c, 1.4)
    return (body / body.sum()).astype(np.float32)


_NODE_KF = None


def _node_tensor():
    global _NODE_KF
    if _NODE_KF is None:
        kf = np.zeros((R, F, BOX_F, BOX_F), dtype=np.float32)
        for k in range(F):
            kf[:, k] = _node_kernel(k)
        _NODE_KF = kf
    t = fes.make_engine_tensor(W, box_f=BOX_F)
    t["front"]["kernels"] = _NODE_KF.copy()
    t["front"]["box"] = BOX_F
    return t


NODE_LIGHTS = _field_lights(0.88)


def _node_w(t, z):
    """The Q2c plateau weights of one front depth (RULINGS 2026-11-17: a
    depth exactly on node k is shared 0.5 / 0.5 by rows k - 1 and k; there
    is no depth that selects one node alone). Taken from the production
    partition: this check is about which KERNEL each row carries, not about
    the partition (tested below and in test_s35_front_weights.py)."""
    od = np.concatenate(([float(t["focus_distance_m"])],
                         np.asarray(t["front"]["object_distances_m"])))
    w, beyond = _front_mod.front_slab_weights(
        np.full((1, 1), z, dtype=np.float32), np.ones((1, 1), dtype=bool), od)
    assert not bool(beyond[0, 0])
    return w[:, 0, 0].astype(np.float64)


def node_scene(k):
    """Whole frame in front EXACTLY on traced node k + 1 (dp FRONT_DP[k]):
    rows k and k + 1 share it (Q2c), so over k = 0..11 every row 0..12 is
    exercised; black image with 1-px unit lights."""
    img = np.zeros((H, W, 3), dtype=np.float32)
    for (y, x), _kind in NODE_LIGHTS:
        img[y, x] = 1.0
    depth = np.full((H, W), fes.z_for_dp(fes.FRONT_DP[k]), dtype=np.float32)
    return (_node_tensor(), img, depth, np.ones((H, W), dtype=bool))


def _node_alpha(t, dp):
    """Front identity alpha of a front depth, rewritten from the ruled form
    (Q2c-b): the BACK defocus curve at |dD| (piecewise linear over the back
    nodes, linearly extrapolated past the last), alpha = cos^2(pi/2 *
    min(dmap / D_KNEE_LAYERED, 1)); it rides on row 0 (omega_0 = a + (1 -
    a) w_0, omega_j = (1 - a) w_j)."""
    focus = float(t["focus_distance_m"])
    od_b = np.asarray(t["object_distances_m"], dtype=np.float64)
    rat = np.asarray(t["defocus_ratios"], dtype=np.float64)
    xb = np.abs(1.0 / od_b - 1.0 / focus)
    z = float(fes.z_for_dp(dp))
    d = max(1.0 / z - 1.0 / focus, 0.0)
    if d > xb[-1]:
        dm = rat[-1] + (d - xb[-1]) * (rat[-1] - rat[-2]) / (xb[-1] - xb[-2])
    else:
        dm = float(np.interp(d, xb, rat))
    return float(np.cos(0.5 * np.pi * min(dm / convolve.D_KNEE_LAYERED, 1.0)) ** 2)


_NODE_EXP: dict = {}


def _node_expected(k):
    """Independent expectation per light: the source-weight mixture
    ``omega_0 * delta + sum_j omega_j * rot_a(K_j)`` (row j = node j's
    kernel rotated to the light's wedge a by the test's own
    ``rotate_renorm``), convolved with the reflect-padded light image (the
    renderer's pad, so mirrored edge lights are part of the truth), then
    measured with the same window as the render."""
    if k not in _NODE_EXP:
        from scipy.signal import fftconvolve
        t = _node_tensor()
        dp = fes.FRONT_DP[k]
        w = _node_w(t, fes.z_for_dp(dp))
        rows = [j for j in range(F + 1) if w[j] > 1e-6]
        assert rows == [k, k + 1], (k, np.round(w, 4))
        al = _node_alpha(t, dp)
        om = (1.0 - al) * w
        om[0] += al
        img = np.zeros((H, W), dtype=np.float64)
        for (y, x), _kind in NODE_LIGHTS:
            img[y, x] = 1.0
        pf = BOX_F // 2
        ip = np.pad(img, pf, mode="reflect")
        maps = {}
        out = []
        for (y, x), kind in NODE_LIGHTS:
            a = int(WEDGE[y, x])
            if a not in maps:
                mix = np.zeros((BOX_F, BOX_F), dtype=np.float64)
                mix[pf, pf] += om[0]
                for j in range(1, F + 1):
                    if om[j] > 0:
                        mix += om[j] * fx.rotate_renorm(_node_kernel(j - 1), a)
                maps[a] = fftconvolve(ip, mix, mode="same")[pf:pf + H, pf:pf + W]
            out.append(_measure(maps[a], [((y, x), kind)])[0])
        _NODE_EXP[k] = out
    return _NODE_EXP[k]


NODE_TOL = 0.05   # px; a row carrying its neighbour's kernel moves a light
                  # by ~0.25 (1 - alpha) px (>= 0.15 px from node depth 5 on)


def _check_node_pairing(engine, nodes=range(F)):
    """Per node depth: every light's rendered displacement equals the
    independent expectation (NODE_TOL) and, once the identity alpha has
    faded, points inward."""
    worst = []
    for k in nodes:
        # bright pass OFF here: row 0 (the focus delta) takes no stamp gain
        # (the reproduced is_delta / S2 shortcut), rows >= 1 would, which
        # only re-weights the mixture; the stamped bank is check 1's job.
        res = _render(engine, node_scene(k), bright_thresh=1e9)
        m = _measure(_lum(res), NODE_LIGHTS)
        exp = _node_expected(k)
        dv = [float(np.abs(x["v"] - e["v"]).max()) for x, e in zip(m, exp)]
        worst.append(max(dv))
        bad = [(x["kind"], np.round(x["v"], 3).tolist(),
                np.round(e["v"], 3).tolist())
               for x, e, d in zip(m, exp, dv) if d > NODE_TOL]
        assert not bad, (f"{engine}: node depth {k + 1} (dp "
                         f"{fes.FRONT_DP[k]}) renders the wrong rows' "
                         f"kernels: {bad[:4]}")
        if float(np.mean([e["n"] for e in exp])) > 1.2:
            _assert_inward_comets(m, f"{engine} node depth {k + 1}")
    return worst


@pytest.mark.slow
def test_node_pairing_reference_independent():
    """The reference itself pairs row j with node j (the engines are
    compared against it below, so it must be right on its own)."""
    _check_node_pairing("reference")


@pytest.mark.slow
def test_node_pairing_tiled():
    _check_node_pairing("tiled")


@pytest.mark.gpu
def test_node_pairing_gpu():
    _need_gpu()
    _check_node_pairing("gpu")


@pytest.mark.parametrize("engine", ["reference", "tiled"])
def test_planted_omega_row_off_by_one_is_caught(engine, monkeypatch):
    """Mutant: ``omega_row(j)`` returns row j + 1 (the slip a lazy row
    helper can make). The node-pairing check must fail."""
    real = _front_mod.front_source_weight_row

    def shifted(front_mask, a_f, w_f, j):
        jj = j + 1 if 0 < j < F else j
        return real(front_mask, a_f, w_f, jj)

    monkeypatch.setattr(_front_mod, "front_source_weight_row", shifted)
    with pytest.raises(AssertionError):
        _check_node_pairing(engine, nodes=(4,))


def test_front_source_weight_row_equals_the_stack_row():
    """C7b: ``front_source_weight_row(j)`` is byte-equal to row j of
    ``front_source_weights`` for every row, including a_f outside [0, 1]
    (the clip) and a partial mask."""
    rng = np.random.default_rng(5)
    hh, ww = 23, 31
    m = rng.uniform(size=(hh, ww)) > 0.3
    a = rng.uniform(-0.3, 1.3, size=(hh, ww)).astype(np.float32)
    w = rng.uniform(size=(F + 1, hh, ww)).astype(np.float32)
    w /= w.sum(axis=0, keepdims=True)
    full = _front_mod.front_source_weights(m, a, w)
    for j in range(F + 1):
        row = _front_mod.front_source_weight_row(m, a, w, j)
        assert row.dtype == np.float32 and row.shape == (hh, ww)
        assert np.array_equal(row, full[j]), j


def test_front_slab_weights_partition_per_signed_node():
    """Per signed node (Q2c plateau partition, C7b in-place normalisation):
    a depth exactly on node k is shared 0.5 / 0.5 by rows k - 1 and k; at
    most three ADJACENT rows are non-zero anywhere; active pixels sum to 1;
    non-front and beyond pixels are all zero; the mean row index rises
    monotonically with the diopter offset (no row out of order)."""
    od = np.concatenate([[FOCUS], [1.0 / (1.0 / FOCUS + d) for d in fes.FRONT_DP]])
    z_nodes = np.array([fes.z_for_dp(d) for d in fes.FRONT_DP], dtype=np.float32)
    dps = np.linspace(0.0, 2.3, 400)
    z_mid = np.array([1.0 / (1.0 / FOCUS + d) for d in dps], dtype=np.float32)
    z = np.concatenate([z_nodes, z_mid])[None, :]
    front = np.ones_like(z, dtype=bool)
    front[0, -3:] = False
    w, beyond = _front_mod.front_slab_weights(z, front, od)
    assert w.shape == (F + 1,) + z.shape and w.dtype == np.float32
    for k in range(F):
        col = w[:, 0, k]
        assert abs(float(col[k]) - 0.5) < 1e-4 and abs(float(col[k + 1]) - 0.5) < 1e-4, (k, col)
        assert float(np.delete(col, [k, k + 1]).max()) < 1e-5, (k, col)
    act = front[0] & ~beyond[0]
    s = w[:, 0, :].sum(axis=0)
    assert np.all(np.abs(s[act] - 1.0) < 1e-5)
    assert np.all(w[:, 0, ~act] == 0.0)
    for i in np.flatnonzero(act):
        nz = np.flatnonzero(w[:, 0, i] > 0)
        assert 1 <= len(nz) <= 3 and np.all(np.diff(nz) == 1), (i, nz)
    idx = np.arange(F + 1, dtype=np.float64)
    mid = slice(F, F + 400)
    actm = act[mid]
    com = (w[:, 0, mid] * idx[:, None]).sum(axis=0)[actm]
    assert np.all(np.diff(com) >= -1e-5), "row order not monotone in dD"
    assert bool(beyond[0, F + 380:F + 397].any()), "no beyond pixel past the last node"


# ---------------------------------------------------------------------------
# 7. pix_scale < 0.95 (shipped regime)
# ---------------------------------------------------------------------------

PS_REF = 362                               # 217 / 362 = 0.5994
PS = W / PS_REF
K_PS = max(3, int(round(BOX_F * PS)) | 1)  # 19


def _ps_tensor(kind):
    t = fes.make_engine_tensor(W, box_f=BOX_F, corpus_ref=PS_REF)
    t["front"]["kernels"] = _front_kernels(kind).copy()
    t["front"]["box"] = BOX_F
    return t


def _expected_kernel_ps(kf, ri, j, a, stamp):
    key = ("ps", ri, j, a)
    if key not in _EXP_ROT:
        if j == 0:
            d = np.zeros((K_PS, K_PS), dtype=np.float32)
            d[K_PS // 2, K_PS // 2] = 1.0
            _EXP_ROT[key] = d
        else:
            base = fx.scaled_kernel(kf[ri, j - 1], K_PS, PS, BOX_F)
            assert base.max() <= 0.5 * base.sum(), "test kernel hits is_delta"
            _EXP_ROT[key] = fx.rotate_renorm(base, a).astype(np.float32)
    e = _EXP_ROT[key]
    return e * np.float32(GAIN) if stamp == "bright" else e


def _check_bank_ps(engine):
    t, img, depth, mask = scramble_scene()
    t = _ps_tensor("comet")
    kf = t["front"]["kernels"]
    calls, _res = _capture_bank(engine, (t, img, depth, mask))
    assert sorted({c["j"] for c in calls}) == list(range(F + 1))
    probs = []
    for c in calls:
        if c["K"] != K_PS:
            probs.append(("front K", c["j"], c["K"], K_PS))
        for lab, arr in c["kernels"]:
            if arr.shape != (K_PS, K_PS):
                probs.append(("shape", c["j"], lab, arr.shape))
                continue
            _d, ri, a, stamp = lab
            if (c["j"] == 0) != (a == "delta"):
                probs.append(("row 0 <-> delta", c["j"], lab))
                continue
            exp = _expected_kernel_ps(kf, ri, c["j"], a, stamp)
            if not np.allclose(arr, exp, rtol=1e-6, atol=1e-9):
                probs.append(("kernel", c["j"], c["kind"], lab,
                              float(np.abs(arr - exp).max())))
        if c["j"] > 0:
            have = {(lab[1], lab[2]) for lab, _a in c["kernels"]
                    if lab[3] == "diffuse"}
            exp_u = _expected_labels(c["region"])
            if have != exp_u:
                probs.append(("label set", c["j"], c["kind"],
                              sorted(have ^ exp_u)[:6]))
    assert not probs, f"{engine} ps {PS:.4f}: {len(probs)} problems: {probs[:6]}"
    for j in range(1, F + 1):
        labs = {lab for c in calls if c["j"] == j for lab, _a in c["kernels"]}
        assert {lab[1] for lab in labs} == set(range(R)), j
        assert {lab[2] for lab in labs} - {"delta"} == set(range(N_ANG)), j


@pytest.mark.slow
def test_front_bank_at_pix_scale_06_tiled():
    _check_bank_ps("tiled")


@pytest.mark.gpu
def test_front_bank_at_pix_scale_06_gpu():
    _need_gpu()
    _check_bank_ps("gpu")


def _ps_field():
    (t, img, depth, mask), lights = field_scene("comet")
    return (_ps_tensor("comet"), img, depth, mask), lights


def _check_comets_ps(engine):
    scene, lights = _ps_field()
    ref = _cached(("ps_field",), lambda: _ps_field()[0], "reference")
    got = _cached(("ps_field",), lambda: _ps_field()[0], engine)
    mr, mg = _measure(_lum(ref), lights), _measure(_lum(got), lights)
    # zoomed comets are shorter: inward, but the n > 1 px floor scales
    for who, m in (("reference", mr), (engine, mg)):
        bad = [(x["kind"], round(x["cos"], 3), round(x["n"], 2)) for x in m
               if x["n"] <= 0.6 or x["cos"] > -0.9]
        assert not bad, f"{who} ps {PS:.3f}: front comet not inward: {bad}"
    _assert_field_rotates(mg)
    dv = max(float(np.abs(a["v"] - b["v"]).max()) for a, b in zip(mr, mg))
    assert dv < 1e-3, dv
    res = _eval(ref, got, _tier(engine))
    assert res["ok"], tolerance.summary(res)
    assert not np.array_equal(ref["lin32"], got["lin32"])


@pytest.mark.slow
def test_front_comets_inward_at_pix_scale_06_tiled():
    _check_comets_ps("tiled")


@pytest.mark.gpu
def test_front_comets_inward_at_pix_scale_06_gpu():
    _need_gpu()
    _check_comets_ps("gpu")


# ---------------------------------------------------------------------------
# 8. holes skip of the front calls (C7b)
# ---------------------------------------------------------------------------

def _holes_scene():
    """Sparse front patches (corners included) over a subject: the front
    calls' read regions are small islands, the rest of every call is
    outside the region (where the holes path used to write donors)."""
    return subject_scene("comet", lit=True)[0]


def _run_holes(engine, *, force_old, plant_hole=False):
    """Render with the front calls' gathers spied: record per call the
    INTENDED read region (before any plant) and the returned acc_alpha;
    ``force_old`` runs the gathers with the holes path ON (pre-C7b)."""
    rec = []
    if engine == "tiled":
        real = eng_mod.tiled_layered_gather

        def spy(**kw):
            front = bool(kw.get("_skip_holes", False))
            region = np.asarray(kw["slab_w"])[0] > 0
            if front and plant_hole and region.any():
                sw = np.array(kw["slab_w"], copy=True)
                ys, xs = np.nonzero(region)
                sel = slice(0, None, 10)
                sw[0, ys[sel], xs[sel]] = 0.0
                kw["slab_w"] = sw
            if front and force_old:
                kw["_skip_holes"] = False
            out = real(**kw)
            if front:
                rec.append((region, np.asarray(out[4]).copy()))
            return out

        eng_mod.tiled_layered_gather = spy
        try:
            res = _render(engine, _holes_scene())
        finally:
            eng_mod.tiled_layered_gather = real
    else:
        import importlib
        g = importlib.import_module("summicron.render._engine_gpu")
        real_var = g._SKIP_HOLES

        class _Off:
            def set(self, v):
                return None

            def reset(self, t):
                return None

            def get(self):
                return False

        if force_old:
            g._SKIP_HOLES = _Off()
        try:
            res = _render(engine, _holes_scene())
        finally:
            g._SKIP_HOLES = real_var
    return res, rec


def _holes_invariant_bad(rec):
    return [float(acc[region].min()) for region, acc in rec
            if region.any() and float(acc[region].min()) < 0.02]


def _check_holes_skip(engine):
    new, rec_new = _run_holes(engine, force_old=False)
    old, _rec_old = _run_holes(engine, force_old=True)
    if engine == "tiled":
        assert sum(1 for r, _a in rec_new if r.any()) >= 8, len(rec_new)
        bad = _holes_invariant_bad(rec_new)
        assert not bad, f"in-region hole on {len(bad)} front calls: {bad[:4]}"
    d = np.abs(new["lin"] - old["lin"]) / np.maximum(np.abs(old["lin"]), 1.0)
    assert float(d.max()) <= 1e-7, (engine, float(d.max()))
    assert np.array_equal(_u8(new), _u8(old)), engine


def test_front_holes_skip_changes_nothing_tiled():
    _check_holes_skip("tiled")


@pytest.mark.gpu
def test_front_holes_skip_changes_nothing_gpu():
    _need_gpu()
    _check_holes_skip("gpu")


def test_planted_in_region_hole_is_caught():
    """Mutant: every tenth pixel of each front read region gets slab weight
    0 (a hole INSIDE the region). The acc_alpha invariant of check 8,
    evaluated on the intended region, must flag it."""
    _res, rec = _run_holes("tiled", force_old=False, plant_hole=True)
    assert len(_holes_invariant_bad(rec)) >= 8


# ---------------------------------------------------------------------------
# 9. FIX-2 / FIX-3 contracts on every engine
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("engine", ["reference", "tiled",
                                    pytest.param("gpu", marks=pytest.mark.gpu)])
def test_front_box_metadata_mismatch_is_refused(engine):
    """CF FIX-2: front ``box`` 29 with 31-sided kernels (a clipped support
    if box were trusted) is a ValueError on every engine, never a render."""
    if engine == "gpu":
        _need_gpu()
    scene, _l = field_scene("comet")
    t = scene[0]
    t["front"]["box"] = BOX_F - 2
    with pytest.raises(ValueError, match="front box metadata"):
        _render(engine, (t,) + scene[1:])


@pytest.mark.parametrize("engine", ["tiled",
                                    pytest.param("gpu", marks=pytest.mark.gpu)])
def test_front_weight_sum_zero_outside_region(engine):
    """CF FIX-3: the front call's ``weight_sum`` is zero outside its read
    region (tiled and gpu alike) and positive on every region pixel that
    a banked unit reaches."""
    if engine == "gpu":
        _need_gpu()
        import importlib
        mod = importlib.import_module("summicron.render._engine_gpu")
        name = "gpu_front_call"
    else:
        mod, name = eng_mod, "tiled_front_call"
    real = getattr(mod, name)
    seen = []

    def spy(**kw):
        D, Bt, ws = real(**kw)
        seen.append((np.asarray(kw["region"], dtype=bool).copy(), ws.copy(),
                     kw["kind"], int(kw["j"])))
        return D, Bt, ws

    setattr(mod, name, spy)
    try:
        _render(engine, _holes_scene())
    finally:
        setattr(mod, name, real)
    assert seen
    for region, ws, kind, j in seen:
        assert ws.dtype == np.float32
        assert not np.any(ws[~region]), (kind, j, float(np.abs(ws[~region]).max()))
        if region.any():
            assert float(ws[region].min()) > 0.0, (kind, j)


# ===========================================================================
# Round 3 (after CF2): what rounds 1 and 2 left unproven
# ===========================================================================
#
# 10. **The planted field mutants on the GPU engine, at the Tier C ceilings.**
#     Check 4 planted them on tiled only, against tier B; the gpu ceilings are
#     10x looser (max e 1e-4, p99.9 1e-5). The same five mutants, planted
#     through the ``gpu_front_call`` kwargs and the shared rotation, must fail
#     tier C, and the corner-confined ones must trip the ANNULUS.
# 11. **Portrait frame (H > W).** iSummicron renders iPhone Portrait photos;
#     every earlier field check ran on the landscape 145 x 217. On 217 x 145:
#     the independent bank check (all 13 rows x 12 bins x 8 wedges x 4 kinds)
#     and inward comets / tangential cat-eyes on tiled and gpu output.
# 12. **Back units in a switch-ON render.** The bank spies of 1 / 7 record only
#     while a front call runs. Here EVERY kernel spectrum of a mixed render
#     (front, focus and behind pixels interleaved) is captured: the back
#     gathers (back phase and the inpainting donors) carry exactly the
#     test's own ``rotate_renorm`` of the BACK kernels at the back box (row 0
#     the strict delta), all back nodes x 12 bins x 8 wedges; no front-sized
#     or front-sourced kernel reaches a back gather and no back kernel a
#     front call; no spectrum is ever taken without labels (an unlabelled
#     path would escape every bank check).
# 13. **Handedness (tangential mirror).** The comet / cat-eye fixtures are
#     mirror-symmetric about their radial axis, so a tangential mirror of the
#     front kernels (columns flipped) is invisible to checks 1-5. A CHIRAL
#     front kernel (lobe inward AND to one side) must render, on every
#     engine, at every wedge centre and corner, with the displacement of the
#     test's own ``rotate_renorm`` (a proper rotation keeps the handedness);
#     the bank check is re-run on chiral kernels; a planted column flip must
#     reverse the handedness at every light and fail the ceilings.

import importlib  # noqa: E402


def _front_call_module(engine):
    if engine == "tiled":
        return eng_mod, "tiled_front_call"
    return importlib.import_module("summicron.render._engine_gpu"), "gpu_front_call"


def _render_planted(engine, scene, mut, *, rot_flip=False, small=True):
    """One switch-ON render on ``engine`` with ``mut(kw)`` applied to every
    front call's kwargs (and, with ``rot_flip``, the rotation sign flipped
    while a front call runs)."""
    mod, cname = _front_call_module(engine)
    real_call = getattr(mod, cname)
    cv = ts._cv
    real_rot = cv.ndimage_rotate
    flag = [False]

    def call(**kw):
        if mut is not None:
            kw = mut(dict(kw))
        flag[0] = True
        try:
            return real_call(**kw)
        finally:
            flag[0] = False

    def rot(k, deg, *a, **k2):
        return real_rot(k, -deg if flag[0] else deg, *a, **k2)

    setattr(mod, cname, call)
    if rot_flip:
        cv.ndimage_rotate = rot
    try:
        return _render(engine, scene, small=small)
    finally:
        setattr(mod, cname, real_call)
        cv.ndimage_rotate = real_rot


# ---------------------------------------------------------------------------
# 10. planted field mutants on gpu at tier C
# ---------------------------------------------------------------------------

@pytest.mark.gpu
@pytest.mark.parametrize("name", _MUTANTS)
def test_planted_field_mutant_fails_the_gpu_ceilings(name):
    _need_gpu()

    def build():
        return field_scene("comet")[0]
    scene = build()
    lights = field_scene("comet")[1]
    ref = _cached(("field", "comet"), build, "reference", small=True)
    mut = {"mirror_corner_bins": _mut_mirror,
           "back_kernel_corner_bins": _mut_back_reuse(scene[0]["kernels"]),
           "bin_swap_3_11": _mut_bin_swap,
           "wedge_shift_annulus": _mut_wedge_shift,
           "rot_sign_flip": None}[name]
    bad = _render_planted("gpu", scene, mut, rot_flip=(name == "rot_sign_flip"))
    res = _eval(ref, bad, "C")
    assert not res["ok"], (f"gpu mutant {name} passed the tier C ceilings: "
                           f"{tolerance.summary(res)}")
    if name in ("mirror_corner_bins", "back_kernel_corner_bins",
                "wedge_shift_annulus"):
        ann = tolerance.annulus_mask(H, W)
        e = np.abs(bad["lin"] - ref["lin"]) / np.maximum(np.abs(ref["lin"]), 1.0)
        assert float(e[ann].max()) > tolerance.TIERS["C"]["max_e"], \
            (name, float(e[ann].max()))
    if name == "mirror_corner_bins":
        m = _measure(_lum(bad), lights)
        flipped = [x for x in m if x["kind"] == "corner" and x["cos"] > 0.0]
        assert len(flipped) == 4, [round(x["cos"], 3) for x in m]


# ---------------------------------------------------------------------------
# 11. portrait frame (H > W)
# ---------------------------------------------------------------------------

HP, WP = W, H                                # 217 x 145: portrait
RADIAL_P, WEDGE_P, MAXR_P = fx.radial_and_wedge(HP, WP)
CYP, CXP = (HP - 1) / 2.0, (WP - 1) / 2.0    # (108, 72) = (3T, 2T): seams
DIAG_P = float(np.arctan2(CYP, CXP))         # 56.3 deg: not a wedge seam


def _basis_from(radial):
    rcf = np.asarray(RC, dtype=np.float32)
    rf = radial.astype(np.float32)
    hh, ww = rf.shape
    lo = np.clip(np.searchsorted(rcf, rf, side="right") - 1, 0, R - 2)
    hi = lo + 1
    t = np.clip((rf - rcf[lo]) / (rcf[hi] - rcf[lo]), 0.0, 1.0).astype(np.float32)
    b = np.zeros((R, hh, ww), dtype=np.float32)
    yy, xx = np.indices((hh, ww))
    b[lo, yy, xx] += (1.0 - t)
    b[hi, yy, xx] += t
    return b


BASIS_P = _basis_from(RADIAL_P)


@contextlib.contextmanager
def _geometry(basis, wedge):
    """Point the independent label derivation of check 1 at another frame
    (``_expected_labels`` / ``_expected_delta_bins`` read these globals)."""
    g = globals()
    old = (g["BASIS"], g["WEDGE"])
    g["BASIS"], g["WEDGE"] = basis, wedge
    try:
        yield
    finally:
        g["BASIS"], g["WEDGE"] = old


def _light_at_p(rf, th):
    return (int(round(CYP + rf * MAXR_P * np.sin(th))),
            int(round(CXP + rf * MAXR_P * np.cos(th))))


def _field_lights_p(corner_rf):
    pts = [(_light_at_p(0.5, _wedge_centre(a)), "wedge") for a in range(N_ANG)]
    for th in (DIAG_P, np.pi - DIAG_P, -DIAG_P, -np.pi + DIAG_P):
        pts.append((_light_at_p(corner_rf, th), "corner"))
    return pts


def _measure_geo(lum, lights, cy, cx, win=12):
    """``_measure`` on any frame (explicit optical centre and frame size)."""
    hh, ww = lum.shape
    out = []
    for (y, x), kind in lights:
        y0, y1 = max(0, y - win), min(hh, y + win + 1)
        x0, x1 = max(0, x - win), min(ww, x + win + 1)
        s = np.clip(lum[y0:y1, x0:x1], 0.0, None)
        e = float(s.sum())
        assert e > 0.0
        ys, xs = np.indices(s.shape)
        ys = ys + y0 - y
        xs = xs + x0 - x
        dy = float((s * ys).sum() / e)
        dx = float((s * xs).sum() / e)
        cyy = float((s * (ys - dy) ** 2).sum() / e)
        cxx = float((s * (xs - dx) ** 2).sum() / e)
        cxy = float((s * (ys - dy) * (xs - dx)).sum() / e)
        v = np.array([dx, dy])
        u = np.array([x - cx, y - cy], dtype=np.float64)
        u /= np.linalg.norm(u)
        n = float(np.linalg.norm(v))
        ev, evec = np.linalg.eigh(np.array([[cxx, cxy], [cxy, cyy]]))
        major = evec[:, 1]
        out.append(dict(kind=kind, v=v, n=n,
                        cos=float(v @ u / n) if n > 0 else 0.0,
                        tan=float(v @ np.array([-u[1], u[0]])),
                        major_cos=abs(float(major @ u)),
                        aspect=float(np.sqrt(ev[1] / max(ev[0], 1e-12)))))
    return out


def portrait_field_scene(kind, dp=0.7):
    lights = _field_lights_p(0.85 if kind == "cateye" else 0.92)
    for (y, x), k in lights:
        assert 0 <= y < HP and 0 <= x < WP
    for a, ((y, x), _k) in enumerate(lights[:N_ANG]):
        assert int(WEDGE_P[y, x]) == a, (a, int(WEDGE_P[y, x]))
    img = np.zeros((HP, WP, 3), dtype=np.float32)
    for (y, x), _k in lights:
        img[y, x] = 1.0
    depth = np.full((HP, WP), fes.z_for_dp(dp), dtype=np.float32)
    return (_tensor(kind), img, depth, np.ones((HP, WP), dtype=bool)), lights


def portrait_scramble_scene():
    rng = np.random.default_rng(101)
    dp = rng.uniform(0.01, 2.0, size=(HP, WP))
    depth = (1.0 / (1.0 / FOCUS + dp)).astype(np.float32)
    img = rng.uniform(0.0, 1.0, size=(HP, WP, 3)).astype(np.float32)
    return (_tensor("comet"), img, depth, np.ones((HP, WP), dtype=bool))


def _check_bank_portrait(engine):
    scene = portrait_scramble_scene()
    kf = scene[0]["front"]["kernels"]
    calls, _res = _capture_bank(engine, scene)
    assert sorted({c["j"] for c in calls}) == list(range(F + 1))
    for c in calls:
        assert c["region"].shape == (HP, WP)
    for j in range(1, F + 1):
        labs = {lab for c in calls if c["j"] == j for lab, _a in c["kernels"]}
        assert {lab[1] for lab in labs} == set(range(R)), (j, "bins")
        assert {lab[2] for lab in labs} - {"delta"} == set(range(N_ANG)), \
            (j, "wedges")
    with _geometry(BASIS_P, WEDGE_P):
        probs = _bank_problems(calls, kf)
    assert not probs, f"{engine} portrait: {len(probs)} problems: {probs[:6]}"


@pytest.mark.slow
def test_portrait_front_bank_tiled():
    _check_bank_portrait("tiled")


@pytest.mark.gpu
def test_portrait_front_bank_gpu():
    _need_gpu()
    _check_bank_portrait("gpu")


def _check_portrait_direction(engine, kind):
    def build():
        return portrait_field_scene(kind)[0]
    lights = portrait_field_scene(kind)[1]
    ref = _cached(("portrait", kind), build, "reference", small=True)
    got = _cached(("portrait", kind), build, engine, small=True)
    assert ref["lin"].shape[:2] == (HP, WP)
    mr = _measure_geo(_lum(ref), lights, CYP, CXP)
    mg = _measure_geo(_lum(got), lights, CYP, CXP)
    if kind == "comet":
        _assert_inward_comets(mr, "reference portrait")
        _assert_inward_comets(mg, f"{engine} portrait")
        _assert_field_rotates(mg)
    else:
        for who, m in (("reference", mr), (engine, mg)):
            bad = [(x["kind"], round(x["major_cos"], 3), round(x["aspect"], 3),
                    round(x["cos"], 3)) for x in m
                   if x["major_cos"] > 0.3 or x["aspect"] < 1.15
                   or x["cos"] > -0.9]
            assert not bad, f"{who} portrait: cat-eye lost: {bad}"
        for a, b in zip(mr, mg):
            assert abs(a["aspect"] - b["aspect"]) < 1e-4, (a, b)
            assert abs(a["major_cos"] - b["major_cos"]) < 1e-3, (a, b)
    dv = max(float(np.abs(a["v"] - b["v"]).max()) for a, b in zip(mr, mg))
    assert dv < 1e-3, f"{engine} portrait {kind} displacement differs by {dv} px"
    res = _eval(ref, got, _tier(engine))
    assert res["ok"], tolerance.summary(res)
    assert not np.array_equal(ref["lin32"], got["lin32"])


@pytest.mark.parametrize("kind", ["comet", "cateye"])
@pytest.mark.slow
def test_portrait_front_field_direction_tiled(kind):
    _check_portrait_direction("tiled", kind)


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["comet", "cateye"])
def test_portrait_front_field_direction_gpu(kind):
    _need_gpu()
    _check_portrait_direction("gpu", kind)


# ---------------------------------------------------------------------------
# 12. back units in a switch-ON render; no unlabelled spectrum
# ---------------------------------------------------------------------------

def mixed_scene():
    """Per pixel: one third in front (0.01 .. 2.0 D), one third in focus,
    one third behind over every back node (0.72 .. 25 m), random image: the
    back phase, the inpainting donors and every front row all run, and every
    (node, bin, wedge) cell holds pixels of each class."""
    rng = np.random.default_rng(103)
    cls = rng.integers(0, 3, size=(H, W))
    dp = rng.uniform(0.01, 2.0, size=(H, W))
    z_front = 1.0 / (1.0 / FOCUS + dp)
    z_back = rng.uniform(FOCUS * 1.03, 25.0, size=(H, W))
    depth = np.where(cls == 0, z_front,
                     np.where(cls == 1, FOCUS, z_back)).astype(np.float32)
    img = rng.uniform(0.0, 1.0, size=(H, W, 3)).astype(np.float32)
    return (_tensor("comet"), img, depth, depth < np.float32(FOCUS - 1e-9))


def _capture_all_spectra(engine, scene):
    """Every kernel spectrum of one render: (in_front_call, n, labels,
    [arrays]); ``labels`` None is recorded, never dropped."""
    mod, cname = _front_call_module(engine)
    spec_name = "_kernel_spectra" if engine == "tiled" else "_gpu_kernel_spectra"
    real_call = getattr(mod, cname)
    real_spec = getattr(mod, spec_name)
    infront = [False]
    log = []

    def spec_spy(arrays, n, labels=None, *a, **k):
        log.append((infront[0], int(n),
                    None if labels is None else [tuple(x) for x in labels],
                    [np.array(x, copy=True) for x in arrays]))
        return real_spec(arrays, n, labels, *a, **k)

    def call_spy(**kw):
        infront[0] = True
        try:
            return real_call(**kw)
        finally:
            infront[0] = False

    setattr(mod, spec_name, spec_spy)
    setattr(mod, cname, call_spy)
    try:
        res = _render(engine, scene)
    finally:
        setattr(mod, spec_name, real_spec)
        setattr(mod, cname, real_call)
    return log, res


_EXP_BACK: dict = {}


def _expected_back(back, d, ri, a, stamp):
    key = (d, ri, a)
    if key not in _EXP_BACK:
        if d == 0:
            e = np.zeros((BOX_B, BOX_B), dtype=np.float32)
            e[BOX_B // 2, BOX_B // 2] = 1.0
        else:
            k2 = fx.scaled_kernel(back[ri, d], BOX_B, 1.0, BOX_B)
            e = fx.rotate_renorm(k2, a).astype(np.float32)
        _EXP_BACK[key] = e
    e = _EXP_BACK[key]
    return e * np.float32(GAIN) if stamp == "bright" else e


def _check_back_units(engine):
    scene = mixed_scene()
    back = np.asarray(scene[0]["kernels"])
    kf = np.asarray(scene[0]["front"]["kernels"])
    log, res = _capture_all_spectra(engine, scene)
    unl = [(f, n, len(arrs)) for f, n, labs, arrs in log if labs is None]
    assert not unl, f"{engine}: kernel spectra taken WITHOUT labels: {unl[:4]}"
    probs = []
    seen_back = {}
    n_front = n_back = 0
    for f, n, labs, arrs in log:
        for lab, arr in zip(labs, arrs):
            if f:
                n_front += 1
                if arr.shape != (BOX_F, BOX_F):
                    probs.append(("front call kernel not at the front box",
                                  lab, arr.shape))
                continue
            n_back += 1
            if arr.shape != (BOX_B, BOX_B):
                probs.append(("back gather kernel not at the back box",
                              lab, arr.shape))
                continue
            d, ri, a, stamp = lab
            if (d == 0) != (a == "delta"):
                probs.append(("back row 0 <-> delta", lab))
                continue
            exp = _expected_back(back, d, ri, a, stamp)
            if not np.allclose(arr, exp, rtol=1e-6, atol=1e-9):
                probs.append(("back kernel", lab, float(np.abs(arr - exp).max())))
            seen_back.setdefault(d, set()).add((ri, a))
            # never a front-sourced kernel cropped into a back gather
            if d > 0:
                c, h = BOX_F // 2, BOX_B // 2
                for j in range(F):
                    crop = kf[ri, j][c - h:c + h + 1, c - h:c + h + 1]
                    crop = fx.rotate_renorm(crop, a)
                    if np.allclose(arr / (GAIN if stamp == "bright" else 1.0),
                                   crop, rtol=1e-4, atol=1e-7):
                        probs.append(("front kernel in a back gather", lab, j))
    assert not probs, f"{engine}: {len(probs)} problems, first {probs[:6]}"
    assert n_front > 0 and n_back > 0, (n_front, n_back)
    assert sorted(seen_back) == list(range(D_BACK)), sorted(seen_back)
    for d in range(1, D_BACK):
        assert {ri for ri, _a in seen_back[d]} == set(range(R)), (d, "bins")
        assert {a for _ri, a in seen_back[d]} == set(range(N_ANG)), (d, "wedges")
    return res


D_BACK = fes.D


@pytest.mark.slow
def test_back_and_front_units_in_a_switch_on_render_reference_pair_tiled():
    res = _check_back_units("tiled")
    ref = _render("reference", mixed_scene())
    r = _eval(ref, res, "B")
    assert r["ok"], tolerance.summary(r)


@pytest.mark.gpu
def test_back_and_front_units_in_a_switch_on_render_reference_pair_gpu():
    _need_gpu()
    res = _check_back_units("gpu")
    ref = _render("reference", mixed_scene())
    r = _eval(ref, res, "C")
    assert r["ok"], tolerance.summary(r)


# ---------------------------------------------------------------------------
# 13. handedness: a chiral front kernel
# ---------------------------------------------------------------------------

CHIRAL_L, CHIRAL_S = 6.0, 4.0     # lobe: 6 px inward, 4 px to one side


def _chiral_kernel():
    """Core + one lobe stored INWARD (row c - OUT*L) AND sideways (column
    c + S): not symmetric about the radial axis, so a tangential mirror moves
    its centroid to the other side. Every bin and node the same (only the
    handedness is under test here)."""
    n = BOX_F
    c = n // 2
    body = _g(n, c, c, 1.5) + _g(n, c - OUT * CHIRAL_L, c + CHIRAL_S, 1.5)
    return (body / body.sum()).astype(np.float32)


def _chiral_tensor():
    t = fes.make_engine_tensor(W, box_f=BOX_F)
    kf = np.empty((R, F, BOX_F, BOX_F), dtype=np.float32)
    kf[:] = _chiral_kernel()
    t["front"]["kernels"] = kf
    t["front"]["box"] = BOX_F
    return t


def chiral_scene():
    """Corner lights at rf 0.82 (still in the annulus): 12.8 px from the
    frame edge, so the reflect-padded mirror image of a light (25.6 px away)
    stays out of its 12 px measuring window (at rf 0.92 the mirror bends the
    REFERENCE's own corner centroid to cos 0.84 against the rotated kernel)."""
    img = np.zeros((H, W, 3), dtype=np.float32)
    lights = _field_lights(0.82)
    for (y, x), _k in lights:
        img[y, x] = 1.0
    depth = np.full((H, W), fes.z_for_dp(0.7), dtype=np.float32)
    return (_chiral_tensor(), img, depth, np.ones((H, W), dtype=bool)), lights


def _chiral_expected_dirs(lights):
    """Per light: the unit centroid direction (x, y) of the test's own
    ``rotate_renorm`` of the chiral kernel to the light's wedge (the delta
    share of row 0 scales the displacement, never turns it)."""
    c = BOX_F // 2
    out = []
    for (y, x), _k in lights:
        k = fx.rotate_renorm(_chiral_kernel(), int(WEDGE[y, x])).astype(np.float64)
        ys, xs = np.indices(k.shape)
        v = np.array([(k * (xs - c)).sum(), (k * (ys - c)).sum()]) / k.sum()
        out.append(v / np.linalg.norm(v))
    return out


def _chirality_problems(m, dirs, who):
    bad = []
    for x, d in zip(m, dirs):
        c = float(x["v"] @ d / max(x["n"], 1e-12))
        if x["n"] < 1.0 or c < 0.99:
            bad.append((who, x["kind"], round(x["n"], 3), round(c, 4)))
    return bad


def _check_chiral(engine):
    def build():
        return chiral_scene()[0]
    lights = chiral_scene()[1]
    dirs = _chiral_expected_dirs(lights)
    ref = _cached(("chiral",), build, "reference", small=True)
    got = _cached(("chiral",), build, engine, small=True)
    mr = _measure_geo(_lum(ref), lights, CY, CX)
    mg = _measure_geo(_lum(got), lights, CY, CX)
    bad = (_chirality_problems(mr, dirs, "reference")
           + _chirality_problems(mg, dirs, engine))
    assert not bad, f"handedness lost: {bad}"
    # a proper rotation keeps the handedness: one tangential sign everywhere
    signs = {np.sign(x["tan"]) for x in mg}
    assert len(signs) == 1 and min(abs(x["tan"]) for x in mg) > 0.5, \
        [round(x["tan"], 3) for x in mg]
    dv = max(float(np.abs(a["v"] - b["v"]).max()) for a, b in zip(mr, mg))
    assert dv < 1e-3, f"{engine} chiral displacement differs by {dv} px"
    res = _eval(ref, got, _tier(engine))
    assert res["ok"], tolerance.summary(res)


def test_front_handedness_chiral_tiled():
    _check_chiral("tiled")


@pytest.mark.gpu
def test_front_handedness_chiral_gpu():
    _need_gpu()
    _check_chiral("gpu")


def _check_bank_chiral(engine):
    t, img, depth, mask = scramble_scene()
    t = _chiral_tensor()
    kf = t["front"]["kernels"]
    calls, _res = _capture_bank(engine, (t, img, depth, mask))
    probs = _bank_problems(calls, kf, src_key="chiral")
    assert not probs, f"{engine} chiral: {len(probs)} problems: {probs[:6]}"


@pytest.mark.slow
def test_front_bank_chiral_tiled():
    _check_bank_chiral("tiled")


@pytest.mark.gpu
def test_front_bank_chiral_gpu():
    _need_gpu()
    _check_bank_chiral("gpu")


def _mut_col_flip(kw):
    kf = np.array(kw["kf_all"], copy=True)
    j = int(kw["j"])
    if j > 0:
        kf[:, j] = kf[:, j][..., :, ::-1]
    kw["kf_all"] = kf
    return kw


@pytest.mark.parametrize("engine", ["tiled",
                                    pytest.param("gpu", marks=pytest.mark.gpu)])
def test_planted_tangential_mirror_is_caught(engine):
    """Mutant: every front kernel mirrored about its radial axis (columns
    flipped) inside the engine's front call. The handedness must reverse at
    every light, and the engine's own ceilings must fail."""
    if engine == "gpu":
        _need_gpu()
    scene, lights = chiral_scene()
    ref = _cached(("chiral",), lambda: chiral_scene()[0], "reference", small=True)
    bad = _render_planted(engine, scene, _mut_col_flip)
    mr = _measure_geo(_lum(ref), lights, CY, CX)
    mb = _measure_geo(_lum(bad), lights, CY, CX)
    flipped = [i for i, (a, b) in enumerate(zip(mr, mb))
               if np.sign(a["tan"]) != np.sign(b["tan"])]
    assert len(flipped) == len(lights), \
        [(round(a["tan"], 3), round(b["tan"], 3)) for a, b in zip(mr, mb)]
    res = _eval(ref, bad, _tier(engine))
    assert not res["ok"], f"tangential mirror passed: {tolerance.summary(res)}"


@pytest.mark.slow
def test_planted_tangential_mirror_is_caught_by_the_chiral_bank():
    """The chiral bank check is not blind to a column flip (the comet bank
    check is: its kernels are symmetric about the radial axis)."""
    t, img, depth, mask = scramble_scene()
    t = _chiral_tensor()
    kf = t["front"]["kernels"]
    calls, _res = _capture_bank("tiled", (t, img, depth, mask),
                                mutate=_mut_col_flip)
    probs = [p for p in _bank_problems(calls, kf, src_key="chiral")
             if p[0] == "kernel"]
    assert len(probs) > 100, "a tangential mirror passed the chiral bank check"
