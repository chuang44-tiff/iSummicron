"""s40 (0.5.5, Part H, ``back_halo``): float64 truths, scenes and gate evaluators.

locked-spec-r9.md sections 4 and 5 plus Amendment r9-A1.

Truths are float64 FFT quadrature from the tensor kernel bank. They go through
``tests.fixtures.s37_truth.truth_render_s37`` (the one-shot float64 FFT truth of
the tent / odd render, front block included), never through
``convolve._layered_gather_diffuse``. A two-layer truth is the research
construction ``R(arm) + (1 - A_arm) * R(bg)``: the arm rendered alone at its
own depth OVER the background rendered alone at its depth.

Contents
--------
* tensors, the on-disk truth cache (``S40_TRUTH_CACHE_DIR``, ``off`` disables;
  default ``runs/s40/truth_cache``), the thresholds (``G``);
* ``lsf_slope_ref`` and ``taper_ref``: independent numpy transcriptions of the
  spec's S and of ``h2-front/taper2.py`` (k = 1), with the named mutations;
* the scene builders (syn2 set, lights, C1, C2, hair, D1, E, F, 3-layer strap);
* the product adapters ``render_lin`` / ``call_taper`` (the only places that
  know Coder A's names), and the gate evaluators used by the tests and by
  ``scripts/s40/gates.py``.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import os
import warnings
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.fft as sp_fft
from scipy import ndimage as ndi
from scipy.special import ndtr

import summicron.render.convolve as cv
from summicron.render import _halo
from summicron.render import _tile_schedule as ts
from summicron.render._artifacts import default_tensor_path
from tests.fixtures import s37_truth as s37

ROOT = Path(__file__).resolve().parents[2]
LENSES = ("35", "petzval35", "50")

F = 0.7
W = 2048
EDGE = 1000
LW = np.array([0.2126, 0.7152, 0.0722], np.float64)

# spec section 1 "S from the tensor", check [m]
S_2048_MEASURED = {"35": 6.7206, "petzval35": 6.6380, "50": 9.4682}


def Lm(x):
    return np.asarray(x, np.float64) @ LW


def z(dp):
    """Object distance for a signed diopter offset dp (positive = nearer ... in
    the research convention z(dp) = 1/(1/F - dp); 0.12 is the arm, 1.15 the wall)."""
    return np.float32(1.0 / (1.0 / F - dp))


def ss(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@lru_cache(maxsize=None)
def tensor(lens):
    return cv.load_tensor(default_tensor_path(lens))


# ---------------------------------------------------------------------------
# thresholds (spec section 5; the measured value is in the comment)
# ---------------------------------------------------------------------------
G = SimpleNamespace(
    # G-HR rim
    HR_B12=0.022, HR_B12_RATIO=0.50, HR_WORSE=0.41, HR_MAXEX=0.044, HR_E=0.0045,
    # G-HK ramp
    HK_B12_ADD=0.0063, HK_B16_RATIO=0.80, HK_WORSE=1.58, HK_MAXEX=0.038, HK_E_ADD=0.006,
    # G-HS strip
    HS_B16_RATIO=0.79, HS_WORSE=0.084, HS_MAXEX=0.013, HS_E_ADD=-0.001,
    # G-HE lights (100x); 8x values in HE8_*
    HE_PEAK=1.05, HE_EA=0.0027, HE_EB={"35": 0.0204, "petzval35": 0.0316, "50": 0.0703},
    HE_AGG=0.64, HE8_EA=0.0027, HE8_EB=0.0017, HE8_AGG=0.19,
    H0D_ERR=1e-4, H0D_SIGMA=1e-3, HJ_JUMP=0.0171,
    HH_MEAN=0.54, HH_MAX=0.102,
    # G-H3L-H (A1)
    H3L_A_MEAN=1e-4, H3L_B_MEAN=0.64, H3L_B_MAX=0.036, H3L_C_MEAN=1e-4, H3L_C_PX=0.0054,
    # G-HFR, G-HSM
    HFR_CHANGED=2.75, HFR_FAR=1e-5,
    HSM_TANGENT_AGG=1.62, HSM_WIDTH_AGG=0.76, HSM_WIDTH_SITE=0.65,
    HSM_TANGENT_SITE={"35": 2.34, "petzval35": 2.21},
    # G-HP
    P2_BACK=0.60, P3_WHOLE=0.12,
)


# ---------------------------------------------------------------------------
# on-disk truth cache
# ---------------------------------------------------------------------------

def _cache_dir():
    v = os.environ.get("S40_TRUTH_CACHE_DIR")
    if v is not None:
        return None if v.lower() in ("", "off", "0") else Path(v)
    return ROOT / "runs" / "s40" / "truth_cache"


def _cached(tag, parts, fn):
    d = _cache_dir()
    if d is None:
        return fn()
    h = hashlib.sha256(s37._source_hash().encode())
    h.update(tag.encode())
    for p in parts:
        if isinstance(p, np.ndarray):
            s37._arr_digest(h, p)
        else:
            h.update(repr(p).encode())
    f = d / f"s40-{tag}-{h.hexdigest()[:32]}.npy"
    if f.exists():
        return np.load(f)
    out = fn()
    d.mkdir(parents=True, exist_ok=True)
    np.save(f, out)
    return out


# ---------------------------------------------------------------------------
# float64 truths
# ---------------------------------------------------------------------------

def truth_render(image, lens, depth, *, bt=1.0, stamp=2.0, front_mask=None):
    """Float64 truth of one uniform-or-not render (tent, odd, linear input)."""
    image = np.asarray(image, np.float32)
    depth = np.asarray(depth, np.float32)
    fm = np.zeros(depth.shape, bool) if front_mask is None else np.asarray(front_mask, bool)
    T = tensor(lens)

    def run():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return s37.truth_render_s37(
                image, T, depth_m=depth, front_mask=fm, back_blend="tent",
                box_parity="odd", hdr_source="macos", bright_thresh=bt,
                bright_stamp_gain=stamp)
    return _cached("tr", [image, depth, fm, lens, float(bt), repr(stamp)], run)


def coverage(mask, depth, lens, *, stamp=2.0, front_mask=None):
    """A_mask: the layer's own coverage, rendered through the same truth."""
    im = np.repeat(np.asarray(mask, np.float32)[..., None], 3, 2) * np.float32(0.5)
    return truth_render(im, lens, depth, bt=1e9, stamp=stamp, front_mask=front_mask)[..., 0] * 2.0


def two_layer(a_img, arm, b_img, depth_a, depth_b, lens, *, bt=1.0, stamp=2.0, a_cov=None):
    """R(a * arm, depth_a) + (1 - A_arm) * R(b, depth_b); A from ``a_cov`` or ``coverage``."""
    A = coverage(arm, depth_a, lens, stamp=stamp) if a_cov is None else a_cov
    ca = truth_render(a_img * np.asarray(arm, np.float32)[..., None], lens, depth_a, bt=bt, stamp=stamp)
    cb = truth_render(b_img, lens, depth_b, bt=bt, stamp=stamp)
    return ca + (1.0 - A)[..., None] * cb


# ---------------------------------------------------------------------------
# independent transcriptions: S and the taper (k = 1), with the named mutations
# ---------------------------------------------------------------------------

def lsf_slope_ref(T):
    """S_2048 = std of the node nearest 0.3 D line spread, in px at 2048, per diopter."""
    od = np.asarray(T["object_distances_m"], np.float64)
    D = 1.0 / od[0] - 1.0 / od[1:]
    j = 1 + int(np.argmin(np.abs(D - 0.3)))
    lsf = np.asarray(T["kernels"][0, j], np.float64).sum(axis=0)
    w = lsf / lsf.sum()
    x = np.arange(lsf.size, dtype=np.float64)
    mu = float((w * x).sum())
    std = float(np.sqrt((w * (x - mu) ** 2).sum()))
    return std * (2048.0 / float(T["corpus_ref_long_edge"])) / float(1.0 / od[0] - 1.0 / od[j])


def taper_ref(out, depth, fm, od0, S_px, *, fixed_sigma=None, binary_j=False, wj_lo=0.4,
              exclude_fm=True, raw_sd=False, reach=4, far_keeps_fm=False):
    """h2-front/taper2.py, written out (k = 1). Keywords build the spec's mutants:
    ``fixed_sigma`` (sigma = const px), ``binary_j`` (wJ = J > 0.5), ``wj_lo`` (0.1),
    ``exclude_fm=False`` / ``raw_sd=True`` / ``far_keeps_fm=True`` (G-HF mutants)."""
    sd = 1.0 / np.asarray(depth, np.float64) - 1.0 / float(od0)
    sdc = sd if raw_sd else np.minimum(sd, 0.0)
    ds = ndi.median_filter(sdc, 5)
    nr = ndi.maximum_filter(ds, 15)
    fr = ndi.minimum_filter(ds, 15)
    J = nr - fr
    wJ = (J > 0.5).astype(np.float64) if binary_j else ss((J - wj_lo) / 0.3)
    fmu = np.asarray(fm, bool) if exclude_fm else np.zeros(np.shape(fm), bool)
    near = (wJ > 0) & (sdc > fr + 0.5 * J) & ~fmu
    far = (wJ > 0) & ~near & (~fmu if not far_keeps_fm else True)
    if not near.any():
        return np.asarray(out, np.float32)
    d, (iy, ix) = ndi.distance_transform_edt(~near, return_indices=True)
    sig = np.full_like(d, float(fixed_sigma)) if fixed_sigma is not None else S_px * np.abs(sdc[iy, ix])
    a = np.where(sig > 1e-3, ndtr(-(d - 0.5) / np.maximum(sig, 1e-3)), 0.0)
    a = np.where(far & (d <= reach), a * wJ, 0.0)[..., None]
    return ((1.0 - a) * out + a * out[iy, ix]).astype(np.float32)


def mask_weights_ref(dsrc, D_d, lo=0.4, width=0.2):
    """M_d = smoothstep((dsrc / D_d - lo) / width) (spec H-a), float32."""
    return ss((np.asarray(dsrc, np.float64) / float(D_d) - lo) / width).astype(np.float32)


# ---------------------------------------------------------------------------
# product adapters: the ONLY place that knows Coder A's names
# ---------------------------------------------------------------------------

def render_lin(im, depth, lens, *, halo, bt=1.0, stamp=2.0, engine="reference",
               front_mask=None, **extra):
    """Linear output of the product render, ``halo`` in {"off", "on"}.

    ``cv.render(..., back_halo=)``; render() keeps H off by default."""
    kw = dict(depth_m=np.asarray(depth, np.float32), bright_thresh=bt,
              bright_stamp_gain=stamp, back_blend="tent", box_parity="odd",
              hdr_source="macos", engine=engine, back_halo=halo)
    # A2.2: back_halo="on" requires the signed mapping; an empty mask keeps back-only scenes back-only
    fm = np.zeros(np.shape(depth), bool) if front_mask is None else np.asarray(front_mask, bool)
    kw.update(front_focus=True, front_mask=fm)
    kw.update(extra)
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, lin = cv.render(np.asarray(im, np.float32), tensor(lens), **kw)
    return np.asarray(lin, np.float32)


_TODAY = {}


def today_lin(key, im, depth, lens, **kw):
    """Cached switch-off render (mutants only ever change the ON side)."""
    k = (key, lens, kw.get("bt", 1.0), kw.get("engine", "reference"))
    if k not in _TODAY:
        _TODAY[k] = render_lin(im, depth, lens, halo="off", **kw)
    return _TODAY[k]


def call_taper(out, depth, fm, lens):
    """The product taper on a finished linear output, exactly as ``render()`` calls it:
    ``_halo.spill_taper(out, depth_m, front_mask, od[0], lsf_slope * max(H, W) / 2048)``
    (module attribute looked up at call time, so a monkeypatched name is honoured)."""
    from summicron.render import _halo
    T = tensor(lens)
    H, Wd = np.shape(out)[:2]
    return _halo.spill_taper(out, np.asarray(depth, np.float32), np.asarray(fm, bool),
                             float(T["object_distances_m"][0]),
                             _halo.lsf_slope(T) * max(H, Wd) / 2048.0)


# ---------------------------------------------------------------------------
# scenes
# ---------------------------------------------------------------------------

def _noise(rng, H, sc):
    g = rng.random((H // sc + 2, W // sc + 2))
    return ndi.zoom(g, sc, order=3)[:H, :W]


def ramp_dep(yy_shape, w=14, start=6):
    H = yy_shape
    xx = np.arange(W)[None, :].repeat(H, 0)
    f = np.clip((xx - (EDGE - start)) / float(w), 0, 1)
    return (1 / (1 / F - (1.15 + (0.12 - 1.15) * f))).astype("f4")


@lru_cache(maxsize=None)
def syn2(case, lens, H=768):
    """Hard rim / 14 px ramp / bright strip, arm -0.12 D over background -1.15 D."""
    LY = H // 2
    rng = np.random.default_rng(5)
    yy, xx = np.mgrid[:H, :W]
    arm = xx >= EDGE
    btex = 0.10 + 0.10 * _noise(rng, H, 25) + 0.04 * _noise(rng, H, 6)
    bg = np.stack([btex, btex, 1.1 * btex], -1).astype("f4")
    atex = 0.25 + 0.06 * _noise(rng, H, 10)
    arm_img = np.stack([1.1 * atex, atex, 0.85 * atex], -1).astype("f4")
    da, db = float(z(0.12)), float(z(1.15))
    fa, fb = np.full((H, W), da, "f4"), np.full((H, W), db, "f4")
    a_img, b_img = arm_img.copy(), bg.copy()
    if case in ("rim", "ramp"):
        a_img[arm & (xx < EDGE + 6)] = 0.5
        a_img[(np.abs(yy - LY) <= 1) & (np.abs(xx - (EDGE + 3)) <= 1)] = 8.0
    else:
        b_img[(xx >= EDGE - 5) & (xx <= EDGE - 2)] = 0.5
        b_img[(np.abs(yy - LY) <= 1) & (np.abs(xx - (EDGE - 4)) <= 1)] = 8.0
    truth = two_layer(a_img, arm, b_img, fa, fb, lens)
    im = np.where(arm[..., None], a_img, b_img).astype("f4")
    if case == "ramp":
        f_ = np.clip((xx - (EDGE - 6)) / 14.0, 0, 1)
        d = (1 / (1 / F - (1.15 + (0.12 - 1.15) * f_))).astype("f4")
    else:
        d = np.where(arm, da, db).astype("f4")
    rows = np.abs(yy - LY) > 60
    return SimpleNamespace(
        key=("syn2", case, H), lens=lens, im=im, depth=d, truth=truth, H=H, LY=LY, yy=yy, xx=xx,
        rows=rows, win=(np.abs(yy - LY) < 60) & (np.abs(xx - EDGE) < 60),
        mm=rows & (np.abs(xx - EDGE) < 60))


def profile(a, sc, lo=-6, hi=4):
    """The syn2.log "prof-6..+3" line: mean over the off-light rows of the luma."""
    p = Lm(a)[np.abs(np.arange(sc.H) - sc.LY) > 60].mean(0)
    return [float(p[x]) for x in range(EDGE + lo, EDGE + hi)]


# syn2.log TRUTH prof-6..+3 (3-decimal), keyed (lens, case); rim == ramp (same truth)
SYN2_TRUTH_LOG = {
    ("35", "rim"): [0.163, 0.163, 0.164, 0.166, 0.184, 0.246, 0.41, 0.473, 0.493, 0.496],
    ("35", "ramp"): [0.163, 0.163, 0.164, 0.166, 0.184, 0.246, 0.41, 0.473, 0.493, 0.496],
    ("35", "strip"): [0.22, 0.221, 0.221, 0.223, 0.225, 0.237, 0.269, 0.281, 0.285, 0.286],
    ("petzval35", "rim"): [0.163, 0.163, 0.163, 0.165, 0.182, 0.254, 0.408, 0.481, 0.498, 0.499],
    ("petzval35", "ramp"): [0.163, 0.163, 0.163, 0.165, 0.182, 0.254, 0.408, 0.481, 0.498, 0.499],
    ("petzval35", "strip"): [0.218, 0.219, 0.22, 0.22, 0.224, 0.238, 0.268, 0.283, 0.286, 0.287],
}


def syn2_stats(sc, out, today):
    e = Lm(out) - Lm(sc.truth)
    et = np.abs(Lm(today) - Lm(sc.truth))
    ex = np.abs(e) - et
    rows, mm, xx = sc.rows, sc.mm, sc.xx
    return dict(
        b12=float(e[rows & (xx <= EDGE - 1) & (xx >= EDGE - 2)].mean()),
        b16=float(e[rows & (xx <= EDGE - 1) & (xx >= EDGE - 6)].mean()),
        worse=100.0 * float((np.abs(e[mm]) > et[mm] + 0.005).mean()),
        maxex=float(ex[mm].max()),
        E=float(Lm(out)[sc.win].sum() / Lm(sc.truth)[sc.win].sum()))


def _syn2_pair(case, lens, engine, halo_fn=None):
    sc = syn2(case, lens)
    today = today_lin(sc.key, sc.im, sc.depth, lens, engine=engine)
    on = render_lin(sc.im, sc.depth, lens, halo="on", engine=engine) if halo_fn is None else halo_fn(sc)
    return sc, syn2_stats(sc, today, today), syn2_stats(sc, on, today)


def gate_hr(lens, engine="reference"):
    sc, t, o = _syn2_pair("rim", lens, engine)
    ok = (abs(o["b12"]) <= G.HR_B12 and abs(o["b12"]) <= G.HR_B12_RATIO * abs(t["b12"])
          and o["worse"] <= G.HR_WORSE and o["maxex"] <= G.HR_MAXEX
          and abs(o["E"] - 1) <= G.HR_E)
    return ok, dict(today=t, on=o)


def gate_hk(lens, engine="reference"):
    sc, t, o = _syn2_pair("ramp", lens, engine)
    ok = (abs(o["b12"]) <= abs(t["b12"]) + G.HK_B12_ADD and abs(o["b16"]) <= G.HK_B16_RATIO * abs(t["b16"])
          and o["worse"] <= G.HK_WORSE and o["maxex"] <= G.HK_MAXEX
          and abs(o["E"] - 1) <= abs(t["E"] - 1) + G.HK_E_ADD)
    return ok, dict(today=t, on=o)


def gate_hs(lens, engine="reference"):
    sc, t, o = _syn2_pair("strip", lens, engine)
    ok = (abs(o["b16"]) <= G.HS_B16_RATIO * abs(t["b16"]) and o["worse"] <= G.HS_WORSE
          and o["maxex"] <= G.HS_MAXEX
          and abs(o["E"] - 1) <= abs(t["E"] - 1) + G.HS_E_ADD)
    return ok, dict(today=t, on=o)


# ---- lights (G-HE) -----------------------------------------------------------

LH, LLY = 512, 256


@lru_cache(maxsize=None)
def _lights_base(lens):
    yy, xx = np.mgrid[:LH, :W]
    arm = xx >= EDGE
    da, db = float(z(0.12)), float(z(1.15))
    fa, fb = np.full((LH, W), da, "f4"), np.full((LH, W), db, "f4")
    hard = np.where(arm, da, db).astype("f4")
    return SimpleNamespace(yy=yy, xx=xx, arm=arm, fa=fa, fb=fb, hard=hard,
                           ramp=ramp_dep(LH), A=coverage(arm, fa, lens),
                           win=(np.abs(yy - LLY) < 80) & (np.abs(xx - EDGE) < 80))


def lights_case(lens, geom, sz, off, val):
    b = _lights_base(lens)
    bgf = np.full((LH, W, 3), 0.15, "f4")
    armf = np.full((LH, W, 3), 0.30, "f4")
    lm = np.zeros((LH, W), bool)
    cx = EDGE + off
    lm[LLY - 1:LLY - 1 + sz, cx - 1:cx - 1 + sz] = True
    a_im, b_im = armf.copy(), bgf.copy()
    a_im[lm & b.arm] = val
    b_im[lm & ~b.arm] = val
    truth = two_layer(a_im, b.arm, b_im, b.fa, b.fb, lens, a_cov=b.A)
    im = np.where(b.arm[..., None], a_im, b_im)
    dep = b.hard if geom == "rim" else b.ramp
    return SimpleNamespace(key=("lt", geom, sz, off, val), im=im, depth=dep, truth=truth,
                           win=b.win, lm_arm=bool((lm & b.arm).any()))


def gate_he(lens, val, engine="reference", cases=None, halo_fn=None):
    """Returns (ok, detail). ``cases`` restricts (geom, sz, off) triples (unit smoke)."""
    cases = cases or [(g, s, o) for g in ("rim", "ramp") for s in (2, 3) for o in range(-3, 4)]
    ea = eb = -9.0
    pk = 0.0
    et_l, em_l = [], []
    for geom, sz, off in cases:
        c = lights_case(lens, geom, sz, off, val)
        Et = float(Lm(c.truth)[c.win].sum())
        ot = today_lin(c.key, c.im, c.depth, lens, engine=engine)
        om = (render_lin(c.im, c.depth, lens, halo="on", engine=engine)
              if halo_fn is None else halo_fn(c))
        etod = abs(float(Lm(ot)[c.win].sum()) / Et - 1.0)
        emt = abs(float(Lm(om)[c.win].sum()) / Et - 1.0)
        et_l.append(etod)
        em_l.append(emt)
        pk = max(pk, float(Lm(om)[c.win].max()) / float(Lm(ot)[c.win].max()))
        if geom == "ramp" and off >= 1:
            eb = max(eb, emt - etod)
        else:
            ea = max(ea, emt - etod)
    agg = float(np.mean(em_l) / np.mean(et_l))
    if val >= 100:
        ok = pk <= G.HE_PEAK and ea <= G.HE_EA and eb <= G.HE_EB[lens] and agg <= G.HE_AGG
    else:
        ok = pk <= G.HE_PEAK and ea <= G.HE8_EA and eb <= G.HE8_EB and agg <= G.HE8_AGG
    return ok, dict(P=pk, EA=ea, EB=eb, agg=agg)


# ---- C1, C2, hair, D1, E, F -------------------------------------------------------

def _sb(H):
    yy, xx = np.mgrid[:H, :W]
    return yy, xx, xx >= EDGE


@lru_cache(maxsize=None)
def c1_scene(lens):
    yy, xx, arm = _sb(LH)
    d0, d55 = float(z(0.0)), float(z(0.55))
    f0, f55 = np.full((LH, W), d0, "f4"), np.full((LH, W), d55, "f4")
    a = np.full((LH, W, 3), 0.8, "f4")
    b = np.full((LH, W, 3), 0.1, "f4")
    truth = two_layer(a, arm, b, f0, f55, lens)
    return SimpleNamespace(key=("c1",), im=np.where(arm[..., None], a, b), truth=truth,
                           depth=np.where(arm, d0, d55).astype("f4"), arm=arm,
                           m=(xx <= EDGE - 1) & (xx >= EDGE - 2) & (np.abs(yy - LLY) < 100))


def gate_h0d(lens, engine="reference"):
    sc = c1_scene(lens)
    on = render_lin(sc.im, sc.depth, lens, halo="on", engine=engine)
    err = float(np.abs((Lm(on) - Lm(sc.truth))[sc.m]).max())
    return err <= G.H0D_ERR, dict(err=err)


@lru_cache(maxsize=None)
def c2_scene():
    yy, xx, arm = _sb(LH)
    bgd = 0.35 + 0.40 * (yy / float(LH - 1))
    fr = np.clip((xx - (EDGE - 4)) / 8.0, 0, 1)
    dep = (1 / (1 / F - bgd * (1 - fr))).astype("f4")
    a = np.full((LH, W, 3), 0.8, "f4")
    b = np.full((LH, W, 3), 0.1, "f4")
    return SimpleNamespace(key=("c2",), im=np.where(arm[..., None], a, b), depth=dep)


def gate_hj(lens, engine="reference"):
    sc = c2_scene()
    on = render_lin(sc.im, sc.depth, lens, halo="on", engine=engine)
    tod = today_lin(sc.key, sc.im, sc.depth, lens, engine=engine)
    j = float(np.abs(np.diff(Lm(on)[:, EDGE - 2])).max())
    jt = float(np.abs(np.diff(Lm(tod)[:, EDGE - 2])).max())
    return j <= G.HJ_JUMP, dict(jump=j, today=jt)


@lru_cache(maxsize=None)
def hair_scene(lens, width, rw):
    yy, xx, _ = _sb(LH)
    da, db = float(z(0.12)), float(z(1.15))
    fa, fb = np.full((LH, W), da, "f4"), np.full((LH, W), db, "f4")
    st = np.abs(xx - EDGE) < (width / 2.0)
    b = np.full((LH, W, 3), 0.85, "f4")
    a = np.full((LH, W, 3), 0.05, "f4")
    truth = two_layer(a, st, b, fa, fb, lens)
    im = np.where(st[..., None], a, b)
    if rw == 0:
        dep = np.where(st, da, db).astype("f4")
    else:
        dist = ndi.distance_transform_edt(~st)
        fr = np.clip(1 - dist / float(rw), 0, 1)
        dep = (1 / (1 / F - (1.15 + (0.12 - 1.15) * fr))).astype("f4")
    return SimpleNamespace(key=("hair", width, rw), im=im, depth=dep, truth=truth,
                           band=(np.abs(xx - EDGE) <= 20) & (np.abs(yy - LLY) < 100))


def gate_hh(lens, engine="reference", combos=None):
    worst_ratio, worst_max, rows = 0.0, -9.0, []
    for width, rw in combos or [(2, 0), (2, 6), (4, 0), (4, 6)]:
        sc = hair_scene(lens, width, rw)
        et_ = np.abs(Lm(today_lin(sc.key, sc.im, sc.depth, lens, engine=engine)) - Lm(sc.truth))[sc.band]
        em_ = np.abs(Lm(render_lin(sc.im, sc.depth, lens, halo="on", engine=engine)) - Lm(sc.truth))[sc.band]
        r, mx = float(em_.mean() / et_.mean()), float(em_.max() - et_.max())
        rows.append((width, rw, r, mx))
        worst_ratio, worst_max = max(worst_ratio, r), max(worst_max, mx)
    return worst_ratio <= G.HH_MEAN and worst_max <= G.HH_MAX, dict(ratio=worst_ratio, maxd=worst_max, rows=rows)


@lru_cache(maxsize=None)
def chk_scene(lens):
    """D1 noisy LiDAR + E textured background share the checkerboard."""
    yy, xx, arm = _sb(LH)
    chk = (((yy // 8) + (xx // 8)) % 2).astype("f4") * 0.6 + 0.1
    im = np.repeat(chk[..., None], 3, 2)
    rng = np.random.default_rng(42)
    dp = np.clip(1.0 + rng.normal(0, 0.10, (LH, W)), 0.05, 1.35)
    dep_noisy = (1 / (1 / F - dp)).astype("f4")
    clean = truth_render(im, lens, np.full((LH, W), float(z(1.0)), "f4"), bt=1e9)
    da, db = float(z(0.12)), float(z(1.15))
    fa, fb = np.full((LH, W), da, "f4"), np.full((LH, W), db, "f4")
    A = coverage(arm, fa, lens)
    truth_e = (truth_render(np.full((LH, W, 3), 0.3, "f4") * arm[..., None], lens, fa, bt=1e9)
               + (1 - A)[..., None] * truth_render(im, lens, fb, bt=1e9))
    return SimpleNamespace(im=im, dep_noisy=dep_noisy, clean=clean, truth_e=truth_e,
                           im_e=np.where(arm[..., None], np.full((LH, W, 3), 0.3, "f4"), im),
                           dep_e=ramp_dep(LH),
                           band_e=(xx >= EDGE - 5) & (xx < EDGE) & (np.abs(yy - LLY) < 100))


def gate_hd(lens, engine="reference"):
    sc = chk_scene(lens)
    ot = today_lin(("d1",), sc.im, sc.dep_noisy, lens, bt=1e9, engine=engine)
    on = render_lin(sc.im, sc.dep_noisy, lens, halo="on", bt=1e9, engine=engine)
    def rm(o):
        return float(np.sqrt(((Lm(o) - Lm(sc.clean)) ** 2).mean()))
    return rm(on) <= rm(ot) + 1e-4, dict(today=rm(ot), on=rm(on))


def gate_ht(lens, engine="reference"):
    sc = chk_scene(lens)
    ot = today_lin(("e",), sc.im_e, sc.dep_e, lens, bt=1e9, engine=engine)
    on = render_lin(sc.im_e, sc.dep_e, lens, halo="on", bt=1e9, engine=engine)
    e0 = np.abs(Lm(ot) - Lm(sc.truth_e))[sc.band_e]
    e1 = np.abs(Lm(on) - Lm(sc.truth_e))[sc.band_e]
    return (e1.mean() <= e0.mean() and e1.max() <= e0.max()), dict(
        mean=(float(e0.mean()), float(e1.mean())), max=(float(e0.max()), float(e1.max())))


@lru_cache(maxsize=None)
def smooth_scene():
    yy, xx, _ = _sb(LH)
    dps = np.clip(0.05 + 0.94 * ((xx - 600) / 100.0), 0.05, 1.30)
    dep = (1 / (1 / F - dps)).astype("f4")
    im = np.repeat(np.clip(0.8 - 0.7 * (dps / 1.3), 0.1, 0.8)[..., None], 3, 2).astype("f4")
    return SimpleNamespace(key=("f",), im=im, depth=dep)


def gate_hm(lens, engine="reference"):
    """G-HM: the taper is the identity on smooth back ramps (byte-identical)."""
    sc = smooth_scene()
    on = render_lin(sc.im, sc.depth, lens, halo="on", bt=1e9, engine=engine)
    fm0 = np.zeros(sc.depth.shape, bool)
    tp = call_taper(on, sc.depth, fm0, lens)
    return bool(np.array_equal(tp, on)), dict(maxdiff=float(np.abs(tp - on).max()))


def mutant_taper(**mut):
    """A drop-in for ``_halo.spill_taper`` built on ``taper_ref`` with the named mutation(s):
    fixed_sigma, binary_j, wj_lo, exclude_fm=False, raw_sd=True. ``depth_override`` replaces the
    depth the render hands over: render() passes a depth whose front pixels are already at the
    focus (sD = 0), so the raw-sD mutant needs the scene's own raw depth injected."""
    depth_override = mut.pop("depth_override", None)

    def spill_taper(out, depth_m, front_mask, focus_od, s_px, *, k=None):
        d = depth_m if depth_override is None else depth_override
        return taper_ref(out, d, front_mask, focus_od, s_px, **mut)
    return spill_taper


def coverage_combine_ref(out_m, out_bm, cov, support, fallback, *, bright_norm):
    """``_halo.coverage_combine`` written out, with the bright switch (``bright_norm=True``
    is the spec's 'bright renormalised' must-fail mutant)."""
    r = np.clip((cov - 0.01) / 0.02, 0.0, 1.0)
    sc = (1.0 / np.maximum(cov, 1e-3)).astype(np.float32)
    o = out_m * sc[..., None]
    ob = out_bm * sc[..., None] if bright_norm else out_bm
    if bool(((r < 1.0) & support).any()):
        u_o, u_ob = fallback()
        r3 = r[..., None]
        o = r3 * o + (1.0 - r3) * u_o
        ob = r3 * ob + (1.0 - r3) * u_ob
    return o.astype(np.float32), ob.astype(np.float32)


def hf_scene():
    """Near arm (-0.12 D, x >= 1000) over a -1.15 D wall, with front strips touching the near
    layer (x 990-1000, the far side of the edge) and inside it (x 1010-1030). The depth of the
    front pixels is a would-be-near value (-0.12 D): render() hands the taper front pixels at
    the focus, but the set check must hold whatever they carry."""
    h, w = 64, 2048
    rng = np.random.default_rng(4)
    out = rng.uniform(0.1, 0.6, (h, w, 3)).astype(np.float32)
    sd = np.where(np.arange(w)[None, :] >= 1000, -0.12, -1.15) * np.ones((h, 1))
    fm = np.zeros((h, w), bool)
    fm[20:40, 990:1000] = True
    fm[20:40, 1010:1030] = True
    sd[fm] = -0.12
    depth = (1.0 / (1.0 / F + sd)).astype(np.float32)
    return out, depth, fm


def gate_hf_struct(lens):
    """G-HF as sets (A2.5), observed through the output: (1) near and far never include front
    pixels, so the output on front_mask is untouched (a == 0 there; kills a far-side leak);
    (2) nothing is sourced from a front pixel, so replacing the front pixels' content leaves
    every other pixel unchanged (kills a near-side leak). (3) The scene is not vacuous: the
    taper changes non-front pixels."""
    out, depth, fm = hf_scene()
    got = call_taper(out, depth, fm, lens)
    out2 = out.copy()
    out2[fm] = np.random.default_rng(9).uniform(0.0, 1.0, (int(fm.sum()), 3)).astype(np.float32)
    got2 = call_taper(out2, depth, fm, lens)
    untouched = bool(np.array_equal(got[fm], out[fm]))
    no_source = bool(np.array_equal(got[~fm], got2[~fm]))
    live = int((np.abs(got - out).max(-1)[~fm] > 0).sum())
    return untouched and no_source and live > 100, dict(
        untouched=untouched, no_source_from_fm=no_source, changed_non_front_px=live)


def tiny_cliff(h=48, w=64):
    """FAST scene on ``s37.tiny_v3_tensor``: a -0.12 D arm (right half) over a -1.15 D wall."""
    rng = np.random.default_rng(11)
    img = rng.uniform(0.1, 0.9, (h, w, 3)).astype(np.float32)
    sd = np.where(np.arange(w)[None, :] >= w // 2, -0.12, -1.15) * np.ones((h, 1))
    return img, (1.0 / (1.0 / F + sd)).astype(np.float32)


# ---- 3-layer strap (A1.1) ------------------------------------------------------------

H3, EDGE3 = 384, 1024
# G-HSEAM on this fixture (spec r9-A2.1, normative): with H on, |B_m - back_out| across S_b near the
# arm edge <= 1e-5 (measured 3e-8). The literal "<= today" form stays on the kitchen scene
# (scripts/s40/gates.py), because here today's seam (0.31) exceeds the V2b-unmasked mutant's (0.14).
SEAM_ON_MAX = 1e-5


@lru_cache(maxsize=None)
def strap_scene(lens, edge_kind):
    yy, xx = np.mgrid[:H3, :W]
    arm = xx >= EDGE3
    strap = (yy >= 176) & (yy < 208) & (xx >= 800) & (xx <= 1200)
    im = np.where(strap[..., None], np.full((H3, W, 3), 0.80, "f4"),
                  np.where(arm[..., None], np.full((H3, W, 3), 0.45, "f4"),
                           np.full((H3, W, 3), 0.15, "f4")))
    def zz(s):
        return np.full((H3, W), float(1.0 / (1.0 / F - s)), "f4")
    fa3, fb3, fs3 = zz(0.12), zz(1.15), zz(-1.50)
    fm1 = np.ones((H3, W), bool)
    # truth: the strap (front) OVER (arm OVER wall)
    Aa = coverage(arm, fa3, lens, stamp=None)
    Ca = truth_render(np.full((H3, W, 3), 0.45, "f4") * arm[..., None], lens, fa3, bt=1e9, stamp=None)
    Bw = truth_render(np.full((H3, W, 3), 0.15, "f4"), lens, fb3, bt=1e9, stamp=None)
    bt3 = Ca + (1.0 - Aa)[..., None] * Bw
    Cs = truth_render(np.full((H3, W, 3), 0.80, "f4") * strap[..., None], lens, fs3, bt=1e9,
                      stamp=None, front_mask=fm1)
    As = coverage(strap, fs3, lens, stamp=None, front_mask=fm1)
    truth = Cs + np.clip(1.0 - As, 0, 1)[..., None] * bt3
    if edge_kind == "hard":
        sD_back = np.where(arm, -0.12, -1.15)
    else:
        fr3 = np.clip((xx - (EDGE3 - 5)) / 10.0, 0.0, 1.0)
        sD_back = -1.15 + (-0.12 - (-1.15)) * fr3
    sD3 = np.where(strap, +1.50, sD_back)
    dep = (1.0 / (1.0 / F + sD3)).astype("f4")
    pb = 33   # pad of the K = 67 odd box at the 2048 long edge
    S_b = ndi.binary_dilation(strap, structure=np.ones((3, 3), bool), iterations=pb + 1) & ~strap
    roi = (yy >= 60) & (yy < 324) & (xx >= 750) & (xx <= 1250)
    near = np.abs(xx - EDGE3)
    return SimpleNamespace(
        key=("3l", edge_kind), im=im, depth=dep, truth=truth, strap=strap, S_b=S_b,
        z_a=roi & strap & (near <= 40), z_b=roi & S_b & (near <= 15), z_c=roi & (near > 15))


def gate_h3l(lens, edge_kind, engine="reference", halo_fn=None):
    sc = strap_scene(lens, edge_kind)
    kw = dict(bt=1e9, engine=engine, front_mask=sc.strap)
    tod = today_lin(sc.key, sc.im, sc.depth, lens, **kw)
    on = render_lin(sc.im, sc.depth, lens, halo="on", **kw) if halo_fn is None else halo_fn(sc)
    et_ = np.abs(Lm(tod) - Lm(sc.truth))
    eh = np.abs(Lm(on) - Lm(sc.truth))
    za, zb, zc = sc.z_a, sc.z_b, sc.z_c
    a_ok = eh[za].mean() <= et_[za].mean() + G.H3L_A_MEAN and eh[za].max() <= et_[za].max() + 1e-12
    b_ok = eh[zb].mean() <= G.H3L_B_MEAN * et_[zb].mean() and eh[zb].max() <= et_[zb].max() + G.H3L_B_MAX
    c_ok = (eh[zc].mean() <= et_[zc].mean() + G.H3L_C_MEAN
            and float((eh[zc] - et_[zc]).max()) <= G.H3L_C_PX)
    return (a_ok, b_ok, c_ok), dict(
        a=(float(eh[za].mean()), float(et_[za].mean())),
        b=(float(eh[zb].mean()), float(et_[zb].mean()), float(eh[zb].max()), float(et_[zb].max())),
        c=(float(eh[zc].mean()), float(et_[zc].mean()), float((eh[zc] - et_[zc]).max())))


def seam_values(lens, edge_kind="hard", halo="on", engine="reference", half_width=60):
    """G-HSEAM: max |B_m - back_out| across the S_b boundary near the arm edge
    (|x - EDGE| <= half_width), spied from the composite."""
    from scipy.ndimage import binary_erosion
    from summicron.render import _front
    sc = strap_scene(lens, edge_kind)
    cap = {}
    orig = _front.front_composite

    def spy(**kw):
        cap["bo"], cap["bm"], cap["sb"] = kw["back_out"].copy(), kw["B_m"].copy(), kw["S_b"].copy()
        return orig(**kw)
    _front.front_composite = spy
    try:
        render_lin(sc.im, sc.depth, lens, halo=halo, bt=1e9, engine=engine, front_mask=sc.strap)
    finally:
        _front.front_composite = orig
    sb = cap["sb"]
    bnd = sb & ~binary_erosion(sb)
    d = np.abs(Lm(cap["bm"]) - Lm(cap["bo"]))
    xx = np.arange(W)[None, :]
    return float(d[bnd & (np.abs(xx - EDGE3) <= half_width)].max())


# ---------------------------------------------------------------------------
# T2: float64 truth of the MASKED back gather and the s33 stress ratio (moved from adv-t2)
# ---------------------------------------------------------------------------
# Same unit bank / weights / skips as ``s37.truth_gather_s37``, plus per slab d >= 1: M_d from the
# padded float64 dsrc, masked image convs, the coverage conv of M_d with the same unit kernels
# (delta units read M too), unmasked convs, and the ``coverage_combine`` formula in float64
# (bright NOT renormalised), applied everywhere (no fast path / fallback-skip decisions).


def masked_truth(kw, od, *, box_parity="odd"):
    H, W, K, pad = kw["H"], kw["W"], int(kw["scaled_ksize"]), int(kw["pad"])
    od = np.asarray(od, np.float64)
    ip = kw["img_padded"].astype(np.float64)
    idf = kw["img_diffuse_padded"].astype(np.float64)
    ibr = kw["img_bright_padded"].astype(np.float64)
    hp, wp = ip.shape[:2]
    sz = (sp_fft.next_fast_len(hp + K - 1), sp_fft.next_fast_len(wp + K - 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        dsrc = 1.0 / od[0] - 1.0 / np.asarray(kw["depth_m"], np.float64)
    dsrc_p = np.pad(dsrc, pad, mode="reflect")
    Dn = _halo.slab_depths_diopters(od)

    def spec(a):
        return sp_fft.rfft2(a, s=sz, axes=(0, 1))
    Sf_u, Sd_u, Sb_u = spec(ip), spec(idf), spec(ibr)

    def conv(S, Kf):
        full = sp_fft.irfft2(S * (Kf[..., None] if S.ndim == 3 else Kf), s=sz, axes=(0, 1))
        return full[K - 1:K - 1 + H, K - 1:K - 1 + W]

    odd_kw = {"box_parity": box_parity} if box_parity != "legacy" else {}
    basis = cv._radial_basis_weights(kw["radial_frac_map"], kw["r_centers"])
    wedge = kw["wedge_idx"]
    nr = basis.shape[0]
    out = np.zeros((H, W, 3))
    out_b = np.zeros((H, W, 3))
    for d in range(kw["slab_w"].shape[0]):
        sw = kw["slab_w"][d]
        if float(sw.max()) < cv._EMPTY_SKIP_THRESH:
            continue
        masked = d >= 1
        if masked:
            t = np.clip((dsrc_p / Dn[d] - _halo.MASK_LO) / _halo.MASK_WIDTH, 0, 1)
            M = t * t * (3 - 2 * t)
            Sf_m, Sd_m, Sb_m = spec(ip * M[..., None]), spec(idf * M[..., None]), spec(ibr * M[..., None])
            S_M = sp_fft.rfft2(M, s=sz)
        acc_u = np.zeros((H, W, 3))
        accb_u = np.zeros((H, W, 3))
        acc_m = np.zeros((H, W, 3))
        accb_m = np.zeros((H, W, 3))
        acc_c = np.zeros((H, W))
        wsum = np.zeros((H, W), np.float32)
        for ri in range(nr):
            if basis[ri].max() < 0.01:
                continue
            kb = cv._build_basis_kernel(ri, d, True, kw["defocus_ratios"], kw["kernels"],
                                        kw["kH"], kw["kW"], kw["pix_scale"], K, **odd_kw)
            if cv._basis_is_delta(kw["kernels"], ri, d, kb, box_parity):
                w = basis[ri].astype(np.float32)
                wsum += w
                Kf = sp_fft.rfft2(kb.astype(np.float64), s=sz)
                acc_u += conv(Sf_u, Kf) * w[..., None]
                if masked:
                    acc_m += conv(Sf_m, Kf) * w[..., None]
                    acc_c += conv(S_M, Kf) * w
                continue
            for a in range(cv.N_ANG):
                w = ts.wedge_weight(basis[ri], wedge, a)
                if w.max() < 0.01:
                    continue
                wsum += w
                th = (a + 0.5) * (2 * np.pi / cv.N_ANG) - np.pi
                rot = cv.ndimage_rotate(kb, -(th * 180.0 / np.pi + 90.0), reshape=False, order=1)
                rot = np.maximum(rot, 0.0)
                rot /= rot.sum() + 1e-12
                rb = cv._bright_stamp(rot, kw["bright_stamp_gain"])
                Kf = sp_fft.rfft2(rot.astype(np.float64), s=sz)
                Kb = sp_fft.rfft2(np.asarray(rb, np.float64), s=sz)
                acc_u += conv(Sd_u, Kf) * w[..., None]
                accb_u += conv(Sb_u, Kb) * w[..., None]
                if masked:
                    acc_m += conv(Sd_m, Kf) * w[..., None]
                    accb_m += conv(Sb_m, Kb) * w[..., None]
                    acc_c += conv(S_M, Kf) * w
        ws = np.maximum(wsum, 1e-8).astype(np.float64)
        u = acc_u / ws[..., None]
        ub = accb_u / ws[..., None]
        if masked:
            cov = acc_c / ws
            r = np.clip((cov - _halo.COV_RAMP_LO) / _halo.COV_RAMP_WIDTH, 0, 1)[..., None]
            o = acc_m / ws[..., None] / np.maximum(cov, _halo.COV_FLOOR)[..., None]
            ob = accb_m / ws[..., None]
            o = r * o + (1 - r) * u
            ob = r * ob + (1 - r) * ub
        else:
            o, ob = u, ub
        al = sw.astype(np.float64)[..., None]
        out += o * al
        out_b += ob * al
    return out, out_b


def _halo_source_hash():
    h = hashlib.sha256(s37._source_hash().encode())
    from summicron.render import _engine_tiled, _halo
    for m in (_halo, _engine_tiled):
        h.update(Path(m.__file__).read_bytes())
    return h.hexdigest()


def masked_truth_total(kw, od, *, masked=True):
    """Cached float64 truth (diffuse + bright) of the back gather, H-a masked or unmasked ("off")."""
    key = [kw["img_padded"], kw["slab_w"], kw["kernels"], kw["radial_frac_map"], kw["r_centers"],
           kw["wedge_idx"], int(kw["scaled_ksize"]), float(kw["pix_scale"]),
           repr(kw["bright_stamp_gain"]), kw["img_bright_padded"], np.asarray(od, np.float64),
           masked, _halo_source_hash()]

    def go():
        if masked:
            td, tb = masked_truth(kw, od)
        else:
            td, tb = s37.truth_gather_s37(kw, box_parity="odd")
        return (td + tb)
    return _cached("mtruth", key, go)


def stress_ratio_gather(lens, im, depth, *, engines=("tiled",)):
    """The s33 stress ratio at gather level: for halo on (masked truth) and off (unmasked truth),
    ``{halo: {engine: {region: (ref_err, eng_err, ratio)}}}`` with err = (max e, p99.9 e) vs the
    float64 truth, full frame and the radial_frac > 0.8 annulus."""
    from tests.fixtures import tolerance as tol
    T = tensor(lens)
    od = np.asarray(T["object_distances_m"])
    kw = s37.gather_kw(np.ascontiguousarray(im, np.float32), np.ascontiguousarray(depth, np.float32),
                       tensor=T, K=67, ps=s37.PS_2048, gain=2.0, thresh=1.0)
    out = {}
    for halo in ("on", "off"):
        extra = {"src_mask": od} if halo == "on" else {}
        truth = masked_truth_total(kw, od, masked=halo == "on")
        ref5, _ = s37.run_engine_gather("reference", kw, **extra)
        R = (ref5[0] + ref5[1]).astype(np.float32)
        h, w = truth.shape[:2]
        out[halo] = {}
        for eng in engines:
            g5, _ = s37.run_engine_gather(eng, kw, **extra)
            G_ = (g5[0] + g5[1]).astype(np.float32)
            rows = {}
            for reg, m in (("full", None), ("edge", tol.annulus_mask(h, w))):
                r = s37._err(R, truth, m)
                g = s37._err(G_, truth, m)
                rows[reg] = (r, g, tuple(g[i] / max(r[i], 1e-9) for i in (0, 1)))
            out[halo][eng] = rows
    return out
