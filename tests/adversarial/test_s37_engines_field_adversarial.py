"""s37 Tier C adversarial (FIELD lens): the tiled and gpu engines keep field
dependence on the v3 grid with ``back_blend="tent"`` and ``box_parity="odd"``.

locked-spec-s37-engines.md §1 ("Same kernel bank", "Field dependence"), §5
lens "field". The C2/C3 proof files compare engine and reference bank
HASHES; both sides build through the same ``_build_basis_kernel`` /
``slab_bank`` lines, so a defect shared by both would hash equal, and they
only require "at least 8 nodes" per block. This file attacks what that
comparison cannot see:

1. **Bank vs the reference AND vs an independent source, with
   completeness.** Every kernel an engine transforms (spy on
   ``_kernel_spectra`` / ``_gpu_kernel_spectra``; the node from the label
   ``d`` on the back block, from the front call's ``j`` on the front block)
   equals, per (block, signed node, radial bin, wedge | delta, stamp):
   (a) the reference's kernel CAPTURED from the reference path (spies on
   ``_build_basis_kernel``, ``_apply_kernel``, ``ndimage_rotate`` and
   ``_bright_stamp``), sha256 equal; and (b) the test's own expectation from
   the SOURCE tensor slice: the Q-C1 ``trans`` rule (written here with
   ``map_coordinates``) at an even zoomed side, the legacy zoom
   (``front_expect.scaled_kernel``) at an odd one, then
   ``front_expect.rotate_renorm`` and the L1 stamp. Every back node 0..10,
   every front row 0..12, all 12 bins and all 8 wedges are reached; the
   bank shas of neighbouring nodes, bins and wedges all differ.
2. **Physical direction on ENGINE output.** Comets stored OUTWARD
   (``ray_kernel.OUTWARD_ROW_SIGN``) on both blocks render outward in the
   reference, tiled and gpu at the 8 wedge centres and at the 4 corners
   (radial_frac 0.88), with the elongation radial; the engine's centroid
   and second moments equal the reference's; the 0.5.2 ceilings hold full
   frame and annulus. Back node, back tent midpoint, front node, front tent
   midpoint.
3. **Near-delta traced kernels** (the lens 50 front +0.1 D r4-r6 shape at
   2048, where the front side 243 -> 87 is ODD: a non-strict kernel whose
   zoomed peak holds more than half its mass) are a delta unit under the
   legacy box (control, at the odd scale: at an even side the legacy -0.5 px
   tail splits the peak to about 0.25, so the legacy trap exists only at
   odd Z) and take 8 wedges and the bright stamp under odd at both scales,
   on both engines, as in the reference.
5. **Tile seams.** At the default N the frame is one tile; a small-tile
   variant (T = 36, seams through the optical centre) repeats the shape and
   orientation check.
4. **Planted mutants FAIL** (so 1-3 are not blind): corner bins mirrored, a
   neighbouring node re-used, two bins swapped, the wedge index shifted,
   the outer ring zeroed (crop), a smoothed kernel, the rot_deg sign
   flipped, the odd box ignored, and a dropped wedge / bin / node; each is
   planted on the ENGINE side only.

Hand-built schema-2.0 dicts with the R1 back node literals and a
``signed.back_diopters`` entry (the v3 grid, the v3 knees). Frame 145 x 217
at pix_scale 0.5 (back 33 -> Z 16, front 49 -> Z 24: both EVEN) and at
0.4597 (Z 15 / 23: both ODD). Nothing under ``runs/``. gpu legs are marked
``gpu`` and skip where mlx is absent (a failure with
``ISUMMICRON_REQUIRE_GPU=1``). Engine-vs-reference comparisons of pixels are
tolerances (``tests/fixtures/tolerance.py``); kernel bytes are compared
directly because the spatial bank is built on the CPU by ``ts.slab_bank``
for both engines (never bit-identity of FFT output).
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import os
import warnings

import numpy as np
import pytest
from scipy import ndimage

from summicron.psf_model import ray_kernel as rk
from summicron.render import convolve
from summicron.render import _engine_tiled as eng_mod
from summicron.render import _tile_schedule as ts
from tests.fixtures import front_expect as fx
from tests.fixtures import tolerance

FOCUS = 0.7
R, D = 12, 11
N_ANG = fx.N_ANG
OUT = rk.OUTWARD_ROW_SIGN
BACK_DD = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2,
                    1.0 / FOCUS - 1.0 / 20.0])                 # R1 literals
FRONT_DD = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0])
V3_OD = np.concatenate(([FOCUS], 1.0 / (1.0 / FOCUS - BACK_DD)))
F = len(FRONT_DD)
BOX_B, BOX_F = 33, 49
H, W = 145, 217                      # non-square, odd
GAIN = 2.0
OPTS = dict(bright_thresh=0.5, bright_stamp_gain=GAIN, hdr_source="none")
NEW = dict(back_blend="tent", box_parity="odd")
# corpus_ref_long_edge per scale: "even" -> ps 0.5 (Z 16 / 24),
# "odd" -> ps 217/472 = 0.4597 (Z 15 / 23).
SCALES = {"even": 434, "odd": 472}
NEAR_BINS = (4, 5, 6)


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


def _engine_ready(engine):
    if engine == "gpu":
        _need_gpu()


def _tier(engine):
    return {"tiled": "B", "gpu": "C"}[engine]


ENGINES = [pytest.param("tiled", id="tiled"),
           pytest.param("gpu", id="gpu", marks=pytest.mark.gpu)]


def _sha(a):
    a = np.ascontiguousarray(np.asarray(a, dtype=np.float32))
    return hashlib.sha256(a.tobytes() + str(a.shape).encode()).hexdigest()


# ---------------------------------------------------------------------------
# hand-built v3-grid tensor: outward comets, distinct per (block, r, node)
# ---------------------------------------------------------------------------

def _comet(n, r, k):
    """Core + lobe stored OUTWARD (row c + OUT * L) + a faint ring near the
    box edge holding 2 % of the mass (the tail a crop would lose). Every
    parameter depends on (r, k), so no two slices are equal."""
    c = n // 2
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64) - c
    L = (4.0 + (k % 4) + 0.7 * (r % 3)) * (n / 33.0)
    s1 = 1.2 + 0.05 * k + 0.02 * r
    s2 = 1.5 + 0.04 * r + 0.03 * k
    body = (np.exp(-(yy ** 2 + xx ** 2) / (2 * s1 * s1))
            + 0.8 * np.exp(-((yy - OUT * L) ** 2 + xx ** 2) / (2 * s2 * s2)))
    body /= body.sum()
    ring = np.exp(-((np.hypot(yy, xx) - (c - 3)) ** 2) / (2 * 0.7 ** 2))
    ring /= ring.sum()
    k2 = 0.98 * body + 0.02 * ring
    return k2 / k2.sum()


def _near_delta(n, r):
    """A traced near-focus core (lens 50 front +0.1 D r4-r6 at 2048 shape):
    a sub-pixel Gaussian with a small outward shoulder. Not a strict delta,
    but its zoomed peak holds more than half the mass (asserted)."""
    c = n // 2
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64) - c
    g = np.exp(-(yy ** 2 + xx ** 2) / (2 * (0.92 + 0.04 * (r - 4)) ** 2))
    g += 0.04 * np.exp(-((yy - OUT * 2.0) ** 2 + xx ** 2) / (2 * 0.6 ** 2))
    return g / g.sum()


_TENSORS: dict = {}


def _tensor(scale="even", near=False):
    key = (scale, near)
    if key not in _TENSORS:
        kb = np.zeros((R, D, BOX_B, BOX_B))
        kb[:, 0, BOX_B // 2, BOX_B // 2] = 1.0
        kf = np.zeros((R, F, BOX_F, BOX_F))
        for r in range(R):
            for d in range(1, D):
                kb[r, d] = _comet(BOX_B, r, d)
            for j in range(F):
                kf[r, j] = _comet(BOX_F, r, j + 11)
        if near:
            for r in NEAR_BINS:
                kf[r, 0] = _near_delta(BOX_F, r)
        ratios = np.linspace(0.0, 1.0, D)
        _TENSORS[key] = {
            "kernels": kb.astype(np.float32),
            "radial_edges": np.linspace(0.0, 1.0, R + 1),
            "defocus_ratios": ratios,
            "object_distances_m": V3_OD.copy(),
            "corpus_ref_long_edge": np.int64(SCALES[scale]),
            "focus_distance_m": np.array(FOCUS),
            "schema_version": "2.0",
            "front": {
                "kernels": kf.astype(np.float32),
                "signed_diopters": FRONT_DD.copy(),
                "object_distances_m": 1.0 / (1.0 / FOCUS + FRONT_DD),
                "labels": rk.front_labels_from_back_curve(V3_OD, ratios, FOCUS, FRONT_DD),
                "box": BOX_F,
            },
            "signed": {"back_diopters": BACK_DD.copy(), "focus_index": 10},
        }
    return _TENSORS[key]


def _ps(scale):
    return max(H, W) / SCALES[scale]


def _K(box, ps):
    return max(3, int(round(box * ps)) | 1)


# ---------------------------------------------------------------------------
# independent expectation from the SOURCE slice
# ---------------------------------------------------------------------------

def _trans(k2d, ps):
    """Q-C1 ``trans`` (R7), written from the spec: the even zoomed side Z
    becomes K = Z + 1 through ONE centre-aligned cubic resample with scale
    s = (Z - 1) / (n - 1); then clip at 0 and L1 renorm."""
    k = np.asarray(k2d, dtype=np.float32)
    n = k.shape[0]
    Z = int(round(n * ps))
    Ks = Z + 1
    s = (Z - 1) / (n - 1)
    ci, co = (n - 1) / 2.0, (Ks - 1) / 2.0
    o = np.arange(Ks, dtype=np.float64)
    src = ci + (o - co) / s
    yy, xx = np.meshgrid(src, src, indexing="ij")
    out = ndimage.map_coordinates(k, [yy, xx], order=3, mode="constant",
                                  cval=0.0).astype(np.float32)
    out = np.maximum(out, 0.0)
    return (out / out.sum()).astype(np.float32)


def _zoomed(k2d, box, ps):
    """The node's zoomed base kernel by the box rule: strict delta -> the
    centred delta; even Z -> ``_trans``; odd Z -> the legacy tail."""
    K = _K(box, ps)
    k = np.asarray(k2d, dtype=np.float32)
    nz = np.argwhere(k != 0)
    if len(nz) == 1 and tuple(nz[0]) == (box // 2, box // 2):
        d = np.zeros((K, K), dtype=np.float32)
        d[K // 2, K // 2] = 1.0
        return d
    if int(round(box * ps)) % 2 == 0:
        return _trans(k, ps)
    return fx.scaled_kernel(k, K, ps, box)


_EXP: dict = {}


def _expected(tensor, scale, block, node, ri, a, stamp):
    """Expected engine kernel for (block, signed node, ri, a | 'delta')."""
    key = (id(tensor), block, node, ri, a)
    if key not in _EXP:
        ps = _ps(scale)
        if block == "back":
            src, box = tensor["kernels"][ri, node], BOX_B
        else:
            box = BOX_F
            if node == 0:
                src = np.zeros((box, box), np.float32)
                src[box // 2, box // 2] = 1.0
            else:
                src = tensor["front"]["kernels"][ri, node - 1]
        z = _zoomed(src, box, ps)
        _EXP[key] = z if a == "delta" else fx.rotate_renorm(z, a).astype(np.float32)
    e = _EXP[key]
    return e * np.float32(GAIN) if stamp == "bright" else e


def _kernel_problems(rec, tensor, scale):
    """Every engine kernel that differs from the independent expectation."""
    probs = []
    for (block, node, ri, a, stamp), arr in rec.items():
        exp = _expected(tensor, scale, block, node, ri, a, stamp)
        if arr.shape != exp.shape:
            probs.append(("shape", block, node, ri, a, stamp, arr.shape, exp.shape))
            continue
        if not np.allclose(arr, exp, rtol=1e-5, atol=1e-7):
            probs.append(("kernel", block, node, ri, a, stamp,
                          float(np.abs(arr - exp).max())))
    return probs


# ---------------------------------------------------------------------------
# rendering and capture
# ---------------------------------------------------------------------------

def _render(engine, tensor, img, depth, **kw):
    opts = {**OPTS, **NEW, **kw}
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        u8, lin = convolve.render(
            img, tensor, depth_m=depth, front_focus=True,
            front_mask=depth < np.float32(FOCUS - 1e-9), engine=engine, **opts)
    lin32 = np.asarray(lin)
    u8 = np.asarray(u8) if u8 is not None else tolerance.to_u8(lin32)
    return dict(u8=u8, lin32=lin32, lin=lin32.astype(np.float64))


def _capture_engine(engine, tensor, img, depth, *, mutate=None, rot_hook=None, **kw):
    """One engine render; returns (render, rec, problems): ``rec`` maps
    (block, node, ri, a | 'delta', 'diffuse' | 'bright') -> the transformed
    kernel array. ``mutate(d, kw, real)`` replaces ``ts.slab_bank`` (engine
    side only); ``rot_hook`` replaces ``ndimage_rotate`` during the ENGINE
    render only (the reference renders separately)."""
    import importlib
    if engine == "tiled":
        mod, call_name, spec_name = eng_mod, "tiled_front_call", "_kernel_spectra"
    else:
        mod = importlib.import_module("summicron.render._engine_gpu")
        call_name, spec_name = "gpu_front_call", "_gpu_kernel_spectra"
    real_call, real_spec = getattr(mod, call_name), getattr(mod, spec_name)
    real_bank, real_rot = ts.slab_bank, convolve.ndimage_rotate
    K_b = _K(BOX_B, max(H, W) / int(tensor["corpus_ref_long_edge"]))
    cur = [None]
    rec, probs = {}, []

    def spec_spy(arrays, n, labels=None, *a, **k):
        if labels is not None:
            for arr, lab in zip(arrays, labels):
                d, ri, aa, stamp = lab
                if cur[0] is None:
                    block, node = "back", int(d)
                    if arr.shape != (K_b, K_b):
                        probs.append(("non-back kernel outside a front call", lab, arr.shape))
                else:
                    block, node = "front", int(cur[0])
                    if int(d) != 0:
                        probs.append(("front view slab index != 0", lab))
                key = (block, node, int(ri), aa, stamp)
                a32 = np.array(arr, dtype=np.float32, copy=True)
                if key in rec and _sha(rec[key]) != _sha(a32):
                    probs.append(("two kernels for one unit", key))
                rec[key] = a32
        return real_spec(arrays, n, labels, *a, **k)

    def call_spy(**ckw):
        cur[0] = int(ckw["j"])
        try:
            return real_call(**ckw)
        finally:
            cur[0] = None

    def bank_spy(d, **bkw):
        return mutate(d, bkw, real_bank)

    setattr(mod, spec_name, spec_spy)
    setattr(mod, call_name, call_spy)
    if mutate is not None:
        ts.slab_bank = bank_spy
    if rot_hook is not None:
        convolve.ndimage_rotate = rot_hook(real_rot)
    try:
        res = _render(engine, tensor, img, depth, **kw)
    finally:
        setattr(mod, spec_name, real_spec)
        setattr(mod, call_name, real_call)
        ts.slab_bank = real_bank
        convolve.ndimage_rotate = real_rot
    return res, rec, probs


def _capture_reference(tensor, img, depth, **kw):
    """Reference render with the kernel pipeline spied on its OWN path."""
    rec = {}
    cur = {}
    real_b, real_a = convolve._build_basis_kernel, convolve._apply_kernel
    real_r, real_s = convolve.ndimage_rotate, convolve._bright_stamp
    rots = set()

    def b(*a, **k):
        cur.update(ri=int(a[0]), node=int(a[1]),
                   block="back" if a[4].shape[-1] == BOX_B else "front")
        return real_b(*a, **k)

    def ap(kernel_base, *a, delta_flag=None, **k):
        flag = (bool(delta_flag) if delta_flag is not None
                else bool(kernel_base.max() > 0.5 * kernel_base.sum()))
        if flag:
            rec[(cur["block"], cur["node"], cur["ri"], "delta", "diffuse")] = \
                np.array(kernel_base, dtype=np.float32, copy=True)
        return real_a(kernel_base, *a, delta_flag=delta_flag, **k)

    def rot(x, rot_deg, *a, **k):
        rots.add(round(float(rot_deg), 9))
        cur["a"] = int(round((-rot_deg - 90.0) / 45.0 + N_ANG / 2 - 0.5))
        return real_r(x, rot_deg, *a, **k)

    def stamp(rotated, gain):
        out = real_s(rotated, gain)
        base = (cur["block"], cur["node"], cur["ri"], cur["a"])
        rec[base + ("diffuse",)] = np.array(rotated, dtype=np.float32, copy=True)
        rec[base + ("bright",)] = np.array(out, dtype=np.float32, copy=True)
        return out

    convolve._build_basis_kernel, convolve._apply_kernel = b, ap
    convolve.ndimage_rotate, convolve._bright_stamp = rot, stamp
    try:
        res = _render("reference", tensor, img, depth, **kw)
    finally:
        convolve._build_basis_kernel, convolve._apply_kernel = real_b, real_a
        convolve.ndimage_rotate, convolve._bright_stamp = real_r, real_s
    return res, rec, rots


# ---------------------------------------------------------------------------
# scenes
# ---------------------------------------------------------------------------

CY, CX = (H - 1) / 2.0, (W - 1) / 2.0
MAXR = float(np.hypot(CY, CX))
DIAG = float(np.arctan2(CY, CX))


def _z(s):
    """Depth of a signed diopter offset ``s`` (front positive)."""
    return 1.0 / (1.0 / FOCUS + s)


def _light_at(rf, th):
    return (int(round(CY + rf * MAXR * np.sin(th))),
            int(round(CX + rf * MAXR * np.cos(th))))


def _wedge_centre(a):
    return (a + 0.5) * (2 * np.pi / N_ANG) - np.pi


def _field_lights(corner_rf=0.88):
    pts = [(_light_at(0.5, _wedge_centre(a)), "wedge") for a in range(N_ANG)]
    for th in (DIAG, np.pi - DIAG, -DIAG, -np.pi + DIAG):
        pts.append((_light_at(corner_rf, th), "corner"))
    return pts


def field_scene(s):
    """Whole frame at one signed offset ``s``, black with 1-px unit lights:
    the gather reduces to the rotated kernel of the node(s) at ``s``."""
    lights = _field_lights()
    img = np.zeros((H, W, 3), dtype=np.float32)
    for (y, x), _k in lights:
        img[y, x] = 1.0
    depth = np.full((H, W), _z(s), dtype=np.float32)
    return img, depth, lights


def scramble_scene(seed=97):
    """Per-pixel scrambled signed offsets over the whole v3 range (back cap
    to the last front node): every back node 0..10 and every front row
    0..12 owns pixels in every (bin, wedge) cell; a random image keeps the
    bright pass live everywhere."""
    rng = np.random.default_rng(seed)
    s = rng.uniform(-float(BACK_DD[-1]) + 1e-3, float(FRONT_DD[-1]) - 1e-3, size=(H, W))
    depth = _z(s).astype(np.float32)
    img = rng.uniform(0.0, 1.0, size=(H, W, 3)).astype(np.float32)
    return img, depth


# ---------------------------------------------------------------------------
# measurements (independent of the renderer)
# ---------------------------------------------------------------------------

def _moments(lum, y, x, win=12):
    y0, y1 = max(0, y - win), min(H, y + win + 1)
    x0, x1 = max(0, x - win), min(W, x + win + 1)
    s = np.clip(lum[y0:y1, x0:x1], 0.0, None)
    e = float(s.sum())
    assert e > 0.0, (y, x)
    ys, xs = np.indices(s.shape)
    ys = ys + y0 - y
    xs = xs + x0 - x
    dy = float((s * ys).sum() / e)
    dx = float((s * xs).sum() / e)
    cyy = float((s * (ys - dy) ** 2).sum() / e)
    cxx = float((s * (xs - dx) ** 2).sum() / e)
    cxy = float((s * (ys - dy) * (xs - dx)).sum() / e)
    return np.array([dx, dy]), np.array([[cxx, cxy], [cxy, cyy]])


def _measure(lin, lights):
    lum = lin.mean(axis=2)
    out = []
    for (y, x), kind in lights:
        v, cov = _moments(lum, y, x)
        u = np.array([x - CX, y - CY], dtype=np.float64)
        u /= np.linalg.norm(u)
        n = float(np.linalg.norm(v))
        ev, evec = np.linalg.eigh(cov)
        out.append(dict(kind=kind, yx=(y, x), v=v, cov=cov, n=n,
                        cos=float(v @ u / n) if n > 0 else 0.0,
                        major_cos=abs(float(evec[:, 1] @ u))))
    return out


def _kernel_centroid(k):
    k = np.clip(np.asarray(k, dtype=np.float64), 0, None)
    c = (k.shape[0] - 1) / 2.0
    ys, xs = np.indices(k.shape)
    e = k.sum()
    return np.array([(k * (xs - c)).sum() / e, (k * (ys - c)).sum() / e])


# ---------------------------------------------------------------------------
# FAST: the synthetic geometry is what this file claims
# ---------------------------------------------------------------------------

def test_scales_exercise_even_and_odd_zoomed_sides_on_both_blocks():
    """ps 0.5: back 33 -> Z 16, front 49 -> Z 24 (even, the odd rule acts);
    ps 0.4597: Z 15 / 23 (odd, the legacy tail)."""
    for scale, par in (("even", 0), ("odd", 1)):
        ps = _ps(scale)
        assert ps < 0.95
        for box in (BOX_B, BOX_F):
            Z = int(round(box * ps))
            assert Z % 2 == par, (scale, box, Z)
            K = _K(box, ps)
            assert K == (Z + 1 if par == 0 else Z)
    t = _tensor("even")
    assert t["signed"]["back_diopters"].tolist() == BACK_DD.tolist()
    np.testing.assert_allclose(1.0 / FOCUS - 1.0 / t["object_distances_m"][1:], BACK_DD,
                               rtol=0, atol=1e-12)


def test_tensor_slices_are_distinct_outward_and_carry_a_tail():
    t = _tensor("even")
    for block, kk in (("back", t["kernels"][:, 1:]), ("front", t["front"]["kernels"])):
        shas = {_sha(kk[r, k]) for r in range(R) for k in range(kk.shape[1])}
        assert len(shas) == R * kk.shape[1], block
        for r in range(R):
            for k in range(kk.shape[1]):
                c = _kernel_centroid(kk[r, k])
                # outward = row c + OUT * L  (rows are the meridian)
                assert np.sign(c[1]) == np.sign(OUT) and abs(c[0]) < 1e-6, (block, r, k)
                n = kk.shape[-1]
                yy, xx = np.mgrid[0:n, 0:n] - n // 2
                assert kk[r, k][np.hypot(yy, xx) > n // 2 - 5].sum() > 0.01


def _direct_bank(scale, *, mutate=None, rot_hook=None):
    """``ts.slab_bank`` on the v3 tensor under odd, called as the engines
    call it: back node d as slab d, front row j as a one-row view of kf_all
    with ``bank_node=j``. ``mutate(d, kw, real)`` / ``rot_hook`` plant a
    defect (fast non-vacuity of the checks)."""
    t = _tensor(scale)
    ps = _ps(scale)
    rec = {}
    flags = np.ones((R, N_ANG + 1), dtype=bool)
    gri, gria = np.ones(R), np.ones((R, N_ANG))
    kf_all = np.zeros((R, F + 1, BOX_F, BOX_F), np.float32)
    kf_all[:, 1:] = t["front"]["kernels"]
    kf_all[:, 0] = convolve._make_delta(BOX_F)
    jobs = [("back", d, d, t["kernels"], BOX_B, None) for d in range(D)]
    jobs += [("front", j, 0, kf_all[:, j:j + 1], BOX_F, j) for j in range(F + 1)]
    real_rot = convolve.ndimage_rotate
    if rot_hook is not None:
        convolve.ndimage_rotate = rot_hook(real_rot)
    try:
        for block, node, d, kern, box, bn in jobs:
            kw = dict(nr=R, kernels=kern, defocus_ratios=t["defocus_ratios"],
                      kH=box, kW=box, pix_scale=ps, scaled_ksize=_K(box, ps),
                      bright_stamp_gain=GAIN, gmax_ri=gri, gmax_ria=gria,
                      bank_flags=flags, box_parity="odd")
            if bn is not None:
                kw["bank_node"] = bn
            units = (ts.slab_bank(d, **kw) if mutate is None
                     else mutate(d, kw, ts.slab_bank))
            for u in units:
                if u.a is None:
                    rec[(block, node, u.ri, "delta", "diffuse")] = u.kernel
                else:
                    rec[(block, node, u.ri, u.a, "diffuse")] = u.kernel
                    rec[(block, node, u.ri, u.a, "bright")] = u.kernel_bright
    finally:
        convolve.ndimage_rotate = real_rot
    return t, rec


@pytest.mark.parametrize("scale", ["even", "odd"])
def test_slab_bank_odd_matches_independent_source_every_node_bin_wedge(scale):
    """Direct ``ts.slab_bank`` on the v3 tensor under odd: every back node
    0..10 (``d``) and every front row 0..12 (one-row view + ``bank_node=j``,
    as the front calls do) gives the independent expected kernel for all
    12 bins and 8 wedges, and both stamps."""
    t, rec = _direct_bank(scale)
    probs = _kernel_problems(rec, t, scale)
    assert not probs, f"{len(probs)} problems, first {probs[:6]}"
    _assert_complete(rec)
    _assert_distinct(rec)
    _assert_bank_orientation(rec)


def _frame_cells():
    """Independent (bin, wedge) cells of the 145 x 217 frame: the two-tap
    linear radial bracket on the edge-midpoint r-centres (quirk kept),
    end-clamped, times the wedge mask; a cell exists when its weight
    reaches 0.01 somewhere (the reproduced global skip). The top / bottom
    wedges never reach the last bins in a landscape frame."""
    radial, wedge, _mr = fx.radial_and_wedge(H, W)
    rc = np.asarray(fx.r_centers(np.linspace(0.0, 1.0, R + 1)), dtype=np.float32)
    lo = np.clip(np.searchsorted(rc, radial, side="right") - 1, 0, R - 2)
    t = np.clip((radial - rc[lo]) / (rc[lo + 1] - rc[lo]), 0.0, 1.0)
    cells = set()
    for ri in range(R):
        b = np.where(lo == ri, 1.0 - t, 0.0) + np.where(lo + 1 == ri, t, 0.0)
        for a in range(N_ANG):
            if float((b * (wedge == a)).max()) >= 0.01:
                cells.add((ri, a))
    return cells


def test_frame_cells_model_matches_the_product_geometry():
    """The independent cell set equals the renderer's own (bin, wedge)
    weight maps at the 0.01 skip (so completeness is judged on the frame's
    real cells, not loosened)."""
    cells = _frame_cells()
    assert len(cells) < R * N_ANG and {ri for ri, _a in cells} == set(range(R))
    radial, wedge, _mr = fx.radial_and_wedge(H, W)
    rb = convolve._radial_basis_weights(
        radial, fx.r_centers(np.linspace(0.0, 1.0, R + 1)))
    prod = {(ri, a) for ri in range(R) for a in range(N_ANG)
            if float((rb[ri] * (wedge == a)).max()) >= 0.01}
    assert prod == cells, sorted(prod ^ cells)


def _assert_complete(rec, cells=None):
    back = {k[1] for k in rec if k[0] == "back"}
    front = {k[1] for k in rec if k[0] == "front"}
    assert back == set(range(D)), ("back nodes reached", sorted(back))
    assert front == set(range(F + 1)), ("front rows reached", sorted(front))
    for block, nodes in (("back", range(1, D)), ("front", range(1, F + 1))):
        for node in nodes:
            labs = {(k[2], k[3]) for k in rec
                    if k[0] == block and k[1] == node and k[4] == "diffuse"}
            assert {ri for ri, _a in labs} == set(range(R)), (block, node, "bins")
            assert {a for _ri, a in labs} == set(range(N_ANG)), (block, node, "wedges")
            full = (cells if cells is not None
                    else {(ri, a) for ri in range(R) for a in range(N_ANG)})
            assert labs == full, (block, node, "missing (bin, wedge) units",
                                  sorted(full - labs)[:8])
            assert all(a != "delta" for _ri, a in labs), (block, node, "delta unit at a traced node")
            labs_b = {(k[2], k[3]) for k in rec
                      if k[0] == block and k[1] == node and k[4] == "bright"}
            assert labs_b == labs, (block, node, "bright stamp set")
    for block in ("back", "front"):
        d0 = {(k[2], k[3]) for k in rec if k[0] == block and k[1] == 0}
        assert d0 and all(a == "delta" for _ri, a in d0), (block, "node 0 must be the delta unit")


def _assert_distinct(rec):
    """No re-use: a kernel's sha differs from its neighbouring node's, bin's
    and wedge's (same block, same stamp)."""
    sh = {k: _sha(v) for k, v in rec.items() if k[3] != "delta" and k[4] == "diffuse"}
    for (block, node, ri, a, st), s in sh.items():
        for nb in ((block, node + 1, ri, a, st), (block, node, ri + 1, a, st),
                   (block, node, ri, (a + 1) % N_ANG, st)):
            if nb in sh:
                assert sh[nb] != s, ("re-used kernel", (block, node, ri, a), nb)


def _assert_bank_orientation(rec, min_cos=0.95):
    """Physics anchor (independent of rot_deg's formula): an outward-stored
    comet rotated for wedge a points along the wedge's centre direction
    (x right, y down), i.e. rot_deg = -(theta_a + 90 deg) semantics."""
    for (block, node, ri, a, st), k in rec.items():
        if a == "delta" or st != "diffuse":
            continue
        v = _kernel_centroid(k)
        th = _wedge_centre(a)
        u = np.array([np.cos(th), np.sin(th)])
        c = float(v @ u / max(np.linalg.norm(v), 1e-12))
        assert c > min_cos, ("kernel not outward for its wedge", block, node, ri, a, c)


# ---------------------------------------------------------------------------
# FAST: whole-render bank capture, engine vs reference vs the source
# ---------------------------------------------------------------------------

_BANK_CACHE: dict = {}


def _bank_run(engine, scale):
    key = (engine, scale)
    if key not in _BANK_CACHE:
        t = _tensor(scale)
        img, depth = scramble_scene()
        ref, ref_rec, rots = _capture_reference(t, img, depth)
        got, rec, probs = _capture_engine(engine, t, img, depth)
        _BANK_CACHE[key] = dict(t=t, ref=ref, ref_rec=ref_rec, rots=rots,
                                got=got, rec=rec, probs=probs)
    return _BANK_CACHE[key]


@pytest.mark.slow
@pytest.mark.parametrize("scale", ["even", "odd"])
@pytest.mark.parametrize("engine", ENGINES)
def test_engine_bank_equals_reference_and_source_per_signed_node_bin_wedge(engine, scale):
    _engine_ready(engine)
    run = _bank_run(engine, scale)
    rec, ref_rec = run["rec"], run["ref_rec"]
    assert not run["probs"], run["probs"][:6]
    # (a) the reference used exactly the 8 rot_deg = -(theta_a + 90) values
    exp_rots = {round(fx.rot_deg_for_wedge(a), 9) for a in range(N_ANG)}
    assert run["rots"] == exp_rots, sorted(run["rots"])
    # (b) every engine unit is a reference unit with the same bytes
    for key, arr in rec.items():
        assert key in ref_rec, f"{engine} banks {key} that the reference never built"
        assert _sha(arr) == _sha(ref_rec[key]), ("bank bytes differ", key)
    # (c) ... and equals the independent expectation from the source slice
    probs = _kernel_problems(rec, run["t"], scale)
    assert not probs, f"{engine}: {len(probs)} problems, first {probs[:6]}"
    # (d) completeness: every signed node, every (bin, wedge) cell the frame
    # has, both stamps
    _assert_complete(rec, _frame_cells())
    _assert_distinct(rec)
    _assert_bank_orientation(rec)
    # (e) the pixels agree within the engine's ceilings, never by fallback
    res = tolerance.evaluate(run["ref"]["lin32"], run["got"]["lin32"], tier=_tier(engine),
                             ref8=run["ref"]["u8"], test8=run["got"]["u8"])
    assert res["ok"], f"{engine}/{scale}: {tolerance.summary(res)}"
    assert run["got"]["lin32"].tobytes() != run["ref"]["lin32"].tobytes()


# ---------------------------------------------------------------------------
# planted mutants on the engine side: the bank checks must catch each
# ---------------------------------------------------------------------------

def _mut_mirror_corner_bins(d, kw, real):
    units = real(d, **kw)
    for u in units:
        if u.bank and u.a is not None and u.ri >= R - 3:
            u.kernel = np.ascontiguousarray(u.kernel[::-1, :])
            u.kernel_bright = np.ascontiguousarray(u.kernel_bright[::-1, :])
    return units


def _mut_neighbour_node(d, kw, real):
    if kw.get("bank_node") is None and d >= 2:          # back block only
        return real(d - 1, **kw)
    return real(d, **kw)


def _mut_bin_swap(d, kw, real):
    k = np.array(kw["kernels"], copy=True)
    k[[R - 2, R - 1]] = k[[R - 1, R - 2]]
    return real(d, **{**kw, "kernels": k})


def _mut_wedge_shift(d, kw, real):
    units = real(d, **kw)
    by = {(u.ri, u.a): u for u in units if u.bank and u.a is not None}
    new = {}
    for (ri, a), u in by.items():
        nb = by.get((ri, (a + 1) % N_ANG))
        if nb is not None:
            new[(ri, a)] = (nb.kernel.copy(), nb.kernel_bright.copy())
    for key, (k, kb) in new.items():
        by[key].kernel, by[key].kernel_bright = k, kb
    return units


def _zero_ring(k, keep):
    K = k.shape[0]
    yy, xx = np.mgrid[0:K, 0:K] - K // 2
    out = np.where(np.hypot(yy, xx) <= keep, k, 0.0).astype(np.float32)
    return out / out.sum()


def _mut_crop(d, kw, real):
    units = real(d, **kw)
    for u in units:
        if u.bank and u.a is not None:
            keep = u.kernel.shape[0] // 2 - 2
            u.kernel = _zero_ring(u.kernel, keep)
            u.kernel_bright = u.kernel * np.float32(GAIN)
    return units


def _mut_smooth(d, kw, real):
    units = real(d, **kw)
    for u in units:
        if u.bank and u.a is not None:
            s = ndimage.gaussian_filter(u.kernel, 0.6).astype(np.float32)
            u.kernel = s / s.sum()
            u.kernel_bright = u.kernel * np.float32(GAIN)
    return units


def _mut_legacy_box(d, kw, real):
    """The engine ignores the odd box (an even zoomed side keeps the legacy
    -0.5 px tail, and is_delta the content test)."""
    return real(d, **{**kw, "box_parity": "legacy"})


MUTANTS = {
    "legacy_box": _mut_legacy_box,
    "mirror_corner_bins": _mut_mirror_corner_bins,
    "neighbour_node_reuse": _mut_neighbour_node,
    "bin_swap": _mut_bin_swap,
    "wedge_shift": _mut_wedge_shift,
    "crop_tail": _mut_crop,
    "smooth": _mut_smooth,
}


def _mut_drop_wedge(d, kw, real):
    return [u for u in real(d, **kw) if not (u.ri == 5 and u.a == 3)]


def _mut_drop_bin(d, kw, real):
    return [u for u in real(d, **kw) if u.ri != 7]


def _mut_drop_node(d, kw, real):
    if kw.get("bank_node") is None and d == 6:          # back node 6 never banked
        return []
    return real(d, **kw)


DROP_MUTANTS = {"drop_wedge": _mut_drop_wedge, "drop_bin": _mut_drop_bin,
                "drop_node": _mut_drop_node}

# the structural check each planted defect must trip (besides the source /
# reference comparison, which every content mutant must trip)
MUST_TRIP = {
    "mirror_corner_bins": "_assert_bank_orientation",
    "neighbour_node_reuse": "_assert_distinct",
    "wedge_shift": "_assert_bank_orientation",
    "rot_sign_flip": "_assert_bank_orientation",
    "drop_wedge": "_assert_complete",
    "drop_bin": "_assert_complete",
    "drop_node": "_assert_complete",
}


def _tripped(rec, cells=None):
    out = []
    for chk in (_assert_complete, _assert_distinct, _assert_bank_orientation):
        try:
            chk(rec, cells) if chk is _assert_complete else chk(rec)
        except AssertionError:
            out.append(chk.__name__)
    return out


def _flip_rot(real):
    def rot(x, rot_deg, *a, **k):
        return real(x, -rot_deg, *a, **k)
    return rot


@pytest.mark.slow
@pytest.mark.parametrize("name", list(MUTANTS) + ["rot_sign_flip"])
def test_planted_engine_mutant_is_caught_by_the_bank_checks(name):
    """Tiled engine with a planted bank defect on the even-Z scramble scene:
    the source / reference / completeness / orientation checks must FAIL."""
    t = _tensor("even")
    img, depth = scramble_scene()
    ref_rec = _bank_run_ref_only("even")
    if name == "rot_sign_flip":
        _res, rec, _p = _capture_engine("tiled", t, img, depth, rot_hook=_flip_rot)
    else:
        _res, rec, _p = _capture_engine("tiled", t, img, depth, mutate=MUTANTS[name])
    caught = []
    if _kernel_problems(rec, t, "even"):
        caught.append("source")
    if any(k not in ref_rec or _sha(v) != _sha(ref_rec[k]) for k, v in rec.items()):
        caught.append("reference")
    caught += _tripped(rec, _frame_cells())
    assert "source" in caught and "reference" in caught, (name, caught)
    if name in MUST_TRIP:
        assert MUST_TRIP[name] in caught, (name, caught)


@pytest.mark.parametrize("name", list(MUTANTS) + ["rot_sign_flip"] + list(DROP_MUTANTS))
def test_planted_mutant_on_the_direct_bank_is_caught(name):
    """Fast twin of the render-level mutant test: the same defects planted on
    the engines' bank builder fail the independent-source check (content
    mutants) and the structural check named in MUST_TRIP; a dropped wedge,
    bin or node fails the completeness check."""
    if name == "rot_sign_flip":
        t, rec = _direct_bank("even", rot_hook=_flip_rot)
    else:
        t, rec = _direct_bank("even", mutate={**MUTANTS, **DROP_MUTANTS}[name])
    tripped = _tripped(rec)
    if name not in DROP_MUTANTS:
        assert _kernel_problems(rec, t, "even"), name
    if name in MUST_TRIP:
        assert MUST_TRIP[name] in tripped, (name, tripped)


_REF_ONLY: dict = {}


def _bank_run_ref_only(scale):
    if scale not in _REF_ONLY:
        if ("tiled", scale) in _BANK_CACHE:
            _REF_ONLY[scale] = _BANK_CACHE[("tiled", scale)]["ref_rec"]
        else:
            img, depth = scramble_scene()
            _r, rec, _rots = _capture_reference(_tensor(scale), img, depth)
            _REF_ONLY[scale] = rec
    return _REF_ONLY[scale]


# ---------------------------------------------------------------------------
# corner lights keep their traced shape and orientation, front and back
# ---------------------------------------------------------------------------

# signed offsets: back node (0.4 D, node 4), back tent midpoint (0.7 D,
# between 0.6 and 0.8), front node (+0.6 D, row 5), front tent midpoint
# (+0.9 D, between 0.8 and 1.0).
FIELD_S = {"back_node": -0.4, "back_mid": -0.7, "front_node": 0.6, "front_mid": 0.9}
_FIELD_CACHE: dict = {}


def _field_pair(engine, where, scale="even", rot_hook=None):
    key = (engine, where, scale, rot_hook is not None)
    if key not in _FIELD_CACHE:
        t = _tensor(scale)
        img, depth, lights = field_scene(FIELD_S[where])
        rkey = ("reference", where, scale, False)
        if rkey not in _FIELD_CACHE:
            _FIELD_CACHE[rkey] = (_render("reference", t, img, depth), lights)
        ref = _FIELD_CACHE[rkey][0]
        if rot_hook is None:
            got = _render(engine, t, img, depth)
        else:
            got = _capture_engine(engine, t, img, depth, rot_hook=rot_hook)[0]
        _FIELD_CACHE[key] = (ref, got, lights)
    return _FIELD_CACHE[key]


def _field_problems(ref, got, lights, tier):
    probs = []
    res = tolerance.evaluate(ref["lin32"], got["lin32"], tier=tier,
                             ref8=ref["u8"], test8=got["u8"])
    if not res["ok"]:
        probs.append(("ceilings", tolerance.summary(res)))
    mr, mg = _measure(ref["lin"], lights), _measure(got["lin"], lights)
    for a_, b_ in zip(mr, mg):
        dv = float(np.abs(a_["v"] - b_["v"]).max())
        dc = float(np.abs(a_["cov"] - b_["cov"]).max())
        if dv > 1e-3:
            probs.append(("centroid", a_["kind"], a_["yx"], dv))
        if dc > 1e-3 * max(1.0, float(np.abs(a_["cov"]).max())):
            probs.append(("second moments", a_["kind"], a_["yx"], dc))
        if b_["cos"] < 0.9:
            probs.append(("not outward", a_["kind"], a_["yx"], b_["cos"]))
        if b_["major_cos"] < 0.9:
            probs.append(("elongation not radial", a_["kind"], a_["yx"], b_["major_cos"]))
    return probs, mr


# front_mid measured 2.9 s cold at load ~5 (reference + engine): slow-marked
# with margin for the CI budget; the other three are < 1.6 s.
@pytest.mark.parametrize("where", [
    pytest.param(w, marks=pytest.mark.slow) if w == "front_mid" else w for w in FIELD_S])
@pytest.mark.parametrize("engine", ENGINES)
def test_corner_and_wedge_lights_keep_traced_shape_and_orientation(engine, where):
    _engine_ready(engine)
    ref, got, lights = _field_pair(engine, where)
    probs, mr = _field_problems(ref, got, lights, _tier(engine))
    assert not probs, f"{engine}/{where}: {probs[:6]}"
    # the reference itself is outward with a real displacement (not a disc)
    for m in mr:
        assert m["cos"] > 0.9 and m["n"] > 0.5, (where, m["kind"], m["yx"], m["cos"], m["n"])
    # the field rotates: the 8 wedge-centre lights point in 8 directions
    # 45 deg apart (no single global kernel)
    ang = sorted(np.degrees(np.arctan2(m["v"][1], m["v"][0])) % 360
                 for m in _measure(got["lin"], lights) if m["kind"] == "wedge")
    steps = np.diff(ang + [ang[0] + 360])
    assert np.allclose(steps, 45.0, atol=3.0), steps
    assert got["lin32"].tobytes() != ref["lin32"].tobytes()


T_SMALL = 36          # CY = 72 = 2T, CX = 108 = 3T: tile seams through the centre


@contextlib.contextmanager
def _small_tiles(seen):
    """Test-only tile side N = K + T_SMALL - 1 for every engine gather (back,
    V2b, front): the frame is cut into many tiles whose seams run through the
    optical centre, i.e. along the 0 / 90 / 180 / 270 deg wedge borders."""
    real = ts.tile_n_for_ksize

    def small_n(K):
        seen.append(int(K))
        return int(K) + T_SMALL - 1

    ts.tile_n_for_ksize = small_n
    try:
        yield
    finally:
        ts.tile_n_for_ksize = real


@pytest.mark.parametrize("where", ["back_node", "front_node"])
@pytest.mark.parametrize("engine", ENGINES)
def test_small_tiles_keep_traced_shape_and_orientation(engine, where):
    """At the default N the 145 x 217 frame is ONE tile; a tile-local wedge or
    radial index would pass every check above. With T = 36 the frame is
    4 x 7 tiles (front and back blocks alike) and the lights must still
    match the reference (tolerance only, never tile size vs tile size)."""
    _engine_ready(engine)
    t = _tensor("even")
    img, depth, lights = field_scene(FIELD_S[where])
    ref = _field_pair(engine, where)[0]
    seen: list = []
    with _small_tiles(seen):
        got = _render(engine, t, img, depth)
    K_used = _K(BOX_B if where.startswith("back") else BOX_F, _ps("even"))
    assert K_used in seen, (seen, K_used)
    assert -(-H // T_SMALL) * -(-W // T_SMALL) >= 20
    probs, _ = _field_problems(ref, got, lights, _tier(engine))
    assert not probs, f"{engine}/{where} small tiles: {probs[:6]}"


def test_rot_sign_flip_mutant_fails_the_field_check():
    """Non-vacuity of the orientation check on rendered output."""
    ref, got, lights = _field_pair("tiled", "back_node", rot_hook=_flip_rot)
    probs, _ = _field_problems(ref, got, lights, "B")
    kinds = {p[0] for p in probs}
    assert "centroid" in kinds and "ceilings" in kinds, probs[:4]


# ---------------------------------------------------------------------------
# near-delta traced kernels take 8 wedges and the stamp under odd
# ---------------------------------------------------------------------------

def test_near_delta_control_is_a_delta_under_legacy_content_test():
    """The planted front +0.1 D kernel at r4-r6 is NOT a strict delta, but
    at an ODD zoomed side (the lens 50 front at 2048: 243 -> 87) its zoomed
    peak holds 0.6-0.95 of the mass, so the legacy content test calls it a
    delta (the trap R10.4 removes). Under the odd box at an EVEN side the
    trans resample keeps it point-like too (> 0.5)."""
    t = _tensor("odd", near=True)
    for scale, zoom in (("odd", "legacy"), ("even", "trans")):
        ps = _ps(scale)
        K = _K(BOX_F, ps)
        for r in NEAR_BINS:
            src = t["front"]["kernels"][r, 0]
            assert int((src != 0).sum()) > 1
            z = _trans(src, ps) if zoom == "trans" else fx.scaled_kernel(src, K, ps, BOX_F)
            frac = float(z.max() / z.sum())
            assert 0.6 < frac < 0.95, (scale, r, frac)
            kf_all = np.zeros((R, F + 1, BOX_F, BOX_F), np.float32)
            kf_all[:, 1:] = t["front"]["kernels"]
            kf_all[:, 0] = convolve._make_delta(BOX_F)
            for parity in ("legacy", "odd"):
                if scale == "even" and parity == "legacy":
                    continue
                built = convolve._build_basis_kernel(
                    r, 1, True, t["defocus_ratios"], kf_all,
                    BOX_F, BOX_F, ps, K, box_parity=parity)
                np.testing.assert_allclose(built, z, rtol=1e-5, atol=1e-7)
                assert built.max() > 0.5 * built.sum(), (scale, parity, r)
                assert convolve._basis_is_delta(kf_all, r, 1, built, parity) == (parity == "legacy")


_NEAR_CACHE: dict = {}


def _near_run(engine, parity, scale="odd"):
    key = (engine, parity, scale)
    if key not in _NEAR_CACHE:
        t = _tensor(scale, near=True)
        img, depth, _lights = field_scene(float(FRONT_DD[0]))     # +0.1 D, row 1
        if engine == "reference":
            _NEAR_CACHE[key] = _capture_reference(t, img, depth, box_parity=parity)
        else:
            _NEAR_CACHE[key] = _capture_engine(engine, t, img, depth, box_parity=parity)
    return _NEAR_CACHE[key]


@pytest.mark.parametrize("scale", ["odd", "even"])
@pytest.mark.parametrize("engine", ENGINES)
def test_near_delta_front_row_takes_wedges_and_stamp_under_odd(engine, scale):
    _engine_ready(engine)
    ref, ref_rec, _rots = _near_run("reference", "odd", scale)
    got, rec, probs = _near_run(engine, "odd", scale)
    assert not probs, probs[:4]
    t = _tensor(scale, near=True)
    for r in NEAR_BINS:
        labs = {(k[3], k[4]) for k in rec if k[:3] == ("front", 1, r)}
        assert ("delta", "diffuse") not in labs, (engine, r, "near-delta became a delta unit")
        assert {a for a, st in labs if st == "diffuse"} == set(range(N_ANG)), (engine, r, labs)
        assert {a for a, st in labs if st == "bright"} == set(range(N_ANG)), (engine, r, labs)
        for a in range(N_ANG):
            for st in ("diffuse", "bright"):
                key = ("front", 1, r, a, st)
                assert _sha(rec[key]) == _sha(ref_rec[key]), key
                exp = _expected(t, scale, "front", 1, r, a, st)
                np.testing.assert_allclose(rec[key], exp, rtol=1e-5, atol=1e-7)
    res = tolerance.evaluate(ref["lin32"], got["lin32"], tier=_tier(engine),
                             ref8=ref["u8"], test8=got["u8"])
    assert res["ok"], tolerance.summary(res)


@pytest.mark.parametrize("engine", ENGINES)
def test_near_delta_front_row_is_a_delta_unit_under_legacy_box(engine):
    """Control (odd zoomed side): the same scene with the legacy box takes
    the delta branch on the engine and on the reference, so the odd test
    above is not vacuous."""
    _engine_ready(engine)
    _ref, ref_rec, _rots = _near_run("reference", "legacy")
    _got, rec, probs = _near_run(engine, "legacy")
    assert not probs, probs[:4]
    for r in NEAR_BINS:
        labs = {(k[3], k[4]) for k in rec if k[:3] == ("front", 1, r)}
        assert labs == {("delta", "diffuse")}, (engine, r, labs)
        assert ("front", 1, r, "delta", "diffuse") in ref_rec
