"""Shared hand-built tensor, scenes and render/truth helpers for the s35 front-composite
test files (split from test_s35_front_composite.py so xdist --dist loadfile can spread it)."""
from __future__ import annotations

import contextlib
import dataclasses
import io

import numpy as np
import pytest
from scipy.ndimage import binary_dilation

from summicron.render import convolve
from summicron.render import _front as front_mod
from tests.fixtures import front_truth as ft
from tests.fixtures import front_expect as fx



@pytest.fixture(autouse=True)
def _live_modules():
    """Other tests re-import summicron.render.convolve, so the module bound at
    collection time can be stale while _front reaches the live one. Rebind the
    globals of this file to the live modules before every test."""
    import importlib
    g = globals()
    g["convolve"] = importlib.import_module("summicron.render.convolve")
    g["front_mod"] = importlib.import_module("summicron.render._front")
    yield


FOCUS = 0.7
R = 12
D = 11
BOX_B = 15
BOX_F = 31
PF, PB = BOX_F // 2, BOX_B // 2          # pf >= pb (G-B5 pad relation)
FRONT_DP = (0.1, 0.3, 0.6, 1.0)          # hand-built front nodes
# B4: under V2c a front pixel's own light is no longer amplified by 1/A_F
# (the V2 form divided C_F by A_F < 1 inside m); the hand-built kernels
# spread a small light over a footprint whose coverage sums to ~0.5 of |m|,
# so on the default dark frame (u8 ~ 2..5) the light carries most of the
# frame energy and the §2.6 total-energy gate [0.85, 100] cannot hold.
# Scenes with small lights therefore get a brighter dark-ish background
# (u8 ~ 40..43). The gate and its range are untouched.
BASE_V2C = 40
N = 96
RTOL_E = 1e-6                              # task: footprint vs truth, rtol 1e-6
# FIX-1 (RULINGS 2026-11-20, STOP-2): the G-B4 e-ceilings are RULED numbers,
# asserted directly — never the loose rtol 1e-6 of the §317 disc-identity
# proofs. Thin/wire/slit/two-plane/depth-ramp family: max e 1.8157e-08 and
# p99.9 e 8.903e-09 (probe-B0 measurements). Dense planes (dense_block,
# two_rows_plane and alike): max e 2e-7. A miss is a STOP, never a looser
# tolerance.
GB4_THIN_MAX_E = 1.8157472057421872e-08
GB4_THIN_P999_E = 8.902582205705645e-09
GB4_DENSE_MAX_E = 2e-7
FLAT_CEIL = 2e-6                           # G-B1, tightened by probe-B0 item 8
OD = np.linspace(FOCUS, 20.0, D)           # increasing back object distances


# ---------------------------------------------------------------------------
# hand-built v2 tensor dict (the render only reads kernels / metadata / the
# front block; the loader's schema rules are exercised elsewhere)
# ---------------------------------------------------------------------------

def _gauss(size, cy, cx, sy, sx):
    ys = np.arange(size, dtype=np.float64) - cy
    xs = np.arange(size, dtype=np.float64) - cx
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    return np.exp(-(yy * yy / (2.0 * sy * sy) + xx * xx / (2.0 * sx * sx)))


def make_back_kernels():
    k = np.zeros((R, D, BOX_B, BOX_B), dtype=np.float32)
    c = BOX_B // 2
    k[:, 0, c, c] = 1.0
    for r in range(R):
        for d in range(1, D):
            oy = 1 + (d % 3) + (r % 2)
            ox = -(1 + (d % 2) + (r % 3))
            sy = 1.4 + 0.06 * r + 0.02 * d
            sx = 1.9 + 0.05 * r + 0.03 * d
            g = _gauss(BOX_B, c + oy, c + ox, sy, sx)
            k[r, d] = g / g.sum()
    return k


def make_front_kernels():
    kf = np.zeros((R, len(FRONT_DP), BOX_F, BOX_F), dtype=np.float64)
    c = BOX_F // 2
    for r in range(R):
        for j in range(len(FRONT_DP)):
            oy1 = 6 + 2 * j + (r % 3)
            ox1 = -(7 + j + (r % 4))
            oy2 = -(8 + j + ((r // 3) % 3))
            ox2 = 7 + 2 * j + ((r // 4) % 4)
            sy = 2.6 + 0.4 * j + 0.05 * r
            sx = 3.4 + 0.3 * j + 0.07 * r
            g = _gauss(BOX_F, c + oy1, c + ox1, sy, sx)
            g = g + 0.5 * _gauss(BOX_F, c + oy2, c + ox2, sx, sy)
            g = g + 0.02 * _gauss(BOX_F, c, c, 9.0, 9.0)   # tail
            kf[r, j] = g / g.sum()
    return kf.astype(np.float32)


def make_tensor_dict(front_kernels=None):
    kf = make_front_kernels() if front_kernels is None else front_kernels
    od_front = np.array([1.0 / (1.0 / FOCUS + dp) for dp in FRONT_DP],
                        dtype=np.float64)          # strictly decreasing
    return {
        "kernels": make_back_kernels(),
        "radial_edges": np.linspace(0.0, 1.0, R + 1),
        "defocus_ratios": np.linspace(0.0, 1.0, D),
        "object_distances_m": OD.copy(),
        "corpus_ref_long_edge": np.int64(N),        # -> pix_scale = 1
        "focus_distance_m": np.array(FOCUS),
        "schema_version": "2.0",
        "front": {
            "kernels": kf,
            "signed_diopters": np.array(FRONT_DP, dtype=np.float64),
            "object_distances_m": od_front,
            "labels": np.array(FRONT_DP, dtype=np.float64),
            "box": BOX_F,
        },
    }


def z_for_dp(dp: float) -> np.float32:
    return np.float32(1.0 / (1.0 / FOCUS + dp))


def scene(n=N, *, seed=11, base=2):
    """Deterministic dark image (values strictly positive -> G-B14 safe)."""
    rng = np.random.default_rng(seed)
    u8 = np.full((n, n, 3), base, dtype=np.uint8)
    u8 += rng.integers(0, 4, size=(n, n, 3), dtype=np.uint8)
    return u8


def put_light(u8, yx, size, value_u8):
    y, x = yx
    h = size // 2
    u8[y - h:y - h + size, x - h:x - h + size] = value_u8


def front_partition_and_alpha(depth, front_mask, tensor):
    """Independent w_f (smoothstep front partition, Q3 clamp) and the Q2c-b
    front snap alpha, rebuilt from the published formulas (never imported)."""
    H, W = depth.shape
    F = len(FRONT_DP)
    od_front = tensor["front"]["object_distances_m"]
    od_f_wf = np.concatenate(([FOCUS], od_front))
    grid32 = -np.asarray(od_f_wf, dtype=np.float32)
    w_f = np.zeros((F + 1, H, W), dtype=np.float32)
    yy, xx = np.nonzero(front_mask)
    for y, x in zip(yy, xx):
        zt = min(float(depth[y, x]), FOCUS)
        for row, wgt in fx.pou_weights(-zt, grid32):
            w_f[row, y, x] = np.float32(wgt)
    # front dmap = the BACK curve at |dD| (piecewise linear, LINEARLY
    # extrapolated past the farthest back node), then the cos^2 snap alpha.
    od_b = np.asarray(tensor["object_distances_m"], dtype=np.float64)
    rat_b = np.asarray(tensor["defocus_ratios"], dtype=np.float64)
    x_b = np.abs(1.0 / od_b - 1.0 / FOCUS)
    alpha_f = np.zeros((H, W), dtype=np.float32)
    for y, x in zip(yy, xx):
        zt = min(float(depth[y, x]), FOCUS)
        dp = max(1.0 / zt - 1.0 / FOCUS, 0.0)
        dmap = float(np.interp(dp, x_b, rat_b))
        if dp > x_b[-1]:
            slope = (rat_b[-1] - rat_b[-2]) / (x_b[-1] - x_b[-2])
            dmap = rat_b[-1] + (dp - x_b[-1]) * slope
        alpha_f[y, x] = np.float32(
            np.cos(0.5 * np.pi * min(dmap / 0.10, 1.0)) ** 2
        )
    return w_f, alpha_f


def support_of(front_mask, pf=PF, pb=PB):
    st = np.ones((3, 3), dtype=bool)
    return binary_dilation(front_mask, structure=st,
                           iterations=max(pf, pb) + 1)


def render_it(tensor, image_u8, depth, mask, *, occlusion="off", stats=None,
              on_progress=None, front_focus=True, bright_thresh=1e9,
              bright_stamp_gain=None):
    img = image_u8.astype(np.float32) / 255.0
    return convolve.render(
        img, tensor, depth_m=depth.astype(np.float32),
        occlusion_compositing=occlusion, front_focus=front_focus,
        front_mask=mask, stats=stats, on_progress=on_progress,
        bright_thresh=bright_thresh, bright_stamp_gain=bright_stamp_gain,
    )


_PLAIN_CACHE: dict = {}


def render_plain_cached(tensor, image_u8, depth, mask):
    """One plain default render per scene, with its progress lines and stats
    captured, shared by tests in the same process that only READ them (no spy,
    no patch may be active when this is called). Returns (u8, lin, lines,
    stats) as fresh copies, so a caller may mutate them."""
    import hashlib
    h = hashlib.md5()
    for a in (image_u8, depth, mask):
        h.update(np.ascontiguousarray(a).tobytes())
    h.update(np.ascontiguousarray(tensor["front"]["kernels"]).tobytes())
    h.update(np.ascontiguousarray(tensor["kernels"]).tobytes())
    key = h.hexdigest()
    if key not in _PLAIN_CACHE:
        lines, st = [], {}
        with contextlib.redirect_stdout(io.StringIO()):
            u8, lin = render_it(tensor, image_u8, depth, mask, stats=st,
                                on_progress=lines.append)
        _PLAIN_CACHE[key] = (u8, lin, lines, st)
    u8, lin, lines, st = _PLAIN_CACHE[key]
    return u8.copy(), lin.copy(), list(lines), dict(st)


def kf_with_delta(tensor):
    """The front block plus the shared row-0 delta at Hf (D-B10) — the block
    the truth scatters through, mirroring the engine's kf_all."""
    kf = np.asarray(tensor["front"]["kernels"], dtype=np.float32)
    R_, F_, Hf, Wf = kf.shape
    assert Hf == Wf
    kf_all = np.zeros((R_, F_ + 1, Hf, Wf), dtype=np.float32)
    kf_all[:, 1:] = kf
    kf_all[:, 0, Hf // 2, Wf // 2] = 1.0
    return kf_all


def truth_layers(tensor, image_u8, depth, mask):
    """Independent (C_F, A_F) + img_lin for a scene (bright off, exactly the
    render's defaults)."""
    img_lin = fx.srgb_to_linear(image_u8.astype(np.float32) / 255.0)
    w_f, a_f = front_partition_and_alpha(depth, mask, tensor)
    omega = ft.source_omegas(mask, a_f.astype(np.float64),
                             w_f.astype(np.float64))
    radial, wedge, _ = fx.radial_and_wedge(*img_lin.shape[:2])
    rc = fx.r_centers(tensor["radial_edges"])
    C_F, A_F = ft.scatter_layers(
        img_lin, omega, kf_with_delta(tensor), box=BOX_F, pix_scale=1.0,
        radial_frac_map=radial, r_centers=rc, wedge_idx=wedge,
    )
    return C_F, A_F, img_lin, w_f, a_f


def truth_v2c(tensor, image_u8, depth, mask, S=None, *, truth_tensor=None):
    """Independent float64 V2c composite truth on the hand tensor (B4: the
    shipped form, OB-1 ii inpaint + OB-10 ramp). Back pass is the delta
    chain at FOCUS, so B' = img_lin. ``tensor`` builds the layers and the
    inpaint (pass the GOOD tensor for mutant comparisons). Returns
    (truth, C_F, A_F, img_lin, B_i, cov_i)."""
    t = tensor if truth_tensor is None else truth_tensor
    C_F, A_F, img_lin, w_f, a_f = truth_layers(t, image_u8, depth, mask)
    om = ft.source_omegas(mask, a_f.astype(np.float64),
                          w_f.astype(np.float64))
    radial, wedge, _ = fx.radial_and_wedge(*img_lin.shape[:2])
    rc = fx.r_centers(t["radial_edges"])
    B_i, cov_i = ft.inpaint(
        img_lin, mask, om, w_f.astype(np.float64), kf_with_delta(t),
        a_f=a_f.astype(np.float64),
        box=BOX_F, pix_scale=1.0, radial_frac_map=radial, r_centers=rc,
        wedge_idx=wedge)
    if S is None:
        S = support_of(mask)
    truth = ft.composite(img_lin.astype(np.float64), C_F, A_F, mask, S,
                         v2c=True, B_i=B_i, cov_i=cov_i)
    return truth, C_F, A_F, img_lin, B_i, cov_i


def block_scene(dp, yx=(48, 48), light=21, *, seed=11, bright=False,
                base=2):
    """Dense front BLOCK (A_F >> epsilon -> safe for the e-gated truth
    comparisons; thin fixtures are G-B7 report-only at B3)."""
    tensor = make_tensor_dict()
    u8 = scene(seed=seed, base=base)
    put_light(u8, yx, light, 200 if bright else 158)
    depth = np.full((N, N), FOCUS, dtype=np.float32)
    y, x = yx
    h = light // 2
    depth[y - h:y - h + light, x - h:x - h + light] = z_for_dp(dp)
    mask = depth < np.float32(FOCUS - 1e-9)
    return tensor, u8, depth, mask


def disc_error(tensor, u8, depth, mask, truth_tensor, *, mutant=False):
    """(max e, e-array over S, lin, img_lin, S) of the product (front-pass
    render with `tensor`) against the independent truth built from
    `truth_tensor`; the e array is returned so FIX-1 tests can assert both
    G-B4 ceilings (max AND p99.9), never just the max. B4: with
    ``mutant=True`` a §2.6 ``Gate FAIL`` raised by the mutant render counts
    as CAUGHT (error ``inf``): V2c no longer amplifies C_F/A_F inside the
    front mask, so a wrong kernel can push the total energy below the
    [0.85, 100] gate; the GOOD render never uses this path."""
    st = {}
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            _, lin = render_it(tensor, u8, depth, mask, stats=st)
    except RuntimeError as exc:
        if not (mutant and "Gate FAIL" in str(exc)):
            raise
        return float("inf"), None, None, None, None
    S = support_of(mask)
    truth, _, _, img_lin, _, _ = truth_v2c(tensor, u8, depth, mask, S,
                                           truth_tensor=truth_tensor)
    eS = ft.e_metric(lin, truth)[S]
    return float(eS.max()), eS, lin, img_lin, S


def _v2b_scene():
    """Front block over a DEFOCUSED back patch: the V2b masked behind must
    differ from B on S_b (front colour removed from the back blur)."""
    tensor = make_tensor_dict()
    u8 = scene(seed=13)
    depth = np.full((N, N), FOCUS, dtype=np.float32)
    depth[40:60, 40:64] = np.float32(OD[3])            # defocused back patch
    put_light(u8, (50, 52), 5, 158)
    depth[48:53, 50:55] = z_for_dp(0.3)
    mask = depth < np.float32(FOCUS - 1e-9)
    return tensor, u8, depth, mask
