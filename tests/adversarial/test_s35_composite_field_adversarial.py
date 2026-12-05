"""s35 Tier B adversarial, FIELD lens: compositing did not flatten the field.

locked-spec-s35-composite.md §2.3 (ONE additive front group, gap 1, field
weights at the OUTPUT pixel, 12 radial bins x N_ANG = 8 wedges, rot_deg
unchanged, front kernels as-is) and §2.5 (V2 + V2b + V2c, OB-1 ii, OB-10
ramp, OB-11 clamp). The Tier A field file proves the front GATHER on a
whole-frame front mask; there A_F == 1, u == 0 and the composite collapses
to C_F, so spill, coverage, V2b, V2c, S and S_b never run. Every test here
uses a PARTIAL mask: isolated front lights (single pixels, a traced front
node depth) over NON-front pixels at exactly the focus node (a sharp
subject), so the composite itself is exercised.

At a non-front pixel q (b = 1, m = 0, B' = the sharp subject because the
back view is the focus delta and the V2b behind of an in-focus subject is
the subject), with A_F <= 1 the ruled composite is

    out(q) = C_F(q) + (1 - A_F(q)) * lin(q)
    =>  out(q) - lin(q) = s * [G(L*M)(q) - G(M)(q) * lin(q)]

where M is the light indicator, L the light value, s = (1 - a_f) * w_f[j]
(1 at a deep node; fitted, then asserted ~1) and G is the Tier A field
gather written out INDEPENDENTLY here: per radial bin ri and wedge a,
conv(reflect_pad(src), rot_a(zoom(K_file[ri, j]))) weighted at the OUTPUT
pixel by the two-tap radial bracket x [wedge == a], over the summed weights,
with the renderer's < 0.01 skips reproduced (``front_expect`` formulas;
nothing from ``_front.py`` or ``front_truth.py``). For ONE light,
(out - lin) / (L - lin) is the rendered per-unit kernel, compared pixel by
pixel with G(delta), the traced per-unit kernel at the light.

Claims, each with planted mutant expectations that must MISS (so the check
can fail): source-side field weights (the composite-specific flattening:
every spill pixel uses the light's own bin/wedge), one global kernel,
radial bins reversed, wedge index shifted, rot_deg sign flipped, front
kernel mirrored, back kernel reused, front kernel cropped to the back box.

Self-contained: small synthetic schema-2.0 files in ``tmp_path`` (R = 12,
D = 11 back comets in a 61 px box, F = 12 FH2 front comets with an outer rim
in a 183 px box; pix_scale 0.5). Reference engine, same process. No test
asserts bit-identity across FFT batch sizes or engines. Known quirks are
reproduced, not fixed: hard 45 deg wedges evaluated at the output pixel
(the Tier A seam xfail), edge-midpoint r_centers, the < 0.01 skips.
"""
from __future__ import annotations

import functools
import importlib

import numpy as np
import pytest
from scipy.ndimage import rotate as sp_rotate
from scipy.signal import fftconvolve

from summicron.psf_model import ray_kernel as rk
from tests.fixtures import front_expect as fx
from tests.fixtures.synthetic_tensor_v2 import make_synthetic_v1_dict

R = 12
D = 11
FH2 = (0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0)
F = len(FH2)
HB = 61
HF = 183
FOCUS = 0.7
OUT = rk.OUTWARD_ROW_SIGN
H, W = 160, 208
PS = 0.5
REF = int(round(W / PS))
N_ANG = 8
KF = max(3, int(round(HF * PS)) | 1)        # front scaled box
KB = max(3, int(round(HB * PS)) | 1)        # back scaled box
PF, PB = KF // 2, KB // 2
RIM_R = 80.0                                # rim radius in the 183 box
NODE = 9                                    # deep front node (1.6 D), a_f = 0


def _cv():
    """The LIVE convolve module (other tests re-import it; a stale module
    object would make the spies no-ops)."""
    return importlib.import_module("summicron.render.convolve")


# ---------------------------------------------------------------------------
# synthetic kernels: comets + an outer rim (front), unique per (r, node)
# ---------------------------------------------------------------------------

def _gauss(n, cy, cx, s):
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    return np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * s * s))


def _comet(n, L, direction, tx, s_core, s_tail, wt):
    c = n // 2
    g = _gauss(n, c, c, s_core) + wt * _gauss(
        n, c + direction * OUT * L, c + tx, s_tail)
    return g / g.sum()


def _rim(n, radius, width=2.5):
    c = n // 2
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    rr = np.hypot(yy - c, xx - c)
    g = np.exp(-((rr - radius) ** 2) / (2.0 * width * width))
    return g / g.sum()


def _back_kernels():
    k = np.zeros((R, D, HB, HB), dtype=np.float64)
    c = HB // 2
    k[:, 0, c, c] = 1.0
    for r in range(R):
        for d in range(1, D):
            k[r, d] = _comet(HB, L=10 + (d % 5) + (r % 4), direction=+1,
                             tx=((r + d) % 3) - 1, s_core=2.0 + 0.05 * d,
                             s_tail=2.2 + 0.04 * r, wt=0.9)
    return k.astype(np.float32)


def _front_kernels(direction):
    """Core + lobe of length 14..24 px (box px) along the stored radial axis
    (``direction`` -1 = inward, as the pupil inversion predicts) + a thin
    rim at radius 80 px holding 15 % of the mass (40 px rendered, far outside
    the back box crop and the back pad)."""
    kf = np.zeros((R, F, HF, HF), dtype=np.float64)
    rim = _rim(HF, RIM_R)
    for r in range(R):
        for k in range(F):
            body = _comet(HF, L=14 + (k % 6) + 2 * (r % 5), direction=direction,
                          tx=((k + 2 * r) % 5) - 2, s_core=2.1 + 0.03 * k,
                          s_tail=2.0 + 0.07 * k + 0.02 * r, wt=1.2)
            kf[r, k] = 0.85 * body + 0.15 * rim
    return kf.astype(np.float32)


def _front_kernels_isotropic(bin_dependent):
    """Centred Gaussians: rotation-invariant up to the order-1 rotate."""
    kf = np.zeros((R, F, HF, HF), dtype=np.float64)
    c = HF // 2
    for r in range(R):
        for k in range(F):
            s = 6.0 + 0.4 * k + (0.6 * r if bin_dependent else 0.0)
            kf[r, k] = _gauss(HF, c, c, s)
            kf[r, k] /= kf[r, k].sum()
    return kf.astype(np.float32)


@functools.lru_cache(maxsize=8)
def _v2_items(kind):
    base = make_synthetic_v1_dict(R=R, H=HB)
    base["kernels"] = _back_kernels()
    base["corpus_ref_long_edge"] = np.int64(REF)
    kf = {"in": lambda: _front_kernels(-1),
          "out": lambda: _front_kernels(+1),
          "iso": lambda: _front_kernels_isotropic(False),
          "iso_r": lambda: _front_kernels_isotropic(True)}[kind]()
    d = rk.assemble_front_block(
        base, kf, np.asarray(FH2, dtype=np.float64),
        front_transmission=np.full((R, F), 0.98),
        front_transmission_nominal_disc=np.ones((R, F)),
        front_pixel_pitch_um=np.full((R, F), 0.8),
        front_build=np.array("optiland 0.6.3 seed=24 rays_grid=1600 git=adv35bf"),
    )
    return tuple(d.items())


@pytest.fixture(scope="module")
def tensors(tmp_path_factory):
    root = tmp_path_factory.mktemp("s35_cfield")
    paths = {}
    for kind in ("in", "out", "iso", "iso_r"):
        p = root / f"v2_{kind}.npz"
        np.savez(str(p), **dict(_v2_items(kind)))
        paths[kind] = p
    return paths


def _raw(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: np.array(z[k]) for k in z.files}


# ---------------------------------------------------------------------------
# geometry (independent of the renderer)
# ---------------------------------------------------------------------------

RADIAL, WEDGE, MAXR = fx.radial_and_wedge(H, W)
CY, CX = (H - 1) / 2.0, (W - 1) / 2.0
DIAG = float(np.arctan2(CY, CX))


def _basis(rc):
    rcf = np.asarray(rc, dtype=np.float32)
    rf = RADIAL.astype(np.float32)
    Nr = rcf.shape[0]
    lo = np.clip(np.searchsorted(rcf, rf, side="right") - 1, 0, Nr - 2)
    hi = lo + 1
    t = np.clip((rf - rcf[lo]) / (rcf[hi] - rcf[lo]), 0.0, 1.0).astype(np.float32)
    b = np.zeros((Nr, H, W), dtype=np.float32)
    yy, xx = np.indices((H, W))
    b[lo, yy, xx] += (1.0 - t)
    b[hi, yy, xx] += t
    return b


def _light_at(rf, theta):
    y = int(round(CY + rf * MAXR * np.sin(theta)))
    x = int(round(CX + rf * MAXR * np.cos(theta)))
    assert 0 <= y < H and 0 <= x < W, (rf, theta)
    return y, x


def _corner_lights():
    """12 lights at radial_frac >= 0.9 on 12 azimuths: each frame diagonal
    and +-4 deg off it (rf 0.95 on the diagonal, 0.91 off it)."""
    pts = []
    for th0 in (DIAG, np.pi - DIAG, -DIAG, -np.pi + DIAG):
        for dth, rf in ((0.0, 0.95), (np.radians(4.0), 0.91),
                        (-np.radians(4.0), 0.91)):
            pts.append(_light_at(rf, th0 + dth))
    assert all(RADIAL[p] > 0.9 for p in pts)
    assert len({int(WEDGE[p]) for p in pts}) >= 4
    return pts


def _isolated_corner_lights():
    """One light per corner at rf 0.93 (footprints never overlap)."""
    return [_light_at(0.93, th)
            for th in (DIAG, np.pi - DIAG, -DIAG, -np.pi + DIAG)]


def _subject(kind, seed=35):
    """sRGB subject image (in focus): black, flat grey or a colour texture."""
    if kind == "black":
        return np.zeros((H, W, 3), dtype=np.float32)
    if kind == "grey":
        return np.full((H, W, 3), 0.5, dtype=np.float32)
    rng = np.random.default_rng(seed)
    t = rng.uniform(0.25, 0.7, size=(H // 4 + 1, W // 4 + 1, 3))
    t = np.kron(t, np.ones((4, 4, 1)))[:H, :W]
    return t.astype(np.float32)


# ---------------------------------------------------------------------------
# renderer call (partial front mask, the Tier B composite)
# ---------------------------------------------------------------------------

def _render(path, lights, *, subject="texture", node=NODE, occlusion="off",
            light_val=1.0, back_depth=None):
    conv = _cv()
    t = conv.load_tensor(path)
    raw = _raw(path)
    img = _subject(subject)
    mask = np.zeros((H, W), dtype=bool)
    depth = (np.full((H, W), np.float32(FOCUS), dtype=np.float32)
             if back_depth is None else back_depth.astype(np.float32))
    nodes = node if isinstance(node, (list, tuple)) else [node] * len(lights)
    for (y, x), j in zip(lights, nodes):
        img[y, x] = light_val
        mask[y, x] = True
        depth[y, x] = np.float32(raw["front_object_distances_m"][j])
    stats = {}
    _u8, lin = conv.render(
        img, t, depth_m=depth, hdr_source="none", front_focus=True,
        front_mask=mask, occlusion_compositing=occlusion, stats=stats,
    )
    return np.asarray(lin, np.float64), fx.srgb_to_linear(img).astype(np.float64), mask, stats



# ---------------------------------------------------------------------------
# independent expectation (output-side field weights) and mutants
# ---------------------------------------------------------------------------

def _rot_mut(k2d, a):
    r = sp_rotate(np.asarray(k2d, np.float32), -fx.rot_deg_for_wedge(a),
                  reshape=False, order=1)
    r = np.maximum(r, 0.0)
    return r / (r.sum() + 1e-12)


def _rows(raw, j_node=NODE):
    """[(w, file node)] of the float32 depth of front node ``j_node``: the
    front partition is flat between peaks (gap 1), so a pixel exactly on a
    node splits 0.5 / 0.5 between that node and its nearer neighbour (row 0,
    the focus delta, is None)."""
    odw = np.concatenate(([FOCUS], raw["front_object_distances_m"])).astype(np.float32)
    z = np.float32(raw["front_object_distances_m"][j_node])
    return [(w, None if r == 0 else r - 1) for (r, w) in fx.pou_weights(-z, -odw)]


def _gather(src, rows, provider, rc, *, wedge=None, rotate=fx.rotate_renorm,
            ri_map=None, box=HF):
    """G(src): single channel, the light's front rows, field weights at the
    OUTPUT pixel (the ruled §2.3 / 11.5 form), reflect pad by the front pad,
    each row divided by its own summed weights (closed-form weight_sum)."""
    wedge = WEDGE if wedge is None else wedge
    K = max(3, int(round(box * PS)) | 1)
    pad = K // 2
    srcp = np.pad(np.asarray(src, np.float64), pad, mode="reflect")
    basis = _basis(rc)
    out = np.zeros((H, W))
    for w_row, j in rows:
        if w_row < 0.01:
            continue
        if j is None:
            out += w_row * np.asarray(src, np.float64)
            continue
        acc = np.zeros((H, W))
        wsum = np.zeros((H, W))
        for ri in range(R):
            bw = basis[ri]
            if bw.max() < 0.01:
                continue
            src_ri = ri if ri_map is None else ri_map(ri)
            base = fx.scaled_kernel(provider(j, src_ri), K, PS, box)
            assert not base.max() > 0.5 * base.sum()   # never the delta branch
            for a in range(N_ANG):
                wa = bw * (wedge == a)
                if wa.max() < 0.01:
                    continue
                c = fftconvolve(srcp, rotate(base, a), mode="same")[pad:pad + H, pad:pad + W]
                acc += wa * c
                wsum += wa
        out += w_row * acc / np.maximum(wsum, 1e-8)
    return out


def _gather_source_side(lights, rows, provider, rc):
    """MUTANT: field weights at the SOURCE (each light's whole spill uses the
    light's own radial bracket and wedge): the flattening ruling 11.5 bans."""
    out = np.zeros((H, W))
    for (y, x) in lights:
        k = np.zeros((KF, KF))
        a = int(WEDGE[y, x])
        for w_row, j in rows:
            if j is None:
                k[KF // 2, KF // 2] += w_row
                continue
            for ri, wr in fx.radial_bracket(float(RADIAL[y, x]), rc):
                base = fx.scaled_kernel(provider(j, ri), KF, PS, HF)
                k += w_row * wr * fx.rotate_renorm(base, a)
        src = np.zeros((H, W))
        src[y, x] = 1.0
        srcp = np.pad(src, PF, mode="reflect")
        out += fftconvolve(srcp, k, mode="same")[PF:PF + H, PF:PF + W]
    return out


def _expect(lin_in, mask, light_val, G):
    """Per channel: out - lin = G(L*M) - G(M)*lin (G linear: G(L*M) = L*G(M))."""
    gm = G(mask.astype(np.float64))
    return np.stack([light_val * gm - gm * lin_in[..., c] for c in range(3)], -1)


def _fit(delta, e, sel):
    """Least-squares scale s (the front source weight (1 - a_f), 1 at a deep
    node) and the max residual relative to the max spill."""
    a = e[sel].ravel()
    b = delta[sel].ravel()
    s = float(a @ b / max(float(a @ a), 1e-30))
    resid = delta[sel] - s * e[sel]
    return s, float(np.max(np.abs(resid))) / max(float(np.max(np.abs(delta[sel]))), 1e-12)


TOL = 2e-5


def _providers(raw):
    kf = raw["kernels_front"]
    kb = raw["kernels"]

    def back_as_front(j, ri):
        s = (HF - HB) // 2
        big = np.zeros((HF, HF), dtype=np.float32)
        big[s:s + HB, s:s + HB] = kb[ri, min(j + 1, D - 1)]
        return big

    def cropped(j, ri):
        s = (HF - HB) // 2
        k = np.zeros((HF, HF), dtype=np.float32)
        k[s:s + HB, s:s + HB] = kf[ri, j][s:s + HB, s:s + HB]
        return k / k.sum()

    return {
        "true": lambda j, ri: kf[ri, j],
        "mirrored": lambda j, ri: kf[ri, j][::-1, :].copy(),
        "back_reused": back_as_front,
        "cropped_to_back_box": cropped,
    }


def _chebyshev_masks(lights, r):
    yy, xx = np.indices((H, W))
    near = np.zeros((H, W), bool)
    for (y, x) in lights:
        near |= np.maximum(abs(yy - y), abs(xx - x)) <= r
    return near


# ---------------------------------------------------------------------------
# 1. corner lights over a sharp subject: spill == traced field expectation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("occlusion", ["off", "on"])
@pytest.mark.parametrize("subject", ["black", "texture"])
@pytest.mark.slow
def test_corner_front_lights_spill_equals_output_side_field_expectation(
        tensors, subject, occlusion):
    """12 front lights at radial_frac >= 0.9 on 12 azimuths, over a sharp
    subject: every non-front pixel equals the ruled composite of the
    independent field expectation (all bins, all wedges, the file's kernel
    as-is incl. its 40 px rim), within FFT round-off; the weight scale is 1
    (deep node) and the footprint reaches beyond the back pad + 1."""
    raw = _raw(tensors["in"])
    rc = fx.r_centers(raw["radial_edges"])
    lights = _corner_lights()
    lin, lin_in, mask, stats = _render(tensors["in"], lights, subject=subject,
                                       occlusion=occlusion)
    assert np.all(np.isfinite(lin))
    assert stats["front_coverage_max"] <= 1.0      # linear regime (no OB-11 clamp)
    sel = np.broadcast_to(~mask[..., None], lin.shape)
    delta = lin - lin_in
    rows = _rows(raw)
    assert sum(1 for (w, j) in rows if j is not None) == 2
    e = _expect(lin_in, mask, 1.0,
                lambda s: _gather(s, rows, _providers(raw)["true"], rc))
    s, err = _fit(delta, e, sel)
    assert abs(s - 1.0) <= 1e-4, f"front weight scale {s} (deep node: a_f = 0)"
    assert err <= TOL, f"spill vs field expectation: max rel err {err:.3e}"
    far = ~_chebyshev_masks(lights, PB + 1)
    lum = np.abs(delta).sum(-1)
    # the 40 px rim (15 % of each kernel, partly off-frame at the corners)
    assert lum[far].sum() >= 0.03 * lum.sum(), (lum[far].sum(), lum.sum())


@pytest.mark.slow
def test_corner_spill_over_back_band_under_on_equals_field_expectation(tensors):
    """Under --occlusion-compositing on, with a REAL back-of-focus band (the
    right half of the frame at 5 m) behind two of the corner groups, so the
    ON compositor has a depth edge: B is the same scene rendered with the
    lights at the focus and an empty front mask (the back view; B' = B under
    ON, OB-4), and every non-front pixel satisfies out - B = G(M) * (L - B)
    with G the independent output-side field expectation."""
    conv = _cv()
    path = tensors["in"]
    raw = _raw(path)
    rc = fx.r_centers(raw["radial_edges"])
    lights = _corner_lights()
    band = np.full((H, W), np.float32(FOCUS), np.float32)
    band[:, W // 2:] = np.float32(5.0)
    t = conv.load_tensor(path)
    img = _subject("texture")
    mask = np.zeros((H, W), bool)
    depth = band.copy()
    for (y, x) in lights:
        img[y, x] = 1.0
        mask[y, x] = True
        depth[y, x] = np.float32(raw["front_object_distances_m"][NODE])
    back_depth = np.where(mask, np.float32(FOCUS), band).astype(np.float32)
    _u, B = conv.render(img, t, depth_m=back_depth, hdr_source="none",
                        front_focus=True, front_mask=np.zeros((H, W), bool),
                        occlusion_compositing="on")
    stats = {}
    _u, lin = conv.render(img, t, depth_m=depth, hdr_source="none",
                          front_focus=True, front_mask=mask,
                          occlusion_compositing="on", stats=stats)
    B = np.asarray(B, np.float64)
    lin = np.asarray(lin, np.float64)
    assert stats["front_coverage_max"] <= 1.0
    # the band really is blurred (the back view is not the identity there)
    lin_in = fx.srgb_to_linear(img).astype(np.float64)
    assert float(np.abs(B - lin_in)[:, W // 2 + 40:].max()) > 1e-2
    rows = _rows(raw)
    sel = np.broadcast_to(~mask[..., None], lin.shape)
    e = _expect(B, mask, 1.0, lambda s: _gather(s, rows, _providers(raw)["true"], rc))
    s, err = _fit(lin - B, e, sel)
    assert abs(s - 1.0) <= 1e-4, s
    assert err <= TOL, f"ON spill over a back band vs field expectation: {err:.3e}"


@pytest.mark.slow
def test_corner_spill_expectation_rejects_field_flattening_mutants(tensors):
    """The comparison above MISSES (> 50x the tolerance) on every planted
    field defect: the check can fail."""
    raw = _raw(tensors["in"])
    rc = fx.r_centers(raw["radial_edges"])
    lights = _corner_lights()
    lin, lin_in, mask, _st = _render(tensors["in"], lights, subject="texture")
    sel = np.broadcast_to(~mask[..., None], lin.shape)
    delta = lin - lin_in
    pv = _providers(raw)
    true = pv["true"]
    rows = _rows(raw)
    mutants = {
        "source_side_field_weights": lambda s: _gather_source_side(
            lights, rows, true, rc),
        "one_global_kernel": lambda s: _gather(
            s, rows, true, rc, ri_map=lambda ri: 6,
            rotate=lambda k2d, a: fx.rotate_renorm(k2d, 0)),
        "radial_bins_reversed": lambda s: _gather(
            s, rows, true, rc, ri_map=lambda ri: R - 1 - ri),
        "wedge_shifted": lambda s: _gather(s, rows, true, rc,
                                           wedge=(WEDGE + 1) % N_ANG),
        "rot_deg_sign_flipped": lambda s: _gather(s, rows, true, rc,
                                                  rotate=_rot_mut),
        "front_mirrored": lambda s: _gather(s, rows, pv["mirrored"], rc),
        "back_kernel_reused": lambda s: _gather(s, rows, pv["back_reused"], rc),
        "cropped_to_back_box": lambda s: _gather(
            s, rows, pv["cropped_to_back_box"], rc),
    }
    errs = {}
    for name, G in mutants.items():
        _s, err = _fit(delta, _expect(lin_in, mask, 1.0, G), sel)
        errs[name] = err
    bad = {k: v for k, v in errs.items() if not v > 50 * TOL}
    assert not bad, f"mutant expectation matched the composite: {bad} (all {errs})"


@pytest.mark.slow
def test_corner_spill_check_fails_on_a_live_mirrored_front_kernel(tensors, monkeypatch):
    """Live mutant: the renderer's own ``_apply_kernel`` receives every
    front-box kernel mirrored (the pupil-inversion shortcut the rules ban).
    The field comparison then misses by > 50x the tolerance, and the
    inward-stored corner tails render outward."""
    conv = _cv()
    real = conv._apply_kernel

    def mirrored(kernel_base, *a, **kw):
        if kernel_base.shape == (KF, KF):
            kernel_base = np.ascontiguousarray(kernel_base[::-1, :])
        return real(kernel_base, *a, **kw)

    monkeypatch.setattr(conv, "_apply_kernel", mirrored)
    raw = _raw(tensors["in"])
    rc = fx.r_centers(raw["radial_edges"])
    lights = _corner_lights()
    lin, lin_in, mask, _st = _render(tensors["in"], lights, subject="texture")
    sel = np.broadcast_to(~mask[..., None], lin.shape)
    rows = _rows(raw)
    e = _expect(lin_in, mask, 1.0,
                lambda s: _gather(s, rows, _providers(raw)["true"], rc))
    _s, err = _fit(lin - lin_in, e, sel)
    assert err > 50 * TOL, err
    for (p, kmeas, _g, m, o) in _unit_kernels(tensors["in"], "off", "texture"):
        cos, _n = _centroid_cos(kmeas, m, p, o)
        assert cos > 0.0, (p, cos)


# ---------------------------------------------------------------------------
# 2. per-unit kernel and orientation of each isolated corner light
# ---------------------------------------------------------------------------

def _unit_kernels(path, occlusion, subject):
    raw = _raw(path)
    rc = fx.r_centers(raw["radial_edges"])
    lights = _isolated_corner_lights()
    lin, lin_in, mask, _st = _render(path, lights, subject=subject,
                                     occlusion=occlusion)
    kf = raw["kernels_front"]
    rows = _rows(raw)
    res = []
    for (y, x) in lights:
        src = np.zeros((H, W))
        src[y, x] = 1.0
        g = _gather(src, rows, lambda j, ri: kf[ri, j], rc)
        win = (slice(max(0, y - PF), min(H, y + PF + 1)),
               slice(max(0, x - PF), min(W, x + PF + 1)))
        dl = (lin - lin_in)[win]
        lt = (1.0 - lin_in)[win]
        with np.errstate(divide="ignore", invalid="ignore"):
            kmeas = dl / lt                           # per-unit, per channel
        res.append(((y, x), kmeas, g[win], mask[win], (win[0].start, win[1].start)))
    return res


@pytest.mark.parametrize("occlusion", ["off", "on"])
@pytest.mark.parametrize("subject", ["grey", "texture"])
@pytest.mark.slow
def test_isolated_corner_light_renders_its_traced_per_unit_kernel(
        tensors, occlusion, subject):
    """(out - lin) / (L - lin) around each isolated corner light (rf 0.93)
    equals the traced per-unit kernel G(delta) of that light, channel by
    channel, over the whole front footprint (side KF), the light pixel
    excluded (it is front; V2c acts there); its energy equals the
    expectation's (nothing cropped or clipped by the composite)."""
    for (p, kmeas, g, m, _o) in _unit_kernels(tensors["in"], occlusion, subject):
        for c in range(3):
            d = np.abs(kmeas[..., c] - g)[~m]
            err = float(d.max()) / float(g[~m].max())
            assert err <= 5e-5, (p, c, err)
        e_meas = float(kmeas[..., 0][~m].sum())
        e_exp = float(g[~m].sum())
        assert abs(e_meas / e_exp - 1.0) <= 1e-4, (p, e_meas, e_exp)


def _centroid_cos(kmeas, m, p, origin):
    """cos(lobe centroid displacement, outward radial) and its length (px).
    The rim (radius 40 px, radially symmetric) is cut by the window, so only
    the inner disc of radius 20 px (core + lobe) is used."""
    y, x = p
    y0, x0 = origin
    k = np.where(m, 0.0, kmeas[..., 0])
    ys, xs = np.indices(k.shape)
    rr = np.hypot(ys + y0 - y, xs + x0 - x)
    k = np.where(rr <= 0.5 * RIM_R * PS, k, 0.0)
    e = float(k.sum())
    dy = float((k * ys).sum() / e) + y0 - y
    dx = float((k * xs).sum() / e) + x0 - x
    u = np.array([x - CX, y - CY])
    u /= np.linalg.norm(u)
    v = np.array([dx, dy])
    return float(v @ u / np.linalg.norm(v)), float(np.linalg.norm(v))


@pytest.mark.parametrize("occlusion", ["off", "on"])
@pytest.mark.slow
def test_corner_front_tail_orientation_survives_compositing(tensors, occlusion):
    """Front comets stored INWARD render inward at all four corners after
    the composite (over a textured sharp subject); stored OUTWARD render
    outward (the composite never flips or mirrors a front kernel). An
    outward lobe at rf 0.93 runs partly off the frame (8 px to the edge), so
    its bound is cos > 0.5; a flip or mirror gives cos < 0."""
    for which, sign, bound in (("in", -1.0, 0.9), ("out", +1.0, 0.5)):
        for (p, kmeas, _g, m, o) in _unit_kernels(tensors[which], occlusion,
                                                  "texture"):
            cos, n = _centroid_cos(kmeas, m, p, o)
            assert n > 1.0, (which, p, n)
            assert sign * cos > bound, (which, p, cos)


# ---------------------------------------------------------------------------
# 3. wedge seams: continuity of the composite where the field allows it
# ---------------------------------------------------------------------------

EDGE_X = 60      # the silhouette column crosses the +-135 deg seams, rf 0.5..1
# 183 * 0.4973 rounds to 91 (odd): the zoomed front kernel is pasted centred.
# At pix_scale 0.5 the zoomed box is even (92) and the known -0.5 px paste
# (Tier A strict xfail, a pre-existing quirk shared by the back pass) shifts
# a centred kernel differently per wedge after rot_deg, which is a seam of
# its own; it is reproduced in the expectation tests above and kept out of
# the seam tests here by the odd scale.
PS_ODD = 0.4973
PF_ODD = max(3, int(round(HF * PS_ODD)) | 1) // 2


def _seam_scene(path, occlusion, *, node):
    """Front half-plane x < EDGE_X (colour A) over a sharp subject (colour
    B) at the focus. For rotation-invariant, bin-independent kernels the
    ideal composite depends on x only (reflect padding of a column-invariant
    scene is column-invariant), so variation down a column is a seam."""
    conv = _cv()
    t = conv.load_tensor(path)
    t["corpus_ref_long_edge"] = W / PS_ODD
    raw = _raw(path)
    img = np.empty((H, W, 3), np.float32)
    img[...] = np.array([0.30, 0.55, 0.20], np.float32)
    img[:, :EDGE_X] = np.array([0.85, 0.35, 0.65], np.float32)
    mask = np.zeros((H, W), bool)
    mask[:, :EDGE_X] = True
    depth = np.full((H, W), np.float32(FOCUS), np.float32)
    depth[mask] = np.float32(raw["front_object_distances_m"][node])
    _u8, lin = conv.render(img, t, depth_m=depth, hdr_source="none",
                           front_focus=True, front_mask=mask,
                           occlusion_compositing=occlusion)
    return np.asarray(lin, np.float64), fx.srgb_to_linear(img).astype(np.float64)


def _cols():
    return range(max(0, EDGE_X - PF_ODD), min(W, EDGE_X + PF_ODD))


def _column_variation(lin, lin_in):
    """max over the columns of the composite band of (max - min down the
    column), relative to the colour step across the silhouette."""
    step = float(np.max(np.abs(lin_in[0, 0] - lin_in[0, -1])))
    return max(float(np.max(np.ptp(lin[:, c], axis=0))) for c in _cols()) / step


SEAM_TOL = 1e-5   # measured 6.7e-7 (float32 FFT); comets 0.50, iso_r 0.051


@pytest.mark.parametrize("occlusion", ["off", "on"])
@pytest.mark.parametrize("node", [1, NODE])
@pytest.mark.slow
def test_isotropic_front_edge_has_no_wedge_or_bin_seam(tensors, occlusion, node):
    """Rotation-invariant, bin-independent front kernels: the front-over
    composite (C_F, A_F, V2b, V2c inpaint) of a straight vertical silhouette
    whose column crosses two 45 deg wedge seams and every outer radial bin is
    column-invariant up to the order-1 rotation round-off. A wedge- or
    bin-dependent step in the composite's own normalisation shows here."""
    lin, lin_in = _seam_scene(tensors["iso"], occlusion, node=node)
    v = _column_variation(lin, lin_in)
    assert v <= SEAM_TOL, f"seam / bin step down the silhouette: {v:.3e} of the step"


def _seam_scene_ps05(path, occlusion, node):
    conv = _cv()
    t = conv.load_tensor(path)                      # pix_scale 0.5 (REF)
    raw = _raw(path)
    img = np.empty((H, W, 3), np.float32)
    img[...] = np.array([0.30, 0.55, 0.20], np.float32)
    img[:, :EDGE_X] = np.array([0.85, 0.35, 0.65], np.float32)
    mask = np.zeros((H, W), bool)
    mask[:, :EDGE_X] = True
    depth = np.full((H, W), np.float32(FOCUS), np.float32)
    depth[mask] = np.float32(raw["front_object_distances_m"][node])
    _u8, lin = conv.render(img, t, depth_m=depth, hdr_source="none",
                           front_focus=True, front_mask=mask,
                           occlusion_compositing=occlusion)
    return (np.asarray(lin, np.float64),
            fx.srgb_to_linear(img).astype(np.float64), mask, raw)


@pytest.mark.xfail(strict=True, reason=(
    "FINDING (not a Tier B coding error; the pre-existing even-box paste of "
    "convolve._build_basis_kernel, the Tier A strict xfail "
    "test_symmetric_front_psf_renders_centred_when_zoomed_box_is_even, seen "
    "here as a NEW observable; OPEN ITEM for the user): when round(box * "
    "pix_scale) is even the zoomed front kernel is pasted -0.5 px off "
    "centre, and rot_deg turns that offset into a different shift per "
    "wedge, so a straight front silhouette over a sharp subject steps at "
    "every 45 deg seam. Synthetic, rotation-invariant bin-independent front "
    "kernels, pix_scale 0.5 (183 -> 92): the column variation down the "
    "silhouette is 6.0e-2 (0.2 D row pair) and 1.0e-1 (1.4/1.6 D) of the "
    "colour step, versus 6.7e-7 at pix_scale 0.4973 (183 -> 91). The "
    "independent expectation reproduces it to 3.2e-7 on the non-front side "
    "(test_even_box_seam_is_the_reproduced_paste_quirk). The lens-35 front "
    "box 251 is even at the kitchen 2048 scale (-> 90)."))
@pytest.mark.parametrize("node", [1, NODE])
@pytest.mark.slow
def test_isotropic_front_edge_has_no_wedge_seam_at_even_zoomed_box(tensors, node):
    lin, lin_in, _m, _r = _seam_scene_ps05(tensors["iso"], "off", node)
    step = float(np.max(np.abs(lin_in[0, 0] - lin_in[0, -1])))
    cols = range(max(0, EDGE_X - PF), min(W, EDGE_X + PF))
    v = max(float(np.max(np.ptp(lin[:, c], axis=0))) for c in cols) / step
    assert v <= SEAM_TOL, f"seam down the silhouette at pix_scale 0.5: {v:.3e}"


def test_even_box_seam_is_the_reproduced_paste_quirk(tensors):
    """Attribution of the xfail above: at pix_scale 0.5 the non-front side
    of the isotropic silhouette equals the independent expectation
    out - lin = s * G(m) * (A - lin) (whose zoom reproduces the even-box
    paste), and that expectation itself steps at the seams by the same
    amount: the step is the quirk, not the composite."""
    lin, lin_in, mask, raw = _seam_scene_ps05(tensors["iso"], "off", NODE)
    rc = fx.r_centers(raw["radial_edges"])
    gm = _gather(mask.astype(np.float64), _rows(raw), _providers(raw)["true"], rc)
    A = lin_in[0, 0]
    e = np.stack([gm * (A[c] - lin_in[..., c]) for c in range(3)], -1)
    sel = np.broadcast_to(~mask[..., None], lin.shape)
    s, err = _fit(lin - lin_in, e, sel)
    assert abs(s - 1.0) <= 1e-4 and err <= TOL, (s, err)
    step = float(np.max(np.abs(lin_in[0, 0] - lin_in[0, -1])))
    cols = range(EDGE_X, EDGE_X + PF)
    v_exp = max(float(np.max(np.ptp((e + lin_in)[:, c], axis=0))) for c in cols) / step
    v_ren = max(float(np.max(np.ptp(lin[:, c], axis=0))) for c in cols) / step
    assert v_exp > 1e3 * SEAM_TOL
    assert abs(v_ren / v_exp - 1.0) <= 1e-3, (v_ren, v_exp)


@pytest.mark.slow
def test_seam_metric_detects_wedge_dependent_kernels(tensors):
    """Discriminator: the comet kernels (one orientation per wedge) make the
    same columns vary by far more than the isotropic ceiling; bin-dependent
    isotropic widths vary measurably (the metric can fail)."""
    lin, lin_in = _seam_scene(tensors["in"], "off", node=NODE)
    assert _column_variation(lin, lin_in) > 10 * SEAM_TOL
    lin, lin_in = _seam_scene(tensors["iso_r"], "off", node=NODE)
    assert _column_variation(lin, lin_in) > SEAM_TOL


@pytest.mark.parametrize("occlusion", ["off", "on"])
@pytest.mark.slow
def test_bin_dependent_front_edge_has_no_step_at_wedge_seams(tensors, occlusion):
    """Bin-dependent isotropic widths: down the silhouette the composite
    varies with radial_frac only, so the row-to-row change across a wedge
    seam is no larger than the largest row-to-row change away from the
    seams (no step at the seam)."""
    lin, lin_in = _seam_scene(tensors["iso_r"], occlusion, node=NODE)
    jump_seam, jump_else, n_seam = 0.0, 0.0, 0
    for c in _cols():
        wc = WEDGE[:, c]
        seams = [y for y in range(H - 1) if wc[y] != wc[y + 1]]
        dcol = np.abs(np.diff(lin[:, c], axis=0)).max(axis=-1)
        for y in range(H - 1):
            if y in seams:
                jump_seam = max(jump_seam, float(dcol[y]))
                n_seam += 1
            elif all(abs(y - ys) > 3 for ys in seams):
                jump_else = max(jump_else, float(dcol[y]))
    assert n_seam >= len(_cols())
    assert jump_else > 0.0
    assert jump_seam <= 1.5 * jump_else, (jump_seam, jump_else)


# ---------------------------------------------------------------------------
# 4. structural spy on a mixed scene: every bin, every node, every wedge
# ---------------------------------------------------------------------------

def _mixed_scene(raw):
    """Back subject in 10 vertical bands, one per traced back node d = 1..10
    (exact node depths), and 12 front lights, one per traced front node,
    spread over the frame (four at rf 0.95)."""
    od = raw["object_distances_m"]
    depth = np.empty((H, W), np.float32)
    edges = np.linspace(0, W, D).astype(int)        # 10 bands
    for d in range(1, D):
        depth[:, edges[d - 1]:edges[d]] = np.float32(od[d])
    lights = [_light_at(rf, th) for rf, th in (
        (0.95, DIAG), (0.95, np.pi - DIAG), (0.95, -DIAG), (0.95, -np.pi + DIAG),
        (0.6, 0.3), (0.6, 1.9), (0.6, -1.2), (0.6, 3.0),
        (0.3, 0.8), (0.3, -2.4), (0.75, -0.2), (0.75, 2.6))]
    return depth, lights


@pytest.mark.filterwarnings("ignore:layered_gather. exceeded _MAX_ACTIVE_SLABS")
@pytest.mark.slow
def test_composite_feeds_every_front_and_back_node_bin_and_wedge(tensors, monkeypatch):
    """Spy on the live ``_apply_kernel`` / ``ndimage_rotate`` during one
    mixed render (OFF): every traced front node x every radial bin reaches
    the front scatter as-is FOUR times (colour, coverage, V2c inpaint colour
    and coverage), every traced back node x every bin reaches the back pass,
    the V2b colour and coverage gathers replay EXACTLY the back pass's
    kernel and rotation sequence, and front and back calls each rotate to
    all 8 wedge angles -(theta_a + 90 deg)."""
    conv = _cv()
    path = tensors["in"]
    raw = _raw(path)
    depth, lights = _mixed_scene(raw)
    calls = []           # (kernel copy, [angles])
    state = {"cur": None}
    real_apply = conv._apply_kernel
    real_rot = conv.ndimage_rotate

    def spy_apply(kernel_base, *a, **kw):
        rec = (np.array(kernel_base, copy=True), [])
        calls.append(rec)
        state["cur"] = rec
        try:
            return real_apply(kernel_base, *a, **kw)
        finally:
            state["cur"] = None

    def spy_rot(arr, angle, *a, **kw):
        if state["cur"] is not None:
            state["cur"][1].append(float(angle))
        return real_rot(arr, angle, *a, **kw)

    monkeypatch.setattr(conv, "_apply_kernel", spy_apply)
    monkeypatch.setattr(conv, "ndimage_rotate", spy_rot)
    t = conv.load_tensor(path)
    img = _subject("texture")
    mask = np.zeros((H, W), bool)
    for j, (y, x) in enumerate(lights):
        img[y, x] = 1.0
        mask[y, x] = True
        depth[y, x] = np.float32(raw["front_object_distances_m"][j])
    stats = {}
    conv.render(img, t, depth_m=depth, hdr_source="none", front_focus=True,
                front_mask=mask, occlusion_compositing="off", stats=stats)
    assert calls, "spy saw no _apply_kernel call (stale module?)"

    front = [(k, a) for (k, a) in calls if k.shape == (KF, KF)]
    back = [(k, a) for (k, a) in calls if k.shape == (KB, KB)]
    assert len(front) + len(back) == len(calls)
    kf, kb = raw["kernels_front"], raw["kernels"]
    want_f = {(j, ri): fx.scaled_kernel(kf[ri, j], KF, PS, HF)
              for j in range(F) for ri in range(R)}
    want_b = {(d, ri): fx.scaled_kernel(kb[ri, d], KB, PS, HB)
              for d in range(1, D) for ri in range(R)}

    def ident(k, want):
        return [key for key, w in want.items() if np.array_equal(k, w)]

    all_angles = {fx.rot_deg_for_wedge(a) for a in range(N_ANG)}
    seen_f, f_angles = {}, set()
    for k, ang in front:
        if k.max() > 0.5 * k.sum():
            continue                                  # row-0 focus delta
        hits = ident(k, want_f)
        assert len(hits) == 1, "front kernel not byte-equal to a file kernel"
        seen_f[hits[0]] = seen_f.get(hits[0], 0) + 1
        f_angles |= set(ang)
    assert set(seen_f) == set(want_f), sorted(set(want_f) - set(seen_f))
    assert set(seen_f.values()) == {4}, seen_f
    assert f_angles == all_angles

    seq = []
    for k, ang in back:
        if k.max() > 0.5 * k.sum():
            seq.append(("delta", tuple(ang)))
            continue
        hits = ident(k, want_b)
        assert len(hits) == 1, "back kernel not byte-equal to a file kernel"
        seq.append((hits[0], tuple(ang)))
    assert {s[0] for s in seq if s[0] != "delta"} == set(want_b)
    assert {a for s in seq if s[0] != "delta" for a in s[1]} == all_angles
    # main back pass, then V2b colour, then V2b coverage: three equal replays
    n = len(seq)
    assert n % 3 == 0, n
    third = n // 3
    assert seq[:third] == seq[third:2 * third] == seq[2 * third:], (
        "V2b gathers do not replay the back pass's kernels/wedges")
    assert stats["front_coverage_max"] <= 1.0
